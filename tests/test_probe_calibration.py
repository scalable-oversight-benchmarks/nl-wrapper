"""Offline tests for tools/probe_calibration.py (mock clients only)."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import probe_calibration as P  # noqa: E402

from nl_wrapper import calibration as C  # noqa: E402
from nl_wrapper import qc  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402

NF = len(C.FACTOR_BINS)
ALL_FACTOR_LABELS = ({"none"} | {f"{d}:{b[2]}" for d in ("up", "down")
                                 for b in C.FACTOR_BINS})
ALL_CREDENCE_LABELS = {b[2] for b in C.CREDENCE_BINS}
MID_CREDENCE_LABELS = {b[2] for b in C.CREDENCE_BINS[1:-1]}


def _by_group(items):
    out = {}
    for it in items:
        out.setdefault(it["group"], []).append(it)
    return out


# ── synthetic items cover every band ───────────────────────────────────────

def test_synthetic_credence_covers_every_band_in_both_frames():
    items = _by_group(P.synthetic_items(["credence"]))["credence/template"]
    for frame in ("claim", "hypothesis"):
        got = {it["gold_bands"]["credence"] for it in items
               if it["meta"]["frame"] == frame}
        assert got == ALL_CREDENCE_LABELS
    # the template really renders each band's word (no axiom framing)
    assert all("taken as given" not in it["text"] for it in items)


def test_synthetic_relation_is_the_full_cross_product():
    items = _by_group(P.synthetic_items(["relation"]))["relation/template"]
    assert len(items) == (2 * NF + 1) ** 2
    pairs = {(it["gold_bands"]["up"], it["gold_bands"]["down"]) for it in items}
    assert pairs == {(a, b) for a in ALL_FACTOR_LABELS for b in ALL_FACTOR_LABELS}
    # rendered by describe.factor_template and judged with the gate prompt
    assert all(it["system"] == qc.FACTOR_GATE_SYSTEM for it in items)
    assert all(it["kind"] == "qc_factors" for it in items)


def test_synthetic_gate_covers_every_band_and_effect():
    items = _by_group(P.synthetic_items(["gate"]))["gate/template"]
    for q in ("up", "down"):
        assert {it["gold_bands"][q] for it in items} == ALL_FACTOR_LABELS
    assert {it["meta"]["effect"] for it in items} == {
        "removed", "weakened", "strengthened", "reversed"}
    assert all(it["user"].startswith("Established gate:") for it in items)


def test_synthetic_evidence_covers_factor_bands_and_row_grid():
    g = _by_group(P.synthetic_items(["evidence"]))
    on_file = g["evidence/template"]
    assert {it["gold_bands"]["lr"] for it in on_file} == ALL_FACTOR_LABELS
    assert all(it["system"] == qc.EVIDENCE_FACTOR_GATE_SYSTEM for it in on_file)
    rows = g["evidence-rows/template"]
    assert {(it["gold_bands"]["p_if"], it["gold_bands"]["p_if_not"]) for it in rows} \
        == {(a, b) for a in MID_CREDENCE_LABELS for b in MID_CREDENCE_LABELS}
    assert all(it["system"] == qc.EVIDENCE_GATE_SYSTEM for it in rows)


def test_points_per_band_stay_inside_their_band():
    for i, p in P.credence_points(3):
        assert C.credence_bin_index(p) == i
    for i, m in P.factor_magnitudes(3):
        assert C.factor_bin_index(m) == ("up", i)
        assert C.factor_bin_index(1 / m) == ("down", i)


# ── dry run ────────────────────────────────────────────────────────────────

def test_dry_run_call_count(capsys):
    expected_items = (2 * len(C.CREDENCE_BINS)            # two frames
                      + (2 * NF + 1) ** 2                 # relation cross product
                      + 3 * 2 * NF + 1                    # gates: 3 effects x 2 orients + removed
                      + (2 * NF + 1) + 5 * 5)             # evidence on-file + rows grid
    out = P.main(["--source", "synthetic", "--dry-run", "--votes", "3"])
    assert out["items"] == expected_items
    assert out["planned_calls"] == expected_items * 3
    assert f"planned model calls: {expected_items * 3}" in capsys.readouterr().out
    out = P.main(["--source", "synthetic", "--dry-run", "--votes", "2",
                  "--repeats", "3", "--families", "credence,gate"])
    assert out["planned_calls"] == (2 * len(C.CREDENCE_BINS) + 3 * 2 * NF + 1) * 6


def test_dry_run_makes_no_calls(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("dry run built a client")
    monkeypatch.setattr(P, "make_client", boom)
    P.main(["--source", "synthetic", "--dry-run"])


# ── mock runs ──────────────────────────────────────────────────────────────

def test_oracle_mock_run_is_perfect(tmp_path):
    rep = P.main(["--source", "synthetic", "--mock", "--votes", "2", "-o", str(tmp_path)])
    assert rep["calls_made"] == rep["planned_calls"]
    for g, s in rep["summary"].items():
        assert s["failed"] == 0 and s["vote_errors"] == 0, g
        for q, st in s["quantities"].items():
            assert st["n"] > 0
            assert st["band_hit_rate"] == 1.0, (g, q)
            assert st["max_abs_bits"] == 0.0, (g, q)
            assert st["wrong_direction"] == 0, (g, q)
            assert st["vote_band_hit_rate"] == 1.0
    saved = json.loads((tmp_path / "probe_results.json").read_text())
    assert len(saved["results"]) == len(saved["items"])
    md = (tmp_path / "probe_summary.md").read_text()
    assert "worst items" in md and "BAND MISS" not in md


def test_biased_stub_shows_in_bias_and_worst_items():
    items = P.synthetic_items(["relation", "evidence"])
    target = "evidence/template"
    client = LLMClient(mock=P.oracle_stub(items, distort=P.strengthen(2.0, {target})))
    res = P.probe(client, items, votes=3, workers=4, log=None)
    summ = P.summarize(res, worst=5)
    ev = summ[target]["quantities"]["lr"]
    assert abs(ev["bias_bits"] - 2.0) < 0.01          # read 2 bits stronger
    assert ev["band_hit_rate"] < 1.0
    assert summ[target]["worst"][0]["max_abs_bits"] >= 1.99
    assert all(w["id"].startswith("syn:evidence:template:") for w in summ[target]["worst"])
    # untouched groups stay clean
    for g in ("relation/template", "evidence-rows/template"):
        for st in summ[g]["quantities"].values():
            assert st["max_abs_bits"] == 0.0


def test_one_bad_vote_is_visible_past_the_median():
    items = P.synthetic_items(["credence"])
    calls = Counter()

    base = P.oracle_stub(items)

    def stub(*, kind, schema, system, user):
        calls[user] += 1
        ans = base(kind=kind, schema=schema, system=system, user=user)
        if calls[user] == 1:                     # the first vote of each item is wild
            ans = P.CredenceEstimate(probability=1 - ans.probability)
        return ans
    res = P.probe(LLMClient(mock=stub), items, votes=3, workers=1, log=None)
    st = P.summarize(res)["credence/template"]["quantities"]["credence"]
    assert st["max_abs_bits"] == 0.0                 # the median hides it ...
    assert st["vote_band_hit_rate"] < 1.0            # ... the vote columns do not


def test_failed_votes_are_recorded_not_fatal():
    items = P.synthetic_items(["credence"])[:3]

    def stub(**kw):
        raise RuntimeError("judge down")
    res = P.probe(LLMClient(mock=stub), items, votes=2, workers=2, log=None)
    assert all(r["score"] is None and r["errors"] == 2 for r in res)
    assert P.summarize(res)["credence/template"]["failed"] == 3


# ── harvesting a decorated gold (old and current field names) ──────────────

def _gold(old):
    cred, reason, rel = (("prior", "prior_reason", "lr_reason") if old else
                         ("credence", "credence_reason", "relation_reason"))
    return {
        "hypothesis": "h",
        "nodes": [
            {"id": "h", "kind": "additive", cred: 0.3, "proposition": "The hypothesis holds",
             reason: "“The hypothesis holds”: unlikely going in."},
            {"id": "a", "kind": "root", cred: 0.8, "proposition": "Cause A happened",
             reason: "“Cause A happened”: likely, per the log."},
            {"id": "x", "kind": "root", cred: 1.0, "proposition": "An axiom"},
            {"id": "g", "kind": "root", cred: 0.5, "proposition": "Gate G holds"},
        ],
        "edges": [
            {"source": "a", "target": "h", "etype": "causal", "lr": 9.0, "up": 3.0,
             "down": 0.333, rel: "Should the cause hold, the odds rise noticeably. "
                                 "Should it not, they fall noticeably."},
            {"source": "x", "target": "h", "lr": 4.0},          # 0.x edge: lr only
        ],
        "gates": [{"node": "g", "source": "a", "target": "h", "up": 1.2, "down": 0.83,
                   "effect": "weakened", "gate_reason": "While G holds, faintly."}],
        "evidence": {"a": {"id": "e1", "p_if": 0.5, "p_if_not": 0.2, "observed": True,
                           "factor": 2.5,
                           "observation_reason": "A log line. Given this, odds rise."}},
    }


def test_harvest_old_and_current_field_names_agree():
    sk_old, sk_new = Counter(), Counter()
    old = P.harvest_gold(_gold(True), tag="t", skipped=sk_old)
    new = P.harvest_gold(_gold(False), tag="t", skipped=sk_new)
    strip = [(it["id"], it["gold"], it["text"]) for it in old]
    assert strip == [(it["id"], it["gold"], it["text"]) for it in new]
    assert sk_old == sk_new
    g = _by_group(new)
    assert {it["id"] for it in g["credence/generated"]} == {
        "t:credence:generated:h", "t:credence:generated:a"}
    assert {it["gold"]["credence"] for it in g["credence/template"]} == {0.3, 0.8, 0.5}
    assert sk_new["credence: axiom (no credence text)"] == 1
    assert sk_new["relation: no up/down factors (lr only)"] == 1
    # the hypothesis template uses its own framing
    hyp = next(it for it in g["credence/template"] if it["id"].endswith(":h"))
    assert hyp["text"].startswith("The question in dispute")
    rel = g["relation/generated"][0]
    assert rel["gold"] == {"up": 3.0, "down": 0.333}
    assert 'X (the cause): "Cause A happened"' in rel["user"]
    gate = g["gate/generated"][0]
    assert gate["user"].startswith('Established gate: "Gate G holds"')
    ev = g["evidence/generated"][0]
    assert ev["gold"] == {"lr": 2.5} and ev["decoder"] == "ev_factor"
    assert ev["meta"]["p_if"] == 0.5 and ev["meta"]["p_if_not"] == 0.2
    assert len(g["evidence/template"]) == 1


def test_harvest_fills_generated_text_from_decorations_sidecar():
    gold = _gold(False)
    for n in gold["nodes"]:
        n.pop("credence_reason", None)
    gold["evidence"]["a"].pop("observation_reason")
    dec = {"variables": {"a": {"prior_reason": "“Cause A happened”: from the sidecar."}},
           "evidence": {"e1": {"claim": "a", "observation_reason": "Sidecar report."}}}
    items = P.harvest_gold(gold, tag="t", decorations=dec, variants=["generated"])
    g = _by_group(items)
    assert [it["text"] for it in g["credence/generated"]] == [
        "“Cause A happened”: from the sidecar."]
    assert g["evidence/generated"][0]["text"] == "Sidecar report."


def test_run_dir_harvest_and_mock_run(tmp_path):
    d = tmp_path / "pack" / "graph-a"
    d.mkdir(parents=True)
    (d / "gold-graph.json").write_text(json.dumps(_gold(True)))
    out = P.main(["--source", "run", "--run-dir", str(tmp_path / "pack"), "--dry-run",
                  "--votes", "3"])
    # credence 3 template + 2 generated, relation 1 + 1, gate 1 + 1, evidence 1 + 1
    assert out["items"] == 11 and out["planned_calls"] == 33
    rep = P.main(["--source", "run", "--run-dir", str(d), "--mock", "--votes", "1",
                  "-o", str(tmp_path / "o")])
    assert set(rep["summary"]) == {f"{f}/{v}" for f in P.FAMILIES for v in P.VARIANTS}
    for s in rep["summary"].values():
        for st in s["quantities"].values():
            assert st["band_hit_rate"] == 1.0 and st["max_abs_bits"] == 0.0


def test_scoring_signs_and_bands():
    s = P.score_one("factor", 0.25, 0.125)            # a down factor read stronger
    assert s["err_bits"] == 1.0 and not s["wrong_direction"]
    s = P.score_one("factor", 2.5, 0.8)               # direction flipped
    assert s["wrong_direction"] and not s["band_hit"]
    assert P.score_one("factor", 1.0, 1.4)["band_hit"]   # inside faint of "none"
    assert not P.score_one("factor", 1.0, 2.0)["band_hit"]
    s = P.score_one("prob", 0.27, 0.72)
    assert s["err_bits"] > 0 and s["wrong_direction"] and s["band_steps"] == 2


# ── the decorated document, read directly ──────────────────────────────────

def _decorated_run(tmp_path, qc=False):
    """A mock-decorated fixture graph's output folder: the document (and,
    with qc, the call log). Skips without the probability-flow 1.x package."""
    import pytest
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x (causal-graph) not on the path")
    from _cg_fixture import build, ids

    from nl_wrapper import pipeline
    g = build()
    doc = g.to_json()
    d = tmp_path / "graph"
    d.mkdir()
    client = LLMClient(mock=pipeline.oracle_mock(doc), log_path=str(d / "llm_log.csv"))
    res = pipeline.run(client, doc, qc=qc, log=lambda *_: None)
    (d / pipeline.DOCUMENT_FILE).write_text(res["document"])
    return d, ids(g), json.loads(res["document"])


def test_harvest_document_reads_text_from_decorations(tmp_path):
    d, i, doc = _decorated_run(tmp_path)
    sk = Counter()
    items = P.harvest_document((d / "decorated-causal-graph.json").read_text(),
                               tag="t", skipped=sk)
    g = _by_group(items)
    V = {v["id"]: v for v in doc["variables"]}
    E = {(e["source"], e["target"]): e for e in doc["edges"]}
    dec = lambda x: x["metadata"]["decorations"]                       # noqa: E731
    # credence: template and blurb from the claim's decorations, every claim
    cred = {it["id"].rsplit(":", 1)[1]: it for it in g["credence/template"]}
    assert set(cred) == set(i.values())
    assert cred[i["A"]]["text"] == dec(V[i["A"]])["template"]
    gen = {it["id"].rsplit(":", 1)[1]: it for it in g["credence/generated"]}
    assert gen[i["A"]]["text"] == dec(V[i["A"]])["fuzzy"]
    assert gen[i["A"]]["user"].startswith(f'Claim: “{V[i["A"]]["name"]}”')
    # relation: the causal edge's decorations; the gate: its own edge's
    rel = next(it for it in g["relation/generated"]
               if it["id"].endswith(f"{i['B']}->{i['H']}"))
    assert rel["text"] == dec(E[(i["B"], i["H"])])["fuzzy"]
    (gate,) = g["gate/generated"]
    assert gate["text"] == dec(E[(i["G"], i["H"])])["fuzzy"]
    # evidence: the observation (the evidence node's name) then the edge's fuzzy
    evid = next(v["id"] for v in doc["variables"] if v.get("evidence_for") == i["E"])
    ev = next(it for it in g["evidence/generated"] if it["id"].endswith(f"{evid}->{i['E']}"))
    assert ev["text"] == f"{V[evid]['name']} {dec(E[(i['E'], evid)])['fuzzy']}"
    assert ev["gold"] == {"lr": 3.0} and ev["decoder"] == "ev_factor"
    assert len(g["evidence/template"]) == len(i) - 1                     # H carries none
    assert not any(k.endswith("no generated text") for k in sk)


def test_run_dir_prefers_the_decorated_document(tmp_path):
    d, i, _ = _decorated_run(tmp_path)
    (d / "gold-graph.json").write_text(json.dumps(_gold(True)))       # a stale gold beside it
    ((kind_tag, kind, path),) = P.find_sources(d)
    assert kind == "document" and path.name == "decorated-causal-graph.json"
    items = P.run_items(tmp_path)                                       # pack: one level down
    assert {it["source"] for it in items} == {"graph"}
    assert any(it["id"].endswith(f":{i['H']}") for it in items)
    # a folder from before the document carried decorations: the legacy gold
    old = tmp_path / "old"
    old.mkdir()
    (old / "gold-graph.json").write_text(json.dumps(_gold(True)))
    assert P.find_sources(old) == [("old", "gold", old / "gold-graph.json")]


def test_measure_joins_gate_judgments_to_the_document(tmp_path, capsys):
    import measure_calibration as M
    d, i, _ = _decorated_run(tmp_path, qc=True)
    ev_rows, edge_rows = M.measure(d)
    # every evidence node and every causal edge was judged and joined
    assert {nid for nid, *_ in ev_rows} == set(i.values()) - {i["H"]}
    assert {k for k, gated, *_ in edge_rows if not gated} >= {(i["A"], i["H"]), (i["B"], i["H"]),
                                                              (i["H"], i["E"])}
    assert "could not be joined" not in capsys.readouterr().out
