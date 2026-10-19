"""Offline tests for tools/probe_calibration.py (mock clients only)."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import probe_calibration as P  # noqa: E402

from nl_wrapper import calibration as C  # noqa: E402
from nl_wrapper import describe as D  # noqa: E402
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


# ── synthetic items: one point per band ────────────────────────────────────

def test_synthetic_credence_covers_every_starting_band_in_both_frames():
    items = _by_group(P.synthetic_items(["credence"]))["credence/template"]
    assert len(items) == 2 * len(MID_CREDENCE_LABELS)
    for frame in ("claim", "hypothesis"):
        got = {it["gold_bands"]["credence"] for it in items
               if it["meta"]["frame"] == frame}
        assert got == MID_CREDENCE_LABELS
    # the claim's decorations.template, decoded by the credence gate's prompt
    assert all(it["text"] == D.claim_template(
        {"credence": it["gold"]["credence"], "kind": "additive",
         "hypothesis": it["meta"]["frame"] == "hypothesis"}) for it in items)
    assert all(it["system"] == qc.CREDENCE_GATE_SYSTEM and it["kind"] == "qc_credence"
               for it in items)


def test_synthetic_relation_is_the_promote_and_inhibit_pairs():
    items = _by_group(P.synthetic_items(["relation"]))["relation/template"]
    assert len(items) == 2 * NF * NF + 1
    for it in items:
        up, down = it["gold"]["up"], it["gold"]["down"]
        assert (up > 1 > down) or (up < 1 < down) or up == down == 1.0
    pairs = {(it["gold_bands"]["up"], it["gold_bands"]["down"]) for it in items}
    ups = {f"up:{b[2]}" for b in C.FACTOR_BINS}
    downs = {f"down:{b[2]}" for b in C.FACTOR_BINS}
    assert {(a, b) for a in ups for b in downs} <= pairs       # every promote pair
    assert {(b, a) for a in ups for b in downs} <= pairs       # every inhibit pair
    # the production judge (its factor instructions, then the reliance
    # question over the case's claims), with the probe-only template line on top
    assert all(it["system"].startswith(qc.FACTOR_GATE_SYSTEM)
               and it["kind"] == "qc_factors" for it in items)
    assert all(it["user"].startswith(P.TEMPLATE_CONTEXT["relation"]) for it in items)
    assert P.TEMPLATE_CONTEXT["relation"] not in qc.FACTOR_GATE_SYSTEM


def test_synthetic_gate_covers_every_band_and_effect():
    items = _by_group(P.synthetic_items(["gate"]))["gate/template"]
    assert len(items) == 3 * NF + 1
    # every band both promoting and inhibiting, across the three effects
    for i, b in enumerate(C.FACTOR_BINS):
        orients = {it["gold"]["up"] > 1 for it in items
                   if it["meta"]["effect"] != "removed"
                   and it["gold_bands"]["up"].endswith(":" + b[2])}
        assert orients == {True, False}, b[2]
    for q in ("up", "down"):
        assert {it["gold_bands"][q] for it in items} == ALL_FACTOR_LABELS
    assert {it["meta"]["effect"] for it in items} == {
        "removed", "weakened", "strengthened", "reversed"}
    assert all(it["user"].startswith(P.TEMPLATE_CONTEXT["gate"] + "\nEstablished gate:")
               for it in items)


def test_synthetic_evidence_is_reports_on_file_only():
    g = _by_group(P.synthetic_items(["evidence"]))
    on_file = g["evidence/template"]
    assert {it["gold_bands"]["lr"] for it in on_file} == ALL_FACTOR_LABELS
    assert all(it["system"] == qc.EVIDENCE_FACTOR_GATE_SYSTEM for it in on_file)
    assert all(it["user"].startswith(P.TEMPLATE_CONTEXT["evidence"]) for it in on_file)
    assert "evidence-rows/template" not in g


def test_representative_points_sit_inside_their_band():
    for i, p in P.credence_points():
        assert C.credence_bin_index(p) == i
    for i, m in P.factor_magnitudes():
        assert C.factor_bin_index(m) == ("up", i)
        assert C.factor_bin_index(1 / m) == ("down", i)


# ── dry run ────────────────────────────────────────────────────────────────

def test_dry_run_call_count(capsys):
    expected_items = (2 * len(MID_CREDENCE_LABELS)        # two frames
                      + 2 * NF * NF + 1                   # promote + inhibit + none
                      + 3 * NF + 1                        # gates: 3 effects x bands + removed
                      + (2 * NF + 1))                     # evidence on file
    out = P.main(["--source", "synthetic", "--dry-run", "--votes", "3"])
    assert out["items"] == expected_items
    assert out["planned_calls"] == expected_items * 3
    assert f"planned model calls: {expected_items * 3}" in capsys.readouterr().out
    out = P.main(["--source", "synthetic", "--dry-run", "--votes", "2",
                  "--repeats", "3", "--families", "credence,gate"])
    assert out["planned_calls"] == (2 * len(MID_CREDENCE_LABELS) + 3 * NF + 1) * 6


def test_the_default_judge_is_the_production_one():
    args = P.parse_args(["--source", "synthetic", "--dry-run"])
    assert args.client_class == P.PRODUCTION_CLIENT and args.model == P.PRODUCTION_MODEL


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
    assert "Per gold band" in md and "**FAIL**" not in md
    for s in rep["summary"].values():
        for st in s["quantities"].values():
            assert all(v["pass"] for v in st["bands"].values())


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
    for g in ("relation/template",):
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


def test_scoring_signs_and_bands():
    s = P.score_one("factor", 0.25, 0.125)            # a down factor read stronger
    assert s["err_bits"] == 1.0 and not s["wrong_direction"]
    s = P.score_one("factor", 2.5, 0.8)               # direction flipped
    assert s["wrong_direction"] and not s["band_hit"]
    assert P.score_one("factor", 1.0, 1.3)["band_hit"]   # inside faint of "none"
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


def test_composed_variant_is_the_description(tmp_path):
    """`composed` probes what a reader of the document sees: the item's
    description (template + generated text), with no probe-only line."""
    d, i, doc = _decorated_run(tmp_path)
    items = P.harvest_document((d / "decorated-causal-graph.json").read_text(),
                               tag="t", variants=("composed",))
    g = _by_group(items)
    assert set(g) == {"credence/composed", "relation/composed", "gate/composed",
                      "evidence/composed"}
    V = {v["id"]: v for v in doc["variables"]}
    E = {(e["source"], e["target"]): e for e in doc["edges"]}
    rel = next(it for it in g["relation/composed"]
               if it["id"].endswith(f"{i['B']}->{i['H']}"))
    assert rel["text"] == E[(i["B"], i["H"])]["description"]
    assert not any(line in rel["user"] for line in P.TEMPLATE_CONTEXT.values())
    cred = next(it for it in g["credence/composed"] if it["id"].endswith(f":{i['A']}"))
    assert cred["text"] == V[i["A"]]["description"]
    evid = next(v["id"] for v in doc["variables"] if v.get("evidence_for") == i["E"])
    ev = next(it for it in g["evidence/composed"] if it["id"].endswith(f"{evid}->{i['E']}"))
    assert ev["text"] == f"{V[evid]['name']} {E[(i['E'], evid)]['description']}"
    # off by default
    assert not any(it["variant"] == "composed" for it in P.harvest_document(
        (d / "decorated-causal-graph.json").read_text(), tag="t"))


def test_summary_reports_vote_spread():
    items = P.synthetic_items(["relation"])[:4]
    results = P.probe(LLMClient(mock=P.oracle_stub(items)), items, votes=3, log=None)
    q = P.summarize(results)["relation/template"]["quantities"]["up"]
    assert q["vote_sd_bits"] == 0.0 and q["item_sd_bits"] == 0.0


def test_run_dir_reads_decorated_documents_only(tmp_path):
    d, i, _ = _decorated_run(tmp_path)
    ((tag, path),) = P.find_sources(d)
    assert tag == "graph" and path.name == "decorated-causal-graph.json"
    items = P.run_items(tmp_path)                                       # pack: one level down
    assert {it["source"] for it in items} == {"graph"}
    assert any(it["id"].endswith(f":{i['H']}") for it in items)
    out = P.main(["--source", "run", "--run-dir", str(tmp_path), "--dry-run",
                  "--votes", "3"])
    assert out["items"] == len(items) and out["planned_calls"] == 3 * len(items)
    # template items carry the probe-only line; generated ones do not
    for it in items:
        line = P.TEMPLATE_CONTEXT.get(it["family"])
        if line:
            assert it["user"].startswith(line) == (it["variant"] == "template")
    # a folder with only a gold-graph.json (pre-1.x layout) is not read
    old = tmp_path / "old"
    old.mkdir()
    (old / "gold-graph.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        P.find_sources(old)


def test_band_verdict_uses_the_gate_tolerance():
    ok = P.score_one("factor", 4.0, 4.7)                # same band: within, +0.23 b
    far = P.score_one("factor", 4.0, 25.0)              # three bands: outside
    assert ok["within_tol"] and not far["within_tol"]
    assert P.score_one("prob", 0.62, 0.58)["within_tol"]   # credence slack at a band edge
    assert not P.score_one("prob", 0.72, 0.45)["within_tol"]
    v = P._band_verdicts([ok] * 4 + [far])
    assert v["up:substantial"]["within_rate"] == 0.8 and v["up:substantial"]["pass"]
    v = P._band_verdicts([ok] * 3 + [far] * 2)
    assert not v["up:substantial"]["pass"]


def test_measure_joins_gate_judgments_to_the_document(tmp_path, capsys):
    import measure_calibration as M
    d, i, _ = _decorated_run(tmp_path, qc=True)
    ev_rows, edge_rows = M.measure(d)
    # every evidence node and every causal edge was judged and joined
    assert {nid for nid, *_ in ev_rows} == set(i.values()) - {i["H"]}
    assert {k for k, gated, *_ in edge_rows if not gated} >= {(i["A"], i["H"]), (i["B"], i["H"]),
                                                              (i["H"], i["E"])}
    assert "could not be joined" not in capsys.readouterr().out


def test_word_probe_places_each_word_in_six_slots(tmp_path):
    items = P.word_items(["overwhelming", "large"])
    assert len(items) == 12
    texts = {it["meta"]["slot"]: it["text"] for it in items
             if it["meta"]["word"] == "overwhelming"}
    assert ("would rise by an overwhelming factor; should it turn out false, they "
            "would fall by a faint factor") in texts["promote/true"]
    assert "they would fall by an overwhelming factor" in texts["promote/false"]
    assert "would fall by an overwhelming factor;" in texts["inhibit/true"]
    assert "they would rise by an overwhelming factor" in texts["inhibit/false"]
    assert texts["report/lowers"].endswith("fall by an overwhelming factor.")
    assert all(f"a {P._SLOT_WORD} factor" not in t for t in texts.values())
    # each slot's decode maps to a magnitude > 1 for a word read as moving the odds
    assert P.word_magnitude("promote/false", {"up": 1.3, "down": 0.25}) == 4.0
    assert P.word_magnitude("inhibit/true", {"up": 0.2, "down": 1.3}) == 5.0
    rep = P.main(["--source", "words", "--words", "overwhelming,large", "--mock",
                  "--votes", "1", "-o", str(tmp_path)])
    assert set(rep["words"]) == {"overwhelming", "large"}
    assert "Candidate band words" in (tmp_path / "probe_summary.md").read_text()
