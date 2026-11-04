"""Calibration: the probe tool, band words, and the link ranking.

Sections, one per former test file: test_probe_calibration.py,
test_band_words.py, test_ranking.py."""
import json
import sys
from collections import Counter
from pathlib import Path

import probe_calibration as P
import pytest

from nl_wrapper import calibration as C
from nl_wrapper import describe as D
from nl_wrapper import pipeline, qc, ranking
from nl_wrapper.client import LLMClient

# ── from test_probe_calibration.py ─────────────────────────────────────────────────
# Offline tests for tools/probe_calibration.py (mock clients only).

ROOT = Path(__file__).resolve().parent.parent


NF = len(C.FACTOR_BINS)


ALL_FACTOR_LABELS = ({"none"} | {f"{d}:{b[2]}" for d in ("up", "down")
                                 for b in C.FACTOR_BINS})


MID_CREDENCE_LABELS = {b[2] for b in C.CREDENCE_BINS[1:-1]}


def _by_group(items):
    out = {}
    for it in items:
        out.setdefault(it["group"], []).append(it)
    return out


def test_synthetic_items_cover_every_band():
    g = _by_group(P.synthetic_items(["credence", "relation", "gate", "evidence"]))
    # representative points sit inside their own band
    for i, p in P.credence_points():
        assert C.credence_bin_index(p) == i
    for i, m in P.factor_magnitudes():
        assert C.factor_bin_index(m) == ("up", i)
        assert C.factor_bin_index(1 / m) == ("down", i)

    # credence: every starting band in both frames, decoded from the claim's
    # decorations.template by the credence gate's own prompt
    items = g["credence/template"]
    assert len(items) == 2 * len(MID_CREDENCE_LABELS)
    for frame in ("claim", "hypothesis"):
        assert {it["gold_bands"]["credence"] for it in items
                if it["meta"]["frame"] == frame} == MID_CREDENCE_LABELS
    assert all(it["text"] == D.claim_template(
        {"credence": it["gold"]["credence"], "kind": "additive",
         "hypothesis": it["meta"]["frame"] == "hypothesis"}) for it in items)
    assert all(it["system"] == qc.CREDENCE_GATE_SYSTEM and it["kind"] == "qc_credence"
               for it in items)

    # relation: every promote and every inhibit pair, plus "none"
    items = g["relation/template"]
    assert len(items) == 2 * NF * NF + 1
    for it in items:
        up, down = it["gold"]["up"], it["gold"]["down"]
        assert (up > 1 > down) or (up < 1 < down) or up == down == 1.0
    pairs = {(it["gold_bands"]["up"], it["gold_bands"]["down"]) for it in items}
    ups = {f"up:{b[2]}" for b in C.FACTOR_BINS}
    downs = {f"down:{b[2]}" for b in C.FACTOR_BINS}
    assert {(a, b) for a in ups for b in downs} <= pairs
    assert {(b, a) for a in ups for b in downs} <= pairs
    # the production judge, with the probe-only template line on top
    assert all(it["system"].startswith(qc.FACTOR_GATE_SYSTEM)
               and it["kind"] == "qc_factors" for it in items)
    assert all(it["user"].startswith(P.TEMPLATE_CONTEXT["relation"]) for it in items)
    assert P.TEMPLATE_CONTEXT["relation"] not in qc.FACTOR_GATE_SYSTEM

    # gate: every band both promoting and inhibiting, across the effects
    items = g["gate/template"]
    assert len(items) == 3 * NF + 1
    for b in C.FACTOR_BINS:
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

    # evidence: reports on file only
    items = g["evidence/template"]
    assert {it["gold_bands"]["lr"] for it in items} == ALL_FACTOR_LABELS
    assert all(it["system"] == qc.EVIDENCE_FACTOR_GATE_SYSTEM for it in items)
    assert all(it["user"].startswith(P.TEMPLATE_CONTEXT["evidence"]) for it in items)
    assert "evidence-rows/template" not in g


def test_dry_run_plans_without_a_client(capsys, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("dry run built a client")
    monkeypatch.setattr(P, "make_client", boom)
    args = P.parse_args(["--source", "synthetic", "--dry-run"])
    assert args.client_class == P.PRODUCTION_CLIENT and args.model == P.PRODUCTION_MODEL
    out = P.main(["--source", "synthetic", "--dry-run", "--votes", "3"])
    assert out["planned_calls"] == out["items"] * 3
    assert f"planned model calls: {out['items'] * 3}" in capsys.readouterr().out
    out = P.main(["--source", "synthetic", "--dry-run", "--votes", "2",
                  "--repeats", "3", "--families", "credence,gate"])
    assert out["planned_calls"] == (2 * len(MID_CREDENCE_LABELS) + 3 * NF + 1) * 6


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
            assert all(v["pass"] for v in st["bands"].values())
    saved = json.loads((tmp_path / "probe_results.json").read_text())
    assert len(saved["results"]) == len(saved["items"])
    md = (tmp_path / "probe_summary.md").read_text()
    assert "worst items" in md and "BAND MISS" not in md
    assert "Per gold band" in md and "**FAIL**" not in md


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
    for st in summ["relation/template"]["quantities"].values():
        assert st["max_abs_bits"] == 0.0


def test_vote_aggregation():
    # agreeing votes: no spread
    items = P.synthetic_items(["relation"])[:4]
    results = P.probe(LLMClient(mock=P.oracle_stub(items)), items, votes=3, log=None)
    q = P.summarize(results)["relation/template"]["quantities"]["up"]
    assert q["vote_sd_bits"] == 0.0 and q["item_sd_bits"] == 0.0
    # one wild vote per item: the median hides it, the vote columns do not
    items = P.synthetic_items(["credence"])
    calls = Counter()
    base = P.oracle_stub(items)

    def stub(*, kind, schema, system, user):
        calls[user] += 1
        ans = base(kind=kind, schema=schema, system=system, user=user)
        if calls[user] == 1:
            ans = P.CredenceEstimate(probability=1 - ans.probability)
        return ans
    res = P.probe(LLMClient(mock=stub), items, votes=3, workers=1, log=None)
    st = P.summarize(res)["credence/template"]["quantities"]["credence"]
    assert st["max_abs_bits"] == 0.0
    assert st["vote_band_hit_rate"] < 1.0
    # failed votes are recorded, not fatal

    def down(**kw):
        raise RuntimeError("judge down")
    res = P.probe(LLMClient(mock=down), items[:3], votes=2, workers=2, log=None)
    assert all(r["score"] is None and r["errors"] == 2 for r in res)
    assert P.summarize(res)["credence/template"]["failed"] == 3


def test_score_one():
    s = P.score_one("factor", 0.25, 0.125)            # a down factor read stronger
    assert s["err_bits"] == 1.0 and not s["wrong_direction"]
    s = P.score_one("factor", 2.5, 0.8)               # direction flipped
    assert s["wrong_direction"] and not s["band_hit"]
    assert P.score_one("factor", 1.0, 1.3)["band_hit"]   # inside faint of "none"
    assert not P.score_one("factor", 1.0, 2.0)["band_hit"]
    s = P.score_one("prob", 0.27, 0.72)
    assert s["err_bits"] > 0 and s["wrong_direction"] and s["band_steps"] == 2
    # the band verdict uses the gate tolerance
    ok = P.score_one("factor", 4.0, 4.7)                # same band: within, +0.23 b
    far = P.score_one("factor", 4.0, 25.0)              # three bands: outside
    assert ok["within_tol"] and not far["within_tol"]
    assert P.score_one("prob", 0.62, 0.58)["within_tol"]   # credence slack at a band edge
    assert not P.score_one("prob", 0.72, 0.45)["within_tol"]
    v = P._band_verdicts([ok] * 4 + [far])
    assert v["up:substantial"]["within_rate"] == 0.8 and v["up:substantial"]["pass"]
    v = P._band_verdicts([ok] * 3 + [far] * 2)
    assert not v["up:substantial"]["pass"]


def _decorated_run(tmp_path, qc=False):
    """A mock-decorated fixture graph's output folder: the document (and,
    with qc, the call log). Skips without the probability-flow 1.x package."""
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
    res = pipeline.run(client, doc, qc=qc, log=lambda *_: None, seed_topic=pipeline.MOCK_TOPIC)
    (d / pipeline.DOCUMENT_FILE).write_text(res["document"])
    return d, ids(g), json.loads(res["document"])


def test_harvest_document_reads_text_from_decorations(tmp_path):
    d, i, doc = _decorated_run(tmp_path)
    text = (d / "decorated-causal-graph.json").read_text()
    sk = Counter()
    items = P.harvest_document(text, tag="t", skipped=sk)
    g = _by_group(items)
    V = {v["id"]: v for v in doc["variables"]}
    E = {(e["source"], e["target"]): e for e in doc["edges"]}
    dec = lambda x: x["metadata"]["decorations"]                       # noqa: E731
    evid = next(v["id"] for v in doc["variables"] if v.get("evidence_for") == i["E"])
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
    ev = next(it for it in g["evidence/generated"] if it["id"].endswith(f"{evid}->{i['E']}"))
    assert ev["text"] == f"{V[evid]['name']} {dec(E[(i['E'], evid)])['fuzzy']}"
    assert ev["gold"] == {"lr": 3.0} and ev["decoder"] == "ev_factor"
    assert len(g["evidence/template"]) == len(i) - 1                     # H carries none
    assert not any(k.endswith("no generated text") for k in sk)
    assert not any(it["variant"] == "composed" for it in items)        # off by default

    # `composed` probes what a reader of the document sees: the item's
    # description (template + generated text), with no probe-only line
    g = _by_group(P.harvest_document(text, tag="t", variants=("composed",)))
    assert set(g) == {"credence/composed", "relation/composed", "gate/composed",
                      "evidence/composed"}
    rel = next(it for it in g["relation/composed"]
               if it["id"].endswith(f"{i['B']}->{i['H']}"))
    assert rel["text"] == E[(i["B"], i["H"])]["description"]
    assert not any(line in rel["user"] for line in P.TEMPLATE_CONTEXT.values())
    cred = next(it for it in g["credence/composed"] if it["id"].endswith(f":{i['A']}"))
    assert cred["text"] == V[i["A"]]["description"]
    ev = next(it for it in g["evidence/composed"] if it["id"].endswith(f"{evid}->{i['E']}"))
    assert ev["text"] == f"{V[evid]['name']} {E[(i['E'], evid)]['description']}"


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


# ── from test_band_words.py ────────────────────────────────────────────────────────
# Reserved band words (user ruling 2026-10-14): a generated text may use
# its own band's words or none, never another band's. calibration.band_words
# / foreign_band_words, the zero-call qc.band_word_screen and its routes, and
# the writers that state and honour the rule.

def test_band_word_matching():
    """The longest phrase wins, words are whole, every band word and adverb
    is reserved to exactly one band, and a text is held to its own band."""
    assert C.band_words("eases it very slightly, not slightly") == [
        ("very slightly", 0), ("slightly", 0)]
    assert C.band_words("this is very unlikely, unlikely, as likely as not",
                        "credence") == [("very unlikely", 1), ("unlikely", 2),
                                        ("as likely as not", 3)]
    assert C.band_words("Unlikelihood and slight-built men") == []
    assert C.band_words("Lifting the odds MODERATELY") == [("moderately", 2)]
    for i, b in enumerate(C.FACTOR_BINS):
        for v in b[3]:
            assert C.RESERVED_FACTOR_WORDS[v] == i
    assert C.RESERVED_FACTOR_WORDS["substantially"] == 3
    assert C.RESERVED_FACTOR_WORDS["slightly"] == 0
    assert C.RESERVED_CREDENCE_WORDS["probable"] == 4
    moderate = C.factor_band(2.66)
    assert C.foreign_band_words("raising those odds substantially", moderate) == [
        "substantially"]
    assert C.foreign_band_words("raising those odds moderately", moderate) == []
    assert C.foreign_band_words("raising those odds a good deal", moderate) == []
    assert C.factor_band(1.0) is None                     # no change: no band
    assert C.foreign_band_words("leaves them faintly moved", None) == ["faintly"]


def _graph():
    return {
        "nodes": [{"id": "a", "credence": 0.3}, {"id": "b", "credence": 0.5},
                  {"id": "g", "credence": 0.5}],
        "edges": [{"source": "a", "target": "b", "up": 2.66, "down": 1 / 2.66}],
        "gates": [{"node": "g", "source": "a", "target": "b", "up": 1.0,
                   "down": 1.0, "effect": "removed"}],
        "evidence": {"a": {"p_if": 0.6, "p_if_not": 0.3}},      # LR+ 2: weak
    }


GL = {"a": "Claim a holds", "b": "Claim b holds", "g": "Claim g holds"}


def test_screen_holds_each_text_to_its_own_band():
    rel = {("a", "b"): "Should the cause hold, x lifts them moderately. "
                       "Should it not, y lowers them substantially."}
    gates = {("g", "a", "b"): {"if_true": "the odds stand where they are",
                               "if_false": "they ease only slightly"}}
    ev = {"a": {"observation": "a large ledger was found",
                "effect": "the odds rise mildly", "effect_if_absent": ""}}
    blurbs = {"a": "“Claim a holds”: this is very unlikely going in.",
              "b": "“Claim b holds”: as likely as not."}
    fails = qc.band_word_screen(_graph(), GL, rel, gates, ev, blurbs)
    by = {f["item"]: f for f in fails}
    assert set(by) == {"relation", "gate_text", "blurb"}     # evidence: own band
    assert by["relation"]["clauses"] == [
        {"clause": "if_false", "words": ["substantially"], "band": "moderate"}]
    assert by["gate_text"]["clauses"][0]["words"] == ["slightly"]   # removed gate
    assert by["blurb"]["node"] == "a" and by["blurb"]["clauses"][0]["words"] == [
        "very unlikely"]
    assert "moderate" in by["relation"]["note"]
    # the blurb's frame quotes the claim; a band word inside the CLAIM is
    # the claim's own business
    gl = dict(GL, a="A large and very likely debt was owed")
    blurbs = {"a": "“A large and very likely debt was owed”: this is unlikely."}
    assert qc.band_word_screen(_graph(), gl, blurbs=blurbs) == []


def test_issue_targets_for_band_words():
    f = {"check": "band_words", "item": "gate_text", "gate": "g", "source": "a",
         "target": "b", "note": "x"}
    assert pipeline._issue_targets("band_words", f) == [("edge", ("g", "b"))]
    f = {"check": "band_words", "item": "evidence", "node": "a", "note": "x"}
    assert pipeline._issue_targets("band_words", f) == [("evidence", "a")]
    f = {"check": "band_words", "item": "relation", "source": "a", "target": "b"}
    assert pipeline._issue_targets("band_words", f) == [("edge", ("a", "b"))]
    f = {"check": "band_words", "item": "blurb", "node": "a"}
    assert pipeline._issue_targets("band_words", f) == [("node", "a")]


def test_writer_prompts_state_the_rule():
    """Prompt-ruling: user ruling 2026-10-14 (reserved band words)."""
    from nl_wrapper import reasons
    for system in (reasons.EDGE_FACTORS_SYSTEM, reasons.GATE_SYSTEM,
                   reasons.EVIDENCE_SYSTEM, reasons.combined_edge_block()):
        assert "RESERVED STRENGTH WORDS" in system and "substantially" in system
    assert "RESERVED LIKELIHOOD WORDS" in reasons.CREDENCE_SYSTEM


def test_blurb_fallback_lands_the_claims_own_band():
    """Regression (r3 lighthouse run, 2026-10-15): a blurb that fails
    validation twice falls back to a template, which read the retired
    `prior` field and so said "as likely as not" for every claim. It
    reads the claim's starting credence."""
    from types import SimpleNamespace

    from nl_wrapper import reasons
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import BlurbList, NodeBlurb
    g = {"nodes": [{"id": "n6", "credence": 0.3}], "edges": []}
    gl = {"n6": "The salary line was struck out of the estimates"}

    def stub(kind, schema, system, user):        # never says "this"
        return BlurbList(blurbs=[NodeBlurb(node_id="n6",
                                             blurb="probably not, going in")])

    out = reasons.claim_blurb(LLMClient(mock=stub), g, "n6", gl,
                              SimpleNamespace(world="w", tone="t"), internal=set())
    core = reasons.strip_blurb_frame(out["n6"], gl["n6"])
    assert "unlikely" in core and "as likely as not" not in core
    assert qc.band_word_screen(g, gl, blurbs=out) == []


@pytest.mark.parametrize("assembled, want", [
    (lambda R: R.evidence_effect_sentence("given this, the odds fall mildly"),
     "Given this, the odds fall mildly."),
    (lambda R: R.evidence_effect_sentence("the odds rise", "Had it not been so, they fall"),
     "Given this, the odds rise. Had it not been so, they fall."),
    (lambda R: R.assemble_factor_relation("Should the cause hold, x lifts them",
                                          "should it not, y lowers them"),
     "Should the cause hold, x lifts them. Should it not, y lowers them."),
    (lambda R: R.assemble_gate_relation("“C”", "while “G” holds, should “C” hold, "
                                        "it lifts them", "it eases them", gate_q="“G”"),
     "While “G” holds, should “C” hold, it lifts them. Should it not, it eases them."),
    (lambda R: R.assemble_gate_relation("“C”", "while the gate holds, should “C” hold, "
                                        "it lifts them", "it eases them", gate_q="“G”"),
     "While “G” holds, should “C” hold, it lifts them. Should it not, it eases them."),
    (lambda R: R.evidence_effect_sentence("given that the log is kept, odds rise"),
     "Given this, given that the log is kept, odds rise."),      # not a frame
])
def test_a_frame_the_writer_repeats_is_not_doubled(assembled, want):
    """Regression (r3 lighthouse run, 2026-10-15): six evidence texts read
    "Given this, given this, …" — the writer opened its clause with the
    frame the assembler adds."""
    from nl_wrapper import reasons
    assert assembled(reasons) == want


def test_blurb_problems_name_the_broken_rule():
    from nl_wrapper import reasons
    assert reasons.blurb_problems("Keepers rarely do; this is unlikely going in.",
                                  "The salary line was struck") == []
    (p,) = reasons.blurb_problems("probably not, going in", "The salary line was struck")
    assert '"this"' in p and "band word" in p
    assert reasons.blurb_problems("", "x") == ["no blurb was returned"]
    claim = "The relief tender filled the station oil cask to its gauged mark"
    assert any("copies" in p for p in reasons.blurb_problems(
        "this — the relief tender filled the station oil cask to its gauged mark", claim))


# ── from test_ranking.py ───────────────────────────────────────────────────────────
# The link-ranking judge (nl_wrapper.ranking) and its measurement tool
# (tools/measure_ranking.py): sets, prompts, scoring, an offline run.
# Needs the probability-flow 1.x package for the document tests.

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _read():
    """A minimal decorated.read-shaped record: claim T with three causes
    (a 2.0 b, b 1.2 b, c 1.0 b) and claim a with one outcome."""
    nodes = {k: {"proposition": f"Claim {k} holds", "in": [], "out": []}
             for k in ("t", "a", "b", "c")}
    edges = {}
    for eid, s, up, down in (("e1", "a", 2.0, 0.5), ("e2", "b", 0.66, 1.52),
                             ("e3", "c", 1.41, 0.71)):
        edges[eid] = {"source": s, "target": "t", "up": up, "down": down,
                      "relation": f"Should the cause hold, {s} acts."}
        nodes[s]["out"].append(eid)
        nodes["t"]["in"].append(eid)
    return {"nodes": nodes, "edges": edges}


def test_sets_rank_by_separation_either_direction():
    (rs,) = ranking.ranking_sets(_read())
    assert (rs["node"], rs["side"]) == ("t", "causes")
    assert [lk["other"] for lk in rs["links"]] == ["a", "b", "c"]   # inhibit b counts
    gaps = {(a, b): round(g, 2) for a, b, g in rs["pairs"]}
    assert gaps[("e1", "e3")] == pytest.approx(1.0, abs=0.02)
    assert gaps[("e2", "e3")] < ranking.MIN_GAP_BITS                 # reported, not scored
    # no set without a scored pair
    r = _read()
    r["edges"]["e1"].update(up=1.45, down=0.70)
    r["edges"]["e2"].update(up=0.69, down=1.45)
    assert ranking.ranking_sets(r) == []


def test_modes_show_what_they_name_and_votes_rotate():
    r = _read()
    (rs,) = ranking.ranking_sets(r)
    firsts = {ranking.ranking_user(rs, r, "claims", vote=v)[1]["A"] for v in range(3)}
    assert firsts == {"e1", "e2", "e3"}
    claims, _ = ranking.ranking_user(rs, r, "claims")
    text, _ = ranking.ranking_user(rs, r, "text")
    tmpl, _ = ranking.ranking_user(rs, r, "template")
    assert "Account on file" not in claims and "Should the cause hold" in text
    assert "Taking" in tmpl and "Should the cause hold" not in tmpl
    assert "possible causes" in claims


def test_score_counts_inversions_on_scored_pairs_only():
    r = _read()
    (rs,) = ranking.ranking_sets(r)
    _, labels = ranking.ranking_user(rs, r, "claims")
    lab = {e: k for k, e in labels.items()}
    right = ranking.score(rs, [lab["e1"], lab["e2"], lab["e3"]], labels)
    assert (right["scored"], right["inverted"]) == (2, 0)
    wrong = ranking.score(rs, [lab["e3"], lab["e1"], lab["e2"]], labels)
    assert wrong["inverted"] == 1               # e1 below e3; e2 below e3 is unscored
    assert [p for p in wrong["pairs"] if p["inverted"]] == [
        p for p in wrong["pairs"] if (p["stronger"], p["weaker"]) in
        {("e1", "e3"), ("e2", "e3")}]
    assert ranking.score(rs, [lab["e1"], lab["e2"]], labels) is None   # a label missing
    assert ranking.score(rs, ["a.", "b", "c"], labels) is not None     # loose labels read


def test_tool_runs_offline_with_an_oracle(tmp_path):
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build

    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None, seed_topic=pipeline.MOCK_TOPIC)
    path = tmp_path / "decorated-causal-graph.json"
    path.write_text(res["document"])
    sys.path.insert(0, str(TOOLS))
    import measure_ranking
    report = measure_ranking.main(["--document", str(tmp_path), "--mock", "--votes", "2",
                                   "-o", str(tmp_path / "out")])
    if report.get("planned_calls") == 0:
        pytest.skip("fixture has no claim with a scored pair")
    for m in ranking.MODES:
        r = report["summary"]["modes"][m]
        assert r["unusable"] == 0 and r["inverted"] == 0 and r["scored_pair_votes"] > 0
    assert (tmp_path / "out" / "ranking_summary.md").is_file()
