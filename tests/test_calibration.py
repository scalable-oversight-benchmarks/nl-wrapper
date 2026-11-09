"""Calibration: band words and the link ranking.

Sections, one per former test file: test_band_words.py, test_ranking.py."""
import sys
from pathlib import Path

import pytest

from nl_wrapper import calibration as C
from nl_wrapper import pipeline, qc, ranking
from nl_wrapper.client import LLMClient
from nl_wrapper.document import issue_targets
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock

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
    # every band word is its own band's, and no other band's
    wrong = [(v, i) for i, b in enumerate(C.FACTOR_BINS) for v in b[3]
             if C.band_words(v) != [(v.lower(), i)]
             or C.foreign_band_words(v, i) or not C.foreign_band_words(v, 0 if i else 1)]
    assert not wrong, wrong
    assert C.band_words("substantially") == [("substantially", 3)]
    assert C.band_words("slightly") == [("slightly", 0)]
    assert C.band_words("probable", "credence") == [("probable", 4)]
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
                "effect": "the odds rise mildly"}}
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
    assert issue_targets("band_words", f) == [("edge", ("g", "b"))]
    f = {"check": "band_words", "item": "evidence", "node": "a", "note": "x"}
    assert issue_targets("band_words", f) == [("evidence", "a")]
    f = {"check": "band_words", "item": "relation", "source": "a", "target": "b"}
    assert issue_targets("band_words", f) == [("edge", ("a", "b"))]
    f = {"check": "band_words", "item": "blurb", "node": "a"}
    assert issue_targets("band_words", f) == [("node", "a")]


def test_blurb_fallback_lands_the_claims_own_band():
    """Regression (r3 lighthouse run, 2026-10-15): a blurb that fails
    validation twice falls back to a template, which read the retired
    `prior` field and so said "as likely as not" for every claim. It
    reads the claim's starting credence."""
    from types import SimpleNamespace

    from nl_wrapper import reasons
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


FRAME_CASES = [
    ("evidence-own-frame",
     lambda R: R.evidence_effect_sentence("given this, the odds fall mildly"),
     "Given this, the odds fall mildly."),
    ("evidence-with-counterfactual",
     lambda R: R.evidence_effect_sentence("the odds rise", "Had it not been so, they fall"),
     "Given this, the odds rise. Had it not been so, they fall."),
    ("factor-relation",
     lambda R: R.assemble_factor_relation("Should the cause hold, x lifts them",
                                          "should it not, y lowers them"),
     "Should the cause hold, x lifts them. Should it not, y lowers them."),
    ("gate-relation-named-gate",
     lambda R: R.assemble_gate_relation("“C”", "while “G” holds, should “C” hold, "
                                        "it lifts them", "it eases them", gate_q="“G”"),
     "While “G” holds, should “C” hold, it lifts them. Should it not, it eases them."),
    ("gate-relation-the-gate",
     lambda R: R.assemble_gate_relation("“C”", "while the gate holds, should “C” hold, "
                                        "it lifts them", "it eases them", gate_q="“G”"),
     "While “G” holds, should “C” hold, it lifts them. Should it not, it eases them."),
    ("given-that-is-not-a-frame",                                # not a frame: joined
     lambda R: R.evidence_effect_sentence("given that the log is kept, odds rise"),
     "Given this, and given that the log is kept, odds rise."),
    ("given-a-is-not-a-frame",
     lambda R: R.evidence_effect_sentence("Given a book that marks lots, odds rise"),
     "Given this, and given a book that marks lots, odds rise."),
    ("repairing-twice-is-once",
     lambda R: R.evidence_effect_sentence(R.effect_clause("given that it is kept, odds rise")),
     "Given this, and given that it is kept, odds rise."),
]


def test_a_frame_the_writer_repeats_is_never_doubled():
    """Regression (r3 lighthouse run, 2026-10-15): six evidence texts read
    "Given this, given this, …" — the writer opened its clause with the
    frame the assembler adds."""
    from nl_wrapper import reasons
    wrong = {cid: {"got": got, "want": want} for cid, assembled, want in FRAME_CASES
             if (got := assembled(reasons)) != want}
    assert not wrong, wrong


def test_blurb_problems_name_the_broken_rule():
    from nl_wrapper import reasons
    assert reasons.blurb_problems("Keepers rarely do; this is unlikely going in.",
                                  "The salary line was struck") == []
    (p,) = reasons.blurb_problems("probably not, going in", "The salary line was struck")
    # no stock ending suggested (G9 MSG-35)
    assert '"this"' in p and "band word" not in p
    assert reasons.blurb_problems("", "x") == ["no starting-credence text was returned"]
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


def test_the_ranking_sets_their_prompts_and_their_score():
    """Sets rank a claim's links by separation in either direction (an
    inhibiting link counts) and exist only with a scored pair; each mode
    shows what it names and the votes rotate the order; the score counts
    inversions on scored pairs only."""
    r = _read()
    (rs,) = ranking.ranking_sets(r)
    assert (rs["node"], rs["side"]) == ("t", "causes")
    assert [lk["other"] for lk in rs["links"]] == ["a", "b", "c"]   # inhibit b counts
    gaps = {(a, b): round(g, 2) for a, b, g in rs["pairs"]}
    assert gaps[("e1", "e3")] == pytest.approx(1.0, abs=0.02)
    assert gaps[("e2", "e3")] < ranking.MIN_GAP_BITS                 # reported, not scored
    flat = _read()                                  # no set without a scored pair
    flat["edges"]["e1"].update(up=1.45, down=0.70)
    flat["edges"]["e2"].update(up=0.69, down=1.45)
    assert ranking.ranking_sets(flat) == []
    # the modes
    firsts = {ranking.ranking_user(rs, r, "claims", vote=v)[1]["A"] for v in range(3)}
    assert firsts == {"e1", "e2", "e3"}
    claims, _ = ranking.ranking_user(rs, r, "claims")
    text, _ = ranking.ranking_user(rs, r, "text")
    tmpl, _ = ranking.ranking_user(rs, r, "template")
    assert "Account on file" not in claims and "Should the cause hold" in text
    assert "Taking" in tmpl and "Should the cause hold" not in tmpl
    assert "possible causes" in claims
    # the score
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

    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None, seed_topic=MOCK_TOPIC)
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
