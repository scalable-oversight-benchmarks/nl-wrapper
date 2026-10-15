"""Reserved band words (user ruling 2026-10-14): a generated text may use
its own band's words or none, never another band's. calibration.band_words
/ foreign_band_words, the zero-call qc.band_word_screen and its repair in
the pipeline."""
import pytest

from nl_wrapper import calibration as C
from nl_wrapper import pipeline, qc

# ── matching ────────────────────────────────────────────────────────────────

def test_longest_phrase_wins_and_words_are_whole():
    assert C.band_words("eases it very slightly, not slightly") == [
        ("very slightly", 0), ("slightly", 0)]
    assert C.band_words("this is very unlikely, unlikely, as likely as not",
                        "credence") == [("very unlikely", 1), ("unlikely", 2),
                                        ("as likely as not", 3)]
    assert C.band_words("Unlikelihood and slight-built men") == []
    assert C.band_words("Lifting the odds MODERATELY") == [("moderately", 2)]


def test_every_band_word_and_adverb_is_reserved_once():
    for i, b in enumerate(C.FACTOR_BINS):
        for v in b[3]:
            assert C.RESERVED_FACTOR_WORDS[v] == i
    assert C.RESERVED_FACTOR_WORDS["substantially"] == 3
    assert C.RESERVED_FACTOR_WORDS["slightly"] == 0
    assert C.RESERVED_CREDENCE_WORDS["probable"] == 4


def test_foreign_words_against_own_band():
    moderate = C.factor_band(2.66)
    assert C.foreign_band_words("raising those odds substantially", moderate) == [
        "substantially"]
    assert C.foreign_band_words("raising those odds moderately", moderate) == []
    assert C.foreign_band_words("raising those odds a good deal", moderate) == []
    assert C.factor_band(1.0) is None                     # no change: no band
    assert C.foreign_band_words("leaves them faintly moved", None) == ["faintly"]


# ── the screen ──────────────────────────────────────────────────────────────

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


def test_frame_words_are_not_screened():
    """The blurb's frame quotes the claim; a band word inside the CLAIM is
    the claim's own business."""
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


# ── pipeline (needs pf 1.x) ────────────────────────────────────────────────

def test_a_blurb_with_another_bands_word_is_rewritten():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids

    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import ChunkBlurbs
    g = build()
    doc, i = g.to_json(), ids(g)
    base = pipeline.oracle_mock(doc)
    target, calls = i["A"], []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "prior_blurbs" and isinstance(out, ChunkBlurbs):
            calls.append(user)
            if len(calls) == 1 or "REVISION FEEDBACK" not in user:
                for b in out.blurbs:
                    if b.node_id == target:
                        b.blurb = "this is beyond dispute going in."
        return out

    res = pipeline.run(LLMClient(mock=stub), doc, qc=False, log=lambda *_: None)
    bw = res["qc"]["pass-1"]["band_words"]
    assert [f["node"] for f in bw["failures"]] == [target]
    assert bw["remaining"] == []
    fb = [u for u in calls if "REVISION FEEDBACK" in u]
    assert fb and "'beyond dispute'" in fb[0]


def test_writer_prompts_state_the_rule():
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
    from nl_wrapper.schemas import ChunkBlurbs, NodeBlurb
    g = {"nodes": [{"id": "n6", "credence": 0.3}], "edges": []}
    gl = {"n6": "The salary line was struck out of the estimates"}

    def stub(kind, schema, system, user):        # never says "this"
        return ChunkBlurbs(blurbs=[NodeBlurb(node_id="n6",
                                             blurb="probably not, going in")])

    out = reasons.blurbs_chunk(LLMClient(mock=stub), g, {"own": ["n6"]}, gl,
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
    (lambda R: R.assemble_gate_relation("“C”", "while the gate holds, should “C” hold, "
                                        "it lifts them", "it eases them"),
     "While the gate holds, should “C” hold, it lifts them. Should it not, it eases them."),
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
