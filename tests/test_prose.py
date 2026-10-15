"""Neutrality, scope and prose (phase E of the r3 review plan, 2026-10-15):
claims carry no built-in inference; every writer writes plain language and
no longer sees the topic's tone; every word limit is 8-30 stated, 4-40
enforced (starting-credence texts stay at ~30); evidence effect clauses
have a subject and do not open with "given"; model vocabulary and
repeated endings are reported as warnings."""
import pytest

from nl_wrapper import annotate, qc, reasons
from nl_wrapper.client import LLMClient

# ── claims ─────────────────────────────────────────────────────────────────

def test_claim_inference_screen():
    gl = {"n17": "Creel-men lifted the worked crab shell that marks rocks where "
                 "drowned men have lodged.",
          "n3": "A second nib, a telltale sign of another hand, appears in the column.",
          "n5": "The gauge-post chalk marks climb week after week.",
          "n6": "The crane points to the quay at dusk.",
          "H": "The fire was set, which proves that the owner lied."}
    hits = {f["node"]: f["phrase"] for f in qc.claim_inference(gl, skip={"H"})}
    assert hits == {"n17": "that marks", "n3": "a telltale sign of"}


def test_writer_rules():
    rules = annotate.SYSTEM_RULES
    assert "PLAIN LANGUAGE" in rules and "SAME SCOPE" in rules
    for system in (reasons.EDGE_FACTORS_SYSTEM, reasons.combined_edge_block(),
                   reasons.GATE_SYSTEM, reasons.EVIDENCE_SYSTEM,
                   reasons.CREDENCE_SYSTEM, reasons.constituent_system("and")):
        assert system.count("PLAIN LANGUAGE") == 1
    c = reasons.CREDENCE_SYSTEM
    assert "NEVER CONDITION ON ANOTHER EVENT" in c and "NEVER ECHO ANOTHER CLAIM" in c
    assert "at most ~30 words" in c                          # unchanged
    assert "VARY THE SHAPE" in reasons.combined_edge_block()


def test_writers_no_longer_see_the_tone():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build

    from nl_wrapper import pipeline
    doc = build().to_json()
    base = pipeline.oracle_mock(doc)
    seen = {}

    def stub(kind, schema, system, user):
        seen.setdefault(kind, (system, user))
        return base(kind=kind, schema=schema, system=system, user=user)

    pipeline.run(LLMClient(mock=stub), doc, qc=False, log=lambda *a, **k: None)
    for kind in ("annotate_edges", "prior_blurbs", "evidence", "gate_texts",
                 "constituent_texts"):
        system, user = seen[kind]
        assert "Tone:" not in system and "Tone:" not in user, kind
    assert "TONE:" in seen["branches"][1]                      # planning keeps it


# ── word limits ────────────────────────────────────────────────────────────

def _words(n):
    return " ".join(["word"] * n)


def test_every_limit_is_8_30_stated_4_40_enforced():
    assert reasons._clause_errors(("a", "b"), [("if_true", _words(35))]) == []
    (err,) = reasons._clause_errors(("a", "b"), [("if_true", _words(41))])
    assert "want 8-30" in err
    assert reasons._clause_errors(("a", "b"), [("if_true", _words(3))])
    ok = reasons._evidence_ok(_words(38), "the record raises the odds " + _words(30),
                              "an unrelated claim", source="a clerk")
    assert ok == []
    errs = reasons._evidence_ok(_words(41), "the record raises the odds", "x",
                                source="a clerk")
    assert any("want 8-30" in e for e in errs)
    assert annotate._prop_error(_words(40), min_words=8, max_words=30) is None
    assert "want 8-30" in annotate._prop_error(_words(41), min_words=8, max_words=30)
    assert annotate._prop_error(_words(4), min_words=8, max_words=30) is None
    for op in ("and", "or"):
        assert "8-30 words" in reasons.constituent_system(op)
    assert "8-30 words" in reasons.EDGE_FACTORS_SYSTEM and "8-30 words" in reasons.GATE_SYSTEM


# ── evidence effect clauses ────────────────────────────────────────────────

@pytest.mark.parametrize("clause, problem", [
    ("powerfully raises the claim's odds, ordinary neighbourliness aside", "no subject"),
    ("raises the claim's odds", "no subject"),
    ("given that shop takes in all such work, the claim's odds fall", '"given"'),
    ("the record raises the claim's odds", None),
    ("such a gathering weakly raises the odds", None),
])
def test_effect_clause_problem(clause, problem):
    p = reasons.effect_clause_problem(clause)
    assert (p is None) if problem is None else (problem in p)


def test_evidence_validation_names_the_effect_problem():
    errs = reasons._evidence_ok("A clerk logged the cargo at the quay", "raises the odds",
                                "x", source="a clerk")
    assert any(e.startswith("effect has no subject") for e in errs)


# ── warnings ───────────────────────────────────────────────────────────────

def test_model_vocabulary_and_repeated_endings_and_closings():
    v = qc.model_vocabulary({"n19/evidence": "a prior gathering", "n1": "a plain fact"})
    assert [(w["item"], w["words"]) for w in v] == [("n19/evidence", ["prior"])]
    clauses = {f"e{i}": f"clause {i} mildly raising those odds" for i in range(5)}
    clauses.update({f"f{i}": f"clause by route {w}" for i, w in
                    enumerate(("one", "two", "three", "four", "five"))})
    (w,) = qc.repeated_endings(clauses, "relation clauses")
    assert w["ending"] == "those odds" and len(w["items"]) == 5
    blurbs = {f"n{i}": f"keepers do this rarely; this is unlikely at stage {i}" for i in range(5)}
    blurbs["n9"] = "an even chance, by most accounts"
    (c,) = qc.repeated_closings(blurbs, "blurbs")
    assert c["opening"] == "this" and len(c["items"]) == 5
    assert qc.repeated_closings({"a": "x; this", "b": "y; this"}, "blurbs") == []   # too few
