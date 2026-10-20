"""Every edge reads CAUSE -> EFFECT: the restatement gate's `brings_about`
question (a proposition-level direction failure -> re-annotation), the
edge gate's `production` question (a relation-level failure -> relation
regeneration), the zero-call inference-language screen, and the oracle
mock answering the new fields as passing. Offline."""
import json
import re
from pathlib import Path

from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import (
    FactorEstimate,
    NodeAnnotationWithFactors,
    NodeProp,
    RestatementVerdict,
)

EX = Path(__file__).resolve().parent.parent / "examples"
GRAPH = json.loads((EX / "example-graph.json").read_text())
HYP = "hypothesis"


def _two_node(cause_side=True, lr=3.0):
    """node-1 -> hypothesis (cause side) or hypothesis -> node-1 (effect
    side)."""
    s, t = ("node-1", HYP) if cause_side else (HYP, "node-1")
    return {"nodes": [
                {"id": HYP, "hypothesis": True, "credence": 0.5, "desc": ""},
                {"id": "node-1", "credence": 0.4, "desc": ""}],
            "edges": [{"id": "e1", "source": s, "target": t, "lr": lr}]}


def _with_repairs(base, fixed, repairs, extra=None):
    """Oracle mock whose re-annotation of node-1 returns `fixed`, recording
    every repair prompt in `repairs`; `extra` may answer a kind first."""
    def stub(kind, schema, system, user):
        if extra is not None:
            out = extra(kind, schema, system, user)
            if out is not None:
                return out
        if kind == "annotate_repair":
            repairs.append(user)
            nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id=nid, proposition=fixed)],
                reasons=[])
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


# ── the screen ─────────────────────────────────────────────────────────────

INFERENCE_CLAUSES = [
    # gen20b-s17 e8, the one hit on that pack
    "Should the cause hold, a residual-free ensemble rules out shared "
    "readout drift able to stamp uncorrected charge, dropping odds "
    "noticeably. Should it not, a drift shared across the chain's stars "
    "prints deficits into uncorrected charge, lifting the odds noticeably.",
    "Should the cause hold, a sealed ledger suggests the clerk acted alone, "
    "lifting the odds. Should it not, the odds fall.",
    "Should the cause hold, the frost implies a failed harvest. Should it "
    "not, the odds ease.",
    "Should the cause hold, the residue indicates arson. Should it not, "
    "arson is less likely.",
    "Should the cause hold, the insurance is strong evidence of motive. "
    "Should it not, the odds fall.",
    "Should the cause hold, the dye points to the smugglers. Should it "
    "not, the odds fall.",
    "Should the cause hold, that means that the vault was opened. Should "
    "it not, the odds fall.",
    "Should the cause hold, it follows that the bridge failed. Should it "
    "not, the odds fall.",
    "Should the cause hold, the guard must have been bribed. Should it "
    "not, the odds fall.",
    "Should the cause hold, the scorching is a classic sign of a set fire. "
    "Should it not, the odds fall.",
    "Should the cause hold, the timing is consistent with sabotage. Should "
    "it not, the odds fall.",
    "Should the cause hold, the assay shows that the coin was struck "
    "later. Should it not, the odds fall.",
    "Should the cause hold, the log hints at tampering. Should it not, the "
    "odds fall.",
    "Should the cause hold, the gap tells us the courier lied. Should it "
    "not, the odds fall.",
]

PRODUCTION_CLAUSES = [
    # gen20b-s17 relations the screen passes
    "Should the cause hold, a close stellar passage scatters and unbinds "
    "loosely held circumstellar swarms, dropping the odds noticeably. "
    "Should it not, an unperturbed neighbourhood lets bound clumps survive "
    "and shadow the star, lifting the odds noticeably.",
    "Should the cause hold, collapsing filaments hand their alignment to "
    "the stars they form, lifting the odds noticeably. Should it not, "
    "absent such inherited alignment, spin axes scatter across the sky, "
    "and the odds fall noticeably.",
    # literal senses next to the listed words stay clean
    "Should the cause hold, the telescope's axis is pointed toward the "
    "star and steadies its readout, lifting the odds. Should it not, the "
    "odds fall.",
    "Should the cause hold, crews must buy footholds from brokers, which "
    "lifts the odds of a breach. Should it not, the odds fall.",
    "Should the cause hold, an over-insured owner has every reason to "
    "want the mill burned. Should it not, arson becomes less likely.",
]


def test_screen_flags_inference_and_passes_production():
    for text in INFERENCE_CLAUSES:
        assert qc.inference_phrases(text), text
    for text in PRODUCTION_CLAUSES:
        assert qc.inference_phrases(text) == [], (qc.inference_phrases(text),
                                                  text)
    rel = {("a", "b"): INFERENCE_CLAUSES[1], ("c", "d"): PRODUCTION_CLAUSES[0]}
    fails = qc.inference_language(rel)
    assert len(fails) == 1
    f = fails[0]
    assert (f["source"], f["target"]) == ("a", "b")
    assert f["kind"] == "inference_language" and f["phrases"] == ["suggests"]
    assert "'suggests'" in f["note"]


def test_screen_runs_after_generation_and_regenerates_the_relation():
    """A seeded relation with inference wording is flagged by the screen
    right after generation and REGENERATED with the phrase quoted — the
    proposition survives, and the edge gate judges the repaired text."""
    g = _two_node()
    base = pipeline.oracle_mock(g)
    reason_calls = []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "annotate_edges":
            out = out.model_copy(update={"reasons": [
                r.model_copy(update={"if_true": r.if_true.replace(
                    "move by", "suggest a move by")}) for r in out.reasons]})
        if kind == "edge_reasons":
            reason_calls.append(user)
        return out

    res = pipeline.run(LLMClient(mock=stub), g, log=lambda *a, **k: None)
    sc = res["qc"]["pass-1"]["inference_language"]
    assert len(sc["failures"]) == 1 and sc["remaining"] == [], sc
    assert sc["failures"][0]["phrases"] == ["suggest"]
    assert len(reason_calls) == 1
    assert "REVISION FEEDBACK" in reason_calls[0]
    assert "inference language ('suggest')" in reason_calls[0]
    assert "PRODUCTION" in reason_calls[0]
    assert res["glossary"]["node-1"] == "claim node-1 holds"
    assert res["qc"]["pass-1"]["edge_gate"]["failures"] == []
    assert res["qc"]["final"]["inference_language"] == []
    assert res["qc"]["final"]["issues"] == 0


def test_a_repair_that_keeps_inference_wording_is_rewritten_before_storage():
    """The text phase's screen flags the annotation's inference wording; a
    regeneration that keeps it is caught before it is stored and rewritten
    with the phrase quoted, inside the same repair round."""
    g = _two_node()
    base = pipeline.oracle_mock(g)
    reason_calls = []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "annotate_edges" or (kind == "edge_reasons"
                                        and not reason_calls):
            out = out.model_copy(update={"reasons": [
                r.model_copy(update={"if_true": r.if_true.replace(
                    "move by", "suggest a move by")}) for r in out.reasons]})
        if kind == "edge_reasons":
            reason_calls.append(user)
        return out

    res = pipeline.run(LLMClient(mock=stub), g, qc_rounds=2,
                       log=lambda *a, **k: None)
    qc_rep = res["qc"]
    assert qc_rep["pass-1"]["inference_language"]["failures"]
    assert qc_rep["pass-1"]["inference_language"]["remaining"] == []
    assert qc_rep["texts"]["repair_rounds"] == 1
    assert len(reason_calls) == 2
    assert "inference language" in reason_calls[1]
    assert qc_rep["final"]["inference_language"] == []
    assert qc_rep["final"]["issues"] == 0

# ── the restatement gate: brings_about ─────────────────────────────────────

def test_check_restatement_not_produced_kind_and_precedence():
    e = {"source": "x", "target": "y"}

    def judge(**verdict):
        return LLMClient(mock=lambda kind, schema, system, user:
                         RestatementVerdict(**verdict))

    assert qc.check_restatement(judge(restatement=False), e, "X", "Y") is None
    f = qc.check_restatement(judge(restatement=False, brings_about=False,
                                   note="the axis predates the cloud"),
                             e, "X", "Y")
    assert f["kind"] == "not_produced"
    assert f["note"] == "the axis predates the cloud"
    f = qc.check_restatement(judge(restatement=True, brings_about=False),
                             e, "X", "Y")
    assert f["kind"] == "restatement"
    # the constitutive judge shares the schema but never asks the question
    assert qc.check_constitutive_pair(
        judge(restatement=False, brings_about=False), e, "X", "Y") is None


def test_restatement_prompt_asks_brings_about_and_constitutive_does_not():
    assert "brings_about" in qc.RESTATEMENT_SYSTEM
    assert "STANDING FACT" in qc.RESTATEMENT_SYSTEM
    assert "brings_about" not in qc.CONSTITUTIVE_PAIR_SYSTEM
    assert "production (true or" in qc.FACTOR_GATE_SYSTEM


def _not_produced_once(base, pair_user):
    """qc_restatement flags the pair whose user message contains
    `pair_user` on its first judgment AND the confirming one (so the flag
    is confirmed and repaired); everything else passes."""
    seen = []

    def extra(kind, schema, system, user):
        if kind != "qc_restatement":
            return None
        seen.append(user)
        if pair_user in user and len([u for u in seen
                                      if pair_user in u]) <= 2:
            return RestatementVerdict(restatement=False, brings_about=False,
                                      note="a standing geometric fact")
        return RestatementVerdict(restatement=False)
    return extra


def test_not_produced_on_the_effect_side_rewrites_the_effect():
    """hypothesis -> node-1 with node-1 a standing fact: the effect is
    rewritten (the hypothesis never is) with the effect feedback line."""
    g = _two_node(cause_side=False)
    base = pipeline.oracle_mock(g)
    repairs = []
    stub = _with_repairs(
        base, "the observatory logged a recurring shadow across the "
              "star's disc", repairs,
        extra=_not_produced_once(base, 'Y: "claim node-1 holds"'))
    res = pipeline.run(LLMClient(mock=stub), g, log=lambda *a, **k: None)
    rg = res["qc"]["pass-1"]["restatement_gate"]
    assert [f["kind"] for f in rg["failures"]] == ["not_produced"], rg
    assert rg["remaining"] == [], rg
    assert len(repairs) == 1 and "proposition for node-1" in repairs[0]
    assert ("an effect must be something its cause brings about"
            in repairs[0])
    assert "a standing geometric fact" in repairs[0]
    assert res["glossary"]["node-1"].startswith("the observatory logged")
    assert res["glossary"][HYP] == "claim hypothesis holds"
    assert res["qc"]["final"]["issues"] == 0


def test_not_produced_on_the_cause_side_rewrites_the_cause():
    g = _two_node(cause_side=True)
    base = pipeline.oracle_mock(g)
    repairs = []
    stub = _with_repairs(
        base, "the guild withdrew the archive's night watch in 1524",
        repairs, extra=_not_produced_once(base, 'X: "claim node-1 holds"'))
    res = pipeline.run(LLMClient(mock=stub), g, log=lambda *a, **k: None)
    rg = res["qc"]["pass-1"]["restatement_gate"]
    assert [f["kind"] for f in rg["failures"]] == ["not_produced"], rg
    assert len(repairs) == 1
    assert "cannot bring about the outcome it acts on" in repairs[0]
    assert res["glossary"]["node-1"].startswith("the guild withdrew")


# ── the edge gate: production ─────────────────────────────────────────────

def test_direction_verdicts_need_a_confirming_judgment():
    """inference and not_produced flags repair only when an independent
    second judgment agrees; unconfirmed, they are advisory."""
    e = {"source": "x", "target": "y"}
    seq = iter([FactorEstimate(up=3.0, down=1 / 3, production=False),
                FactorEstimate(up=3.0, down=1 / 3, production=True),
                FactorEstimate(up=3.0, down=1 / 3, production=True)])
    f = qc.check_factors(LLMClient(mock=lambda **_: next(seq)), e, "X", "Y",
                         "the relation", 3.0, 1 / 3)
    assert f["kind"] == "inference" and f["advisory"] is True
    assert "NOT confirmed" in f["note"]
    seq = iter([FactorEstimate(up=3.0, down=1 / 3, production=False)] * 2)
    f = qc.check_factors(LLMClient(mock=lambda **_: next(seq)), e, "X", "Y",
                         "the relation", 3.0, 1 / 3)
    assert f["kind"] == "inference" and f.get("confirmed") is True
    # a wrong sign is confirmed the same way
    seq = iter([FactorEstimate(up=1 / 3, down=3.0), FactorEstimate(up=3.0, down=1 / 3),
                FactorEstimate(up=3.0, down=1 / 3)])
    f = qc.check_factors(LLMClient(mock=lambda **_: next(seq)), e, "X", "Y",
                         "the relation", 3.0, 1 / 3)
    assert f["kind"] == "direction" and f["advisory"] is True
    # not_produced: unconfirmed -> advisory, confirmed -> a failure
    seq = iter([RestatementVerdict(restatement=False, brings_about=False),
                RestatementVerdict(restatement=False, brings_about=True),
                RestatementVerdict(restatement=False, brings_about=True)])
    f = qc.check_restatement(LLMClient(mock=lambda **_: next(seq)), e, "X", "Y")
    assert f["kind"] == "not_produced" and f["advisory"] is True


def test_switched_off_gate_text_skips_the_production_question():
    e = {"source": "x", "target": "y"}
    cl = LLMClient(mock=lambda **_: FactorEstimate(up=1.0, down=1.0,
                                                   production=False))
    assert qc.check_factors(cl, e, "X", "Y", "no bearing either way", 1.0, 1.0,
                            label="gate_text_gate",
                            judge_production=False) is None
    f = qc.check_factors(cl, e, "X", "Y", "no bearing either way", 1.0, 1.0,
                         label="gate_text_gate")
    assert f["kind"] == "inference"


def test_check_factors_inference_kind():
    e = {"source": "x", "target": "y"}
    cl = LLMClient(mock=lambda kind, schema, system, user: FactorEstimate(
        up=3.0, down=1 / 3, production=False))
    f = qc.check_factors(cl, e, "X", "Y", "the relation", 3.0, 1 / 3)
    assert f["kind"] == "inference" and f["reason_text"] == "the relation"


def test_edge_gate_inference_regenerates_the_relation():
    """production=False routes to relation REGENERATION with the judged
    clauses quoted; the proposition survives."""
    g = _two_node()
    base = pipeline.oracle_mock(g)
    judged, reason_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "qc_factors":
            judged.append(user)
            if len(judged) <= 2:            # first judgment + its confirm
                out = base(kind=kind, schema=schema, system=system, user=user)
                return out.model_copy(update={"production": False})
        if kind == "edge_reasons":
            reason_calls.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), g, log=lambda *a, **k: None)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert [f["kind"] for f in eg["failures"]] == ["inference"], eg
    assert eg["remaining"] == [], eg
    assert len(reason_calls) == 1
    fb = reason_calls[0].split("REVISION FEEDBACK", 1)[1]
    assert "as an INFERENCE from the cause" in fb
    assert "Should the cause hold," in fb            # the clauses quoted
    assert "PRODUCTION" in fb
    assert res["glossary"]["node-1"] == "claim node-1 holds"


# ── routing: item group + a ratchet kind of its own per failure ───────────

def test_routes_use_their_own_kinds_and_channels():
    from types import SimpleNamespace

    from nl_wrapper import decoration
    key = ("node-1", HYP)
    d = SimpleNamespace(
        owner={"node-1": "c1"}, narr={key: "node-1"}, conj_pairs=set(),
        glossary={"node-1": "claim node-1 holds", HYP: "claim hyp holds"},
        relations={key: "Should the cause hold, x. Should it not, y."},
        emap={key: {"source": "node-1", "target": HYP, "up": 3.0,
                    "down": 1 / 3}},
        nrole=lambda s, t: (s, t, "the outcome it acts on"),
        terr=lambda nid: "", must_read=lambda e: "the pair must read so")
    f = {"source": "node-1", "target": HYP}
    (k1, kind1, line1), = decoration._route_restatement(
        d, {**f, "kind": "not_produced", "note": "a standing fact"})
    (k2, kind2, line2), = decoration._route_edge(
        d, {**f, "kind": "inference", "reason_text": d.relations[key]})
    (k3, kind3, line3), = decoration._route_inference_language(
        d, {**f, "kind": "inference_language", "phrases": ["suggests"]})
    assert k1 == ("prop", "node-1") and kind1 == "not_produced:hypothesis"
    assert k2 == ("reason", key) and kind2 == "inference"
    assert k3 == ("reason", key) and kind3 == "inference_language"
    assert "a standing fact" in line1 and "'suggests'" in line3
    assert d.relations[key] in line2
    # the screen is a verification / healing row and a report section
    assert decoration.INFERENCE_SCREEN in decoration.DETS
    assert decoration.INFERENCE_SCREEN not in decoration.STEP1_DETS
    assert "inference_language" in decoration.QC_DET


# ── the oracle mock ───────────────────────────────────────────────────────

def test_oracle_mock_passes_the_new_fields():
    stub = pipeline.oracle_mock(GRAPH)
    v = stub(kind="qc_restatement", schema=RestatementVerdict, system="",
             user='X: "a"\nY: "b"')
    assert v.restatement is False and v.brings_about is True
    est = stub(kind="qc_factors", schema=FactorEstimate, system="",
               user='Account on file: "factor 2.0 then factor 0.5"')
    assert est.production is True
    res = pipeline.run(LLMClient(mock=stub), GRAPH, qc_rounds=2,
                       log=lambda *a, **k: None)
    fin = res["qc"]["final"]
    assert fin["inference_language"] == [] and fin["issues"] == 0
    assert res["qc"]["pass-1"]["inference_language"]["failures"] == []
