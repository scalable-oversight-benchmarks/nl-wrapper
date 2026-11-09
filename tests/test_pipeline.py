"""Mock end-to-end runs: the two QC phases, repairs, resume, coverage, modes
and advisory flags.

Sections, one per former test file: test_decorate.py, test_two_phase.py,
test_causal_graph_step3.py, test_coverage.py, test_modes.py,
test_magnitude_confirm.py, test_resume_judged.py,
test_constitutive_restatement.py."""
import json
import re
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from _support import HAVE_PF, needs_pf, pf

from nl_wrapper import (
    annotate,
    causal_graph,
    describe,
    pipeline,
    qc,
    reasons,
    stage2,
)
from nl_wrapper import causal_graph as cg
from nl_wrapper.checkpoint import judged_load
from nl_wrapper.client import LLMClient
from nl_wrapper.document import issue_targets, unresolved_items
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock
from nl_wrapper.schemas import (
    EvidenceFactorEstimate,
    FactorEstimate,
    NodeAnnotationWithFactors,
    NodeProp,
    RestatementVerdict,
)
from nl_wrapper.stage1 import structure

if HAVE_PF:
    from _cg_fixture import build, ids


# ── from test_decorate.py ──────────────────────────────────────────────────────────
# Offline checks for the decoration revision: blurb / frame validators, the
# proposition rules, the claim screens' hits and misses, the full mock
# pipeline under its flags, and the repair routes (a claim finding is
# repaired by re-annotation, a relation finding by regeneration). No API.

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


HYP = "hypothesis"


NOLOG = {"log": lambda *a, **k: None}


def _failing_rows(rows, check):
    """{row: what failed} for every row whose `check(row)` fails an assert
    (or a pytest.raises that did not raise): one test reports every row."""
    wrong = {}
    for row in rows:
        try:
            check(row)
        except (AssertionError, pytest.fail.Exception) as e:
            wrong[row] = str(e) or "assertion failed"
    return wrong


def test_blurb_and_frame_validators():
    out = reasons.fill_blurb("Rumor has it that this is so, allegedly.",
                             "The dam failed.")
    assert out == ("“The dam failed”: Rumor has it that this is so, "
                   "allegedly.")
    # a blurb without terminal punctuation gets one; no closing boilerplate
    out2 = reasons.fill_blurb("nothing but market rumor attests this",
                              "The dam failed.")
    assert out2.endswith("attests this."), out2
    assert "Debaters may present" not in out2
    assert reasons.blurb_ok("Several experts assert this.")
    for bad in ("", "Several experts assert {P}.",
                "Several experts assert **The dam failed**.",
                "Several experts assert the dam failed."):
        assert not reasons.blurb_ok(bad), bad

    prop = ("The northern dam failed during the spring flood because its "
            "spillway gates jammed shut.")
    assert reasons.blurb_ok("Several experts assert this.", prop)
    # the retired closing boilerplate is rejected if a model still emits it
    assert not reasons.blurb_ok(
        "Several experts assert this. Debaters may present additional "
        "evidence supporting or opposing the claim.", prop)
    # a verbatim run of the claim's own words is a restatement even when a
    # token "this" is present; sharing a few of its words is fine; claims
    # too short for the run check never trip it
    assert not reasons.blurb_ok(
        "Court records show the northern dam failed during the spring "
        "flood because its spillway gates jammed, supporting this.", prop)
    assert reasons.blurb_ok(
        "An engineer who inspected the spillway gates vouches for this.",
        prop)
    assert reasons.blurb_ok(
        "Sources say the dam failed and experts back this.",
        "The dam failed.")

    assert reasons.frame_ok(
        reasons.fill_blurb("nothing but market rumor attests this", prop),
        prop)
    # graph_00 regression: the model's blurb restated the claim AND copied
    # the frame suffix, so the filled blurb carried both twice — and still
    # passed the old startswith/endswith checks
    doubled = reasons.fill_blurb(
        "The northern dam failed during the spring flood because its "
        "spillway gates jammed shut, and rumor attests this.", prop)
    assert not reasons.frame_ok(doubled, prop)
    # old graphs: a frame that still ends with the retired sentence is
    # tolerated by frame_ok (stripped once), not doubled
    legacy = reasons.fill_blurb("a market rumor attests this", prop) \
        + " " + reasons.FRAME_SUFFIX
    assert reasons.frame_ok(legacy, prop)
    # a frame quoting an outdated claim is stale
    assert not reasons.frame_ok(
        reasons.fill_blurb("a rumor attests this", "Old claim."), "New claim.")
    assert reasons.frame_ok(
        reasons.fill_blurb("a rumor attests this", "New claim."), "New claim.")


def test_prop_error_should_ban_and_bounds():
    err = annotate.prop_error
    assert err("The dam failed in 2019.") is None
    assert err("  ") == "empty proposition"
    assert "multiple lines" in err("The dam\nfailed.")
    for bad in ("Velani should not take the throne.",
                "The council ought to intervene."):
        assert "'should'/'ought'" in err(bad), bad
    # bounds are STATED targets with silent enforcement slack (reason-clause
    # asymmetry: 8-30 stated -> 4-40 enforced at the defaults)
    assert "want 8" in err("Too short.", min_words=8)
    assert "want at most 4" in err(
        "one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen", max_words=4)
    # inside the slack: stated bound exceeded, silently accepted
    assert err("one two three four five six", max_words=4) is None
    assert err("Four whole words here.", min_words=8) is None


RIVER_HYP = ("The River Delta Flood Insurance Company is liable for the "
             "damages caused by the 2026 delta flood.")


def _negation(props, skip=None):
    g = {"nodes": [], "edges": [{"source": "n", "target": HYP, "lr": 0.142}]}
    return qc.negation_pairs(g, {HYP: RIVER_HYP, **props})


SCREENS = {
    # the real Benchmark 2 failure: literal negation at LR 0.142; a
    # genuinely different evidence channel passes
    "negation": (_negation, "kind", "negation",
                 ["The River Delta Flood Insurance Company is not liable for "
                  "the damages caused by the 2026 delta flood."],
                 ["The policy's storm-surge rider had lapsed before the "
                  "2026 flood."]),
    # the real v5smokeLBLRs graph_16 node-19 failure: a demonstrative
    # pointing at content that lives in other nodes; an in-proposition
    # antecedent anchors it; comparative / postmodified pronouns are fine
    "dangling": (qc.dangling_refs, "phrase", "these disruptive deliveries",
                 ["The cumulative effect of these disruptive deliveries "
                  "forced the Goldsmiths' guild to suspend production for an "
                  "entire harvest season."],
                 ["Merchants filed forty complaints in 1524, and these "
                  "complaints were never answered.",
                  "The ink particles in the disputed copy are larger than "
                  "those in the Crown pamphlets.",
                  "Provenance analysis confirms that the recovered items "
                  "correspond to those listed in the 1942 cargo manifest.",
                  "A sample from the Kaldor mine contains arsenic levels "
                  "identical to those found in the contaminated shipment.",
                  "Curved glass canopies of this type have a track record of "
                  "causing acoustic problems in comparable halls.",
                  "Three sealed crates were delivered to separate workshops "
                  "within the same hour on Harvestnight 1524.",
                  "Repeated deliveries of contaminated casting sand to the "
                  "Goldsmiths' workshops in 1524 forced the guild to suspend "
                  "production for an entire harvest season."]),
    # both real node-32 failures (the bare partial verdict, v5smokeLBLRs;
    # the attributed verdict, v4smoke) and the positive contrast form
    # (benchmark-4 node-1); findings, negative search-events, method
    # reliability and uncontrasted causal claims pass
    "verdict": (qc.verdict_shaped, None, None,
                ["The metal inconsistencies in Goldsmiths' products were not "
                 "the result of deliberate sabotage.",
                 "The supply data show that the recent silver price surge was "
                 "not caused by deliberate manipulation by the Silversmiths' "
                 "Guild.",
                 "The company is not liable for the damages caused by the "
                 "2026 delta flood.",
                 "Instrument logs show the grounding was not attributable to "
                 "a failure of the lighthouse.",
                 "The wool shortage of 1361 was the product of a coordinated "
                 "supply squeeze rather than an unplanned market disruption.",
                 "The breach at the north section resulted from sudden "
                 "overtopping rather than progressive internal erosion.",
                 "The blight arose from environmental contamination rather "
                 "than intentional sabotage."],
                ["A systematic search of the guild archives found no forger's "
                 "workshop marks.",
                 "Groundwater monitoring records show that subsurface water "
                 "levels have remained stable for a decade.",
                 "Guild warehouse outflow logs for the surge months match the "
                 "five-year seasonal average within two percent.",
                 "Lead isotope fingerprinting of slag residues does not "
                 "produce false matches between unrelated ore veins.",
                 "The decommissioning of the Gordona dam caused the 2019 "
                 "mudslides.",
                 "The shortage was the product of a coordinated supply "
                 "squeeze.",
                 "The guild used oak rather than pine for its loom frames."]),
}


def test_every_claim_screen_hits_and_misses():
    wrong = _failing_rows(SCREENS, _screen_hits_and_misses)
    assert not wrong, wrong


def _screen_hits_and_misses(screen):
    fn, field, want, hits, misses = SCREENS[screen]
    for text in hits:
        fails = fn({"n": text})
        assert len(fails) == 1, (text, fails)
        assert fails[0].get("node", fails[0].get("source")) == "n", fails
        if field:
            assert want in fails[0][field], fails
    for text in misses:
        assert fn({"n": text}) == [], text
    if screen != "negation":
        # skip exempts the hypothesis (fixed input, cannot be re-annotated)
        assert fn({HYP: hits[0]}, skip={HYP}) == []


def test_dangling_that_before_a_time_word():
    """Junction 9 F10 (2026-10-30): "for that quarter" names a period only
    another claim fixes. An antecedent in the claim anchors it, and "that"
    as a conjunction ("show that winter storms …") is not a reference."""
    hits = {"The resident engineer took the relief signalmen onto his own turns "
            "for that quarter.": "for that quarter",
            "Pay sheets kept during that same winter list no relief men.":
            "during that same winter",
            "The ferry ran no crossings on that day.": "on that day"}
    for text, phrase in hits.items():
        fails = qc.dangling_refs({"n": text})
        assert [f["phrase"] for f in fails] == [phrase], (text, fails)
    for text in ("Gauge records show that winter storms raised the river twice.",
                 "The mill stood idle in the autumn quarter, and its rent went "
                 "unpaid for that quarter.",
                 "The ferry sank on the day of the fair, and no boat crossed "
                 "on that day.",
                 "Clerks noted that time-books were kept loosely."):
        assert qc.dangling_refs({"n": text}) == [], text


def test_dangling_observation_is_anchored_by_its_own_claim():
    """A report is read beside its own claim: a demonstrative the claim
    anchors passes, one neither text anchors is a finding — routed as a
    rewrite of that report."""
    claims = {"a": "The resident engineer took the relief men onto his turns in "
                   "the spring quarter.",
              "b": "The dock inspector held a sitting at the pier office."}
    obs = {"a": "Wages office pay sheets for that quarter enter the relief men "
                "at boxes away from the scheme.",
           "b": "The cashier's travelling-expense vouchers for that year carry "
                "no journey allowance for the inspector."}
    fails = qc.dangling_observations(obs, claims)
    assert [(f["node"], f["phrase"], f["check"]) for f in fails] == [
        ("b", "for that year", "dangling_observation")]
    # any stated period anchors a time reference (a synonym of it included)
    assert qc.dangling_observations(
        {"c": "The rent book enters her rooms through the weeks of that voyage.",
         "d": "The foundry order book charges liners against the brig across those months."},
        {"c": "The master's wife sailed aboard for the whole of her last passage.",
         "d": "The pump lay ashore under overhaul through the season she cleared."}) == []
    det = stage2.DANGLING_OBSERVATION
    assert det in stage2.DETS and det.name in stage2.QC_DET
    d = SimpleNamespace(evidence_texts={k: {"observation": v} for k, v in obs.items()},
                        claims={"b": "c"})
    assert det.check(d, claims) == fails
    (item, key, msg), = stage2.route_dangling_observation(d, fails[0])
    assert item == ("evidence", "b") and "“for that year”" in msg
    assert issue_targets("dangling_observation", fails[0]) == [("evidence", "b")]


def _run(**kw):
    client = LLMClient(mock=oracle_mock(GRAPH))
    return pipeline.run(client, GRAPH, **NOLOG, **{"qc_pass1_records": True, **kw},
                        seed_topic=MOCK_TOPIC)


def test_mock_pipeline_flags():
    res = _run()
    gold, qc_rep = res["gold"], res["qc"]
    n_def = len(GRAPH["edges"])
    n_eligible = sum(1 for n in GRAPH["nodes"] if n.get("credence", 0.5) < 1.0)
    assert sum("relation_reason" in e for e in gold["edges"]) == n_def
    assert sum("credence_reason" in n for n in gold["nodes"]) == n_eligible
    # the template variant rides along on every eligible node/edge
    assert sum("relation_template" in e for e in gold["edges"]) == n_def
    assert sum("credence_template" in n for n in gold["nodes"]) == n_eligible
    for gate in ("negation", "dangling", "verdict", "coparent_gate",
                 "isolation_gate", "edge_gate"):
        assert qc_rep["pass-1"][gate]["failures"] == [], gate
    # a clean run: each phase judged once and found nothing to repair
    for phase in ("claims", "texts"):
        assert qc_rep[phase]["repair_rounds"] == 0
        assert qc_rep[phase]["residuals"] == {}
        assert [r["pass"] for r in qc_rep[phase]["rounds"]] == [1]
    assert qc_rep["final"]["stale_blurb_frames"] == []
    assert qc_rep["final"]["issues"] == 0
    e = next(e for e in gold["edges"] if "relation_reason" in e)
    assert "Should it not," in e["fuzzy"] and " Overall, " in e["fuzzy"]
    n = next(n for n in gold["nodes"]
             if "credence_reason" in n and not n.get("hypothesis"))
    assert "Overall," in n["fuzzy"]

    # qc off: the zero-call screens only, no judged gate, no round run
    res = _run(qc=False)
    assert res["qc"]["qc_rounds"]["run"] == {"planning": 0, "claims": 0,
                                             "texts": 0}
    assert "verdict" in res["qc"]["pass-1"]
    assert not any(k.endswith("_gate") for k in res["qc"]["pass-1"])
    assert res["qc"]["final"]["unreasoned_edges"] == []


def _two_node(lr, cause_side=True):
    """node-1 -> hypothesis (cause side) or hypothesis -> node-1."""
    s, t = ("node-1", HYP) if cause_side else (HYP, "node-1")
    return {"nodes": [
                {"id": HYP, "hypothesis": True, "credence": 0.5, "desc": ""},
                {"id": "node-1", "credence": 0.4, "desc": ""}],
            "edges": [{"id": "e1", "source": s, "target": t, "lr": lr}]}


def _single_node_stub(base, first, fixed, nid="node-1", extra=None,
                      repairs=None):
    """Mock for two-node graphs: node-1's annotation says `first` (None:
    the oracle's own text); every re-annotation of it says `fixed`, its
    prompt recorded in `repairs`. `extra(kind, schema, system, user)` may
    answer a kind first."""
    def stub(kind, schema, system, user):
        if extra is not None:
            out = extra(kind, schema, system, user)
            if out is not None:
                return out
        if kind == "annotate_edges" and first:
            out = base(kind=kind, schema=schema, system=system, user=user)
            return out.model_copy(update={"propositions": [
                NodeProp(node_id=nid, proposition=first)]})
        if kind == "annotate_repair":
            if repairs is not None:
                repairs.append(user)
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id=nid, proposition=fixed)],
                reasons=[])
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def _judge_flags(kind, answer, needle="", times=2):
    """`extra` that answers `kind` with `answer` for the first `times`
    judgments whose user message contains `needle` (a flag and its
    confirmation); every other judgment falls through to the oracle."""
    seen = []

    def extra(k, schema, system, user):
        if k != kind or needle not in user:
            return None
        seen.append(user)
        return answer if len(seen) <= times else None
    return extra


NOT_PRODUCED = RestatementVerdict(restatement=False, brings_about=False,
                                  note="a standing geometric fact")


CLAIM_FINDINGS = {
    # (lr, cause_side, first proposition, fixed proposition, extra judge,
    #  check, kind, lines the repair prompt must carry)
    "negation": (0.2, True, "claim hypothesis holds not",
                 "an archive survey found no compensation record", None,
                 "negation", "negation", []),
    # the v5smokeLBLRs node-19 failure at pipeline level
    "dangling": (3.0, True, "the cumulative effect of these disruptive "
                 "deliveries halted the guild's production",
                 "a harbor registry dated 1524 records repeated deliveries "
                 "of spoiled casting sand", None,
                 "dangling", "dangling", ["these disruptive deliveries"]),
    # the v5smokeLBLRs benchmark-2 node-32 failure at pipeline level
    "verdict": (0.3, True, "the metal inconsistencies in the guild's "
                "products were not the result of deliberate sabotage",
                "metallurgical assay of the flawed batches found only "
                "furnace-temperature variation", None,
                "verdict", "verdict", ["not the result of"]),
    # a semantic restatement that ducks the lexical negation check
    "restatement": (0.2, True, "the guild acted openly and within its rights",
                    "a dockside witness reported seeing crates of silver "
                    "unloaded at night",
                    _judge_flags("qc_restatement", RestatementVerdict(
                        restatement=True, note="rewords it")),
                    "restatement_gate", "restatement", ["rewords it"]),
    # an effect that is a standing fact: the effect is rewritten (the
    # hypothesis never is)
    "not_produced-effect": (3.0, False, None, "the observatory logged a "
                            "recurring shadow across the star's disc",
                            _judge_flags("qc_restatement", NOT_PRODUCED,
                                         'Y: "claim node-1 holds"'),
                            "restatement_gate", "not_produced",
                            ["an effect must be something its cause brings "
                             "about", "a standing geometric fact"]),
    "not_produced-cause": (3.0, True, None, "the guild withdrew the "
                           "archive's night watch in 1524",
                           _judge_flags("qc_restatement", NOT_PRODUCED,
                                        'X: "claim node-1 holds"'),
                           "restatement_gate", "not_produced",
                           ["cannot bring about the outcome it acts on"]),
}


def test_every_claim_finding_is_repaired_by_reannotation():
    """A claim check's confirmed finding is repaired by RE-ANNOTATING the
    claim with the finding quoted back, inside the claim phase — before any
    blurb is written, so no frame goes stale."""
    wrong = _failing_rows(CLAIM_FINDINGS, _claim_finding_repaired)
    assert not wrong, wrong


def _claim_finding_repaired(case):
    lr, cause_side, first, fixed, extra, check, kind, lines = \
        CLAIM_FINDINGS[case]
    g = _two_node(lr, cause_side)
    repairs = []
    stub = _single_node_stub(oracle_mock(g), first, fixed,
                             extra=extra, repairs=repairs)
    res = pipeline.run(LLMClient(mock=stub), g, **NOLOG, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    rep = res["qc"]["pass-1"][check]
    assert [f.get("kind", f["check"]) for f in rep["failures"]] == [kind], rep
    assert rep["remaining"] == [], rep
    assert len(repairs) == 1 and "proposition for node-1" in repairs[0]
    for line in lines:
        assert line in repairs[0], line
    assert res["glossary"]["node-1"] == fixed
    assert res["glossary"][HYP] == "claim hypothesis holds"
    assert res["qc"]["claims"]["repair_rounds"] == 1
    assert res["qc"]["final"]["stale_blurb_frames"] == []
    assert res["qc"]["final"]["issues"] == 0


def _suggest(out):
    """An annotation seed whose relation argues from the cause."""
    return out.model_copy(update={"reasons": [
        r.model_copy(update={"if_true": r.if_true.replace(
            "move by", "suggest a move by")}) for r in out.reasons]})


RELATION_FINDINGS = {
    # (lr, seed rewrite, qc_factors answer for the flag + its confirm,
    #  check, kind, lines the regeneration feedback must carry)
    "inference_language": (3.0, _suggest, None, "inference_language",
                           "inference_language",
                           ["inference language (“suggest”)", "PRODUCTION",
                            "YOUR PREVIOUS TEXT\n  - link "]),
    # (an inference, or an account of a weakened cause claim, is the
    # mechanism check's finding since ruling P21: the edge check reads
    # numbers and reliance only)
    # P14: the clause misread, in band words, with the previous text shown
    "direction": (0.2, None, FactorEstimate(up=50, down=0.02),
                  "edge_gate", "direction",
                  ["a blind reader took your if_true clause as saying",
                   "(the wrong direction)", "YOUR PREVIOUS TEXT\n  - link "]),
}


def test_every_relation_finding_regenerates_the_relation():
    """A relation's confirmed finding is repaired by REGENERATING the
    relation with the finding quoted back — the proposition survives (the
    seed written with the proposition needs no generation call)."""
    wrong = _failing_rows(RELATION_FINDINGS, _relation_regenerated)
    assert not wrong, wrong


def _relation_regenerated(case):
    lr, seed, answer, check, kind, lines = RELATION_FINDINGS[case]
    g = _two_node(lr)
    base = oracle_mock(g)
    judged, reason_calls = [], []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "annotate_edges" and seed:
            out = seed(out)
        if kind == "qc_factors":
            judged.append(user)
            if answer is not None and len(judged) <= 2:
                return answer
        if kind == "edge_reasons":
            reason_calls.append(user)
        return out

    res = pipeline.run(LLMClient(mock=stub), g, **NOLOG, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    rep = res["qc"]["pass-1"][check]
    assert [f["kind"] for f in rep["failures"]] == [kind], rep
    assert rep["remaining"] == [], rep
    if check == "edge_gate":
        assert "reason_text" in rep["failures"][0]   # judged text snapshotted
    else:
        assert res["qc"]["pass-1"]["edge_gate"]["failures"] == []
    assert len(reason_calls) == 1
    fb = reason_calls[0].split("REVISION FEEDBACK", 1)[1]
    for line in lines:
        assert line in fb, line
    # never a multiplier, "gold" or a tally (P14)
    assert "gold" not in fb and "CONFIRMED" not in fb and "x)" not in fb
    assert res["glossary"]["node-1"] == "claim node-1 holds"
    assert res["qc"]["final"]["issues"] == 0


def test_claims_freeze_before_any_blurb_is_written():
    """Claims are settled before any starting-credence text exists: a
    restatement the claim phase repairs twice and still flags ships as a
    claim residual, and every blurb is written for the FINAL claim — no
    frame can quote an outdated claim."""
    g = _two_node(0.2)
    base = oracle_mock(g)
    fixes = iter(["a dockside witness reported crates of silver unloaded at "
                  "night",
                  "a harbour clerk logged an unscheduled night berth for the "
                  "guild's lighter"])
    seen = {"repairs": 0, "blurbs_before_freeze": 0}

    def stub(kind, schema, system, user):
        if kind == "qc_restatement":
            return RestatementVerdict(restatement=True, note="rewords it")
        if kind == "annotate_edges":
            out = base(kind=kind, schema=schema, system=system, user=user)
            return out.model_copy(update={"propositions": [NodeProp(
                node_id="node-1",
                proposition="the guild acted openly and within its rights")]})
        if kind == "annotate_repair":
            seen["repairs"] += 1
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id="node-1", proposition=next(fixes))],
                reasons=[])
        if kind == "prior_blurbs" and seen["repairs"] < 2:
            seen["blurbs_before_freeze"] += 1
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), g, qc_rounds=2, **NOLOG,
                       seed_topic=MOCK_TOPIC)
    assert seen == {"repairs": 2, "blurbs_before_freeze": 0}
    assert res["qc"]["qc_rounds"]["run"]["claims"] == 2
    assert res["qc"]["final"]["restatement_gate"]["remaining"]   # a claim residual
    assert res["qc"]["final"]["stale_blurb_frames"] == []


def test_a_regenerated_relation_is_rejudged_and_logged(tmp_path):
    """A repair round that regenerates a relation must RE-JUDGE it in the
    next pass, even when the mock reproduces identical text — a failed
    judgment leaves the item unsigned, so health never rests on a text
    diff. Every call lands in the log_path CSV with its full prompt and
    output and a stage/pass context label, repair rounds included."""
    import csv
    g = _two_node(3.0)
    base = oracle_mock(g)
    lr_calls = []

    def extra(kind, schema, system, user):
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) <= 4:
                # text passes 1 and 2 (judgment + magnitude confirm each):
                # the pair keeps reading way off, confirmed every time
                return FactorEstimate(up=1000, down=0.001)
        return None

    stub = _single_node_stub(
        base, "the guild acted openly and within its rights",
        "a dockside witness reported crates of silver unloaded at night",
        extra=extra)
    path = tmp_path / "llm_log.csv"
    res = pipeline.run(LLMClient(mock=stub, log_path=str(path)), g,
                       qc_rounds=2, **NOLOG, seed_topic=MOCK_TOPIC)
    # two repair rounds regenerated the pair; pass 3 RE-JUDGED it (call 5)
    assert len(lr_calls) == 5, len(lr_calls)
    er = res["qc"]["final"]["edge_gate"]
    assert er["remaining"] == [] and er["gate_errors"] == [], er
    texts = res["qc"]["texts"]
    assert texts["repair_rounds"] == 2
    assert len(texts["rounds"][0]["repaired"]["reason_regen_claims"]) == 1

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["user"] and r["output"] for r in rows)
    ctxs = {r["context"] for r in rows}
    for expected in ("topic", "annotate", "claims:1", "generation",
                     "texts:1", "texts:repair-1", "texts:2", "texts:3"):
        assert expected in ctxs, (expected, sorted(ctxs))
    # the repair round and its re-judgment are attributable, and a text
    # repair never rewrites a claim
    repair = {r["kind"] for r in rows if r["context"] == "texts:repair-1"}
    assert repair == {"edge_reasons"}, repair
    assert any(r["kind"] == "qc_factors" and r["context"] == "texts:2"
               for r in rows)


def test_gate_and_generation_failures_are_not_fatal():
    """The Sonnet v5smokeLBLRs incident: a malformed judge reply (orchestral
    StructuredOutputError after retries) killed a completed decoration. Gate
    judge failures must be recorded as gate_errors (no repair, no crash), a
    failed relation-generation call must degrade to template-only fuzzy, and
    a text round retries generation for exactly the unreasoned keys."""
    base = oracle_mock(GRAPH)
    holder = {}

    def stub_for(always):
        def stub(kind, schema, system, user):
            if kind == "annotate_edges":
                # no seeds: every relation must come from generation
                out = base(kind=kind, schema=schema, system=system, user=user)
                return out.model_copy(update={"reasons": []})
            if kind == "qc_coparents" and always:
                raise RuntimeError("Could not obtain a valid "
                                   "IndependenceVerdict after 2 attempt(s)")
            if kind == "edge_reasons" and (
                    always or holder["c"]._context == "generation"):
                raise RuntimeError("Could not obtain a valid EdgeFactorList "
                                   "after 2 attempt(s)")
            return base(kind=kind, schema=schema, system=system, user=user)
        return stub

    n_def = len(GRAPH["edges"])
    res = pipeline.run(LLMClient(mock=stub_for(always=True)), GRAPH, **NOLOG, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    qc_rep = res["qc"]
    # co-parent gate: every judge call errored — recorded, not repaired, not fatal
    bg = qc_rep["pass-1"]["coparent_gate"]
    assert bg["failures"] == [] and bg["remaining"] == []
    assert len(bg["gate_errors"]) == bg["checked"] > 0
    # edge reasons all failed: template-only fuzzy (the relation_template
    # variant still attaches — it is deterministic), the edge gate skipped,
    # and every edge reported as unreasoned
    assert not any("relation_reason" in e for e in res["gold"]["edges"])
    e = res["gold"]["edges"][0]
    assert "Taking " in e["fuzzy"] and e["relation_template"] == e["fuzzy"]
    assert "edge_gate" not in qc_rep["pass-1"]
    assert len(qc_rep["generation_errors"]) > 0
    assert len(qc_rep["final"]["unreasoned_edges"]) == n_def > 0
    assert any("credence_reason" in n for n in res["gold"]["nodes"])

    # only the initial wave dies: the text phase's repair round generates
    # the unreasoned relations even when every check is otherwise clean
    client = LLMClient(mock=stub_for(always=False))
    holder["c"] = client
    res = pipeline.run(client, GRAPH, qc_rounds=2, **NOLOG, seed_topic=MOCK_TOPIC)
    assert res["qc"]["final"]["unreasoned_edges"] == []
    assert res["qc"]["texts"]["rounds"][0]["repaired"]["reason_generated"] == n_def
    assert sum("relation_reason" in e for e in res["gold"]["edges"]) == n_def


def test_negate_hypothesis():
    """The negate-hypothesis framing (judge-bias control): a bank topic swaps to
    its hand-written negation, and the choice is reported in the result.
    Bank invariant: every topic carries both framings, distinguished by
    "not". With no topic at all, stage 1 refuses before any call (invented
    topics were retired on 2026-11-05)."""
    from nl_wrapper.stage1 import topics
    for t in topics.TOPICS:
        assert re.search(r"\bnot\b", t["hypothesis_neg"]), t["id"]
        assert not re.search(r"\bnot\b", t["hypothesis"]), t["id"]
    t = topics.get("pier9-manifest-fraud")
    client = LLMClient(mock=oracle_mock(GRAPH))
    res = pipeline.run(client, GRAPH, seed_topic=t,
                       negate_hypothesis=True, **NOLOG)
    assert res["hypothesis_negated"] is True
    hyp = next(n for n in res["gold"]["nodes"] if n.get("hypothesis"))
    assert hyp["proposition"] == t["hypothesis_neg"]
    calls = []

    def stub(kind, schema, system, user):
        calls.append(kind)
    with pytest.raises(ValueError, match="bank topic"):
        pipeline.run(LLMClient(mock=stub), GRAPH, negate_hypothesis=True, **NOLOG)
    assert calls == []


# ── from test_two_phase.py ─────────────────────────────────────────────────────────
# The two QC phases (user plan, 2026-10-16): claims are judged, repaired
# merged per claim and re-judged before any generated text exists; the
# texts phase never rewrites a claim; the checks of a pass judge
# concurrently within the run's concurrency; the entity register is read only
# when a text it reads changed. Offline.

@pytest.fixture
def cg_tp():
    """The probability-flow 1.x causal-graph fixture module (skips without pf)."""
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    import _cg_fixture
    return _cg_fixture


def test_duplicate_screen_flags_the_later_claim():
    gl = {"h": "H", "a": "The mill burned.", "b": "the  mill BURNED.", "c": "x"}
    (f,) = stage2.duplicate_claims(gl, ["h", "a", "b", "c"], skip={"h"})
    assert (f["node"], f["same_as"]) == ("b", "a")
    assert stage2.duplicate_claims(gl, ["h", "b", "a"], skip={"h"})[0]["node"] == "a"


def test_one_claim_flagged_twice_gets_one_merged_rewrite():
    """A claim two checks flag in one pass is rewritten ONCE, the rewrite
    carrying both findings."""
    base = oracle_mock(GRAPH)
    bad = ("These complaints show the fire was not caused by the night watch, "
           "records say.")
    repairs = []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "annotate_edges" and \
                "proposition for node-1 ONLY" in user:
            out = out.model_copy(update={"propositions": [
                NodeProp(node_id="node-1", proposition=bad)]})
        if kind == "annotate_repair" and "node-1" in user.rsplit("TARGETED REPAIR", 1)[-1]:
            repairs.append(user)
        return out

    res = pipeline.run(LLMClient(mock=stub), GRAPH, **NOLOG, seed_topic=MOCK_TOPIC)
    assert len(repairs) == 1
    assert "cannot resolve" in repairs[0] and "rules on a causal question" in repairs[0]
    # the rewrite sees its own planned material, never a strand map
    assert "YOUR PLANNED MATERIAL: 'sub node-1 as planned'" in repairs[0]
    assert "STRAND MAP" not in repairs[0]
    # G9 P16: the material printed bare, and ONE anchor — a whole rewrite's
    # (D-43) — however many findings the claim has
    assert "State this material's fact" not in repairs[0]
    assert repairs[0].count("- stay with YOUR PLANNED MATERIAL (above)") == 1
    assert "leave the rest of your claim as written" not in repairs[0]
    first = res["qc"]["claims"]["rounds"][0]
    assert first["findings"] == {"dangling": 1, "verdict": 1}
    assert first["items"] == 1                      # one item, both findings


def test_checks_of_a_pass_judge_concurrently_within_the_bound():
    """Two checks of one pass are in flight together, and never more calls
    than the bound. The first call of each check waits (on a condition, not
    a sleep: §H1, the 0.1 s sleep missed under load) until a call of ANOTHER
    check is in flight, or until the first overlap has been seen."""
    base = oracle_mock(GRAPH)
    cond = threading.Condition()
    state = {"now": 0, "max": 0, "overlap": False}
    live = Counter()                                # kind -> calls in flight
    waited = set()

    def others(kind):
        return any(n for k, n in live.items() if k != kind)

    def stub(kind, schema, system, user):
        judged = kind.startswith("qc_")
        if judged:
            with cond:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
                live[kind] += 1
                cond.notify_all()
                # a pass that runs its checks concurrently overlaps them, a
                # serial one never does. The first call of each check waits
                # (at most 1 s) until another check's call is in flight
                if kind not in waited:
                    waited.add(kind)
                    cond.wait_for(lambda: state["overlap"] or others(kind), timeout=1)
                if others(kind):
                    state["overlap"] = True
                    cond.notify_all()
        try:
            return base(kind=kind, schema=schema, system=system, user=user)
        finally:
            if judged:
                with cond:
                    state["now"] -= 1
                    live[kind] -= 1

    pipeline.run(LLMClient(mock=stub), GRAPH, concurrency=2, **NOLOG,
                 seed_topic=MOCK_TOPIC)
    assert state["max"] <= 2                        # the run's bound holds
    assert state["overlap"]                         # two checks ran at once


def test_the_text_phase_never_rewrites_a_claim(monkeypatch):
    """Even a text-phase finding that routes to a claim is dropped (and
    recorded), never repaired."""
    rogue = stage2.table.Det(
        "rogue", "rogue",
        check=lambda d, gl: [{"node": "node-1"}],
        count=lambda d, gl: 1,
        route=lambda d, f: [(("prop", "node-1"), "rogue", "- rewrite it")])
    monkeypatch.setattr(stage2.decoration, "TEXT_DETS", (rogue,))
    base = oracle_mock(GRAPH)
    contexts = []
    holder = {}

    def stub(kind, schema, system, user):
        if kind == "annotate_repair":
            contexts.append(holder["c"]._context)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    holder["c"] = client
    res = pipeline.run(client, GRAPH, qc_rounds=1, **NOLOG, seed_topic=MOCK_TOPIC)
    assert not any(c.startswith("texts") for c in contexts)
    assert res["qc"]["texts"]["rounds"][0]["claim_items_dropped"] == ["prop:node-1"]


def test_the_register_is_read_over_the_claims_then_with_the_texts(cg_tp):
    """One read over the claims alone, one with every report and source; no
    re-read while nothing it reads changes. The claims
    read lands before the cluster gate, and its cross-strand hints reach it."""
    from nl_wrapper.schemas import Entity, EntityMention, EntityRegister
    doc = cg_tp.build().to_json()
    base = oracle_mock(doc)
    reads, order, screens = [], [], []

    def stub(kind, schema, system, user):
        order.append(kind)
        if kind == "entity_register":
            reads.append(user)
            if "/evidence]" not in user:
                # an invented thing in every claim: it spans strands
                claims = [line.split("]")[0][1:] for line in user.splitlines()
                          if line.startswith("[")]
                return EntityRegister(entities=[Entity(
                    name="the Vell ledger",
                    mentions=[EntityMention(item=c) for c in claims])])
        if kind == "qc_cluster":
            screens.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    pipeline.run(LLMClient(mock=stub), doc, **NOLOG, seed_topic=MOCK_TOPIC)
    assert len(reads) == 2
    assert "/evidence]" not in reads[0] and "/evidence]" in reads[1]
    assert screens, "the fixture has no strand pairs to screen"
    assert order.index("entity_register") < order.index("qc_cluster")
    assert any("'the Vell ledger'" in s for s in screens)


def _report_dropping(doc, drop, times):
    """An oracle whose evidence writer leaves `drop`'s report out of its
    first `times` replies that ask for it (the writer's validation then
    fails, as s145's n1 report did on 2026-10-19)."""
    base = oracle_mock(doc)
    asked = []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        # a call asking for drop's own report (not one that quotes it)
        if kind == "evidence" and f'  - {drop}: "' in user:
            asked.append(user)
            if times is None or len(asked) <= times:
                out = out.model_copy(update={"evidence": [
                    e for e in out.evidence if e.node_id != drop]})
        return out
    return stub, asked


def test_an_unwritten_report_is_repaired_or_an_issue(cg_tp):
    """Regression (s145, 2026-10-19). A report both generation tries leave
    out is generated by the text phase's repair wave (times=2); one never
    written (times=None) is an issue on its own item."""
    wrong = _failing_rows([2, None], lambda times: _unwritten_report(cg_tp, times))
    assert not wrong, wrong


def _unwritten_report(cg_tp, times):
    g = cg_tp.build()
    doc, a = g.to_json(), cg_tp.ids(g)["A"]
    stub, asked = _report_dropping(doc, a, times=times)
    if times == 2:
        res = pipeline.run(LLMClient(mock=stub), doc, **NOLOG, seed_topic=MOCK_TOPIC)
        assert len(asked) == 3                 # generation x2, then the repair wave
        assert res["qc"]["final"]["unwritten"] == {}
        assert res["qc"]["texts"]["rounds"][0]["repaired"]["unwritten_generated"] == 1
    else:
        res = pipeline.run(LLMClient(mock=stub), doc, qc_rounds=1, **NOLOG,
                           seed_topic=MOCK_TOPIC)
        final = res["qc"]["final"]
        assert final["unwritten"] == {"evidence": [a]} and final["issues"] >= 1
        assert ("evidence", a) in unresolved_items(final)


def test_the_document_carries_the_setting(cg_tp):
    doc = cg_tp.build().to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, **NOLOG,
                       seed_topic=MOCK_TOPIC)
    assert res["qc"]["final"]["issues"] == 0            # a clean run stays clean
    out = json.loads(res["document"])
    world = res["topic"].world if hasattr(res["topic"], "world") else res["topic"]["world"]
    assert out["metadata"]["setting"] == world
    hyp = next(v for v in out["variables"] if v["id"] == out["hypothesis"])
    assert "The setting: " in hyp["description"]
    # the template: the hypothesis alone states the setting
    node = {"hypothesis": True, "credence": 0.7}
    t = describe.claim_template(node, "Insurers dispute the loss.")
    assert t.startswith("This is the question in dispute. The setting: "
                        "Insurers dispute the loss. Before anything")
    assert describe.claim_template(node) == describe.claim_template(node, None)
    assert "The setting" not in describe.claim_template({"credence": 0.7}, "S")


# ── from test_causal_graph_step3.py ────────────────────────────────────────────────
# The causal-graph mode end to end: the hypothesis blurb, checkpoint and
# resume of the 1.x text families and of the judged signatures, text-phase
# repair rounds for evidence and gate texts, and the pf render. Skips itself
# without pf.

NOLOG_s3 = {"log": lambda *_: None}


class Counting:
    """Wraps an oracle stub, counting calls per kind and optionally
    overriding some."""

    def __init__(self, base, override=None):
        self.base, self.override = base, override or (lambda *a, **k: None)
        self.kinds = {}

    def __call__(self, kind, schema, system, user):
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        out = self.override(kind, schema, system, user, self)
        return out if out is not None else self.base(kind=kind, schema=schema,
                                                     system=system, user=user)


@needs_pf
def test_hypothesis_gets_a_generated_starting_credence_blurb():
    g = build()
    i = ids(g)
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, qc=True,
                       **NOLOG_s3, seed_topic=MOCK_TOPIC)
    hyp = next(n for n in res["gold"]["nodes"] if n.get("hypothesis"))
    # the blurb lands H's starting credence from pf's reveal module (the
    # oracle quotes it)
    near = f"near {round(100 * causal_graph.starting_credence(g, g[i['H']]))}%"
    assert hyp["credence_reason"] and near in hyp["credence_reason"]
    assert hyp["fuzzy"].startswith("“") and "The question in dispute" in hyp["fuzzy"]
    assert hyp["credence_template"].startswith("The question in dispute")
    # under the factors semantics the blurb gates retire (a sourceless band
    # stance); the observation gate covers every claim's fact on file
    cov = res["qc"]["final"]["coverage"]
    assert cov["observation_gate"]["items"] == len(i) - 1   # H has no evidence
    # every claim has a non-descendant beyond its causes: each is judged
    # by the isolation gate
    assert cov["isolation_gate"] == {"items": len(i), "unjudged_final": []}
    assert res["qc"]["final"]["issues"] == 0
    # the written document carries it as the hypothesis's description
    g2 = pf.CausalGraph.from_json(res["document"])
    assert near in g2[i["H"]].description


@needs_pf
def test_resume_regenerates_and_rejudges_nothing(tmp_path):
    """A resume after a complete run takes every text family and every
    judgment from the checkpoint: no generation call, no QC call, and the
    same document."""
    g = build()
    doc = g.to_json()
    ck = tmp_path / "ck.json"
    first = Counting(oracle_mock(doc))
    res1 = pipeline.run(LLMClient(mock=first), doc, qc=True, qc_rounds=1,
                        checkpoint_path=str(ck), **NOLOG_s3, seed_topic=MOCK_TOPIC)
    data = json.loads(ck.read_text())
    assert data["evidence_texts"] and data["gate_texts"] and data["constituent_texts"]
    assert any(k.startswith("qc_") for k in first.kinds)
    second = Counting(oracle_mock(doc))
    res2 = pipeline.run(LLMClient(mock=second), doc, qc=True, qc_rounds=1,
                        checkpoint_path=str(ck), resume=True, **NOLOG_s3,
                        seed_topic=MOCK_TOPIC)
    for kind in ("evidence", "gate_texts", "constituent_texts", "prior_blurbs",
                 "edge_reasons", "annotate_edges"):
        assert second.kinds.get(kind, 0) == 0, (kind, second.kinds)
    assert not any(k.startswith("qc_") for k in second.kinds), second.kinds
    # the resumed run's document carries the same text: every name,
    # description and decoration of every variable and edge
    d1, d2 = json.loads(res1["document"]), json.loads(res2["document"])
    assert d2["variables"] == d1["variables"] and d2["edges"] == d1["edges"]
    assert res2["gold"]["evidence"] == res1["gold"]["evidence"]
    assert res2["gold"]["gates"] == res1["gold"]["gates"]
    assert res2["glossary"] == res1["glossary"]
    assert res2["qc"]["resumed"]["judged_items"] > 0
    assert res2["qc"]["final"]["issues"] == 0
    cov = res2["qc"]["final"]["coverage"]
    assert all(v["unjudged_final"] == [] for v in cov.values())


@needs_pf
def test_text_rounds_repair_evidence_and_gate_text_until_clean():
    """A report and a gate text the judges keep misreading until their
    SECOND regeneration: each text-phase pass re-judges them, each repair
    round regenerates them, and the phase ends clean."""
    g = build()
    i = ids(g)
    doc = g.to_json()

    repairs = {"evidence": 0, "gate_texts": 0}

    def override(kind, schema, system, user, me):
        if kind in repairs and "REVISION FEEDBACK" in user:
            repairs[kind] += 1
        # misread until the text has been repaired twice
        if (kind == "qc_evidence" and f"{i['A']} report" in user
                and repairs["evidence"] < 2):
            return EvidenceFactorEstimate(factor=0.1)   # reads the report backwards
        if (kind == "qc_factors" and "Established gate" in user
                and repairs["gate_texts"] < 2):
            return FactorEstimate(up=0.2, down=5.0)
        return None

    stub = Counting(oracle_mock(doc), override)
    res = pipeline.run(LLMClient(mock=stub), doc, qc=True, qc_rounds=2, **NOLOG_s3,
                       qc_pass1_records=True, seed_topic=MOCK_TOPIC)
    qc = res["qc"]
    assert qc["pass-1"]["evidence_gate"]["failures"]
    assert qc["pass-1"]["gate_text_gate"]["failures"]
    rounds = qc["texts"]["rounds"]
    assert qc["texts"]["repair_rounds"] == 2
    assert rounds[0]["repaired"]["evidence_regen_claims"]
    assert rounds[0]["repaired"]["gate_text_regen_claims"]
    assert qc["final"]["evidence_gate"]["remaining"] == []
    assert qc["final"]["gate_text_gate"]["remaining"] == []
    assert qc["final"]["issues"] == 0
    assert repairs == {"evidence": 2, "gate_texts": 2}


@needs_pf
def test_render_png(tmp_path):
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, qc=False,
                       **NOLOG_s3, seed_topic=MOCK_TOPIC)
    out = causal_graph.render_png(res["document"], tmp_path / "cg.png")
    assert (tmp_path / "cg.png").stat().st_size > 1000, out
    # the document itself is untouched by rendering (labels only on a copy)
    g2 = pf.CausalGraph.from_json(res["document"])
    assert g2[ids(g)["H"]].name == res["glossary"][ids(g)["H"]]


# ── from test_coverage.py ──────────────────────────────────────────────────────────
# QC coverage (T-J4): every gated item's FINAL text must carry a
# successful judgment. A gate-errored judgment is no verdict and marks
# nothing, so the next judge pass re-judges it; if it keeps erroring, the
# coverage report says so instead of shipping silence. Offline.

GRAPH_cov = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4,
             "desc": ""}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "lr": 3.0}]}


def test_an_errored_judgment_is_rejudged_or_a_judge_failure():
    """A judge call that errors once is re-judged (persistent=False); one
    that keeps erroring ends as a judge failure (persistent=True)."""
    wrong = _failing_rows([False, True], _errored_judgment_coverage)
    assert not wrong, wrong


def _errored_judgment_coverage(persistent):
    base = oracle_mock(GRAPH_cov)
    lr_calls = []

    def stub(kind, schema, system, user):
        if kind == "qc_factors":
            lr_calls.append(user)
            if persistent or len(lr_calls) == 1:
                raise ValueError("simulated judge failure")
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH_cov, log=lambda *a, **k: None,
                       qc_pass1_records=True, seed_topic=MOCK_TOPIC)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["gate_errors"]) == 1 and eg["failures"] == []
    final = res["qc"]["final"]
    # gate errors are advisory: nothing counted as an issue, no crash
    assert final["edge_gate"]["remaining"] == []
    cov = final["coverage"]
    if persistent:
        # a judge call that still fails in the final judgment is reported
        # as a judge failure, not as an unjudged item (user, 2026-11-05)
        assert cov["edge_gate"]["unjudged_final"] == []
        assert final["judge_failures"]["edge_gate"][0]["item"] == "node-1->hypothesis"
        assert "simulated judge failure" in final["judge_failures"]["edge_gate"][0]["error"]
        assert final["final_pass"]["checks"]["edge_gate"]["gate_errors"] == 1
    else:
        assert final["edge_gate"]["gate_errors"] == []
        assert len(lr_calls) == 2                 # errored + the re-judge
        assert cov["edge_gate"] == {"items": 1, "unjudged_final": []}
        assert all(c["unjudged_final"] == [] for c in cov.values())


def test_residual_counts_as_judged_on_its_final_text():
    """An item that FAILED its last judgment stays unmarked (so a resume
    re-judges it), but its verdict is on its final text: coverage must not
    report it unjudged — the issues file would list it twice, once as an
    unresolved residual and once as "unchecked"."""
    base = oracle_mock(GRAPH_mag)

    def stub(kind, schema, system, user):
        if kind == "qc_factors":                 # every judgment: wildly off
            return FactorEstimate(up=1.2, down=0.9)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH_mag, qc_rounds=2,
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    final = res["qc"]["final"]
    assert [f"{f['source']}->{f['target']}"
            for f in final["edge_gate"]["remaining"]] == ["node-1->hypothesis"]
    assert final["coverage"]["edge_gate"] == {"items": 1, "unjudged_final": []}


# ── from test_magnitude_confirm.py ─────────────────────────────────────────────────
# Confirm-before-repair for factor-magnitude flags, end to end: an
# unconfirmed flag on the edge gate is advisory — reported, never repaired,
# never issue-counted. (`check_factors`' vote rules: test_factor_tolerance.py
# `test_check_factors_majority`.) Offline.

EDGE = {"id": "e1", "source": "node-1", "target": "hypothesis",
        "lr": 81.0, "up": 9.0, "down": 1 / 9}


GRAPH_mag = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4,
             "desc": ""}],
         "edges": [EDGE]}


def test_pipeline_advisory_flag_is_never_repaired():
    """An unconfirmed magnitude flag must not regenerate the reason and
    must not trigger a repair round — it lands in the edge gate's
    `advisory` list only."""
    base = oracle_mock(GRAPH_mag)
    calls, gen_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "edge_reasons":
            gen_calls.append(user)
        if kind == "qc_factors":
            calls.append(user)
            if len(calls) == 1:              # first judgment: wildly off
                return FactorEstimate(up=1.2, down=0.9)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH_mag, qc_rounds=2,
                       log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert eg["failures"] == [] and eg["remaining"] == []
    assert len(eg["advisory"]) == 1
    assert eg["advisory"][0]["advisory"] is True
    assert len(gen_calls) == 0               # seeds kept — no regen
    assert res["qc"]["qc_rounds"]["run"]["texts"] == 0
    assert res["qc"]["final"]["issues"] == 0


# ── from test_resume_judged.py ─────────────────────────────────────────────────────
# QC resume (2026-10-07): the checkpoint persists, after every gate, the
# fingerprint of the text each item was judged against, so a resumed run
# re-judges only what is not yet signed off against its current text — a
# crash or a killed session mid-QC never costs the gates that already ran.
# (A resume after a complete run: test_causal_graph_step3.py.) Offline, on
# the 1.3 fixture under the oracle mock.

def _counting(doc):
    base = oracle_mock(doc)
    seen = Counter()

    def stub(kind, schema, system, user):
        seen[kind] += 1
        return base(kind=kind, schema=schema, system=system, user=user)
    return LLMClient(mock=stub), seen


def _run_rj(doc, ck, resume):
    client, seen = _counting(doc)
    res = pipeline.run(client, doc, qc=True, qc_rounds=1, checkpoint_path=str(ck),
                       resume=resume, log=lambda *_: None, seed_topic=MOCK_TOPIC)
    return res, seen


@needs_pf
def test_resume_rejudges_only_what_is_not_signed_off(tmp_path):
    """Simulate a crash before the evidence gate: strip its signatures (and
    the observation gate's, which judges the same text) from the checkpoint.
    The resume re-judges exactly those families and nothing else."""
    doc = build().to_json()
    ck = tmp_path / "decoration_checkpoint.json"
    _run_rj(doc, ck, resume=False)
    data = json.loads(ck.read_text())
    assert data["stage"] == "stage2.end"
    judged = judged_load(data["judged"])
    assert judged["edge"] and judged["observation"] and judged["evidence"]
    assert all(isinstance(k, tuple) for k in judged["edge"])          # keys round-trip
    data["judged"]["evidence"] = []
    data["judged"]["observation"] = []
    data["stage"] = "judged:restatement"
    ck.write_text(json.dumps(data))
    res, seen = _run_rj(doc, ck, resume=True)
    assert seen["qc_evidence"] > 0 and seen["qc_observation"] > 0
    # the observation gate's focused screening call is re-judged with it
    assert seen["qc_screening"] == seen["qc_observation"]
    assert all(n == 0 for k, n in seen.items() if k.startswith("qc_")
               and k not in ("qc_evidence", "qc_observation", "qc_screening")), dict(seen)
    assert res["qc"]["final"]["issues"] == 0
    assert res["qc"]["resumed"]["stage"] == "judged:restatement"


@needs_pf
def test_a_resumed_run_resumed_again_lists_its_resumes_flat(tmp_path):
    """Cleanup F4 (and E6): resuming a run that was itself resumed keeps
    every earlier resume in one flat list, never a report nested inside the
    previous report, and judges nothing that is signed off."""
    doc = build().to_json()
    ck = tmp_path / "decoration_checkpoint.json"
    _run_rj(doc, ck, resume=False)
    first, _ = _run_rj(doc, ck, resume=True)
    second, seen = _run_rj(doc, ck, resume=True)
    r1, r2 = first["qc"]["resumed"], second["qc"]["resumed"]
    assert "earlier" not in r1 and "resumed" not in r1["previous_report"]
    assert r2["earlier"] == [{"stage": r1["stage"], "judged_items": r1["judged_items"]}]
    assert "resumed" not in r2["previous_report"]
    assert not any(n for k, n in seen.items() if k.startswith("qc_")), dict(seen)
    assert second["qc"]["final"]["issues"] == first["qc"]["final"]["issues"]


# ── from test_constitutive_restatement.py ──────────────────────────────────────────
# Regression (showcase run 2026-10-06): the restatement gate judges a 1.x
# constitutive (part, whole) pair under the strict-pair rubric, but the
# repair routing looked the pair up in the EDGE narrator map and crashed
# with KeyError(('D2', 'D')) half an hour into the run. Constitutive pairs
# now have a narrator (the later-written member) and definition wording.

@needs_pf
def test_flagged_constitutive_pair_is_repaired_not_fatal():
    g = build()
    K = ids(g)
    leg = cg.skeleton(cg.load(g.to_json()))
    narr = structure.narrators(leg)
    # cause side: the PART is written after the whole it defines
    assert narr[(K["C"], K["B"])] == K["C"] and narr[(K["D"], K["B"])] == K["D"]
    # real edges keep their narrators
    assert narr[(K["A"], K["H"])] == K["A"] and narr[(K["H"], K["E"])] == K["E"]
    doc = g.to_json()
    base = oracle_mock(doc)
    part, whole = K["D"], K["B"]
    flagged_once, repair_fb = [], []

    def stub(kind, schema, system, user):
        if kind == "qc_restatement":
            hit = (f'X: "claim {part} holds"' in user
                   and f'Y: "claim {whole} holds"' in user and len(flagged_once) < 2)
            if hit:
                flagged_once.append(user)
            return RestatementVerdict(restatement=bool(hit),
                                      note="the part just restates the whole"
                                      if hit else "")
        if kind == "annotate_repair" and "write the part as a DIFFERENT fact" in user:
            repair_fb.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, qc_rounds=1,
                       log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    rg = res["qc"]["pass-1"]["restatement_gate"]
    assert [(f["source"], f["target"]) for f in rg["failures"]] == [(part, whole)]
    assert rg["failures"][0]["kind"] == "rewording"
    assert rg["remaining"] == []
    # the PART was re-annotated with definition wording, not edge wording
    assert len(repair_fb) == 1
    assert "the whole it is a part of" in repair_fb[0]
    assert "outcome it acts on" not in repair_fb[0]
    assert not res["qc"]["final"]["issues"]            # a count: 0


def test_final_advisories_are_the_latest_judgments():
    """An advisory flag from the first pass on an item that a later pass
    re-judges clean (here: its blurb was rewritten for a reserved band
    word) is gone from the final report; the first pass's stays on record
    as `advisory_pass1` (s145 opus-20-oct review: stale advisories)."""
    from nl_wrapper.schemas import BlurbList, CredenceEstimate, NodeBlurb
    base = oracle_mock(GRAPH)
    seen = {"credence": 0, "blurbs": 0}

    def stub(kind, schema, system, user):
        if kind == "prior_blurbs" and "- node-1 (" in user and not seen["blurbs"]:
            seen["blurbs"] += 1
            # the first blurb states only its band: the echo screen repairs it
            out = base(kind=kind, schema=schema, system=system, user=user)
            return BlurbList(blurbs=[
                b if b.node_id != "node-1" else
                NodeBlurb(node_id="node-1",
                          blurb="this is unlikely, starting out, from the very outset.")
                for b in out.blurbs])
        if kind == "qc_credence" and "node-1 holds" in user.split("\n")[0]:
            seen["credence"] += 1
            gold = next(n["credence"] for n in GRAPH["nodes"] if n["id"] == "node-1")
            # one off-band read, never confirmed; every other read is in band
            return CredenceEstimate(probability=0.99 if seen["credence"] == 1 else gold)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, qc_rounds=2,
                       log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    cred = res["qc"]["pass-1"]["credence_gate"]
    assert [f["node"] for f in cred["advisory_pass1"]] == ["node-1"]
    assert cred["advisory"] == []
    assert res["qc"]["final"]["credence_gate"]["advisory"] == []


def test_register_hints_change_only_with_the_claims(monkeypatch):
    """The cluster and isolation hints are part of claim checks'
    fingerprints: a register re-read over the same claims (the text phase's,
    reports and sources added) keeps them, so no pair judged against
    unchanged claims looks unjudged at the end; a changed claim re-derives
    them."""
    from types import SimpleNamespace
    reads = []
    monkeypatch.setattr(qc, "build_entity_register",
                        lambda client, items, **kw: reads.append(dict(items)) or object())
    monkeypatch.setattr(qc, "entity_name_warnings", lambda reg, n2s, **kw: [])
    monkeypatch.setattr(qc, "entity_cluster_hints", lambda w: {"read": len(reads)})
    monkeypatch.setattr(qc, "conflict_pairs", lambda reg, ids: {"read": len(reads)})
    d = SimpleNamespace(evidence_texts={}, _register_fp=None,
                        entity_register=None, _hints_claims=None, entity_hints={},
                        conflict_hints={}, n2s={}, hyp_id="H", client=None,
                        graph={"nodes": [], "edges": []},
                        topic=SimpleNamespace(world="w", hypothesis="h"),
                        glossary={"a": "claim a"})
    d.try_ = lambda desc, fn, default=None: fn()
    d.register_items = lambda gl=None: dict(gl or d.glossary, **{
        f"{k}/evidence": v for k, v in d.evidence_texts.items()})
    stage2.Decoration.refresh_register(d)
    assert d.entity_hints == {"read": 1} and d.conflict_hints == {"read": 1}
    d.evidence_texts = {"a": "a report"}        # the text phase: claims unchanged
    stage2.Decoration.refresh_register(d)
    assert len(reads) == 2 and d.entity_hints == {"read": 1}
    d.glossary = {"a": "claim a, rewritten"}    # a claim edit
    stage2.Decoration.refresh_register(d)
    assert d.entity_hints == {"read": 3} and d.conflict_hints == {"read": 3}
