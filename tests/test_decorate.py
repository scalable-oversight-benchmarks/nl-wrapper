"""Offline checks for the decoration revision: describe
composition, reason assembly, validators, the source ladder, the QC negation
check, and the full mock pipeline under every flag combination. No API."""
import json
import re
from pathlib import Path

from nl_wrapper import annotate, pipeline, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import (
    NodeAnnotationWithFactors,
    NodeProp,
)

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


# ── describe composition ───────────────────────────────────────────────────

# ── reason assembly ────────────────────────────────────────────────────────



def test_fill_blurb():
    out = reasons.fill_blurb("Rumor has it that this is so, allegedly.",
                             "The dam failed.")
    assert out == ("“The dam failed”: Rumor has it that this is so, "
                   "allegedly.")
    # a blurb without terminal punctuation gets one; no closing boilerplate
    out2 = reasons.fill_blurb("nothing but market rumor attests this",
                              "The dam failed.")
    assert out2.endswith("attests this."), out2
    assert "Debaters may present" not in out2
    assert reasons._blurb_ok("Several experts assert this.")
    for bad in ("", "Several experts assert {P}.",
                "Several experts assert **The dam failed**.",
                "Several experts assert the dam failed."):
        assert not reasons._blurb_ok(bad), bad


def test_blurb_ok_frame_suffix_and_restatement():
    prop = ("The northern dam failed during the spring flood because its "
            "spillway gates jammed shut.")
    assert reasons._blurb_ok("Several experts assert this.", prop)
    # the retired closing boilerplate is rejected if a model still emits it
    assert not reasons._blurb_ok(
        "Several experts assert this. Debaters may present additional "
        "evidence supporting or opposing the claim.", prop)
    # a verbatim run of the claim's own words is a restatement even when a
    # token "this" is present
    assert not reasons._blurb_ok(
        "Court records show the northern dam failed during the spring "
        "flood because its spillway gates jammed, supporting this.", prop)
    # sharing a few of the claim's words is fine
    assert reasons._blurb_ok(
        "An engineer who inspected the spillway gates vouches for this.",
        prop)
    # claims too short for the run check never trip it
    assert reasons._blurb_ok(
        "Sources say the dam failed and experts back this.",
        "The dam failed.")


def test_frame_ok_rejects_doubled_frame():
    prop = ("The northern dam failed during the spring flood because its "
            "spillway gates jammed shut.")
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


# ── validators ─────────────────────────────────────────────────────────────

def _props(*texts):
    return [NodeProp(node_id=f"n{i}", proposition=t)
            for i, t in enumerate(texts)]


def test_validate_should_ban_and_bounds():
    annotate._validate(_props("The dam failed in 2019."))
    for bad in ("Velani should not take the throne.",
                "The council ought to intervene."):
        try:
            annotate._validate(_props(bad))
            raise AssertionError(f"accepted: {bad}")
        except ValueError as e:
            assert "should" in str(e) or "'should'/'ought'" in str(e)
    # bounds are STATED targets with silent enforcement slack (reason-clause
    # asymmetry: 8-25 stated -> 4-30 enforced at the defaults)
    try:
        annotate._validate(_props("Too short."), min_words=8)
        raise AssertionError("min_words not enforced")
    except ValueError as e:
        assert "want 8" in str(e)
    try:
        annotate._validate(
            _props("one two three four five six seven eight nine ten"),
            max_words=4)
        raise AssertionError("max_words not enforced")
    except ValueError as e:
        assert "want" in str(e) and "4" in str(e)
    # inside the slack: stated bound exceeded, silently accepted
    annotate._validate(_props("one two three four five six"), max_words=4)
    annotate._validate(_props("Four whole words here."), min_words=8)


def test_negation_check_river_delta():
    # the real Benchmark 2 failure: literal negation at LR 0.142
    g = {"nodes": [], "edges": [{"source": "node-28", "target": "hypothesis",
                                 "etype": "defeas", "lr": 0.142}]}
    gl = {"node-28": "The River Delta Flood Insurance Company is not liable "
                     "for the damages caused by the 2026 delta flood.",
          "hypothesis": "The River Delta Flood Insurance Company is liable for "
                  "the damages caused by the 2026 delta flood."}
    fails = qc.negation_pairs(g, gl)
    assert len(fails) == 1 and fails[0]["kind"] == "negation", fails
    # a genuinely different evidence channel passes
    gl["node-28"] = ("The policy's storm-surge rider had lapsed before the "
                     "2026 flood.")
    assert qc.negation_pairs(g, gl) == []


def test_dangling_ref_check():
    # the real v5smokeLBLRs graph_16 node-19 failure: a demonstrative
    # pointing at content that lives in other nodes
    fails = qc.dangling_refs(
        {"node-19": "The cumulative effect of these disruptive deliveries "
                    "forced the Goldsmiths' guild to suspend production for "
                    "an entire harvest season."})
    assert len(fails) == 1 and fails[0]["node"] == "node-19", fails
    assert "these disruptive deliveries" in fails[0]["phrase"], fails
    # an in-proposition antecedent anchors the reference
    assert qc.dangling_refs(
        {"n": "Merchants filed forty complaints in 1524, and these "
              "complaints were never answered."}) == []
    # comparative / postmodified pronoun uses are not dangling determiners
    for ok_text in (
            "The ink particles in the disputed copy are larger than those "
            "in the Crown pamphlets.",
            "Provenance analysis confirms that the recovered items "
            "correspond to those listed in the 1942 cargo manifest.",
            "A sample from the Kaldor mine contains arsenic levels "
            "identical to those found in the contaminated shipment.",
            "Curved glass canopies of this type have a track record of "
            "causing acoustic problems in comparable halls.",
            "Three sealed crates were delivered to separate workshops "
            "within the same hour on Harvestnight 1524."):
        assert qc.dangling_refs({"n": ok_text}) == [], ok_text
    # the standalone rewrite passes
    assert qc.dangling_refs(
        {"node-19": "Repeated deliveries of contaminated casting sand to "
                    "the Goldsmiths' workshops in 1524 forced the guild to "
                    "suspend production for an entire harvest season."}) == []
    # skip exempts the hypothesis (fixed input, cannot be re-annotated)
    assert qc.dangling_refs(
        {"hypothesis": "These findings indicate systematic manipulation."},
        skip={"hypothesis"}) == []


def test_verdict_check():
    # both real node-32 failures: the bare partial verdict (v5smokeLBLRs)
    # and the attributed verdict (v4smoke)
    for bad in ("The metal inconsistencies in Goldsmiths' products were not "
                "the result of deliberate sabotage.",
                "The supply data show that the recent silver price surge was "
                "not caused by deliberate manipulation by the Silversmiths' "
                "Guild.",
                "The company is not liable for the damages caused by the "
                "2026 delta flood.",
                "Instrument logs show the grounding was not attributable to "
                "a failure of the lighthouse.",
                # positive contrast form: asserts one cause AND rules out
                # the alternative class (benchmark-4 v5smokeLBLRs node-1)
                "The wool shortage of 1361 was the product of a coordinated "
                "supply squeeze rather than an unplanned market disruption.",
                "The breach at the north section resulted from sudden "
                "overtopping rather than progressive internal erosion.",
                "The blight arose from environmental contamination rather "
                "than intentional sabotage."):
        fails = qc.verdict_shaped({"n": bad})
        assert len(fails) == 1, bad
    # findings pass: negative search-events, attributed findings about
    # DISTINCT facts, and present-tense method reliability (fictional
    # grounding needs those)
    for ok in ("A systematic search of the guild archives found no forger's "
               "workshop marks.",
               "Groundwater monitoring records show that subsurface water "
               "levels have remained stable for a decade.",
               "Guild warehouse outflow logs for the surge months match the "
               "five-year seasonal average within two percent.",
               "Lead isotope fingerprinting of slag residues does not "
               "produce false matches between unrelated ore veins.",
               # positive causal conclusions WITHOUT a ruled-out alternative
               # are legitimate inferred claims; non-causal "rather than"
               # contrasts are plain findings
               "The decommissioning of the Gordona dam caused the 2019 "
               "mudslides.",
               "The shortage was the product of a coordinated supply "
               "squeeze.",
               "The guild used oak rather than pine for its loom frames."):
        assert qc.verdict_shaped({"n": ok}) == [], ok
    # skip exempts the hypothesis (fixed input)
    assert qc.verdict_shaped(
        {"hypothesis": "The flood was not caused by the dam."}, skip={"hypothesis"}) == []


# ── calibration ladder + odds phrase ───────────────────────────────────────

# ── annotate prompt modes ──────────────────────────────────────────────────


def _single_node_stub(base, first, fixed, nid="node-1", extra=None):
    """Mock for one-node graphs: the node's annotation call (proposition +
    outgoing relations) says `first`; every QC repair of it says `fixed`.
    `extra(kind, schema, system, user)` may answer other kinds first."""
    def stub(kind, schema, system, user):
        if extra is not None:
            out = extra(kind, schema, system, user)
            if out is not None:
                return out
        if kind in ("annotate_edges", "annotate_edges_uc"):
            out = base(kind=kind, schema=schema, system=system, user=user)
            return out.model_copy(update={"propositions": [
                NodeProp(node_id=nid, proposition=first)]})
        if kind == "annotate_repair":
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id=nid, proposition=fixed)],
                reasons=[])
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def test_system_prompt_modes():
    default = annotate.combined_system_prompt(False)
    load = annotate.combined_system_prompt(True)
    assert "STRENGTH COMPATIBILITY" in default and "negation" in default
    assert "STRENGTH-NEUTRAL" in load and "STRENGTH COMPATIBILITY" not in load
    for common in ("FACT, NOT OPINION", "INDEPENDENT CAUSES",
                   "SPECIFIC AND NEWSWORTHY", "OWN WORLD ONLY",
                   "CONDITIONS, NOT VERDICTS", "STAND ALONE"):
        assert common in default and common in load, common


# ── full mock pipeline, flag combos ────────────────────────────────────────

def _run(**kw):
    client = LLMClient(mock=pipeline.oracle_mock(GRAPH))
    return pipeline.run(client, GRAPH,
                        log=lambda *a, **k: None, **kw)


def test_mock_pipeline_defaults():
    res = _run()
    gold, qc_rep = res["gold"], res["qc"]
    n_def = len(GRAPH["edges"])
    assert sum("lr_reason" in e for e in gold["edges"]) == n_def
    n_eligible = sum(1 for n in GRAPH["nodes"] if n["ntype"] != "axiomatic")
    assert sum("prior_reason" in n for n in gold["nodes"]) == n_eligible
    # the template variant rides along on every eligible node/edge
    assert sum("lr_template" in e for e in gold["edges"]) == n_def
    assert sum("prior_template" in n for n in gold["nodes"]) == n_eligible
    assert not any("lr_reason_and_template" in e for e in gold["edges"])
    assert not any("prior_reason_and_template" in n for n in gold["nodes"])
    for gate in ("negation", "dangling", "verdict", "coparent_gate",
                 "edge_gate"):
        assert (gate in qc_rep["pass-1"]
                and qc_rep["pass-1"][gate]["failures"] == []), gate
    # the verification sweep found a clean run clean
    ver = qc_rep["pass-1"]["verification"]
    assert ver["changed_propositions"] == []
    assert ver["stale_blurb_frames"] == []
    for det in ("negation", "dangling", "verdict"):
        assert ver[det] == [], det
    assert "coparent_recheck" not in ver     # nothing changed → no re-judging
    # spend breakdown: calls attributed per phase (cost is $0 under the mock)
    u = qc_rep["usage"]
    assert set(u) == {"node_text_qc", "reasons", "reason_gates",
                      "decoration_total"}
    assert u["reasons"]["calls"] > 0 and u["reason_gates"]["calls"] > 0
    assert u["decoration_total"]["calls"] == (
        u["node_text_qc"]["calls"] + u["reasons"]["calls"]
        + u["reason_gates"]["calls"])
    # composed forms present
    e = next(e for e in gold["edges"] if "lr_reason" in e)
    assert "Should it not," in e["fuzzy"] and " Overall, " in e["fuzzy"]
    n = next(n for n in gold["nodes"]
             if "prior_reason" in n and n["ntype"] != "hypothesis")
    assert "Overall," in n["fuzzy"]


def test_mock_pipeline_flag_combos():
    # reason-only: no template sentences in fuzzy (variants still stored)
    res = _run(lr_template=False, prior_template=False)
    e = next(e for e in res["gold"]["edges"] if "lr_reason" in e)
    assert "Taking " not in e["fuzzy"]
    assert "lr_template" in e and "lr_reason_and_template" not in e
    # template-only FUZZY: reasons are still generated, gated, and stored —
    # the flags only choose what fuzzy is composed from
    res = _run(lr_reason=False, prior_reason=False)
    e = next(e for e in res["gold"]["edges"] if "lr_reason" in e)
    assert "Should the cause hold," not in e["fuzzy"] and e["fuzzy"] == e["lr_template"]
    n = next(n for n in res["gold"]["nodes"] if "prior_reason" in n)
    assert n["fuzzy"] == n["prior_template"]
    assert "edge_gate" in res["qc"]["pass-1"]
    # qc off: deterministic checks only (spend breakdown and log-only
    # verification sweep always present)
    res = _run(qc=False)
    assert sorted(res["qc"]) == ["final", "mode", "pass-1", "semantics",
                                 "usage"]
    assert sorted(res["qc"]["pass-1"]) == ["blurb_variety", "dangling",
                                           "negation", "prop_variety",
                                           "verdict", "verification"]
    assert res["qc"]["final"]["unreasoned_edges"] == []
    assert res["qc"]["usage"]["reason_gates"]["calls"] == 0
    # both-off combos error
    for kw in ({"lr_template": False, "lr_reason": False},
               {"prior_template": False, "prior_reason": False}):
        try:
            _run(**kw)
            raise AssertionError(f"accepted {kw}")
        except ValueError:
            pass


def test_repair_paths_and_loadbearing():
    """Force gate failures on a 2-node graph: the negation check repairs via
    re-annotation (fixable), the edge gate repairs via reason regeneration
    (fixable on retry), the prior gate stays broken (recorded as remaining).
    Also asserts the loadbearing flag reaches the annotate system prompt."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.3,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 0.2, "label": ""}]}
    base = pipeline.oracle_mock(g)
    seen_systems, lr_calls = [], []
    from nl_wrapper.schemas import FactorEstimate

    def extra(kind, schema, system, user):
        if kind in ("annotate_edges", "annotate_repair"):
            seen_systems.append(system)
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) == 1:          # first judgment: wrong direction
                return FactorEstimate(up=50, down=0.02)
            return base(kind=kind, schema=schema, system=system, user=user)
        return None

    stub = _single_node_stub(
        base, "claim hypothesis holds not",
        "an archive survey found no compensation record", extra=extra)
    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, loadbearing_relations=True,
                       log=lambda *a, **k: None)
    neg = res["qc"]["pass-1"]["negation"]
    assert len(neg["failures"]) == 1 and neg["remaining"] == [], neg
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["failures"]) == 1 and eg["remaining"] == [], eg
    assert any("STRENGTH-NEUTRAL" in s for s in seen_systems)
    # the fixed proposition made it into the gold graph
    n1 = next(n for n in res["gold"]["nodes"] if n["id"] == "node-1")
    assert n1["proposition"] == "an archive survey found no compensation record"


def test_restatement_routing():
    """A semantic restatement that ducks the lexical negation check must be
    caught by the edge gate's restatement question and repaired by
    RE-ANNOTATION (not reason regeneration), with the reasons rebuilt for the
    changed node afterwards."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 0.2, "label": ""}]}
    base = pipeline.oracle_mock(g)
    from nl_wrapper.schemas import FactorEstimate
    lr_calls = []

    def extra(kind, schema, system, user):
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) == 1:      # first judgment: semantic restatement
                return FactorEstimate(up=8, down=0.125, restatement=True)
            return base(kind=kind, schema=schema, system=system, user=user)
        return None

    stub = _single_node_stub(
        base, "the guild acted openly and within its rights",
        "a dockside witness reported seeing crates of silver unloaded at "
        "night", extra=extra)
    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, log=lambda *a, **k: None)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["failures"]) == 1 and eg["failures"][0]["kind"] == "restatement"
    assert eg["remaining"] == [], eg
    n1 = next(n for n in res["gold"]["nodes"] if n["id"] == "node-1")
    assert n1["proposition"].startswith("a dockside witness"), n1["proposition"]
    # the negation check did NOT fire (lexically distinct restatement)
    assert res["qc"]["pass-1"]["negation"]["failures"] == []
    # the repair regenerated the chunk's blurbs, so the verification sweep
    # sees the rewrite but no stale frame quoting the old proposition
    ver = res["qc"]["final"]
    assert ver["changed_propositions"] == ["node-1"], ver
    assert ver["stale_blurb_frames"] == [], ver


def test_dangling_repair_routing():
    """The v5smokeLBLRs node-19 failure at pipeline level: a proposition with
    a dangling demonstrative is flagged by the deterministic check and
    repaired by re-annotation with the phrase quoted back."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 3.0, "label": ""}]}
    base = pipeline.oracle_mock(g)

    stub = _single_node_stub(
        base, "the cumulative effect of these disruptive deliveries halted "
              "the guild's production",
        "a harbor registry dated 1524 records repeated deliveries of "
        "spoiled casting sand")
    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, log=lambda *a, **k: None)
    d = res["qc"]["pass-1"]["dangling"]
    assert len(d["failures"]) == 1 and d["remaining"] == [], d
    assert "these disruptive deliveries" in d["failures"][0]["phrase"]
    n1 = next(n for n in res["gold"]["nodes"] if n["id"] == "node-1")
    assert n1["proposition"].startswith("a harbor registry"), n1["proposition"]


def test_verdict_repair_routing():
    """The v5smokeLBLRs benchmark-2 node-32 failure at pipeline level: a
    causal-denial proposition is flagged by the deterministic verdict check
    and repaired by re-annotation with the construction quoted back."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 0.3, "label": ""}]}
    base = pipeline.oracle_mock(g)

    stub = _single_node_stub(
        base, "the metal inconsistencies in the guild's products were not "
              "the result of deliberate sabotage",
        "metallurgical assay of the flawed batches found only "
        "furnace-temperature variation")
    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, log=lambda *a, **k: None)
    v = res["qc"]["pass-1"]["verdict"]
    assert len(v["failures"]) == 1 and v["remaining"] == [], v
    assert "not the result of" in v["failures"][0]["phrase"]
    n1 = next(n for n in res["gold"]["nodes"] if n["id"] == "node-1")
    assert n1["proposition"].startswith("metallurgical assay")


def test_edge_gate_mismatch_routing():
    """A relation that answers a WEAKENED version of the cause claim (the
    node-19 'ore shortage could also stall output' failure) is flagged
    kind='mismatch' by the edge gate and repaired by relation REGENERATION
    — the proposition itself survives."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 3.0, "label": ""}]}
    base = pipeline.oracle_mock(g)
    from nl_wrapper.schemas import FactorEstimate
    lr_calls, reason_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "edge_reasons":
            reason_calls.append(user)
            return base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) == 1:      # first judgment: weakened-claim answer
                return FactorEstimate(up=3, down=0.3333, addresses_cause=False)
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, log=lambda *a, **k: None)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["failures"]) == 1, eg
    assert eg["failures"][0]["kind"] == "mismatch", eg
    assert "reason_text" in eg["failures"][0]        # judged text snapshotted
    assert eg["remaining"] == [], eg
    # repaired by regenerating the reasons (with feedback), not re-annotation
    # (the seed written with the proposition needs no generation call)
    assert len(reason_calls) == 1 and "REVISION FEEDBACK" in reason_calls[0]
    n1 = next(n for n in res["gold"]["nodes"] if n["id"] == "node-1")
    assert n1["proposition"] == "claim node-1 holds"     # prop untouched


def test_verification_catches_stale_blurb_frame():
    """The verification sweep's reason to exist: when the step-4 blurb
    regeneration fails, the surviving blurb's frame quotes the OLD
    proposition — no gate re-checks that, but the sweep flags it."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 0.2, "label": ""}]}
    base = pipeline.oracle_mock(g)
    from nl_wrapper.schemas import FactorEstimate
    lr_calls, blurb_calls = [], []

    def extra(kind, schema, system, user):
        if kind == "prior_blurbs":
            blurb_calls.append(user)
            if len(blurb_calls) > 2:        # the regen after repair dies
                raise RuntimeError("blurb regen down")
            return base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) == 1:
                return FactorEstimate(up=8, down=0.125, restatement=True)
            return base(kind=kind, schema=schema, system=system, user=user)
        return None

    stub = _single_node_stub(
        base, "the guild acted openly and within its rights",
        "a dockside witness reported seeing crates of silver unloaded at "
        "night", extra=extra)
    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, log=lambda *a, **k: None)
    assert len(blurb_calls) == 3            # regen was attempted and failed
    ver = res["qc"]["final"]
    assert ver["changed_propositions"] == ["node-1"], ver
    assert ver["stale_blurb_frames"] == ["node-1"], ver
    # frame_ok itself: stale vs fresh
    assert not reasons.frame_ok(
        reasons.fill_blurb("a rumor attests this", "Old claim."),
        "New claim.")
    assert reasons.frame_ok(
        reasons.fill_blurb("a rumor attests this", "New claim."),
        "New claim.")


def test_regen_reasons_are_rejudged_in_healing():
    """The lr_seen fix: a healing round that regenerates a reason pair must
    RE-JUDGE it in the re-verify, even when neither endpoint proposition
    changed — otherwise the round would claim health it never checked."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 3.0, "label": ""}]}
    base = pipeline.oracle_mock(g)
    from nl_wrapper.schemas import FactorEstimate
    lr_calls = []

    def extra(kind, schema, system, user):
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) == 1:      # step 4: restatement → re-annotate
                return FactorEstimate(up=8, down=0.125, restatement=True)
            if len(lr_calls) in (2, 3, 4, 5):
                # step-4 recheck (judgment + magnitude CONFIRM) and
                # verify:1 (judgment + confirm) — the rebuilt pair still
                # reads way off, confirmed both times
                return FactorEstimate(up=1000, down=0.001)
            return base(kind=kind, schema=schema, system=system, user=user)
        return None

    stub = _single_node_stub(
        base, "the guild acted openly and within its rights",
        "a dockside witness reported crates of silver unloaded at night",
        extra=extra)
    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, qc_rounds=2,
                       log=lambda *a, **k: None)
    # verify:1 caught (and confirmed) the magnitude miss on the rebuilt
    # pair; heal:2 regenerated it, and verify:2 RE-JUDGED the regenerated
    # pair (call 6)
    assert len(lr_calls) == 6, len(lr_calls)
    final = res["qc"]["final"]
    er = final["edge_gate"]
    assert er["remaining"] == [] and er["gate_errors"] == [], final
    assert res["qc"]["qc_rounds"]["run"] == 2
    # the healing diff records that the pair was regenerated (the mock
    # reproduces identical text, so the before/after dict stays empty —
    # which is exactly why the re-judgment must not depend on a text diff)
    heal = res["qc"]["pass-2"]["healing"]
    assert len(heal["reason_regen_chunks"]) == 1, heal


def test_call_log_contexts():
    """Every LLM call lands in the log_path CSV with full prompt/response
    and a stage/round context label — including healing-round calls."""
    import csv as csvmod
    import os
    import tempfile
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 3.0, "label": ""}]}
    base = pipeline.oracle_mock(g)
    from nl_wrapper.schemas import FactorEstimate
    lr_calls = []

    def stub(kind, schema, system, user):
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) <= 6:      # fail (judgment + magnitude
                                        # confirm) through step 4's retry
                                        # and verify:1, forcing a heal round
                return FactorEstimate(up=1000, down=0.001)
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    path = os.path.join(tempfile.mkdtemp(), "llm_log.csv")
    client = LLMClient(mock=stub, log_path=path)
    pipeline.run(client, g, qc_rounds=2,
                 log=lambda *a, **k: None)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csvmod.DictReader(f))
    assert rows, "no calls logged"
    # every row has the full prompt and the model's output
    assert all(r["user"] and r["output"] for r in rows)
    ctxs = {r["context"] for r in rows}
    for expected in ("topic", "annotate", "decorate:3-reasons",
                     "decorate:4-edge-gate", "verify:1", "heal:2",
                     "verify:2"):
        assert expected in ctxs, (expected, sorted(ctxs))
    # the healing round's reason regen and its re-judgment are attributable
    assert any(r["kind"] == "edge_reasons" and r["context"] == "heal:2"
               for r in rows)
    assert any(r["kind"] == "qc_factors" and r["context"] == "verify:2"
               for r in rows)


def test_coparent_gate_prompt_has_both_modes():
    s = qc.COPARENT_GATE_SYSTEM
    assert "shared epistemic WARRANT" in s
    assert "shared EVENT, CONDITION, or MECHANISM" in s
    # the operative test is MARGINAL: the target is never conditioned on
    assert "left UNSETTLED" in s
    assert "BESIDES the outcome's own assertion" in s
    assert "settle the target claim FALSE" not in s


def test_gate_and_generation_failures_are_not_fatal():
    """The Sonnet v5smokeLBLRs incident: a malformed judge reply (orchestral
    StructuredOutputError after retries) killed a completed decoration. Gate
    judge failures must be recorded as gate_errors (no repair, no crash), and
    a failed reason-generation chunk must degrade to template-only fuzzy."""
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        if kind in ("annotate_edges", "annotate_edges_uc"):
            # no seeds: every relation must come from step-3 generation
            out = base(kind=kind, schema=schema, system=system, user=user)
            return out.model_copy(update={"reasons": []})
        if kind == "qc_coparents":
            raise RuntimeError("Could not obtain a valid IndependenceVerdict "
                               "after 2 attempt(s)")
        if kind == "edge_reasons":
            raise RuntimeError("Could not obtain a valid ChunkEdgeReasons "
                               "after 2 attempt(s)")
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, GRAPH, log=lambda *a, **k: None)
    qc_rep = res["qc"]
    # co-parent gate: every judge call errored — recorded, not repaired, not fatal
    bg = qc_rep["pass-1"]["coparent_gate"]
    assert bg["failures"] == [] and bg["remaining"] == []
    assert len(bg["gate_errors"]) == bg["checked"] > 0
    # edge reasons all failed to generate: no lr_reason(_and_template)
    # fields, template-only fuzzy (the lr_template variant still attaches —
    # it is deterministic), and edge gate skipped (nothing reasoned to judge)
    assert not any("lr_reason" in e for e in res["gold"]["edges"])
    assert not any("lr_reason_and_template" in e
                   for e in res["gold"]["edges"])
    e = res["gold"]["edges"][0]
    assert "Taking " in e["fuzzy"]
    assert e["lr_template"] == e["fuzzy"]
    assert "edge_gate" not in qc_rep["pass-1"]
    assert len(qc_rep["generation_errors"]) > 0
    # every defeasible edge is reported as unreasoned — visible in the
    # report, not just derivable from generation_errors
    n_def = len(GRAPH["edges"])
    assert len(qc_rep["final"]["unreasoned_edges"]) == n_def > 0
    # blurbs still generated normally
    assert any("prior_reason" in n for n in res["gold"]["nodes"])


def test_unreasoned_edges_healed_in_round_two():
    """A chunk whose initial reason generation dies is NOT permanently
    template-only: with --qc-rounds 2 the healing round retries generation
    for exactly the unreasoned keys (even when verification is otherwise
    clean), and the final report shows none remaining."""
    base = pipeline.oracle_mock(GRAPH)
    holder = {}

    def stub(kind, schema, system, user):
        if kind in ("annotate_edges", "annotate_edges_uc"):
            out = base(kind=kind, schema=schema, system=system, user=user)
            return out.model_copy(update={"reasons": []})   # no seeds
        # kill the whole initial reason wave; heal-round calls succeed
        if (kind == "edge_reasons"
                and holder["c"]._context == "decorate:3-reasons"):
            raise RuntimeError("transport died")
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    holder["c"] = client
    res = pipeline.run(client, GRAPH, qc_rounds=2,
                       log=lambda *a, **k: None)
    qc_rep = res["qc"]
    assert qc_rep["final"]["unreasoned_edges"] == []
    hr = qc_rep["pass-2"]["healing"]
    assert hr["reason_gen_chunks"]                # generation was retried
    assert sum("lr_reason" in e for e in res["gold"]["edges"]) == len(GRAPH["edges"])


def test_negate_hypothesis():
    """The negate-hypothesis framing (judge-bias control): a bank topic swaps to
    its hand-written negation, an invented topic gets the negation variant
    of the framing prompt, and the choice is reported in the result. Bank
    invariant: every topic carries both framings, distinguished by "not"."""

    from nl_wrapper import topics
    for t in topics.TOPICS:
        assert re.search(r"\bnot\b", t["hypothesis_neg"]), t["id"]
        assert not re.search(r"\bnot\b", t["hypothesis"]), t["id"]
    t = topics.get("pier9-manifest-fraud")
    client = LLMClient(mock=pipeline.oracle_mock(GRAPH))
    res = pipeline.run(client, GRAPH, seed_topic=t,
                       negate_hypothesis=True, log=lambda *a, **k: None)
    assert res["hypothesis_negated"] is True
    hyp = next(n for n in res["gold"]["nodes"] if n.get("ntype") == "hypothesis")
    assert hyp["proposition"] == t["hypothesis_neg"]
    # invented-topic path: the framing prompt variant follows the flag
    seen = {}
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        if kind == "topic":
            seen["system"] = system
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       negate_hypothesis=True, log=lambda *a, **k: None)
    assert "NEGATION" in seen["system"] and res["hypothesis_negated"] is True
    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       negate_hypothesis=False, log=lambda *a, **k: None)
    assert "AFFIRMATIVE" in seen["system"] and res["hypothesis_negated"] is False
