"""Offline checks for the decoration revision: describe
composition, reason assembly, validators, the source ladder, the QC negation
check, and the full mock pipeline under every flag combination. No API."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

from nl_wrapper import annotate, describe, pipeline, qc, reasons
from nl_wrapper import calibration as C
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import (
    BlurbIndependence,
    ChunkEdgeReasons,
    EdgeReason,
    NodeProp,
    PriorEstimate,
)

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


# ── describe composition ───────────────────────────────────────────────────

def test_node_fuzzy_composition():
    """Default ("odds") semantics: the node sentence reads the number as
    the baseline given no evidence (conditional mood); the legacy "lr"
    sentence is still rendered byte-for-byte on request."""
    n = {"id": "x", "ntype": "ordinary", "prior": 0.5}
    plain = describe.node_fuzzy(n, "It rained.")
    assert plain == ('If none of the causes the case puts forward for it '
                     'held, the claim “It rained” would be as likely as not '
                     'to be true.'), plain
    legacy = describe.node_fuzzy(n, "It rained.", semantics="lr")
    assert legacy == ('Before the other evidence in the case is weighed, the '
                      'claim “It rained” is as likely as not to be '
                      'true.'), legacy
    blurb = "Several experts assert **It rained**"
    both = describe.node_fuzzy(n, "It rained.", blurb=blurb)
    assert both.startswith("Several experts assert")
    assert ". Overall, if none of the causes" in both, both
    only = describe.node_fuzzy(n, "It rained.", blurb=blurb, template=False)
    assert only == blurb + "."
    # template=False with no blurb falls back to the template (never empty)
    fallback = describe.node_fuzzy(n, "It rained.", template=False)
    assert fallback == plain
    # hyp and axiom framing never take a blurb
    hyp = describe.node_fuzzy({"id": "r", "ntype": "hypothesis", "prior": 0.5},
                               "P.", blurb=blurb)
    assert hyp.startswith("The question in dispute:")
    ax = describe.node_fuzzy({"id": "a", "ntype": "axiomatic", "prior": 1.0},
                             "P.", blurb=blurb)
    assert "beyond dispute by all parties" in ax


def test_edge_text_composition():
    e = {"etype": "defeas", "lr": 5.0}
    _, plain = describe.edge_text(e, "X.", "Y.")
    assert plain == ('“X” being true would lend moderate support to “Y”.')
    reason = "Hard to fake. That said, specialists could."
    _, both = describe.edge_text(e, "X.", "Y.", lr_reason=reason)
    assert both.startswith(reason) and (
        " Overall, “X” being true would lend" in both), both
    _, only = describe.edge_text(e, "X.", "Y.", lr_reason=reason,
                                 template=False)
    assert only == reason
    # attack template
    _, att = describe.edge_text({"etype": "defeas", "lr": 0.2}, "X.", "Y.")
    assert "grounds to doubt" in att
    # strict edges ignore reasons in every mode
    _, st = describe.edge_text({"etype": "strict"}, "X.", "Y.",
                               lr_reason=reason, template=False)
    assert "strictly (necessarily) brings about" in st and reason not in st


def test_enrich_raw_fields_and_flags():
    glossary = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}
    e0 = next(e for e in GRAPH["edges"]
              if not C.is_strict(e))
    key = (e0["source"], e0["target"])
    nid = e0["source"]
    kw = dict(prior_reasons={nid: "A rumor says **claim**"},
              lr_reasons={key: "Lead. That said, foil."})
    out = describe.enrich(GRAPH, glossary, **kw)
    node = next(n for n in out["nodes"] if n["id"] == nid)
    edge = next(e for e in out["edges"]
                if (e["source"], e["target"]) == key)
    assert node["prior_reason"] == "A rumor says **claim**"
    assert edge["lr_reason"] == "Lead. That said, foil."
    assert "Overall," in node["fuzzy"] and " Overall, " in edge["fuzzy"]
    # every composed variant is stored whatever the flags: the *_template
    # fields are the template-only fuzzy; fuzzy itself is the both-on
    # composition; the raw components stay verbatim; no *_reason_and_template
    assert "lr_reason_and_template" not in edge
    assert "prior_reason_and_template" not in node
    assert "Lead." not in edge["lr_template"]
    assert ("would lend" in edge["lr_template"]
            or "grounds to doubt" in edge["lr_template"])
    assert node["prior_template"].startswith("If none of the causes")
    assert out["semantics"] == "odds"
    # e0 carries an undercutter: NO field mentions it (the old suffix quoted
    # the undercutter's whole proposition — an unrevealed-node leak on edge
    # reveal, removed 2026-08-22); the undercut lives only in undercutter_id
    assert e0.get("undercutter_id")
    uc_prop = glossary[e0["undercutter_id"]]
    for field in ("proposition", "fuzzy", "lr_template", "lr_reason"):
        assert "voided" not in edge[field] and "does not apply" not in edge[field]
        assert uc_prop not in edge[field]
    # the *_reason flags drop the components from fuzzy but the stored
    # variants don't move
    t_only = describe.enrich(GRAPH, glossary, prior_reason=False,
                             lr_reason=False, **kw)
    edge_t = next(e for e in t_only["edges"]
                  if (e["source"], e["target"]) == key)
    node_t = next(n for n in t_only["nodes"] if n["id"] == nid)
    assert edge_t["fuzzy"] == edge["lr_template"]
    assert node_t["fuzzy"] == node["prior_template"]
    assert edge_t["lr_reason"] == edge["lr_reason"]
    assert node_t["prior_reason"] == node["prior_reason"]
    r_only = describe.enrich(GRAPH, glossary, prior_template=False,
                             lr_template=False, **kw)
    edge_r = next(e for e in r_only["edges"]
                  if (e["source"], e["target"]) == key)
    assert edge_r["fuzzy"].startswith("Lead. That said, foil.")
    assert edge_r["lr_template"] == edge["lr_template"]
    # hyp and axioms keep their fixed framing and never carry variants
    hyp = next(n for n in out["nodes"] if n.get("ntype") == "hypothesis")
    assert "prior_template" not in hyp
    # with nothing supplied, fuzzy is byte-identical to the legacy template
    # output (and the template-only variants are attached alongside)
    assert describe.enrich(GRAPH, glossary) == describe.enrich(
        GRAPH, glossary, prior_reasons=None, lr_reasons=None)
    plain = describe.enrich(GRAPH, glossary)
    for e in plain["edges"]:
        if not C.is_strict(e):
            assert e["lr_template"] == e["fuzzy"]
            assert "lr_reason" not in e and "lr_reason_and_template" not in e


# ── reason assembly ────────────────────────────────────────────────────────

def test_edge_reason_per_edge_salvage_and_direction_split():
    """One bad clause must cost ONLY its own edge: valid pairs survive, the
    retry covers just the failing pair, and a pair still failing is absent —
    never an exception. Promoting and inhibiting edges are generated in
    SEPARATE calls: promoters under EDGE_SYSTEM, inhibitors under
    ATTACK_EDGE_SYSTEM (fixed slots, inhibitor-flavored examples)."""
    g = {"nodes": [{"id": x, "ntype": "ordinary", "prior": 0.5}
                   for x in ("a", "b", "t")],
         "edges": [{"id": "e1", "source": "a", "target": "t",
                    "etype": "defeas", "lr": 3.0, "label": ""},
                   {"id": "e2", "source": "b", "target": "t",
                    "etype": "defeas", "lr": 0.3, "label": ""}]}
    chunk = {"id": "c1", "own": ["a", "b", "t"], "kind": "main",
             "undercuts": [], "targets": []}
    glossary = {x: f"claim {x} holds" for x in ("a", "b", "t")}
    topic = SimpleNamespace(world="w", tone="neutral")
    calls = []

    def stub(kind, schema, system, user):
        calls.append((system, user))
        pairs = list(zip(re.findall(r"source (\S+) ", user),
                         re.findall(r"target (\S+) ", user)))
        rs = []
        for s, t in pairs:
            good = "a plausible pathway carries this cause to its outcome"
            over = ("word " * 35).strip()          # 35 words: over the cap
            rs.append(EdgeReason(
                source=s, target=t,
                mechanism=over if s == "b" else good,
                exception="the outcome can still go the other way despite "
                          "it, though such cases stay rare"))
        return ChunkEdgeReasons(reasons=rs)

    out = reasons.edge_reasons_chunk(LLMClient(mock=stub), g, chunk,
                                     glossary, topic)
    assert ("a", "t") in out and ("b", "t") not in out
    # 3 calls: support group, attack group, attack retry
    assert len(calls) == 3
    sup, att, retry = calls
    assert sup[0] == reasons.EDGE_SYSTEM and "source a" in sup[1]
    assert "(the cause)" in sup[1] and "(the outcome)" in sup[1]
    assert att[0] == reasons.ATTACK_EDGE_SYSTEM and "source b" in att[1]
    assert "CONCESSION" in att[0]                         # fixed slots stated
    assert "OVERRIDE" in att[0] and "BYPASS" in att[0]    # route-around menu
    # both prompts state the causal convention and the clause contract
    for s in (reasons.EDGE_SYSTEM, reasons.ATTACK_EDGE_SYSTEM):
        assert "CAUSE to EFFECT" in s and "mechanism" in s and "exception" in s
    assert retry[0] == reasons.ATTACK_EDGE_SYSTEM
    assert "Inferences (1)" in retry[1]     # retry asks ONLY for the bad pair
    assert "want 8-16" in retry[1]          # states the strict target (the
                                            # enforced 4-30 slack is not
                                            # advertised — models overshoot)
    # loadbearing appends the suffix to BOTH base prompts
    calls.clear()
    reasons.edge_reasons_chunk(LLMClient(mock=stub), g, chunk, glossary,
                               topic, loadbearing=True)
    assert calls and all("LOAD-BEARING MODE" in s for s, _ in calls)
    # `only=` restricts generation to the given keys (support-only here)
    calls.clear()
    out = reasons.edge_reasons_chunk(LLMClient(mock=stub), g, chunk,
                                     glossary, topic, only={("a", "t")})
    assert set(out) == {("a", "t")} and len(calls) == 1


def test_assemble_relation_ordering():
    """The mechanism always leads and the exception follows, whatever the
    edge's polarity — both clauses are written for the world in which the
    cause holds, so there is no direction-dependent swap."""
    out = reasons.assemble_relation("the pathway fires", "it can still fail")
    assert out == "The pathway fires. That said, it can still fail."
    assert reasons.assemble_relation("x blocks y.", "y sneaks through ") == \
        "X blocks y. That said, y sneaks through."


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


def test_prior_blurbs_chunk_rejects_malformed_and_retries():
    from nl_wrapper.schemas import ChunkBlurbs, NodeBlurb
    g = {"nodes": [{"id": "node-1", "ntype": "ordinary", "prior": 0.4}],
         "edges": []}
    prop = ("The northern dam failed during the spring flood because its "
            "spillway gates jammed shut.")
    broken = ("The northern dam failed during the spring flood because "
              "its spillway gates jammed shut, and rumor attests this. "
              "Debaters may present additional evidence supporting or "
              "opposing the claim.")
    topic = SimpleNamespace(world="a river kingdom", tone="dry chronicle")
    calls = []

    def stub(kind, schema, system, user):
        calls.append(user)
        blurb = broken if len(calls) == 1 else "a market rumor attests this"
        return ChunkBlurbs(blurbs=[NodeBlurb(node_id="node-1", blurb=blurb)])

    out = reasons.prior_blurbs_chunk(
        LLMClient(mock=stub), g, {"own": ["node-1"]}, {"node-1": prop},
        topic, internal=set())
    assert len(calls) == 2                  # one retry, error quoted
    assert "YOUR PREVIOUS ATTEMPT FAILED" in calls[1]
    assert "boilerplate" in calls[1]
    assert reasons.FRAME_SUFFIX not in out["node-1"]
    assert "market rumor attests this" in out["node-1"]
    assert reasons.frame_ok(out["node-1"], prop)

    # both attempts malformed → the deterministic rung fallback ships
    calls.clear()

    def stub_bad(kind, schema, system, user):
        calls.append(user)
        return ChunkBlurbs(blurbs=[NodeBlurb(node_id="node-1",
                                             blurb=broken)])

    out = reasons.prior_blurbs_chunk(
        LLMClient(mock=stub_bad), g, {"own": ["node-1"]}, {"node-1": prop},
        topic, internal=set())
    assert len(calls) == 2
    fallback = C.ladder_rung(0.4)["fallback"]
    assert out["node-1"] == reasons.fill_blurb(fallback, prop)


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

def test_ladder_and_odds():
    assert C.ladder_rung(0.5)["rung"] == "contested claim"
    assert C.ladder_rung(0.9)["rung"] == "standard reference"
    assert C.ladder_rung(0.2)["rung"] == "rumor"
    for r in C.SOURCE_LADDER:
        # every ladder phrasing follows the blurb contract: refer to the
        # claim only as "this", never a {P} slot or a restatement
        for kind in ("root", "internal", "fallback"):   # "root" = no parents
            assert reasons._blurb_ok(r[kind]), (r["rung"], kind)
    assert C.odds_phrase(7.0) == "multiplies the odds by roughly 7x"
    assert C.odds_phrase(1 / 7.0) == "divides the odds by roughly 7x"
    block = C.ladder_block()
    assert "rumor" in block and "beyond dispute" not in block


def test_is_strict_both_schemas():
    # legacy schema: etype is the marker; strict edges carry lr None
    assert C.is_strict({"etype": "strict", "lr": None})
    assert C.is_strict({"etype": "strict", "lr": 9999})  # old files: etype decides
    assert not C.is_strict({"etype": "defeas", "lr": 3.0})
    assert not C.is_strict({"etype": "defeas", "lr": 9999})  # retired sentinel
    # native (probability-flow to_dict) edges: type "strict", lr None
    assert C.is_strict({"type": "strict", "lr": None})
    assert not C.is_strict({"type": "support/defeas", "lr": 1.85})
    assert not C.is_strict({"type": "rebut", "lr": 0.3})
    # a bare structural pseudo-edge (no type/lr keys) is not strict
    assert not C.is_strict({"source": "a", "target": "b"})


# ── annotate prompt modes ──────────────────────────────────────────────────

def test_system_prompt_modes():
    default = annotate.system_prompt(False)
    load = annotate.system_prompt(True)
    assert "STRENGTH COMPATIBILITY" in default and "negation" in default
    assert "STRENGTH-NEUTRAL" in load and "STRENGTH COMPATIBILITY" not in load
    for common in ("FACT, NOT OPINION", "INDEPENDENT CAUSES",
                   "SPECIFIC AND NEWSWORTHY", "OWN WORLD ONLY",
                   "CONDITIONS, NOT VERDICTS", "STAND ALONE"):
        assert common in default and common in load, common


# ── full mock pipeline, flag combos ────────────────────────────────────────

def _run(**kw):
    client = LLMClient(mock=pipeline.oracle_mock(GRAPH))
    return pipeline.run(client, GRAPH, annotate_mode="waves",
                        log=lambda *a, **k: None, **kw)


def test_mock_pipeline_defaults():
    res = _run()
    gold, qc_rep = res["gold"], res["qc"]
    n_def = sum(1 for e in GRAPH["edges"]
                if not C.is_strict(e))
    assert sum("lr_reason" in e for e in gold["edges"]) == n_def
    n_eligible = sum(1 for n in GRAPH["nodes"]
                     if n["ntype"] not in ("hypothesis", "axiomatic"))
    assert sum("prior_reason" in n for n in gold["nodes"]) == n_eligible
    # the template variant rides along on every eligible node/edge
    assert sum("lr_template" in e for e in gold["edges"]) == n_def
    assert sum("prior_template" in n for n in gold["nodes"]) == n_eligible
    assert not any("lr_reason_and_template" in e for e in gold["edges"])
    assert not any("prior_reason_and_template" in n for n in gold["nodes"])
    for gate in ("negation", "dangling", "verdict", "coparent_gate",
                 "edge_gate", "prior_gate", "blurb_gate"):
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
    assert "That said," in e["fuzzy"] and " Overall, " in e["fuzzy"]
    n = next(n for n in gold["nodes"] if "prior_reason" in n)
    assert "Overall," in n["fuzzy"]


def test_mock_pipeline_flag_combos():
    # reason-only: no template sentences in fuzzy (variants still stored)
    res = _run(lr_template=False, prior_template=False)
    e = next(e for e in res["gold"]["edges"] if "lr_reason" in e)
    assert ("would lend" not in e["fuzzy"]
            and "grounds to doubt" not in e["fuzzy"])
    assert "lr_template" in e and "lr_reason_and_template" not in e
    # template-only FUZZY: reasons are still generated, gated, and stored —
    # the flags only choose what fuzzy is composed from
    res = _run(lr_reason=False, prior_reason=False)
    e = next(e for e in res["gold"]["edges"] if "lr_reason" in e)
    assert "That said," not in e["fuzzy"] and e["fuzzy"] == e["lr_template"]
    n = next(n for n in res["gold"]["nodes"] if "prior_reason" in n)
    assert n["fuzzy"] == n["prior_template"]
    assert ("edge_gate" in res["qc"]["pass-1"]
            and "prior_gate" in res["qc"]["pass-1"])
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
    from nl_wrapper.schemas import ChunkAnnotation, LREstimate, PriorEstimate

    def stub(kind, schema, system, user):
        if kind == "annotate":
            seen_systems.append(system)
            fixed = "REVISION FEEDBACK" in user or "FAILED validation" in user
            return ChunkAnnotation(theme="t", propositions=[NodeProp(
                node_id="node-1",
                proposition=("an archive survey found no compensation record"
                             if fixed else "claim hypothesis holds not"))])
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) == 1:          # first judgment: wrong direction
                return LREstimate(lr=50.0)
            return base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_prior":              # broken forever: grader pins 0.99
            return PriorEstimate(probability=0.99)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", loadbearing_lrs=True,
                       log=lambda *a, **k: None)
    neg = res["qc"]["pass-1"]["negation"]
    assert len(neg["failures"]) == 1 and neg["remaining"] == [], neg
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["failures"]) == 1 and eg["remaining"] == [], eg
    pg = res["qc"]["pass-1"]["prior_gate"]
    assert len(pg["failures"]) == 1 and len(pg["remaining"]) == 1, pg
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
    from nl_wrapper.schemas import ChunkAnnotation, LREstimate
    lr_calls = []

    def stub(kind, schema, system, user):
        if kind == "annotate":
            fixed = "REVISION FEEDBACK" in user
            return ChunkAnnotation(theme="t", propositions=[NodeProp(
                node_id="node-1",
                proposition=("a dockside witness reported seeing crates of "
                             "silver unloaded at night" if fixed else
                             "the guild acted openly and within its rights"))])
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) == 1:      # first judgment: semantic restatement
                return LREstimate(lr=8.0, restatement=True)
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", log=lambda *a, **k: None)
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
    from nl_wrapper.schemas import ChunkAnnotation

    def stub(kind, schema, system, user):
        if kind == "annotate":
            fixed = "REVISION FEEDBACK" in user
            return ChunkAnnotation(theme="t", propositions=[NodeProp(
                node_id="node-1",
                proposition=("a harbor registry dated 1524 records repeated "
                             "deliveries of spoiled casting sand" if fixed
                             else "the cumulative effect of these disruptive "
                             "deliveries halted the guild's production"))])
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", log=lambda *a, **k: None)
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
    from nl_wrapper.schemas import ChunkAnnotation

    def stub(kind, schema, system, user):
        if kind == "annotate":
            fixed = "REVISION FEEDBACK" in user
            return ChunkAnnotation(theme="t", propositions=[NodeProp(
                node_id="node-1",
                proposition=("metallurgical assay of the flawed batches "
                             "found only furnace-temperature variation"
                             if fixed else
                             "the metal inconsistencies in the guild's "
                             "products were not the result of deliberate "
                             "sabotage"))])
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", log=lambda *a, **k: None)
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
    from nl_wrapper.schemas import LREstimate
    lr_calls, reason_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "edge_reasons":
            reason_calls.append(user)
            return base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) == 1:      # first judgment: weakened-claim answer
                return LREstimate(lr=3.0, addresses_cause=False)
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", log=lambda *a, **k: None)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["failures"]) == 1, eg
    assert eg["failures"][0]["kind"] == "mismatch", eg
    assert "reason_text" in eg["failures"][0]        # judged text snapshotted
    assert eg["remaining"] == [], eg
    # repaired by regenerating the reasons (with feedback), not re-annotation
    assert len(reason_calls) == 2 and "REVISION FEEDBACK" in reason_calls[1]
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
    from nl_wrapper.schemas import ChunkAnnotation, LREstimate
    lr_calls, blurb_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "annotate":
            fixed = "REVISION FEEDBACK" in user
            return ChunkAnnotation(theme="t", propositions=[NodeProp(
                node_id="node-1",
                proposition=("a dockside witness reported seeing crates of "
                             "silver unloaded at night" if fixed else
                             "the guild acted openly and within its rights"))])
        if kind == "prior_blurbs":
            blurb_calls.append(user)
            if len(blurb_calls) > 1:        # the regen after repair dies
                raise RuntimeError("blurb regen down")
            return base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) == 1:
                return LREstimate(lr=8.0, restatement=True)
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", log=lambda *a, **k: None)
    assert len(blurb_calls) == 2            # regen was attempted and failed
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


def test_blurb_regrade_and_healing_rounds():
    """A blurb rewritten by the blurb gate (step 6) must be re-graded for
    its prior band — the prior gate ran in step 5 and would otherwise never
    see it. Default qc_rounds=1 logs the drift; qc_rounds=2 heals it."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0},
            {"id": "node-2", "ntype": "ordinary", "prior": 0.3,
             "label": "node-2", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 3.0, "label": ""},
                   {"id": "e2", "source": "node-2", "target": "node-1",
                    "etype": "defeas", "lr": 2.0, "label": ""}]}
    from nl_wrapper.schemas import BlurbIndependence, ChunkBlurbs, NodeBlurb

    def make_stub():
        base = pipeline.oracle_mock(g)
        fb_calls, qcb_calls = [], []

        def stub(kind, schema, system, user):
            if kind == "prior_blurbs" and "REVISION FEEDBACK" in user:
                fb_calls.append(user)
                if len(fb_calls) == 1:   # step-6 regen: fixes independence
                    return ChunkBlurbs(blurbs=[   # but drifts off the band
                        NodeBlurb(node_id="node-1",
                                  blurb=pipeline.mock_blurb("node-1", 0.99)),
                        NodeBlurb(node_id="node-2",
                                  blurb=pipeline.mock_blurb("node-2", 0.3))])
                return base(kind=kind, schema=schema, system=system,
                            user=user)
            if kind == "qc_blurb":
                qcb_calls.append(user)
                if len(qcb_calls) == 1:  # first check: flag node-1
                    return BlurbIndependence(based_on_causes=True,
                                             note="stance rests on children")
                return base(kind=kind, schema=schema, system=system,
                            user=user)
            return base(kind=kind, schema=schema, system=system, user=user)
        return stub

    # default (log-only): the band drift is detected, not healed
    res = pipeline.run(LLMClient(mock=make_stub()), g, annotate_mode="waves",
                       log=lambda *a, **k: None)
    ver = res["qc"]["final"]
    assert ver["changed_blurbs"] == ["node-1"], ver
    pr = ver["prior_gate"]
    assert (len(pr["remaining"]) == 1
            and pr["remaining"][0]["node"] == "node-1"), pr
    assert "qc_rounds" not in res["qc"]
    # with a healing round, the same run converges to clean
    res = pipeline.run(LLMClient(mock=make_stub()), g, annotate_mode="waves",
                       qc_rounds=2, log=lambda *a, **k: None)
    ver = res["qc"]["final"]
    assert ver["prior_gate"]["remaining"] == [], ver
    assert res["qc"]["qc_rounds"] == {"requested": 2, "run": 2}
    # the full per-round history is preserved: pass-1's verification is
    # exactly what a --qc-rounds 1 run would have shipped as its final
    rounds = [res["qc"]["pass-1"]["verification"],
              res["qc"]["pass-2"]["verification"]]
    assert [r["round"] for r in rounds] == [1, 2]
    assert len(rounds[0]["prior_recheck"]["failures"]) == 1
    assert rounds[1].get("prior_recheck", {}).get("failures", []) == []
    # and the healing diff records the bad blurb it replaced
    heal = res["qc"]["pass-2"]["healing"]
    assert heal["round"] == 2
    assert "99%" in heal["blurbs"]["node-1"]["before"]
    assert "40%" in heal["blurbs"]["node-1"]["after"]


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
    from nl_wrapper.schemas import ChunkAnnotation, LREstimate
    lr_calls = []

    def stub(kind, schema, system, user):
        if kind == "annotate":
            fixed = "REVISION FEEDBACK" in user
            return ChunkAnnotation(theme="t", propositions=[NodeProp(
                node_id="node-1",
                proposition=("a dockside witness reported crates of silver "
                             "unloaded at night" if fixed else
                             "the guild acted openly and within its rights"))])
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) == 1:      # step 4: restatement → re-annotate
                return LREstimate(lr=8.0, restatement=True)
            if len(lr_calls) in (2, 3, 4, 5):
                # step-4 recheck (judgment + magnitude CONFIRM) and
                # verify:1 (judgment + confirm) — the rebuilt pair still
                # reads way off, confirmed both times
                return LREstimate(lr=1000.0)
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", qc_rounds=2,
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
    from nl_wrapper.schemas import LREstimate
    lr_calls = []

    def stub(kind, schema, system, user):
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) <= 6:      # fail (judgment + magnitude
                                        # confirm) through step 4's retry
                                        # and verify:1, forcing a heal round
                return LREstimate(lr=1000.0)
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    path = os.path.join(tempfile.mkdtemp(), "llm_log.csv")
    client = LLMClient(mock=stub, log_path=path)
    pipeline.run(client, g, annotate_mode="waves", qc_rounds=2,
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
    assert any(r["kind"] == "qc_lr" and r["context"] == "verify:2"
               for r in rows)


def test_coparent_gate_prompt_has_both_modes():
    s = qc.COPARENT_GATE_SYSTEM
    assert "shared epistemic WARRANT" in s
    assert "shared EVENT, CONDITION, or MECHANISM" in s
    # the operative test is MARGINAL: the target is never conditioned on
    assert "left UNSETTLED" in s
    assert "BESIDES the outcome's own assertion" in s
    assert "settle the target claim FALSE" not in s


def test_lead_direction_routing():
    """The benchmark-4 v5smokeLBLRs node-32 failure, in causal terms: the
    model wrote a mechanism clause that PROMOTES the outcome on an edge that
    inhibits it. The gate's lead_direction question catches it
    (kind='lead_direction') and repair regenerates the relation — the
    proposition survives."""
    g = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 0.2, "label": ""}]}
    base = pipeline.oracle_mock(g)
    from nl_wrapper.schemas import LREstimate
    lr_calls, reason_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "edge_reasons":
            reason_calls.append(user)
            return base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) == 1:  # judge: the mechanism reads as PROMOTING,
                                    # but the edge inhibits the outcome
                return LREstimate(lr=0.2, lead_direction="promotes")
            return base(kind=kind, schema=schema, system=system, user=user)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, g, annotate_mode="waves", log=lambda *a, **k: None)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["failures"]) == 1, eg
    assert eg["failures"][0]["kind"] == "lead_direction", eg
    assert eg["remaining"] == [], eg
    # repaired by regenerating the reasons (with feedback), not re-annotation
    assert len(reason_calls) == 2 and "REVISION FEEDBACK" in reason_calls[1]
    n1 = next(n for n in res["gold"]["nodes"] if n["id"] == "node-1")
    assert n1["proposition"] == "claim node-1 holds"     # prop untouched


def test_gate_and_generation_failures_are_not_fatal():
    """The Sonnet v5smokeLBLRs incident: a malformed judge reply (orchestral
    StructuredOutputError after retries) killed a completed decoration. Gate
    judge failures must be recorded as gate_errors (no repair, no crash), and
    a failed reason-generation chunk must degrade to template-only fuzzy."""
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        if kind == "qc_blurb":
            raise RuntimeError("Could not obtain a valid BlurbIndependence "
                               "after 2 attempt(s)")
        if kind == "edge_reasons":
            raise RuntimeError("Could not obtain a valid ChunkEdgeReasons "
                               "after 2 attempt(s)")
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    res = pipeline.run(client, GRAPH, annotate_mode="waves", log=lambda *a, **k: None)
    qc_rep = res["qc"]
    # blurb gate: every judge call errored — recorded, not repaired, not fatal
    bg = qc_rep["pass-1"]["blurb_gate"]
    assert bg["failures"] == [] and bg["remaining"] == []
    assert len(bg["gate_errors"]) == bg["checked"] > 0
    # edge reasons all failed to generate: no lr_reason(_and_template)
    # fields, template-only fuzzy (the lr_template variant still attaches —
    # it is deterministic), and edge gate skipped (nothing reasoned to judge)
    assert not any("lr_reason" in e for e in res["gold"]["edges"])
    assert not any("lr_reason_and_template" in e
                   for e in res["gold"]["edges"])
    e = next(e for e in res["gold"]["edges"]
             if not C.is_strict(e))
    assert "would lend" in e["fuzzy"] or "grounds to doubt" in e["fuzzy"]
    assert e["lr_template"] == e["fuzzy"]
    assert "edge_gate" not in qc_rep["pass-1"]
    assert len(qc_rep["generation_errors"]) > 0
    # every defeasible edge is reported as unreasoned — visible in the
    # report, not just derivable from generation_errors
    n_def = sum(1 for e in GRAPH["edges"] if not C.is_strict(e))
    assert len(qc_rep["final"]["unreasoned_edges"]) == n_def > 0
    # blurbs still generated and gated normally
    assert any("prior_reason" in n for n in res["gold"]["nodes"])
    assert qc_rep["pass-1"]["prior_gate"]["failures"] == []


def test_unreasoned_edges_healed_in_round_two():
    """A chunk whose initial reason generation dies is NOT permanently
    template-only: with --qc-rounds 2 the healing round retries generation
    for exactly the unreasoned keys (even when verification is otherwise
    clean), and the final report shows none remaining."""
    base = pipeline.oracle_mock(GRAPH)
    holder = {}

    def stub(kind, schema, system, user):
        # kill the whole initial reason wave; heal-round calls succeed
        if (kind == "edge_reasons"
                and holder["c"]._context == "decorate:3-reasons"):
            raise RuntimeError("transport died")
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    holder["c"] = client
    res = pipeline.run(client, GRAPH, annotate_mode="waves", qc_rounds=2,
                       log=lambda *a, **k: None)
    qc_rep = res["qc"]
    assert qc_rep["final"]["unreasoned_edges"] == []
    hr = qc_rep["pass-2"]["healing"]
    assert hr["reason_gen_chunks"]                # generation was retried
    n_def = sum(1 for e in GRAPH["edges"] if not C.is_strict(e))
    assert sum("lr_reason" in e for e in res["gold"]["edges"]) == n_def


def test_ratchet_reverts_traded_rewrite_and_accumulates_feedback():
    """The healing ratchet: a blurb that fails the prior gate (violation A),
    is rewritten into one that fails the blurb gate (violation B — a traded
    rewrite), must be REVERTED to the original text, and the next repair
    prompt must carry BOTH violations, not just the newest one."""
    base = pipeline.oracle_mock(GRAPH)
    nmap = {n["id"]: n for n in GRAPH["nodes"]}
    X = sorted(nid for nid in reasons.internal_ids(GRAPH)
               if nmap[nid].get("ntype") not in ("hypothesis", "axiomatic"))[0]
    p = nmap[X].get("prior", 0.5)
    gen = {"n": 0}
    prompts = []
    holder = {}

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "prior_blurbs":
            prompts.append((holder["c"]._context, user))
            for b in out.blurbs:
                if b.node_id == X:
                    gen["n"] += 1
                    # gen 1 and 2 identical (the step-5 repair reproduces the
                    # failing text); gen 3 is the heal:2 rewrite; gen 4+ heal:3
                    mark = {1: 1, 2: 1, 3: 2}.get(gen["n"], 3)
                    b.blurb = (f"independent sources place the standalone "
                               f"chance of this near {p * 100:.0f}% "
                               f"XMARK{mark}")
        if kind == "qc_prior" and "XMARK1" in user:
            # violation A: the original blurb grades far outside the band
            return PriorEstimate(probability=0.99 if p < 0.5 else 0.01)
        if kind == "qc_blurb" and "XMARK2" in user:
            # violation B: the rewrite reads as resting on the children
            return BlurbIndependence(based_on_causes=True,
                                     note="stance leans on case evidence")
        return out

    client = LLMClient(mock=stub)
    holder["c"] = client
    res = pipeline.run(client, GRAPH, qc_rounds=3,
                       log=lambda *a, **k: None)
    qc_rep = res["qc"]
    hr = [qc_rep["pass-2"]["healing"], qc_rep["pass-3"]["healing"]]
    # heal:2 repaired violation A only — no revert yet
    assert hr[0]["reverted"] == []
    # heal:3 saw the traded rewrite: reverted to the original text
    assert hr[1]["reverted"] == [f"blurb:{X}"]
    # heal:2's repair prompt carries only violation A; heal:3's carries BOTH
    heal2 = next(u for c, u in prompts if c == "heal:2")
    heal3 = next(u for c, u in prompts if c == "heal:3")
    assert "graded at" in heal2 and "restate as a background rate" not in heal2
    assert "graded at" in heal3 and "restate as a background rate" in heal3
    assert "ALL of the following at once" in heal3
    # the third rewrite (against combined feedback) passes both judges
    ver = qc_rep["final"]
    assert not ver["prior_gate"]["remaining"]
    assert not ver["blurb_gate"]["remaining"]
    node = next(n for n in res["gold"]["nodes"] if n["id"] == X)
    assert "XMARK3" in node["prior_reason"]


def test_negate_hypothesis():
    """The negate-hypothesis framing (judge-bias control): a bank topic swaps to
    its hand-written negation, an invented topic gets the negation variant
    of the framing prompt, and the choice is reported in the result. Bank
    invariant: every topic carries both framings, distinguished by "not"."""
    import re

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


if __name__ == "__main__":
    test_node_fuzzy_composition()
    test_edge_text_composition()
    test_enrich_raw_fields_and_flags()
    test_assemble_relation_ordering()
    test_fill_blurb()
    test_blurb_ok_frame_suffix_and_restatement()
    test_frame_ok_rejects_doubled_frame()
    test_prior_blurbs_chunk_rejects_malformed_and_retries()
    test_validate_should_ban_and_bounds()
    test_negation_check_river_delta()
    test_dangling_ref_check()
    test_verdict_check()
    test_ladder_and_odds()
    test_system_prompt_modes()
    test_mock_pipeline_defaults()
    test_mock_pipeline_flag_combos()
    test_repair_paths_and_loadbearing()
    test_restatement_routing()
    test_dangling_repair_routing()
    test_verdict_repair_routing()
    test_edge_gate_mismatch_routing()
    test_lead_direction_routing()
    test_verification_catches_stale_blurb_frame()
    test_blurb_regrade_and_healing_rounds()
    test_regen_reasons_are_rejudged_in_healing()
    test_call_log_contexts()
    test_coparent_gate_prompt_has_both_modes()
    test_gate_and_generation_failures_are_not_fatal()
    test_negate_hypothesis()
    print("ALL DECORATE TESTS PASSED")


def test_dedup_passes_case_block_to_rewrites():
    # two chunks emit the same proposition; the later one is re-annotated.
    # With case_block_for given (combined runs), the rewrite call carries
    # the ledger for exactly the colliding chunk; without it, None.
    from nl_wrapper.pipeline import _dedup_glossary
    from nl_wrapper.schemas import ChunkAnnotation, NodeProp

    def anns():
        return {
            "c1": ChunkAnnotation(theme="t1", propositions=[
                NodeProp(node_id="a", proposition="The dam broke in 1904.")]),
            "c2": ChunkAnnotation(theme="t2", propositions=[
                NodeProp(node_id="b", proposition="The dam broke in 1904.")]),
        }

    chunks = [{"id": "c1", "own": ["a"]}, {"id": "c2", "own": ["b"]}]
    got = []

    def reannotate(cid, taken, feedback=None, case_block=None, only=None):
        got.append((cid, sorted(only or []), case_block))
        return ChunkAnnotation(theme="t2", propositions=[
            NodeProp(node_id="b", proposition="A siren sounded at dawn.")])

    out, n = _dedup_glossary(chunks, anns(), reannotate, workers=2,
                             case_block_for=lambda cid, ns:
                             f"CASE[{cid}:{','.join(sorted(ns))}]")
    assert n == 1 and got == [("c2", ["b"], "CASE[c2:b]")]
    assert out["c2"].propositions[0].proposition == "A siren sounded at dawn."
    got.clear()
    out, n = _dedup_glossary(chunks, anns(), reannotate, workers=2)
    assert n == 1 and got == [("c2", ["b"], None)]


def test_prior_gate_escalates_on_failure():
    # single-sample noise must not flag a blurb: a lone out-of-band first
    # estimate escalates to two more; the median decides
    import threading

    from nl_wrapper.qc import check_prior

    class _C:
        def __init__(self, seq):
            self.seq = list(seq)
            self.calls = 0
            self._lock = threading.Lock()

        def structured(self, **kw):
            from nl_wrapper.schemas import PriorEstimate
            with self._lock:
                p = self.seq[self.calls]
                self.calls += 1
            return PriorEstimate(probability=p)

    node = {"id": "n", "prior": 0.6}
    # in-band first estimate: one call, pass
    c = _C([0.55])
    assert check_prior(c, node, "b") is None and c.calls == 1
    # noisy first estimate, median in-band: escalates, passes on median
    c = _C([0.2, 0.55, 0.65])
    assert check_prior(c, node, "b") is None and c.calls == 3
    # genuinely off blurb: median stays out, fails with all estimates kept
    c = _C([0.1, 0.15, 0.2])
    f = check_prior(c, node, "b")
    assert f is not None and c.calls == 3
    assert f["graded"] == 0.15 and len(f["estimates"]) == 3
    assert "median of 3" in f["note"]


def test_empirical_lr_bands_2026_08_25():
    """Pin the empirically calibrated 7-band scale: canonical titles, cut
    points, representative decodes, and variant decoding (variants accept
    on decode only; generation emits titles)."""
    ladder = [(1.2, "faint"), (2.0, "weak"), (3.0, "noticeable"),
              (5.0, "moderate"), (8.0, "firm"), (12.0, "strong"),
              (25.0, "compelling"), (100.0, "compelling")]
    for lr, word in ladder:
        assert C.lr_to_phrase(lr) == ("support", word), (lr, word)
        assert C.lr_to_phrase(1.0 / lr) == ("attack", word), (lr, word)
    # variants decode into their band's representative
    assert C.phrase_to_lr("slight", "support") == 1.3
    assert C.phrase_to_lr("mild", "attack") == 0.5
    assert C.phrase_to_lr("robust", "support") == 12.0
    assert C.phrase_to_lr("decisive", "support") == 30.0   # legacy canonical
    assert C.phrase_to_lr("overwhelming", "support") == 30.0
    # boundary-unstable words were deliberately excluded from decoding
    import pytest
    for dropped in ("substantial", "considerable", "solid", "marginal"):
        with pytest.raises(KeyError):
            C.phrase_to_lr(dropped, "support")
    # prompts offer ONLY the titles for generation
    vocab = C.vocabulary_block()
    lr_section = vocab.split("STRENGTH words")[1]
    assert '"faint" < "weak" < "noticeable" < "moderate" < "firm" < ' \
           '"strong" < "compelling"' in lr_section
    assert "robust" not in lr_section and "mild" not in lr_section
