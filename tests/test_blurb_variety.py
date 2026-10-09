"""The deterministic blurb source-variety net: unit checks on the text
analysis (frame stripping, proper-noun phrases, shared n-grams, register
exclusions) and pipeline routing (step-3b repair, verification sweep,
healing rounds). Offline, no API."""
from nl_wrapper import calibration as C
from nl_wrapper import pipeline, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import ChunkBlurbs, NodeBlurb

GRAPH = {"nodes": [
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

COLLIDING = "the Vellmark Registry attests this near {p}%"


def _filled(nid, core):
    return reasons.fill_blurb(core, f"claim {nid} holds")


# ── unit: the text analysis ────────────────────────────────────────────────

def test_named_source_collision_flagged():
    pr = {"node-1": _filled("node-1", "the Vellmark Registry attests this"),
          "node-2": _filled("node-2", "per the Vellmark Registry this is "
                                      "doubted")}
    fails = qc.blurb_variety(pr)
    kinds = {f["kind"] for f in fails}
    assert "named_source" in kinds, fails
    f = next(f for f in fails if f["kind"] == "named_source")
    assert f["nodes"] == ["node-1", "node-2"]
    assert f["phrase"] == "vellmark registry"


def test_shared_phrase_scoped_by_coparenthood():
    pr = {"node-1": _filled("node-1", "a note from the tower's maintenance "
                                      "crew alleges this"),
          "node-2": _filled("node-2", "the tower's maintenance crew logged "
                                      "this in passing")}
    # without graph context (or when the pair are not co-parents): warning
    out = qc.blurb_variety(pr)
    assert [f["level"] for f in out
            if f["kind"] == "shared_phrase"] == ["warning"], out
    # co-parents — sources of a common target: hard failure
    sib_graph = {"nodes": [], "edges": [
        {"source": "node-1", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
        {"source": "node-2", "target": "hypothesis", "etype": "defeas",
         "lr": 2.0}]}
    out = qc.blurb_variety(pr, sib_graph)
    assert [f["level"] for f in out
            if f["kind"] == "shared_phrase"] == ["failure"], out


def test_register_scaffolding_not_flagged():
    # attribution verbs + hedge adverbs + rumor-tier nouns are the rung's
    # voice, not a source identity — windows made only of them are ignored
    pr = {"node-1": _filled("node-1", "a dockside whisper alleges this, "
                                      "though such whispers are rarely "
                                      "reliable"),
          "node-2": _filled("node-2", "a quayside tale mentions this, "
                                      "though such whispers are rarely "
                                      "borne out")}
    assert qc.blurb_variety(pr) == []


def test_register_and_fallback_language_not_flagged():
    # prescribed SOURCE_LADDER phrasing is shared by design — excluded
    rung = C.SOURCE_LADDER[1]
    pr = {"node-1": _filled("node-1", rung["internal"]
                            + "; a dockhand's letter alleges this"),
          "node-2": _filled("node-2", rung["internal"]
                            + "; a customs stamp suggests this")}
    assert qc.blurb_variety(pr) == []
    # two deterministic fallback blurbs of the same rung: identical by
    # design, skipped entirely
    pr = {"node-1": _filled("node-1", rung["fallback"]),
          "node-2": _filled("node-2", rung["fallback"])}
    assert qc.blurb_variety(pr) == []


def test_frame_text_never_compared():
    # both frames quote the SAME claim — the quoted frame and boilerplate
    # suffix must be stripped before comparison
    prop = "the northern dam failed during the spring flood season entirely"
    pr = {"node-1": reasons.fill_blurb("a market rumor attests this", prop),
          "node-2": reasons.fill_blurb("an old census entry implies this",
                                       prop)}
    assert qc.blurb_variety(pr) == []
    assert qc.blurb_core(pr["node-1"]) == "a market rumor attests this."


def test_distinct_sources_pass():
    pr = {"node-1": _filled("node-1", "Harbormaster Voss's tide log "
                                      "records this"),
          "node-2": _filled("node-2", "a Guild of Lampwrights petition "
                                      "presumes this")}
    assert qc.blurb_variety(pr) == []


def test_mock_blurbs_are_collision_free():
    pr = {nid: _filled(nid, pipeline.mock_blurb(nid, 0.5))
          for nid in ("node-1", "node-2", "node-3")}
    assert qc.blurb_variety(pr) == []


# ── pipeline: step-3b detect → repair → recheck ────────────────────────────

def test_step3b_repairs_collision_and_reports():
    nmap = {n["id"]: n for n in GRAPH["nodes"]}
    base = pipeline.oracle_mock(GRAPH)
    fb_calls = []

    def stub(kind, schema, system, user):
        if kind == "prior_blurbs":
            if "REVISION FEEDBACK" in user:
                fb_calls.append(user)
                return base(kind=kind, schema=schema, system=system,
                            user=user)
            return ChunkBlurbs(blurbs=[NodeBlurb(
                node_id=i,
                blurb=COLLIDING.format(
                    p=f"{nmap[i]['prior'] * 100:.0f}"))
                for i in ("node-1", "node-2")])
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["blurb_variety"]
    assert rep["checked"] == 2
    assert rep["failures"] and rep["remaining"] == [], rep
    # named-source reuse is a failure anywhere; the shared wording between
    # these NON-co-parent nodes is a warning (node-1 and node-2 feed
    # different targets)
    assert {f["kind"] for f in rep["failures"]} == {"named_source"}
    assert {f["kind"] for f in rep["warnings"]} == {"shared_phrase"}
    # the repair prompt quoted the collision
    assert len(fb_calls) == 1 and "vellmark registry" in fb_calls[0]
    assert res["qc"]["final"]["blurb_variety"] == []


def test_prior_blurbs_chunk_only_restricts_generation():
    from types import SimpleNamespace
    g = {"nodes": [{"id": "node-1", "ntype": "ordinary", "prior": 0.4},
                   {"id": "node-2", "ntype": "ordinary", "prior": 0.3}],
         "edges": []}
    gl = {"node-1": "claim node-1 holds", "node-2": "claim node-2 holds"}
    topic = SimpleNamespace(world="w", tone="t")
    prompts = []

    def stub(kind, schema, system, user):
        prompts.append(user)
        return ChunkBlurbs(blurbs=[NodeBlurb(
            node_id=i, blurb=pipeline.mock_blurb(i, 0.4))
            for i in ("node-1", "node-2")])

    out = reasons.prior_blurbs_chunk(
        LLMClient(mock=stub), g, {"own": ["node-1", "node-2"]}, gl, topic,
        internal=set(), used=["existing blurb of node-1"],
        only={"node-2"})
    assert set(out) == {"node-2"}               # chunkmate untouched
    assert "Claims needing blurbs (1)" in prompts[0]
    assert "node-1 (" not in prompts[0]
    assert "existing blurb of node-1" in prompts[0]   # visible as used


def test_gate_repair_regenerates_only_flagged_blurb():
    """A prior-gate failure on one node must regenerate ONLY that node's
    blurb; the chunkmate's blurb stays verbatim and appears in the regen
    prompt's ALREADY-USED list instead."""
    from nl_wrapper.schemas import PriorEstimate
    base = pipeline.oracle_mock(GRAPH)
    regen_prompts = []

    def stub(kind, schema, system, user):
        if kind == "prior_blurbs" and "REVISION FEEDBACK" in user:
            regen_prompts.append(user)
        if (kind == "qc_prior" and "node-1" in user
                and not regen_prompts):
            # flag node-1's blurb until it is regenerated — persistently,
            # so the gate's escalation (median of 3) confirms the failure
            # rather than dismissing a lone noisy estimate
            return PriorEstimate(probability=0.99)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       log=lambda *a, **k: None)
    assert len(regen_prompts) == 1
    assert "Claims needing blurbs (1)" in regen_prompts[0]
    assert "- node-1 (" in regen_prompts[0]
    assert "- node-2 (" not in regen_prompts[0]
    # the untouched chunkmate is context, not a rewrite target
    assert pipeline.mock_blurb("node-2", 0.3) in regen_prompts[0]
    assert res["qc"]["final"]["changed_blurbs"] == []


def test_healing_round_repairs_surviving_collision():
    """A collision that survives the step-3b regen must be flagged by
    verification, routed to blurb regen in a healing round (ratchet kind
    'variety'), and re-verified clean."""
    nmap = {n["id"]: n for n in GRAPH["nodes"]}
    base = pipeline.oracle_mock(GRAPH)
    fb_calls = []

    def stub(kind, schema, system, user):
        if kind == "prior_blurbs":
            if "REVISION FEEDBACK" in user:
                fb_calls.append(user)
                if len(fb_calls) == 1:      # step-3b regen: still colliding
                    pass
                else:                       # heal:2 regen: fixed
                    return base(kind=kind, schema=schema, system=system,
                                user=user)
            return ChunkBlurbs(blurbs=[NodeBlurb(
                node_id=i,
                blurb=COLLIDING.format(
                    p=f"{nmap[i]['prior'] * 100:.0f}"))
                for i in ("node-1", "node-2")])
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, qc_rounds=2,
                       log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["blurb_variety"]
    assert rep["failures"] and rep["remaining"], rep
    hr = res["qc"]["pass-2"]["healing"]
    assert hr["blurb_regen_chunks"], hr
    assert res["qc"]["final"]["blurb_variety"] == []
    assert len(fb_calls) == 2
    # the healing feedback names the colliding pair and demands a new source
    assert "with the blurb for node-1" in fb_calls[1]
    assert "DIFFERENT source" in fb_calls[1]


def test_topic_furniture_is_not_a_named_source():
    """The case's own subject (the star the hypothesis names) appears in
    every entry about it; it is furniture, not a source vouching twice —
    exempt via `exempt_texts`, the same rule prop_variety applies."""
    pr = {"a": "“claim a”: The Dunmore catalogue's parallax for KIC-9 places it nearby.",
          "b": "“claim b”: The Lanmere image of KIC-9 resolves a thick disk."}
    assert any(f["kind"] == "named_source" and f["phrase"].lower().startswith("kic")
               for f in qc.blurb_variety(pr))
    hyp = "The anomalous dimming of star KIC-9 is caused by an orbiting dust cloud"
    assert [f for f in qc.blurb_variety(pr, exempt_texts=(hyp,))
            if f["kind"] == "named_source"] == []
