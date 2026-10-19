"""The deterministic blurb source-variety net: unit checks on the text
analysis (frame stripping, proper-noun phrases, shared n-grams, register
exclusions) and pipeline routing (step-3b repair, verification sweep,
healing rounds). Offline, no API."""
from nl_wrapper import pipeline, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import ChunkBlurbs, NodeBlurb

GRAPH = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4,
             "desc": ""},
            {"id": "node-2", "credence": 0.3,
             "desc": ""}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "lr": 3.0},
                   {"id": "e2", "source": "node-2", "target": "node-1",
                    "lr": 2.0}]}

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
        {"source": "node-1", "target": "hypothesis", "lr": 3.0},
        {"source": "node-2", "target": "hypothesis", "lr": 2.0}]}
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
            # the hypothesis keeps the oracle's blurb (a missing one falls
            # back to the band template, which the echo screen repairs)
            return ChunkBlurbs(blurbs=[NodeBlurb(
                node_id=i,
                blurb=COLLIDING.format(
                    p=f"{nmap[i]['credence'] * 100:.0f}"))
                for i in ("node-1", "node-2")] + [NodeBlurb(
                    node_id="hypothesis", blurb=pipeline.mock_blurb(
                        "hypothesis", nmap["hypothesis"].get("credence", 0.5)))])
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["blurb_variety"]
    assert rep["checked"] == 3          # every claim, the hypothesis included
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
    g = {"nodes": [{"id": "node-1", "credence": 0.4},
                   {"id": "node-2", "credence": 0.3}],
         "edges": []}
    gl = {"node-1": "claim node-1 holds", "node-2": "claim node-2 holds"}
    topic = SimpleNamespace(world="w", tone="t")
    prompts = []

    def stub(kind, schema, system, user):
        prompts.append(user)
        return ChunkBlurbs(blurbs=[NodeBlurb(
            node_id=i, blurb=pipeline.mock_blurb(i, 0.4))
            for i in ("node-1", "node-2")])

    out = reasons.blurbs_chunk(
        LLMClient(mock=stub), g, {"own": ["node-1", "node-2"]}, gl, topic,
        internal=set(), used=["existing blurb of node-1"],
        only={"node-2"})
    assert set(out) == {"node-2"}               # chunkmate untouched
    assert "Claims needing blurbs (1)" in prompts[0]
    assert "node-1 (" not in prompts[0]
    assert "existing blurb of node-1" in prompts[0]   # visible as used


def test_a_surviving_collision_gets_a_second_repair_round():
    """A collision the first repair does not clear is re-judged by the text
    phase's next pass and repaired again with the accumulated feedback,
    then judged clean."""
    nmap = {n["id"]: n for n in GRAPH["nodes"]}
    base = pipeline.oracle_mock(GRAPH)
    fb_calls = []

    def stub(kind, schema, system, user):
        if kind == "prior_blurbs":
            if "REVISION FEEDBACK" in user:
                fb_calls.append(user)
                if len(fb_calls) > 1:       # the second repair: fixed
                    return base(kind=kind, schema=schema, system=system,
                                user=user)
            # the hypothesis keeps the oracle's blurb (a missing one falls
            # back to the band template, which the echo screen repairs)
            return ChunkBlurbs(blurbs=[NodeBlurb(
                node_id=i,
                blurb=COLLIDING.format(
                    p=f"{nmap[i]['credence'] * 100:.0f}"))
                for i in ("node-1", "node-2")] + [NodeBlurb(
                    node_id="hypothesis", blurb=pipeline.mock_blurb(
                        "hypothesis", nmap["hypothesis"].get("credence", 0.5)))])
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, qc_rounds=2,
                       log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["blurb_variety"]
    assert rep["failures"] and rep["remaining"] == [], rep
    texts = res["qc"]["texts"]
    assert texts["repair_rounds"] == 2
    assert [r["findings"].get("blurb_variety", 0) for r in texts["rounds"]][:2] != [0, 0]
    assert res["qc"]["final"]["blurb_variety"] == []
    assert len(fb_calls) == 2
    # the feedback names the colliding pair and asks for a new framing —
    # never for a source (a blurb is a sourceless stance)
    assert "with the blurb for node-1" in fb_calls[1]
    assert "DIFFERENT framing" in fb_calls[1] and "names no source" in fb_calls[1]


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
