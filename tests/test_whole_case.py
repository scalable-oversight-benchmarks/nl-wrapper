"""Reports, sources and names across the whole case (phase C of the r3
review plan, 2026-10-15): the evidence writer sees every claim and every
report on file with its source; each report names its source; the
observation gate checks a report against every other claim and report;
an entity register merges aliases and its rules catch one source behind
several reports, things under two names, and invented things shared by
two strands (a cluster-gate hint)."""
import pytest

from nl_wrapper import qc, reasons, strands
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import _route_entity_sources, _route_observation
from nl_wrapper.schemas import (
    ChunkEvidence,
    Entity,
    EntityConflict,
    EntityMention,
    EntityRegister,
    NodeEvidence,
    ObservationIndependence,
)

# ── the evidence writer ────────────────────────────────────────────────────

class _Topic:
    world, tone, hypothesis = "an island lighthouse", "plain", "H"


GRAPH = {"nodes": [{"id": i} for i in ("n1", "n2", "n3")], "edges": [],
         "evidence": {"n1": {"p_if": 0.6, "p_if_not": 0.3, "factor": 2.0},
                      "n2": {"p_if": 0.6, "p_if_not": 0.3, "factor": 2.0}}}
GL = {"n1": "The relief party landed at the tower rocks",
      "n2": "A coat was found ashore", "n3": "No body entered the sea"}


def test_evidence_writer_sees_the_whole_case_and_names_a_source():
    calls = []

    def stub(kind, schema, system, user):
        calls.append((system, user))
        src = "" if len(calls) == 1 else "the harbour master's tide gauge"
        return ChunkEvidence(evidence=[NodeEvidence(
            node_id="n1", source=src,
            observation="The harbour master's tide gauge logged a boat alongside at dawn",
            effect="the odds of the claim rise mildly")])

    out = reasons.evidence_chunk(
        LLMClient(mock=stub), GRAPH, {"own": ["n1"]}, GL, _Topic(),
        used=[{"claim": "n2", "source": "the creel fishermen",
               "observation": "Creel fishermen logged a coat at the cove"}],
        names=["Crann tower", "the relief boat Teallach"])
    system, user = calls[0]
    # run-stable context (every claim, the named things) ends the cached
    # system prompt; the message carries its own claims and the used reports
    assert "THE CASE'S CLAIMS" in system and '"No body entered the sea"' in system
    assert "NAMED THINGS ALREADY IN THE CASE" in system and "Teallach" in system
    assert "No body entered the sea" not in user and "Teallach" not in user
    assert "[n2] source: the creel fishermen — Creel fishermen logged" in user
    assert "ONE SOURCE, ONE REPORT" in system and "THE WHOLE CASE" in system
    assert "source must name" in calls[1][1]                # retried for its source
    assert out["n1"]["source"] == "the harbour master's tide gauge"


# ── the observation gate, whole case ───────────────────────────────────────

def _obs(**verdict):
    seen = []

    def stub(kind, schema, system, user):
        seen.append((system, user))
        return ObservationIndependence(leans_on_linked=False, **verdict)
    return LLMClient(mock=stub), seen


def test_observation_gate_checks_other_claims_and_sources():
    case = {"claims": {"n1": GL["n1"], "n3": GL["n3"]},
            "reports": [{"claim": "n2", "source": "the creel fishermen", "observation": "x"},
                        {"claim": "n3", "source": "a naturalist", "observation": "o"}]}
    client, seen = _obs(presupposes_other=True, other_claim="n1")
    f = qc.check_observation(client, "n3", GL["n3"], "The landing lay unmarked",
                             {}, case=case, source="a naturalist")
    assert f["kind"] == "presupposes_other" and f["other_claim"] == "n1"
    system, user = seen[0]
    # the whole case is the cached prefix; the message names only the entry
    assert "THE CASE ON FILE" in system and "[n2] source: the creel fishermen" in system
    assert "the report on n3" in user and "(its source: a naturalist)" in user
    assert "creel fishermen" not in user
    client, _ = _obs(shared_source=True, source_of="n2")
    f = qc.check_observation(client, "n3", GL["n3"], "o", {}, case=case)
    assert f["kind"] == "shared_source" and f["source_of"] == "n2"
    # the entry's own claim and report never count as "another"
    client, _ = _obs(presupposes_other=True, other_claim="n3",
                     shared_source=True, source_of="n3")
    assert qc.check_observation(client, "n3", GL["n3"], "o", {}, case=case) is None


def test_a_dramatic_report_against_its_claim_may_read_as_a_denial():
    """A report at least "dramatic" against its claim all but rules the
    claim out by design: the denial flag does not apply to it (no
    confirmation call either); a weaker report's denial is still a finding."""
    client, seen = _obs(denies_claim=True, denied="clear unbroken water")
    assert qc.check_observation(client, "n3", GL["n3"], "o", {},
                                factor=0.1012) is None
    assert len(seen) == 1
    client, _ = _obs(denies_claim=True, denied="clear unbroken water")
    f = qc.check_observation(client, "n3", GL["n3"], "o", {}, factor=0.2)
    assert f["kind"] == "denies_claim" and f["confirmed"]


def test_observation_sweep_shares_one_system_prompt():
    graph = {"nodes": [{"id": k} for k in GL], "edges": []}
    ev = {k: {"observation": f"reading {k}", "source": f"source {k}"} for k in GL}
    client, seen = _obs()
    qc.run_observation_gate(client, graph, dict(GL), ev, workers=2)
    assert len(seen) == len(GL) and len({s for s, _ in seen}) == 1
    assert len({u for _, u in seen}) == len(GL)


class _D:
    owner = {"n1": "c1", "n2": "c1", "n3": "c2"}
    glossary = GL
    evidence_texts = {"n1": {"source": "the relief crew"},
                      "n2": {"source": "the relief crew"},
                      "n3": {"source": "x"}}

    @staticmethod
    def repair_pick(nodes):
        return sorted(nodes)[-1]

    @staticmethod
    def repair_cost(n):
        return {"n1": 3, "n2": 1, "n3": 2}[n]

    @staticmethod
    def _rank(n):
        return 0


def test_presupposition_and_shared_source_route_to_report_rewrites():
    f = {"node": "n3", "kind": "presupposes_other", "note": "n",
         "leans_on_linked": False, "restates_claim": False, "denies_claim": False,
         "presupposes_other": True, "other_claim": "n1",
         "shared_source": True, "source_of": "n2"}
    routed = {(k, kind) for k, kind, _ in _route_observation(_D, f)}
    assert (("evidence", "n3"), "observation_presupposes:n1") in routed
    assert (("evidence", "n3"), "shared_source:n2") in routed     # repair_pick: n3
    assert not any(kind == "observation_gate" for _, kind in routed)


# ── the entity register ────────────────────────────────────────────────────

def _register():
    return EntityRegister(entities=[
        Entity(name="the relief boat", kind="vessel", mentions=[
            EntityMention(item="n1/source", words="the relief tender Teallach"),
            EntityMention(item="n2/source", words="the relief cutter's cook"),
            EntityMention(item="n4/evidence", words="the relief coxswain")]),
        Entity(name="Crann", kind="place", setting=True, mentions=[
            EntityMention(item="n1/source", words="Crann"),
            EntityMention(item="n2/source", words="Crann")]),
        Entity(name="the creel fishermen", kind="group", mentions=[
            EntityMention(item="n17/blurb", words="creel-men"),
            EntityMention(item="n19", words="the fisher households")])],
        conflicts=[EntityConflict(entity="the relief boat",
                                  note="home port Kilbreck in n1-ve, Lamlash in n4-ve")])


def test_entity_rules():
    reg = _register()
    (f,) = qc.entity_shared_sources(reg)                 # the setting never counts
    assert f["entity"] == "the relief boat" and f["nodes"] == ["n1", "n2"]
    warns = qc.entity_name_warnings(reg, {"n1": "a", "n2": "a", "n4": "a",
                                          "n17": "b", "n19": "c"})
    kinds = [(w["kind"], w["entity"]) for w in warns]
    assert ("name_conflict", "the relief boat") in kinds
    assert ("cross_strand", "the creel fishermen") in kinds
    hints = qc.entity_cluster_hints(warns)
    assert set(hints) == {frozenset(("b", "c"))} and "creel" in hints[frozenset(("b", "c"))]


def test_register_keeps_known_tags_only():
    def stub(kind, schema, system, user):
        assert kind == "entity_register" and "[n1/source] the relief crew" in user
        return EntityRegister(entities=[Entity(name="x", mentions=[
            EntityMention(item="n1/source"), EntityMention(item="zz")]),
            Entity(name="y", mentions=[EntityMention(item="nope")])])
    reg = qc.build_entity_register(LLMClient(mock=stub),
                                   {"n1": "c", "n1/source": "the relief crew"})
    assert [e.name for e in reg.entities] == ["x"]
    assert [m.item for m in reg.entities[0].mentions] == ["n1/source"]


def test_shared_source_regenerates_every_report_but_the_most_bound():
    f = {"check": "entity_sources", "kind": "shared_source",
         "entity": "the relief boat", "nodes": ["n1", "n2", "n3"], "note": "n"}
    routed = [(k, kind) for k, kind, _ in _route_entity_sources(_D, f)]
    assert routed == [(("evidence", "n2"), "shared_source:n1"),
                      (("evidence", "n3"), "shared_source:n1")]


def test_cluster_pairs_carry_entity_hints():
    G = {"nodes": [{"id": n, "hypothesis": n == "H"} for n in ("H", "a", "b")],
         "edges": [{"source": "a", "target": "H", "lr": 3.0},
                   {"source": "b", "target": "H", "lr": 2.0}]}
    from nl_wrapper.schemas import Topic
    topic = Topic(hypothesis="H", world="w", tone="t",
                  branch_hints=[{"branch_id": "a", "domain": "dA"},
                                {"branch_id": "b", "domain": "dB"}])
    gl = {"H": "h", "a": "claim a", "b": "claim b"}
    (pair,) = strands.cluster_pairs(G, topic, gl, "H",
                                    entity_hints={frozenset(("a", "b")): "same boat"})
    assert pair["hint"] == "same boat"


def test_pipeline_regenerates_a_report_whose_source_serves_another():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids

    from nl_wrapper import pipeline
    g = build()
    doc, i = g.to_json(), ids(g)
    base = pipeline.oracle_mock(doc)
    regs, regen = [], []

    def stub(kind, schema, system, user):
        if kind == "entity_register":
            regs.append(user)
            # the first read WITH the reports: A and C share a source
            if "/source]" in user and len([u for u in regs if "/source]" in u]) == 1:
                return EntityRegister(entities=[Entity(name="the mill crew", mentions=[
                    EntityMention(item=f"{i['A']}/source"),
                    EntityMention(item=f"{i['C']}/source")])])
            return EntityRegister()
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "evidence" and "the same source as the report" in user:
            regen.append(user)
            # a real repair changes the report, so the register re-reads it
            out = out.model_copy(update={"evidence": [
                e.model_copy(update={"observation": e.observation + " on a second survey"})
                for e in out.evidence]})
        return out

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *a, **k: None)
    es = res["qc"]["pass-1"]["entity_sources"]
    assert [f["entity"] for f in es["failures"]] == ["the mill crew"]
    assert es["remaining"] == [] and len(regen) == 1
    # the claims-only read, the first read with the reports, and a re-read
    # once the report changed
    assert len(regs) == 3 and "/source]" not in regs[0]
    assert "entity_names" in res["qc"]["pass-1"]
