"""Undercutter strands (generation-side segregation): stage 1 mints one
specialized sub-topic per undercut edge for its UNDERCUTTER cluster — the
side-debate arguing the source -> target inference does not carry — and it
joins the sub-topic pool, so every branch (the host included) is steered
out of it and vice versa. The attacked edge's own evidence stays a normal
part of its host branch, arguing for/against its target. Offline."""
import json
import threading
from pathlib import Path

from nl_wrapper import pipeline, topic_select
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import BranchPlan, Topic

EDGES = [{"source": "a1", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
         {"source": "a2", "target": "a1", "etype": "defeas", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "etype": "defeas", "lr": 0.3,
          "undercutter_id": "u1"},
         {"source": "b2", "target": "b1", "etype": "defeas", "lr": 2.0},
         {"source": "u2", "target": "u1", "etype": "defeas", "lr": 2.0}]
NODES = [{"id": n, "ntype": "hypothesis" if n == "hypothesis" else "ordinary"}
         for n in ("hypothesis", "a1", "a2", "b1", "b2", "u1", "u2")]
G = {"nodes": NODES, "edges": EDGES}

def test_topic_schema_backward_compatible():
    # an old checkpointed topic dict has no undercut_hints field
    t = Topic(**{"hypothesis": "rc", "world": "w", "tone": "t",
                 "branch_hints": [{"branch_id": "a1", "domain": "d"}]})
    assert t.undercut_hints == []


def _clean_plan():
    return BranchPlan(
        branch_hints=[{"branch_id": "a1", "domain": "dA",
                       "subtopics": ["sA1", "sA2"]},
                      {"branch_id": "b1", "domain": "dB",
                       "subtopics": ["sB1", "sB2"]}])


def test_branch_call_is_branches_only_and_audited():
    from nl_wrapper.schemas import SubtopicAudit
    seen = {}

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            seen["audit_system"], seen["audit_user"] = system, user
            return SubtopicAudit(reasoning="", overlaps=[])
        assert kind == "branches"
        seen["system"], seen["user"] = system, user
        return _clean_plan()

    plan, overlaps = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == []
    assert "`subtopics` ladder" in seen["user"]
    assert "THE OPERATIVE TEST" in seen["system"]
    # undercutter strands are NOT planned at stage 1 (minted during
    # annotation instead), so nothing about them reaches the call or
    # the audit
    assert "undercut" not in seen["user"].lower()
    assert "factor: sA1" in seen["audit_user"]
    assert "undercut" not in seen["audit_user"].lower()


def test_audit_overlap_triggers_one_repair_reask():
    from nl_wrapper.schemas import SubtopicAudit, SubtopicOverlap
    calls = {"branches": [], "audits": 0}

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            calls["audits"] += 1
            if calls["audits"] == 1:      # first plan fails the audit
                return SubtopicAudit(reasoning="", overlaps=[
                    SubtopicOverlap(a="a1", b="b1->hypothesis/undercutter",
                                    note="both read the harbormaster's "
                                         "discretion")])
            return SubtopicAudit(reasoning="", overlaps=[])
        calls["branches"].append(user)
        return _clean_plan()

    plan, overlaps = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == [] and calls["audits"] == 2
    assert len(calls["branches"]) == 2
    fb = calls["branches"][1]
    assert "FAILED AN INDEPENDENCE AUDIT" in fb
    assert "harbormaster" in fb and "[a1] vs [b1->hypothesis/undercutter]" in fb
    assert "Previous plan, for reference" in fb


def test_audit_self_pair_is_filtered():
    from nl_wrapper.schemas import SubtopicAudit, SubtopicOverlap

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            # a degenerate self-pair from the judge is dropped
            return SubtopicAudit(reasoning="", overlaps=[
                SubtopicOverlap(a="b1", b="b1", note="itself")])
        return _clean_plan()

    plan, overlaps = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == []


def _topic():
    return Topic(hypothesis="rc", world="w", tone="t",
                 branch_hints=[{"branch_id": "a1", "domain": "dA"},
                               {"branch_id": "b1", "domain": "dB"}],
                 undercut_hints=[{"edge": "b1->hypothesis",
                                  "undercutter_domain": "dU"}])


def test_undercut_domain_maps():
    overrides = pipeline._undercut_domain_maps(G, _topic())
    # ONLY the undercutter cluster is re-mapped: the attacked edge's own
    # evidence (b1, b2) stays a normal part of its host branch
    assert overrides == {"u1": "dU", "u2": "dU"}
    # no hints -> no-op
    t0 = Topic(hypothesis="rc", world="w", tone="t",
               branch_hints=[{"branch_id": "a1", "domain": "dA"}])
    assert pipeline._undercut_domain_maps(G, t0) == {}


def test_pipeline_per_node_avoid_lists():
    graph = json.loads((Path(__file__).resolve().parent.parent /
                        "examples" / "example-graph.json").read_text())
    base = pipeline.oracle_mock(graph)
    prompts = {}
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        if kind in ("annotate_edges", "annotate_edges_uc"):
            nid = user.rsplit("proposition for ", 1)[1].split()[0]
            with lock:
                prompts.setdefault(nid, (kind, system, user))
        return base(kind=kind, schema=schema, system=system, user=user)

    pipeline.run(LLMClient(mock=stub), graph, log=lambda *a, **k: None,
                 qc=False)

    def tail(u):
        return u.split("YOUR STRAND", 1)[1]

    # node-1's call (source of the undercut node-1 -> hypothesis edge) MINTS
    # the undercutter strand's domain, at the high-effort kind
    k1, s1, p1 = prompts["node-1"]
    assert k1 == "annotate_edges_uc"
    assert "NAME THE UNDERCUTTER STRAND" in p1
    assert 'return key "node-1->hypothesis"' in p1
    assert "discretionary" in p1           # the seed130 lesson rides along
    # the cached SYSTEM map holds BRANCHES only (rungs included) — minted
    # undercutter strands must never enter it (cache stability), and the
    # user message carries no static map at all
    assert "STRAND MAP — the plan behind the case" in s1
    assert "* sub node-1 0" in s1
    assert "/undercutter" not in s1
    assert "STRAND MAP — the plan behind the case" not in p1
    # node-2 (annotated after node-1, same branch) sees the minted strand
    # inline in its tail avoid block
    k2, s2, u2 = prompts["node-2"]
    p2 = tail(u2)
    assert p2.startswith(": [node-1] — domain node-1")
    assert "named during annotation" in p2
    assert "[node-1->hypothesis/undercutter] uc domain node-1->hypothesis" in p2
    assert "/undercutter" not in s2
    # node-5 (the undercutter, annotated after the mint) anchors to the
    # minted strand and is steered out of every branch, the host included
    _, _, u5 = prompts["node-5"]
    p5 = tail(u5)
    assert p5.startswith(": [node-1->hypothesis/undercutter] — "
                         "uc domain node-1->hypothesis")
    assert "[node-1]" in p5
