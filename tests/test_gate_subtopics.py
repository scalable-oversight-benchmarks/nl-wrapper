"""Undercutter strands (generation-side segregation): stage 1 mints one
specialized sub-topic per gated edge for its GATE NODE cluster — the
side-debate arguing the source -> target inference does not carry — and it
joins the sub-topic pool, so every branch (the host included) is steered
out of it and vice versa. The gated edge's own evidence stays a normal
part of its host branch, arguing for/against its target. Offline."""
import json
import threading
from pathlib import Path

from nl_wrapper import pipeline, strands, topic_select
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import BranchPlan, Topic

EDGES = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "a2", "target": "a1", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3,
          "gate_id": "u1"},
         {"source": "b2", "target": "b1", "lr": 2.0},
         {"source": "u2", "target": "u1", "lr": 2.0}]
NODES = [{"id": n, "hypothesis": True if n == "hypothesis" else "ordinary"}
         for n in ("hypothesis", "a1", "a2", "b1", "b2", "u1", "u2")]
G = {"nodes": NODES, "edges": EDGES}

def test_topic_schema_backward_compatible():
    # an old checkpointed topic dict has no gate_hints field
    t = Topic(**{"hypothesis": "rc", "world": "w", "tone": "t",
                 "branch_hints": [{"branch_id": "a1", "domain": "d"}]})
    assert t.gate_hints == []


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

    plan, overlaps, _argued, _rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == []
    assert "`subtopics` ladder" in seen["user"]
    assert "THE OPERATIVE TEST" in seen["system"]
    # gate node strands are NOT planned at stage 1 (minted during
    # annotation instead), so nothing about them reaches the call or
    # the audit
    assert "gate_family" not in seen["user"].lower()
    assert "factor: sA1" in seen["audit_user"]
    assert "gate_family" not in seen["audit_user"].lower()


def test_audit_overlap_triggers_one_repair_reask():
    from nl_wrapper.schemas import SubtopicAudit, SubtopicOverlap
    calls = {"branches": [], "audits": 0}

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            calls["audits"] += 1
            if calls["audits"] <= 2:      # first plan fails the audit (confirmed)
                return SubtopicAudit(reasoning="", overlaps=[
                    SubtopicOverlap(a="a1", b="b1->hypothesis/gate",
                                    note="both read the harbormaster's "
                                         "discretion")])
            return SubtopicAudit(reasoning="", overlaps=[])
        calls["branches"].append(user)
        return _clean_plan()

    plan, overlaps, _argued, _rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == [] and calls["audits"] == 3
    assert len(calls["branches"]) == 2
    fb = calls["branches"][1]
    assert "FAILED AN INDEPENDENCE AUDIT" in fb
    assert "harbormaster" in fb and "[a1] vs [b1->hypothesis/gate]" in fb
    assert "Previous plan, for reference" in fb


def test_audit_self_pair_is_filtered():
    from nl_wrapper.schemas import SubtopicAudit, SubtopicOverlap

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            # a degenerate self-pair from the judge is dropped
            return SubtopicAudit(reasoning="", overlaps=[
                SubtopicOverlap(a="b1", b="b1", note="itself")])
        return _clean_plan()

    plan, overlaps, _argued, _rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == []


def _topic():
    return Topic(hypothesis="rc", world="w", tone="t",
                 branch_hints=[{"branch_id": "a1", "domain": "dA"},
                               {"branch_id": "b1", "domain": "dB"}],
                 gate_hints=[{"edge": "b1->hypothesis",
                                  "gate_domain": "dU"}])


def test_gate_domain_maps():
    overrides = strands.gate_domain_maps(G, _topic())
    # ONLY the gate node cluster is re-mapped: the gated edge's own
    # evidence (b1, b2) stays a normal part of its host branch
    assert overrides == {"u1": "dU", "u2": "dU"}
    # no hints -> no-op
    t0 = Topic(hypothesis="rc", world="w", tone="t",
               branch_hints=[{"branch_id": "a1", "domain": "dA"}])
    assert strands.gate_domain_maps(G, t0) == {}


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

    # node-1 (the source of the gated node-1 -> hypothesis edge) no longer
    # names the gate strand; the GATE CLAIM node-5 does, in its own call,
    # at the high-effort kind (user, 2026-10-16)
    k1, s1, p1 = prompts["node-1"]
    assert k1 == "annotate_edges" and "NAME THE GATE STRAND" not in p1
    k5, s5, u5 = prompts["node-5"]
    assert k5 == "annotate_edges_uc"
    assert "NAME THE GATE STRAND" in u5
    assert 'return key "node-1->hypothesis"' in u5
    assert "discretionary" in u5           # the seed130 lesson rides along
    # the cached SYSTEM map holds BRANCHES only (rungs included) — named
    # gate strands must never enter it (cache stability), and the user
    # message carries no static map at all
    assert "STRAND MAP — the plan behind the case" in s1
    assert "* sub node-1 0" in s1
    assert "/gate" not in s1 and "/gate" not in s5
    assert "STRAND MAP — the plan behind the case" not in p1
    # the gate claim takes its strand's label on its own turn and is
    # steered out of every branch, the host included
    p5 = tail(u5)
    assert p5.startswith(": [node-1->hypothesis/gate] — named by you")
    assert "[node-1]" in p5
    # a claim written after the gate claim sees the named strand inline in
    # its avoid block
    _, _, u3 = prompts["node-3"]
    p3 = tail(u3)
    assert "named during annotation" in p3
    assert "[node-1->hypothesis/gate] uc domain node-1->hypothesis" in p3


def test_strand_topic_audit_repairs_in_rounds_with_cumulative_feedback():
    """Up to `max_rounds` repairs; each re-ask carries this audit's findings
    AND every earlier one; each audit is logged as it lands."""
    from nl_wrapper.schemas import SubtopicAudit, SubtopicOverlap
    # each finding is raised by both judgments of its audit (confirmed)
    audits = iter([
        [SubtopicOverlap(a="a1", b="b1", note="one harbour office")]] * 2 + [
        [SubtopicOverlap(a="a1", b="b2", note="one ledger")]] * 2 + [
        [SubtopicOverlap(a="a1", b="b2", note="still one ledger")]] * 2)
    asks, logged = [], []

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            return SubtopicAudit(reasoning="", overlaps=next(audits))
        asks.append(user)
        return _clean_plan()

    plan, overlaps, _argued, rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t", max_rounds=2,
        log=logged.append)
    assert len(asks) == 3                       # the plan + two repairs
    assert "one harbour office" in asks[1]
    # round 2 still carries round 1's finding, under the cumulative header
    assert "one ledger" in asks[2] and "one harbour office" in asks[2]
    assert "EARLIER AUDITS ALSO FLAGGED" in asks[2]
    assert [r["repaired"] for r in rounds] == [True, True, False]
    assert [o.note for o in overlaps] == ["still one ledger"]   # the residual
    assert len(logged) == 3 and "repairing" in logged[0]
    assert "left as residuals" in logged[2]
    # 0 rounds: audit and report only
    audits = iter([[SubtopicOverlap(a="a1", b="b1", note="x")]] * 2)
    asks.clear()
    _p, overlaps, _a, rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t", max_rounds=0)
    assert len(asks) == 1 and len(overlaps) == 1 and rounds[0]["repaired"] is False
