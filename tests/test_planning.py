"""Planning the case: topics, strands and gate strands, chunking, the effect
side, and gate phrasing.

Sections, one per former test file: test_topics.py,
test_gate_subtopics.py, test_chunking.py, test_downstream.py,
test_side_effects.py, test_gating_phrasing.py."""
import json
import random
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nl_wrapper import (
    annotate,
    chunking,
    gating,
    pf_core,
    pipeline,
    qc,
    reasons,
    strands,
    topic_select,
    topics,
)
from nl_wrapper import chunking as B
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import (
    BranchPlan,
    IndependenceVerdict,
    SubtopicAudit,
    SubtopicOverlap,
    Topic,
)

# ── from test_topics.py ────────────────────────────────────────────────────────────
# Topic bank: clash grades and the clash / category filters.

ROOT = Path(__file__).resolve().parents[1]


def test_every_topic_has_valid_clash():
    assert len(topics.TOPICS) == 50
    assert len({t["id"] for t in topics.TOPICS}) == 50
    for t in topics.TOPICS:
        assert t.get("clash") in topics.CLASH_LEVELS, t["id"]
    # every grade is in use, so max_clash="low" is never an empty pool
    assert {t["clash"] for t in topics.TOPICS} == set(topics.CLASH_LEVELS)
    # docs/topic-clash-grades.md lists every topic with its bank grade
    doc = (ROOT / "docs" / "topic-clash-grades.md").read_text()
    rows = {}
    for line in doc.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0].startswith("`"):
            rows[cells[0].strip("`")] = cells[3]
    assert rows == {t["id"]: t["clash"] for t in topics.TOPICS}


@pytest.mark.parametrize("level,allowed", [
    ("low", {"low"}),
    ("medium", {"low", "medium"}),
    ("high", {"low", "medium", "high"}),
])
def test_by_clash_returns_only_matching(level, allowed):
    rows = topics.by_clash(level)
    assert rows and all(t["clash"] in allowed for t in rows)
    expected = [t for t in topics.TOPICS if t["clash"] in allowed]
    assert rows == expected                       # bank order kept
    for seed in range(40):
        assert topics.pick(seed, max_clash=level)["clash"] in allowed


def test_category_filter_and_errors():
    t = topics.pick(5, category="astronomy")
    assert t["id"] == "kic9-dimming"
    rows = topics.by_category("mystery", max_clash="low")
    assert [t["id"] for t in rows] == ["lighthouse-disappearance"]
    # astronomy holds only kic9-dimming, graded high
    assert topics.by_category("astronomy", max_clash="low") == []
    with pytest.raises(ValueError, match="no topic matches"):
        topics.pick(3, category="astronomy", max_clash="low")
    with pytest.raises(ValueError, match="no topic matches"):
        topics.pick(3, category="no such category")
    for bad in (lambda: topics.by_clash("hi"),
                lambda: topics.pick(1, max_clash="none"),
                lambda: topics.by_category("astronomy", max_clash="LOW")):
        with pytest.raises(ValueError, match="max_clash must be one of"):
            bad()


def test_default_behaviour_unchanged():
    """No filter: pick(seed) is exactly random.Random(seed).choice(TOPICS)
    (the mapping the harness reproduces) and by_category is unfiltered."""
    for seed in [None, 0, 1, 7, 42, 123]:
        if seed is None:
            assert topics.pick() in topics.TOPICS
            continue
        assert topics.pick(seed) is random.Random(seed).choice(topics.TOPICS)
        assert topics.pick(seed=seed) is topics.pick(seed)
    assert topics.by_category("mystery") == [
        t for t in topics.TOPICS if t["category"] == "mystery"]
    assert topics.by_category("no such category") == []


# ── from test_gate_subtopics.py ────────────────────────────────────────────────────
# Undercutter strands (generation-side segregation): stage 1 plans branch
# sub-topics only, audited for independence and repaired in rounds; each gate
# claim names its own strand during annotation — the side-debate arguing the
# source -> target inference does not carry — and every branch (the host
# included) is steered out of it and vice versa. The gated edge's own evidence
# stays a normal part of its host branch. Offline.

EDGES = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "a2", "target": "a1", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3,
          "gate_id": "u1"},
         {"source": "b2", "target": "b1", "lr": 2.0},
         {"source": "u2", "target": "u1", "lr": 2.0}]


NODES = [{"id": n, "hypothesis": True if n == "hypothesis" else "ordinary"}
         for n in ("hypothesis", "a1", "a2", "b1", "b2", "u1", "u2")]


G = {"nodes": NODES, "edges": EDGES}


def _clean_plan():
    return BranchPlan(
        branch_hints=[{"branch_id": "a1", "domain": "dA",
                       "subtopics": ["sA1", "sA2"]},
                      {"branch_id": "b1", "domain": "dB",
                       "subtopics": ["sB1", "sB2"]}])


def test_strand_topic_audit_repairs_in_rounds_with_cumulative_feedback():
    """Up to `max_rounds` repairs; each re-ask carries this audit's findings
    AND every earlier one; each audit is logged as it lands. A finding needs
    both judgments of its audit (qc.majority); a self-pair is dropped."""
    # each finding is raised by both judgments of its audit (confirmed)
    audits = iter([
        [SubtopicOverlap(a="a1", b="b1->hypothesis/gate", note="one harbour office")]] * 2 + [
        [SubtopicOverlap(a="a1", b="b2", note="one ledger")]] * 2 + [
        [SubtopicOverlap(a="a1", b="b2", note="still one ledger")]] * 2)
    asks, audit_users, logged = [], [], []

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            audit_users.append(user)
            return SubtopicAudit(reasoning="", overlaps=next(audits))
        assert kind == "branches"
        asks.append(user)
        return _clean_plan()

    plan, overlaps, _argued, rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t", max_rounds=2,
        log=logged.append)
    # gate strands are not planned at stage 1 (minted during annotation)
    assert "gate_family" not in asks[0].lower()
    assert "factor: sA1" in audit_users[0]
    assert len(asks) == 3                       # the plan + two repairs
    assert "FAILED AN INDEPENDENCE AUDIT" in asks[1]
    assert "one harbour office" in asks[1] and "[a1] vs [b1->hypothesis/gate]" in asks[1]
    assert "Previous plan, for reference" in asks[1]
    # round 2 still carries round 1's finding, under the cumulative header
    assert "one ledger" in asks[2] and "one harbour office" in asks[2]
    assert "EARLIER AUDITS ALSO FLAGGED" in asks[2]
    assert [r["repaired"] for r in rounds] == [True, True, False]
    # a tie (one finding each): the later plan is kept, with its residual
    assert [o.note for o in overlaps] == ["still one ledger"]
    assert [r.get("kept", False) for r in rounds] == [False, False, True]
    assert len(logged) == 3 and "repairing" in logged[0]
    assert "left as residuals" in logged[2]
    # a repair that makes the plan worse never ships: the best audited plan
    # (fewest findings) is kept, here the initial one
    audits = iter([[SubtopicOverlap(a="a1", b="b1", note="first")]] * 2
                  + [[SubtopicOverlap(a="a1", b="b1", note="worse"),
                      SubtopicOverlap(a="a1", b="b2", note="worse")]] * 4)
    plans = iter(["p0", "p1", "p2"])

    def stub_plans(kind, schema, system, user):
        if kind == "subtopic_audit":
            return SubtopicAudit(reasoning="", overlaps=next(audits))
        p = _clean_plan()
        p.branch_hints[0].domain = next(plans)
        return p
    logged.clear()
    plan, overlaps, _a, rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub_plans), G, "rc", "w", "t", max_rounds=2,
        log=logged.append)
    assert plan.branch_hints[0].domain == "p0"
    assert [o.note for o in overlaps] == ["first"]
    assert rounds[0]["kept"] and "keeping the plan from audit 0" in logged[-1]
    # 0 rounds: audit and report only
    audits = iter([[SubtopicOverlap(a="a1", b="b1", note="x")]] * 2)
    asks.clear()
    _p, overlaps, _a, rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t", max_rounds=0)
    assert len(asks) == 1 and len(overlaps) == 1 and rounds[0]["repaired"] is False
    # a flag raised once and cleared by the second judgment is no finding;
    # a degenerate self-pair from the judge is dropped
    audits = iter([[SubtopicOverlap(a="a1", b="b1", note="x")], [],
                   [SubtopicOverlap(a="b1", b="b1", note="itself")]])
    asks.clear()
    _p, overlaps, _a, _r = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == [] and len(asks) == 1


def test_gate_domain_maps():
    topic = Topic(hypothesis="rc", world="w", tone="t",
                  branch_hints=[{"branch_id": "a1", "domain": "dA"},
                                {"branch_id": "b1", "domain": "dB"}],
                  gate_hints=[{"edge": "b1->hypothesis", "gate_domain": "dU"}])
    # ONLY the gate node cluster is re-mapped: the gated edge's own
    # evidence (b1, b2) stays a normal part of its host branch
    assert strands.gate_domain_maps(G, topic) == {"u1": "dU", "u2": "dU"}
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

    # node-1 (the source of the gated node-1 -> hypothesis edge) does not
    # name the gate strand; the GATE CLAIM node-5 does, in its own call, at
    # the high-effort kind (user, 2026-10-16)
    k1, s1, p1 = prompts["node-1"]
    assert k1 == "annotate_edges" and "NAME THE GATE STRAND" not in p1
    k5, s5, u5 = prompts["node-5"]
    assert k5 == "annotate_edges_uc"
    assert "NAME THE GATE STRAND" in u5
    assert 'return key "node-1->hypothesis"' in u5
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


# ── from test_chunking.py ──────────────────────────────────────────────────────────
# Offline checks for chunking.chunk_graph (no API).

def _hyp(nid="hypothesis"):
    return {"id": nid, "hypothesis": True, "credence": 0.5}


def _node(nid):
    return {"id": nid, "credence": 0.5}


def _e(s, t, lr=3.0, uc=None):
    d = {"id": f"e{s}{t}", "source": s, "target": t, "lr": lr}
    if uc:
        d["gate_id"] = uc
    return d


def check(graph, chunks, hyp, *, min_size=3):
    """The partition invariants: every node owned once, the hypothesis alone
    in its chunk, and a chunk under `min_size` only when it is a MAIN branch
    with no mergeable same-component neighbour (gate sub-args always fold
    into the head's chunk)."""
    par, ch = {}, {}
    for e in graph["edges"]:
        par.setdefault(e["target"], []).append(e["source"])
        ch.setdefault(e["source"], []).append(e["target"])
    owned = [n for c in chunks for n in c["own"]]
    assert sorted(owned) == sorted(n["id"] for n in graph["nodes"])
    assert sum(c["own"] == [hyp] for c in chunks) == 1
    om = {n: i for i, c in enumerate(chunks) for n in c["own"]}
    for i, c in enumerate(chunks):
        if c["own"] == [hyp] or len(c["own"]) >= min_size:
            continue
        assert c["comp"] == "main", f"{c['id']} gate sub-arg left small"
        nb = {om[x] for n in c["own"] for x in par.get(n, []) + ch.get(n, [])
              if x in om and om[x] != i}
        assert not [j for j in nb if chunks[j]["own"] != [hyp]
                    and chunks[j]["comp"] == c["comp"]], f"{c['id']} mergeable"


def _owner(chunks):
    return {n: c for c in chunks for n in c["own"]}


def test_split():
    """An intermediate A (NOT the hypothesis) with a 5-node and a 3-node
    branch: A joins the 3-branch, the 5-branch is its own chunk."""
    nodes = [_hyp("R"), _node("A")] + [_node(x) for x in
             ["P1", "Q1", "Q2", "Q3", "Q4",     # 5-cone
              "P2", "R1", "R2"]]                  # 3-cone
    edges = [_e("A", "R"),
             _e("Q4", "Q3"), _e("Q3", "Q2"), _e("Q2", "Q1"), _e("Q1", "P1"),
             _e("P1", "A"),
             _e("R2", "R1"), _e("R1", "P2"), _e("P2", "A")]
    graph = {"nodes": nodes, "edges": edges}
    hyp, chunks = B.chunk_graph(graph, max_size=5)
    check(graph, chunks, hyp)
    assert sorted(sorted(c["own"]) for c in chunks) == [
        ["A", "P2", "R1", "R2"], ["P1", "Q1", "Q2", "Q3", "Q4"], ["R"]]


_NESTED = {"nodes": [_hyp("hypothesis")] + [_node(x) for x in
                                            ["s", "t", "u1", "u1a", "u2", "u2a"]],
           "edges": [_e("t", "hypothesis"), _e("s", "t", uc="u1"),
                     _e("u1a", "u1", uc="u2"), _e("u2a", "u2")]}


@pytest.mark.parametrize("graph", [
    json.loads((Path(__file__).resolve().parent.parent
                / "examples" / "example-graph.json").read_text()),
    _NESTED,                     # degenerate: small but unmergeable chunks
], ids=["example", "nested"])
def test_gate_heads_are_owned_by_the_gated_edges_source_chunk(graph):
    """Edges are narrated source-side, so a gate node's HEAD is owned by the
    chunk owning the gated edge's SOURCE — nested gates included."""
    hyp, chunks = B.chunk_graph(graph, max_size=5)
    check(graph, chunks, hyp)
    owner = _owner(chunks)
    gated = [e for e in graph["edges"] if e.get("gate_id")]
    assert gated
    for e in gated:
        host = owner[e["source"]]
        assert e["gate_id"] in host["own"]
        assert (e["source"], e["target"], e["gate_id"]) in host["gatings"]


def test_conjunctions():
    """A noisy-AND source set is an ATOMIC narration unit."""
    # deep enough that plain d-sep chunking would tear a/b apart: without the
    # cluster union each conjunct + its 3-node chain is its own branch.
    nodes = [_hyp("hypothesis")] + [_node(x) for x in
             ["t", "a", "a1", "a2", "b", "b1", "b2"]]
    edges = [_e("t", "hypothesis"),
             _e("a1", "a"), _e("a2", "a1"),
             _e("b1", "b"), _e("b2", "b1")]
    graph = {"nodes": nodes, "edges": edges,
             "conjunctions": [{"sources": ["a", "b"], "target": "t",
                               "lr": 6.0, "leak": 0.05, "rule": None}]}
    hyp, chunks = B.chunk_graph(graph, max_size=5)
    check(graph, chunks, hyp)
    owner = _owner(chunks)
    assert owner["a"] is owner["b"], "conjunct heads split across chunks"
    assert owner["t"] is owner["a"], "a non-hyp target is co-owned with its members"
    assert set(owner["a"]["conjunctions"][0]["sources"]) == {"a", "b"}
    assert all("conjunctions" in c for c in chunks)   # empty list elsewhere

    # a group straight into the hypothesis (owned elsewhere): the source
    # chunk heads into the target; the hypothesis' chunk sees them as inputs
    graph2 = {"nodes": [_hyp("hypothesis")] + [_node(x) for x in ["a", "b", "a1", "b1"]],
              "edges": [_e("a1", "a"), _e("b1", "b")],
              "conjunctions": [{"sources": ["a", "b"], "target": "hypothesis",
                                "lr": 4.0, "leak": 0.0, "rule": "joint rule"}]}
    hyp2, chunks2 = B.chunk_graph(graph2, max_size=5)
    check(graph2, chunks2, hyp2)
    owner2 = _owner(chunks2)
    src = owner2["a"]
    assert owner2["a"] is owner2["b"]
    assert "hypothesis" in src["targets"] and {"a", "b"} <= set(src["head"])
    assert {"a", "b"} <= set(owner2["hypothesis"]["inputs"])

    # overlapping groups chain into ONE atomic cluster: {a,b}=>t1, {b,c}=>t2
    graph3 = {"nodes": [_hyp("hypothesis")] + [_node(x) for x in ["t1", "t2", "a", "b", "c"]],
              "edges": [_e("t1", "hypothesis"), _e("t2", "hypothesis")],
              "conjunctions": [
                  {"sources": ["a", "b"], "target": "t1", "lr": 3.0,
                   "leak": 0.0, "rule": None},
                  {"sources": ["b", "c"], "target": "t2", "lr": 3.0,
                   "leak": 0.0, "rule": None}]}
    hyp3, chunks3 = B.chunk_graph(graph3, max_size=5)
    check(graph3, chunks3, hyp3)
    owner3 = _owner(chunks3)
    assert owner3["a"] is owner3["b"] is owner3["c"]
    assert owner3["t1"] is owner3["t2"] is owner3["a"]


# ── from test_downstream.py ────────────────────────────────────────────────────────
# Effect cones below the hypothesis: geometry (pf_core), chunking,
# hypothesis-outward ordering across both sides, the effect-side
# annotation calls (incoming edges written at the effect), decoration
# ownership by narrator, the gate geometry with the hypothesis as a cut
# vertex, and a mock end-to-end run. Offline.

EX = Path(__file__).resolve().parent.parent / "examples"


GRAPH = json.loads((EX / "example-graph-downstream.json").read_text())


UP_ONLY = json.loads((EX / "example-graph.json").read_text())


HYP = "hypothesis"


DOWN = {"node-20", "node-21", "node-24", "node-25", "node-27"}


CO_CAUSES = {"node-22", "node-26"}          # roots feeding effects


UC_DOWN = "node-23"                          # gates hypothesis -> node-20


def _recording(kinds, prompts=None, graph=GRAPH):
    base = pipeline.oracle_mock(graph)

    def stub(kind, schema, system, user):
        kinds.append(kind)
        if prompts is not None:
            prompts.append((kind, system, user))
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def test_effect_side_geometry():
    """Effects, narrators, effect cones and d-separated child groups."""
    down = pf_core.downstream_ids(GRAPH["nodes"], GRAPH["edges"])
    assert down == DOWN                       # co-causes are NOT effects
    narr = chunking.narrators(GRAPH)
    for e in GRAPH["edges"]:
        k = (e["source"], e["target"])
        if e["target"] in DOWN:
            assert narr[k] == e["target"], k  # written at the effect
        else:
            assert narr[k] == e["source"], k  # written at the cause
    assert HYP not in narr.values()           # never a narrator
    # the cause-only fixture is untouched: every edge source-narrated
    assert all(v == k[0] for k, v in chunking.narrators(UP_ONLY).items())
    assert pf_core.downstream_ids(UP_ONLY["nodes"], UP_ONLY["edges"]) == set()
    edges, all_ids = GRAPH["edges"], {n["id"] for n in GRAPH["nodes"]}
    a = pf_core.downstream_cone("node-20", edges, all_ids, HYP)
    b = pf_core.downstream_cone("node-24", edges, all_ids, HYP)
    assert a == {"node-20", "node-21", "node-22"}
    assert b == {"node-24", "node-25", "node-26", "node-27"}
    assert HYP not in a | b and not (a & b)
    groups = pf_core.d_separated_child_groups(GRAPH["nodes"], edges, HYP)
    assert sorted(map(sorted, groups)) == [["node-20"], ["node-24"]]


def test_upstream_cause_of_an_effect_stays_on_the_cause_side():
    """A node that is both an ancestor of the hypothesis and a co-cause
    of an effect belongs to the cause side: its edge into the effect is
    narrated by the effect, and it is not part of the effect cone."""
    g = {"nodes": [{"id": "hypothesis", "hypothesis": True, "credence": 0.4},
                   {"id": "a", "credence": 0.4}, {"id": "e", "credence": 0.4}],
         "edges": [{"id": "e1", "source": "a", "target": "hypothesis",
                    "lr": 3.0},
                   {"id": "e2", "source": "hypothesis", "target": "e",
                    "lr": 4.0},
                   {"id": "e3", "source": "a", "target": "e",
                    "lr": 2.0}]}
    narr = chunking.narrators(g)
    assert narr == {("a", "hypothesis"): "a", ("hypothesis", "e"): "e",
                    ("a", "e"): "e"}
    all_ids = {"hypothesis", "a", "e"}
    assert pf_core.downstream_cone("e", g["edges"], all_ids, HYP) == {"e"}
    _, chunks = chunking.chunk_graph(g)
    own = {n: c for c in chunks for n in c["own"]}
    assert own["a"]["side"] == "up" and own["e"]["side"] == "down"
    assert own["e"]["targets"] == ["a", "hypothesis"]


def test_chunk_graph_covers_both_sides_once():
    hyp, chunks = chunking.chunk_graph(GRAPH)
    owned = [n for c in chunks for n in c["own"]]
    assert sorted(owned) == sorted(n["id"] for n in GRAPH["nodes"])
    assert chunks[0]["own"] == [HYP] and chunks[0]["targets"] == []
    by_node = {n: c for c in chunks for n in c["own"]}
    for n in DOWN | CO_CAUSES:
        assert by_node[n]["side"] == "down", n
    for n in ("node-1", "node-9", "node-14", "node-6"):
        assert by_node[n]["side"] == "up"
    # an effect chunk is written against the hypothesis (its cause)
    assert by_node["node-20"]["targets"] == [HYP]
    assert by_node["node-24"]["targets"] == [HYP]
    # the gate node of hypothesis -> node-20 lives with the NARRATOR
    assert by_node[UC_DOWN] is by_node["node-20"]
    assert (HYP, "node-20", UC_DOWN) in by_node["node-20"]["gatings"]
    # cause-only chunking is byte-identical to before (side "up" added)
    _, old = chunking.chunk_graph(UP_ONLY)
    assert all(c["side"] == "up" for c in old)
    assert [c["own"] for c in old] == [c["own"] for c in chunks[:len(old)]]
    # the strands: cause strands first, then the effect strands
    bs = chunking.top_level_branches(GRAPH)
    sides = [(b["branch_id"], b["side"]) for b in bs]
    assert sides[:4] == [("node-1", "up"), ("node-14", "up"),
                         ("node-6", "up"), ("node-9", "up")]
    assert sides[4:] == [("node-20", "down"), ("node-24", "down")]
    d = {b["branch_id"]: b for b in bs}
    assert d["node-20"]["cone"] == {"node-20", "node-21", "node-22"}
    assert d["node-24"]["depth"] == 4


def test_effect_call_writes_incoming_edges_against_fixed_causes():
    """Causes are annotated before effects (parents first on the effect
    side), and each effect's call writes its incoming edges."""
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                 log=lambda *a, **k: None)
    ann = [(k, u) for k, _, u in prompts
           if k in ("annotate_edges", "annotate_edges_uc")]
    calls = [re.search(r"proposition for (\S+)\s+ONLY", u).group(1)
             for _, u in ann]
    # the order: every cause-side claim before any effect, parents first
    assert sorted(calls) == sorted(n["id"] for n in GRAPH["nodes"]
                                   if n["id"] != HYP)
    first_down = min(calls.index(n) for n in DOWN)
    last_up = max(i for i, n in enumerate(calls)
                  if n not in DOWN | CO_CAUSES | {UC_DOWN})
    assert last_up < first_down
    pos = {n: i for i, n in enumerate(calls)}
    assert pos["node-20"] < pos["node-21"] and pos["node-22"] < pos["node-21"]
    assert pos["node-26"] < pos["node-24"] < pos["node-25"] < pos["node-27"]
    assert pos["node-20"] < pos[UC_DOWN]

    def call(nid):
        return next(u for _, u in ann if f"proposition for {nid} ONLY" in u)

    # an effect writes its incoming edges, from every cause
    tail = call("node-21").split("YOUR EDGES", 1)[1]
    pairs = set(re.findall(r"edge \S+ \[(\S+) -> (\S+)\]", tail))
    assert pairs == {("node-20", "node-21"), ("node-22", "node-21")}
    # the head effect writes hypothesis -> node-20; the gate strand is
    # named at the gate claim's own call, after both ends exist
    u20 = call("node-20")
    assert "[hypothesis -> node-20]" in u20.split("YOUR EDGES", 1)[1]
    assert "NAME THE GATE STRAND" not in u20
    u23 = call("node-23")
    assert "NAME THE GATE STRAND" in u23 and 'return key "hypothesis->node-20"' in u23
    assert '- node-20: "' in u23                  # both ends already written
    kind_of = {nid: k for nid in ("node-20", "node-23")
               for k, u in ann if f"proposition for {nid} ONLY" in u}
    assert kind_of == {"node-20": "annotate_edges", "node-23": "annotate_edges_uc"}
    # a co-cause root: its edge into the effect is written at the effect
    assert "YOUR EDGES" not in call("node-22")


def test_every_edge_is_seeded_and_owned_by_its_narrator():
    kinds = []
    res = pipeline.run(LLMClient(mock=_recording(kinds)), GRAPH,
                       log=lambda *a, **k: None)
    n_def = len(GRAPH["edges"])
    assert sum("relation_reason" in e for e in res["gold"]["edges"]) == n_def
    assert kinds.count("edge_reasons") == 0          # all seeded
    assert set(res["glossary"]) == {n["id"] for n in GRAPH["nodes"]}
    # the oracle run is clean on the downstream fixture
    fin = res["qc"]["final"]
    assert fin["unreasoned_edges"] == []
    for key in ("negation", "dangling", "verdict", "prop_variety"):
        assert fin[key] == [], key
    # every claim, the hypothesis included, lands a starting-credence blurb
    nodes = {n["id"]: n for n in res["gold"]["nodes"]}
    assert all("credence_reason" in nodes[n] for n in ("node-21", "node-22", HYP))
    # step-3 ownership: a chunk generates the edges it narrates
    _, chunks = chunking.chunk_graph(GRAPH)
    c20 = next(c for c in chunks if "node-20" in c["own"])
    topic = SimpleNamespace(world="w", tone="t")
    out = reasons.edge_reasons_chunk(
        LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH, c20,
        res["glossary"], topic)
    assert set(out) == {(HYP, "node-20"), ("node-20", "node-21"),
                        ("node-22", "node-21")}


def test_dependence_through_the_hypothesis_is_modelled_for_the_variety_nets():
    """Full-DAG geometry (ruling 2026-10-08): two effects of the hypothesis
    share it as an ancestor, and a cause of the hypothesis reaches its
    effects — a shared invented entity between such a pair is licensed
    (their dependence runs through the hypothesis, which the graph
    models), not a cross-strand leak. Two causes in different strands
    still fail."""
    gl = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}
    gl["node-20"] = "the Karvel Ledger recorded a forty-mark payment"
    gl["node-24"] = "an audit of the Karvel Ledger found three missing pages"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert not any(set(f["nodes"]) == {"node-20", "node-24"} for f in fails), fails
    gl["node-24"] = "claim node-24 holds"
    gl["node-1"] = "the Karvel Ledger lists the guild's arrears"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert not any(set(f["nodes"]) == {"node-1", "node-20"} for f in fails), fails
    # a chain on the effect side is exempt as before
    gl["node-1"] = "claim node-1 holds"
    gl["node-21"] = "the Karvel Ledger's missing pages were burned"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert not any(set(f["nodes"]) == {"node-20", "node-21"} for f in fails)
    # two causes of the hypothesis in different strands: still a failure
    gl["node-21"] = "claim node-21 holds"
    gl["node-20"] = "claim node-20 holds"
    causes = sorted({e["source"] for e in GRAPH["edges"] if e["target"] == HYP})
    strands = chunking.top_level_branches(GRAPH)
    by_strand = {}
    for b in strands:
        for h in b["heads"]:
            by_strand.setdefault(b["branch_id"], []).append(h)
    picks = [hs[0] for hs in by_strand.values() if hs[0] in causes][:2]
    assert len(picks) == 2, by_strand
    gl[picks[0]] = "the Karvel Ledger recorded a forty-mark payment"
    gl[picks[1]] = "an audit of the Karvel Ledger found three missing pages"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert any(set(f["nodes"]) == set(picks) for f in fails), (picks, fails)


def test_coparent_gate_never_rewrites_the_hypothesis():
    """node-24 has causes {hypothesis, node-26}: when the judge names the
    hypothesis as an offending co-parent, the repair goes to node-26."""
    base = pipeline.oracle_mock(GRAPH)
    state, repairs = {"n": 0}, []

    def stub(kind, schema, system, user):
        if kind == "qc_coparents" and "node-26" in user and HYP in user:
            state["n"] += 1
            if state["n"] <= 3:                  # the three first votes
                return IndependenceVerdict(
                    independent=False, offending=[HYP, "node-26"],
                    note="both rest on the harbor ledger")
        if kind == "annotate_repair":
            repairs.append(re.search(r"proposition for (\S+)\s+ONLY",
                                     user).group(1))
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["coparent_gate"]
    assert rep["failures"] and rep["failures"][0]["target"] == "node-24"
    assert repairs == ["node-26"]
    assert res["glossary"][HYP] == "claim hypothesis holds"
    assert rep["remaining"] == []


# ── from test_side_effects.py ──────────────────────────────────────────────────────
# Side effects: outcomes hanging off cause-side claims that are effects of
# neither the hypothesis nor a gate node (pf 1.3's generator grows them
# freely — the first generated graph crashed chunking with an unowned node).
# They are effect-side nodes: chunked in their own cone grown away from the
# cause they hang off, narrated at their own call, in the strand of that
# cause. Hand-made skeleton; no probability-flow needed.

def _graph():
    """H <- A <- R;  A -> S <- W (S: a side effect of A, W its co-cause
    root);  S -> S2 (a deeper side effect);  H -> E;  B -> H."""
    def node(i, role=None):
        n = {"id": i, "credence": 0.5, "desc": ""}
        if role == "hypothesis":
            n["hypothesis"] = True
        return n

    def edge(i, s, t, lr=4.0):
        return {"id": f"e{i}", "source": s, "target": t, "lr": lr, "up": 2.0, "down": 0.5}

    nodes = [node("H", "hypothesis"), node("A", "conclusion"), node("R"),
             node("S", "conclusion"), node("W"), node("S2", "conclusion"),
             node("E", "conclusion"), node("B")]
    edges = [edge(1, "A", "H"), edge(2, "R", "A"), edge(3, "A", "S"),
             edge(4, "W", "S"), edge(5, "S", "S2"), edge(6, "H", "E"),
             edge(7, "B", "H")]
    return {"nodes": nodes, "edges": edges, "conjunctions": []}


def test_side_effects_are_effect_side_nodes_chunked_in_their_causes_strand():
    g = _graph()
    assert pf_core.cause_core(g) == {"H", "A", "R", "B"}
    assert pf_core.side_effects(g) == {"S", "S2"}          # W is a co-cause root
    assert pf_core.effect_side(g) == {"E", "S", "S2"}
    ((anchor, cone),) = pf_core.side_effect_cones(g)
    assert anchor == "A" and cone == {"S", "S2", "W"}
    narr = chunking.narrators(g)
    assert narr[("A", "S")] == "S" and narr[("W", "S")] == "S"   # narrated at the effect
    assert narr[("S", "S2")] == "S2" and narr[("A", "H")] == "A"
    # chunking owns every node (the first generated graph crashed here)
    hyp, chunks = chunking.chunk_graph(g)
    owned = [n for c in chunks for n in c["own"]]
    assert sorted(owned) == sorted(n["id"] for n in g["nodes"])    # no orphan
    assert len(owned) == len(set(owned))
    side_chunk = next(c for c in chunks if "S" in c["own"])
    assert side_chunk["side"] == "down" and side_chunk["kind"] == "main"
    assert {"S", "S2", "W"} <= set(side_chunk["own"])
    assert "A" in side_chunk["targets"]              # written against its cause
    branches = chunking.top_level_branches(g)
    a_branch = next(b for b in branches if "A" in b["cone"])
    assert {"S", "S2", "W"} <= a_branch["cone"]      # the strand of the cause


# ── from test_gating_phrasing.py ───────────────────────────────────────────────────
# Effect-aware gate phrasing (nl_wrapper.gating): a gate node is written
# for what its gate DOES (switch off / damp / amplify / reverse the link).
# Hand-made skeletons; no probability-flow needed.

def _skeleton(with_gates=True):
    """H ← A gated by G1 (removed); H ← C gated by G2 (strengthened), G2
    also a cause of H; H → E gated by G3 (reversed)."""
    def node(i, role=None):
        n = {"id": i, "credence": 0.5, "desc": ""}
        if role == "hypothesis":
            n["hypothesis"] = True
        return n

    def edge(i, s, t, lr, uc=None, effect=None):
        e = {"id": f"e{i}", "source": s, "target": t, "lr": lr, "up": 2.0, "down": 0.5}
        if uc:
            e["gate_id"] = uc
            if with_gates:
                e["gate"] = {"node": uc, "up": 1.0, "down": 1.0,
                             "effect": effect}
        return e

    nodes = [node("H", "hypothesis"), node("A"), node("G1"), node("C"),
             node("G2"), node("E", "conclusion"), node("G3")]
    edges = [edge(1, "A", "H", 8.0, "G1", "removed"),
             edge(2, "C", "H", 4.0, "G2", "strengthened"),
             edge(3, "G2", "H", 1.5),
             edge(4, "H", "E", 6.0, "G3", "reversed")]
    g = {"nodes": nodes, "edges": edges, "conjunctions": []}
    if with_gates:
        g["schema"] = "causal-graph"
    return g


def _lines(graph, nid, kind="gate", own=None, case=None):
    chunk = {"id": "c", "kind": kind, "own": own or [nid], "conjunctions": []}
    geo = annotate._Geometry(graph)
    return "\n".join(annotate._neighbourhood_lines(
        graph, chunk, nid, case or {"H": 1, "A": 1, "C": 1, "E": 1}, geo))


GATE_COMMON = ("speaks only to HOW the cause's influence",
               "disjoint from the main case except for the link it gates")


@pytest.mark.parametrize("nid, kind, wants", [
    ("G1", "gate", ["it GATES edge e1 [A -> H] (removed", "SWITCHES"]),
    ("G2", "gate", ["it GATES edge e2 [C -> H] (strengthened", "AMPLIFIES",
                    # the gate-strand line names what this chunk's gate does
                    "GATES a causal link elsewhere", "strengthens it",
                    # a gate with its own weight is also a plain cause
                    "it is a CAUSE of H (edge e3"]),
    ("G3", "gate", ["it GATES edge e4 [H -> E] (reversed", "REVERSES"]),
    # the endpoints see the gate by its effect (E writes H -> E)
    ("A", "main", ["the edge e1 [A -> H] is GATED by G1: a separate claim that "
                   "switches off this link while it holds"]),
    ("E", "main", ["is GATED by G3: a separate claim that reverses this link"]),
])
def test_neighbourhood_lines_follow_the_gate_effect(nid, kind, wants):
    text = _lines(_skeleton(), nid, kind=kind)
    for w in wants:
        assert w in text, w
    if kind == "gate":
        assert "voids" not in text               # no hard-gate-only wording
        assert all(c in text for c in GATE_COMMON)


def test_gating_helpers_follow_the_effect():
    g = _skeleton()
    assert gating.effect_of(g, "G2", "C", "H") == "strengthened"
    assert gating.effect_of(g, "G2") == "strengthened"
    assert gating.effect_of(g, "nobody") is None
    assert gating.gate_effect({"gate": {"effect": "bogus"}}) == "removed"
    item = gating.mint_item("C->H", ["G2"], "strengthened")
    assert "gated by G2" in item and "strengthens the link (strengthened)" in item
    assert 'return key "C->H"' in item
    assert gating.judge_role("reversed") == "   (gate — reverses the link while it holds)"
    rep = gating.repair_line("G3", "H", "E", "shares a witness", "reversed")
    assert "gates the H -> E causal link (reversed" in rep
    assert "it must still reverse the link" in rep and "remove what ties it" in rep
