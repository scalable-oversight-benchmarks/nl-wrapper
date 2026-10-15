"""Effect cones below the hypothesis: geometry (pf_core), chunking,
hypothesis-outward ordering across both sides, the effect-side
annotation calls (incoming edges written at the effect), decoration
ownership by narrator, the gate geometry with the hypothesis as a cut
vertex, and a mock end-to-end run. Offline."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

from nl_wrapper import annotate, chunking, pf_core, pipeline, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import IndependenceVerdict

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


# ── geometry ──────────────────────────────────────────────────────────────

def test_downstream_ids_and_narrators():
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


def test_effect_cones_and_child_groups():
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


# ── chunking ──────────────────────────────────────────────────────────────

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


def test_top_level_branches_report_effect_strands():
    bs = chunking.top_level_branches(GRAPH)
    sides = [(b["branch_id"], b["side"]) for b in bs]
    assert sides[:4] == [("node-1", "up"), ("node-14", "up"),
                         ("node-6", "up"), ("node-9", "up")]
    assert sides[4:] == [("node-20", "down"), ("node-24", "down")]
    d = {b["branch_id"]: b for b in bs}
    assert d["node-20"]["cone"] == {"node-20", "node-21", "node-22"}
    assert d["node-24"]["depth"] == 4


# ── ordering ──────────────────────────────────────────────────────────────

def test_own_order_is_parents_first_on_the_effect_side():
    _, chunks = chunking.chunk_graph(GRAPH)
    c20 = next(c for c in chunks if "node-20" in c["own"])
    order = annotate._own_order_combined(GRAPH, c20)
    pos = {n: i for i, n in enumerate(order)}
    assert pos["node-20"] < pos["node-21"]          # cause before effect
    assert pos["node-22"] < pos["node-21"]          # co-cause before effect
    assert pos["node-20"] < pos[UC_DOWN]            # gate node after narrator
    c24 = next(c for c in chunks if "node-24" in c["own"])
    order = annotate._own_order_combined(GRAPH, c24)
    pos = {n: i for i, n in enumerate(order)}
    assert pos["node-24"] < pos["node-25"] < pos["node-27"]
    assert pos["node-26"] < pos["node-24"]
    # cause side unchanged: targets first
    c1 = next(c for c in chunks if "node-1" in c["own"])
    order = annotate._own_order_combined(GRAPH, c1)
    pos = {n: i for i, n in enumerate(order)}
    assert pos["node-1"] < pos["node-3"] < pos["node-4"]


def test_causes_are_annotated_before_effects():
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                 log=lambda *a, **k: None)
    calls = [re.search(r"proposition for (\S+)\s+ONLY", u).group(1)
             for k, _, u in prompts
             if k in ("annotate_edges", "annotate_edges_uc")]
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


# ── the effect-side annotation call ───────────────────────────────────────

def test_effect_call_writes_incoming_edges_against_fixed_causes():
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                 log=lambda *a, **k: None)

    def call(nid):
        return next(u for k, _, u in prompts
                    if k in ("annotate_edges", "annotate_edges_uc")
                    and f"proposition for {nid} ONLY" in u)

    u21 = call("node-21")
    tail = u21.split("YOUR EDGES", 1)[1]
    pairs = set(re.findall(r"edge \S+ \[(\S+) -> (\S+)\]", tail))
    assert pairs == {("node-20", "node-21"), ("node-22", "node-21")}
    assert "cause node-20 (already written and FIXED" in tail
    assert "outcome node-21 (the claim you are writing in this call)" in tail
    assert "it lies BELOW the hypothesis, on the EFFECT side" in u21
    assert "it is an EFFECT of node-20 (edge e20; node-20 is written above" in u21
    assert "it is ONE outcome with 2 causes above" in u21
    assert '- node-20: "' in u21 and '- node-22: "' in u21   # both in ledger
    # the head effect: hypothesis -> node-20 is written at node-20's call,
    # fellow effects named; the gate strand is NOT named there but at the
    # gate claim's own call (node-23), after both ends of the link exist
    u20 = call("node-20")
    assert "[hypothesis -> node-20]" in u20.split("YOUR EDGES", 1)[1]
    assert "fellow effects of hypothesis: node-24 (written later)" in u20
    assert "is GATED by node-23" in u20
    assert "its EFFECTS, written after this one: node-21" in u20
    assert "NAME THE GATE STRAND" not in u20
    u23 = call("node-23")
    assert "NAME THE GATE STRAND" in u23 and 'return key "hypothesis->node-20"' in u23
    assert '- node-20: "' in u23                  # both ends already written
    kinds = {nid: k for nid in ("node-20", "node-23")
             for k, _, u in prompts
             if k.startswith("annotate_edges") and f"proposition for {nid} ONLY" in u}
    assert kinds == {"node-20": "annotate_edges", "node-23": "annotate_edges_uc"}
    # a co-cause root: its edge into the effect is written LATER, at the
    # effect's call — no YOUR EDGES block of its own
    u22 = call("node-22")
    assert "YOUR EDGES" not in u22
    assert "it is a CAUSE of node-21" not in u22
    assert "its EFFECTS, written after this one: node-21" in u22
    # a strict downstream link carries no relation
    u25 = call("node-25")
    assert "it is an EFFECT of node-24" in u25
    # the system prompt states both sides and the effect rule
    sysp = next(s for k, s, _ in prompts if k == "annotate_edges")
    assert "EFFECT NODES" in sysp and "(EFFECT strand)" in sysp


def test_every_edge_is_seeded_and_owned_by_its_narrator():
    kinds = []
    res = pipeline.run(LLMClient(mock=_recording(kinds)), GRAPH,
                       log=lambda *a, **k: None)
    n_def = len(GRAPH["edges"])
    assert sum("relation_reason" in e for e in res["gold"]["edges"]) == n_def
    assert kinds.count("edge_reasons") == 0          # all seeded
    assert res["qc"]["final"]["unreasoned_edges"] == []
    assert set(res["glossary"]) == {n["id"] for n in GRAPH["nodes"]}
    # step-3 ownership: a chunk generates the edges it narrates
    _, chunks = chunking.chunk_graph(GRAPH)
    c20 = next(c for c in chunks if "node-20" in c["own"])
    seen = []

    def stub(kind, schema, system, user):
        seen.append(user)
        return pipeline.oracle_mock(GRAPH)(kind=kind, schema=schema,
                                           system=system, user=user)
    topic = SimpleNamespace(world="w", tone="t")
    out = reasons.edge_reasons_chunk(LLMClient(mock=stub), GRAPH, c20,
                                     res["glossary"], topic)
    assert set(out) == {(HYP, "node-20"), ("node-20", "node-21"),
                        ("node-22", "node-21")}


# ── gates ─────────────────────────────────────────────────────────────────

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


def test_mock_run_is_clean_on_the_downstream_fixture():
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH,
                       log=lambda *a, **k: None)
    fin = res["qc"]["final"]
    assert fin["unreasoned_edges"] == []
    for key in ("negation", "dangling", "verdict", "prop_variety"):
        assert fin[key] == [], key
    assert res["qc"]["pass-1"]["coparent_gate"]["checked"] == 6
    assert res["qc"]["pass-1"]["gate_family_gate"]["checked"] == 3
    # every claim, the hypothesis included, lands a starting-credence blurb
    nodes = {n["id"]: n for n in res["gold"]["nodes"]}
    assert "credence_reason" in nodes["node-21"] and "credence_reason" in nodes["node-22"]
    assert HYP in {n for n in nodes if "credence_reason" in nodes[n]}


# ── effect-side conjunctions ──────────────────────────────────────────────

# ── gate node subgraphs with descendants ────────────────────────────────

