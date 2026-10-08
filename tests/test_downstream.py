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
UC_DOWN = "node-23"                          # undercuts hypothesis -> node-20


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
    g = {"nodes": [{"id": i, "ntype": t, "prior": 0.4}
                   for i, t in (("hypothesis", "hypothesis"),
                                ("a", "ordinary"), ("e", "conclusion"))],
         "edges": [{"id": "e1", "source": "a", "target": "hypothesis",
                    "etype": "defeas", "lr": 3.0},
                   {"id": "e2", "source": "hypothesis", "target": "e",
                    "etype": "defeas", "lr": 4.0},
                   {"id": "e3", "source": "a", "target": "e",
                    "etype": "defeas", "lr": 2.0}]}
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
    # the undercutter of hypothesis -> node-20 lives with the NARRATOR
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
    assert pos["node-20"] < pos[UC_DOWN]            # undercutter after narrator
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
    # the head effect: hypothesis -> node-20 is written at node-20's call
    # (with the undercutter strand minted there), fellow effects named
    u20 = call("node-20")
    assert "[hypothesis -> node-20]" in u20.split("YOUR EDGES", 1)[1]
    assert "fellow effects of hypothesis: node-24 (written later)" in u20
    assert "attacked by undercutter node-23" in u20
    assert "its EFFECTS, written after this one: node-21" in u20
    assert "NAME THE UNDERCUTTER STRAND" in u20
    k20 = next(k for k, _, u in prompts
               if k.startswith("annotate_edges")
               and "proposition for node-20 ONLY" in u)
    assert k20 == "annotate_edges_uc"
    # a co-cause root: its edge into the effect is written LATER, at the
    # effect's call — no YOUR EDGES block of its own
    u22 = call("node-22")
    assert "YOUR EDGES" not in u22
    assert "it is a CAUSE of node-21" not in u22
    assert "its EFFECTS, written after this one: node-21" in u22
    # a strict downstream link carries no relation
    u25 = call("node-25")
    assert "it is STRICTLY brought about by node-24" in u25
    assert "YOUR EDGES" not in u25
    # the system prompt states both sides and the effect rule
    sysp = next(s for k, s, _ in prompts if k == "annotate_edges")
    assert "EFFECT NODES" in sysp and "(EFFECT strand)" in sysp


def test_every_edge_is_seeded_and_owned_by_its_narrator():
    kinds = []
    res = pipeline.run(LLMClient(mock=_recording(kinds)), GRAPH,
                       log=lambda *a, **k: None)
    n_def = sum(1 for e in GRAPH["edges"] if not reasons._is_legacy_strict(e))
    assert sum("lr_reason" in e for e in res["gold"]["edges"]) == n_def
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
    assert res["qc"]["pass-1"]["coparent_gate"]["checked"] == 3
    assert res["qc"]["pass-1"]["undercut_gate"]["checked"] == 3
    # effects get background-rate blurbs; co-cause roots get source blurbs
    nodes = {n["id"]: n for n in res["gold"]["nodes"]}
    assert "prior_reason" in nodes["node-21"] and "prior_reason" in nodes["node-22"]
    assert HYP not in {n for n in nodes if "prior_reason" in nodes[n]}


def test_diagnostic_lr_helper():
    from nl_wrapper import calibration as C
    # baseline 0.2, odds ratio 4: odds 0.25 -> 1.0, P(E|H) = 0.5
    assert abs(C.diagnostic_lr(4.0, 0.2) - 0.5 / 0.2) < 1e-12
    assert abs(C.diagnostic_lr(4.0, 0.2, observed=False) - 0.5 / 0.8) < 1e-12
    assert C.diagnostic_lr(1.0, 0.3) == 1.0          # no effect, no update
    assert C.diagnostic_lr(0.25, 0.5) < 1.0          # an inhibited effect seen
    try:
        C.diagnostic_lr(2.0, 1.0)
        raise AssertionError("baseline 1.0 should be rejected")
    except ValueError:
        pass


# ── effect-side conjunctions ──────────────────────────────────────────────

def _conj_effect_graph():
    """H <- C; H -> E1; E2 = E1 AND K (a conjunctive effect); E2 -> E3.
    Built with probability-flow and ingested natively."""
    from probability_flow.aspic import Conclusion, Premise
    h = Conclusion("H", prior=0.4)
    h.support(Premise("C", prior=0.4), lr=4.0)
    e1 = Conclusion("E1", prior=0.2)
    e1.support(h, lr=5.0)
    e2 = Conclusion("E2", prior=0.2)
    e2.support_all([e1, Premise("K", prior=0.3)], leak=0.05)
    e3 = Conclusion("E3", prior=0.2)
    e3.support(e2, lr=3.0)
    return pf_core.from_native(h.assemble().to_dict())


def test_conjunctive_effect_is_on_the_effect_side_and_written_after_its_members():
    g = _conj_effect_graph()
    assert g["conjunctions"] and g["conjunctions"][0]["target"] == "e2"
    assert pf_core.effect_side(g) == {"e1", "e2", "e3"}
    # E2 has no real incoming edge, yet it is an effect (over the conjunction link)
    assert "e2" not in {e["target"] for e in g["edges"]}
    hyp, chunks = chunking.chunk_graph(g)
    own = {n: c for c in chunks for n in c["own"]}
    assert own["e2"] is own["e1"] is own["k"]           # the atomic cluster
    assert own["e2"]["side"] == "down"
    order = annotate._own_order_combined(g, own["e2"])
    pos = {n: i for i, n in enumerate(order)}
    assert pos["e1"] < pos["e2"] and pos["k"] < pos["e2"]   # members first
    if "e3" in pos:
        assert pos["e2"] < pos["e3"]


def test_conjunctive_effect_annotation_order_and_prompt():
    g = _conj_effect_graph()
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts, graph=g)), g,
                 log=lambda *a, **k: None)
    calls = [re.search(r"proposition for (\S+)\s+ONLY", u).group(1)
             for k, _, u in prompts
             if k in ("annotate_edges", "annotate_edges_uc")]
    pos = {n: i for i, n in enumerate(calls)}
    assert pos["c"] < pos["e1"] < pos["e2"] < pos["e3"] and pos["k"] < pos["e2"]
    u2 = next(u for k, _, u in prompts if k == "annotate_edges"
              and "proposition for e2 ONLY" in u)
    assert "it is the JOINT effect of e1 (written above), k (written above)" in u2
    assert "it lies BELOW the hypothesis" in u2
    assert "YOUR EDGES" not in u2.split("YOUR NODE", 1)[1].replace("see YOUR EDGES", "")
    u1 = next(u for k, _, u in prompts if k == "annotate_edges"
              and "proposition for e1 ONLY" in u)
    assert "it is one of the JOINT causes of the effect e2 (written after this one)" in u1
    assert "together with k (written later)" in u1


def test_cause_side_conjunction_order_is_unchanged():
    """A conjunction ABOVE the hypothesis keeps the target-first order."""
    from probability_flow.aspic import Conclusion, Premise
    h = Conclusion("H", prior=0.4)
    c = Conclusion("C", prior=0.3)
    h.support(c, lr=4.0)
    c.support_all([Premise("A", prior=0.4), Premise("B", prior=0.4)], leak=0.05)
    g = pf_core.from_native(h.assemble().to_dict())
    assert pf_core.effect_side(g) == set()
    _, chunks = chunking.chunk_graph(g)
    own = {n: ch for ch in chunks for n in ch["own"]}
    order = annotate._own_order_combined(g, own["c"])
    pos = {n: i for i, n in enumerate(order)}
    assert pos["c"] < pos["a"] and pos["c"] < pos["b"]


# ── undercutter subgraphs with descendants ────────────────────────────────

def _uc_effect_graph():
    """H <- A, with A -> H undercut by U; U -> V <- K (an effect of the
    undercutter with a co-cause), V -> W. Built with probability-flow."""
    from probability_flow.aspic import Conclusion, Premise
    h = Conclusion("H", prior=0.4)
    a = h.support(Premise("A", prior=0.4), lr=4.0)
    u = Conclusion("U", prior=0.3)
    u.support(Premise("Pu", prior=0.4), lr=2.0)
    h.undercut(a, by=u)
    v = Conclusion("V", prior=0.2)
    v.support(u, lr=4.0)
    v.support(Premise("K", prior=0.3), lr=2.0)
    w = Conclusion("W", prior=0.2)
    w.support(v, lr=3.0)
    return pf_core.from_native(h.assemble().to_dict())


def test_undercutter_effects_are_effect_side_nodes_of_their_side_debate():
    g = _uc_effect_graph()
    assert pf_core.undercutter_heads(g) == ["u"]
    assert pf_core.undercutter_effects(g) == {"v": "u", "w": "u"}
    assert pf_core.effect_side(g) == {"v", "w"}          # not descendants of H
    assert pf_core.undercutter_cluster(g, "u") == {"u", "pu", "v", "k", "w"}
    narr = chunking.narrators(g)
    assert narr[("u", "v")] == "v" and narr[("k", "v")] == "v" and narr[("v", "w")] == "w"
    assert narr[("a", "h")] == "a"
    hyp, chunks = chunking.chunk_graph(g)
    own = {n: c for c in chunks for n in c["own"]}
    assert set(own) == {n["id"] for n in g["nodes"]}         # every node owned
    assert own["u"] is own["a"]                                # head with the narrator
    assert own["v"]["comp"] == "u" and own["w"]["comp"] == "u" and own["k"]["comp"] == "u"
    assert own["v"]["kind"] == "gate" and own["v"]["targets"] == ["u"]
    assert own["pu"] is own["u"]          # a bare sub-argument folds into its host chunk
    assert "v" in own["u"]["inputs"]      # the effect is written elsewhere, after U


def test_undercutter_effects_are_written_after_the_undercutter():
    g = _uc_effect_graph()
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts, graph=g)), g,
                 log=lambda *a, **k: None)
    calls = [re.search(r"proposition for (\S+)\s+ONLY", u).group(1)
             for k, _, u in prompts
             if k in ("annotate_edges", "annotate_edges_uc")]
    pos = {n: i for i, n in enumerate(calls)}
    assert pos["a"] < pos["u"] < pos["v"] < pos["w"] and pos["k"] < pos["v"]
    uv = next(u for k, _, u in prompts if k == "annotate_edges"
              and "proposition for v ONLY" in u)
    assert "it lies BELOW the undercutter u, on the EFFECT side of that side-debate" in uv
    assert "it is an EFFECT of u (edge" in uv
    assert "[u -> v]" in uv.split("YOUR EDGES — write", 1)[1]
    assert "SIDE-DEBATE" in uv                            # still the undercut chunk's framing
    # step-3 ownership: the chunk owning V and W narrates their edges
    _, chunks = chunking.chunk_graph(g)
    own = {n: c for c in chunks for n in c["own"]}
    glossary = {n["id"]: f"claim {n['id']} holds" for n in g["nodes"]}
    seen = []

    def stub(kind, schema, system, user):
        seen.append(user)
        return pipeline.oracle_mock(g)(kind=kind, schema=schema, system=system, user=user)
    out = reasons.edge_reasons_chunk(LLMClient(mock=stub), g, own["v"], glossary,
                                     SimpleNamespace(world="w", tone="t"))
    assert {("u", "v"), ("k", "v"), ("v", "w")} <= set(out)


def test_undercutter_strand_covers_its_effects():
    g = _uc_effect_graph()
    kinds = []
    res = pipeline.run(LLMClient(mock=_recording(kinds, graph=g)), g,
                       log=lambda *a, **k: None)
    from nl_wrapper.pipeline import _strand_map
    strands, n2s = _strand_map(g, res["topic"])
    assert n2s["v"] == n2s["w"] == n2s["k"] == n2s["u"] == "a->h/undercutter"
    assert res["qc"]["final"]["unreasoned_edges"] == []
