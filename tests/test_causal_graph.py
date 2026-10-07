"""The 1.2 causal-graph adapter (nl_wrapper.causal_graph).

Runs ONLY against probability-flow 1.2 (the `causal-graphs` package); the rest
of the suite needs the 0.x package, and the two cannot share an environment,
so this file skips itself when the 1.2 package is not the one on the path:

    PYTHONPATH="<pf 1.2 checkout>:." python -m pytest tests/test_causal_graph.py
"""
import math
import os

import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("probability-flow 1.2 (causal-graph) not on the path", allow_module_level=True)

from _cg_fixture import build, ids  # noqa: E402

from nl_wrapper import causal_graph as cg  # noqa: E402

PF_EXAMPLES = os.path.join(os.path.dirname(pf.__file__), "..", "examples")


def test_detect_schema():
    doc = build().to_json()
    assert cg.detect_schema(doc) == "causal-graph"
    assert cg.detect_schema({"nodes": [], "edges": []}) == "flow"
    assert cg.detect_schema("not json") == "flow"


def test_load_splits_skeleton_from_evidence():
    g = build()
    L = cg.load(g.to_json())
    i = ids(g)
    assert set(L.nodes) == set(i.values())
    assert set(L.evidence) == set(i.values()) - {i["H"]}   # every node but H
    assert L.node(i["H"]).evidence is None
    assert L.hypothesis == i["H"]
    assert L.version.startswith("1.3")
    h = L.node(i["H"])
    assert h.kind == "additive" and set(h.parents) == {i["A"], i["B"], i["G"]}
    assert h.children == (i["E"],)                      # evidence children excluded
    assert L.node(i["A"]).kind == "root" and L.node(i["A"]).prior == 0.3
    b = L.node(i["B"])
    assert b.kind == "definitional" and b.operator == "and"
    assert b.constituents == {i["C"]: (True,), i["D"]: (True,)}
    ev = L.evidence[i["E"]]
    assert (ev.p_if, ev.p_if_not, ev.observed) == (0.9, 0.3, True)
    assert ev.lr_plus == pytest.approx(3.0)
    assert L.evidence[i["A"]].observed is None


def test_factors_and_q_from_metadata():
    g = build()
    L = cg.load(g.to_json())
    i = ids(g)
    a_h = L.edge(i["A"], i["H"])
    assert a_h.kind == "causal" and a_h.factors.q == 0.25      # metadata wins
    assert a_h.factors.weight == pytest.approx(3.0)             # log2(8)
    assert a_h.factors.up == pytest.approx(2 ** 2.25)
    assert a_h.factors.down == pytest.approx(2 ** -0.75)
    assert a_h.factors.up / a_h.factors.down == pytest.approx(8.0)
    assert a_h.factors.direction == "promotes"
    b_h = L.edge(i["B"], i["H"])
    assert b_h.factors.q == 0.5                                 # default
    assert b_h.factors.up == pytest.approx(b_h.factors.down ** -1)   # reciprocal at q=.5
    assert cg.factors(-2.0).direction == "inhibits"
    assert cg.factors(-2.0).up == pytest.approx(0.5) and cg.factors(-2.0).down == pytest.approx(2.0)


def test_gate_on_the_modulated_edge():
    g = build()
    L = cg.load(g.to_json())
    i = ids(g)
    a_h = L.edge(i["A"], i["H"])
    assert a_h.gate is not None and a_h.gate.source == i["G"]
    assert a_h.gate.weight_gated == 0.0                         # hard gate
    assert (a_h.gate.factors.up, a_h.gate.factors.down) == (1.0, 1.0)
    assert a_h.gate.classify(a_h.factors.weight) == "removed"
    g_h = L.edge(i["G"], i["H"])
    assert g_h.is_gate_edge and g_h.factors is None             # a pure gate carries no factor
    assert L.node(i["H"]).gates[0].modulates == i["A"]


def test_starting_credence_from_pf_reveal():
    """The reveal-game numbers come from pf's own reveal module, never
    re-derived here: the starting credence is the node's marginal with every
    parent at its q (defined for every kind), the composite baseline β̃ in
    bits for additive nodes."""
    from probability_flow import reveal
    g = build()
    L = cg.load(g.to_json())
    i = ids(g)
    h, a, e, b, gate = (L.node(i[k]) for k in "HAEBG")
    assert all(n.credence_source == "reveal" for n in L.nodes.values())
    assert h.starting_credence == pytest.approx(reveal.starting_credence(g[i["H"]]))
    assert h.composite_baseline == pytest.approx(reveal.composite_baseline(g[i["H"]]))
    # a root: its prior
    assert a.starting_credence == pytest.approx(0.3)
    assert a.composite_baseline == pytest.approx(cg.logit2(0.3))
    # E: β̃ = logit2(0.05) + q·w with w = 4 bits, q = .5 → +2 bits; its
    # starting credence is the TRUE marginal, not σ(β̃) (sigmoid of an
    # expectation vs expectation of a sigmoid)
    assert e.composite_baseline == pytest.approx(cg.logit2(0.05) + 2.0)
    assert e.starting_credence == pytest.approx(
        0.5 * 0.05 + 0.5 * cg.sigmoid2(cg.logit2(0.05) + 4.0))
    assert e.starting_credence != pytest.approx(cg.sigmoid2(e.composite_baseline))
    # definitional AND over two parts at q = 0.5: 0.25 (Alex's ruling), no β̃
    assert b.starting_credence == pytest.approx(0.25) and b.composite_baseline is None
    # H's composite baseline folds the gate source at q = 0 and A at its 0.25
    assert h.composite_baseline == pytest.approx(cg.logit2(0.1) + 0.25 * 3.0 + 0.5 * 2.0 + 0.0)
    assert gate.q == 0.0 and L.node(i["A"]).q == 0.25
    # pf's sigmoid2 and ours agree (bits, not nats)
    assert cg.sigmoid2(1.5) == pytest.approx(reveal.sigmoid2(1.5))


def test_hypothesis_override_and_validation():
    g = build()
    i = ids(g)
    assert cg.load(g.to_json(), hypothesis=i["E"]).hypothesis == i["E"]
    with pytest.raises(ValueError):
        cg.load(g.to_json(), hypothesis="nope")
    with pytest.raises(ValueError):
        cg.load({"nodes": [], "edges": []})


def test_noisy_is_out_of_scope():
    from probability_flow import noisy
    g = pf.CausalGraph("n")
    a, b, x = (g.add_variable(n) for n in "abx")
    a.set_prior(0.5)
    b.set_prior(0.5)
    a.causes(x)
    b.causes(x)
    x.set_cpd(noisy.Or({a: 0.9, b: 0.3}, leak=0.01))
    with pytest.raises(ValueError, match="noisy"):
        cg.load(g)


def test_write_back_renames_and_round_trips():
    g = build()
    i = ids(g)
    before = {v.id: float(v.posterior()) for v in g.variables if v.is_binary}
    L = cg.load(g.to_json())
    props = {nid: f"Proposition for {nid}" for nid in L.nodes}
    descs = {nid: f"Blurb for {nid}" for nid in L.nodes}
    descs.update({ev.id: f"Observation for {ev.parent}" for ev in L.evidence.values()})
    out = cg.write_back(L, props, descs)
    g2 = pf.CausalGraph.from_json(out)
    assert {v.id for v in g2.variables} == {v.id for v in g.variables}     # ids stable
    assert g2[i["H"]].name == f"Proposition for {i['H']}"
    assert g2[i["H"]].description == f"Blurb for {i['H']}"
    ev = g2[i["E"]].evidence
    assert ev.name == f"Proposition for {i['E']}:report"                    # re-derived
    assert ev.description == f"Observation for {i['E']}"
    # the sampled world and the drawn observations ride through untouched
    assert g2[i["E"]].evidence.observed is True
    assert g2[i["A"]].metadata["implicit_prior"] == 0.25
    assert g2.hypothesis.id == i["H"]
    after = {v.id: float(v.posterior()) for v in g2.variables if v.is_binary}
    for k, p in before.items():
        assert after[k] == pytest.approx(p, abs=1e-12)                        # numbers untouched


def test_write_back_refuses_to_name_an_evidence_node():
    g = build()
    L = cg.load(g)
    ev = next(iter(L.evidence.values()))
    with pytest.raises(ValueError, match="evidence node"):
        cg.write_back(L, {ev.id: "a name"})


def test_legacy_skeleton_bridge():
    g = build()
    L = cg.load(g.to_json())
    i = ids(g)
    leg = cg.legacy_skeleton(L)
    assert leg["schema"] == "causal-graph" and leg["topology"] == "radial"
    nt = {n["id"]: n["ntype"] for n in leg["nodes"]}
    assert nt[i["H"]] == "hypothesis" and nt[i["A"]] == "ordinary"
    assert nt[i["B"]] == "conclusion" and nt[i["E"]] == "conclusion"
    pri = {n["id"]: n["prior"] for n in leg["nodes"]}
    assert pri[i["H"]] == round(L.node(i["H"]).starting_credence, 4)        # starting credences
    assert pri[i["A"]] == 0.3 and pri[i["B"]] == 0.25
    # no observation and no ground truth ever reaches the prompt-facing shape
    assert all("observed" not in ev for ev in leg["evidence"].values())
    assert all("ground_truth" not in n.metadata for n in L.nodes.values())
    et = {(e["source"], e["target"]): e for e in leg["edges"]}
    assert et[(i["A"], i["H"])]["etype"] == "defeas"
    assert et[(i["A"], i["H"])]["lr"] == pytest.approx(8.0, abs=1e-3)
    assert et[(i["A"], i["H"])]["up"] == pytest.approx(2 ** 2.25, abs=1e-3)
    # the gate is the modulated edge's undercutter; a pure gate's own edge
    # is not a skeleton edge; constitutive edges become a conjunction group
    assert et[(i["A"], i["H"])]["undercutter_id"] == i["G"]
    assert et[(i["A"], i["H"])]["gate"]["effect"] == "removed"
    assert (i["G"], i["H"]) not in et and (i["C"], i["B"]) not in et
    (grp,) = leg["conjunctions"]
    assert grp["target"] == i["B"] and set(grp["sources"]) == {i["C"], i["D"]}
    assert grp["operator"] == "and"
    assert leg["gates"][0]["node"] == i["G"] and leg["gates"][0]["effect"] == "removed"
    assert leg["evidence"][i["E"]]["lr_plus"] == pytest.approx(3.0)
    assert all(":" not in n["label"] for n in leg["nodes"])     # no evidence in skeleton


SHOWCASE = os.path.join(os.path.dirname(__file__), "..", "examples",
                        "showcase-20.causal-graph.json")


def test_showcase_skeleton_structures():
    """The 20-claim showcase (tools/make_showcase_graph.py): every structure
    the mode decorates, read back through the adapter and the bridge."""
    from nl_wrapper import chunking, pf_core
    L = cg.load(SHOWCASE)
    assert L.hypothesis == "H" and len(L.nodes) == 20 and len(L.evidence) == 19
    assert L.node("H").evidence is None                 # H is what we infer
    kinds = {n.kind for n in L.nodes.values()}
    assert kinds == {"root", "additive", "definitional"}
    assert L.node("B").operator == "and" and L.node("D").operator == "or"
    gates = {(g.source, g.modulates): g for n in L.nodes.values() for g in n.gates}
    assert set(gates) == {("G1", "A2"), ("G2", "C2"), ("G3", "H")}
    assert gates[("G1", "A2")].classify(L.edge("A2", "H").factors.weight) == "removed"
    assert gates[("G2", "C2")].classify(L.edge("C2", "H").factors.weight) == "strengthened"
    assert gates[("G3", "H")].classify(L.edge("H", "E2").factors.weight) == "reversed"
    # a gate with a weight of its own keeps its edge; a pure gate's edge carries none
    assert L.edge("G2", "H").factors is not None and L.edge("G1", "H").factors is None
    # the reveal numbers come from pf's reveal module
    assert all(n.credence_source == "reveal" for n in L.nodes.values())
    # every claim's q is 0.5 (symmetric factors); a gate's q is 0, so its
    # own edge's up factor is the whole odds ratio and its down factor is 1
    c1 = L.edge("C1", "C2").factors
    assert L.node("C1").q == 0.5 and c1.up == pytest.approx(1 / c1.down)
    assert all(L.node(g).q == 0.0 for g in ("G1", "G2", "G3"))
    g2 = L.edge("G2", "H").factors
    assert g2.up == pytest.approx(1.5, rel=1e-6) and g2.down == pytest.approx(1.0)
    # the hypothesis starts even: its baseline is tuned so pf's
    # reveal.starting_credence(H) is 0.5
    assert L.node("H").starting_credence == pytest.approx(0.5, abs=1e-6)
    # weights are in bits: A2 -> H was designed as an odds ratio of 9
    assert L.edge("A2", "H").factors.weight == pytest.approx(math.log2(9.0))
    # the bridge: G2 is both an undercutter of C2 -> H and a parent of H; its
    # side-debate must not swallow H (regression: the hypothesis chunk was
    # no longer solo and chunking crashed)
    leg = cg.legacy_skeleton(L)
    assert pf_core.undercutter_cluster(leg, "G2") == {"G2"}
    assert pf_core.undercutter_cluster(leg, "G1") == {"G1"}
    assert "H" not in pf_core.effect_side(leg) and "E1" in pf_core.effect_side(leg)
    hyp, chunks = chunking.chunk_graph(leg)
    assert hyp == "H" and any(set(c["own"]) == {"H"} for c in chunks)


@pytest.mark.skipif(not os.path.isdir(PF_EXAMPLES), reason="pf examples not alongside the package")
def test_shipped_examples_load():
    L = cg.load(os.path.join(PF_EXAMPLES, "spare-key-example.json"))
    assert L.hypothesis == "v6"
    v5 = L.node("v5")
    assert (v5.kind, v5.operator, v5.k) == ("definitional", "exactly", 1)
    assert set(v5.constituents) == {"v0", "v1"}
    assert L.edge("v7", "v9").gate.source == "v8"                           # hard undercut
    assert L.evidence["v6"].states == ("no marks", "inconclusive", "fresh scratches")
    assert L.evidence["v6"].lr_plus is None                                 # categorical: rows only
    assert L.node("v4").kind == "table"                                     # authored 3×3 table

    S = cg.load(os.path.join(PF_EXAMPLES, "speeding-camera.json"))
    v2_v5 = S.edge("v2", "v5")
    assert v2_v5.gate.source == "v3"
    assert v2_v5.gate.weight_gated == pytest.approx(math.log2(441.0))
    assert v2_v5.gate.classify(v2_v5.factors.weight) == "strengthened"
    assert S.edge("v3", "v5").is_gate_edge and S.edge("v3", "v5").factors is None
    v4 = S.node("v4")                                   # the hypothesis is definitional here
    assert (v4.kind, v4.operator, set(v4.constituents)) == ("definitional", "and", {"v1", "v2"})
    for n in S.nodes.values():
        assert n.credence_source == "reveal" and 0 < n.starting_credence < 1
