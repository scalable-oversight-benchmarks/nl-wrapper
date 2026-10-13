"""The causal-graph adapter (nl_wrapper.causal_graph).

Needs probability-flow on the path and skips itself otherwise:

    PYTHONPATH="<pf 1.x checkout>:." python -m pytest tests/test_causal_graph.py
"""
import math
import os

import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("probability-flow 1.x (causal-graph) not on the path", allow_module_level=True)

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
    assert L.version.startswith(cg.SERIES + ".")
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
    re-derived here: the starting credence is the node revealed alone with
    its own report set aside (every parent at its q, defined for every
    kind), the composite baseline β̃ in bits for additive nodes."""
    from probability_flow import reveal
    g = build()
    L = cg.load(g.to_json())
    i = ids(g)
    h, a, e, b, gate = (L.node(i[k]) for k in "HAEBG")
    assert all(n.credence_source == "reveal" for n in L.nodes.values())
    # H is additive: its starting credence is σ(β̃), pf's composite baseline
    # through pf's own sigmoid — independent of the induce route the adapter
    # takes
    assert h.composite_baseline == pytest.approx(reveal.composite_baseline(g[i["H"]]))
    assert h.starting_credence == pytest.approx(reveal.sigmoid2(h.composite_baseline))
    # a root: its prior
    assert a.starting_credence == pytest.approx(0.3)
    assert a.composite_baseline == pytest.approx(cg.logit2(0.3))
    # E: β̃ = logit2(0.05) + q·w with w = 4 bits, q = .5 → +2 bits. pf 1.3's
    # reveal rule (2026-10-08): an ADDITIVE node INTERPOLATES in log-odds,
    # so its starting credence is σ(β̃) — the log-odds-interpolating judge's
    # number — while every other family marginalises
    assert e.composite_baseline == pytest.approx(cg.logit2(0.05) + 2.0)
    assert e.starting_credence == pytest.approx(cg.sigmoid2(e.composite_baseline))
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
    rel = {(i["A"], i["H"]): "A relation for A -> H."}
    out = cg.write_back(L, props, descs, edge_descriptions=rel)
    g2 = pf.CausalGraph.from_json(out)
    assert {v.id for v in g2.variables} == {v.id for v in g.variables}     # ids stable
    # edge text lands on exactly the edges given; the rest keep three keys
    assert g2.edge(g2[i["A"]], g2[i["H"]]).description == "A relation for A -> H."
    import json as _json
    assert sum("description" in e for e in _json.loads(out)["edges"]) == 1
    assert cg.load(out).edge(i["A"], i["H"]).description == "A relation for A -> H."
    with pytest.raises(KeyError):
        cg.write_back(L, edge_descriptions={(i["H"], i["A"]): "no such edge"})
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


def test_write_back_names_evidence_freely_and_merges_metadata():
    """pf reads an evidence node's name as free text (5427484): a name given
    here is written as is; an evidence node not named keeps the conventional
    "claim name:label". Metadata merges into what the item already has, and
    `drop_evidence_labels` leaves no `label` on evidence nodes."""
    import json as _json
    g = build()
    i = ids(g)
    L = cg.load(g)
    named, other = list(L.evidence.values())[:2]
    out = cg.write_back(L, {named.id: "A free-text observation."},
                        metadata={i["A"]: {"decorations": {"numeric": "n"}}},
                        edge_metadata={(i["A"], i["H"]): {"decorations": {"fuzzy": "f"}}},
                        drop_evidence_labels=True)
    g2 = pf.CausalGraph.from_json(out)
    assert g2[named.id].name == "A free-text observation."
    assert g2[other.id].name == f"{g2[other.parent].name}:{other.label}"
    assert g2[i["A"]].metadata["decorations"] == {"numeric": "n"}
    assert g2[i["A"]].metadata["implicit_prior"] == 0.25              # merged, not replaced
    assert g2.edge(g2[i["A"]], g2[i["H"]]).metadata["decorations"] == {"fuzzy": "f"}
    assert not any("label" in v for v in _json.loads(out)["variables"]
                   if "evidence_for" in v)


def test_skeleton_shape():
    g = build()
    L = cg.load(g.to_json())
    i = ids(g)
    leg = cg.skeleton(L)
    assert leg["schema"] == "causal-graph" and "topology" not in leg
    hyp = [n["id"] for n in leg["nodes"] if n.get("hypothesis")]
    assert hyp == [i["H"]]
    kinds = {n["id"]: n["kind"] for n in leg["nodes"]}
    assert kinds[i["A"]] == "root" and kinds[i["B"]] == "definitional"
    assert kinds[i["E"]] == "additive"
    assert not any(k in n for n in leg["nodes"] for k in ("ntype", "x", "y", "label", "prior"))
    pri = {n["id"]: n["credence"] for n in leg["nodes"]}
    assert pri[i["H"]] == round(L.node(i["H"]).starting_credence, 4)        # starting credences
    assert pri[i["A"]] == 0.3 and pri[i["B"]] == 0.25
    # the skeleton's `observed` and `factor` follow the policy — the game's
    # rule (every report on file, LR+) by default — never the document's
    # drawn outcome; no ground truth ever reaches the prompt-facing shape
    assert all(ev["observed"] is True and ev["factor"] == pytest.approx(ev["lr_plus"])
               for ev in leg["evidence"].values())
    by_doc = cg.skeleton(L, evidence_observed="document")["evidence"]
    assert by_doc[i["E"]]["observed"] is True and by_doc[i["A"]]["observed"] is None
    assert by_doc[i["A"]]["factor"] is None
    none = cg.skeleton(L, evidence_observed="none")["evidence"]
    assert all(ev["observed"] is None and ev["factor"] is None for ev in none.values())
    assert L.evidence[i["E"]].factor(False) == pytest.approx(0.1 / 0.7)   # LR- kept
    assert all("ground_truth" not in n.metadata for n in L.nodes.values())
    et = {(e["source"], e["target"]): e for e in leg["edges"]}
    assert not any(k in e for e in leg["edges"] for k in ("etype", "lr", "label"))
    assert et[(i["A"], i["H"])]["up"] == pytest.approx(2 ** 2.25, abs=1e-3)
    # the gate is the modulated edge's gate node; a pure gate's own edge
    # is not a skeleton edge; constitutive edges become a conjunction group
    assert et[(i["A"], i["H"])]["gate_id"] == i["G"]
    assert et[(i["A"], i["H"])]["gate"]["effect"] == "removed"
    assert (i["G"], i["H"]) not in et and (i["C"], i["B"]) not in et
    (grp,) = leg["conjunctions"]
    assert grp["target"] == i["B"] and set(grp["sources"]) == {i["C"], i["D"]}
    assert grp["operator"] == "and"
    assert leg["gates"][0]["node"] == i["G"] and leg["gates"][0]["effect"] == "removed"
    assert leg["evidence"][i["E"]]["lr_plus"] == pytest.approx(3.0)
    assert all(":" not in n["name"] for n in leg["nodes"])      # no evidence in skeleton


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
    # every gate is PURE (ruling 2026-10-07, now pf's generator's rule too):
    # a gate source carries no evidential weight into the gated target
    assert all(L.edge(g, t).factors is None
               for g, t in (("G1", "H"), ("G2", "H"), ("G3", "E2")))
    # the reveal numbers come from pf's reveal module
    assert all(n.credence_source == "reveal" for n in L.nodes.values())
    # every claim's q is 0.5 (symmetric factors); a gate's q is 0
    c1 = L.edge("C1", "C2").factors
    assert L.node("C1").q == 0.5 and c1.up == pytest.approx(1 / c1.down)
    assert all(L.node(g).q == 0.0 for g in ("G1", "G2", "G3"))
    # cluster tags as pf's generator writes them: strand, gate component
    assert L.node("G1").metadata["cluster"] == "0.0" and L.node("A2").metadata["cluster"] == "0"
    # the hypothesis starts even: its baseline is tuned so pf's
    # reveal.starting_credence(H) is 0.5
    assert L.node("H").starting_credence == pytest.approx(0.5, abs=1e-6)
    # weights are in bits: A2 -> H was designed as an odds ratio of 9
    assert L.edge("A2", "H").factors.weight == pytest.approx(math.log2(9.0))
    # the bridge: G2 is both a gate node of C2 -> H and a parent of H; its
    # side-debate must not swallow H (regression: the hypothesis chunk was
    # no longer solo and chunking crashed)
    leg = cg.skeleton(L)
    assert pf_core.gate_cluster(leg, "G2") == {"G2"}
    assert pf_core.gate_cluster(leg, "G1") == {"G1"}
    assert "H" not in pf_core.effect_side(leg) and "E1" in pf_core.effect_side(leg)
    hyp, chunks = chunking.chunk_graph(leg)
    assert hyp == "H" and any(set(c["own"]) == {"H"} for c in chunks)


def _doc_shape(doc):
    """Every key set a document uses, per record type — the thing that must
    not drift between the hand-built showcase and pf's own generator."""
    claims = [v for v in doc["variables"] if "evidence_for" not in v]
    evidence = [v for v in doc["variables"] if "evidence_for" in v]
    return {
        "top": set(doc),
        "metadata": set(doc.get("metadata") or {}),
        "claim": {k for v in claims for k in v},
        "claim_meta": {k for v in claims for k in (v.get("metadata") or {})},
        "evidence": {k for v in evidence for k in v},
        "evidence_meta": {k for v in evidence for k in (v.get("metadata") or {})},
        "cpd": {k for c in doc["cpds"] for k in c["cpd"]},
        "gate": {k for c in doc["cpds"] for g in c["cpd"].get("gates", []) for k in g},
        "edge": {k for e in doc["edges"] for k in e},
    }


def test_showcase_has_the_generators_document_shape():
    """The hand-built showcase must carry everything a generated document
    carries (top-level metadata, implicit priors, observed evidence) and
    nothing pf's writer would not emit — it is written by pf's own writer and
    round-trips through pf's reader — carries no sampled world (pf 1.4's
    rule), and every virtual evidence node is observed True (the game's
    rule)."""
    import json

    from probability_flow.generation import (
        GraphSpec,
        StructureSpec,
        check_reveal_legal,
        generate,
        leaks_ground_truth,
    )
    show = json.loads(open(SHOWCASE).read())
    # a generated document WITH gates, so the gate record shape is compared too
    spec = GraphSpec(structures=(StructureSpec(n=2, m=1, size=5),), gate_prob=1.0)
    gen = next(d for d in (json.loads(generate(spec, seed=s).to_json()) for s in range(20))
               if any(c["cpd"].get("gates") for c in d["cpds"]))
    a, b = _doc_shape(show), _doc_shape(gen)
    # pf 1.4's generator fingerprints the code that drew a document (version,
    # and the commit when pf runs from a checkout): provenance of pf's
    # generator, which the hand-built showcase must not claim
    b["metadata"] -= {"generator_version", "generator_commit", "generator_dirty"}
    for part in b:
        assert b[part] <= a[part], f"{part}: showcase lacks {b[part] - a[part]}"
    # the showcase's extras are official format features the generator does
    # not use: definitions and logical CPDs, provenance
    assert a["claim"] - b["claim"] <= {"definitional"}
    assert a["cpd"] - b["cpd"] <= {"constituents", "operator"}
    assert a["top"] - b["top"] == set()
    ev = [v for v in show["variables"] if "evidence_for" in v]
    assert ev and all(v["observed"] is True for v in ev)
    assert not leaks_ground_truth(show)
    assert show["metadata"]["generator"].startswith("nl-wrapper")
    # pf accepts it unchanged and it is reveal-legal
    g = pf.CausalGraph.from_json(open(SHOWCASE).read())
    check_reveal_legal(g)
    assert json.loads(g.to_json()) == show


@pytest.mark.skipif(not os.path.isdir(PF_EXAMPLES), reason="pf examples not alongside the package")
def test_shipped_examples_load():
    # pf 1.4 replaced spare-key with Twelve Angry Men: counted and logical
    # definitions, removed / weakened / strengthened gates, authored tables
    L = cg.load(os.path.join(PF_EXAMPLES, "twelve-angry-men.json"))
    assert L.hypothesis == "v6"
    v9 = L.node("v9")
    assert (v9.kind, v9.operator, v9.k) == ("definitional", "exactly", 1)
    assert set(v9.constituents) == {"v6", "v8"}
    assert {n.operator for n in L.nodes.values() if n.kind == "definitional"} == {
        "exactly", "and", "or"}
    assert L.edge("v15", "v26").gate.source == "v14"                        # hard gate
    effects = {e.gate.classify(e.factors.weight) for e in L.edges if e.gate}
    assert effects == {"removed", "weakened", "strengthened"}
    assert any(n.kind == "table" for n in L.nodes.values())                 # authored tables
    assert all(0 < n.starting_credence < 1 for n in L.nodes.values()
               if n.starting_credence is not None)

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


def test_write_back_pins_every_report_positive_under_the_true_policy():
    """The decorated document must agree with its text: under the "true"
    policy every evidence node is written as observed positive; other
    policies leave the recorded outcomes alone."""
    from probability_flow.evidence import Evidence
    g = build()
    ev = [v for v in g.variables if isinstance(v, Evidence)]
    ev[0].observe(False)
    ev[1].observe(None)
    loaded = cg.load(g.to_json())
    kept = pf.CausalGraph.from_json(cg.write_back(loaded, evidence_observed="document"))
    states = {v.id: v.observed for v in kept.variables if isinstance(v, Evidence)}
    assert states[ev[0].id] is False and states[ev[1].id] is None
    loaded = cg.load(g.to_json())
    forced = pf.CausalGraph.from_json(cg.write_back(loaded, evidence_observed="true"))
    assert all(v.observed is True for v in forced.variables if isinstance(v, Evidence))
