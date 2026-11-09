"""probability-flow documents: loading, write-back, the decorated format, the
generator, and the viewer.

Sections, one per former test file: test_causal_graph.py,
test_causal_graph_pipeline.py, test_generate_cg.py, test_viewer.py."""
import csv
import importlib.util
import json
import math
import os
from pathlib import Path

import pytest
from _support import HAVE_PF, needs_pf, pf

from nl_wrapper import calibration as C
from nl_wrapper import causal_graph as cg
from nl_wrapper import pipeline, reasons, viewer
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock
from nl_wrapper.preflight import preflight, preflight_files, preflight_report

if HAVE_PF:
    import generate_cg
    from _cg_fixture import build, ids


# ── from test_causal_graph.py ──────────────────────────────────────────────────────
# The causal-graph adapter (nl_wrapper.causal_graph).
#
# Needs probability-flow on the path and skips itself otherwise:
#
#     PYTHONPATH="<pf 1.x checkout>:." python -m pytest tests/test_causal_graph.py

def _failing_rows(rows, check):
    """{row: what failed} for every row whose `check(row)` fails an assert
    (or a pytest.raises that did not raise): one test reports every row."""
    wrong = {}
    for row in rows:
        try:
            check(row)
        except (AssertionError, pytest.fail.Exception) as e:
            wrong[row] = str(e) or "assertion failed"
    return wrong


PF_EXAMPLES = (os.path.join(os.path.dirname(pf.__file__), "..", "examples")
               if pf else "")


@needs_pf
def test_load_reads_skeleton_evidence_and_gates():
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
    # the gate rides on the modulated edge; a pure gate edge carries no factor
    a_h = L.edge(i["A"], i["H"])
    assert a_h.gate is not None and a_h.gate.source == i["G"]
    assert a_h.gate.weight_gated == 0.0                         # hard gate
    assert (a_h.gate.factors.up, a_h.gate.factors.down) == (1.0, 1.0)
    assert a_h.gate.classify(a_h.factors.weight) == "removed"
    g_h = L.edge(i["G"], i["H"])
    assert g_h.is_gate_edge and g_h.factors is None
    assert L.node(i["H"]).gates[0].modulates == i["A"]


@needs_pf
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


@needs_pf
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


@needs_pf
def test_load_refusals_and_schema_detection():
    g = build()
    i = ids(g)
    assert cg.detect_schema(g.to_json()) == "causal-graph"
    assert cg.detect_schema({"nodes": [], "edges": []}) == "flow"
    assert cg.detect_schema("not json") == "flow"
    assert cg.load(g.to_json(), hypothesis=i["E"]).hypothesis == i["E"]
    with pytest.raises(ValueError):
        cg.load(g.to_json(), hypothesis="nope")
    with pytest.raises(ValueError):
        cg.load({"nodes": [], "edges": []})
    # noisy CPDs are out of scope
    from probability_flow import noisy
    n = pf.CausalGraph("n")
    a, b, x = (n.add_variable(v) for v in "abx")
    a.set_prior(0.5)
    b.set_prior(0.5)
    a.causes(x)
    b.causes(x)
    x.set_cpd(noisy.Or({a: 0.9, b: 0.3}, leak=0.01))
    with pytest.raises(ValueError, match="noisy"):
        cg.load(n)


@needs_pf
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


@needs_pf
def test_write_back_options():
    """pf reads an evidence node's name as free text (5427484): a name given
    here is written as is; an evidence node not named keeps the conventional
    "claim name:label". Metadata merges into what the item already has,
    `drop_evidence_labels` leaves no `label` on evidence nodes, and the
    document agrees with its text: under the "true" observation policy every
    report is written observed positive, other policies leave the recorded
    outcomes alone."""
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

    from probability_flow.evidence import Evidence
    g = build()
    ev = [v for v in g.variables if isinstance(v, Evidence)]
    ev[0].observe(False)
    ev[1].observe(None)
    kept = pf.CausalGraph.from_json(cg.write_back(cg.load(g.to_json()),
                                                  evidence_observed="document"))
    states = {v.id: v.observed for v in kept.variables if isinstance(v, Evidence)}
    assert states[ev[0].id] is False and states[ev[1].id] is None
    forced = pf.CausalGraph.from_json(cg.write_back(cg.load(g.to_json()),
                                                    evidence_observed="true"))
    assert all(v.observed is True for v in forced.variables if isinstance(v, Evidence))


@needs_pf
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


@needs_pf
def test_showcase_skeleton_structures():
    """The 20-claim showcase (examples/showcase-20.causal-graph.json): every structure
    the mode decorates, read back through the adapter and the bridge."""
    from nl_wrapper import pf_core
    from nl_wrapper.stage1 import structure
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
    # side-debate must not swallow H (regression: the hypothesis was pulled
    # into a gate's side-debate and the old chunker crashed)
    leg = cg.skeleton(L)
    assert pf_core.gate_cluster(leg, "G2") == {"G2"}
    assert pf_core.gate_cluster(leg, "G1") == {"G1"}
    assert "H" not in pf_core.effect_side(leg) and "E1" in pf_core.effect_side(leg)
    order = structure.claim_order(leg)
    assert order[0] == "H" and sorted(order) == sorted(L.nodes)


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


@needs_pf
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
    show = json.loads(Path(SHOWCASE).read_text())
    # a generated document WITH gates, so the gate record shape is compared too
    spec = GraphSpec(structures=(StructureSpec(n=2, m=1, size=5),), gate_prob=1.0)
    gen = next(d for d in (json.loads(generate(spec, seed=s).to_json()) for s in range(20))
               if any(c["cpd"].get("gates") for c in d["cpds"]))
    a, b = _doc_shape(show), _doc_shape(gen)
    # pf 1.4's generator fingerprints the code that drew a document (version,
    # and the commit when pf runs from a checkout): provenance of pf's
    # generator, which the hand-built showcase must not claim (pf 1.5 adds
    # the spec it drew from and the checkout's remote)
    b["metadata"] -= {"generator_version", "generator_commit", "generator_dirty",
                      "generator_remote", "spec"}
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
    g = pf.CausalGraph.from_json(Path(SHOWCASE).read_text())
    check_reveal_legal(g)
    assert json.loads(g.to_json()) == show


@needs_pf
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


# ── from test_causal_graph_pipeline.py ─────────────────────────────────────────────
# The full mock pipeline on a probability-flow 1.x document (build step 2).
# Skips itself unless the 1.x package is on the path (see test_causal_graph).

def _run(doc, **kw):
    client = LLMClient(mock=oracle_mock(doc))
    res = pipeline.run(client, doc, log=lambda *_: None, **kw, seed_topic=MOCK_TOPIC)
    return client, res


@needs_pf
def test_mock_run_end_to_end():
    g = build()
    doc = g.to_json()
    i = ids(g)
    _, res = _run(doc, qc=True)
    assert res["semantics"] == "factors"
    gold = res["gold"]
    assert gold["schema"] == "causal-graph" and gold["hypothesis"] == i["H"]
    # every skeleton node annotated; evidence nodes are not skeleton nodes
    assert set(res["glossary"]) == set(i.values())
    # every edge carries the two-factor relation, assembled in the frames
    for e in gold["edges"]:
        assert "up" in e and "down" in e
        assert reasons.split_factor_relation(e["relation_reason"]) is not None
        assert e["relation_template"].startswith("Taking ")
    # the gate rides on the modulated edge as its gate node, the gate
    # node's own edge is not a skeleton edge, the gate has text
    a_h = next(e for e in gold["edges"] if e["source"] == i["A"])
    assert a_h["gate_id"] == i["G"]
    assert not any(e["source"] == i["G"] for e in gold["edges"])
    (gate,) = gold["gates"]
    assert gate["effect"] == "removed" and gate["gate_reason"]
    # the constitutive whole is a conjunction group with operator and parts
    (grp,) = gold["conjunctions"]
    assert grp["operator"] == "and" and set(grp["parts"]) == {i["C"], i["D"]}
    assert all(p["reason"] for p in grp["parts"].values())
    # every node (bar the hypothesis) has a sourceless starting-credence blurb
    for n in gold["nodes"]:
        if n.get("hypothesis"):
            assert "Before anything else is revealed" in n["fuzzy"]
            continue
        assert n["credence_reason"] and "Before anything else in the case" in n["credence_template"]
    # evidence text on every node with evidence (every node but H)
    assert set(gold["evidence"]) == set(i.values()) - {i["H"]}
    for ev in gold["evidence"].values():
        assert ev["observation_reason"].startswith(ev["observation"][:-1])
        # the fact on file + one effect clause, then the factor template
        assert "Given this," in ev["fuzzy"] and "given the report on file" in ev["fuzzy"].lower()
        assert ev["observed"] is True and ev["factor"] == pytest.approx(ev["lr_plus"])
    # gates all green under the oracle
    final = res["qc"]["final"]
    assert final["issues"] == 0, final
    for gate_name in ("edge_gate", "evidence_gate", "gate_text_gate",
                      "restatement_gate"):
        assert final[gate_name]["remaining"] == [], gate_name
    cov = final["coverage"]
    assert cov["evidence_gate"]["items"] == len(i) - 1          # H carries none
    assert cov["evidence_gate"]["unjudged_final"] == []
    assert cov["gate_text_gate"]["items"] == 1 and cov["gate_text_gate"]["unjudged_final"] == []


@needs_pf
def test_document_write_back_and_sidecar():
    import json as _json

    from probability_flow.evidence import Evidence

    from nl_wrapper import describe
    g = build()
    i = ids(g)
    _, res = _run(g.to_json(), qc=False)
    doc = _json.loads(res["document"])
    g2 = pf.CausalGraph.from_json(res["document"])
    gold = res["gold"]
    assert {v.id for v in g2.variables} == {v.id for v in g.variables}
    assert all(e["relation_reason"] for e in gold["edges"])
    assert gold["gates"][0]["node"] == i["G"] and gold["gates"][0]["gate_reason"]
    (grp,) = [c for c in gold["conjunctions"] if c.get("operator")]
    assert grp["operator"] == "and"
    assert {ev["id"] for ev in gold["evidence"].values()} == {
        g[k].evidence.id for k in i.values() if k != i["H"]}

    # claims: name = proposition; decorations; description = template + fuzzy;
    # the template never restates the proposition; the blurb carries no frame
    for v in doc["variables"]:
        if "evidence_for" in v:
            continue
        dec = v["metadata"]["decorations"]
        assert set(dec) == {"numeric", "template", "fuzzy"}
        assert v["name"] == res["glossary"][v["id"]]
        assert v["description"] == f"{dec['template']} {dec['fuzzy']}".strip()
        assert describe.quote(v["name"]) not in dec["template"]
        assert not dec["fuzzy"].startswith("“")
        assert "probability of" in dec["numeric"]

    # evidence nodes: named by their observation; nothing else decorated
    for v in doc["variables"]:
        if "evidence_for" not in v:
            continue
        assert v["name"] == gold["evidence"][v["evidence_for"]]["observation"]
        assert "description" not in v and "label" not in v
        assert "decorations" not in (v.get("metadata") or {})

    # every edge decorated; description = template + fuzzy
    edges = {(e["source"], e["target"]): e for e in doc["edges"]}
    for e in doc["edges"]:
        dec = e["metadata"]["decorations"]
        assert e["description"] == f"{dec['template']} {dec['fuzzy']}".strip(), e
    for e in gold["edges"]:                                   # causal
        dec = edges[(e["source"], e["target"])]["metadata"]["decorations"]
        assert dec["fuzzy"].startswith("Should the cause hold, ")
        assert "multiplied by" in dec["numeric"]
    for part, rec in grp["parts"].items():                    # constitutive
        part_dec = edges[(part, grp["target"])]["metadata"]["decorations"]
        assert part_dec["template"] == rec["template"]
    for gt in gold["gates"]:                    # gate: names itself and its cause
        dec = edges[(gt["node"], gt["target"])]["metadata"]["decorations"]
        assert "the gate" not in dec["fuzzy"]
        assert dec["fuzzy"].startswith(
            f"While {describe.quote(res['glossary'][gt['node']])} holds, should "
            f"{describe.quote(res['glossary'][gt['source']])} hold, ")
    for cid, ev in gold["evidence"].items():                  # evidence: LR+ and its bearing
        dec = edges[(cid, ev["id"])]["metadata"]["decorations"]
        assert dec["fuzzy"].startswith("Given this, ")
        assert ev["observation"].rstrip(".") not in dec["fuzzy"]
        assert "multiplied by" in dec["numeric"]

    # numbers untouched by the write-back — modulo the observation policy:
    # under "true" (the default) every report is written as observed
    # positive, the state the text describes, so compare against the input
    # graph with its reports pinned the same way
    for v in g.variables:
        if isinstance(v, Evidence):
            v.observe(True)
    for v in g.variables:
        if v.is_binary:
            assert float(g2[v.id].posterior()) == pytest.approx(float(v.posterior()), abs=1e-12)


@needs_pf
def test_factor_phrase_and_templates():
    assert "promotes T" in C.factor_phrase(2.83, 0.354, "T")
    assert "divides" in C.factor_phrase(2.83, 0.354, "T")
    assert C.factor_phrase(1.0, 1.0, "T").startswith("has no bearing")
    assert C.factor_to_phrase(1.0) == ("none", "no")
    assert C.factor_to_phrase(0.3)[0] == "down"


PF_EXAMPLES_cgp = Path("/Users/chatrik/Claude/probability-flow/examples")


def _no_calls(kind, schema, system, user):
    raise AssertionError(f"a model call ({kind}) before the refusal")


def _refused_up_front(path, tmp_path):
    doc = path.read_text()
    problems = preflight(doc)
    assert problems and all("table CPD over its parents" in p or "operator" in p
                            for p in problems)
    with pytest.raises(ValueError, match="cannot decorate this document") as ei:
        pipeline.run(LLMClient(mock=_no_calls), doc, log=lambda *_: None,
                     seed_topic=MOCK_TOPIC)
    assert len(str(ei.value).splitlines()) == len(problems) + 2
    from nl_wrapper import causal_graph
    with pytest.raises(ValueError, match="has no odds factors"):
        causal_graph.skeleton(causal_graph.load(doc))
    # a set run lists every bad input before starting anything
    good = tmp_path / "good.json"
    good.write_text(build().to_json())
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    bad = preflight_files([good, path, broken], documents_only=True)
    assert set(bad) == {path, broken}
    assert bad[broken][0].startswith("unreadable")
    report = preflight_report(bad)
    assert report.startswith("2 input(s) cannot be decorated — nothing was started")


@needs_pf
def test_every_hand_authored_table_cpd_example_is_refused_up_front(tmp_path):
    """pf's hand-authored examples carry table CPDs over parents (no odds
    factors to word): run refuses them with every problem listed and no
    model call; the adapter's skeleton raises a clear error, not an
    AttributeError."""
    paths = [p for name in ("twelve-angry-men", "speeding-camera")
             if (p := PF_EXAMPLES_cgp / f"{name}.json").exists()]
    if not paths:
        pytest.skip("probability-flow examples not present")

    def check(path):
        (tmp_path / path.stem).mkdir()
        _refused_up_front(path, tmp_path / path.stem)
    wrong = _failing_rows(paths, check)
    assert not wrong, wrong


@needs_pf
def test_preflight_names_every_problem_at_once():
    """The decoratable fixture passes; a document with several problems
    has them all named at once; a missing hypothesis is refused unless
    the run names one."""
    assert preflight(build().to_json()) == []
    g = build()
    g.hypothesis = None
    doc = json.loads(g.to_json())
    for c in doc["cpds"]:                               # a counted definition
        if c["cpd"].get("type") == "logical":
            c["cpd"]["operator"] = "at_least"
            c["cpd"]["k"] = 1
    problems = preflight(json.dumps(doc))
    assert any("no hypothesis" in p for p in problems), problems
    assert any("'at_least' operator" in p for p in problems), problems
    assert preflight({"nodes": []}, documents_only=True) == [
        "not a probability-flow causal-graph document"]
    g = build()
    g.hypothesis = None
    doc = g.to_json()
    with pytest.raises(ValueError, match="hypothesis"):
        _run(doc, qc=False)
    _, res = _run(doc, qc=False, hypothesis=ids(g)["H"])
    assert res["gold"]["hypothesis"] == ids(g)["H"]


# ── from test_generate_cg.py ───────────────────────────────────────────────────────
# pf's generator feeding the causal-graph mode (tools/generate_cg.py): a
# generated document loads, orders and decorates end to end under the oracle,
# and no ground truth reaches a prompt, the sidecar or the written document
# (pf 1.4 no longer writes the sampled world). Needs probability-flow 1.4.

ROOT = Path(__file__).resolve().parent.parent


@needs_pf
def test_generated_document_hides_the_world_and_decorates(tmp_path):
    """One generated document: it loads with the policy's observations and
    pf's weights, and neither it, the decorated document, the gold, nor any
    prompt carries a world."""
    from probability_flow.generation import leaks_ground_truth
    (path,) = generate_cg.generate_documents(
        [11], generate_cg.make_spec("medium", {"gate_prob": 0.8}), tmp_path,
        log=lambda *_: None)
    text = path.read_text()
    doc = json.loads(text)
    assert doc["version"].startswith(cg.SERIES + ".") and doc["metadata"]["seed"] == 11
    assert not leaks_ground_truth(doc)                  # pf 1.4 writes no world…
    L = cg.load(str(path))
    assert L.hypothesis == doc["hypothesis"]
    assert all("ground_truth" not in n.metadata for n in L.nodes.values())   # …we never expose it
    assert L.node(L.hypothesis).evidence is None and len(L.evidence) == len(L.nodes) - 1
    assert all(n.credence_source == "reveal" for n in L.nodes.values())
    # weights are bits straight from the document
    w = {(c["variable"], p): v for c in doc["cpds"]
         for p, v in (c["cpd"].get("weights") or {}).items()}
    for e in L.edges:
        if e.factors is not None and (e.target, e.source) in w:
            assert e.factors.weight == pytest.approx(w[(e.target, e.source)])
    # gate sources fold at q = 0, as pf's reveal module rules
    for n in L.nodes.values():
        for g in n.gates:
            assert L.node(g.source).q == 0.0
    # the skeleton's `observed` follows the POLICY (every report on file,
    # observed True); the tool pins every report positive through pf's
    # `evidence_observed` knob, and the document's own outcomes are
    # reachable with evidence_observed="document"
    assert all(ev["observed"] is True for ev in cg.skeleton(L)["evidence"].values())
    drawn = {v["id"]: v["observed"] for v in doc["variables"] if "evidence_for" in v}
    assert drawn and all(o is True for o in drawn.values())
    by_doc = cg.skeleton(L, evidence_observed="document")["evidence"]
    assert all(ev["observed"] == drawn[ev["id"]] for ev in by_doc.values())

    client = LLMClient(mock=oracle_mock(text), log_path=str(tmp_path / "log.csv"))
    res = pipeline.run(client, text, qc=True, qc_rounds=1, log=lambda *_: None,
                       seed_topic=MOCK_TOPIC)
    assert res["semantics"] == "factors" and res["qc"]["final"]["issues"] == 0
    assert not leaks_ground_truth(json.loads(res["document"]))
    assert "ground_truth" not in json.dumps(res["gold"]) + res["document"]
    with open(tmp_path / "log.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and not any("ground_truth" in (r.get("system", "") + r.get("user", ""))
                            for r in rows)
    assert not any("observed" in r.get("user", "").lower() for r in rows
                   if r.get("kind") in ("evidence", "qc_evidence"))


@needs_pf
def test_generated_reports_are_all_positive_unless_drawn(tmp_path):
    """pf draws each report from the sampled world by default; the tool sets
    `evidence_observed` so every report is positive — the reveal game's
    rule — unless asked for the drawn outcomes."""
    from probability_flow import CausalGraph
    from probability_flow.evidence import Evidence
    spec = generate_cg.make_spec("small")
    (q,) = generate_cg.generate_documents([3], spec, tmp_path / "b", log=lambda *_: None,
                                          observations="drawn")
    obs = [v.observed for v in CausalGraph.from_json(q.read_text()).variables
           if isinstance(v, Evidence)]
    assert obs and all(o is not None for o in obs)
    with pytest.raises(ValueError, match="observations"):
        generate_cg.generate_documents([3], spec, tmp_path / "c", observations="maybe")


@needs_pf
def test_generator_gates_are_pure_closed_components(tmp_path):
    """The 2026-10-07 ruling is pf's generator's own rule since 2026-10-08:
    a gate source carries no weight into the gated target, its only edge
    out is the one onto that target, and its component (cluster tag
    "<cluster>.<i>") meets the rest of the graph nowhere else. Definitional
    nodes appear with constitutive edges and logical rules, and the adapter,
    the claim order and oracle pipeline take all of it."""
    from nl_wrapper import causal_graph as cg
    from nl_wrapper.stage1 import structure
    found = None
    for seed in range(30):
        paths = generate_cg.generate_documents(
            [seed], generate_cg.make_spec("medium", {"gate_prob": 0.7,
                                                      "definitional_prob": 0.6}),
            tmp_path / str(seed), log=lambda *_: None)
        if not paths:
            continue
        doc = json.loads(paths[0].read_text())
        gates = [(c["variable"], g["source"], g["modulates"])
                 for c in doc["cpds"] for g in c["cpd"].get("gates", [])]
        defs = [c for c in doc["cpds"] if c["cpd"]["type"] == "logical"]
        if gates and defs:
            found = (paths[0], doc, gates, defs)
            break
    assert found, "no seed produced both a gate and a definition"
    path, doc, gates, defs = found
    # the pf rule itself is pf's to test; here the adapter, claim order and
    # oracle pipeline must take a pure gate and a definition
    assert all(c["cpd"]["operator"] in ("and", "or") for c in defs)
    L = cg.load(path.read_text())
    assert all(e.factors is None for e in L.edges if e.is_gate_edge)
    leg = cg.skeleton(L)
    ops = {x["operator"] for x in leg["conjunctions"]}
    assert ops <= {"and", "or"}
    assert sorted(structure.claim_order(leg)) == sorted(L.nodes)
    client = LLMClient(mock=oracle_mock(path.read_text()))
    res = pipeline.run(client, path.read_text(), qc=True, qc_rounds=1, log=lambda *_: None,
                       seed_topic=MOCK_TOPIC)
    assert res["qc"]["final"]["issues"] == 0


# ── from test_viewer.py ─────────────────────────────────────────────────────────
# The interactive viewer, read straight off the decorated document: text from
# its names, descriptions and `metadata.decorations`, numbers from pf through
# the adapter. Needs the probability-flow 1.x package (skips otherwise).

SHOWCASE_view = (Path(__file__).resolve().parent.parent / "examples"
                 / "showcase-20.causal-graph.json")


@pytest.fixture(scope="module")
def decorated():
    """(input graph ids, decorated document text) from a mock run."""
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None, seed_topic=MOCK_TOPIC)
    return ids(g), res["document"]


def _data(page):
    return json.loads(page.split("const DATA = ", 1)[1].split(";</script>", 1)[0])


def _counts(doc):
    """(claims, causal edges, gates, constitutive links, evidence nodes)."""
    v = doc["variables"]
    evidence = [x for x in v if "evidence_for" in x]
    gates = [(c["variable"], gt["source"]) for c in doc["cpds"]
             for gt in c["cpd"].get("gates", [])]
    gate_edges = {(s, t) for t, s in gates}
    ev_ids = {x["id"] for x in evidence}
    causal = [e for e in doc["edges"] if e.get("kind") != "constitutive"
              and e["target"] not in ev_ids and (e["source"], e["target"]) not in gate_edges]
    conj = [e for e in doc["edges"] if e.get("kind") == "constitutive"]
    return len(v) - len(evidence), len(causal), len(gates), len(conj), len(evidence)


@needs_pf
def test_panel_text_comes_from_the_document(decorated, tmp_path):
    i, text = decorated
    doc = json.loads(text)
    data = viewer.prepare(text)
    assert not data["skeleton_only"]
    V = {v["id"]: v for v in doc["variables"]}
    E = {(e["source"], e["target"]): e for e in doc["edges"]}
    dec = lambda x: x["metadata"]["decorations"]                       # noqa: E731
    for nid, n in data["nodes"].items():                             # claims
        v = V[nid]
        assert n["proposition"] == v["name"] and n["description"] == v["description"]
        assert n["decorations"] == dec(v)               # numeric / template / fuzzy
        assert (n["template"], n["blurb"], n["numeric"]) == (
            dec(v)["template"], dec(v)["fuzzy"], dec(v)["numeric"])
    for e in data["edges"].values():                                 # causal
        de = E[(e["source"], e["target"])]
        assert e["relation"] == dec(de)["fuzzy"] and e["description"] == de["description"]
        assert e["decorations"] == dec(de)
        assert e["template"] == dec(de)["template"] and e["up"] > 1 > e["down"]
    (key, gate), = data["gates"].items()                             # gate: its own edge
    de = E[(i["G"], i["H"])]
    assert key == f"{i['G']}|{i['A']}->{i['H']}" and gate["effect"] == "removed"
    assert gate["reason"] == dec(de)["fuzzy"] and gate["template"] == dec(de)["template"]
    assert gate["decorations"] == dec(de)
    assert data["edges"][gate["edge"]]["gate"] == key
    assert data["nodes"][i["G"]]["gates"] == [key] and data["nodes"][i["A"]]["gated"] == [key]
    for c in data["conj"].values():                                  # constitutive
        de = E[(c["source"], c["target"])]
        assert c["operator"] == "and" and c["reason"] == dec(de)["fuzzy"]
    assert sorted(data["nodes"][i["B"]]["constituents"]) == sorted([i["C"], i["D"]])
    for evid, ev in data["evidence"].items():                        # evidence
        de = E[(ev["claim"], evid)]
        assert ev["observation"] == V[evid]["name"]                  # the VE node's name
        assert ev["reason"] == dec(de)["fuzzy"] and ev["numeric"] == dec(de)["numeric"]
        assert ev["decorations"] == dec(de)
        assert ev["lr_plus"] == pytest.approx(3.0) and ev["observed"] is True
        assert data["nodes"][ev["claim"]]["evidence"] == evid
    assert len(data["evidence"]) == len(data["nodes"]) - 1           # H carries none
    # beliefs follow the document's observations: every report on file is
    # observed positive, so the two belief sets differ
    page = _data(viewer.write_viewer(text, tmp_path / "v.html").read_text())
    hyp = i["H"]
    assert page["hypothesis"] == hyp
    assert 0 < page["beliefs"][hyp] < 1 and 0 < page["beliefs_none"][hyp] < 1
    assert page["beliefs"] != page["beliefs_none"]


@needs_pf
def test_both_pictures_have_a_hit_area_per_item(decorated, tmp_path):
    """Both pictures — the layered one and pf's matplotlib tree (the default
    left panel) — carry one hit area per item, on the viewer's ids."""
    pictures = [("layered", 'class="wrap "')]
    if importlib.util.find_spec("matplotlib"):
        pictures.append((None, 'class="wrap mpl"'))
    wrong = _failing_rows(pictures, lambda row: _hit_areas(decorated, tmp_path, *row))
    assert not wrong, wrong


def _hit_areas(decorated, tmp_path, layout, wrap):
    i, text = decorated
    n_claims, n_causal, n_gates, n_conj, n_ev = _counts(json.loads(text))
    kw = {"layout_name": layout} if layout else {}
    page = viewer.write_viewer(text, tmp_path / "v.html", **kw).read_text()
    assert wrap in page
    assert page.count('id="hit:node:') == n_claims
    assert page.count('id="hit:edge:') == n_causal
    assert page.count('id="hit:gate:') == n_gates
    assert page.count('id="hit:conj:') == n_conj
    assert page.count('id="hit:ev:') == n_ev
    assert f'id="hit:node:{i["H"]}"' in page and f'id="hit:gate:{i["G"]}|' in page
    if layout == "layered":
        assert page.count('id="badge:hit:edge:') == n_causal
        assert "const DATA" in page and "<script" in page


@needs_pf
def test_layout_is_layered_causes_above_effects(decorated):
    i, text = decorated
    data = viewer.prepare(text)
    pos, w, h = viewer.layout(data)
    y = {k: pos[i[k]][1] for k in ("A", "B", "H", "E", "C")}
    assert y["A"] < y["H"] < y["E"]               # cause, hypothesis, effect
    assert y["C"] < y["B"] < y["H"]               # part above its definitional whole
    evid = data["nodes"][i["A"]]["evidence"]
    assert pos[evid][0] > pos[i["A"]][0]          # evidence beside its claim
    assert w > 0 and h > 0


@needs_pf
def test_viewer_inputs(decorated, tmp_path):
    """A folder is read through its decorated document — the current name,
    or the one earlier runs used; unknown layouts and non-causal-graph
    inputs are refused."""
    _, text = decorated
    for name in ("decorated-causal-graph.json", "decorated.causal-graph.json"):
        folder = tmp_path / name.split(".")[0].replace("-", "_")
        folder.mkdir()
        (folder / name).write_text(text)
        page = viewer.write_viewer(folder, folder / "viewer.html",
                                      layout_name="layered").read_text()
        assert not _data(page)["skeleton_only"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        viewer.write_viewer(empty, tmp_path / "x.html")
    with pytest.raises(ValueError, match="radial"):
        viewer.write_viewer(text, tmp_path / "x.html", layout_name="radial")
    with pytest.raises(ValueError, match="layout"):
        viewer.write_viewer(text, tmp_path / "x.html", layout_name="spiral")
    with pytest.raises(ValueError, match="causal-graph"):
        viewer.write_viewer({"nodes": [], "edges": []}, tmp_path / "x.html")


@needs_pf
def test_undecorated_document_renders_as_skeleton(tmp_path):
    out = viewer.write_viewer(str(SHOWCASE_view), tmp_path / "s.html")   # dispatches by `format`
    page = out.read_text()
    assert "SKELETON" in page and page.count('id="hit:node:') == 20
    assert page.count('id="hit:ev:') == 19 and page.count('id="hit:gate:') == 3   # H: none
    assert page.count('id="hit:conj:') == 4
    data = _data(page)
    assert data["skeleton_only"]
    assert data["nodes"]["H"]["proposition"].startswith("H —")        # placeholder name
    assert data["nodes"]["H"]["blurb"] is None
    assert 0 < data["beliefs_none"]["H"] < 1                            # pf posteriors
    # decorations computed from the numbers; no fuzzy text yet
    d = data["edges"]["e1"]["decorations"]
    assert data["edges"]["e1"]["template"] == d["template"]
    assert d["template"].startswith("Taking") and "multiplied by" in d["numeric"]
    assert d["fuzzy"] is None


@needs_pf
def test_every_panel_is_rebuilt_on_each_render():
    """Regression (2026-10-14): the evidence, gate and constituent panels
    built their views once at selection, so the Decorations field buttons
    (Numeric / Template / Fuzzy) re-rendered stale content. Every show*
    function must hand render() views built at render time."""
    js = viewer.JS
    assert "views, ''" not in js                  # a views object built once
    for item in ("g", "v", "c"):                  # gate, evidence, constituent
        assert f"views(), '', {item})" in js
    assert "nodeViews(nid), nodeConnections(nid)" in js
    assert "edgeViews(eid), edgeConnections(eid)" in js


@needs_pf
def test_unresolved_issues_show_in_the_viewer(decorated, tmp_path):
    """An item's metadata.unresolved reaches the panel data, the picker is
    flagged and the header counts flagged items; clean items carry an empty
    list."""
    i, text = decorated
    doc = json.loads(text)
    claim = next(v for v in doc["variables"] if v["id"] == i["A"])
    claim["metadata"]["unresolved"] = ["credence_gate (magnitude): reads as likely"]
    edge = next(e for e in doc["edges"] if (e["source"], e["target"]) == (i["B"], i["H"]))
    edge["metadata"]["unresolved"] = ["edge_gate (magnitude): far", "inference_language: x"]
    page = viewer.write_viewer(doc, tmp_path / "u.html", layout_name="layered").read_text()
    data = _data(page)
    assert data["nodes"][i["A"]]["unresolved"] == ["credence_gate (magnitude): reads as likely"]
    eid = next(k for k, e in data["edges"].items()
               if (e["source"], e["target"]) == (i["B"], i["H"]))
    assert len(data["edges"][eid]["unresolved"]) == 2
    assert data["nodes"][i["H"]]["unresolved"] == []
    assert "⚠ 2 item(s) with unresolved QC issues" in page
    assert "function unresolvedBox(x)" in viewer.JS


def _qc_report(i):
    """A QC report's `final` section: one record of each status and shape."""
    A, B, C, H = i["A"], i["B"], i["C"], i["H"]
    return {"final": {
        "duplicate": [],
        "stale_blurb_frames": [{"check": "stale_blurb_frames", "kind": "stale_frame",
                                "node": A, "note": "quotes an outdated version of its claim"}],
        "entity_names": [],
        "cluster_gate": {
            "remaining": [{"check": "cluster_gate", "nodes": [A, C], "texts": {A: "a", C: "c"},
                           "carrier": "one shared yard", "note": "both rest on the yard",
                           "confirmed": True, "strands": [A, C]}],
            "advisory": [{"check": "cluster_gate", "nodes": [B, C], "advisory": True,
                          "note": "the screen's flag was NOT confirmed — advisory only",
                          "screen_carrier": "one owner's discretion"}],
            "gate_errors": []},
        "isolation_gate": {"remaining": [], "gate_errors": [], "advisory": [
            {"check": "isolation_gate", "node": B, "confirmed": True, "advisory": True,
             "measure_only": True, "links": [{"other": C, "carrier": "w", "carrier_in": C}],
             "note": f"{B} informs {C}"}]},
        "link_consistency_gate": {"remaining": [
            {"check": "link_consistency_gate", "target": H, "confirmed": True,
             "conflicts": [{"pair": [A, B], "fact": "f", "note": "n"}],
             "note": "opposite views"}], "advisory": [], "gate_errors": []},
        "credence_gate": {"remaining": [], "advisory": [], "gate_errors": []},
        "coverage": {"cluster_gate": {"items": 3, "unjudged_final": [f"{A}->{C}", f"{B}->{H}"]}},
        "issues": 3}}


@needs_pf
def test_issue_list_groups_every_record_by_kind(decorated, tmp_path):
    """The QC report's final records reach the viewer grouped by kind, each
    with its status and every item it names — a cluster finding links BOTH
    claims, an outcome's record the links into it; an unconfirmed screen
    flag leads with what the screen suspected; an unchecked item a failing
    card already shows is not listed twice; warning-only checks are not
    listed as clean."""
    i, text = decorated
    data = viewer.prepare(text)
    iss = viewer.issues(_qc_report(i), data)
    kinds = {k["key"]: k for k in iss["kinds"]}
    assert iss["counts"] == {"unresolved": 3, "measured": 1, "unconfirmed": 1, "error": 0}
    A, B, C, H = i["A"], i["B"], i["C"], i["H"]
    un, adv = kinds["cluster_gate"]["items"]
    assert un["status"] == "unresolved" and [r[0] for r in un["refs"]] == [f"node:{A}", f"node:{C}"]
    assert un["head"] == "Both rest on the yard"                 # capitalised
    assert kinds["cluster_gate"]["title"] == "Cross-strand coupling"
    assert "2 of 3" in iss["rule"]
    assert ["carrier", "One shared yard"] in un["rows"]
    assert not any(r[0] in ("nodes", "strands") for r in un["rows"])      # shown as links
    assert adv["status"] == "unconfirmed" and "one owner's discretion" in adv["head"]
    assert ["verdict", "The screen's flag was NOT confirmed — advisory only"] in adv["rows"]
    assert adv["head"].startswith("Suspected")
    iso_head = viewer.issues(_qc_report(i), data)["kinds"]
    assert next(k for k in iso_head if k["key"] == "isolation_gate")["items"][0]["head"] \
        == f"{B} informs {C}"                                    # an id keeps its case
    # the unchecked pair the failing card covers is dropped; the other stays
    assert [u["key"] for u in kinds["cluster_gate"]["unjudged"]] == [f"{B}->{H}"]
    iso, = kinds["isolation_gate"]["items"]
    assert iso["status"] == "measured" and {r[0] for r in iso["refs"]} == {f"node:{B}", f"node:{C}"}
    lc, = kinds["link_consistency_gate"]["items"]
    refs = [r[0] for r in lc["refs"]]
    assert all(f"edge:{e}" in refs for e, x in data["edges"].items()
               if x["target"] == H and x["source"] in (A, B))
    stale, = kinds["stale_blurb_frames"]["items"]
    assert stale["refs"] == [[f"node:{A}", A]] and "outdated" in stale["head"]
    assert "entity_names" not in kinds                  # warns only: never "clean"
    assert kinds["credence_gate"]["items"] == [] and kinds["duplicate"]["items"] == []
    assert kinds["cluster_gate"]["desc"] and kinds["isolation_gate"]["never_repaired"]
    assert viewer.issues(None, data) is None


@needs_pf
def test_viewer_reads_the_report_beside_the_document(decorated, tmp_path):
    """An output folder's qc_report.json becomes the Issues list and its
    header button; without one the page keeps the per-item marks only."""
    i, text = decorated
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "decorated-causal-graph.json").write_text(text)
    page = viewer.write_viewer(folder, folder / "v.html", layout_name="layered").read_text()
    assert _data(page)["issues"] is None and 'id="issuesbtn"' not in page
    (folder / "qc_report.json").write_text(json.dumps(_qc_report(i)))
    page = viewer.write_viewer(folder, folder / "v.html", layout_name="layered").read_text()
    assert _data(page)["issues"]["counts"]["unresolved"] == 3
    assert "QC issues: 3 unresolved · 2 notes" in page
    # an explicit report wins, as a dict or a path
    page = viewer.write_viewer(text, tmp_path / "w.html", layout_name="layered",
                                  qc_report=folder / "qc_report.json").read_text()
    assert _data(page)["issues"]["counts"]["measured"] == 1


@needs_pf
def test_the_viewer_command_line(decorated, tmp_path, capsys):
    """`python -m nl_wrapper.viewer` (the one viewer CLI since the
    tools/graph_viewer.py wrapper went, 2026-11-06): a run folder in, its
    viewer.html out, the path printed."""
    _i, text = decorated
    folder = tmp_path / "out"
    folder.mkdir()
    (folder / "decorated-causal-graph.json").write_text(text)
    viewer.main([str(folder), "--layout", "layered", "--title", "t"])
    assert (folder / "viewer.html").exists()
    assert capsys.readouterr().out.strip() == str(folder / "viewer.html")


@needs_pf
def test_every_generator_knob_is_accounted_for():
    """Each of pf's GraphSpec knobs is set by our POLICY or a preset, or is
    named in PF_DEFAULTS as left to pf on purpose — a knob pf adds fails
    here instead of being left to chance (user, 2026-11-04). The policy:
    no noisy families, leak-free logical definitions, mixed gates."""
    import dataclasses

    from probability_flow.generation import GraphSpec
    ours = set(generate_cg.POLICY) | {k for p in generate_cg.PRESETS.values() for k in p}
    knobs = {f.name for f in dataclasses.fields(GraphSpec)}
    assert knobs <= ours | set(generate_cg.PF_DEFAULTS), knobs - ours - set(generate_cg.PF_DEFAULTS)
    assert not (set(generate_cg.PF_DEFAULTS) & ours)
    spec = generate_cg.make_spec("large")
    assert spec.definitional_leak_range == (0.0, 0.0)
    assert spec.p_pure < 1 and spec.slab_fraction_range[0] < 0 < 1 < spec.slab_fraction_range[1]
    assert spec.conjunction_prob == spec.disjunction_prob == 0
    from probability_flow import logical
    assert generate_cg.make_spec("small", {"definition_cpds": ["and"]}).definition_cpds == (
        logical.And,)


