"""pf's generator feeding the causal-graph mode (tools/generate_cg.py): a
generated document loads, chunks and decorates end to end under the oracle,
the ground truth it carries never reaches a prompt or the sidecar, and the
written document carries it through untouched. Needs probability-flow 1.3."""
import csv
import json
import sys
from pathlib import Path

import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("needs probability-flow 1.x", allow_module_level=True)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import generate_cg  # noqa: E402

from nl_wrapper import causal_graph as cg  # noqa: E402
from nl_wrapper import pipeline  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402


def test_spec_and_seed_parsing():
    assert generate_cg.parse_seeds("7") == [7]
    assert generate_cg.parse_seeds("1-3,9") == [1, 2, 3, 9]
    spec = generate_cg.make_spec("medium", {"gate_prob": 0.9, "weight_bits_range": [1, 2]})
    assert spec.gate_prob == 0.9 and spec.weight_bits_range == (1, 2)
    assert len(spec.structures) == 3 and spec.structures[1].n == 2


def test_generated_document_loads_and_hides_the_world(tmp_path):
    from probability_flow.generate import leaks_ground_truth
    (path,) = generate_cg.generate_documents(
        [7], generate_cg.make_spec("medium"), tmp_path, log=lambda *_: None)
    doc = json.loads(path.read_text())
    assert doc["version"].startswith("1.3") and doc["metadata"]["seed"] == 7
    assert leaks_ground_truth(doc)                      # pf stores the world…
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
    leg = cg.legacy_skeleton(L)
    assert all("observed" not in ev for ev in leg["evidence"].values())


def test_generated_document_decorates_end_to_end(tmp_path):
    (path,) = generate_cg.generate_documents(
        [11], generate_cg.make_spec("medium", {"gate_prob": 0.8}), tmp_path,
        log=lambda *_: None)
    doc = path.read_text()
    client = LLMClient(mock=pipeline.oracle_mock(doc), log_path=str(tmp_path / "log.csv"))
    res = pipeline.run(client, doc, qc=True, qc_rounds=1, log=lambda *_: None)
    assert res["semantics"] == "factors" and res["qc"]["final"]["issues"] == 0
    g2 = pf.CausalGraph.from_json(res["document"])
    truth = {v["id"]: v["metadata"]["ground_truth"] for v in json.loads(doc)["variables"]
             if "ground_truth" in (v.get("metadata") or {})}
    assert truth and all(g2[k].metadata["ground_truth"] == t for k, t in truth.items())
    # no prompt and no sidecar field carries the world
    text = json.dumps(res["decorations"])
    assert "ground_truth" not in text
    with open(tmp_path / "log.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and not any("ground_truth" in (r.get("system", "") + r.get("user", ""))
                            for r in rows)
    assert not any("observed" in r.get("user", "").lower() for r in rows
                   if r.get("kind") in ("evidence", "qc_evidence"))


def test_disjoint_gates_workaround(tmp_path):
    """Ruling 2026-10-07: a gate source carries no evidential edge into the
    gated edge's target, and its sub-graph is disjoint from the rest (the
    0.x undercutter shape). Applied to a generated document and checked
    through pf: still reveal-legal, every gate pure, no gate source with
    another child, no gate ancestor shared with the main graph."""
    from probability_flow.evidence import Evidence
    from probability_flow.generate import check_reveal_legal
    (path,) = generate_cg.generate_documents(
        [11], generate_cg.make_spec("medium", {"gate_prob": 0.8}), tmp_path,
        log=lambda *_: None)
    doc = json.loads(path.read_text())
    before = {(g["source"], c["variable"]) for c in doc["cpds"] for g in c["cpd"].get("gates", [])}
    assert before                                                # the seed has gates
    fixed = generate_cg.disjoint_gates(doc, log=lambda *_: None)
    g = pf.CausalGraph.from_json(json.dumps(fixed))
    check_reveal_legal(g)
    links = [(e.source.id, e.target.id) for e in g.edges() if not isinstance(e.target, Evidence)]
    hyp = g.hypothesis.id
    sources = set()
    for v in g.variables:
        cpd = g._cpd(v) if not isinstance(v, Evidence) else None
        for gt in getattr(cpd, "gates", ()) or ():
            sources.add(gt.source.id)
            assert abs(cpd.weight(gt.source)) < 1e-12           # pure gate
            assert [t for s, t in links if s == gt.source.id] == [v.id]   # no other child
    assert sources
    # the main graph with every gate source cut out never meets a gate's cone
    main_links = [(s, t) for s, t in links if s not in sources and t not in sources]
    claims = [v.id for v in g.variables if not isinstance(v, Evidence)]
    main = generate_cg._undirected_reach(hyp, main_links, [n for n in claims if n not in sources])
    for src in sources:
        cone = generate_cg._upstream(src, [(s, t) for s, t in links]) - {src}
        assert not (cone & main), (src, cone & main)
    # the adapter sees pure gates and the chunker owns every node
    from nl_wrapper import causal_graph as cg
    from nl_wrapper import chunking
    L = cg.load(json.dumps(fixed))
    assert all(e.factors is None for e in L.edges if e.is_gate_edge)
    _, chunks = chunking.chunk_graph(cg.legacy_skeleton(L))
    assert sorted(n for c in chunks for n in c["own"]) == sorted(L.nodes)
    # the hypothesis-as-gate case is refused rather than mangled
    doc7 = json.loads(generate_cg.generate_documents(
        [7], generate_cg.make_spec("medium", {"gate_prob": 0.8}), tmp_path / "b",
        log=lambda *_: None)[0].read_text())
    with pytest.raises(ValueError, match="hypothesis"):
        generate_cg.disjoint_gates(doc7, log=lambda *_: None)
