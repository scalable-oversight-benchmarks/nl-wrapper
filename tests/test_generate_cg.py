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
    # the skeleton's `observed` follows the POLICY (the game's rule: every
    # report on file, observed True), never the document's drawn outcome
    assert all(ev["observed"] is True for ev in leg["evidence"].values())
    # the tool pins every report positive (pf would have drawn both outcomes
    # from the world; `observations="drawn"` keeps those — see the test below)
    drawn = {v["id"]: v["observed"] for v in doc["variables"] if "evidence_for" in v}
    assert drawn and all(o is True for o in drawn.values())
    by_doc = cg.legacy_skeleton(L, evidence_observed="document")["evidence"]
    assert all(ev["observed"] == drawn[ev["id"]] for ev in by_doc.values())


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


def test_generator_gates_are_pure_closed_components(tmp_path):
    """The 2026-10-07 ruling is pf's generator's own rule since 2026-10-08:
    a gate source carries no weight into the gated target, its only edge
    out is the one onto that target, and its component (cluster tag
    "<cluster>.<i>") meets the rest of the graph nowhere else. Definitional
    nodes appear with constitutive edges and logical rules, and the adapter,
    chunker and oracle pipeline take all of it."""
    from probability_flow.evidence import Evidence

    from nl_wrapper import causal_graph as cg
    from nl_wrapper import chunking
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
    g = pf.CausalGraph.from_json(path.read_text())
    cluster = {v["id"]: (v.get("metadata") or {}).get("cluster") for v in doc["variables"]}
    links = [(e.source.id, e.target.id) for e in g.edges() if not isinstance(e.target, Evidence)]
    for target, src, _mod in gates:
        assert abs(g._cpd(g[target]).weight(g[src])) < 1e-12          # pure gate
        assert [t for s, t in links if s == src] == [target]            # one edge out
        assert "." in cluster[src] and cluster[src].rsplit(".", 1)[0] == cluster[target]
        # the component is closed: every other edge touching it stays inside
        comp = {n for n, c in cluster.items() if c == cluster[src]}
        for s, t in links:
            if (s in comp) != (t in comp):
                assert (s, t) == (src, target), (s, t)
    assert all(c["cpd"]["operator"] in ("and", "or", "at_least", "exactly", "at_most")
               for c in defs)
    L = cg.load(path.read_text())
    assert all(e.factors is None for e in L.edges if e.is_gate_edge)
    leg = cg.legacy_skeleton(L)
    ops = {x["operator"] for x in leg["conjunctions"]}
    assert ops <= {"and", "or", "at_least", "exactly", "at_most"}
    _, chunks = chunking.chunk_graph(leg)
    assert sorted(n for c in chunks for n in c["own"]) == sorted(L.nodes)
    client = LLMClient(mock=pipeline.oracle_mock(path.read_text()))
    res = pipeline.run(client, path.read_text(), qc=True, qc_rounds=1, log=lambda *_: None)
    assert res["qc"]["final"]["issues"] == 0


def test_generated_reports_are_all_positive_by_default(tmp_path):
    """pf draws each report from the sampled world (no knob); the tool pins
    every report positive — the reveal game's rule — unless asked for the
    drawn outcomes."""
    from probability_flow import CausalGraph
    from probability_flow.evidence import Evidence
    spec = generate_cg.make_spec("small")
    (p,) = generate_cg.generate_documents([3], spec, tmp_path / "a", log=lambda *_: None)
    g = CausalGraph.from_json(p.read_text())
    obs = [v.observed for v in g.variables if isinstance(v, Evidence)]
    assert obs and all(o is True for o in obs)
    (q,) = generate_cg.generate_documents([3], spec, tmp_path / "b", log=lambda *_: None,
                                          observations="drawn")
    g2 = CausalGraph.from_json(q.read_text())
    obs2 = [v.observed for v in g2.variables if isinstance(v, Evidence)]
    assert len(obs2) == len(obs) and all(o is not None for o in obs2)
    with pytest.raises(ValueError, match="observations"):
        generate_cg.generate_documents([3], spec, tmp_path / "c", observations="maybe")
