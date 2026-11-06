"""Reading a probability-flow 1.x causal-graph document (`load`): every
claim, link, gate, definition and report, with the numbers the texts
must land."""
from __future__ import annotations

import json
import os

from .records import (
    META_GROUND_TRUTH,
    META_IMPLICIT_PRIOR,
    Q_DEFAULT,
    Q_GATE_SOURCE,
    SCHEMA_CAUSAL_GRAPH,
    EdgeInfo,
    EvidenceInfo,
    GateInfo,
    Loaded,
    NodeInfo,
    detect_schema,
    factors,
    logit2,
    pf_api,
    reveal_of,
    starting_credence,
)


def q_of(variable, q_default=Q_DEFAULT, *, is_gate_source=False):
    """`q` as pf's reveal module reads it: a gate source is 0; otherwise the
    variable's `metadata.implicit_prior` (validated by pf) or `q_default`
    when the key is absent."""
    if is_gate_source:
        return Q_GATE_SOURCE
    if (variable.metadata or {}).get(META_IMPLICIT_PRIOR) is None:
        return q_default
    return reveal_of().implicit_prior(variable)


def _edge_weight_bits(cpd, parent):
    """The conditional log-odds ratio of `parent`'s edge, in bits (pf 1.3
    stores weights in bits)."""
    return float(cpd.weight(parent))


def _gate_weight_bits(gate):
    return float(gate.weight_when_gated)


def _public_metadata(variable):
    """The variable's metadata minus the sampled world."""
    return {k: v for k, v in (variable.metadata or {}).items()
            if k != META_GROUND_TRUTH}


def _evidence_info(ev, graph):
    cpd = graph._cpd(ev)
    (parent,) = graph._parents(ev)
    rows = tuple(tuple(cpd.distribution((i,))) for i in range(len(parent.states)))
    p_if = p_if_not = None
    if ev.is_binary and parent.is_binary:
        p_if, p_if_not = ev.p_if, ev.p_if_not
    return EvidenceInfo(id=ev.id, label=ev.label, parent=parent.id,
                        states=tuple(ev.states), observed=ev.observed,
                        rows=rows, p_if=p_if, p_if_not=p_if_not,
                        description=ev.description)


def load(source, *, hypothesis=None, q_default=Q_DEFAULT):
    """Read a 1.x document (JSON text, a path, a parsed dict, or a
    `CausalGraph`) into a `Loaded`.

    `hypothesis` overrides / supplies the document's `hypothesis` (a skeleton
    awaiting decoration may have none). Noisy CPDs are refused: they are out
    of scope for this mode."""
    from probability_flow.evidence import Evidence
    graph, version = _read_graph(source)
    hyp = graph.hypothesis.id if graph.hypothesis is not None else None
    if hypothesis is not None:
        if hypothesis not in graph._by_id:
            raise ValueError(f"hypothesis {hypothesis!r} is not a variable here")
        hyp = hypothesis

    nodes, evidence = {}, {}
    for v in graph.variables:
        if isinstance(v, Evidence):
            info = _evidence_info(v, graph)
            if info.parent in evidence:                 # unreachable: pf enforces one
                raise ValueError(f"{info.parent} carries two evidence nodes")
            evidence[info.parent] = info
            continue
        nodes[v.id] = _node_info(graph, v, q_default)
    edges = _edges(graph, nodes)
    _reveal_numbers(graph, nodes)
    for n in nodes.values():
        n.evidence = evidence.get(n.id)

    return Loaded(graph=graph, name=graph.name, hypothesis=hyp, nodes=nodes,
                  edges=edges, evidence=evidence, version=version)


def _read_graph(source):
    """(the pf `CausalGraph`, the document's version) from JSON text, a path,
    a parsed dict or a `CausalGraph`."""
    pf = pf_api()
    if isinstance(source, pf.CausalGraph):
        return source, ""
    if isinstance(source, dict):
        text = json.dumps(source)
    elif isinstance(source, str) and os.path.exists(source):
        with open(source) as fh:
            text = fh.read()
    else:
        text = source
    doc = json.loads(text)
    if detect_schema(doc) != SCHEMA_CAUSAL_GRAPH:
        raise ValueError("not a probability-flow/causal-graph document")
    return pf.CausalGraph.from_json(text), str(doc.get("version", ""))


def _node_info(graph, v, q_default):
    """One claim's record: its kind, parents and children, and what its CPD
    holds (an additive node's baseline and gates, a definition's operator,
    a root's prior). Noisy CPDs are refused."""
    from probability_flow.evidence import Evidence
    from probability_flow.independent import IndependentEvidence
    from probability_flow.logical import Logical
    from probability_flow.noisy import _NoisyCPD
    from probability_flow.variable import Definition
    parents = tuple(p.id for p in graph._parents(v))
    children = tuple(c.id for c in graph._children(v) if not isinstance(c, Evidence))
    cpd = graph._cpd(v) if v in graph and id(v) in graph._cpds else None
    node = NodeInfo(id=v.id, name=v.name, description=v.description,
                    states=tuple(v.states), kind="table",
                    parents=parents, children=children,
                    q=q_of(v, q_default), metadata=_public_metadata(v))
    if isinstance(v, Definition):
        node.kind = "definitional"
    elif not parents:
        node.kind = "root"
    if cpd is None:
        return node
    if isinstance(cpd, _NoisyCPD):
        raise ValueError(f"{v.id}: noisy CPDs are out of scope for this mode")
    if isinstance(cpd, IndependentEvidence):
        node.kind = "additive"
        node.baseline = cpd.baseline
        gates = []
        for g in cpd.gates:
            mod = g.modulates
            gates.append(GateInfo(source=g.source.id, modulates=mod.id,
                                  weight_gated=_gate_weight_bits(g),
                                  factors=factors(_gate_weight_bits(g),
                                                  q_of(mod, q_default))))
        node.gates = tuple(gates)
    elif isinstance(cpd, Logical):
        node.operator = cpd.operator
        node.k = getattr(cpd, "k", None)
        node.leak = cpd.leak
        node.constituents = {p.id: tuple(cpd.satisfying_states(p))
                             for p in cpd.parents}
    elif not parents:                            # zero-parent table: the prior
        dist = cpd.distribution(())
        node.prior = dist[1] if v.is_binary else None
    return node


def _edges(graph, nodes):
    """Every edge, with its factors from the child's CPD."""
    from probability_flow.evidence import Evidence
    from probability_flow.independent import IndependentEvidence
    edges = []
    gate_sources = {}                 # (gate source, child) -> GateInfo
    for n in nodes.values():
        for g in n.gates:
            gate_sources[(g.source, n.id)] = g
    for v in graph.variables:
        if isinstance(v, Evidence):
            continue
        cpd = graph._cpd(v) if id(v) in graph._cpds else None
        gates_by_mod = {g.modulates: g for g in nodes[v.id].gates}
        for p in graph._parents(v):
            kind = graph.edge(p, v).kind
            fac = None
            if kind == "causal" and isinstance(cpd, IndependentEvidence):
                w = _edge_weight_bits(cpd, p)
                is_gate = (p.id, v.id) in gate_sources
                if not (is_gate and w == 0.0):           # a pure gate carries no factor
                    # a gate source's OWN weight is folded at q = 0 (pf reveal):
                    # its up factor is the whole odds ratio, its down factor 1
                    fac = factors(w, Q_GATE_SOURCE if is_gate else nodes[p.id].q)
            edges.append(EdgeInfo(source=p.id, target=v.id, kind=kind, factors=fac,
                                  gate=gates_by_mod.get(p.id),
                                  is_gate_edge=(p.id, v.id) in gate_sources,
                                  description=graph.edge(p, v).description))
    return edges


def _reveal_numbers(graph, nodes):
    """The reveal-game numbers, from pf's own reveal module (one
    implementation, never re-derived here): the starting credence is the
    node's posterior in the graph that reveals it ALONE, with its own
    evidence un-observed — every parent folded at its q, defined for every
    kind of node (see the package docstring); the composite baseline (bits)
    exists for additive nodes only. A root's starting credence is its
    prior."""
    reveal = reveal_of()
    for n in nodes.values():
        v = graph[n.id]
        if id(v) not in graph._cpds:
            continue                                 # a skeleton without CPDs
        n.starting_credence = starting_credence(graph, v)
        n.credence_source = "reveal"
        if n.kind == "additive":
            n.composite_baseline = float(reveal.composite_baseline(v))
        elif n.kind == "root" and n.prior is not None and 0.0 < n.prior < 1.0:
            n.composite_baseline = logit2(n.prior)
