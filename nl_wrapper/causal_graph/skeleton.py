"""The prompt-facing skeleton the stages read (`skeleton`), and the
coercion of a ready skeleton dict (`coerce_skeleton`)."""
from __future__ import annotations

import json

from .records import META_CLUSTER, SCHEMA_CAUSAL_GRAPH

EVIDENCE_OBSERVED_POLICIES = ("true", "document", "none")


#: the policy decoration writes under: the game's rule — every report on
#: file and observed positive ("document" / "none" only read a finished
#: document back; the other policies are not pipeline options: Q19)
EVIDENCE_OBSERVED = "true"


def _observed_by_policy(ev, policy):
    if policy == "true":
        return True
    if policy == "document":
        if ev.observed is None:
            return None
        return bool(ev.observed) if len(ev.states) == 2 else None
    if policy == "none":
        return None
    raise ValueError(f"evidence_observed must be one of {EVIDENCE_OBSERVED_POLICIES}: "
                     f"{policy!r}")


def skeleton(loaded, evidence_observed="true"):
    """The SKELETON of a loaded document: the plain dict every stage after
    the adapter (structure, topic planning, annotation, the gates, the
    renderers) consumes. Nothing in it names a reveal number or the
    sampled world.

    - nodes: `id`, `name` (pf's variable name), `credence` = the STARTING
      CREDENCE the blurb stage lands (0.5 when the document provides none
      for a definitional node), `kind`
      (root / additive / definitional), `operator`, `desc`, pf's `cluster`
      tag when present; the hypothesis node is stamped `hypothesis: true`
      (pf_core.hypothesis_id). An axiom is a root at credence 1
      (pf_core.is_axiom).
    - causal edges: `id`, `source`, `target`, `up` / `down` — the two
      q-corrected odds factors the text carries.
    - gates: the gate node becomes the modulated edge's `gate_id` (the
      reveal rule — a gate only after the edge it gates — rides with it); a pure gate's
      own edge is NOT a skeleton edge (its text is generated at the gate
      node from the graph-level `gates` list); a gate that also carries a
      factor of its own keeps its edge as well.
    - constitutive edges become a `conjunctions` group per whole
      ({target, sources, operator, leak}) with no skeleton edge; the
      per-part text is generated from the group.
    - evidence nodes are not skeleton nodes; they ride on `evidence`.
    `schema` and `hypothesis` are stamped for dispatch."""
    gates = _skeleton_gates(loaded)
    edges, conj = _skeleton_edges(loaded)
    for g in gates:
        g["effect"] = next((e["gate"]["effect"] for e in edges
                            if e.get("gate") and e["gate"]["node"] == g["node"]
                            and e["source"] == g["source"]
                            and e["target"] == g["target"]), None)
    out = {"schema": SCHEMA_CAUSAL_GRAPH,
           "nodes": _skeleton_nodes(loaded), "edges": edges, "gates": gates,
           "evidence": _skeleton_evidence(loaded, evidence_observed)}
    if conj:
        out["conjunctions"] = list(conj.values())
    if loaded.hypothesis is not None:
        out["hypothesis"] = loaded.hypothesis
    return out


def _skeleton_nodes(loaded):
    nodes = []
    for n in loaded.nodes.values():
        rec = {"id": n.id, "name": n.name,
               "credence": round(n.starting_credence, 4)
               if n.starting_credence is not None else 0.5,
               "desc": n.description or "", "kind": n.kind,
               "operator": n.operator}
        if n.id == loaded.hypothesis:
            rec["hypothesis"] = True
        tag = (n.metadata or {}).get(META_CLUSTER)
        if tag is not None and tag != "":
            rec["cluster"] = str(tag)        # strand identity (structure.cluster_strands)
        nodes.append(rec)
    return nodes


def _skeleton_gates(loaded):
    return [{"node": g.source, "source": g.modulates, "target": n.id,
             "up": round(g.factors.up, 4),
             "down": round(g.factors.down, 4),
             "weight_gated": g.weight_gated}
            for n in loaded.nodes.values() for g in n.gates]


def _skeleton_edges(loaded):
    """(the causal edges, {whole: its conjunction group})."""
    edges, i = [], 0
    conj = {}
    for e in loaded.edges:
        if e.kind == "constitutive":
            tgt = loaded.node(e.target)
            grp = conj.setdefault(e.target, {
                "target": e.target, "sources": [],
                "leak": tgt.leak, "operator": tgt.operator, "k": tgt.k,
                "when": {}})
            grp["sources"].append(e.source)
            grp["when"][e.source] = list(tgt.constituents.get(e.source, (True,)))
            continue
        if e.is_gate_edge and e.factors is None:
            continue                     # a pure gate rides on the edge it gates
        if e.factors is None:
            raise ValueError(
                f"causal edge {e.source} -> {e.target} has no odds factors: "
                f"{e.target} has a non-additive (table) CPD over its parents, "
                f"which this adapter cannot express (pf's generator never "
                f"writes one)")
        i += 1
        rec = {"id": f"e{i}", "source": e.source, "target": e.target,
               "up": round(e.factors.up, 4), "down": round(e.factors.down, 4)}
        if e.gate is not None:
            rec["gate_id"] = e.gate.source
            rec["gate"] = {"node": e.gate.source,
                           "up": round(e.gate.factors.up, 4),
                           "down": round(e.gate.factors.down, 4),
                           "effect": e.gate.classify(e.factors.weight)}
        edges.append(rec)
    return edges, conj


def _skeleton_evidence(loaded, evidence_observed):
    """`observed` and `factor` follow the POLICY, not the document's drawn
    outcome: "true" (the game's rule — a claim's virtual evidence is
    observed positive on its reveal; the default), or "document" (the
    recorded outcome, for a future game that reveals negative reports), or
    "none" (outcome unknown: the text covers both outcomes). The
    ground-truth world never reaches a prompt by default; the viewers read
    observations from the document itself."""
    return {pid: {"id": ev.id, "label": ev.label,
                  "p_if": ev.p_if, "p_if_not": ev.p_if_not,
                  "lr_plus": ev.lr_plus,
                  "observed": _observed_by_policy(ev, evidence_observed),
                  "factor": ev.factor(_observed_by_policy(ev, evidence_observed)),
                  "states": list(ev.states),
                  "rows": [list(r) for r in ev.rows]}
            for pid, ev in loaded.evidence.items()}


def coerce_skeleton(graph):
    """A complete causal-graph SKELETON dict (the shape `skeleton`
    produces) from a hand-built one: the `schema` stamp, the graph-level
    `hypothesis` (from the node stamped `hypothesis: true`), node defaults
    (`kind`, `operator`, `credence` 0.5), the two factors for an edge
    written with a single odds ratio `lr` (q = 1/2: up = sqrt(lr), down =
    1/sqrt(lr); the `lr` itself is dropped), and for every `gate_id` the
    edge's `gate` record and the graph-level `gates` entry (a hard
    "removed" gate unless given). Used by the pipeline's entry points for
    hand-built graphs (tests, tooling); a probability-flow document never
    comes through here. Returns a NEW dict; raises for anything that is
    not a nodes + edges graph."""
    import math
    if not (isinstance(graph, dict) and "nodes" in graph and "edges" in graph):
        raise ValueError("expected a probability-flow causal-graph document "
                         "or a causal-graph skeleton dict (nodes + edges)")
    g = json.loads(json.dumps(graph))
    g["schema"] = SCHEMA_CAUSAL_GRAPH
    if not g.get("hypothesis"):
        g["hypothesis"] = next((n["id"] for n in g["nodes"]
                                if n.get("hypothesis")), None)
    incoming = set()
    for e in g["edges"]:
        incoming.add(e["target"])
    for c in g.get("conjunctions") or []:
        incoming.add(c["target"])
    for n in g["nodes"]:
        n.pop("hypothesis", None)
        if n["id"] == g["hypothesis"]:
            n["hypothesis"] = True
        n.setdefault("kind", "additive" if n["id"] in incoming else "root")
        n.setdefault("operator", None)
        n["credence"] = float(n.get("credence", 0.5))
    gates = list(g.get("gates") or [])
    seen = {(x["node"], x["source"], x["target"]) for x in gates}
    for e in g["edges"]:
        if e.get("up") is None or e.get("down") is None:
            lr = e.get("lr")
            lr = 16.0 if lr is None else float(lr)
            e["up"], e["down"] = round(math.sqrt(lr), 4), round(1 / math.sqrt(lr), 4)
        e.pop("lr", None)
        gate_node = e.get("gate_id")
        if gate_node:
            e["gate_id"] = gate_node
            e.setdefault("gate", {"node": gate_node, "up": 1.0, "down": 1.0,
                                  "effect": "removed"})
            if (gate_node, e["source"], e["target"]) not in seen:
                gates.append({"node": gate_node, "source": e["source"],
                              "target": e["target"], "up": 1.0, "down": 1.0,
                              "weight_gated": 0.0, "effect": "removed"})
                seen.add((gate_node, e["source"], e["target"]))
    g["gates"] = gates
    g.setdefault("conjunctions", [])
    for c in g["conjunctions"]:
        c.setdefault("operator", "and")
        c.setdefault("leak", 0.0)
    g.setdefault("evidence", {})
    return g
