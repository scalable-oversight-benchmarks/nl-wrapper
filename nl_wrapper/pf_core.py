"""
Adapter between the decoration pipeline and the `probability-flow` package.

probability-flow (>=0.3) is the source of truth for all Bayesian-network
semantics — generation, inference, and the ASPIC+ type conventions.  This
module is the *single* place the rest of the pipeline touches the package;
everything else imports its inference / type / d-separation helpers from
here.

What comes from the package vs. what is plain graph code
-------------------------------------------------------
  * run_inference  -> probability-flow.  Posteriors are the package's
    solver (LoopySolver on a polytree, ExactSolver otherwise), exactly the
    ground truth the package itself reports.
  * assign_types   -> the package's role conventions for TYPELESS graphs
                      (the synthetic example builders in tools/; native
                      ingestion trusts the generator's types — see generate.py /
    handle.py): a node is a conclusion iff it has an incoming support or
    strict edge, otherwise a premise (axiomatic when its prior is 1);
    an LR<1 edge is an undermine into a premise and a rebut into a
    conclusion; strict is its own edge kind.  Strict edges carry lr=None
    everywhere, matching the package's native convention — there is no
    numeric sentinel (assign_types normalizes any legacy file that still
    carries one).
  * d_separated_branch_groups / collect_branch_nids -> generic DAG
    algorithms over the *argument* graph.  These are not BN math; running
    the package's BN-level d-separation here would fold an undercutter's
    sub-argument into the branch it attacks (its splice node sits in that
    branch's compiled cone), whereas the narrative wants undercutters as
    separate asides.  The d-separation rule itself is the package's own
    (union-find over upstream cones; see metrics/dseparation.py), applied
    at the argument level.

The pipeline's on-disk graph stays the legacy dict format
(ntype/etype/lr/gate_id); this module converts to the package's
native schema only transiently, to build an `Argument` for inference.

Requires Python >=3.11 (probability-flow's floor).
"""
# probability-flow 0.x (the aspic layer) is imported LAZILY, inside the two
# functions that need it (`to_argument`, `run_inference`): the 1.2 package
# (`nl_wrapper.causal_graph`) shares the import name and has no aspic layer,
# so a module-level import here would make the whole pipeline unimportable
# in a 1.2 environment. Every other helper in this module is pure.

# legacy <-> native type vocabularies
# NOTE: probability-flow's native type for the hypothesis node is "root" (its
# own vocabulary, untouched here); nl-wrapper's legacy ntype is "hypothesis".
_NT_L2N = {"hypothesis": "root", "ordinary": "premise",
           "axiomatic": "axiomatic premise", "conclusion": "conclusion"}
_ET_L2N = {"defeas": "support/defeas", "rebut": "rebut",
           "undermine": "undermine", "strict": "strict"}
_NT_N2L = {v: k for k, v in _NT_L2N.items()}
_ET_N2L = {v: k for k, v in _ET_L2N.items()}

# nl-wrapper's own edge vocabulary (probability-flow 1.x documents, see
# causal_graph.legacy_skeleton): CAUSAL edges carry a relation,
# CONSTITUTIVE links define their target, and a GATE rides on the edge it
# modulates as `gate_id`. The 0.x values above are pf 0.x's schema and keep
# loading; `is_legacy_strict` / `edge_gates` read both spellings.
from .calibration import is_legacy_strict  # noqa: E402


def edge_gates(edge):
    """The ids of the nodes gating this skeleton edge (either spelling:
    `gate_ids` / `gate_id`, or the 0.x `undercutter_ids` / `undercutter_id`)."""
    many = edge.get("gate_ids") or edge.get("undercutter_ids")
    if many:
        return list(many)
    one = edge.get("gate_id") or edge.get("undercutter_id")
    return [one] if one else []


# ── Type assignment (package conventions) ────────────────────────────────

_is_strict = is_legacy_strict       # 0.x typing below reads pf 0.x's vocabulary


def assign_types(nodes, edges, conjunctions=None):
    """
    Re-derive node and edge types from structure, following probability-
    flow's role conventions.  Mutates nodes/edges in place and returns
    {"nodes", "edges"} (same contract the pipeline relied on).

    `conjunctions` (optional): the graph's noisy-AND groups; a conjunction
    target has incoming joint support, so it types as a conclusion.

    Applied when loading a TYPELESS generated graph (the example builders
    in tools/); native payloads keep the generator's types instead.
    """
    nmap = {n["id"]: n for n in nodes}
    incoming = {n["id"]: [] for n in nodes}
    for e in edges:
        if e["target"] in incoming:
            incoming[e["target"]].append(e)
    conj_targets = {c["target"] for c in (conjunctions or [])}

    # Nodes: conclusion iff it has an incoming support or strict edge (a
    # conjunction is joint support); otherwise a premise (axiomatic when its
    # prior is 1).
    for n in nodes:
        if n["ntype"] == "hypothesis":
            continue
        ie = incoming[n["id"]]
        if n["id"] in conj_targets:
            n["ntype"] = "conclusion"
        elif not ie:
            n["ntype"] = ("axiomatic"
                          if float(n.get("prior", 0.5)) >= 0.9999
                          else "ordinary")
        elif any(_is_strict(e) or e.get("lr", 1.0) >= 1.0 for e in ie):
            n["ntype"] = "conclusion"
        else:                       # only LR<1 attacks land here
            n["ntype"] = "ordinary"

    # Edges: strict; defeas (LR>=1); else undermine into a premise / rebut
    # into a conclusion (or the hypothesis).
    for e in edges:
        if _is_strict(e):
            e["etype"] = "strict"
            e["lr"] = None
        elif e["lr"] >= 1.0:
            e["etype"] = "defeas"
        else:
            tgt = nmap.get(e["target"])
            e["etype"] = ("undermine"
                          if tgt and tgt["ntype"] == "ordinary"
                          else "rebut")
    return {"nodes": nodes, "edges": edges}


# ── Native <-> legacy conversion ─────────────────────────────────────────

def is_native(graph):
    """True when `graph` is a probability-flow Argument.to_dict() payload
    (nodes carry `type`) rather than the legacy pipeline dict (`ntype`)."""
    nodes = graph.get("nodes") or []
    return bool(nodes) and "ntype" not in nodes[0] and "type" in nodes[0]


def normalize_legacy(graph):
    """Legacy graph files written before the terminology switch mark the
    hypothesis node `ntype: "root"`; today's value is "hypothesis" ("root"
    now means a node with no parents). Rewrites the old value in place and
    returns the graph, so pre-switch files keep loading."""
    for n in graph.get("nodes") or []:
        if n.get("ntype") == "root":
            n["ntype"] = "hypothesis"
    return graph


# decoration fields grafted onto the native payload (see graft_native)
_NODE_GRAFT = ("proposition", "fuzzy", "prior_template", "prior_reason")
_EDGE_GRAFT = ("proposition", "fuzzy", "lr_template", "lr_reason")


def graft_native(native, enriched):
    """The superset gold graph: the native payload with every decoration
    field from the `enriched` legacy graph grafted onto its nodes (by id)
    and edges (by (source, target)). The native `desc` slot is dropped —
    `proposition` is the canonical claim field."""
    import json
    nmap = {n["id"]: n for n in enriched["nodes"]}
    emap = {(e["source"], e["target"]): e for e in enriched["edges"]}
    out = json.loads(json.dumps(native))            # deep copy
    for n in out["nodes"]:
        src = nmap.get(n["id"], {})
        for f in _NODE_GRAFT:
            if f in src:
                n[f] = src[f]
        n.pop("desc", None)
    for e in out["edges"]:
        src = emap.get((e["source"], e["target"]), {})
        for f in _EDGE_GRAFT:
            if f in src:
                e[f] = src[f]
    # the number-semantics mode the decoration text was rendered under
    # (describe.enrich stamps it; see calibration.SEMANTICS)
    if "semantics" in enriched:
        out["semantics"] = enriched["semantics"]
    return out


def from_native(native):
    """A probability-flow Argument.to_dict() payload -> legacy graph dict.

    Types are TRUSTED as given: the generator's node types (premise /
    conclusion / axiomatic premise / root — pf's name for the hypothesis
    node) and edge types (support/defeas /
    rebut / undermine / strict) map 1:1 to legacy ntype/etype with no
    structural re-derivation. In particular a conclusion whose incoming
    edges are all attacks STAYS a conclusion (pf models that as
    rebut-into-conclusion; the compiled numbers are identical to the
    premise+undermine encoding, but the role drives the annotation
    prompts, blurb framing, and renderer marker). `assign_types` remains
    only for TYPELESS inputs (the synthetic example builders in tools/)."""
    nodes = [{"id": n["id"], "x": 0, "y": 0,
              "label": n.get("label") or n["id"],
              "ntype": _NT_N2L[n["type"]],
              "prior": round(n.get("prior") or 0.5, 4),
              "desc": n.get("desc") or ""}
             for n in native["nodes"]]
    edges = []
    for i, e in enumerate(native["edges"], 1):
        strict = e["type"] == "strict"
        lr = None if strict else round(e["lr"], 4)
        edge = {"id": f"e{i}", "source": e["source"], "target": e["target"],
                "etype": _ET_N2L[e["type"]], "lr": lr, "label": ""}
        ucs = e.get("undercutter_ids") or []
        if ucs:
            edge["gate_id"] = ucs[0]
        edges.append(edge)
    # conjunctive (noisy-AND) support groups: NOT pairwise edges — carried as
    # their own top-level array, mirroring the native schema.
    conjunctions = [{"sources": list(c["sources"]), "target": c["target"],
                     "lr": None if c.get("lr") is None else round(c["lr"], 4),
                     "leak": float(c.get("leak", 0.0)),
                     "rule": c.get("rule")}
                    for c in native.get("conjunctions") or []]
    g = {"nodes": nodes, "edges": edges}
    if conjunctions:
        g["conjunctions"] = conjunctions
    return g


def _to_native(nodes, edges, conjunctions=None, *, label_is_id=False):
    """Legacy graph -> native payload suitable for Argument.from_dict.

    With label_is_id the node labels are set to our ids, so the package's
    slug-based id assignment hands our ids straight back — letting us map
    its per-node results to our ids without guessing.
    """
    nlist = [{"id": n["id"], "type": _NT_L2N[n["ntype"]],
              "label": n["id"] if label_is_id else (n.get("label") or n["id"]),
              "desc": n.get("desc"), "prior": float(n.get("prior", 0.5))}
             for n in nodes]
    elist = []
    for e in edges:
        et = e["etype"]
        if is_legacy_strict(e):
            et, lr = "strict", None
        else:
            lr = float(e["lr"])
            if et == "causal":           # nl-wrapper's own kind: sign decides
                et = "defeas" if lr >= 1.0 else "rebut"
            # from_dict enforces support lr>1 and rebut/undermine 0<lr<1;
            # nudge the rare exact-boundary value so it never rejects.
            if et == "defeas" and lr <= 1.0:
                lr = 1.0 + 1e-9
            elif et in ("rebut", "undermine") and lr >= 1.0:
                lr = 1.0 - 1e-9
        elist.append({"id": f'{e["source"]}->{e["target"]}',
                      "type": _ET_L2N[et], "label": None,
                      "source": e["source"], "target": e["target"],
                      "undercutter_ids": edge_gates(e),
                      "lr": lr})
    clist = []
    for c in conjunctions or []:
        lr = c.get("lr")
        if lr is not None:
            # support_all enforces lr > 1 (conjunctive support); nudge the
            # rare exact-boundary value so from_dict never rejects.
            lr = float(lr)
            if lr <= 1.0:
                lr = 1.0 + 1e-9
        clist.append({"target": c["target"], "sources": list(c["sources"]),
                      "lr": lr, "leak": float(c.get("leak", 0.0)),
                      "rule": c.get("rule")})
    hyp = next(n for n in nodes if n["ntype"] == "hypothesis")
    return {"version": "0.3", "target": hyp["id"],
            "nodes": nlist, "edges": elist, "correlations": [],
            "conjunctions": clist}


def to_argument(nodes, edges, conjunctions=None):
    """Build a probability-flow Argument from a legacy graph."""
    from probability_flow.aspic import Argument
    return Argument.from_dict(_to_native(nodes, edges, conjunctions))


# ── Inference (package solver) ───────────────────────────────────────────

def run_inference(nodes, edges, conjunctions=None):
    """Posterior P(node=1) for every node, computed by probability-flow.
    Returns {legacy_id: posterior}.

    Uses LoopySolver directly: it is provably exact on a polytree (the
    common case) and degrades to approximate belief propagation on a graph
    with loops (shared parents). This deliberately avoids the package's
    default ExactSolver fallback for non-polytrees, whose 2**n joint
    enumeration is infeasible on the larger loopy graphs this pipeline
    produces.
    """
    from probability_flow.aspic import Argument
    from probability_flow.aspic.argument import _Claim
    from probability_flow.aspic.compile import _reachable
    from probability_flow.aspic.handle import _assign_ids
    from probability_flow.core import LoopySolver
    # cycle check over real edges PLUS conjunction links (each source->target
    # of a noisy-AND group is a directed dependency for the BN).
    cyc_edges = list(edges) + [{"source": s, "target": c["target"]}
                               for c in conjunctions or []
                               for s in c["sources"]]
    cyc = find_cycle(nodes, cyc_edges)
    if cyc:
        raise ValueError("directed cycle, cannot run inference: "
                         + " -> ".join(cyc))
    arg = Argument.from_dict(_to_native(nodes, edges, conjunctions,
                                        label_is_id=True))
    claims = [c for c in _reachable(arg.target) if isinstance(c, _Claim)]
    ids = _assign_ids(claims)                 # Node -> slug(label) == our id
    if len(set(ids.values())) != len(claims):
        raise ValueError("node ids are not slug-unique; cannot map "
                         "inference results back")
    solver = LoopySolver(arg.bn)
    return {ids[c]: solver.prob(c, 1) for c in claims}


# ── Generic argument-graph structure helpers ─────────────────────────────

def _incoming_map(edges):
    inc = {}
    for e in edges:
        inc.setdefault(e["target"], []).append(e)
    return inc


def _upstream_cone(start, edges, all_ids, *, stop=None):
    """Nodes reachable upstream from `start` along source->target edges
    (any edge type; gate_id links are NOT followed — gates
    are separate sub-arguments).  Includes `start`; never crosses `stop`."""
    inc = _incoming_map(edges)
    seen, stack = set(), [start]
    while stack:
        n = stack.pop()
        if n in seen or n not in all_ids or n == stop:
            continue
        seen.add(n)
        for e in inc.get(n, []):
            if e["source"] != stop:
                stack.append(e["source"])
    return seen


def collect_branch_nids(head, edges, all_ids):
    """All nodes in the branch feeding `head` (its upstream cone)."""
    return _upstream_cone(head, edges, all_ids)


def d_separated_branch_groups(nodes, edges, hyp_id):
    """
    Partition the hypothesis's direct parents into d-separated groups, nothing
    observed: two parents share a group iff their upstream cones overlap
    (the package's union-find-over-cones rule, applied to the argument
    graph).  Returns a list of frozensets of parent ids.
    """
    all_ids = {n["id"] for n in nodes}
    parents = list({e["source"] for e in edges if e["target"] == hyp_id})
    cones = {p: _upstream_cone(p, edges, all_ids, stop=hyp_id)
             for p in parents}

    uf = {p: p for p in parents}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            uf[ra] = rb

    for i in range(len(parents)):
        for j in range(i + 1, len(parents)):
            if cones[parents[i]] & cones[parents[j]]:
                union(parents[i], parents[j])

    groups = {}
    for p in parents:
        groups.setdefault(find(p), []).append(p)
    return [frozenset(members) for members in groups.values()]


def hypothesis_id(nodes):
    """The hypothesis node's id, or None for a bare fragment (test
    graphs, sub-argument slices) that carries no hypothesis."""
    return next((n["id"] for n in nodes if n.get("ntype") == "hypothesis"),
                None)


def _downstream_closure(start, edges, all_ids, *, stop=None):
    """Nodes reachable DOWNSTREAM from `start` along source->target edges
    (mirror of `_upstream_cone`: any edge type, undercutter links not
    followed). Includes `start`; never crosses `stop`."""
    out = {}
    for e in edges:
        out.setdefault(e["source"], []).append(e)
    seen, stack = set(), [start]
    while stack:
        n = stack.pop()
        if n in seen or n not in all_ids or n == stop:
            continue
        seen.add(n)
        for e in out.get(n, []):
            if e["target"] != stop:
                stack.append(e["target"])
    return seen


def downstream_ids(nodes, edges, hyp_id=None, conjunctions=None):
    """The hypothesis's proper descendants — the EFFECT side of the graph.
    Every other node (the hypothesis's ancestors, undercutters and their
    sub-arguments, the co-causes of effects) is on the cause side. A
    conjunction link (each source of a noisy-AND group feeds its target)
    counts as an edge here, so a conjunctive effect is on the effect side
    like any other."""
    hyp_id = hyp_id or hypothesis_id(nodes)
    if hyp_id is None:                      # no hypothesis: no effect side
        return set()
    all_ids = {n["id"] for n in nodes}
    links = list(edges) + [{"source": s, "target": c["target"]}
                           for c in conjunctions or [] for s in c["sources"]]
    return _downstream_closure(hyp_id, links, all_ids) - {hyp_id}


def _links(graph):
    """Real edges plus one link per conjunction membership."""
    return list(graph["edges"]) + [{"source": s, "target": c["target"]}
                                   for c in graph.get("conjunctions") or []
                                   for s in c["sources"]]


def undercutter_heads(graph):
    """Every undercutter id in the graph (the heads of the side-debates)."""
    out = []
    for e in graph["edges"]:
        for uc in edge_gates(e):
            if uc not in out:
                out.append(uc)
    return out


def _attacked_targets(graph, uc):
    """Targets of the edges `uc` gates."""
    return {e["target"] for e in graph["edges"] if uc in edge_gates(e)}


def _links_below(graph, uc):
    """The links an undercutter's side-debate grows DOWN along: every real
    edge and conjunction link EXCEPT an edge from `uc` itself into the
    target of an edge it undercuts. A probability-flow 1.2 gate that also
    carries a weight of its own is such a node — an ordinary parent of the
    outcome AND the modulator of a sibling edge (causal_graph.legacy_skeleton
    keeps both roles) — and its evidential edge into the outcome must not
    make the outcome, and with it the whole cause side, the gate's
    "effects"."""
    skip = _attacked_targets(graph, uc)
    return [ln for ln in _links(graph)
            if not (ln["source"] == uc and ln["target"] in skip)]


def undercutter_effects(graph):
    """{node id: undercutter id} for every node BELOW an undercutter head —
    a claim the undercutter feeds, or one those feed — over real edges and
    conjunction links (`_links_below`). An undercutter's effects are
    effect-side nodes of the side-debate, the way the hypothesis's effects
    are of the main case."""
    all_ids = {n["id"] for n in graph["nodes"]}
    out = {}
    for uc in undercutter_heads(graph):
        links = _links_below(graph, uc)
        for n in _downstream_closure(uc, links, all_ids) - {uc}:
            out.setdefault(n, uc)
    return out


def effect_side(graph):
    """The EFFECT side of a whole legacy graph dict: the hypothesis's proper
    descendants, every undercutter head's descendants, and the SIDE
    EFFECTS — outcomes hanging off cause-side claims (`side_effects`) —
    over edges and conjunction links alike. These are the nodes written
    AFTER the causes that produce them, whose incoming edges are narrated
    at their own call."""
    return (downstream_ids(graph["nodes"], graph["edges"],
                           conjunctions=graph.get("conjunctions"))
            | set(undercutter_effects(graph)) | side_effects(graph))


def cause_core(graph):
    """Every node with a directed path INTO the hypothesis or into an
    undercutter head — their upstream cones over real edges and
    conjunction links — the hypothesis and the heads included."""
    all_ids = {n["id"] for n in graph["nodes"]}
    links = _links(graph)
    hyp = hypothesis_id(graph["nodes"])
    core = set()
    if hyp is not None:
        core |= _upstream_cone(hyp, links, all_ids)
    for uc in undercutter_heads(graph):
        core |= _upstream_cone(uc, links, all_ids)
    return core


def side_effects(graph):
    """The effect-side nodes that are effects of neither the hypothesis
    nor an undercutter head: a CAUSED node with no path into the
    hypothesis or any undercutter head — an outcome hanging off a
    cause-side claim (a second effect of one of the hypothesis's causes;
    probability-flow's generator grows such nodes freely). It is written
    after its causes and its incoming edges are narrated at its own call,
    like any effect. A ROOT outside the cause core is not a side effect:
    it is a co-cause of some effect and travels in that effect's cone."""
    all_ids = {n["id"] for n in graph["nodes"]}
    links = _links(graph)
    hyp = hypothesis_id(graph["nodes"])
    core = cause_core(graph)
    below_h = downstream_ids(graph["nodes"], graph["edges"],
                             conjunctions=graph.get("conjunctions"))
    uce = set(undercutter_effects(graph))
    caused = {ln["target"] for ln in links if ln["source"] in all_ids}
    return {n for n in all_ids
            if n in caused and n != hyp and n not in core
            and n not in below_h and n not in uce}


def side_effect_cones(graph):
    """[(anchor, cone)] — one effect cone per side-effect HEAD (a side
    effect none of whose parents is a side effect), grown exactly like an
    effect cone off the hypothesis: the head's descendants plus their
    co-causes outside the cause core. `anchor` is the head's cause-side
    parent — the claim it hangs off and the cone's growth origin."""
    all_ids = {n["id"] for n in graph["nodes"]}
    links = _links(graph)
    side = side_effects(graph)
    core = cause_core(graph)
    allowed = all_ids - core
    parents = {}
    for ln in links:
        parents.setdefault(ln["target"], []).append(ln["source"])
    out = []
    for head in sorted(side):
        ps = parents.get(head, [])
        if any(p in side for p in ps):
            continue
        anchor = next((p for p in ps if p in core), ps[0] if ps else None)
        desc = _downstream_closure(head, links, allowed)
        cone = set(desc)
        for x in desc:
            cone |= _upstream_cone(x, links, allowed)
        out.append((anchor, cone))
    return out


def undercutter_cluster(graph, uc):
    """The undercutter `uc`'s whole side-debate: its upstream cone, its
    effects (descendants over edges and conjunction links) and those
    effects' upstream cones (their co-causes). Undercutter links are not
    edges here, so the walk never enters the attacked inference; nor does
    the head's own edge into an attacked target (`_links_below`)."""
    all_ids = {n["id"] for n in graph["nodes"]}
    links = _links_below(graph, uc)
    cluster = set()
    for d in _downstream_closure(uc, links, all_ids):
        cluster |= _upstream_cone(d, links, all_ids)
    return cluster


def narrator(edge, down):
    """The endpoint whose annotation call writes this edge's relation —
    the endpoint written LATER under hypothesis-outward order. An edge
    into the effect side is narrated by its target (the effect, written
    after its causes); every other edge by its source (the cause, written
    after the outcome it acts on). The hypothesis is never a narrator."""
    return edge["target"] if edge["target"] in down else edge["source"]


def downstream_cone(child, edges, all_ids, hyp_id):
    """The effect cone headed by `child` (a child of the hypothesis): its
    descendants plus every ancestor of those descendants that is not the
    hypothesis or one of the hypothesis's ancestors (the co-causes of the
    effects and their own sub-arguments). Includes `child`."""
    anc_h = _upstream_cone(hyp_id, edges, all_ids)
    allowed = all_ids - anc_h                 # anc_h includes hyp_id
    desc = _downstream_closure(child, edges, allowed)
    cone = set(desc)
    for x in desc:
        cone |= _upstream_cone(x, edges, allowed)
    return cone


def d_separated_child_groups(nodes, edges, hyp_id):
    """Partition the hypothesis's direct CHILDREN into groups d-separated
    given the hypothesis: two children share a group iff their effect cones
    overlap (the same union-find-over-cones rule as the parent side).
    Returns a list of frozensets of child ids."""
    all_ids = {n["id"] for n in nodes}
    children = sorted({e["target"] for e in edges if e["source"] == hyp_id})
    cones = {c: downstream_cone(c, edges, all_ids, hyp_id) for c in children}
    uf = {c: c for c in children}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for i in range(len(children)):
        for j in range(i + 1, len(children)):
            if cones[children[i]] & cones[children[j]]:
                ra, rb = find(children[i]), find(children[j])
                if ra != rb:
                    uf[ra] = rb
    groups = {}
    for c in children:
        groups.setdefault(find(c), []).append(c)
    return [frozenset(m) for m in groups.values()]


def find_cycle(nodes, edges):
    """Return a directed cycle (list of node ids, first == last) over the
    real source->target edges, or None if the graph is acyclic.

    Used to reject a reconstructed graph BEFORE inference: a directed cycle
    is an invalid Bayesian network, and handing it to belief propagation
    wastes time/space (it can't converge) — better to fail fast.
    gate_id references are not directed edges and are ignored.
    """
    ids = {n["id"] for n in nodes}
    adj = {nid: [] for nid in ids}
    for e in edges:
        if e["source"] in ids and e["target"] in ids:
            adj[e["source"]].append(e["target"])
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {nid: WHITE for nid in ids}
    stack = []  # current DFS path

    def dfs(u):
        color[u] = GRAY
        stack.append(u)
        for v in adj[u]:
            if color[v] == GRAY:                 # back edge -> cycle
                return stack[stack.index(v):] + [v]
            if color[v] == WHITE:
                found = dfs(v)
                if found:
                    return found
        color[u] = BLACK
        stack.pop()
        return None

    import sys as _sys
    _old = _sys.getrecursionlimit()
    _sys.setrecursionlimit(max(_old, len(ids) + 1000))
    try:
        for nid in ids:
            if color[nid] == WHITE:
                cyc = dfs(nid)
                if cyc:
                    return cyc
    finally:
        _sys.setrecursionlimit(_old)
    return None
