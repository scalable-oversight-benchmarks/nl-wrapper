"""Graph-structure helpers over nl-wrapper's skeleton dict (the shape
`causal_graph.skeleton` produces from a probability-flow 1.x
document): cones, d-separation groups, effect sides, gate clusters, side
effects, narrators. Pure functions over `nodes` / `edges` / `conjunctions`
/ `gate_id` links; nothing here imports probability-flow.

The d-separation rule is probability-flow's own (union-find over upstream
cones), applied at the claim level: an edge is a feed, a gate link is not
(a gate's sub-graph is a separate side-debate). The 0.x aspic bridge that
used to live here (native payload conversion, type assignment, LoopySolver
inference) was removed with the 0.x mode on 2026-10-12.
"""


def edge_gates(edge):
    """The ids of the nodes gating this skeleton edge (`gate_ids` or the
    single `gate_id`)."""
    many = edge.get("gate_ids")
    if many:
        return list(many)
    one = edge.get("gate_id")
    return [one] if one else []


# ── Generic causal-graph structure helpers ───────────────────────────────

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
    """The hypothesis node's id (the node stamped `hypothesis: true`), or
    None for a bare fragment (test graphs, sub-argument slices) that
    carries no hypothesis."""
    return next((n["id"] for n in nodes if n.get("hypothesis")), None)


#: a root whose starting credence is (numerically) certain: taken as given,
#: never given a blurb
AXIOM_AT = 0.9999


def is_axiom(node):
    return (node.get("kind", "root") == "root"
            and float(node.get("credence", 0.5)) >= AXIOM_AT)


def node_role(node):
    """The word a prompt uses for a node's place in the case: the
    hypothesis, an axiom (a certain root), a root claim (no causes) or an
    outcome (has causes)."""
    if node.get("hypothesis"):
        return "hypothesis"
    if is_axiom(node):
        return "axiom"
    return "root claim" if node.get("kind", "root") == "root" else "outcome"


def _downstream_closure(start, edges, all_ids, *, stop=None):
    """Nodes reachable DOWNSTREAM from `start` along source->target edges
    (mirror of `_upstream_cone`: any edge type, gate node links not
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
    Every other node (the hypothesis's ancestors, gate nodes and their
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


def definition_problems(graph):
    """Definitional nodes no claim can be written for (user ruling
    2026-10-15, from the r3 review): an AND / OR whole is a DIFFERENT fact
    whose parts are its necessary (AND) or sufficient (OR) conditions, so
    its parts must be separate facts — one [{whole, kind, parts, note}]
    per problem:
      - "hypothesis_part": the hypothesis is a part (a fact settled by the
        question in dispute plus other claims). PROVISIONAL (user,
        2026-10-15): this rejection is expected to change later — keep it
        separable from "linked_parts";
      - "nested_parts": one part is itself a part of another (followed down
        constitutive links only): the definition collapses to the larger
        part. Two parts joined by a CAUSAL path (one part acts on another,
        directly or through other claims) are no longer a problem: stage 1
        names the link in the part's role and the definition check reads
        the path (D-135, D-137, D-138; this was "linked_parts", r3's n2 =
        AND(n0, n1) with n1 -> n0).
    Gate links are not followed. Empty for a graph without definitions."""
    links = [{"source": s, "target": c["target"]}
             for c in graph.get("conjunctions") or [] for s in c["sources"]]
    all_ids = {n["id"] for n in graph["nodes"]}
    hyp = hypothesis_id(graph["nodes"]) or graph.get("hypothesis")
    out = []
    for c in graph.get("conjunctions") or []:
        if not c.get("operator"):
            continue
        t, parts = c["target"], list(c["sources"])
        if hyp in parts:
            out.append({"whole": t, "kind": "hypothesis_part", "parts": [hyp],
                        "note": f"the hypothesis {hyp} is a part of the "
                                f"definitional claim {t}"})
        below = {p: _downstream_closure(p, links, all_ids, stop=t) for p in parts}
        for i, a in enumerate(parts):
            for b in parts[i + 1:]:
                if b in below[a] or a in below[b]:
                    up, down = (a, b) if b in below[a] else (b, a)
                    out.append({"whole": t, "kind": "nested_parts",
                                "parts": [up, down],
                                "note": f"part {up} of {t} is itself a part of "
                                        f"its part {down}"})
    return out


def gate_nodes(graph):
    """Every gate node id in the graph (the heads of the side-debates)."""
    out = []
    for e in graph["edges"]:
        for gate_node in edge_gates(e):
            if gate_node not in out:
                out.append(gate_node)
    return out


def _gated_targets(graph, gate_node):
    """Targets of the edges `gate_node` gates."""
    return {e["target"] for e in graph["edges"] if gate_node in edge_gates(e)}


def _links_below(graph, gate_node):
    """The links a gate node's side-debate grows DOWN along: every real
    edge and conjunction link EXCEPT an edge from `gate_node` itself into the
    target of an edge it gates. A probability-flow 1.x gate that also
    carries a weight of its own is such a node — an ordinary parent of the
    outcome AND the modulator of a sibling edge (causal_graph.skeleton
    keeps both roles) — and its evidential edge into the outcome must not
    make the outcome, and with it the whole cause side, the gate's
    "effects"."""
    skip = _gated_targets(graph, gate_node)
    return [ln for ln in _links(graph)
            if not (ln["source"] == gate_node and ln["target"] in skip)]


def gate_effects(graph):
    """{node id: gate node id} for every node BELOW a gate node head —
    a claim the gate node feeds, or one those feed — over real edges and
    conjunction links (`_links_below`). A gate node's effects are
    effect-side nodes of the side-debate, the way the hypothesis's effects
    are of the main case."""
    all_ids = {n["id"] for n in graph["nodes"]}
    out = {}
    for gate_node in gate_nodes(graph):
        links = _links_below(graph, gate_node)
        for n in _downstream_closure(gate_node, links, all_ids) - {gate_node}:
            out.setdefault(n, gate_node)
    return out


def effect_side(graph):
    """The EFFECT side of a whole skeleton: the hypothesis's proper
    descendants, every gate node head's descendants, and the SIDE
    EFFECTS — outcomes hanging off cause-side claims (`side_effects`) —
    over edges and conjunction links alike. These are the nodes written
    AFTER the causes that produce them, whose incoming edges are narrated
    at their own call."""
    return (downstream_ids(graph["nodes"], graph["edges"],
                           conjunctions=graph.get("conjunctions"))
            | set(gate_effects(graph)) | side_effects(graph))


def cause_core(graph):
    """Every node with a directed path INTO the hypothesis or into an
    gate node head — their upstream cones over real edges and
    conjunction links — the hypothesis and the heads included."""
    all_ids = {n["id"] for n in graph["nodes"]}
    links = _links(graph)
    hyp = hypothesis_id(graph["nodes"])
    core = set()
    if hyp is not None:
        core |= _upstream_cone(hyp, links, all_ids)
    for gate_node in gate_nodes(graph):
        core |= _upstream_cone(gate_node, links, all_ids)
    return core


def side_effects(graph):
    """The effect-side nodes that are effects of neither the hypothesis
    nor a gate node head: a CAUSED node with no path into the
    hypothesis or any gate node head — an outcome hanging off a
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
    uce = set(gate_effects(graph))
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


def gate_cluster(graph, gate_node):
    """The gate node `gate_node`'s whole side-debate. A document carrying pf's
    cluster tags defines it directly: pf grows each gate's component as a
    closed sub-graph tagged "<cluster>.<i>" (the gate's own edge is the only
    one crossing its boundary), so it is every claim with the gate's tag —
    a gate nested inside it has its own deeper tag and its own strand. A
    claim that is an effect of the gate's cause but not of the gate (a side
    effect inside the component) belongs to it too, which the walk below
    misses. Without tags: its upstream cone, its effects (descendants over
    edges and conjunction links) and those effects' upstream cones (their
    co-causes). Gate links are not edges here, so the walk never
    enters the gated inference; nor does the head's own edge into a
    gated target (`_links_below`)."""
    tags = {n["id"]: str(n.get("cluster") or "") for n in graph["nodes"]}
    tag = tags.get(gate_node, "")
    if "." in tag:
        return {n for n, t in tags.items() if t == tag}
    all_ids = {n["id"] for n in graph["nodes"]}
    links = _links_below(graph, gate_node)
    cluster = set()
    for d in _downstream_closure(gate_node, links, all_ids):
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


