"""The graph's structure as the later stages read it: the hypothesis's
strands, the gate clusters, which endpoint narrates each link, and the
order the claims are written in (stage 2's annotation, one claim per call).

Built on pf_core (the package's d-separation and cone helpers). Nothing
here calls a model.
"""
import heapq
from collections import deque

from .. import pf_core
from ..util import natural_key


def _traversal_edges(graph):
    """The graph's real edges PLUS one pseudo-edge per conjunction link
    (source -> target of each noisy-AND group), for structural traversal
    only — cones, parents/children, d-separation. Pseudo-edges carry no
    factors and must never be narrated."""
    edges = list(graph["edges"])
    for c in graph.get("conjunctions") or []:
        edges += [{"source": s, "target": c["target"]} for s in c["sources"]]
    return edges


def gate_cluster(graph, gate_node):
    """The whole side-debate headed by gate node `gate_node`: its evidence cone
    plus its effects and their co-causes (see pf_core.gate_cluster).
    This is the node set a gate node strand covers."""
    return pf_core.gate_cluster(graph, gate_node)


_SIDE_ORDER = {"up": 0, "mixed": 1, "down": 2}


def cluster_strands(graph):
    """Strands from pf's `metadata.cluster` tags (D-12): the
    generator grows each structure attached to the hypothesis as one
    closed cluster and tags every node with it — an integer tag for a
    main cluster (its causes of the hypothesis, their upstream cones, side
    outcomes, and any effects of the hypothesis grown in the same
    structure), "<cluster>.<i>" for a gate's closed sub-graph inside it.
    One strand per integer tag; gate sub-clusters are left out (each is
    its own gate strand, planned at stage 1). Returns None
    when any non-hypothesis node lacks a tag (fall back to the
    d-separation strands). Each strand: {branch_id (the first head by
    id), heads (the cluster's parents and children of the hypothesis),
    cone, depth, side ("up" | "down" | "mixed"), cluster}."""
    nodes = graph["nodes"]
    hyp = pf_core.hypothesis_id(nodes)
    if hyp is None:
        return None
    tags = {n["id"]: n.get("cluster") for n in nodes if n["id"] != hyp}
    if not tags or any(t in (None, "") for t in tags.values()):
        return None
    edges = _traversal_edges(graph)
    parents_h = {e["source"] for e in edges if e["target"] == hyp}
    children_h = {e["target"] for e in edges if e["source"] == hyp}
    main = {}
    for nid, tag in tags.items():
        tag = str(tag)
        if "." in tag:
            continue                        # a gate's sub-cluster
        main.setdefault(tag, set()).add(nid)
    out = []
    for tag, cone in main.items():
        heads = sorted((cone & parents_h) | (cone & children_h), key=natural_key)
        if not heads:
            heads = sorted(cone, key=natural_key)
        up, down = bool(cone & parents_h), bool(cone & children_h)
        side = "up" if up and not down else "down" if down and not up else "mixed"
        out.append({"branch_id": min(heads, key=natural_key), "heads": heads,
                    "cone": set(cone), "depth": len(cone), "side": side,
                    "cluster": tag})
    return sorted(out, key=lambda b: (_SIDE_ORDER[b["side"]], natural_key(b["branch_id"])))


def top_level_branches(graph):
    """The hypothesis's strands, each as {branch_id (representative head),
    heads, cone (node ids), depth, side}. A document carrying pf's cluster
    tags defines them directly (`cluster_strands`); otherwise they are the
    d-separated groups: `side` is "up" for a CAUSE strand (a d-separated
    group of the hypothesis's parents with their upstream cones) and
    "down" for an EFFECT strand (a group of its children, d-separated
    given the hypothesis, with their effect cones — descendants plus the
    co-causes of those descendants). Cause strands come first. Stage 1
    plans one sub-topic per strand."""
    tagged = cluster_strands(graph)
    if tagged is not None:
        return tagged
    nodes = graph["nodes"]
    edges = _traversal_edges(graph)     # conjunction links count as feeds
    all_ids = {n["id"] for n in nodes}
    hyp = pf_core.hypothesis_id(nodes)
    up, down = [], []
    for g in pf_core.d_separated_branch_groups(nodes, edges, hyp):
        cone = set()
        for h in g:
            cone |= pf_core.collect_branch_nids(h, edges, all_ids)
        cone.discard(hyp)
        up.append({"branch_id": min(g, key=natural_key),
                   "heads": sorted(g, key=natural_key),
                   "cone": cone, "depth": len(cone), "side": "up"})
    # a side effect (an outcome hanging off a cause-side claim, no path into
    # the hypothesis) belongs to the strand of the claim it hangs off, with
    # its own effect cone (co-causes included)
    for anchor, cone in pf_core.side_effect_cones(graph):
        for b in up:
            if anchor in b["cone"]:
                b["cone"] |= cone
                b["depth"] = len(b["cone"])
                break
    for g in pf_core.d_separated_child_groups(nodes, edges, hyp):
        cone = set()
        for h in g:
            cone |= pf_core.downstream_cone(h, edges, all_ids, hyp)
        down.append({"branch_id": min(g, key=natural_key),
                     "heads": sorted(g, key=natural_key),
                     "cone": cone, "depth": len(cone), "side": "down"})
    return (sorted(up, key=lambda b: natural_key(b["branch_id"]))
            + sorted(down, key=lambda b: natural_key(b["branch_id"])))


def narrators(graph):
    """{(source, target): narrating node id} for every real edge — the
    endpoint whose annotation call writes the edge's relation (see
    pf_core.narrator): the target for edges into the effect side, the
    source elsewhere."""
    down = pf_core.effect_side(graph)
    narr = {(e["source"], e["target"]): pf_core.narrator(e, down)
            for e in graph["edges"]}
    # conjunction / constitutive links are judged as (part, whole) pairs
    # too (the restatement check's strict-pair rubric); their narrator is
    # the later-written member — on the cause side the PART (parts are
    # written after the whole they define), on the effect side the WHOLE
    # (a joint effect is written after its causes), see `claim_order`
    for g in graph.get("conjunctions") or []:
        for s in g["sources"]:
            narr.setdefault((s, g["target"]),
                            g["target"] if g["target"] in down else s)
    return narr


def claim_strands(graph):
    """(keys, strand_of): every claim's strand by STRUCTURE alone (no
    plan): the top-level branches in their order, then each gate's cluster
    placed right after the strand holding the narrator of the link it
    gates (nested gates after their host gate strand). A gate cluster's
    claims belong to the gate strand, as in `strands.strand_map`.
    `strand_of` maps claim -> its strand's sort key (a tuple; smaller is
    earlier); `keys` lists the strands' keys in order. The hypothesis has
    no strand."""
    hyp = pf_core.hypothesis_id(graph["nodes"])
    strand_of = {}
    for i, b in enumerate(top_level_branches(graph)):
        for nid in b["cone"]:
            strand_of.setdefault(nid, (i,))
    narr = narrators(graph)
    gates = [(gate_node, narr[(e["source"], e["target"])])
             for e in graph["edges"] for gate_node in pf_core.edge_gates(e)]
    clusters = {g: set(gate_cluster(graph, g)) | {g} for g, _n in gates}
    placed, pending, n_after = set(), list(gates), {}
    while pending:
        progress = False
        for gate_node, host in list(pending):
            # wait while the host claim sits in a gate cluster not yet placed
            if any(host in clusters[u] for u, _h in pending if u != gate_node):
                continue
            base = strand_of.get(host, (len(strand_of),))
            n_after[base] = n_after.get(base, 0) + 1
            key = base + (n_after[base],)
            for nid in clusters[gate_node]:
                if nid != hyp:
                    strand_of[nid] = key
            placed.add(gate_node)
            pending.remove((gate_node, host))
            progress = True
        if not progress:                    # gates gating each other: by id
            gate_node, host = min(pending, key=lambda p: natural_key(p[0]))
            key = strand_of.get(host, (len(strand_of),)) + (len(placed) + 1,)
            for nid in clusters[gate_node]:
                if nid != hyp:
                    strand_of[nid] = key
            placed.add(gate_node)
            pending.remove((gate_node, host))
    for n in graph["nodes"]:            # a claim no strand covers: last
        if n["id"] != hyp:
            strand_of.setdefault(n["id"], (len(graph["nodes"]),))
    strand_of.pop(hyp, None)
    return sorted(set(strand_of.values())), strand_of


def write_after(graph):
    """{claim: the claims that must be written before it} — what each
    claim's call is written AGAINST:
      - an edge is written at its NARRATOR (`narrators`), after the other
        endpoint: on the cause side every outcome before its causes, on
        the effect side every cause before its effects;
      - a gate claim after the narrator of the link it gates, so the gated
        link and both its ends are written by its turn;
      - a definition / conjunction: on the cause side the whole first, then
        each part (a part is written to fit the whole it defines); on the
        effect side the parts first, then the whole (a joint effect is
        written after its causes, closed over exactly them).
    The hypothesis is fixed input and never waits."""
    hyp = pf_core.hypothesis_id(graph["nodes"])
    down = pf_core.effect_side(graph)
    after = {n["id"]: set() for n in graph["nodes"]}
    for e in graph["edges"]:
        n = pf_core.narrator(e, down)
        other = e["target"] if n == e["source"] else e["source"]
        after[n].add(other)
        for gate_node in pf_core.edge_gates(e):
            if gate_node in after:
                after[gate_node].add(n)
    for g in graph.get("conjunctions") or []:
        for m in g["sources"]:
            if g["target"] in down:
                after[g["target"]].add(m)
            else:
                after[m].add(g["target"])
    for k in after:
        after[k].discard(k)
    after.pop(hyp, None)
    for v in after.values():
        v.discard(hyp)
    return after


def _hyp_distance(graph, hyp):
    """Undirected link distance of every claim from the hypothesis (gate
    links included: a gate claim is one step from the link it gates)."""
    nbr = {n["id"]: set() for n in graph["nodes"]}
    for e in _traversal_edges(graph):
        nbr[e["source"]].add(e["target"])
        nbr[e["target"]].add(e["source"])
    for e in graph["edges"]:
        for gate_node in pf_core.edge_gates(e):
            if gate_node in nbr:
                for x in (e["source"], e["target"]):
                    nbr[gate_node].add(x)
                    nbr[x].add(gate_node)
    dist, todo = {hyp: 0}, deque([hyp])
    while todo:
        x = todo.popleft()
        for y in nbr.get(x, ()):
            if y not in dist:
                dist[y] = dist[x] + 1
                todo.append(y)
    return dist


def claim_order(graph):
    """The order the claims are written in (stage 2's annotation, one claim
    per call; repairs and generation follow it too): the hypothesis first
    (fixed input), then one strand at a time — the cause strands, then the
    effect strands, each gate strand right after the strand it gates
    (`claim_strands`) — and inside a strand from the hypothesis outward.
    Every dependency of `write_after` holds across the whole graph (it
    can delay a claim past its strand); the strand order, the distance
    from the hypothesis and the id only break ties. Each claim's writer
    sees the whole case written so far."""
    hyp = pf_core.hypothesis_id(graph["nodes"])
    after = write_after(graph)
    _keys, strand_of = claim_strands(graph)
    dist = _hyp_distance(graph, hyp)
    far = len(graph["nodes"]) + 1

    def key(n):
        return (strand_of.get(n, (far,)), dist.get(n, far), natural_key(n), n)

    order = [hyp] if hyp is not None else []
    placed = set(order)
    waiting = {n: set(deps) - placed for n, deps in after.items()}
    ready = [key(n) for n, deps in waiting.items() if not deps]
    heapq.heapify(ready)
    users = {}
    for n, deps in waiting.items():
        for d in deps:
            users.setdefault(d, []).append(n)
    total = len(after) + len(order)
    while len(order) < total:
        if not ready:                       # a cycle (impossible in a DAG)
            rest = sorted((n for n in waiting if n not in placed), key=key)
            order += rest
            break
        n = heapq.heappop(ready)[-1]
        if n in placed:
            continue
        order.append(n)
        placed.add(n)
        for u in users.get(n, ()):
            waiting[u].discard(n)
            if not waiting[u] and u not in placed:
                heapq.heappush(ready, key(u))
    return order
