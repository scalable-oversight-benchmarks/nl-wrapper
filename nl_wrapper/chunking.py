"""
Chunk a BN into the units the annotation stage walks: a chunk is either a
d-separated *branch* into the hypothesis, or an *aside* (an undercutter's
own sub-argument). Chunks order the annotation calls (hypothesis outward)
and scope QC repairs; the per-node prompts themselves are built from the
graph and the case ledger in `annotate`, not from a chunk skeleton.

Built on pf_core (the package's d-separation and cone helpers).
"""
import re

from . import pf_core

_ROLE = {"hypothesis": "hypothesis", "axiomatic": "axiom", "ordinary": "premise",
         "conclusion": "conclusion"}


def _nat(nid):
    m = re.match(r"([a-zA-Z]*)(\d+)$", nid)
    return (m.group(1), int(m.group(2))) if m else (nid, 0)


def _traversal_edges(graph):
    """The graph's real edges PLUS one pseudo-edge per conjunction link
    (source -> target of each noisy-AND group), for structural traversal
    only — cones, parents/children, d-separation, chunk levels. Pseudo-edges
    carry no etype/lr and must never be narrated."""
    edges = list(graph["edges"])
    for c in graph.get("conjunctions") or []:
        edges += [{"source": s, "target": c["target"]} for s in c["sources"]]
    return edges


def _conj_clusters(conjunctions, hyp_id=None):
    """node id -> frozenset of nodes it must be co-owned with: a conjunction's
    sources AND its target form one atomic cluster (the target's proposition is
    a conditional over the member propositions, so they must be annotated in
    the same chunk, members first). The hypothesis is never pulled in — its
    proposition is the fixed hypothesis. Groups sharing a node are unioned
    (transitive closure)."""
    uf = {}

    def find(x):
        uf.setdefault(x, x)
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for c in conjunctions or []:
        # the hypothesis is never a cluster member — not as the whole, and
        # not as a PART either (pf's generator can make it a constituent of
        # a definitional effect); its proposition is fixed and its chunk solo
        nodes = [s for s in c["sources"] if s != hyp_id]
        if c["target"] != hyp_id:
            nodes.append(c["target"])
        if len(nodes) < 2:
            continue
        for s in nodes[1:]:
            a, b = find(nodes[0]), find(s)
            if a != b:
                uf[a] = b
    members = {}
    for x in uf:
        members.setdefault(find(x), set()).add(x)
    return {x: frozenset(m) for m in members.values() for x in m}


def evidence_cone(graph, head):
    """`head` plus every node with a directed path INTO it over feed edges
    (conjunction links included, undercutter links excluded — an inner
    undercutter's cluster is not part of the cone it attacks)."""
    edges = _traversal_edges(graph)
    all_ids = {n["id"] for n in graph["nodes"]}
    return pf_core.collect_branch_nids(head, edges, all_ids)


def undercutter_cluster(graph, uc):
    """The whole side-debate headed by undercutter `uc`: its evidence cone
    plus its effects and their co-causes (see pf_core.undercutter_cluster).
    This is the node set an undercutter strand covers."""
    return pf_core.undercutter_cluster(graph, uc)


_SIDE_ORDER = {"up": 0, "mixed": 1, "down": 2}


def cluster_strands(graph):
    """Strands from pf's `metadata.cluster` tags (ruling 2026-10-08): the
    generator grows each structure attached to the hypothesis as one
    closed cluster and tags every node with it — an integer tag for a
    main cluster (its causes of the hypothesis, their upstream cones, side
    outcomes, and any effects of the hypothesis grown in the same
    structure), "<cluster>.<i>" for a gate's closed sub-graph inside it.
    One strand per integer tag; gate sub-clusters are left out (they are
    minted as their own strands at annotation, as before). Returns None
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
        heads = sorted((cone & parents_h) | (cone & children_h), key=_nat)
        if not heads:
            heads = sorted(cone, key=_nat)
        up, down = bool(cone & parents_h), bool(cone & children_h)
        side = "up" if up and not down else "down" if down and not up else "mixed"
        out.append({"branch_id": min(heads, key=_nat), "heads": heads,
                    "cone": set(cone), "depth": len(cone), "side": side,
                    "cluster": tag})
    return sorted(out, key=lambda b: (_SIDE_ORDER[b["side"]], _nat(b["branch_id"])))


def top_level_branches(graph):
    """The hypothesis's strands, each as {branch_id (representative head),
    heads, cone (node ids), depth, side}. A document carrying pf's cluster
    tags defines them directly (`cluster_strands`); otherwise they are the
    d-separated groups: `side` is "up" for a CAUSE strand (a d-separated
    group of the hypothesis's parents with their upstream cones) and
    "down" for an EFFECT strand (a group of its children, d-separated
    given the hypothesis, with their effect cones — descendants plus the
    co-causes of those descendants). Cause strands come first. Used to
    assign each strand a sub-topic; finer chunk_graph may split a
    strand."""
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
        up.append({"branch_id": min(g, key=_nat),
                   "heads": sorted(g, key=_nat),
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
        down.append({"branch_id": min(g, key=_nat),
                     "heads": sorted(g, key=_nat),
                     "cone": cone, "depth": len(cone), "side": "down"})
    return (sorted(up, key=lambda b: _nat(b["branch_id"]))
            + sorted(down, key=lambda b: _nat(b["branch_id"])))


def narrators(graph):
    """{(source, target): narrating node id} for every real edge — the
    endpoint whose annotation call writes the edge's relation (see
    pf_core.narrator): the target for edges into the effect side, the
    source elsewhere."""
    down = pf_core.effect_side(graph)
    narr = {(e["source"], e["target"]): pf_core.narrator(e, down)
            for e in graph["edges"]}
    # conjunction / constitutive links are judged as (part, whole) pairs
    # too (the restatement gate's strict-pair rubric); their narrator is
    # the later-written member — on the cause side the PART (parts are
    # written after the whole they define), on the effect side the WHOLE
    # (a joint effect is written after its causes), see
    # annotate._own_order_combined
    for g in graph.get("conjunctions") or []:
        for s in g["sources"]:
            narr.setdefault((s, g["target"]),
                            g["target"] if g["target"] in down else s)
    return narr


# ---------------------------------------------------------------------------
# Chunk chunking — size-capped, d-separation-aware, undercutter-aware
# ---------------------------------------------------------------------------
#
# A *chunk* is a self-contained generation/extraction chunk built so that:
#   - it owns at most `max_size` nodes (their propositions + priors live here);
#   - a node's incoming d-separated branches that don't fit are SPLIT off at
#     the d-separation boundary into their own chunks, recursively (a large
#     branch becomes several ~max_size chunks feeding one another);
#   - an undercutter's HEAD claim is co-located as a boundary input in the
#     chunk that owns the edge it attacks, while the undercutter's OWN
#     sub-argument is a separate chunk (recursively chunked) — so deep nesting
#     yields more small chunks rather than one oversized chunk;
#   - the EFFECT side (the hypothesis's descendants and the co-causes of
#     those descendants) is chunked the same way, cone by cone, growing away
#     from the hypothesis.
#
# Chunk fields:
#   id          "c1", "c2", ...
#   kind        "main" | "gate" (a gate node's side-debate)
#   side        "up" (cause side: the hypothesis's ancestors and every
#               undercutter sub-argument) | "down" (effect side)
#   own         node ids owned here (sorted)      — prop + prior live here
#   inputs      boundary node ids owned elsewhere that this chunk's nodes
#               are linked to by edges NARRATED elsewhere (written after
#               this chunk): spun-off branch heads above a cause chunk, the
#               effects below an effect chunk, undercutter heads
#   targets     boundary node ids that this chunk's own edges are written
#               AGAINST (owned by an earlier chunk): the node(s) the head
#               feeds for a cause chunk, the cause(s) the head is an effect
#               of for an effect chunk; `target` is the first of them, None
#               for the hypothesis chunk and a bare undercutter chunk
#   head        the own node(s) narrating an edge to a `targets` node
#   gated_edge  (source, target) edge this chunk's head gates, or None
#   gatings     [(source, target, gate_id)] gate links narrated here
#
# The relations a chunk narrates are the edges whose NARRATOR is in `own`
# (pf_core.narrator: the target for an edge into the effect side, the
# source elsewhere — each node's call writes the edges that join it to
# already-written nodes); the undercuts listed here are narrated by the
# chunk owning the attacked edge's narrator.


def _dsep_partition(heads, edges, allowed, stop=None):
    """Group `heads` by upstream-cone overlap within `allowed` (cones never
    cross `stop`). Returns [(members:set, nodeset:set)] — one entry per
    d-separated branch, `nodeset` being the union of the members' cones."""
    heads = list(heads)
    cones = {h: pf_core._upstream_cone(h, edges, allowed, stop=stop)
             for h in heads}
    uf = {h: h for h in heads}

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for i in range(len(heads)):
        for j in range(i + 1, len(heads)):
            if cones[heads[i]] & cones[heads[j]]:
                a, b = find(heads[i]), find(heads[j])
                if a != b:
                    uf[a] = b
    groups = {}
    for h in heads:
        groups.setdefault(find(h), set()).add(h)
    return [(mem, set().union(*(cones[m] for m in mem)))
            for mem in groups.values()]


def annotate_dsep_branches(graph):
    """Attach to each node the number and sizes of the d-separated branches
    feeding it: node['dsep_in'] (count) and node['dsep_in_sizes'] (sorted
    branch cone sizes). A diagnostic/analysis helper (used by external
    scripts and tests); `chunk_graph` computes its splits independently."""
    edges = _traversal_edges(graph)     # conjunction links count as feeds
    all_ids = {n["id"] for n in graph["nodes"]}
    for n in graph["nodes"]:
        nid = n["id"]
        anc = pf_core._upstream_cone(nid, edges, all_ids) - {nid}
        parents = list({e["source"] for e in edges
                        if e["target"] == nid and e["source"] in anc})
        groups = _dsep_partition(parents, edges, anc, stop=nid) if parents else []
        sizes = sorted(len(ns) for _, ns in groups)
        n["dsep_in"] = len(sizes)
        n["dsep_in_sizes"] = sizes
    return graph


def chunk_graph(graph, max_size=5, min_size=3):
    """Return (hyp_id, chunks) under the size-capped chunk model above.

    Two passes:
      1. chunk at `max_size` (4-5 intended) — branches over the cap are split
         at d-separation boundaries, recursively; over-large single branches
         are size-split; undercutter sub-arguments become their own chunks;
         effect cones (below the hypothesis) are chunked after the cause
         side, growing away from the hypothesis.
         HYPOTHESIS is always placed in a chunk by itself.
      2. merge any chunk smaller than `min_size` into a real-edge-adjacent
         neighbour (smallest first, never into the hypothesis), so the floor is
         `min_size`; this can push a merged chunk ABOVE `max_size`. The hypothesis
         chunk and a truly bare undercutter (single node, no sub-argument and
         no real-edge neighbour) are the only sub-`min_size` chunks that can
         remain.
    """
    nodes, edges = graph["nodes"], graph["edges"]
    conjs = graph.get("conjunctions") or []
    # structural traversal sees conjunction links as feeds; `edges` (real,
    # narratable) is kept for undercut placement and finalize metadata.
    tedges = _traversal_edges(graph)
    all_ids = {n["id"] for n in nodes}
    hyp = next(n for n in nodes if n["ntype"] == "hypothesis")["id"]
    # a conjunction block (sources + target, hypothesis excepted) is an ATOMIC
    # annotation unit: the target's proposition is a conditional over the
    # member propositions, so one chunk must own the whole block.
    cluster = _conj_clusters(conjs, hyp)

    def claim_set(n):
        return cluster.get(n, frozenset((n,)))
    parents = {i: [] for i in all_ids}
    for e in tedges:
        if e["source"] in all_ids and e["target"] in all_ids:
            parents[e["target"]].append(e["source"])

    # level = longest path to a sink (no outgoing real edge): lower == closer
    # to a sink, used to nibble an over-large branch from its sink end first.
    children = {i: [] for i in all_ids}
    for e in tedges:
        if e["source"] in all_ids and e["target"] in all_ids:
            children[e["source"]].append(e["target"])
    _lvl = {}

    def level(n, stack=()):
        if n in _lvl:
            return _lvl[n]
        if n in stack:
            return 0
        ch = children[n]
        _lvl[n] = 0 if not ch else 1 + max(level(c, stack + (n,)) for c in ch)
        return _lvl[n]

    raw, claimed = [], set()

    # Growth adjacency: `nxt[n]` = the nodes a chunk grows into from n —
    # the nodes written AFTER n under hypothesis-outward order. On the
    # cause side that is n's parents; on the effect side it is the
    # neighbours farther from the hypothesis (effects below n and the
    # co-causes of n), see `_downstream_growth`. `lvl(n)` orders nibbling
    # of an over-large branch: lowest first = closest to the owned area.

    def cone_unowned(n, allowed, nxt):
        """n's growth cone within `allowed`, stopping at already-claimed
        nodes (which belong to other chunks and act as boundaries)."""
        seen, stack = set(), [n]
        while stack:
            x = stack.pop()
            if x in seen or x not in allowed or x in claimed:
                continue
            seen.add(x)
            for p in nxt.get(x, ()):
                if p in allowed and p not in claimed:
                    stack.append(p)
        return seen

    def frontier_branches(own, allowed, nxt):
        """The unclaimed growth nodes just beyond `own`, grouped into
        d-separated branches by unowned-cone overlap. Cones are expanded with
        conjunction-cluster co-parents (an atomic source set travels together),
        which also unions branches that share a cluster."""
        fr = sorted({p for nd in own for p in nxt.get(nd, ())
                     if p in allowed and p not in claimed}, key=_nat)

        def expanded_cone(p):
            cone = cone_unowned(p, allowed, nxt)
            for x in list(cone):
                cone |= {s for s in claim_set(x) if s not in claimed}
            return cone

        cones = {p: expanded_cone(p) for p in fr}
        uf = {p: p for p in fr}

        def find(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        for i in range(len(fr)):
            for j in range(i + 1, len(fr)):
                if cones[fr[i]] & cones[fr[j]]:
                    a, b = find(fr[i]), find(fr[j])
                    if a != b:
                        uf[a] = b
        groups = {}
        for p in fr:
            groups.setdefault(find(p), set()).add(p)
        return [(mem, set().union(*(cones[m] for m in mem)))
                for mem in groups.values()]

    def chunk_around(head, allowed, comp, solo=False, nxt=None, lvl=None):
        """Grow a chunk (<= max_size) from `head`: absorb whole d-separated
        branches that fit (smallest first); a branch LARGER than max_size is
        size-split (nibble its nearest nodes into this chunk, spin the rest);
        a branch that fits the cap but not the room is spun off WHOLE and
        recursively chunked. `solo` keeps `head` alone (used for the hypothesis). `comp`
        tags the chunk's component ("main", "down", or an undercutter id) so
        the merge pass never folds one undercutter's evidence into another
        chunk. A conjunction cluster is claimed atomically: starting or
        nibbling at any conjunct head claims the whole source set. `nxt` /
        `lvl` are the growth adjacency and nibble order (cause-side defaults:
        parents / distance to a sink)."""
        nxt = parents if nxt is None else nxt
        lvl = level if lvl is None else lvl
        own = {head} if solo else set(claim_set(head))
        claimed.update(own)
        while not solo and len(own) < max_size:
            branches = frontier_branches(own, allowed, nxt)
            if not branches:
                break
            room = max_size - len(own)
            fit = [b for b in branches if len(b[1]) <= room]
            if fit:                                   # absorb a whole branch
                _, nodeset = min(fit, key=lambda b: len(b[1]))
                claimed.update(nodeset)
                own |= nodeset
                continue
            big = [b for b in branches if len(b[1]) > max_size]
            if not big:                               # remaining branches all
                break                                 # fit the cap -> spin whole
            mem, _ = min(big, key=lambda b: len(b[1]))  # size-split smallest
            for nib in sorted(mem, key=lambda p: (lvl(p), _nat(p))):
                nib_set = {x for x in claim_set(nib) if x not in claimed}
                if nib_set and len(nib_set) <= room:  # cluster nibbles whole
                    claimed.update(nib_set)
                    own |= nib_set
                    break
            else:
                break     # no member (nor its atomic cluster) fits the room
        # spin remaining unclaimed growth nodes (each heads its own chunk)
        for nd in list(own):
            for p in nxt.get(nd, ()):
                if p in allowed and p not in own and p not in claimed:
                    chunk_around(p, allowed, comp=comp, nxt=nxt, lvl=lvl)
        raw.append({"own": set(own), "comp": comp})

    # main component (hypothesis forced solo) + its ancestors (incl. conjunction
    # feeds); undercutter cones are disconnected and handled separately below
    main_cone = pf_core._upstream_cone(hyp, tedges, all_ids)
    chunk_around(hyp, main_cone, comp="main", solo=True)

    # Effect side: one cone per d-separated (given the hypothesis) group of
    # the hypothesis's children, chunked outward from the hypothesis with
    # the mirrored growth adjacency.
    for g in pf_core.d_separated_child_groups(nodes, tedges, hyp):
        cone = set()
        for h in g:
            cone |= pf_core.downstream_cone(h, tedges, all_ids, hyp)
        nxt_d, dist = _downstream_growth(cone, hyp, parents, children)
        # heads first, then anything in the cone still unowned: a definitional
        # whole whose constituents straddle the hypothesis (one a cause, one an
        # effect) is claimed ATOMICALLY by the cause side, which took its
        # effect-side members with it and left THEIR effects orphaned (pf's
        # generator builds such wholes freely)
        for h in sorted(g, key=_nat) + sorted(cone, key=_nat):
            if h not in claimed:
                chunk_around(h, cone, comp="down", nxt=nxt_d,
                             lvl=lambda n, d=dist: d.get(n, 0))

    # Side effects: outcomes hanging off cause-side claims that are effects
    # of neither the hypothesis nor an undercutter (pf's generator grows
    # them freely). Each heads an effect cone of its own, grown away from
    # the cause it hangs off exactly like an effect cone off the hypothesis.
    for anchor, cone in pf_core.side_effect_cones(graph):
        nxt_d, dist = _downstream_growth(cone, anchor, parents, children)
        heads = [h for h in sorted(cone, key=_nat) if anchor in parents[h]]
        for h in heads + sorted(cone, key=_nat):
            if h not in claimed:
                chunk_around(h, cone, comp="down", nxt=nxt_d,
                             lvl=lambda n, d=dist: d.get(n, 0))

    def chunk_owning(n):
        return next((u for u in raw if n in u["own"]), None)

    # Undercutters: the head BELONGS to the chunk that narrates the attacked
    # edge — its NARRATOR's chunk (the source for a cause-side edge, the
    # target for an edge into the effect side). The hypothesis is never a
    # narrator, so it stays alone with no special case, and each attacked
    # edge and its undercut land in one chunk. The undercutter's
    # sub-argument is its own component feeding the head. Process in
    # dependency order so the host chunk (and, for nesting, the enclosing
    # sub-argument) already exists.
    down = pf_core.effect_side(graph)     # the hypothesis's AND undercutters' effects
    todo = [(e["source"], e["target"], uc) for e in edges
            for uc in pf_core.edge_gates(e)]
    progress = True
    while todo and progress:
        progress, deferred = False, []
        for s, t, u in todo:
            if u in claimed:
                continue
            host = chunk_owning(t if t in down else s)
            if host is None:                          # host chunk not formed yet
                deferred.append((s, t, u))
                continue
            # head co-located w/ edge; if u is also a conjunct head, its whole
            # atomic cluster moves with it
            added = {x for x in claim_set(u) if x not in claimed}
            host["own"].update(added)
            claimed.update(added)
            for x in added:
                # the side-debate on both sides of its head: the
                # sub-argument feeding x (grown upward, as any branch) and
                # x's own effects with their co-causes (grown away from x,
                # like an effect cone off the hypothesis)
                x_cone = pf_core.undercutter_cluster(graph, x)
                for p in parents[x]:                  # sub-argument feeds x
                    if p in x_cone and p not in claimed:
                        chunk_around(p, x_cone, comp=u)
                below = x_cone - pf_core._upstream_cone(x, tedges, all_ids)
                if below:
                    nxt_d, dist = _downstream_growth(below, x, parents, children)
                    for ch in sorted(children[x], key=_nat):
                        if ch in below and ch not in claimed:
                            chunk_around(ch, below, comp=u, nxt=nxt_d,
                                         lvl=lambda n, d=dist: d.get(n, 0))
            progress = True
        todo = deferred
    for s, t, u in todo:                              # cyclic fallback
        host = chunk_owning(s) or chunk_owning(t)
        if host is not None and u not in claimed:
            host["own"].add(u)
            claimed.add(u)

    chunks = _merge_small(raw, hyp, parents, children, min_size)
    return hyp, _finalize_chunks(chunks, edges, hyp, main_cone, conjs, down)


def _downstream_growth(cone, hyp_id, parents, children):
    """Growth adjacency for one effect cone: `nxt[n]` = n's neighbours in
    the cone (either edge direction) that lie FARTHER from the hypothesis,
    by undirected distance within the cone; `dist` is that distance (the
    nibble order). Effects below n and the co-causes of n are both
    "farther", so a chunk grows away from the hypothesis over both."""
    dist, frontier = {hyp_id: 0}, [hyp_id]
    while frontier:
        nxt_front = []
        for n in frontier:
            for m in parents[n] + children[n]:
                if m in cone and m not in dist:
                    dist[m] = dist[n] + 1
                    nxt_front.append(m)
        frontier = nxt_front
    nxt = {n: sorted({m for m in parents[n] + children[n]
                      if m in cone and dist.get(m, 0) > dist.get(n, 0)},
                     key=_nat)
           for n in cone}
    return nxt, dist


def _merge_small(raw, hyp_id, parents, children, min_size):
    """Fold every chunk smaller than `min_size` into a real-edge-adjacent
    neighbour of the SAME component (smallest first, never the hypothesis), so the chunk
    floor is `min_size`. Over-`max_size` merges are allowed."""
    chunks = [{"own": set(u["own"]), "comp": u["comp"]} for u in raw]
    hyp_idx = next(i for i, u in enumerate(chunks) if u["own"] == {hyp_id})

    def ownermap():
        return {n: i for i, u in enumerate(chunks) for n in u["own"]}

    def neighbours(i, om):
        nb = set()
        for n in chunks[i]["own"]:
            for x in parents[n] + children[n]:
                if x in om and om[x] != i \
                        and chunks[om[x]]["comp"] == chunks[i]["comp"]:
                    nb.add(om[x])
        return nb

    while True:
        om = ownermap()
        cands = sorted((i for i, u in enumerate(chunks)
                        if i != hyp_idx and 0 < len(u["own"]) < min_size),
                       key=lambda i: len(chunks[i]["own"]))
        merged = False
        for i in cands:
            nb = [j for j in neighbours(i, om) if j != hyp_idx]
            if nb:                               # prefer a same-component merge
                j = min(nb, key=lambda k: len(chunks[k]["own"]))
            else:
                # isolated tiny sub-argument: fold into the chunk owning its
                # head (comp == undercutter id); main chunks have no fallback
                comp = chunks[i]["comp"]
                j = om.get(comp) if comp not in ("main", "down") else None
                if j is None or j == i or j == hyp_idx:
                    continue
            chunks[j]["own"] |= chunks[i]["own"]
            chunks[i]["own"] = set()
            merged = True
            break
        if not merged:
            break
    return [u for u in chunks if u["own"]]


def _finalize_chunks(chunks, edges, hyp_id, main_cone, conjunctions=None,
                     down=None):
    """Recompute every chunk's metadata (inputs / head / targets / gatings /
    conjunctions) from the final `own` partition and assign stable ids
    (hypothesis first, then cause-side main chunks, then effect-side chunks,
    then undercutter sub-arguments). A chunk's kind comes from its
    component; an undercut is narrated by the chunk that OWNS the
    undercutter head (where the attacked edge now lives); a conjunction is
    narrated by the chunk that owns its (atomically co-owned) source set.
    `down` (the effect-side node ids) decides each edge's narrator."""
    down = down or set()
    chunks = sorted(chunks, key=lambda u: (
        0 if u["own"] == {hyp_id} else
        {"main": 1, "down": 2}.get(u["comp"], 3),
        min(_nat(n) for n in u["own"])))
    conjunctions = conjunctions or []
    out = []
    for idx, u in enumerate(chunks, 1):
        own = u["own"]
        inputs, heads, targets = set(), set(), set()
        for e in edges:
            s, t = e["source"], e["target"]
            if (s in own) == (t in own):
                continue
            narr = pf_core.narrator(e, down)
            other = t if narr == s else s
            if narr in own:              # written here, against `other`
                heads.add(narr)
                targets.add(other)
            else:                        # written elsewhere, after this chunk
                inputs.add(narr)
        # conjunction links count like edges for the boundary metadata: the
        # source-set-owning chunk heads into the target; the target's chunk
        # (when different) sees the sources as inputs.
        conj_here = []
        for c in conjunctions:
            srcs, t = c["sources"], c["target"]
            if any(s in own for s in srcs):
                conj_here.append(dict(c))
                if t not in own:
                    heads.update(s for s in srcs if s in own)
                    targets.add(t)
            if t in own:
                inputs.update(s for s in srcs if s not in own)
        gatings, gated_edges = [], []
        for e in edges:
            for uc in pf_core.edge_gates(e):
                if uc in own:                  # gate node co-located here
                    gatings.append((e["source"], e["target"], uc))
                    gated_edges.append((e["source"], e["target"]))
                    for x in (e["source"], e["target"]):
                        if x not in own:
                            inputs.add(x)
        targets = sorted(targets, key=_nat)
        out.append({"id": f"c{idx}", "comp": u["comp"],
                    "kind": ("main" if u["comp"] in ("main", "down")
                             else "gate"),
                    "side": "down" if u["comp"] == "down" else "up",
                    "own": sorted(own, key=_nat),
                    "inputs": sorted(inputs, key=_nat),
                    "head": sorted(heads, key=_nat),
                    "targets": targets,
                    "target": targets[0] if targets else None,
                    "gated_edge": gated_edges[0] if gated_edges else None,
                    "gatings": gatings,
                    "conjunctions": conj_here})
    return out
