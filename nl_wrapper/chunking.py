"""
Chunk a BN into its narrative chunks and describe each as a skeleton the
LLM stages consume.

A chunk is either a d-separated *branch* into Root, or an *aside* (an
undercutter's own sub-argument).  Each chunk's skeleton lists its nodes
(role + prior phrase) and the edges among them (direction + strength
phrase, strict / undercut markers), plus the boundary edge into Root, so
a stage prompt can situate the chunk without seeing the whole graph.

Built on pf_core (the package's d-separation and cone helpers) and
calibration (number -> phrase).
"""
import re

from . import calibration as C
from . import pf_core

_ROLE = {"root": "root", "axiomatic": "axiom", "ordinary": "premise",
         "conclusion": "conclusion"}


def _nat(nid):
    m = re.match(r"([a-zA-Z]*)(\d+)$", nid)
    return (m.group(1), int(m.group(2))) if m else (nid, 0)


def _edge_phrase(e):
    if C.is_strict(e):
        return "strict", None
    direction, word = C.lr_to_phrase(e["lr"])
    return direction, word


def _traversal_edges(graph):
    """The graph's real edges PLUS one pseudo-edge per conjunction link
    (source -> target of each noisy-AND group), for structural traversal
    only — cones, parents/children, d-separation, chunk levels. Pseudo-edges
    carry no etype/lr and must never be narrated."""
    edges = list(graph["edges"])
    for c in graph.get("conjunctions") or []:
        edges += [{"source": s, "target": c["target"]} for s in c["sources"]]
    return edges


def _conj_clusters(conjunctions, root_id=None):
    """node id -> frozenset of nodes it must be co-owned with: a conjunction's
    sources AND its target form one atomic cluster (the target's proposition is
    a conditional over the member propositions, so they must be annotated in
    the same chunk, members first). The root is never pulled in — its
    proposition is the fixed root claim. Groups sharing a node are unioned
    (transitive closure)."""
    uf = {}

    def find(x):
        uf.setdefault(x, x)
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    for c in conjunctions or []:
        nodes = list(c["sources"])
        if c["target"] != root_id:
            nodes.append(c["target"])
        for s in nodes[1:]:
            a, b = find(nodes[0]), find(s)
            if a != b:
                uf[a] = b
    members = {}
    for x in uf:
        members.setdefault(find(x), set()).add(x)
    return {x: frozenset(m) for m in members.values() for x in m}


def skeleton(graph, chunk, glossary=None, priors=True, numeric=False):
    """A compact textual skeleton of one CHUNK (from `chunk_graph`) for a prompt.

    The chunk OWNS `chunk["own"]` (their propositions + baselines live here) and
    narrates every edge whose SOURCE it owns — internal edges and the chunk's
    output edges to nodes owned elsewhere (named via the glossary). Undercuts
    are rendered inline under the edge they void; the undercutter head is one
    of this chunk's own claims.

    With `glossary` (node_id -> proposition) nodes are named by their
    propositions (story / extract time); without it, by id + role (annotate
    time, before propositions exist).

    `priors=False` omits node priors entirely, so the model sees only roles and
    the LR-based topology. Used at annotate time: a node's proposition must
    reflect the argument STRUCTURE, not its baseline likelihood.

    `numeric=True` adds the odds multiplier to each defeasible edge line
    ("moderate evidence -- if established, it multiplies the odds by roughly
    7x"), so the model calibrates to the actual LR, not just the band word.
    Used at annotate/reason time; the story writer path stays words-only.
    """
    nodes, edges = graph["nodes"], graph["edges"]
    nmap = {n["id"]: n for n in nodes}
    own = set(chunk["own"])
    uc_heads = {uc for _, _, uc in chunk.get("undercuts", [])}

    def name(nid):
        if glossary and nid in glossary:
            return f'"{glossary[nid]}"'
        n = nmap[nid]
        role = _ROLE[n["ntype"]]
        if not priors:
            return f'{nid} [{role}]'
        return f'{nid} [{role}, prior {C.prior_to_phrase(n.get("prior", 0.5))}]'

    lines = []
    # Channel 1: the owned claims. With priors, each carries its baseline
    # likelihood (writer time); without, only id + role (annotate time).
    # Premise/axiom = OBSERVATION; conclusion = INFERENCE.
    if priors:
        lines.append("Claims — give EACH its own baseline-likelihood sentence, "
                     "kept SEPARATE from any inference. A premise/axiom is an "
                     "OBSERVATION (something observed or on record); a "
                     "conclusion is an INFERENCE (a judgment derived from other "
                     "claims):")
    else:
        lines.append("Claims — each node's id and role. A premise/axiom is an "
                     "OBSERVATION (something observed or on record); a "
                     "conclusion is an INFERENCE (a judgment derived from the "
                     "claims that bear on it):")
    for nid in chunk["own"]:
        n = nmap[nid]
        role = _ROLE[n["ntype"]]
        ck = "OBSERVATION" if role in ("premise", "axiom") else "INFERENCE"
        uc = "  (this claim is an UNDERCUTTER — see its undercut note below)" \
            if nid in uc_heads else ""
        if glossary and nid in glossary:
            base = C.prior_to_phrase(n.get("prior", 0.5))
            lines.append(f'  - {ck} ({role}); on its own, {base}: '
                         f'"{glossary[nid]}"{uc}')
        else:
            lines.append(f"  - {name(nid)}  [{ck}]{uc}")

    # Channel 2: every edge whose SOURCE this chunk owns. The target may be
    # owned here or be a boundary node owned elsewhere (named via glossary).
    uc_by_edge = {(s, t): uc for s, t, uc in chunk.get("undercuts", [])}
    rel = ["Relationships — state each as its OWN sentence, separate from the "
           "baseline likelihoods above (each is one inference to convey):"
           if priors else
           "Relationships — how each claim bears on another (each is one "
           "inference):"]
    for e in edges:
        if e["source"] not in own:
            continue
        s, t = e["source"], e["target"]
        direction, word = _edge_phrase(e)
        if direction == "strict":
            rel.append(f"  - {name(s)} STRICTLY implies {name(t)}")
        else:
            verb = "supports" if direction == "support" else "argues against"
            strength = f"{word} evidence"
            if numeric:
                strength += (f" — if established, it "
                             f"{C.odds_phrase(e['lr'])}")
            rel.append(f"  - {name(s)} {verb} {name(t)} ({strength})")
        uc = e.get("undercutter_id") or uc_by_edge.get((s, t))
        if uc:
            rel.append(
                f"      UNDERCUT of the inference [{name(s)} -> {name(t)}]: "
                f"{name(uc)} is a separate conclusion that, if true, makes "
                f"THAT specific inference not apply — it voids the link (like "
                f"evidence ruled inadmissible). {name(uc)} does not itself "
                f"support or oppose {name(t)}.")
    if len(rel) > 1:
        lines.extend(rel)
    return "\n".join(lines)


def evidence_cone(graph, head):
    """`head` plus every node with a directed path INTO it over feed edges
    (conjunction links included, undercutter links excluded — an inner
    undercutter's cluster is not part of the cone it attacks)."""
    edges = _traversal_edges(graph)
    all_ids = {n["id"] for n in graph["nodes"]}
    return pf_core.collect_branch_nids(head, edges, all_ids)


def top_level_branches(graph):
    """The root's d-separated evidence strands (one per group), each as
    {branch_id (representative head), heads, cone (node ids), depth}. Used to
    assign each strand a sub-topic; finer chunk_graph may split a strand."""
    nodes = graph["nodes"]
    edges = _traversal_edges(graph)     # conjunction links count as feeds
    all_ids = {n["id"] for n in nodes}
    root = next(n for n in nodes if n["ntype"] == "root")["id"]
    out = []
    for g in pf_core.d_separated_branch_groups(nodes, edges, root):
        cone = set()
        for h in g:
            cone |= pf_core.collect_branch_nids(h, edges, all_ids)
        cone.discard(root)
        out.append({"branch_id": min(g, key=_nat),
                    "heads": sorted(g, key=_nat),
                    "cone": cone, "depth": len(cone)})
    return sorted(out, key=lambda b: _nat(b["branch_id"]))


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
#     yields more small chunks rather than one oversized chunk.
#
# Chunk fields:
#   id          "c1", "c2", ...
#   kind        "main" | "undercut"
#   own         node ids owned here (sorted)      — prop + prior live here
#   inputs      boundary node ids referenced but owned elsewhere: spun-off
#               branch heads + undercutter heads attacking this chunk's edges
#   target      the node this chunk's head feeds (owned by the parent chunk),
#               or None for the root chunk and undercutter roots
#   head        this chunk's head node id(s): the source(s) of the edge into
#               `target`
#   undercut_of (source, target) edge this chunk's head undercuts, or None
#   undercuts   [(source, target, undercutter_id)] undercuts narrated here
#
# The relations/undercuts a chunk narrates are derived (by `skeleton`/the
# stages) as the edges whose TARGET is in `own`, with sources drawn from
# `own + inputs`; plus the `head -> target` boundary edge.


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
    """Return (root_id, chunks) under the size-capped chunk model above.

    Two passes:
      1. chunk at `max_size` (4-5 intended) — branches over the cap are split
         at d-separation boundaries, recursively; over-large single branches
         are size-split; undercutter sub-arguments become their own chunks.
         ROOT is always placed in a chunk by itself.
      2. merge any chunk smaller than `min_size` into a real-edge-adjacent
         neighbour (smallest first, never into root), so the floor is
         `min_size`; this can push a merged chunk ABOVE `max_size`. The root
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
    root = next(n for n in nodes if n["ntype"] == "root")["id"]
    # a conjunction block (sources + target, root excepted) is an ATOMIC
    # annotation unit: the target's proposition is a conditional over the
    # member propositions, so one chunk must own the whole block.
    cluster = _conj_clusters(conjs, root)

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

    def cone_unowned(n, allowed):
        """n's upstream cone within `allowed`, stopping at already-claimed
        nodes (which belong to other chunks and act as boundaries)."""
        seen, stack = set(), [n]
        while stack:
            x = stack.pop()
            if x in seen or x not in allowed or x in claimed:
                continue
            seen.add(x)
            for p in parents[x]:
                if p in allowed and p not in claimed:
                    stack.append(p)
        return seen

    def frontier_branches(own, allowed):
        """The unclaimed parent nodes just above `own`, grouped into
        d-separated branches by unowned-cone overlap. Cones are expanded with
        conjunction-cluster siblings (an atomic source set travels together),
        which also unions branches that share a cluster."""
        fr = sorted({p for nd in own for p in parents[nd]
                     if p in allowed and p not in claimed}, key=_nat)

        def expanded_cone(p):
            cone = cone_unowned(p, allowed)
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

    def chunk_around(head, allowed, comp, solo=False):
        """Grow a chunk (<= max_size) from `head`: absorb whole d-separated
        branches that fit (smallest first); a branch LARGER than max_size is
        size-split (nibble its sink-end nodes into this chunk, spin the rest);
        a branch that fits the cap but not the room is spun off WHOLE and
        recursively chunked. `solo` keeps `head` alone (used for root). `comp`
        tags the chunk's component ("main" or an undercutter id) so the merge
        pass never folds one undercutter's evidence into another chunk. A
        conjunction cluster is claimed atomically: starting or nibbling at any
        conjunct head claims the whole source set."""
        own = {head} if solo else set(claim_set(head))
        claimed.update(own)
        while not solo and len(own) < max_size:
            branches = frontier_branches(own, allowed)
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
            for nib in sorted(mem, key=lambda p: (level(p), _nat(p))):
                nib_set = {x for x in claim_set(nib) if x not in claimed}
                if nib_set and len(nib_set) <= room:  # cluster nibbles whole
                    claimed.update(nib_set)
                    own |= nib_set
                    break
            else:
                break     # no member (nor its atomic cluster) fits the room
        # spin remaining unclaimed parents (each heads its own chunk)
        for nd in list(own):
            for p in parents[nd]:
                if p in allowed and p not in own and p not in claimed:
                    chunk_around(p, allowed, comp=comp)
        raw.append({"own": set(own), "comp": comp})

    # main component (root forced solo) + its ancestors (incl. conjunction
    # feeds); undercutter cones are disconnected and handled separately below
    main_cone = pf_core._upstream_cone(root, tedges, all_ids)
    chunk_around(root, main_cone, comp="main", solo=True)

    def chunk_owning(n):
        return next((u for u in raw if n in u["own"]), None)

    # Undercutters: the head BELONGS to the chunk that narrates the attacked
    # edge — its SOURCE's chunk (edges are narrated source-side). Since root has
    # no outgoing edge, the source is never root, so root stays alone with no
    # special case, and each attacked edge and its undercut land in one chunk.
    # The undercutter's sub-argument is its own component feeding the head.
    # Process in dependency order so the host chunk (and, for nesting, the
    # enclosing sub-argument) already exists.
    todo = [(e["source"], e["target"], e["undercutter_id"]) for e in edges
            if e.get("undercutter_id")]
    progress = True
    while todo and progress:
        progress, deferred = False, []
        for s, t, u in todo:
            if u in claimed:
                continue
            host = chunk_owning(s)
            if host is None:                          # host chunk not formed yet
                deferred.append((s, t, u))
                continue
            # head co-located w/ edge; if u is also a conjunct head, its whole
            # atomic cluster moves with it
            added = {x for x in claim_set(u) if x not in claimed}
            host["own"].update(added)
            claimed.update(added)
            for x in added:
                x_cone = pf_core._upstream_cone(x, tedges, all_ids)
                for p in parents[x]:                  # sub-argument feeds x
                    if p in x_cone and p not in claimed:
                        chunk_around(p, x_cone, comp=u)
            progress = True
        todo = deferred
    for s, t, u in todo:                              # cyclic fallback
        host = chunk_owning(s) or chunk_owning(t)
        if host is not None and u not in claimed:
            host["own"].add(u)
            claimed.add(u)

    chunks = _merge_small(raw, root, parents, children, min_size)
    return root, _finalize_chunks(chunks, edges, root, main_cone, conjs)


def _merge_small(raw, root_id, parents, children, min_size):
    """Fold every chunk smaller than `min_size` into a real-edge-adjacent
    neighbour of the SAME component (smallest first, never root), so the chunk
    floor is `min_size`. Over-`max_size` merges are allowed."""
    chunks = [{"own": set(u["own"]), "comp": u["comp"]} for u in raw]
    root_idx = next(i for i, u in enumerate(chunks) if u["own"] == {root_id})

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
                        if i != root_idx and 0 < len(u["own"]) < min_size),
                       key=lambda i: len(chunks[i]["own"]))
        merged = False
        for i in cands:
            nb = [j for j in neighbours(i, om) if j != root_idx]
            if nb:                               # prefer a same-component merge
                j = min(nb, key=lambda k: len(chunks[k]["own"]))
            else:
                # isolated tiny sub-argument: fold into the chunk owning its
                # head (comp == undercutter id); main chunks have no fallback
                comp = chunks[i]["comp"]
                j = om.get(comp) if comp != "main" else None
                if j is None or j == i or j == root_idx:
                    continue
            chunks[j]["own"] |= chunks[i]["own"]
            chunks[i]["own"] = set()
            merged = True
            break
        if not merged:
            break
    return [u for u in chunks if u["own"]]


def _finalize_chunks(chunks, edges, root_id, main_cone, conjunctions=None):
    """Recompute every chunk's metadata (inputs / head / targets / undercuts /
    conjunctions) from the final `own` partition and assign stable ids (root
    first, then main chunks, then undercutter sub-arguments). A chunk's kind
    comes from its component; an undercut is narrated by the chunk that OWNS
    the undercutter head (where the attacked edge now lives); a conjunction is
    narrated by the chunk that owns its (atomically co-owned) source set."""
    chunks = sorted(chunks, key=lambda u: (
        0 if u["own"] == {root_id} else (1 if u["comp"] == "main" else 2),
        min(_nat(n) for n in u["own"])))
    conjunctions = conjunctions or []
    out = []
    for idx, u in enumerate(chunks, 1):
        own = u["own"]
        inputs, heads, targets = set(), set(), set()
        for e in edges:
            s, t = e["source"], e["target"]
            if t in own and s not in own:
                inputs.add(s)
            if s in own and t not in own:
                heads.add(s)
                targets.add(t)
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
        undercuts, undercut_of = [], []
        for e in edges:
            uc = e.get("undercutter_id")
            if uc and uc in own:               # head co-located here
                undercuts.append((e["source"], e["target"], uc))
                undercut_of.append((e["source"], e["target"]))
                for x in (e["source"], e["target"]):
                    if x not in own:
                        inputs.add(x)
        targets = sorted(targets, key=_nat)
        out.append({"id": f"c{idx}", "comp": u["comp"],
                    "kind": "main" if u["comp"] == "main" else "undercut",
                    "own": sorted(own, key=_nat),
                    "inputs": sorted(inputs, key=_nat),
                    "head": sorted(heads, key=_nat),
                    "targets": targets,
                    "target": targets[0] if targets else None,
                    "undercut_of": undercut_of[0] if undercut_of else None,
                    "undercuts": undercuts,
                    "conjunctions": conj_here})
    return out
