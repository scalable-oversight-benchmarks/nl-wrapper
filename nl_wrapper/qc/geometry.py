"""The case's graph geometry the checks and the later stages read: which
claims are linked, which pairs the graph already models (`PairGeometry`),
gate families, co-parent sets, definitions' parts, the isolation contexts.
Nothing here judges text."""

from .. import calibration as C
from .. import pf_core
from ..pf_core import edge_gates as _edge_gates


def hypothesis_of(graph):
    return pf_core.hypothesis_id(graph.get("nodes") or [])


def claim_links(graph):
    """Every directed (parent, child) link between claims: each causal
    edge, each conjunction part -> its whole, and each gate -> the target
    of the edge it gates (the gate sits in that target's CPD). Reports are
    not skeleton nodes, so none appears."""
    links = [(e["source"], e["target"]) for e in graph["edges"]]
    for c in graph.get("conjunctions") or []:
        links += [(s, c["target"]) for s in c["sources"]]
    for e in graph["edges"]:
        for gate_node in _edge_gates(e):
            links.append((gate_node, e["target"]))
    return links


def evidence_geometry(props, graph):
    """The directed link structure the pair-exemption rules run on: `links`
    (every causal edge, conjunction links, gate links), `reach` (nodes
    downstream of each proposition), `anc` (each proposition's upstream
    subtree — anc[x] is every node with a directed path INTO x), and
    `conj_pairs` (members of one conjunction). A pair with a common
    ancestor is treated like a chain: shared upstream evidence licenses
    shared anchors — in A -> B -> C the pair (A, B) is exempt as a chain,
    while a collider A -> C <- B stays checked unless some D feeds both.

    A gate on the S -> T edge is a co-parent of T with S (it sits in T's
    CPD), so the link recorded is (G, T): G and S are marginally
    independent co-parents, nothing above G reaches S. Their sanctioned
    surface overlap (the gate must engage the gated inference's machinery)
    is carried by `gate_head_pairs`, and their independence is judged
    by the gate-family check.

    The geometry is the FULL DAG (D-28): the hypothesis is an
    ordinary node of it, so a cause of the hypothesis reaches every effect
    of the hypothesis, two effects of the hypothesis share it as an
    ancestor, and both kinds of pair are licensed — dependence through the
    hypothesis is modelled, like dependence through any other node. The
    hypothesis itself is never one of `props`, but it takes part in the
    reach and ancestry computation."""
    hyp = hypothesis_of(graph)
    links = claim_links(graph)
    conj_pairs = {frozenset((a, b)) for g in graph.get("conjunctions") or []
                  for a in g["sources"] for b in g["sources"] if a != b}

    fwd = {}
    for s, t in links:
        fwd.setdefault(s, set()).add(t)

    def _reach(a):
        out, stack = set(), [a]
        while stack:
            for y in fwd.get(stack.pop(), ()):
                if y not in out:
                    out.add(y)
                    stack.append(y)
        return out

    walk = set(props) | ({hyp} if hyp is not None else set())
    reach = {nid: _reach(nid) for nid in walk}
    anc = {nid: set() for nid in props}
    for m in walk:
        for x in reach[m]:
            if x in anc:
                anc[x].add(m)
    return links, reach, anc, conj_pairs


class PairGeometry:
    """The pair rules the judged cross-strand gates share, over the full
    DAG: `exempt(a, b)` — the pair is not this check's: its dependence is
    modelled by the graph (a directed path, a shared ancestor, one
    conjunction) or owned by another check (co-parents of one target: the
    co-parent check; a gate family: the gate-family check); `meet(a, b)` —
    the nearest node both reach (the shared outcome their strands act on),
    or None when nothing joins them; `side(n)` — the node's place relative to the hypothesis:
    "cause" (upstream), "effect" (downstream) or "aside" (neither: a
    co-cause of an effect, a side-outcome chain)."""

    def __init__(self, props, graph, hyp_id):
        self.hyp = hyp_id
        _l, self.reach, self.anc, self.conj = evidence_geometry(props, graph)
        self.gate_pairs = gate_head_pairs(graph)
        self.sib = set()
        tgt_sources = {}
        for e in graph["edges"]:
            tgt_sources.setdefault(e["target"], set()).add(e["source"])
        for c in graph.get("conjunctions") or []:
            tgt_sources.setdefault(c["target"], set()).update(c["sources"])
        for ss in tgt_sources.values():
            ss = sorted(ss)
            for i, x in enumerate(ss):
                for y in ss[i + 1:]:
                    self.sib.add(frozenset((x, y)))

    def exempt(self, a, b):
        p = frozenset((a, b))
        return (b in self.reach.get(a, ()) or a in self.reach.get(b, ())
                or p in self.conj or p in self.sib or p in self.gate_pairs
                or bool(self.anc.get(a, set()) & self.anc.get(b, set())))

    def meet(self, a, b):
        common = self.reach.get(a, set()) & self.reach.get(b, set())
        for m in common:
            if common - {m} <= self.reach.get(m, set()):
                return m
        return None

    def side(self, nid):
        if self.hyp is None or nid == self.hyp:
            return "aside"
        if self.hyp in self.reach.get(nid, ()):
            return "cause"
        if nid in self.reach.get(self.hyp, ()):
            return "effect"
        return "aside"


def pair_geometry(glossary, graph, hyp_id):
    props = {nid: "" for nid in glossary if nid != hyp_id}
    return PairGeometry(props, graph, hyp_id)


def gate_families(graph):
    """{(source, target): [gate node ids]} for every gated edge. The
    source and the edge's gate nodes are co-parents of the target (a gate
    picks the weight the edge carries, pf's `Gate`), so the family
    {source} + gate nodes must be MARGINALLY independent — the collider
    only opens once downstream claims are conditioned on, and that
    dependence is the modelled explaining-away."""
    return {(e["source"], e["target"]): sorted(gnodes, key=str)
            for e in graph["edges"]
            if (gnodes := _edge_gates(e))}


def gate_head_pairs(graph):
    """Pairs within one gate family — frozensets of (source,
    gate node) and (gate node, gate node) for each gated edge.
    These pairs must be marginally independent (the gate-family check judges
    that), but their TEXTS legitimately share surface anchors: an
    gate node voids one specific inference and cannot do so without
    naming that inference's instrument, session, or procedure. The anchor
    nets (`prop_variety`) therefore skip them —
    string overlap there is sanctioned engagement, not a leak."""
    out = set()
    for (s, _t), gnodes in gate_families(graph).items():
        members = [s, *gnodes]
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                out.add(frozenset((a, b)))
    return out


def gate_link_end_pairs(graph):
    """Frozensets (gate, source) and (gate, target) for every gated link:
    a gate names its link's own arrangements with the names the link's two
    ends use, so their shared names are by design (P2, D-44)."""
    return {frozenset((g, x)) for e in graph["edges"] for g in _edge_gates(e)
            for x in (e["source"], e["target"])}


def multi_parent_targets(graph):
    """{target_id: [source ids]} for every node fed by >= 2 causal edges
    and/or conjunction members."""
    parents = {}
    for e in graph["edges"]:
        parents.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        parents.setdefault(c["target"], []).extend(c["sources"])
    return {t: ss for t, ss in parents.items() if len(ss) >= 2}


def licensed_coparent_pairs(graph):
    """{target: {frozenset((a, b)), ...}} — for each multi-parent target, the
    source pairs whose correlation the graph ITSELF encodes and the co-parent
    gate must therefore not flag: pairs connected by a directed path (over
    every link, constitutive links included — a part and its whole are
    designed to be close) or sharing
    upstream evidence (a common ancestor). This is the same geometry rule
    `prop_variety` and the cluster check's geometry apply (see
    `evidence_geometry`). On a polytree it is empty; on loopy benchmark
    graphs it is most of what the gate used to flag — e.g. sources A and B
    of target T with an edge A -> B are a chain through T's evidence, not
    two parallel channels, and a judge applying the marginal test to them
    will (correctly, but irrelevantly) find them correlated."""
    ids = {e["source"] for e in graph["edges"]} | {e["target"] for e in graph["edges"]}
    for c in graph.get("conjunctions") or []:
        ids.update(c["sources"])
        ids.add(c["target"])
    props = {i: "" for i in ids}
    _links, reach, anc, _conj = evidence_geometry(props, graph)
    out = {}
    for t, ss in multi_parent_targets(graph).items():
        lic = set()
        ss = sorted(set(ss))
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                if (b in reach.get(a, set()) or a in reach.get(b, set())
                        or (anc.get(a, set()) & anc.get(b, set()))):
                    lic.add(frozenset((a, b)))
        if lic:
            out[t] = lic
    return out


def coparent_sets(graph):
    """The sets the co-parent check examines: multi_parent_targets MINUS each
    target's conjunction members, MINUS any set whose every source pair is
    structurally licensed (see `licensed_coparent_pairs`) — a set with no
    unlicensed pair has nothing left for the gate to judge. NoisyAnd
    antecedents are deliberately co-dependent parts of ONE deduction rule —
    the independent-channels rubric does not apply to them. (The blurb-level
    source-variety net keeps the full sets: conjunction members' PRIORS are
    separate revealable claims whose attestations must still be
    independent.)"""
    conj_members = {}
    for c in graph.get("conjunctions") or []:
        conj_members.setdefault(c["target"], set()).update(c["sources"])
    licensed = licensed_coparent_pairs(graph)
    out = {}
    for t, ss in multi_parent_targets(graph).items():
        keep = [s for s in ss if s not in conj_members.get(t, ())]
        if len(keep) < 2:
            continue
        lic = licensed.get(t, set())
        pairs = {frozenset((a, b)) for i, a in enumerate(keep)
                 for b in keep[i + 1:]}
        if pairs and pairs <= lic:
            continue
        out[t] = keep
    return out


def linked_claims(graph):
    """{node id: sorted ids of the claims linked to it} — the other end of
    every causal edge, the fellow members and target of every conjunction
    group, and for every gated edge the gate with both endpoints."""
    out = {}

    def _link(a, b):
        if a != b:
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)

    for e in graph["edges"]:
        _link(e["source"], e["target"])
        for g in _edge_gates(e):
            _link(g, e["source"])
            _link(g, e["target"])
    for c in graph.get("conjunctions") or []:
        members = [*c["sources"], c["target"]]
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                _link(a, b)
    return {k: sorted(v) for k, v in out.items()}


def part_geometry(graph, parts):
    """The designed overlap between the parts of one whole, which the
    definition check's overlap question allows: ({(a, b): [nearest common
    ancestor ids]} for each pair sharing an ancestor in the graph — nearest
    only, an ancestor of another common ancestor left out — and the
    (source, destination, middle claims) triples where one part reaches
    the other by a directed path — the middle claims of the shortest such
    path, empty for a direct link: a connector's claims, which the judge
    reads (D-137))."""
    ids = {n["id"] for n in graph.get("nodes") or []}
    _links, reach, anc, _conj = evidence_geometry({i: "" for i in ids}, graph)
    shared, linked = {}, []
    ps = sorted(parts)
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            if b in reach.get(a, set()):
                linked.append((a, b, _middle(graph, a, b)))
            elif a in reach.get(b, set()):
                linked.append((b, a, _middle(graph, b, a)))
            common = (anc.get(a, set()) & anc.get(b, set())) - set(ps)
            near = sorted(c for c in common
                          if not any(c in anc.get(o, set()) for o in common))
            if near:
                shared[(a, b)] = near
    return shared, linked


def _middle(graph, a, b):
    """The claims strictly between `a` and `b` on the shortest directed path
    from a to b (`claim_links`), as a tuple; () when a links b directly."""
    ch = {}
    for s, t in claim_links(graph):
        ch.setdefault(s, []).append(t)
    prev, todo = {a: None}, [a]
    while todo:
        x = todo.pop(0)
        for y in sorted(ch.get(x, ())):
            if y in prev:
                continue
            prev[y] = x
            if y == b:
                path = [y]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return tuple(path[::-1][1:-1])
            todo.append(y)
    return ()


def link_consistency_targets(graph, relations):
    """{outcome: [cause ids]} for every outcome with two or more written
    link accounts."""
    by_t = {}
    for e in graph["edges"]:
        if (e["source"], e["target"]) in relations:
            by_t.setdefault(e["target"], []).append(e["source"])
    return {t: sorted(ss) for t, ss in by_t.items() if len(ss) >= 2}


CAUSE_ORDER_GAP = 1

#: two causes are ranked only when the stronger link's factor is at least
#: this many times the weaker's (D-190): the scale's own border between
#: faint and weak, so a smaller gap is a faint difference, whatever bands
#: the two factors fall in (3.41 "moderate" against 4.20 "substantial" are
#: a band apart and a ratio of 1.23). Under calibration on the next runs.
CAUSE_ORDER_RATIO = 1.37


def link_strength(edge):
    """A causal link's strength as a number: the larger magnitude of its two
    q-corrected factors (up, down), or None without factors."""
    up, down = edge.get("up"), edge.get("down")
    if not up or not down or up == down:
        return None
    return max(max(f, 1 / f) for f in (float(up), float(down)))


def link_strength_band(edge):
    """A causal link's strength as the reader sees it: the higher band of
    its two q-corrected factors (up, down — the document's band words),
    or None without factors. (Not the odds ratio up / down = 2^w, the full
    weight, which named bands the document never shows: D-31.)"""
    mag = link_strength(edge)
    return None if mag is None else C.factor_bin_index(mag)[1]


def cause_order_pairs(graph):
    """{outcome: [(a, b, stronger)]} for every outcome with two or more
    causal parents whose strongest and weakest links are at least
    CAUSE_ORDER_GAP bands apart: each pair of its parents that far apart
    AND whose factors differ by at least CAUSE_ORDER_RATIO (two factors
    either side of a band border are near-level, not ranked), with the
    numerically stronger cause named; ids in sorted order, so the pair's
    listing never hints at the answer."""
    by_t, mags = {}, {}
    for e in graph["edges"]:
        b = link_strength_band(e)
        if b is not None:
            by_t.setdefault(e["target"], {})[e["source"]] = b
            mags[(e["source"], e["target"])] = link_strength(e)
    out = {}
    for t, bands in by_t.items():
        ids = sorted(bands)

        def apart(a, b, t=t):
            lo, hi = sorted((mags[(a, t)], mags[(b, t)]))
            return hi / lo >= CAUSE_ORDER_RATIO
        pairs = [(a, b, a if bands[a] > bands[b] else b)
                 for i, a in enumerate(ids) for b in ids[i + 1:]
                 if abs(bands[a] - bands[b]) >= CAUSE_ORDER_GAP and apart(a, b)]
        if pairs:
            out[t] = pairs
    return out


def _descendants(children, a):
    out, stack = set(), [a]
    while stack:
        for y in children.get(stack.pop(), ()):
            if y not in out:
                out.add(y)
                stack.append(y)
    return out


def isolation_ancestors(graph):
    """{claim id: sorted ancestor ids} over the claims (`claim_links`): a
    pair with one claim an ancestor of the other is judged only in the
    descendant's call, so a claim is re-judged whenever ANY ancestor's text
    changes — not only a parent's."""
    nodes = [n["id"] for n in graph["nodes"]]
    par = {n: set() for n in nodes}
    for s, t in claim_links(graph):
        if s in par and t in par and s != t:
            par[t].add(s)
    return {a: sorted(_descendants(par, a)) for a in nodes}


def isolation_contexts(graph):
    """{claim id: (held, unknown, targets)} over the claims (`claim_links`;
    reports are left out, so they stay unknown): `held` = the claim's
    parents, `unknown` = its descendants, `targets` = every other claim —
    neither a parent, nor a descendant, nor the claim itself. Each a
    sorted list. By the local Markov property the claim is independent of
    every target given its parents, whatever its descendants do. A claim
    with no targets is left out."""
    nodes = [n["id"] for n in graph["nodes"]]
    par, ch = {n: set() for n in nodes}, {n: set() for n in nodes}
    for s, t in claim_links(graph):
        if s in par and t in par and s != t:
            par[t].add(s)
            ch[s].add(t)
    out = {}
    for a in nodes:
        held, below = par[a], _descendants(ch, a)
        targets = [n for n in nodes if n != a and n not in held and n not in below]
        if targets:
            out[a] = (sorted(held), sorted(below), sorted(targets))
    return out


def gated_outcomes(graph):
    """{gate: [(source, target), …]}: every link each gate claim gates."""
    out = {}
    for e in graph["edges"]:
        for g in _edge_gates(e):
            out.setdefault(g, []).append((e["source"], e["target"]))
    return out


def claim_marks(graph, gates=True):
    """{claim id: its mark in a judge's list of the case's claims}: the
    question in dispute, and (`gates`) each gate with the link(s) it
    changes. Run-stable, so the lists stay in the cached prefix."""
    marks = {}
    if gates:
        marks = {g: " (a gate on " + " and ".join(f"the link {s} -> {t}" for s, t in links)
                    + ")" for g, links in gated_outcomes(graph).items()}
    hyp = hypothesis_of(graph)
    if hyp is not None:
        marks[hyp] = " (the question in dispute)"
    return marks


def claim_list(glossary, marks=None):
    """The lines of a judge's claim list: `  - <id><mark>: "<claim>"`."""
    from ..describe import quote
    marks = marks or {}
    return [f"  - {nid}{marks.get(nid, '')}: {quote(p)}" for nid, p in glossary.items()]


def chain_marks(graph, x):
    """{claim id: how the case's links connect it to claim `x`, beyond a
    direct link}: an ancestor or a descendant along a chain of links ("its
    link to it runs through m"), or another effect of one of `x`'s direct
    causes ("it and this claim both stem from c"). The claim-edit ties
    judge reads these: bearing along a drawn path is no tie (D-148).
    Shortest paths; ids in natural order."""
    from ..util import natural_key
    par, ch = {}, {}
    for s, t in claim_links(graph):
        if s != t:
            par.setdefault(t, set()).add(s)
            ch.setdefault(s, set()).add(t)

    def walk(nbrs):
        prev, todo = {x: None}, [x]
        while todo:
            n = todo.pop(0)
            for m in sorted(nbrs.get(n, ()), key=natural_key):
                if m not in prev:
                    prev[m] = n
                    todo.append(m)
        out = {}
        for m in prev:
            via, k = [], prev[m]
            while k is not None and k != x:
                via.append(k)
                k = prev[k]
            if via:
                out[m] = via[::-1]
        return out
    marks = {}
    for m, via in {**walk(ch), **walk(par)}.items():
        marks[m] = f" (its link to it runs through {', '.join(via)})"
    direct = par.get(x, set()) | ch.get(x, set())
    for c in sorted(par.get(x, ()), key=natural_key):
        for m in sorted(ch.get(c, ()), key=natural_key):
            if m != x and m not in direct and m not in marks:
                marks[m] = f" (it and this claim both stem from {c})"
    return marks
