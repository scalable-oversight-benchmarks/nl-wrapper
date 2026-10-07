# ruff: noqa: E501 — embedded SVG strings
"""Radial layout and SVG picture for probability-flow 1.2 (causal-graph)
decorations — probability-flow 0.x's argument renderer, ported.

The 0.x package (`probability_flow.visualization.layout` / `.image` on the
`feat/effect-cones` branch) drew an argument with the hypothesis at the
centre, every d-separated cause branch in its own angular sector with the
depth rings growing outward, the effect side in one arc at the bottom, a
force relaxation evening the spacing while the radius stays pinned to the
ring, an uncrossing pass over loop nodes, and edges bowed around any node
their chord would cross; an undercutter's arrow landed on the midpoint of
the drawn arc of the edge it attacked, and a conjunction's links ran into
the gate. That package has no 1.2 counterpart, so the algorithms live here,
over nl-wrapper's own graph dict, with the 1.2 structures in the roles the
0.x ones had:

- a GATE is drawn like an undercutter: the gate node rings with the
  modulated edge's source (it joins that branch's sector) and its dashed
  arrow lands on the midpoint of the modulated edge's drawn arc;
- a DEFINITIONAL node is a conclusion whose incoming links are its
  constituents (drawn dotted green into the whole, like the "&" links);
- EVIDENCE nodes are small squares placed just outside their claim, on the
  ray from the hub, and are not part of the layout proper;
- edges are coloured by the direction of their factors (blue promotes, red
  inhibits), gates purple, constitutive links green.

Only numpy is needed (no matplotlib): the picture is emitted as SVG with the
same hit-area ids `cg_viewer` wires (`hit:node:`, `hit:edge:`, `hit:gate:`,
`hit:conj:`, `hit:ev:`, `badge:hit:edge:`), so the page and panel are shared.
"""
import html
import math

import numpy as np

from . import pf_core

R_NODE = 0.80
_COLLIDE = 2.3
_EFFECT_ARC_CENTRE = 1.5 * np.pi
_CLEAR_BUFFER = 1.45
_CURVE_TRIES = (0.12, 0.2, 0.3, 0.42, 0.58, 0.75, 0.95)
PX_PER_UNIT = 46.0            # SVG pixels per data unit
EV_HALF = 0.34                # evidence square half-extent (data units)


# ── the layout graph ───────────────────────────────────────────────────────

def layout_links(gold):
    """The links the layout rings and groups along, as {"u", "v"} id pairs:
    causal edges, constitutive links (part -> whole), and — for a gate node
    that has no edge of its own into the graph — a layout-only link from the
    gate to the outcome of the edge it modulates (the role the undercut
    splice gave an undercutter: an input of the attacked target)."""
    links = [{"u": e["source"], "v": e["target"]} for e in gold["edges"]]
    for g in gold.get("conjunctions") or []:
        links += [{"u": s, "v": g["target"]} for s in g["sources"]]
    have = {(ln["u"], ln["v"]) for ln in links}
    for g in gold.get("gates") or []:
        if not any(u == g["node"] for u, _ in have):
            links.append({"u": g["node"], "v": g["target"], "gate_only": True})
            have.add((g["node"], g["target"]))
    return links


def _layers(nodes, edges):
    succ = {n: [] for n in nodes}
    for e in edges:
        succ[e["u"]].append(e["v"])
    layer = {}

    def depth(n, seen=()):
        if n not in layer:
            ss = succ.get(n, [])
            layer[n] = 0 if not ss else 1 + max(
                depth(s, seen + (n,)) for s in ss if s not in seen)
        return layer[n]

    for n in nodes:
        depth(n)
    return layer


def _depths(nodes, edges, target):
    """(depth, effect set, outward) around `target` — the 0.x rule: on the
    cause side the longest path INTO the target, on the effect side the
    longest path AWAY from it (edges oriented toward the endpoint farther
    from the target by undirected distance); nodes joined to the cause side
    elsewhere than at the target hang off their anchor's ring."""
    succ = {n: [] for n in nodes}
    pred = {n: [] for n in nodes}
    for e in edges:
        succ[e["u"]].append(e["v"])
        pred[e["v"]].append(e["u"])
    cause = {target}
    stack = [target]
    while stack:
        for p in pred[stack.pop()]:
            if p not in cause:
                cause.add(p)
                stack.append(p)
    cause_nodes = [n for n in nodes if n in cause]
    depth = dict(_layers(cause_nodes, [e for e in edges
                                       if e["u"] in cause and e["v"] in cause]))
    outward = {n: [p for p in pred[n] if p in cause] for n in cause_nodes}
    dist = {target: 0}
    frontier = [target]
    while frontier:
        nxt = []
        for n in frontier:
            for m in succ[n] + pred[n]:
                if m not in cause and m not in dist:
                    dist[m] = dist[n] + 1
                    nxt.append(m)
        frontier = nxt
    effect = set(dist) - {target}
    inward = {n: [] for n in effect}
    for n in effect:
        outward[n] = []
    for e in edges:
        u, v = e["u"], e["v"]
        if u not in effect and v not in effect:
            continue
        du, dv = dist.get(u, 0), dist.get(v, 0)
        near, far = (u, v) if du <= dv else (v, u)
        inward[far].append(near)
        if near in effect:
            outward[near].append(far)

    def eff_depth(n, seen=()):
        if depth.get(n) is None:
            depth[n] = 1 + max((eff_depth(m, seen + (n,)) if m in effect
                                and m not in seen else 0) for m in inward[n])
        return depth[n]

    for n in nodes:
        if n in effect:
            eff_depth(n)
    rest = {n for n in nodes if n not in cause and n not in effect}
    if rest:
        adist, frontier = {}, []
        for n in rest:
            for m in succ[n] + pred[n]:
                if m in cause and m != target:
                    adist[n] = 1
                    frontier.append(n)
                    outward[m].append(n)
                    break
        while frontier:
            nxt = []
            for n in frontier:
                for m in succ[n] + pred[n]:
                    if m in rest and m not in adist:
                        adist[m] = adist[n] + 1
                        nxt.append(m)
            frontier = nxt
        attached = set(adist)
        a_in = {n: [] for n in attached}
        for n in attached:
            outward[n] = []
        for e in edges:
            u, v = e["u"], e["v"]
            if u not in attached and v not in attached:
                continue
            du, dv = adist.get(u, 0), adist.get(v, 0)
            near, far = (u, v) if du <= dv else (v, u)
            if far in attached:
                a_in[far].append(near)
                if near in attached:
                    outward[near].append(far)

        def att_depth(n, seen=()):
            if depth.get(n) is None:
                depth[n] = 1 + max((att_depth(m, seen + (n,)) if m in attached
                                    and m not in seen else (depth.get(m) or 0))
                                   for m in a_in[n])
            return depth[n]

        for n in attached:
            att_depth(n)
        effect |= attached
    for n in nodes:
        if n not in cause and n not in effect:
            depth[n] = None
            outward[n] = list(pred[n])
    return depth, effect, outward


def _groups(gold, nodes, links, target):
    """(cause groups, effect groups), each {"heads": [...], "nodes": set} —
    the hypothesis's d-separated parent strands and child strands
    (pf_core), with a gate node merged into the group of the source it
    modulates (the undercut splice put an undercutter in its source's
    group)."""
    all_ids = set(nodes)
    ed = [{"source": ln["u"], "target": ln["v"]} for ln in links]
    nd = [{"id": n, "ntype": "hypothesis" if n == target else "ordinary"}
          for n in nodes]
    cause = []
    for g in pf_core.d_separated_branch_groups(nd, ed, target):
        cone = set()
        for h in g:
            cone |= pf_core.collect_branch_nids(h, ed, all_ids)
        cone.discard(target)
        cause.append({"heads": sorted(g), "nodes": cone})
    eff = []
    for g in pf_core.d_separated_child_groups(nd, ed, target):
        cone = set()
        for h in g:
            cone |= pf_core.downstream_cone(h, ed, all_ids, target)
        eff.append({"heads": sorted(g), "nodes": cone})
    # merge each gate into its modulated source's group
    for g in gold.get("gates") or []:
        src, gate = g["source"], g["node"]
        home = next((grp for grp in cause + eff if src in grp["nodes"]), None)
        mine = next((grp for grp in cause + eff if gate in grp["nodes"]), None)
        if home is None or mine is None or home is mine:
            continue
        home["nodes"] |= mine["nodes"]
        home["heads"] = sorted(set(home["heads"]) | set(mine["heads"]))
        (cause if mine in cause else eff).remove(mine)
    cause.sort(key=lambda g: min(g["nodes"]) if g["nodes"] else "")
    eff.sort(key=lambda g: min(g["nodes"]) if g["nodes"] else "")
    return cause, eff


def _radial_angles(nodes, cause, eff, outward, depth, gap_frac):
    def dfs_leaves(heads):
        seen, order = set(), []

        def rec(n):
            if n in seen:
                return
            seen.add(n)
            if not outward.get(n):
                order.append(n)
            else:
                for i in outward[n]:
                    rec(i)
        for p in heads:
            rec(p)
        return order

    cause = [(g, dfs_leaves(g["heads"])) for g in cause]
    cause = [(g, gl) for g, gl in cause if gl]
    eff = [(g, dfs_leaves(g["heads"])) for g in eff]
    eff = [(g, gl) for g, gl in eff if gl]
    if not cause and not eff:
        return {n: 2.0 * np.pi * i / max(1, len(nodes)) for i, n in enumerate(nodes)}
    ng = len(cause) + len(eff)
    total = sum(len(g["nodes"]) for g, _ in cause + eff) or 1
    gap = (gap_frac * 2 * np.pi / ng) if ng > 1 else 0.0
    span = 2 * np.pi - gap * ng
    leaf_angle = {}

    def place(block, cursor):
        for g, gl in block:
            width = span * (len(g["nodes"]) / total)
            m = max(1, len(gl))
            for k, leaf in enumerate(gl):
                leaf_angle[leaf] = cursor + width * ((k + 0.5) / m)
            cursor += width + gap
        return cursor

    if eff:
        eff_block = (span * sum(len(g["nodes"]) for g, _ in eff) / total
                     + gap * (len(eff) - 1))
        cursor = place(eff, _EFFECT_ARC_CENTRE - eff_block / 2.0)
        place(cause, cursor + gap)
    else:
        place(cause, gap / 2.0)
    ang = dict(leaf_angle)
    for n in sorted(nodes, key=lambda x: (-(depth.get(x) or 0), x)):
        if n in ang:
            continue
        ch = [ang[i] for i in outward.get(n, []) if i in ang]
        if ch:
            ang[n] = float(np.arctan2(sum(np.sin(c) for c in ch),
                                      sum(np.cos(c) for c in ch)))
        else:
            ang[n] = 2.0 * np.pi * nodes.index(n) / max(1, len(nodes))
    return ang


def _relax(pos, R, root_i, mod, k_anchor, *, iters, k_rep=2.2, k_coll=1.4):
    keep = R > 0
    pos0 = pos.copy()
    d_min = _COLLIDE * R_NODE
    for it in range(iters):
        diff = pos[:, None, :] - pos[None, :, :]
        d2 = (diff ** 2).sum(-1) + 1e-3
        d = np.sqrt(d2)
        mag = k_rep * mod / d2 + k_coll * np.maximum(0.0, d_min - d)
        np.fill_diagonal(mag, 0.0)
        disp = (mag[..., None] * diff / d[..., None]).sum(1)
        disp += k_anchor * (pos0 - pos)
        dv = disp * (0.1 * (1.0 - 0.8 * it / iters))
        dn = np.hypot(dv[:, 0], dv[:, 1]) + 1e-9
        pos = pos + dv * np.minimum(1.0, 0.5 / dn)[:, None]
        pos[root_i] = [0.0, 0.0]
        r = np.hypot(pos[:, 0], pos[:, 1]) + 1e-9
        pos[keep] = (pos[keep] / r[keep, None]) * R[keep, None]
    return pos


def _separate_ring(angles, tiebreak, g):
    n = len(angles)
    if n < 2:
        return list(angles)
    twopi = 2.0 * np.pi
    order = sorted(range(n), key=lambda i: (angles[i] % twopi, tiebreak[i]))
    a = [angles[order[k]] % twopi for k in range(n)]
    gaps = [(a[(k + 1) % n] - a[k]) % twopi for k in range(n)]
    if min(gaps) >= g - 1e-9:
        return list(angles)
    g = min(g, twopi / n)
    c = int(np.argmax(gaps))
    seq = [order[(c + 1 + k) % n] for k in range(n)]
    b = [angles[seq[0]] % twopi]
    for k in range(1, n):
        nxt = angles[seq[k]] % twopi
        while nxt < b[-1]:
            nxt += twopi
        b.append(nxt)
    lo = b[0]
    for _ in range(200):
        moved = 0.0
        for k in range(n - 1):
            d = g - (b[k + 1] - b[k])
            if d > 1e-12:
                b[k] -= d / 2.0
                b[k + 1] += d / 2.0
                moved = max(moved, d / 2.0)
        if b[0] < lo:
            sh = lo - b[0]
            b = [v + sh for v in b]
        if moved < 1e-9:
            break
    if (twopi - (b[-1] - b[0])) < g - 1e-9:
        b = [lo + k * g for k in range(n)]
    out = [0.0] * n
    for k, i in enumerate(seq):
        out[i] = b[k]
    return out


def _separate_rings(pos, R):
    rings = {}
    for i in range(len(R)):
        if R[i] > 0:
            rings.setdefault(round(float(R[i]), 6), []).append(i)
    for radius, members in rings.items():
        if len(members) < 2:
            continue
        angs = [float(np.arctan2(pos[i, 1], pos[i, 0])) for i in members]
        new = _separate_ring(angs, members, (2.3 * R_NODE) / radius)
        for i, a in zip(members, new):
            pos[i] = [radius * np.cos(a), radius * np.sin(a)]
    return pos


def _segs_cross(a, b, c, d):
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
    return ((ccw(c, d, a) > 0) != (ccw(c, d, b) > 0)
            and (ccw(a, b, c) > 0) != (ccw(a, b, d) > 0))


def _count_crossings(edges, pos):
    n = 0
    for i in range(len(edges)):
        u1, v1 = edges[i]
        for j in range(i + 1, len(edges)):
            u2, v2 = edges[j]
            if u1 in (u2, v2) or v1 in (u2, v2):
                continue
            if _segs_cross(pos[u1], pos[v1], pos[u2], pos[v2]):
                n += 1
    return n


def _uncross_loops(nodes, links, pos):
    inputs = {n: [] for n in nodes}
    consumers = {n: [] for n in nodes}
    for ln in links:
        inputs[ln["v"]].append(ln["u"])
        consumers[ln["u"]].append(ln["v"])
    if not any(len(inputs[n]) > 1 or len(consumers[n]) > 1 for n in nodes):
        return pos                                   # a polytree never crosses
    pos = dict(pos)
    edges = [(ln["u"], ln["v"]) for ln in links]

    def ang(n):
        return np.arctan2(pos[n][1], pos[n][0]) % (2 * np.pi)

    rings = {}
    for n in nodes:
        r = round(float(np.hypot(*pos[n])), 6)
        if r > 1e-9:
            rings.setdefault(r, []).append(n)
    loop_rings = sorted(r for r, mem in rings.items()
                        if any(len(consumers[n]) > 1 or len(inputs[n]) > 1
                               for n in mem))
    for _ in range(4):
        for r in loop_rings:
            mem = rings[r]
            if len(mem) < 2:
                continue
            slots = sorted(ang(n) for n in mem)

            def bary(n):
                nb = consumers[n] + inputs[n]
                if not nb:
                    return ang(n)
                return float(np.arctan2(sum(np.sin(ang(m)) for m in nb),
                                        sum(np.cos(ang(m)) for m in nb))) % (2 * np.pi)
            order = sorted(mem, key=lambda n: (bary(n), n))
            trial = dict(pos)
            for n, a in zip(order, slots):
                trial[n] = (r * np.cos(a), r * np.sin(a))
            if _count_crossings(edges, trial) < _count_crossings(edges, pos):
                pos = trial
    return pos


def radial_positions(gold, *, ring=2.9, relax=True, iters=500, gap_frac=0.22,
                     k_anchor=0.18, dsep_rep=1.8, uncross=True):
    """{node id: (x, y)} in data units, the hypothesis at the origin; plus
    one position per evidence node just outside its claim. Returns
    (positions, meta) where meta carries the depth rings and the effect
    set for the drawing."""
    target = gold.get("hypothesis")
    nodes = [n["id"] for n in gold["nodes"]]
    if target not in nodes:
        target = nodes[0]
    links = layout_links(gold)
    idx = {n: i for i, n in enumerate(nodes)}
    ring_of, effect, outward = _depths(nodes, links, target)
    layer = _layers(nodes, links)
    maxl = max((d for d in ring_of.values() if d is not None), default=0)
    depth = np.array([0.0 if n == target else
                      float(ring_of[n] if ring_of[n] is not None
                            else (layer[n] or maxl + 1)) for n in nodes])
    cause, eff = _groups(gold, nodes, links, target)
    ang = _radial_angles(nodes, cause, eff, outward, ring_of, gap_frac)
    R = depth * ring
    root_i = idx[target]
    pos = np.array([[R[idx[n]] * np.cos(ang[n]), R[idx[n]] * np.sin(ang[n])]
                    for n in nodes])
    pos[root_i] = [0.0, 0.0]
    groups = cause + eff
    ng = max(1, len(groups))
    anchor = k_anchor * (1.0 + 8.0 / ng ** 2)
    grp = np.full(len(nodes), -1)
    for gi, g in enumerate(groups):
        for n in g["nodes"]:
            if n in idx and grp[idx[n]] == -1:
                grp[idx[n]] = gi
    same = grp[:, None] == grp[None, :]
    known = (grp[:, None] >= 0) & (grp[None, :] >= 0)
    mod = np.where(known & ~same, dsep_rep, 1.0)
    if relax and len(nodes) > 1:
        pos = _relax(pos, R, root_i, mod, anchor, iters=iters)
    pos = _separate_rings(pos, R)
    out = {n: (float(pos[idx[n], 0]), float(pos[idx[n], 1])) for n in nodes}
    if uncross:
        out = _uncross_loops(nodes, links, out)
    # virtual evidence is not laid out as a node: it is drawn as a CHIP on
    # its claim (pf's own renderer's convention), so the picture is the
    # skeleton alone
    meta = {"depth": {n: ring_of.get(n) for n in nodes}, "effect": effect,
            "target": target, "links": links,
            "groups": [sorted(g["nodes"]) for g in groups]}
    return out, meta


# ── edge geometry (0.x port) ───────────────────────────────────────────────

def _boundary(center, toward, marker, r=R_NODE):
    dx, dy = toward[0] - center[0], toward[1] - center[1]
    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    t = r / max(abs(ux), abs(uy), 1e-9) if marker == "s" else r
    return (center[0] + ux * t, center[1] + uy * t)


def _ctrl_for_rad(start, end, rad):
    mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    dx, dy = end[0] - start[0], end[1] - start[1]
    return (mx + rad * dy, my - rad * dx)


def _bezier_point(start, ctrl, end, t):
    mt = 1.0 - t
    return (mt * mt * start[0] + 2 * mt * t * ctrl[0] + t * t * end[0],
            mt * mt * start[1] + 2 * mt * t * ctrl[1] + t * t * end[1])


def _curve_clearance(start, ctrl, end, obstacles):
    pts = [_bezier_point(start, ctrl, end, i / 18.0) for i in range(19)]
    best = math.inf
    for q, r in obstacles:
        d = min(math.hypot(q[0] - x, q[1] - y) for x, y in pts) / r
        if d < best:
            best = d
    return best


def _outward_rad(start, end, center):
    cx, cy = center
    dx, dy = end[0] - start[0], end[1] - start[1]
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return 0.0
    rA = math.hypot(start[0] - cx, start[1] - cy)
    rB = math.hypot(end[0] - cx, end[1] - cy)
    inner = min(rA, rB)
    t = min(1.0, max(0.0, ((cx - start[0]) * dx + (cy - start[1]) * dy) / L2))
    closest = math.hypot(start[0] + t * dx - cx, start[1] + t * dy - cy)
    if inner < 1e-6 or closest >= 0.82 * inner:
        return 0.0
    chord = math.sqrt(L2)
    mx, my = (start[0] + end[0]) / 2 - cx, (start[1] + end[1]) / 2 - cy
    rM = math.hypot(mx, my) or 1e-9
    align = (dy / chord * mx - dx / chord * my) / rM
    if abs(align) < 0.2:
        return 0.0
    return max(-0.9, min(0.9, 2.0 * (inner - rM) / (chord * align)))


def _route_rad(start, end, obstacles, *, buffer=_CLEAR_BUFFER, center=None):
    if center is not None:
        out = _outward_rad(start, end, center)
        if out != 0.0 and _curve_clearance(
                start, _ctrl_for_rad(start, end, out), end, obstacles) >= buffer * 0.9:
            return out
    if _curve_clearance(start, _ctrl_for_rad(start, end, 0.0), end, obstacles) >= buffer:
        return 0.0
    dx, dy = end[0] - start[0], end[1] - start[1]
    L2 = dx * dx + dy * dy or 1.0
    cross = 0.0
    for q, r in obstacles:
        t = ((q[0] - start[0]) * dx + (q[1] - start[1]) * dy) / L2
        if not (0.02 < t < 0.98):
            continue
        px, py = start[0] + t * dx, start[1] + t * dy
        if math.hypot(q[0] - px, q[1] - py) < buffer * r:
            cross += dx * (q[1] - start[1]) - dy * (q[0] - start[0])
    pref = 1.0 if cross >= 0 else -1.0
    best_rad, best_clear = 0.0, -math.inf
    for mag in _CURVE_TRIES:
        for sign in (pref, -pref):
            rad = mag * sign
            c = _curve_clearance(start, _ctrl_for_rad(start, end, rad), end, obstacles)
            if c >= buffer * 0.92:
                return rad
            if c > best_clear:
                best_clear, best_rad = c, rad
    return best_rad


def edge_geometries(nodes, edges, pos, marker_of, center=(0.0, 0.0)):
    """(edge, start, end, rad) per edge: node edges border to border, bowed
    clear of any node their chord would cross; an `attacks=(a, b)` edge (a
    gate) lands straight on the midpoint of the a->b edge's DRAWN arc."""
    geo, order = {}, []
    for e in edges:
        if "attacks" in e:
            continue
        cu, cv = pos[e["u"]], pos[e["v"]]
        start = _boundary(cu, cv, marker_of(e["u"]))
        end = _boundary(cv, cu, marker_of(e["v"]))
        gdx, gdy = start[0] - end[0], start[1] - end[1]
        gd = math.hypot(gdx, gdy) or 1.0
        end = (end[0] + gdx / gd * 0.06, end[1] + gdy / gd * 0.06)
        obstacles = [(pos[n], R_NODE) for n in nodes
                     if n != e["u"] and n != e["v"]]
        rad = _route_rad(start, end, obstacles, center=center)
        item = (e, start, end, rad)
        order.append(item)
        geo.setdefault((e["u"], e["v"]), item)
    out = []
    for e in edges:
        if "attacks" not in e:
            out.append(next(item for item in order if item[0] is e))
            continue
        a, b = e["attacks"]
        hit = geo.get((a, b))
        if hit is not None:
            _e, s0, e0, r0 = hit
            end = _bezier_point(s0, _ctrl_for_rad(s0, e0, r0), e0, 0.5)
        else:
            end = ((pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2)
        start = _boundary(pos[e["u"]], end, marker_of(e["u"]))
        out.append((e, start, end, 0.0))
    return out


# ── the 0.x matplotlib drawing, ported ─────────────────────────────────────
# `probability_flow.visualization.image.draw_layered` and the argument-level
# styles of `probability_flow.aspic.visualization.render_argument`, verbatim in
# spirit: serif labels fitted into the nodes, premise boxes / conclusion
# circles, LR-coloured edges on the coolwarm_r scale with a colourbar, the
# two-row legend, dotted purple undercut arrows landing on the attacked arc,
# amber "&" conjunction links. Here: roots are the premises (boxes), every
# node with parents a circle, a definitional node tinted, gates in the
# undercutter style, constitutive links in the conjunction style, evidence
# nodes as small boxes beside their claim.

X_IN_PER_UNIT = 0.62
FONT = 8.0
MIN_FONT = 3.6
DPI = 200
_NEUTRAL_EDGE = "#9aa0a6"
_PREMISE = "#cfe0ff"
_AXIOM = "#ffe6a8"
_CONCLUSION = "#ffffff"
_DEFINITIONAL = "#f6dcdc"      # the old noisy-AND tint
_HYPOTHESIS = "#fff3c4"
_EVIDENCE_FILL = "#f1f1ee"
_CHIP_IDLE = "#8a8f98"          # an instrument that has not fired (pf: GHOST ring)
_CHIP_TRUE = "#2b5fb3"          # fired, raising its claim
_CHIP_FALSE = "#b3302b"         # fired, lowering its claim


def evidence_chip(ev, observed):
    """(text, colour) of a claim's evidence chip — pf's renderer's
    convention: an idle instrument is a ring "○"; one that has fired shows
    which way it moved the claim and by how many bits ("▲ 1.6 b" /
    "▼ 0.8 b"), from the SIGN of the observed outcome's weight, never the
    outcome's name. `observed` is the recorded state (None = unobserved)."""
    if observed is None:
        return "○", _CHIP_IDLE
    p1, p0 = ev.get("p_if"), ev.get("p_if_not")
    if p1 is None or p0 is None:
        return ("▲" if observed else "▼"), (_CHIP_TRUE if observed else _CHIP_FALSE)
    positive = observed not in (False, 0)
    num, den = (p1, p0) if positive else (1.0 - p1, 1.0 - p0)
    if num <= 0 or den <= 0:
        bits = float("inf") if num > den else float("-inf")
    else:
        bits = math.log2(num / den)
    up = bits > 0
    glyph, colour = ("▲", _CHIP_TRUE) if up else ("▼", _CHIP_FALSE)
    mag = abs(bits)
    return (f"{glyph} {mag:.1f} b" if math.isfinite(mag) else f"{glyph} ∞"), colour
_GATE = {"color": "#7d3c98", "style": ":", "width": 1.6}
_CONSTITUTIVE = "#9c6a00"
_CONFIRMING = "#3b4cc0"
_DISCONFIRMING = "#b40426"
_SERIF = {"font.family": "serif",
          "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
          "mathtext.fontset": "dejavuserif"}
_CHAR_W, _LINE_H = 0.52, 1.2


def fmt(x):
    return f"{x:.3g}"


def _lr_colormap(lrs):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, to_hex
    logs = [math.log(lr) for lr in lrs if lr]
    if not logs:
        return (lambda lr: _NEUTRAL_EDGE), None
    m = max(abs(v) for v in logs) or 1.0
    cmap = plt.get_cmap("coolwarm_r")
    norm = Normalize(vmin=-m, vmax=m)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return (lambda lr: to_hex(cmap(norm(math.log(lr))))), sm


def _geometric_ticks(m):
    ln2 = math.log(2)
    kmax = int(math.floor(m / ln2 + 1e-9))
    if kmax == 0:
        return [-m, 0.0, m], [fmt(math.exp(-m)), "1", fmt(math.exp(m))]
    ks = range(-kmax, kmax + 1)
    return ([k * ln2 for k in ks],
            ["1" if k == 0 else (f"1/{2 ** -k}" if k < 0 else f"{2 ** k}") for k in ks])


def lr_colorbar_spec(lrs):
    _, sm = _lr_colormap(lrs)
    if sm is None:
        return None
    m = max(abs(math.log(lr)) for lr in lrs if lr)
    ticks, ticklabels = _geometric_ticks(m)
    return {"sm": sm, "ticks": ticks, "ticklabels": ticklabels,
            "label": "odds ratio (up / down)", "top": "promotes", "bottom": "inhibits"}


def _legend_handle(entry):
    from matplotlib.lines import Line2D
    if entry is None:
        return Line2D([], [], linestyle="none", marker="", label=" ")
    label, st = entry
    if "marker" in st:
        return Line2D([0], [0], marker=st["marker"], linestyle="none",
                      markerfacecolor=st["fill"], markeredgecolor="#333333",
                      markersize=11, label=label)
    return Line2D([0], [0], color=st["color"], linestyle=st.get("linestyle", "-"),
                  lw=2.4, label=label)


def _node_pt_radius(ax, fig, x, y, r=R_NODE):
    (x0, _), (x1, _) = ax.transData.transform([(x, y), (x + r, y)])
    return abs(x1 - x0) * 72.0 / float(fig.dpi)


def _split_label(text):
    lines = text.split("\n")
    if len(lines) >= 2 and "=" in lines[-1]:
        return "\n".join(lines[:-1]), lines[-1]
    return text, ""


def _wrap_to(name, cols):
    import textwrap
    name = name.replace("->", " → ").replace("/", " / ")
    return textwrap.fill(name, max(4, cols), break_long_words=False).split("\n")


def _fit_label(ax, fig, x, y, text, is_box, r=R_NODE, font=FONT):
    name, belief = _split_label(text)
    half = _node_pt_radius(ax, fig, x, y, r) * (0.92 if is_box else 0.74)
    extra = 1 if belief else 0
    f = font
    while f >= MIN_FONT - 1e-9:
        cols = max(4, int(2 * half / (_CHAR_W * f)))
        lines = _wrap_to(name, cols)
        widest = max((len(s) for s in lines + ([belief] if belief else [])), default=0)
        if ((len(lines) + extra) * _LINE_H * f <= 2 * half
                and widest * _CHAR_W * f <= 2 * half):
            break
        f -= 0.5
    else:
        f = MIN_FONT
        cols = max(4, int(2 * half / (_CHAR_W * f)))
        rows = max(1, int(2 * half / (_LINE_H * f)) - extra)
        lines = _wrap_to(name, cols)
        if len(lines) > rows:
            lines = lines[:rows]
            lines[-1] = lines[-1][:cols - 1].rstrip() + "…"
    return "\n".join(lines + ([belief] if belief else [])), f


def _arrow(ax, start, end, *, color, linestyle, lw, rad=0.0):
    from matplotlib.patches import FancyArrowPatch
    if linestyle in ("-", "solid", None):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                     shrinkA=0, shrinkB=0, lw=lw, color=color,
                                     connectionstyle=f"arc3,rad={rad}", zorder=1))
        return
    dx, dy = end[0] - start[0], end[1] - start[1]
    dist = math.hypot(dx, dy) or 1.0
    ux, uy = dx / dist, dy / dist
    head = min(0.34, dist * 0.4)
    back = (end[0] - ux * head, end[1] - uy * head)
    ax.add_patch(FancyArrowPatch(start, back, arrowstyle="-", linestyle=linestyle,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=1))
    ax.add_patch(FancyArrowPatch(back, end, arrowstyle="-|>", mutation_scale=15,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=1))


def _argument_edges(gold, color_for_or):
    """The drawable edges in the 0.x shape ({u, v, label, color, style,
    width} or attacks=(a, b)): causal edges coloured by their odds ratio,
    gates dotted purple onto the modulated edge, constitutive links amber
    with the operator symbol on the first."""
    gated_sources = {(g["source"], g["target"]) for g in gold.get("gates") or []}
    edges = []
    for e in gold["edges"]:
        up, down = e.get("up"), e.get("down")
        oratio = (up / down) if (up and down) else e.get("lr")
        edict = {"u": e["source"], "v": e["target"], "id": e["id"], "kind": "causal",
                 "label": "" if oratio is None else f"or={fmt(oratio)}",
                 "color": color_for_or(oratio) if oratio else _NEUTRAL_EDGE,
                 "style": "-" if oratio else "--", "width": 2.0 if oratio else 1.4}
        if (e["source"], e["target"]) in gated_sources:
            edict["label_pos"] = 0.25           # off the gate's landing point
        edges.append(edict)
    for g in gold.get("gates") or []:
        edges.append({"u": g["node"], "v": g["target"], "kind": "gate",
                      "attacks": (g["source"], g["target"]),
                      "key": f"{g['node']}|{g['source']}->{g['target']}", **_GATE})
    for grp in gold.get("conjunctions") or []:
        sym = "∨" if grp.get("operator") == "or" else "&"
        head = sym if not grp.get("leak") else f"{sym} leak={fmt(grp['leak'])}"
        for i, s in enumerate(grp["sources"]):
            edges.append({"u": s, "v": grp["target"], "kind": "conj",
                          "key": f"{s}->{grp['target']}",
                          "label": head if i == 0 else sym,
                          "color": _CONSTITUTIVE, "style": "-", "width": 2.0})
    return edges


def _legend_rows(gold):
    kinds = {n.get("kind") for n in gold["nodes"]}
    node_row = []
    if "root" in kinds:
        node_row.append(("root (prior)", {"marker": "s", "fill": _PREMISE}))
    if any(n.get("ntype") == "axiomatic" for n in gold["nodes"]):
        node_row.append(("axiom", {"marker": "s", "fill": _AXIOM}))
    node_row.append(("hypothesis", {"marker": "o", "fill": _HYPOTHESIS}))
    if "additive" in kinds:
        node_row.append(("claim", {"marker": "o", "fill": _CONCLUSION}))
    if "definitional" in kinds:
        node_row.append(("definitional", {"marker": "o", "fill": _DEFINITIONAL}))
    if gold.get("evidence"):
        node_row.append(("evidence chip ○ / ▲▼ bits", {"marker": "s", "fill": "#ffffff"}))
    edge_row = []
    ups = [(e.get("up"), e.get("down")) for e in gold["edges"]]
    if any(u is not None and d is not None and u > d for u, d in ups):
        edge_row.append(("promotes", {"color": _CONFIRMING, "linestyle": "-"}))
    if any(u is not None and d is not None and u < d for u, d in ups):
        edge_row.append(("inhibits", {"color": _DISCONFIRMING, "linestyle": "-"}))
    if gold.get("gates"):
        edge_row.append(("gate", {"color": _GATE["color"], "linestyle": ":"}))
    if gold.get("conjunctions"):
        edge_row.append(("constitutive (& / ∨)", {"color": _CONSTITUTIVE,
                                                   "linestyle": "-"}))
    return [r for r in (node_row, edge_row) if r]


def render_figure(gold, data, pos, meta, *, title=None, legend=True, colorbar=True,
                  font=FONT):
    """The 0.x picture as a matplotlib Axes: nodes, routed edges, labels,
    legend, colourbar — plus invisible hit areas (gid-tagged) over every
    node, edge, gate, constitutive link and evidence node, and the eNN
    badges. Returns (ax, geometries)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

    hyp = meta["target"]
    kind = {n["id"]: n.get("kind") for n in gold["nodes"]}
    ntype = {n["id"]: n.get("ntype") for n in gold["nodes"]}
    skel = [n["id"] for n in gold["nodes"]]
    ev_by_claim = gold.get("evidence") or {}

    def marker_of(n):
        return "s" if kind.get(n) == "root" else "o"

    def color_of(n):
        if n == hyp:
            return _HYPOTHESIS
        if ntype.get(n) == "axiomatic":
            return _AXIOM
        if kind.get(n) == "root":
            return _PREMISE
        if kind.get(n) == "definitional":
            return _DEFINITIONAL
        return _CONCLUSION

    def label_of(n):
        node = next(x for x in gold["nodes"] if x["id"] == n)
        name = n
        p = node.get("prior")
        if p is None:
            return name
        return f"{name}\n{'prior' if kind.get(n) == 'root' else 'start'}={fmt(float(p))}"

    ors = [(e["up"] / e["down"]) for e in gold["edges"]
           if e.get("up") and e.get("down")]
    color_for_or, _ = _lr_colormap(ors)
    edges = _argument_edges(gold, color_for_or)
    geoms = edge_geometries(skel, edges, pos, marker_of)

    with plt.rc_context(_SERIF):
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        w = max(6.0, (max(xs) - min(xs) + 2 * R_NODE + 1.6) * X_IN_PER_UNIT)
        h = max(4.5, (max(ys) - min(ys) + 2 * R_NODE + 1.6) * X_IN_PER_UNIT)
        _, ax = plt.subplots(figsize=(w, h))
        fig = ax.figure
        ax.set_aspect("equal")
        pad = R_NODE + 0.28
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.axis("off")
        fig.canvas.draw()

        for e, start, end, rad in geoms:
            _arrow(ax, start, end, color=e.get("color", _NEUTRAL_EDGE),
                   linestyle=e.get("style", "-"), lw=e.get("width", 1.7), rad=rad)
            if e.get("label"):
                f = e.get("label_pos", 0.5)
                mx, my = _bezier_point(start, _ctrl_for_rad(start, end, rad), end, f)
                ax.text(mx, my, e["label"], fontsize=font - 1, ha="center", va="center",
                        zorder=3, bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                            ec="none", alpha=0.85))

        for n in skel:
            x, y = pos[n]
            ec, lw = ("#8a6400", 2.0) if n == hyp else ("#333333", 1.1)
            if kind.get(n) == "definitional":
                ec = _CONSTITUTIVE
            if marker_of(n) == "s":
                ax.add_patch(FancyBboxPatch(
                    (x - R_NODE, y - R_NODE), 2 * R_NODE, 2 * R_NODE,
                    boxstyle="round,pad=0,rounding_size=0.14", fc=color_of(n),
                    ec=ec, lw=lw, zorder=2))
            else:
                ax.add_patch(Circle((x, y), R_NODE, fc=color_of(n), ec=ec, lw=lw,
                                    zorder=2))
            txt, fsz = _fit_label(ax, fig, x, y, label_of(n), marker_of(n) == "s",
                                  font=font)
            ax.text(x, y, txt, fontsize=fsz, ha="center", va="center", zorder=4)
            # hit area
            r = R_NODE * 1.12
            if marker_of(n) == "s":
                ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc="none",
                                       ec="none", zorder=9, gid=f"hit:node:{n}"))
            else:
                ax.add_patch(Circle((x, y), r, fc="none", ec="none", zorder=9,
                                    gid=f"hit:node:{n}"))

        # virtual evidence as a CHIP on the claim's upper-right shoulder (pf's
        # renderer's convention): a ring while the instrument is idle, the
        # direction and bits once it has fired; the chip is the click target
        ev_data = (data or {}).get("evidence") or {}
        for nid, ev in ev_by_claim.items():
            if nid not in pos:
                continue
            x, y = pos[nid]
            observed = (ev_data.get(ev["id"]) or {}).get("observed", ev.get("observed"))
            text, colour = evidence_chip(ev, observed)
            cx, cy = x + R_NODE * 0.70, y + R_NODE * 0.80
            ax.text(cx, cy, text, fontsize=font - 2.2, ha="center", va="center",
                    color=colour, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=colour,
                              lw=1.0, alpha=1.0))
            hw = 0.075 * max(1, len(text)) + 0.16
            hh = 0.26
            ax.add_patch(Rectangle((cx - hw, cy - hh), 2 * hw, 2 * hh, fc="none",
                                   ec="none", zorder=9, gid=f"hit:ev:{ev['id']}"))

        # edge hit curves + badges
        def _hit(gid, start, end, rad, badge=None, badge_at=0.72):
            ctrl = _ctrl_for_rad(start, end, rad)
            pts = [_bezier_point(start, ctrl, end, t / 24) for t in range(25)]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=9, alpha=0.0,
                    solid_capstyle="round", zorder=8, gid=gid)
            if badge:
                bx, by = _bezier_point(start, ctrl, end, badge_at)
                ax.text(bx, by, badge, fontsize=4.6, ha="center", va="center",
                        zorder=11, color="#1a1a1a", gid=f"badge:{gid}",
                        bbox=dict(boxstyle="round,pad=0.16", fc="#fff7d6",
                                  ec="#c9a227", lw=0.5))

        gated = {(g["source"], g["target"]) for g in gold.get("gates") or []}
        for e, start, end, rad in geoms:
            if e["kind"] == "causal":
                f = 0.6 if (e["u"], e["v"]) in gated else 0.72
                _hit(f"hit:edge:{e['id']}", start, end, rad, e["id"], f)
            elif e["kind"] == "gate":
                _hit(f"hit:gate:{e['key']}", start, end, rad)
            else:
                _hit(f"hit:conj:{e['key']}", start, end, rad)

        if title:
            ax.set_title(title, fontsize=font + 5, pad=3)
        if colorbar and ors:
            spec = lr_colorbar_spec(ors)
            cb = fig.colorbar(spec["sm"], ax=ax, fraction=0.04, pad=0.08)
            cb.set_ticks(spec["ticks"])
            cb.set_ticklabels(spec["ticklabels"])
            cb.set_label(spec["label"], fontsize=9)
            cb.ax.tick_params(labelsize=8)
            cb.ax.set_title(spec["top"], fontsize=8.5, pad=5)
            cb.ax.text(0.5, -0.025, spec["bottom"], transform=cb.ax.transAxes,
                       ha="center", va="top", fontsize=8.5)
        if legend:
            rows = _legend_rows(gold)
            ncol = max(len(r) for r in rows)
            order = [(rows[r][c] if c < len(rows[r]) else None)
                     for c in range(ncol) for r in range(len(rows))]
            ax.legend(handles=[_legend_handle(e) for e in order],
                      loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=ncol,
                      fontsize=9, framealpha=0.92, borderpad=0.5, columnspacing=1.4,
                      handletextpad=0.4, labelspacing=0.5)
    return ax, geoms


def render_matplotlib_svg(gold, data, pos, meta, title=None):
    """The 0.x-style picture as responsive SVG text with hit-area ids (the
    way the 0.x viewer inlined the renderer's figure)."""
    import io
    import re

    import matplotlib.pyplot as plt
    ax, _ = render_figure(gold, data, pos, meta, title=title)
    buf = io.StringIO()
    ax.figure.savefig(buf, format="svg", dpi=DPI, bbox_inches="tight")
    plt.close(ax.figure)
    svg = buf.getvalue()
    svg = svg[svg.index("<svg"):]
    head_end = svg.index(">")
    head = re.sub(r'\s(width|height)="[^"]*"', "", svg[:head_end])
    head += ' id="graph-svg" preserveAspectRatio="xMidYMid meet"'
    return head + svg[head_end:]


# ── plain SVG (no matplotlib) ──────────────────────────────────────────────

def _esc(s):
    return html.escape(str(s), quote=True)


def render_svg(gold, data, pos, meta):
    """The radial picture as SVG text with cg_viewer's hit-area ids."""
    hyp = meta["target"]
    kind = {n["id"]: n.get("kind") for n in gold["nodes"]}
    skel = [n["id"] for n in gold["nodes"]]
    ev_ids = {ev["id"] for ev in (gold.get("evidence") or {}).values()}

    def marker_of(n):
        return "s" if kind.get(n) == "root" else "o"

    # drawable edges in the 0.x shape
    edges = []
    for e in gold["edges"]:
        edges.append({"u": e["source"], "v": e["target"], "id": e["id"],
                      "kind": "causal", "up": e.get("up"), "down": e.get("down")})
    for g in gold.get("conjunctions") or []:
        for s in g["sources"]:
            edges.append({"u": s, "v": g["target"], "kind": "conj",
                          "key": f"{s}->{g['target']}"})
    for g in gold.get("gates") or []:
        edges.append({"u": g["node"], "v": g["target"], "kind": "gate",
                      "attacks": (g["source"], g["target"]),
                      "key": f"{g['node']}|{g['source']}->{g['target']}"})
    geoms = edge_geometries(skel, edges, pos, marker_of)

    # pixel transform (flip y), with margins for evidence squares and labels
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    pad = R_NODE + 0.9
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    W, H = (x1 - x0) * PX_PER_UNIT, (y1 - y0) * PX_PER_UNIT

    def P(pt):
        return ((pt[0] - x0) * PX_PER_UNIT, (y1 - pt[1]) * PX_PER_UNIT)

    def path_d(start, end, rad):
        s, e = P(start), P(end)
        c = P(_ctrl_for_rad(start, end, rad))
        return f"M{s[0]:.1f},{s[1]:.1f} Q{c[0]:.1f},{c[1]:.1f} {e[0]:.1f},{e[1]:.1f}"

    r_px = R_NODE * PX_PER_UNIT
    out = [f'<svg id="graph-svg" xmlns="http://www.w3.org/2000/svg" '
           f'viewBox="0 0 {W:.0f} {H:.0f}" preserveAspectRatio="xMidYMid meet">',
           '<defs>'
           '<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker>'
           '</defs>']
    # faint depth rings
    rings = sorted({round(math.hypot(*pos[n]), 3) for n in skel if math.hypot(*pos[n]) > 0.1})
    cx, cy = P((0.0, 0.0))
    for r in rings:
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r * PX_PER_UNIT:.1f}" '
                   f'fill="none" stroke="#eeebe2" stroke-width="1"/>')
    # edges
    for e, start, end, rad in geoms:
        d = path_d(start, end, rad)
        if e["kind"] == "causal":
            up, down = e.get("up"), e.get("down")
            colour = "#555"
            if up is not None and down is not None:
                colour = "#3a6fb5" if up > down else ("#b53a3a" if up < down else "#777")
            out.append(f'<g id="hit:edge:{_esc(e["id"])}" style="color:{colour}">'
                       f'<path d="{d}" stroke="{colour}" stroke-width="1.9" fill="none" '
                       f'marker-end="url(#arr)"/>'
                       f'<path d="{d}" stroke="transparent" stroke-width="14" fill="none"/></g>')
            bx, by = P(_bezier_point(start, _ctrl_for_rad(start, end, rad), end, 0.36))
            out.append(f'<g id="badge:hit:edge:{_esc(e["id"])}">'
                       f'<rect x="{bx - 13:.1f}" y="{by - 8:.1f}" width="26" height="15" rx="4" '
                       f'fill="#fff" stroke="{colour}" stroke-width="1"/>'
                       f'<text x="{bx:.1f}" y="{by + 3.5:.1f}" font-size="9.5" text-anchor="middle" '
                       f'fill="{colour}" font-family="sans-serif">{_esc(e["id"])}</text></g>')
        elif e["kind"] == "conj":
            out.append(f'<g id="hit:conj:{_esc(e["key"])}" style="color:#2e7d32">'
                       f'<path d="{d}" stroke="#2e7d32" stroke-width="1.8" stroke-dasharray="3 3" '
                       f'fill="none" marker-end="url(#arr)"/>'
                       f'<path d="{d}" stroke="transparent" stroke-width="14" fill="none"/></g>')
        else:
            ex, ey = P(end)
            out.append(f'<g id="hit:gate:{_esc(e["key"])}" style="color:#8a3ab9">'
                       f'<path d="{d}" stroke="#8a3ab9" stroke-width="1.6" stroke-dasharray="6 4" '
                       f'fill="none" marker-end="url(#arr)"/>'
                       f'<path d="{d}" stroke="transparent" stroke-width="14" fill="none"/>'
                       f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4.5" fill="#8a3ab9"/></g>')
    # virtual evidence as a chip on the claim's upper-right shoulder (drawn
    # after the nodes below so it sits on top)
    chips = []
    ev_data = (data or {}).get("evidence") or {}
    for nid, ev in (gold.get("evidence") or {}).items():
        if nid not in pos:
            continue
        observed = (ev_data.get(ev["id"]) or {}).get("observed", ev.get("observed"))
        text, colour = evidence_chip(ev, observed)
        nx, ny = P(pos[nid])
        cx, cy = nx + r_px * 0.70, ny - r_px * 0.80
        w = 7.0 * max(1, len(text)) + 10
        chips.append(f'<g id="hit:ev:{_esc(ev["id"])}">'
                     f'<rect x="{cx - w / 2:.1f}" y="{cy - 8.5:.1f}" width="{w:.1f}" '
                     f'height="17" rx="8" fill="#fff" stroke="{colour}" stroke-width="1"/>'
                     f'<text x="{cx:.1f}" y="{cy + 3.8:.1f}" font-size="10" text-anchor="middle" '
                     f'fill="{colour}" font-family="sans-serif">{_esc(text)}</text></g>')
    # nodes
    beliefs = data.get("beliefs") or {}
    for n in gold["nodes"]:
        nid = n["id"]
        x, y = P(pos[nid])
        k = kind.get(nid)
        is_hyp = nid == hyp
        fill = ("#fbf1cc" if is_hyp else "#eef3fb" if k == "root"
                else "#e8f5e9" if k == "definitional" else "#ffffff")
        stroke = "#b8860b" if is_hyp else "#2e7d32" if k == "definitional" else "#4a6fb5"
        dash = ' stroke-dasharray="5 3"' if k == "definitional" else ""
        sw = 2.6 if is_hyp else 1.3
        if marker_of(nid) == "s":
            shape = (f'<rect x="{x - r_px:.1f}" y="{y - r_px:.1f}" width="{2 * r_px:.1f}" '
                     f'height="{2 * r_px:.1f}" rx="6" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="{sw}"{dash}/>')
        else:
            shape = (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_px:.1f}" fill="{fill}" '
                     f'stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        sub = []
        if n.get("prior") is not None:
            sub.append(f"{float(n['prior']):.2f}")
        if beliefs.get(nid) is not None:
            sub.append(f"P {beliefs[nid]:.2f}")
        if k == "definitional" and n.get("operator"):
            sub.append(n["operator"].upper())
        out.append(f'<g id="hit:node:{_esc(nid)}">{shape}'
                   f'<text x="{x:.1f}" y="{y - 2:.1f}" font-size="11.5" text-anchor="middle" '
                   f'font-weight="{600 if is_hyp else 500}" fill="#1c1c1c" font-family="sans-serif">'
                   f'{_esc(nid)}</text>'
                   f'<text x="{x:.1f}" y="{y + 11:.1f}" font-size="8.5" text-anchor="middle" '
                   f'fill="#666" font-family="sans-serif">{_esc(" · ".join(sub))}</text></g>')
    out.extend(chips)
    out.append("</svg>")
    return "\n".join(out), ev_ids
