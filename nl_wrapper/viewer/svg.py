# ruff: noqa: E501 — embedded CSS/JS and long table rows
"""The layered picture of a document as SVG (`render_svg`)."""
import html

from ..cg_tree import short_labels, wrap_label
from .layout import EV_H, EV_W, NODE_H, NODE_W


def _esc(s):
    return html.escape(str(s), quote=True)


def _arrow(x0, y0, x1, y1, shrink0, shrink1):
    """Endpoints pulled back along the segment by the given amounts."""
    dx, dy = x1 - x0, y1 - y0
    L = max(1e-9, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / L, dy / L
    return (x0 + ux * shrink0, y0 + uy * shrink0,
            x1 - ux * shrink1, y1 - uy * shrink1)


def render_svg(data, pos, width, height):
    out = [f'<svg id="graph-svg" xmlns="http://www.w3.org/2000/svg" '
           f'viewBox="0 0 {width:.0f} {height:.0f}" preserveAspectRatio="xMidYMid meet">',
           '<defs>'
           '<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
           '<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker>'
           '<marker id="arr-gate" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
           '<path d="M0,0 L10,5 L0,10 z" fill="#8a3ab9"/></marker>'
           '<marker id="arr-conj" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           '<path d="M0,0 L10,5 L0,10 z" fill="#2e7d32"/></marker>'
           '</defs>']
    for layer in (_svg_edges, _svg_parts, _svg_gates, _svg_evidence, _svg_nodes):
        out += layer(data, pos)
    out.append("</svg>")
    return "\n".join(out)


def _svg_edges(data, pos):
    """The causal edges: an arrow coloured by direction, and its id badge."""
    out = []
    for eid, e in data["edges"].items():
        (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
        ax0, ay0, ax1, ay1 = _arrow(x0, y0, x1, y1, NODE_H / 2 + 6, NODE_H / 2 + 8)
        colour = "#555"
        if e.get("up") is not None and e.get("down") is not None:
            colour = "#3a6fb5" if e["up"] > e["down"] else (
                "#b53a3a" if e["up"] < e["down"] else "#777")
        mx, my = (ax0 + ax1) / 2, (ay0 + ay1) / 2
        out.append(f'<g id="hit:edge:{_esc(eid)}">'
                   f'<path d="M{ax0:.1f},{ay0:.1f} L{ax1:.1f},{ay1:.1f}" '
                   f'stroke="{colour}" stroke-width="1.8" fill="none" marker-end="url(#arr)"/>'
                   f'<path d="M{ax0:.1f},{ay0:.1f} L{ax1:.1f},{ay1:.1f}" '
                   f'stroke="transparent" stroke-width="14" fill="none"/></g>')
        out.append(f'<g id="badge:hit:edge:{_esc(eid)}">'
                   f'<rect x="{mx - 13:.1f}" y="{my - 9:.1f}" width="26" height="16" rx="4" '
                   f'fill="#fff" stroke="{colour}" stroke-width="1"/>'
                   f'<text x="{mx:.1f}" y="{my + 3:.1f}" font-size="10" text-anchor="middle" '
                   f'fill="{colour}" font-family="sans-serif">{_esc(eid)}</text></g>')
    return out


def _svg_parts(data, pos):
    """The constitutive links: dotted arrows into a definitional whole."""
    out = []
    for c in data["conj"].values():
        if True:
            s, g = c["source"], c
            (x0, y0), (x1, y1) = pos[s], pos[g["target"]]
            ax0, ay0, ax1, ay1 = _arrow(x0, y0, x1, y1, NODE_H / 2 + 6, NODE_H / 2 + 8)
            out.append(f'<g id="hit:conj:{_esc(s)}-&gt;{_esc(g["target"])}">'
                       f'<path d="M{ax0:.1f},{ay0:.1f} L{ax1:.1f},{ay1:.1f}" stroke="#2e7d32" '
                       f'stroke-width="1.8" stroke-dasharray="3 3" fill="none" marker-end="url(#arr-conj)"/>'
                       f'<path d="M{ax0:.1f},{ay0:.1f} L{ax1:.1f},{ay1:.1f}" '
                       f'stroke="transparent" stroke-width="14" fill="none"/></g>')
    return out


def _svg_gates(data, pos):
    """The gates: a dashed arrow from the gate node onto the modulated
    edge's midpoint."""
    out = []
    for g in data["gates"].values():
        if g["node"] not in pos:
            continue
        (sx, sy), (tx, ty) = pos[g["source"]], pos[g["target"]]
        # attach a little past the midpoint, clear of the edge's eNN badge
        mx, my = sx + 0.64 * (tx - sx), sy + 0.64 * (ty - sy)
        (gx, gy) = pos[g["node"]]
        ax0, ay0, ax1, ay1 = _arrow(gx, gy, mx, my, NODE_H / 2 + 6, 12)
        key = f"{g['node']}|{g['source']}->{g['target']}"
        out.append(f'<g id="hit:gate:{_esc(key).replace(">", "&gt;")}">'
                   f'<path d="M{ax0:.1f},{ay0:.1f} L{ax1:.1f},{ay1:.1f}" stroke="#8a3ab9" '
                   f'stroke-width="1.6" stroke-dasharray="6 4" fill="none" marker-end="url(#arr-gate)"/>'
                   f'<path d="M{ax0:.1f},{ay0:.1f} L{ax1:.1f},{ay1:.1f}" '
                   f'stroke="transparent" stroke-width="14" fill="none"/>'
                   f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="5" fill="#8a3ab9"/></g>')
    return out


def _svg_evidence(data, pos):
    """The evidence nodes: a small square beside its claim."""
    out = []
    for evid, ev in data["evidence"].items():
        nid = ev["claim"]
        if nid not in pos:
            continue
        (x0, y0), (x1, y1) = pos[nid], pos[evid]
        out.append(f'<path d="M{x0 + NODE_W / 2 - 6:.1f},{y0 + NODE_H / 2 - 4:.1f} '
                   f'L{x1 - EV_W / 2 + 4:.1f},{y1 - EV_H / 2 + 2:.1f}" stroke="#999" '
                   f'stroke-width="1" fill="none"/>')
        observed = ev.get("observed")
        fill = "#ffe9b3" if observed not in (None, False) else "#f2f2f2"
        label = ev.get("label") or "evidence"
        label = label if len(label) <= 10 else label[:9] + "…"
        out.append(f'<g id="hit:ev:{_esc(evid)}">'
                   f'<rect x="{x1 - EV_W / 2:.1f}" y="{y1 - EV_H / 2:.1f}" width="{EV_W}" '
                   f'height="{EV_H}" rx="3" fill="{fill}" stroke="#888" stroke-width="1" '
                   f'stroke-dasharray="2 2"/>'
                   f'<text x="{x1:.1f}" y="{y1 + 4:.1f}" font-size="10.5" text-anchor="middle" '
                   f'fill="#444" font-family="sans-serif">{_esc(label)}'
                   f'{" ✓" if observed not in (None, False) else "?"}</text></g>')
    return out


def _svg_nodes(data, pos):
    """The claims: the hypothesis highlighted, each with its id, a phrase
    of its own words on one or two lines (`cg_tree.short_labels`), its
    starting credence and posterior."""
    out = []
    hyp = data.get("hypothesis")
    beliefs = data.get("beliefs") or {}
    words = short_labels({nid: n.get("proposition") or "" for nid, n in data["nodes"].items()},
                         lines=2)
    for nid, n in data["nodes"].items():
        x, y = pos[nid]
        is_hyp = nid == hyp
        kind = n.get("kind")
        fill = ("#fbf1cc" if is_hyp else "#eef3fb" if kind == "root"
                else "#e8f5e9" if kind == "definitional" else "#fff")
        stroke = "#b8860b" if is_hyp else "#2e7d32" if kind == "definitional" else "#4a6fb5"
        dash = ' stroke-dasharray="5 3"' if kind == "definitional" else ""
        sub = []
        if n.get("credence") is not None:
            sub.append(f"start {float(n['credence']):.2f}")
        if beliefs.get(nid) is not None:
            sub.append(f"P {beliefs[nid]:.2f}")
        if kind == "definitional" and n.get("operator"):
            sub.append(n["operator"].upper())
        label = wrap_label(words.get(nid, ""))
        # the id, the claim's phrase on one line or two, then its numbers
        ys = (-8, (4,), 16) if len(label) < 2 else (-12, (-1, 9), 19.5)
        out.append(f'<g id="hit:node:{_esc(nid)}">'
                   f'<rect x="{x - NODE_W / 2:.1f}" y="{y - NODE_H / 2:.1f}" width="{NODE_W}" '
                   f'height="{NODE_H}" rx="7" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="{2.4 if is_hyp else 1.4}"{dash}/>'
                   f'<text x="{x:.1f}" y="{y + ys[0]:.1f}" font-size="12.5" text-anchor="middle" '
                   f'font-weight="{600 if is_hyp else 500}" fill="#1c1c1c" font-family="sans-serif">'
                   f'{_esc(nid)}</text>'
                   + "".join(f'<text x="{x:.1f}" y="{y + dy:.1f}" font-size="9.5" '
                             f'text-anchor="middle" fill="#333" font-family="sans-serif">'
                             f'{_esc(line)}</text>' for dy, line in zip(ys[1], label, strict=True))
                   + f'<text x="{x:.1f}" y="{y + ys[2]:.1f}" font-size="9" text-anchor="middle" '
                   f'fill="#666" font-family="sans-serif">{_esc(" · ".join(sub))}</text></g>')
    return out
