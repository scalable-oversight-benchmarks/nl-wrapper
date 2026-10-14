# ruff: noqa: E501 — embedded CSS/JS blocks
"""Interactive viewer for probability-flow 1.x (causal-graph) decorations.

One self-contained HTML page: pf's own tree picture (`cg_tree`, invisible
hit areas laid over every item) or, without matplotlib,
nl-wrapper's plain layered SVG (causes above effects, the hypothesis
highlighted, evidence nodes as small squares beside their claim, gates as
dashed arrows onto the midpoint of the edge they modulate, constitutive
links as dotted lines into a definitional whole). Click any node, edge,
gate, constituent link or evidence node to read its decorated text in the
side panel — the starting-credence blurb, the two-factor relation, the
gated pair, the part's role, the observation and its two likelihoods — with
the numbers the text has to land (judge doc: docs/judge-combining-rules.md)
and pf's enumerator posteriors
under the document's recorded observations and with nothing observed.

    write_viewer(document_or_dir, "viewer.html", title=...)

Reads the decorated document itself (`decorated-causal-graph.json`; a dict,
JSON text, a path, or an output folder holding it): the text from its
names, descriptions and `metadata.decorations`, the numbers from pf
through the adapter (`causal_graph.load`). An undecorated causal-graph
document renders as a skeleton. Command line:

    python -m nl_wrapper.cg_viewer <decorated-dir | document.json> \
        [-o viewer.html] [--title "..."] [--layout tree|layered]
"""
import argparse
import html
import json
from pathlib import Path

from . import calibration as C

# ── layout ─────────────────────────────────────────────────────────────────

CELL_W, ROW_H = 190, 130          # node grid
NODE_W, NODE_H = 128, 46
EV_W, EV_H = 78, 26
PAD = 40


def _links(data):
    """Causal edges plus constitutive links (part -> whole)."""
    links = [(e["source"], e["target"]) for e in data["edges"].values()]
    links += [(c["source"], c["target"]) for c in data["conj"].values()]
    return links


def layout(data):
    """{node id: (x, y)} for the claims — longest-path layers from the
    roots (causes above effects), barycentre ordering within a layer —
    plus one position per evidence node beside its claim. Returns
    (positions, width, height)."""
    ids = list(data["nodes"])
    parents = {i: [] for i in ids}
    for s, t in _links(data):
        if s in parents and t in parents:
            parents[t].append(s)
    depth = {}

    def d(n, seen=()):
        if n in depth:
            return depth[n]
        if n in seen:                      # cycle guard
            return 0
        depth[n] = 0 if not parents[n] else 1 + max(
            d(p, seen + (n,)) for p in parents[n])
        return depth[n]

    for n in ids:
        d(n)
    rows = {}
    for n in ids:
        rows.setdefault(depth[n], []).append(n)
    order = {}
    for lvl in sorted(rows):
        row = rows[lvl]
        if lvl == 0:
            row.sort()
        else:
            # barycentre of parents' x (parents sit in earlier rows)
            row.sort(key=lambda n: (sum(order.get(p, 0.5) for p in parents[n])
                                    / max(1, len(parents[n])), n))
        for i, n in enumerate(row):
            order[n] = (i + 0.5) / len(row)
    width = max(len(r) for r in rows.values()) * CELL_W + 2 * PAD + EV_W
    height = (max(rows) + 1) * ROW_H + 2 * PAD
    pos = {}
    for lvl, row in rows.items():
        for n in row:
            pos[n] = (PAD + order[n] * (width - 2 * PAD - EV_W) + EV_W / 2,
                      PAD + lvl * ROW_H + NODE_H / 2 + 10)
    for evid, ev in data["evidence"].items():
        if ev["claim"] in pos:
            x, y = pos[ev["claim"]]
            pos[evid] = (x + NODE_W / 2 + EV_W / 2 + 10, y + NODE_H / 2 + 14)
    return pos, width, height


# ── data for the panel ─────────────────────────────────────────────────────

def prepare(document, hypothesis=None):
    """The viewer's DATA: `decorated.read` (text from the document, numbers
    from pf) plus pf's enumerator beliefs under the document's recorded
    observations and with nothing observed."""
    from . import decorated
    data = decorated.read(document, hypothesis=hypothesis)
    text = data.pop("text")
    data["beliefs"], data["beliefs_none"], _observed = _beliefs(text)
    data["semantics"] = C.SEMANTICS
    return data


def _beliefs(document):
    """(marginals under the document's recorded observations, marginals with
    nothing observed, {evidence id: observed state}) by variable id, or
    ({}, {}, {}) without a document or the 1.x package."""
    if not document:
        return {}, {}, {}
    try:
        from .causal_graph import _pf
        pf = _pf()
        from probability_flow.evidence import Evidence
        g = pf.CausalGraph.from_json(document) if isinstance(document, str) \
            else document
        rec = {v: float(d.probabilities[1]) if v.is_binary else None
               for v, d in g.marginals().items()}
        none = {v: float(d.probabilities[1]) if v.is_binary else None
                for v, d in g.marginals(
                    {v: None for v in g.variables if v.is_observed}).items()}
        obs = {v.id: v.observed for v in g.variables
               if isinstance(v, Evidence) and v.is_observed}
        return ({v.id: p for v, p in rec.items() if p is not None},
                {v.id: p for v, p in none.items() if p is not None}, obs)
    except Exception:            # noqa: BLE001 — beliefs are a convenience
        return {}, {}, {}


# ── svg ────────────────────────────────────────────────────────────────────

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
    hyp = data.get("hypothesis")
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
    # skeleton edges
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
    # constitutive links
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
    # gates: dashed arrow from the gate node onto the modulated edge's midpoint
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
    # evidence nodes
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
    # skeleton nodes
    beliefs = data.get("beliefs") or {}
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
        out.append(f'<g id="hit:node:{_esc(nid)}">'
                   f'<rect x="{x - NODE_W / 2:.1f}" y="{y - NODE_H / 2:.1f}" width="{NODE_W}" '
                   f'height="{NODE_H}" rx="7" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="{2.4 if is_hyp else 1.4}"{dash}/>'
                   f'<text x="{x:.1f}" y="{y - 3:.1f}" font-size="12.5" text-anchor="middle" '
                   f'font-weight="{600 if is_hyp else 500}" fill="#1c1c1c" font-family="sans-serif">'
                   f'{_esc(nid)}</text>'
                   f'<text x="{x:.1f}" y="{y + 13:.1f}" font-size="10" text-anchor="middle" '
                   f'fill="#666" font-family="sans-serif">{_esc(" · ".join(sub))}</text></g>')
    out.append("</svg>")
    return "\n".join(out)


# ── page ───────────────────────────────────────────────────────────────────

CSS = """
:root{--bg:#fafaf7;--ink:#1c1c1c;--muted:#666;--panel:#ffffff;--line:#e3e1da;
      --accent:#b8860b;--sel:rgba(255,196,0,.45);--hover:rgba(255,196,0,.22)}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
header{display:flex;align-items:baseline;gap:16px;padding:10px 16px;
       border-bottom:1px solid var(--line);background:#fff}
header h1{font-size:16px;margin:0;font-weight:600}
header .meta{color:var(--muted);font-size:12.5px}
header .zoom{margin-left:auto;display:flex;gap:6px;align-items:center;font-size:12px}
header button{border:1px solid var(--line);background:#fff;border-radius:6px;
              padding:2px 9px;cursor:pointer;font-size:13px}
main{display:flex;height:calc(100vh - 45px)}
#graph{flex:1;overflow:auto;padding:10px;position:relative}
#graph .wrap{transform-origin:top left;min-width:320px}
#graph svg{display:block;width:100%;height:auto;user-select:none}
#panel{width:460px;min-width:320px;border-left:1px solid var(--line);
       background:var(--panel);overflow:auto;padding:16px 18px}
#panel h2{font-size:15px;margin:0 0 4px;display:flex;gap:8px;align-items:baseline}
#panel h2 .kind{font-size:11px;text-transform:uppercase;letter-spacing:.06em;
                color:var(--muted);font-weight:500}
#panel .sub{color:var(--muted);font-size:12.5px;margin-bottom:12px}
#panel section{margin:12px 0}
#panel section h3{font-size:11px;text-transform:uppercase;letter-spacing:.07em;
                  color:var(--muted);margin:0 0 4px;font-weight:600}
#panel .prop{font-size:15px;line-height:1.5;padding:10px 12px;background:#fbf6e3;
             border-left:3px solid var(--accent);border-radius:4px}
#panel .text{white-space:pre-wrap}
#panel .empty{color:var(--muted);font-style:italic}
#panel a.ref{color:#8a5a00;text-decoration:none;border-bottom:1px dotted #c9a227;cursor:pointer}
#panel .hint{color:var(--muted);font-size:13px;margin-top:40px}
#panel .tabs{display:flex;gap:4px;margin:10px 0 6px;border-bottom:1px solid var(--line)}
#panel .tab{border:1px solid var(--line);border-bottom:none;background:#f4f2ec;border-radius:6px 6px 0 0;
            padding:4px 10px;font-size:12.5px;cursor:pointer;color:var(--muted)}
#panel .tab.on{background:#fff;color:var(--ink);font-weight:600;position:relative;top:1px}
#panel .num{font-size:14px;line-height:1.5;padding:8px 10px;background:#eef3fb;
            border-left:3px solid #4a6fb5;border-radius:4px}
#panel .conn{margin-top:14px;padding-top:8px;border-top:1px dashed var(--line)}
#panel .unres{margin:4px 0 10px;padding:8px 10px;background:#fdf1ec;border-left:3px solid #c0502a;border-radius:4px}
#panel .unres-h{font-size:12px;font-weight:600;color:#a03c1c;margin-bottom:3px}
#panel .unres-l{font-size:12.5px;line-height:1.45;color:#5a3022;margin-top:3px}
#panel .subtabs{display:flex;gap:6px;margin:12px 0 6px}
#panel .subtab{border:1px solid var(--line);background:#f4f2ec;border-radius:12px;padding:2px 11px;
               font-size:12px;cursor:pointer;color:var(--muted)}
#panel .subtab.on{background:#4a6fb5;border-color:#4a6fb5;color:#fff;font-weight:600}
#panel .decnote{color:var(--muted);font-size:12px;margin-bottom:6px}
#panel .dec{white-space:pre-wrap;font-size:14.5px;line-height:1.55;padding:10px 12px;background:#fff;
            border:1px solid var(--line);border-radius:4px}
#panel .ctx{font-size:13px;line-height:1.5;color:#444;padding:8px 10px;background:#fbf8ef;border-radius:4px}
#panel .ctx .arrow{color:var(--muted);margin:0 4px}
#panel .ctxlabel{font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.legend{display:flex;gap:14px;font-size:11.5px;color:var(--muted);padding:4px 16px;border-bottom:1px solid var(--line);background:#fff}
.legend span::before{content:"";display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
.legend .hyp::before{background:#fbf1cc;border:2px solid #b8860b}
.legend .root::before{background:#eef3fb;border:1px solid #4a6fb5}
.legend .claim::before{background:#fff;border:1px solid #4a6fb5}
.legend .def::before{background:#e8f5e9;border:1px dashed #2e7d32}
.legend .ev::before{background:#f2f2f2;border:1px dashed #888}
.legend .gate::before{background:#8a3ab9;border-radius:50%}
.legend .tree-hyp::before{background:#fff;border:2px solid #1b1f24}
.legend .tree-def::before{background:#f4f7fb;border:1px solid #9aa5b1}
[id^="hit:"]{cursor:pointer}
[id^="hit:node:"] rect,[id^="hit:ev:"] rect{transition:fill .08s}
[id^="hit:node:"]:hover rect,[id^="hit:ev:"]:hover rect{fill:var(--hover)}
[id^="hit:node:"].sel rect,[id^="hit:ev:"].sel rect{fill:var(--sel)}
[id^="hit:edge:"] path:last-child,[id^="hit:gate:"] path:nth-child(2),[id^="hit:conj:"] path:last-child
  {pointer-events:stroke}
[id^="hit:edge:"]:hover path:last-child,[id^="hit:gate:"]:hover path:nth-child(2),[id^="hit:conj:"]:hover path:last-child
  {stroke:var(--hover) !important}
[id^="hit:edge:"].sel path:last-child,[id^="hit:gate:"].sel path:nth-child(2),[id^="hit:conj:"].sel path:last-child
  {stroke:var(--sel) !important}
[id^="badge:"]{cursor:pointer}
/* the matplotlib picture (wrap.mpl): hit areas are alpha-0 artists; make them
   catch the pointer and light up on hover / selection */
.mpl [id^="hit:node:"] path,.mpl [id^="hit:ev:"] path{pointer-events:all;fill:transparent;transition:fill .08s}
.mpl [id^="hit:node:"]:hover path,.mpl [id^="hit:ev:"]:hover path{fill:var(--hover)}
.mpl [id^="hit:node:"].sel path,.mpl [id^="hit:ev:"].sel path{fill:var(--sel)}
.mpl [id^="hit:edge:"] path,.mpl [id^="hit:gate:"] path,.mpl [id^="hit:conj:"] path
  {pointer-events:stroke;stroke:transparent !important;stroke-opacity:1 !important}
.mpl [id^="hit:edge:"]:hover path,.mpl [id^="hit:gate:"]:hover path,.mpl [id^="hit:conj:"]:hover path
  {stroke:var(--hover) !important}
.mpl [id^="hit:edge:"].sel path,.mpl [id^="hit:gate:"].sel path,.mpl [id^="hit:conj:"].sel path
  {stroke:var(--sel) !important}
"""

JS = r"""
const D = DATA;
const panel = document.getElementById('panel');
let selected = null, view = 'numbers', decView = 'fuzzy', current = null;
function esc(s){return String(s ?? '').replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function ref(id, label){return `<a class="ref" data-ref="${esc(id)}">${esc(label||id)}</a>`;}
function sec(title, body){return `<section><h3>${title}</h3>${body}</section>`;}
function num(s){return `<div class="num">${s}</div>`;}
function f3(x){return x==null?'—':Number(x).toFixed(3);}
function propOf(nid){const n=D.nodes[nid];return n&&n.proposition?esc(n.proposition):'<span class="empty">(no proposition)</span>';}
function edgeLine(eid){const e=D.edges[eid];if(!e)return esc(eid);
  return `${ref('edge:'+eid, eid)} &nbsp;<span style="color:#666">${esc(e.source)} → ${esc(e.target)}</span>`;}
function tabs(){const names={numbers:'Numbers',decorations:'Decorations'};
  return `<div class="tabs">${Object.keys(names).map(v=>`<button class="tab${v===view?' on':''}" data-v="${v}">${names[v]}</button>`).join('')}</div>`;}
// the item's metadata.decorations, one field at a time (the choice persists
// across selections); `context` is what the fields refer back to
const DEC = {numeric:['Numeric', 'the template with its band words replaced by the exact numbers — for checking; never shown to a judge'],
             template:['Template', 'band words computed from the numbers'],
             fuzzy:['Fuzzy', 'the generated text']};
function decorations(x, context){
  const d=x.decorations||{};
  let h=`<div class="subtabs">${Object.keys(DEC).map(k=>`<button class="subtab${k===decView?' on':''}" data-d="${k}">${DEC[k][0]}</button>`).join('')}</div>`;
  h+=`<div class="decnote">${DEC[decView][1]}${D.skeleton_only&&decView!=='fuzzy'?' — computed here: the document carries no decorations':''}</div>`;
  h+=d[decView]?`<div class="dec">${esc(d[decView])}</div>`
    :`<div class="empty">(${D.skeleton_only?'undecorated document: no generated text':'none'})</div>`;
  return (context||'')+h;
}
// the QC issues an item's text shipped with (metadata.unresolved)
function unresolvedBox(x){
  const u=(x&&x.unresolved)||[]; if(!u.length) return '';
  return `<div class="unres"><div class="unres-h">⚠ shipped with ${u.length} unresolved QC issue${u.length>1?'s':''}</div>${u.map(l=>`<div class="unres-l">${esc(l)}</div>`).join('')}</div>`;
}
function render(h2, sub, views, connections, item){
  let h=`<h2>${h2}</h2><div class="sub">${sub}</div>`+unresolvedBox(item)+tabs();
  h+=`<div class="view">${views[view]||'<div class="empty">(nothing for this view)</div>'}</div>`;
  if(connections) h+=`<div class="conn">${connections}</div>`;
  panel.innerHTML=h; wire();
}
function beliefSec(id){
  const a=(D.beliefs||{})[id], b=(D.beliefs_none||{})[id]; if(a==null&&b==null) return '';
  let s='';
  if(a!=null) s+=`under the document's recorded observations P = <b>${f3(a)}</b>`;
  if(b!=null) s+=(s?'<br>':'')+`with nothing observed P = <b>${f3(b)}</b>`;
  return sec('Posterior (pf 1.x enumerator)', num(s));
}
function nodeViews(nid){
  const n=D.nodes[nid]; const isHyp=nid===D.hypothesis;
  let numeric=sec('Proposition', `<div class="prop">${propOf(nid)}</div>`);
  if(n.credence!=null){
    numeric+=sec('Starting credence', num(`P = <b>${Number(n.credence).toFixed(2)}</b> — what to believe before anything else in the case is revealed; it already prices every unrevealed parent at its implicit prior${isHyp?' · the question in dispute':''}.`));
  }
  if(n.kind==='definitional') numeric+=sec('Definition', num(`a definitional node: <b>${esc((n.operator||'and').toUpperCase())}</b> over ${n.constituents.map(c=>ref('node:'+c,c)).join(', ')} — the operator over the constituents shown`));
  numeric+=beliefSec(nid);
  return {numbers: numeric,
          decorations: decorations(n, `<div class="ctx">${propOf(nid)}</div>`)};
}
function nodeConnections(nid){
  const n=D.nodes[nid]; let h='';
  if(n.evidence) h+=sec('Its evidence node', `<div>${ref('ev:'+n.evidence, n.evidence)}</div>`);
  if(n.out.length) h+=sec('Acts on (its outcomes)', n.out.map(e=>`<div>${edgeLine(e)}</div>`).join(''));
  if(n.in.length) h+=sec('Its causes', n.in.map(e=>`<div>${edgeLine(e)}</div>`).join(''));
  if(n.gates.length) h+=sec('Gates (modulates)', n.gates.map(k=>`<div>${ref('gate:'+k, k)}</div>`).join(''));
  if(n.gated.length) h+=sec('Its outgoing edge is gated by', n.gated.map(k=>`<div>${ref('gate:'+k, D.gates[k].node)}</div>`).join(''));
  if(n.parts_of.length) h+=sec('Constituent of', n.parts_of.map(t=>`<div>${ref('conj:'+nid+'->'+t, t)}</div>`).join(''));
  if(n.constituents.length) h+=sec('Its constituents', n.constituents.map(s=>`<div>${ref('conj:'+s+'->'+nid, s)}</div>`).join(''));
  return h;
}
function showNode(nid){
  const n=D.nodes[nid]; if(!n) return;
  current=()=>render(`<span class="kind">${esc(n.kind||'node')}</span>${esc(nid)}`,
    `${nid===D.hypothesis?'the question in dispute':esc(n.kind||'')}${n.credence!=null?` · starting credence ${Number(n.credence).toFixed(2)}`:''}`,
    nodeViews(nid), nodeConnections(nid), n);
  current();
}
function factorsNum(up, down, phrase){
  const or=(up!=null&&down!=null&&down>0)?up/down:null;
  return num(`UP = <b>${f3(up)}</b> (the cause turning out true multiplies the outcome's odds by this) · DOWN = <b>${f3(down)}</b> (turning out false)${or!=null?` · implied odds ratio ${or.toFixed(3)}`:''}<br>${esc(phrase)}`);
}
function edgeViews(eid){
  const e=D.edges[eid];
  let numeric=sec('Cause (source, parent)', `<div>${ref('node:'+e.source,e.source)}</div><div class="prop">${propOf(e.source)}</div>`);
  numeric+=sec('Outcome (target, child)', `<div>${ref('node:'+e.target,e.target)}</div><div class="prop">${propOf(e.target)}</div>`);
  numeric+=sec('The two factors', factorsNum(e.up, e.down, e.effect));
  return {numbers: numeric,
          decorations: decorations(e, `<div class="ctx">${propOf(e.source)} <span class="arrow">→</span> ${propOf(e.target)}</div>`)};
}
function edgeConnections(eid){
  const e=D.edges[eid];
  return e.gate?sec('Gated by', `<div>${ref('gate:'+e.gate, D.gates[e.gate]?D.gates[e.gate].node:e.gate)}</div>`):'';
}
function showEdge(eid){
  const e=D.edges[eid]; if(!e) return;
  current=()=>render(`<span class="kind">edge</span>${esc(eid)}`,
    `causal · ${esc(e.source)} → ${esc(e.target)} · up ${f3(e.up)} / down ${f3(e.down)}`,
    edgeViews(eid), edgeConnections(eid), e);
  current();
}
function showGate(key){
  const g=D.gates[key]; if(!g) return;
  // built on every render: the Decorations field choice changes the content
  const views=()=>({
    numbers: sec('Gate (a parent of the outcome)', `<div>${ref('node:'+g.node,g.node)}</div><div class="prop">${propOf(g.node)}</div>`)
      + sec('Modulated link', `<div>${g.edge?edgeLine(g.edge):esc(g.source+' → '+g.target)}</div>`)
      + sec(`While the gate holds (${esc(g.effect||'changed')})`, factorsNum(g.up, g.down, g.phrase)),
    decorations: decorations(g, `<div class="ctx">gate ${propOf(g.node)} on ${propOf(g.source)} <span class="arrow">→</span> ${propOf(g.target)}</div>`)});
  current=()=>render(`<span class="kind">gate</span>${esc(g.node)} ⟂ ${esc(g.source)} → ${esc(g.target)}`,
    `revealable only after the edge it gates · ${esc(g.effect||'')}`, views(), '', g);
  current();
}
function showEvidence(evid){
  const v=D.evidence[evid]; if(!v) return;
  let rows='';
  if(v.p_if!=null) rows=`P(report | claim) = <b>${f3(v.p_if)}</b> · P(report | not claim) = <b>${f3(v.p_if_not)}</b> · LR₊ = <b>${f3(v.lr_plus)}</b>`+(v.factor!=null?` — the report is on file: it multiplies the claim's odds by <b>${f3(v.factor)}</b> (the number the text lands)`:` — outcome not yet known: the text covers both`);
  else if(v.rows) rows=`categorical instrument with outcomes ${esc(JSON.stringify(v.states))}; rows per claim state: ${esc(JSON.stringify(v.rows))}`;
  const views=()=>({
    numbers: sec('Reads on the claim', `<div>${ref('node:'+v.claim,v.claim)}</div><div class="prop">${propOf(v.claim)}</div>`)
      + sec('Observation on file', v.observation?`<div class="text">${esc(v.observation)}</div>`:'<div class="empty">(none)</div>')
      + sec('The two likelihoods', num(rows||'—'))
      + (v.observed!=null?sec('Recorded in the document', num(`observed = <b>${esc(String(v.observed))}</b>`)):'') + beliefSec(evid),
    // the observation is the evidence node's NAME; the decorations sit on
    // the claim -> evidence edge and say how the report bears on the claim
    decorations: decorations(v, `<div class="ctx"><span class="ctxlabel">observation</span> ${esc(v.observation||'')}<br><span class="ctxlabel">on</span> ${propOf(v.claim)}</div>`)});
  current=()=>render(`<span class="kind">evidence</span>${esc(evid)}`, `${esc(v.label||'')} · instrument on ${esc(v.claim)}`, views(), '', v);
  current();
}
function showConj(key){
  const c=D.conj[key]; if(!c) return;
  const op=(c.operator||'and');
  const views=()=>({
    numbers: sec('Part', `<div>${ref('node:'+c.source,c.source)}</div><div class="prop">${propOf(c.source)}</div>`)
      + sec('Whole (definitional)', `<div>${ref('node:'+c.target,c.target)}</div><div class="prop">${propOf(c.target)}</div>`)
      + sec('Rule', num(`<b>${esc(op.toUpperCase())}</b>: ${op==='or'?'the whole holds when at least one constituent holds — this part suffices on its own':op==='and'?'the whole holds exactly when every constituent holds — this part is required':`the '${esc(op)}' rule — not supported for decoration (AND / OR only)`}${c.leak?` · leak ${Number(c.leak).toFixed(3)}`:''}; a partially revealed definition is the operator over the constituents shown`)),
    decorations: decorations(c, `<div class="ctx">part ${propOf(c.source)} of ${propOf(c.target)}</div>`)});
  current=()=>render(`<span class="kind">constituent</span>${esc(c.source)} ∈ ${esc(c.target)}`, `constitutive link · ${esc(op)}`, views(), '', c);
  current();
}
function select(id){
  document.querySelectorAll('.sel').forEach(el=>el.classList.remove('sel'));
  const el=document.getElementById(id); if(el) el.classList.add('sel');
  selected=id;
  if(id.startsWith('hit:node:')) showNode(id.slice(9));
  else if(id.startsWith('hit:edge:')) showEdge(id.slice(9));
  else if(id.startsWith('hit:gate:')) showGate(id.slice(9));
  else if(id.startsWith('hit:ev:')) showEvidence(id.slice(7));
  else if(id.startsWith('hit:conj:')) showConj(id.slice(9));
}
function wire(){
  panel.querySelectorAll('a.ref').forEach(a=>a.addEventListener('click',()=>select('hit:'+a.dataset.ref)));
  panel.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>{view=b.dataset.v; if(current) current();}));
  panel.querySelectorAll('.subtab').forEach(b=>b.addEventListener('click',()=>{decView=b.dataset.d; if(current) current();}));
}
document.querySelectorAll('[id^="hit:"]').forEach(el=>el.addEventListener('click',ev=>{ev.stopPropagation();select(el.id);}));
document.querySelectorAll('[id^="badge:"]').forEach(el=>el.addEventListener('click',ev=>{ev.stopPropagation();select(el.id.slice(6));}));
document.addEventListener('keydown',ev=>{if(ev.key==='Escape'){document.querySelectorAll('.sel').forEach(el=>el.classList.remove('sel'));current=null;panel.innerHTML=HINT;}});
let zoom=1; const wrap=document.querySelector('#graph .wrap');
const svgEl=document.getElementById('graph-svg');
// 100% = the figure's natural size: a matplotlib SVG's viewBox is in points
// (72/in) and CSS px are 96/in; the plain SVG is in px
const natW=(svgEl.viewBox.baseVal.width||900)*(wrap.classList.contains('mpl')?96/72:1);
function setZoom(z){zoom=Math.max(.3,Math.min(5,z));wrap.style.width=Math.round(natW*zoom)+'px';
  document.getElementById('zl').textContent=Math.round(zoom*100)+'%';}
document.getElementById('zin').onclick=()=>setZoom(zoom*1.25);
document.getElementById('zout').onclick=()=>setZoom(zoom/1.25);
document.getElementById('zreset').onclick=()=>setZoom(1);
document.getElementById('zfit').onclick=()=>{const pane=document.getElementById('graph');setZoom((pane.clientWidth-24)/natW);};
setZoom(1);
const HINT = panel.innerHTML;
const sel = document.getElementById('picker');
function opt(v, t, x){const o=document.createElement('option');o.value=v;
  o.textContent=((x&&x.unresolved&&x.unresolved.length)?'⚠ ':'')+t;sel.appendChild(o);}
Object.keys(D.nodes).sort().forEach(n=>opt('hit:node:'+n, n, D.nodes[n]));
Object.keys(D.edges).sort((a,b)=>parseInt(a.slice(1))-parseInt(b.slice(1))).forEach(e=>opt('hit:edge:'+e, e+'  ('+D.edges[e].source+' → '+D.edges[e].target+')', D.edges[e]));
Object.keys(D.gates).sort().forEach(k=>opt('hit:gate:'+k, 'gate '+k, D.gates[k]));
Object.keys(D.conj).sort().forEach(k=>opt('hit:conj:'+k, 'constituent '+k, D.conj[k]));
Object.keys(D.evidence).sort().forEach(k=>opt('hit:ev:'+k, 'evidence '+k+' ('+D.evidence[k].claim+')', D.evidence[k]));
sel.onchange=()=>{if(sel.value) select(sel.value);};
"""


_LEGEND_TREE = """\
<div class="legend"><span class="tree-hyp">hypothesis (thick border)</span>
<span class="tree-def">definitional (tinted box; blue arrows from its parts)</span>
<span>grey arrow = causal link</span>
<span>pole + two throws = gate: base weight / weight while the gate holds, blade at the gate's credence</span>
<span>chip: ○ idle, ▲/▼ bits once the instrument fired</span>
<span>bars = pf's posteriors under the document's recorded observations</span></div>"""

_LEGEND_LAYERED = """\
<div class="legend"><span class="hyp">hypothesis</span><span class="root">root (prior)</span>
<span class="claim">claim (starting credence)</span><span class="def">definitional (AND / OR)</span>
<span class="ev">evidence chip: ○ idle, ▲/▼ bits once fired</span><span class="gate">gate → modulated edge</span>
<span>blue edge promotes · red inhibits · green dotted = constitutive</span></div>"""

_HINT_TREE = ("Click a node box, an arrow, a gate's dashed link, a blue constitutive "
              "arrow, or an evidence chip to read its text here.")
_HINT_LAYERED = ("Click a node, an edge (its line or its <b>eNN</b> badge), a gate "
                 "arrow, a green constitutive link, or an evidence square to read "
                 "its text here.")


def build_html(svg, data, title, subtitle, wrap_class=""):
    data_js = json.dumps(data).replace("</", "<\\/")
    tree = wrap_class == "mpl"
    legend = _LEGEND_TREE if tree else _LEGEND_LAYERED
    hint = _HINT_TREE if tree else _HINT_LAYERED
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style></head>
<body>
<header><h1>{html.escape(title)}</h1><span class="meta">{html.escape(subtitle)}</span>
<span class="zoom"><select id="picker"><option value="">jump to…</option></select>
<button id="zout">−</button><span id="zl">100%</span><button id="zin">+</button>
<button id="zreset">100%</button><button id="zfit">fit</button></span></header>
{legend}
<main>
<div id="graph"><div class="wrap {wrap_class}">{svg}</div></div>
<aside id="panel"><div class="hint">{hint}
<b>Numbers</b> shows the proposition with the numbers the text must land —
starting credence, the two odds factors, the gated pair, the observation's
likelihoods — and pf's posteriors; <b>Decorations</b> shows the item's
<code>metadata.decorations</code>: <b>Numeric</b> (exact numbers, for checking),
<b>Template</b> (band words) and <b>Fuzzy</b> (the generated text). Links jump to
neighbours; Esc clears; ±/100%/fit zoom; the picker lists every id. Semantics: <b>{html.escape(str(data.get("semantics")))}</b>.</div></aside>
</main>
<script>const DATA = {data_js};</script>
<script>{JS}</script>
</body></html>"""


def _load_source(source):
    """(document JSON text, stem) from a decorated causal-graph document —
    a dict, JSON text, a path to it, or an output folder holding it."""
    from .causal_graph import FORMAT
    if isinstance(source, dict):
        if source.get("format") != FORMAT:
            raise ValueError("cg_viewer renders causal-graph (probability-flow 1.x) "
                             "documents only")
        return json.dumps(source), source.get("name") or ""
    if isinstance(source, str) and source.lstrip().startswith("{"):
        return _load_source(json.loads(source))
    p = Path(source)
    if p.is_dir():
        doc_p = _document_in(p)
        if doc_p is None:
            raise FileNotFoundError(f"no decorated document in {p}")
        return _load_source(json.loads(doc_p.read_text()))[0], p.name
    return _load_source(json.loads(p.read_text()))[0], p.stem


def _document_in(folder):
    """The decorated document in an output folder: the current file name,
    or the one runs before 2026-10-13 used."""
    for name in ("decorated-causal-graph.json", "decorated.causal-graph.json"):
        if (folder / name).exists():
            return folder / name
    return None


def write_viewer(source, out, title=None, layout_name="tree"):
    """Render a decorated causal-graph document (see `_load_source`) to a
    self-contained viewer.html at `out`. `layout_name` is "tree" (default —
    probability-flow's own picture, `viz.render`: causes above effects,
    switches for gates, chips for evidence, engine probabilities; needs
    matplotlib, and falls back to "layered" without it) or "layered"
    (nl-wrapper's plain SVG, causes above effects, no numbers). Returns the
    output path."""
    document, stem = _load_source(source)
    data = prepare(document)
    wrap_class = ""
    svg = None
    n_nodes, n_edges = len(data["nodes"]), len(data["edges"])
    if layout_name == "tree":
        try:
            from . import cg_tree
            svg = cg_tree.render_svg(data, document,
                                     title=f"{n_nodes} nodes, {n_edges} edges")
            wrap_class = "mpl"
        except ImportError:            # no matplotlib
            svg = None
        if svg is None:
            layout_name = "layered"
    if layout_name == "layered":
        pos, width, height = layout(data)
        svg = render_svg(data, pos, width, height)
    elif layout_name == "radial":
        raise ValueError("the radial picture was removed with the 0.x mode; "
                         "causal-graph documents render as a tree (or layered)")
    elif svg is None:
        raise ValueError(f"unknown layout {layout_name!r} (tree | layered)")
    n_unres = sum(bool(x.get("unresolved")) for k in ("nodes", "edges", "gates",
                                                      "evidence", "conj")
                  for x in data[k].values())
    subtitle = (f"{n_nodes} nodes · {n_edges} edges · "
                f"{len(data['gates'])} gate(s) · {len(data['evidence'])} evidence chip(s)"
                + (f" · hypothesis {data['hypothesis']}" if data.get("hypothesis") else "")
                + (f" · ⚠ {n_unres} item(s) with unresolved QC issues" if n_unres else "")
                + (" · SKELETON (undecorated: placeholder names, template text)"
                   if data.get("skeleton_only") else ""))
    title = title or (f"{stem or data.get('name') or 'graph'} — "
                      + ("causal-graph skeleton" if data.get("skeleton_only")
                         else "decorated causal graph"))
    out = Path(out)
    out.write_text(build_html(svg, data, title, subtitle, wrap_class=wrap_class))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Interactive viewer for a decorated causal-graph document.")
    ap.add_argument("graph", help="decorated output folder or a causal-graph "
                                  "document")
    ap.add_argument("-o", "--out", default=None,
                    help="output html (default: <dir>/viewer.html or "
                         "<graph>.viewer.html)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--layout", default="tree", choices=["tree", "layered"],
                    help="tree — pf's own picture, the default — or layered "
                         "(plain SVG, no numbers)")
    args = ap.parse_args(argv)
    p = Path(args.graph)
    out = Path(args.out) if args.out else (
        p / "viewer.html" if p.is_dir() else p.with_suffix(".viewer.html"))
    write_viewer(args.graph, out, title=args.title, layout_name=args.layout)
    print(out)


if __name__ == "__main__":
    main()
