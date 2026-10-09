# ruff: noqa: E501 — embedded CSS/JS blocks
"""Interactive graph viewer — the probability-flow renderer's own picture,
made clickable (see tools/graph_viewer.py for the CLI).

The graph is drawn by the package's argument renderer (radial layout, LR
colour scale, belief annotations, legend, colourbar) exactly as
`nl_wrapper.render` draws the PNGs — then, INSIDE the same matplotlib
figure, invisible hit-areas are added over every node and along every edge
curve (recomputed with the renderer's own geometry helpers), plus small
visible `eNN` badges on each edge, all tagged with SVG ids. The figure is
saved as SVG and inlined into one self-contained HTML page: click any node
or edge and its decorated text (proposition, blurb, fuzzy; relation text,
LR effect, fuzzy) appears in the side panel, with cross-links.

    write_viewer(gold_or_path, "viewer.html", title=...)

Accepts the native superset gold (gold-graph.json) or a legacy pipeline
graph, as a dict or a path. Edge ids are `from_native`'s e1, e2, ... — the
ids the prompts used.
"""
import copy
import html
import io
import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

# probability-flow 0.x (aspic + visualization) is imported lazily inside
# render_svg() / write_viewer(): the 1.2 package shares the import name and
# has neither (see pf_core).

from . import calibration as C  # noqa: E402
from . import pf_core  # noqa: E402

# ── data ───────────────────────────────────────────────────────────────────

def load(path):
    """(legacy graph with ids as labels, node info, edge info, stem,
    hyp_id) for a decorated dir, a gold-graph.json, or a legacy graph."""
    p = Path(path)
    if p.is_dir():
        p = p / "gold-graph.json"
    raw = json.loads(p.read_text())
    stem = p.parent.name if p.name == "gold-graph.json" else p.stem
    return prepare(raw, stem)


def prepare(raw, stem=""):
    """As `load`, from an in-memory native superset or legacy graph.
    Returns (legacy, node info, edge info, stem, hyp_id, semantics) —
    `semantics` is the graph's own `semantics` key when the decoration
    stamped one, else the calibration default (the engine's reading, which
    is the right one for every graph whatever it was decorated under)."""
    semantics = C.check_semantics(raw.get("semantics")
                                  or C.DEFAULT_SEMANTICS)
    if pf_core.is_native(raw):
        legacy = pf_core.from_native(copy.deepcopy(raw))
        nat_nodes = {n["id"]: n for n in raw["nodes"]}
        nat_edges = {(e["source"], e["target"]): e for e in raw["edges"]}
        hyp_id = raw.get("target")
    else:
        legacy = pf_core.normalize_legacy(copy.deepcopy(raw))
        nat_nodes = {n["id"]: n for n in raw["nodes"]}
        nat_edges = {(e["source"], e["target"]): e for e in raw["edges"]}
        hyp_id = next((n["id"] for n in raw["nodes"]
                        if n.get("ntype") == "hypothesis"), None)
    for n in legacy["nodes"]:
        n["label"] = n["id"]

    ninfo = {}
    for n in legacy["nodes"]:
        src = nat_nodes.get(n["id"], {})
        ninfo[n["id"]] = {
            "id": n["id"],
            "type": src.get("type") or n.get("ntype") or "",
            "prior": src.get("prior", n.get("prior")),
            "proposition": src.get("proposition") or src.get("label") or "",
            "blurb": src.get("prior_reason") or "",
            "template": src.get("prior_template") or "",
            "fuzzy": src.get("fuzzy") or "",
            "in": [], "out": [], "undercuts": [], "undercut_by": [],
        }
    einfo = {}
    for e in legacy["edges"]:
        src = nat_edges.get((e["source"], e["target"]), {})
        lr = e.get("lr")
        strict = C.is_legacy_strict(e) or C.is_legacy_strict(src)
        ucs = src.get("undercutter_ids") or pf_core.edge_gates(e)
        einfo[e["id"]] = {
            "id": e["id"], "source": e["source"], "target": e["target"],
            "type": src.get("type") or e.get("etype") or "",
            "strict": strict,
            "lr": None if strict else lr,
            "effect": ("strict — the cause necessarily brings about the "
                       "outcome"
                       if strict or lr is None else
                       C.lr_effect_phrase(lr, e["target"], semantics)),
            "relation": src.get("lr_reason") or "",
            "template": src.get("lr_template") or "",
            "fuzzy": src.get("fuzzy") or "",
            "undercutters": list(ucs),
        }
        ninfo[e["source"]]["out"].append(e["id"])
        ninfo[e["target"]]["in"].append(e["id"])
        for uc in ucs:
            if uc in ninfo:
                ninfo[uc]["undercuts"].append(e["id"])
            ninfo[e["source"]]["undercut_by"].append(uc)
    return legacy, ninfo, einfo, stem, hyp_id, semantics


# ── render + hit areas ─────────────────────────────────────────────────────

def render_svg(legacy, einfo, title):
    """The package render as SVG text, with hit-areas and edge badges."""
    from probability_flow.aspic.argument import Premise, _Claim
    from probability_flow.aspic.compile import _reachable
    from probability_flow.core import LoopySolver
    from probability_flow.visualization.image import (
        DPI,
        R_NODE,
        _bezier_point,
        _boundary,
        _ctrl_for_rad,
        _route_rad,
    )
    from probability_flow.visualization.layout import radial_positions
    conjs = legacy.get("conjunctions")
    arg = pf_core.to_argument(legacy["nodes"], legacy["edges"], conjs)
    claims = [c for c in _reachable(arg.target) if isinstance(c, _Claim)]
    positions = radial_positions(arg.target.compile(), arg.target)
    m = LoopySolver(arg.bn).marginals(None)
    values = {c: float(m[c][1]) for c in claims}
    ax = arg.render(values=values, beliefs=True, legend=True, colorbar=True,
                    layout="radial", positions=positions, title=title,
                    path=None)
    fig = ax.figure
    pos = {c: positions[c] for c in claims}
    eid_of = {(e["source"], e["target"]): e["id"] for e in legacy["edges"]}

    def marker_of(c):
        return "s" if isinstance(c, Premise) else "o"

    # node hit-areas (slightly larger than the drawn marker)
    for c in claims:
        x, y = pos[c]
        r = R_NODE * 1.12
        if marker_of(c) == "s":
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, fc="none",
                                   ec="none", zorder=9,
                                   gid=f"hit:node:{c.name}"))
        else:
            from matplotlib.patches import Circle
            ax.add_patch(Circle((x, y), r, fc="none", ec="none", zorder=9,
                                gid=f"hit:node:{c.name}"))

    # edge hit-curves + id badges, using the renderer's own geometry
    def _curve(u, v, attacks=None):
        cu = pos[u]
        if attacks:
            # the undercut arrow lands on the midpoint of the attacked edge's
            # drawn ARC (a bowed edge's curve, not its chord), as the renderer
            # draws it
            a, b = attacks
            _pts, s0, c0, e0 = _curve(a, b)
            end = _bezier_point(s0, c0, e0, 0.5)
            start = _boundary(cu, end, marker_of(u))
            rad = 0.0
        else:
            cv = pos[v]
            start = _boundary(cu, cv, marker_of(u))
            end = _boundary(cv, cu, marker_of(v))
            gdx, gdy = start[0] - end[0], start[1] - end[1]
            gd = math.hypot(gdx, gdy) or 1.0
            end = (end[0] + gdx / gd * 0.06, end[1] + gdy / gd * 0.06)
            obstacles = [(pos[n], R_NODE) for n in claims
                         if n is not u and n is not v]
            rad = _route_rad(start, end, obstacles, center=(0.0, 0.0))
        ctrl = _ctrl_for_rad(start, end, rad)
        pts = [_bezier_point(start, ctrl, end, t / 24) for t in range(25)]
        return pts, start, ctrl, end

    def _hit(gid, pts, badge, badge_at):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=9, alpha=0.0,
                solid_capstyle="round", zorder=8, gid=gid)
        if badge:
            bx, by = badge_at
            ax.text(bx, by, badge, fontsize=4.6, ha="center", va="center",
                    zorder=11, color="#1a1a1a", gid=f"badge:{gid}",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#fff7d6",
                              ec="#c9a227", lw=0.5))

    for c in claims:
        undercutters = {}
        for source, by in c._undercuts:
            undercutters.setdefault(source, []).append(by)
        srcs = [src for src, _lr, _k in c._edges] + list(c._strict)
        for src in srcs:
            eid = eid_of.get((src.name, c.name))
            pts, start, ctrl, end = _curve(src, c)
            if eid:
                f = 0.72 if not undercutters.get(src) else 0.6
                _hit(f"hit:edge:{eid}", pts, eid,
                     _bezier_point(start, ctrl, end, f))
            for by in undercutters.get(src, []):
                upts, ust, uct, uend = _curve(by, c, attacks=(src, c))
                tag = f"{by.name}|{eid or (src.name + '>' + c.name)}"
                _hit(f"hit:undercut:{tag}", upts, "uc",
                     _bezier_point(ust, uct, uend, 0.5))
        for srcs_, _leak, _rule in getattr(c, "_conjunctions", []):
            for src in srcs_:
                pts, start, ctrl, end = _curve(src, c)
                _hit(f"hit:conj:{src.name}|{c.name}", pts, "&",
                     _bezier_point(start, ctrl, end, 0.7))

    buf = io.StringIO()
    fig.savefig(buf, format="svg", dpi=DPI, bbox_inches="tight")
    svg = buf.getvalue()
    svg = svg[svg.index("<svg"):]
    # responsive: drop fixed pt size, keep viewBox
    head_end = svg.index(">")
    head = svg[:head_end]
    head = re.sub(r'\s(width|height)="[^"]*"', "", head)
    head += ' id="graph-svg" preserveAspectRatio="xMidYMid meet"'
    return head + svg[head_end:]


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
#graph .wrap{transform-origin:top left}
#graph svg{display:block;width:100%;height:auto;user-select:none}
#graph .wrap{min-width:320px}
#panel{width:440px;min-width:320px;border-left:1px solid var(--line);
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
#panel .pair{display:grid;grid-template-columns:auto 1fr;gap:4px 10px;font-size:13px}
#panel .pair b{color:var(--muted);font-weight:600}
#panel .hint{color:var(--muted);font-size:13px;margin-top:40px}
#panel .tabs{display:flex;gap:4px;margin:10px 0 6px;border-bottom:1px solid var(--line)}
#panel .tab{border:1px solid var(--line);border-bottom:none;background:#f4f2ec;border-radius:6px 6px 0 0;
            padding:4px 10px;font-size:12.5px;cursor:pointer;color:var(--muted)}
#panel .tab.on{background:#fff;color:var(--ink);font-weight:600;position:relative;top:1px}
#panel .num{font-size:14px;line-height:1.5;padding:8px 10px;background:#eef3fb;
            border-left:3px solid #4a6fb5;border-radius:4px}
#panel .conn{margin-top:14px;padding-top:8px;border-top:1px dashed var(--line)}
/* hit areas */
[id^="hit:"]{cursor:pointer}
[id^="hit:node:"] path{pointer-events:all;fill:transparent;transition:fill .08s}
[id^="hit:node:"]:hover path{fill:var(--hover)}
[id^="hit:node:"].sel path{fill:var(--sel)}
[id^="hit:edge:"] path,[id^="hit:undercut:"] path,[id^="hit:conj:"] path
  {pointer-events:stroke;stroke:transparent !important;stroke-opacity:1 !important}
[id^="hit:edge:"]:hover path,[id^="hit:undercut:"]:hover path,[id^="hit:conj:"]:hover path
  {stroke:var(--hover) !important}
[id^="hit:edge:"].sel path,[id^="hit:undercut:"].sel path,[id^="hit:conj:"].sel path
  {stroke:var(--sel) !important}
[id^="badge:"]{cursor:pointer}
"""

JS = r"""
const D = DATA;
const panel = document.getElementById('panel');
let selected = null, view = 'numeric', current = null;
function esc(s){return String(s ?? '').replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function ref(id, label){return `<a class="ref" data-ref="${esc(id)}">${esc(label||id)}</a>`;}
function sec(title, body){return `<section><h3>${title}</h3>${body}</section>`;}
function propOf(nid){const n=D.nodes[nid];return n&&n.proposition?esc(n.proposition):'<span class="empty">(no proposition)</span>';}
function edgeLine(eid){const e=D.edges[eid];if(!e)return esc(eid);
  return `${ref('edge:'+eid, eid)} &nbsp;<span style="color:#666">${esc(e.source)} → ${esc(e.target)}</span>`;}
function tabs(){const names={numeric:'Numeric (judge)',fuzzy:'Fuzzy',parts:'Parts'};
  return `<div class="tabs">${Object.keys(names).map(v=>`<button class="tab${v===view?' on':''}" data-v="${v}">${names[v]}</button>`).join('')}</div>`;}
// number semantics (calibration.SEMANTICS): 'odds' = edge numbers are odds
// ratios and node numbers baselines given no evidence; 'lr' = the legacy
// likelihood-ratio / prior wording
const ABBR = D.semantics==='odds' ? 'OR' : 'LR';
function render(h2, sub, views, connections){
  let h=`<h2>${h2}</h2><div class="sub">${sub}</div>`+tabs();
  h+=`<div class="view">${views[view]||'<div class="empty">(nothing for this view)</div>'}</div>`;
  if(connections) h+=`<div class="conn">${connections}</div>`;
  panel.innerHTML=h; wire();
}
function nodeViews(nid){
  const n=D.nodes[nid]; const beliefs=D.beliefs||{};
  // native graphs type the hypothesis node 'root' (probability-flow's name); legacy 'hypothesis'
  const isHyp=['root','hypothesis'].includes((n.type||'').toLowerCase())||nid===D.hypothesis;
  const prior=n.prior!=null?Number(n.prior):null;
  let numeric=sec('Proposition', `<div class="prop">${propOf(nid)}</div>`);
  if(prior!=null){
    const p=prior.toFixed(2), q=isHyp?' (the question in dispute)':'';
    if(D.semantics==='odds'){
      const gloss=n.in.length?`if none of the causes the case puts forward for it held, the probability that this claim is true would be <b>${p}</b>`:`taken on its own (nothing in the case bears on it), the probability that this claim is true is <b>${p}</b>`;
      numeric+=sec('Baseline probability', `<div class="num">P = <b>${p}</b> — ${gloss}${q}.</div>`);
    } else {
      numeric+=sec('Prior probability', `<div class="num">P = <b>${p}</b> — before any other evidence in the case is weighed, the probability that this claim is true is <b>${p}</b>${q}.</div>`);
    }
  }
  if(beliefs[nid]!=null) numeric+=sec('Belief under the full graph', `<div class="num">P = <b>${Number(beliefs[nid]).toFixed(3)}</b> (LoopySolver, no evidence observed)</div>`);
  const fuzzy=n.fuzzy?sec('Fuzzy', `<div class="text">${esc(n.fuzzy)}</div>`):'<div class="empty">(no fuzzy text on this node)</div>';
  let parts=n.blurb?sec('Baseline blurb (raw)', `<div class="text">${esc(n.blurb)}</div>`):'<div class="empty">(no blurb — hypothesis/axiom, or template-only)</div>';
  if(n.template) parts+=sec('Template (calibrated prior sentence)', `<div class="text">${esc(n.template)}</div>`);
  return {numeric, fuzzy, parts};
}
function nodeConnections(nid){
  const n=D.nodes[nid]; let h='';
  if(n.out.length) h+=sec('Acts on (its outcomes)', n.out.map(e=>`<div>${edgeLine(e)}</div>`).join(''));
  if(n.in.length) h+=sec('Its causes', n.in.map(e=>`<div>${edgeLine(e)}</div>`).join(''));
  if(n.undercuts.length) h+=sec('Undercuts', n.undercuts.map(e=>`<div>${edgeLine(e)}</div>`).join(''));
  if(n.undercut_by.length) h+=sec('Its outgoing edge is undercut by', n.undercut_by.map(u=>`<div>${ref('node:'+u,u)}</div>`).join(''));
  return h;
}
function showNode(nid){
  const n=D.nodes[nid]; if(!n) return;
  current=()=>render(`<span class="kind">node</span>${esc(nid)}`,
    `${esc(n.type||'')}${n.prior!=null?` · prior ${Number(n.prior).toFixed(2)}`:''}`,
    nodeViews(nid), nodeConnections(nid));
  current();
}
function edgeViews(eid){
  const e=D.edges[eid];
  let numeric=sec('Cause (source, parent)', `<div>${ref('node:'+e.source,e.source)}</div><div class="prop">${propOf(e.source)}</div>`);
  numeric+=sec('Outcome (target, child)', `<div>${ref('node:'+e.target,e.target)}</div><div class="prop">${propOf(e.target)}</div>`);
  numeric+=sec(e.strict?'Strength':(D.semantics==='odds'?'Odds ratio':'Likelihood ratio'),
    `<div class="num">${e.lr!=null?`${ABBR} = <b>${Number(e.lr).toFixed(3)}</b> — `:''}${esc(e.effect)}.</div>`);
  const fuzzy=e.fuzzy?sec('Fuzzy', `<div class="text">${esc(e.fuzzy)}</div>`):'<div class="empty">(no fuzzy text on this edge)</div>';
  let parts=e.relation?sec('Relation (mechanism + exception, raw)', `<div class="text">${esc(e.relation)}</div>`):'<div class="empty">(no reason — strict edge or unreasoned)</div>';
  if(e.template) parts+=sec('Template (calibrated strength sentence)', `<div class="text">${esc(e.template)}</div>`);
  return {numeric, fuzzy, parts};
}
function edgeConnections(eid){
  const e=D.edges[eid];
  return e.undercutters.length?sec('Undercut by', e.undercutters.map(u=>`<div>${ref('node:'+u,u)}</div>`).join('')):'';
}
function showEdge(eid){
  const e=D.edges[eid]; if(!e) return;
  current=()=>render(`<span class="kind">edge</span>${esc(eid)}`,
    `${esc(e.type||'')} · ${esc(e.source)} → ${esc(e.target)}${e.lr!=null?` · ${ABBR} ${Number(e.lr).toFixed(3)}`:''}`,
    edgeViews(eid), edgeConnections(eid));
  current();
}
function showUndercut(tag){
  const [by, eid] = tag.split('|');
  let h=`<h2><span class="kind">undercut</span>${esc(by)} ⟂ ${esc(eid)}</h2>`;
  h+=`<div class="sub">the undercutter's claim, if established, voids the attacked edge's relation</div>`;
  h+=sec('Undercutter', `<div>${ref('node:'+by,by)}</div><div class="prop">${propOf(by)}</div>`);
  if(D.edges[eid]){const e=D.edges[eid];
    h+=sec('Attacked edge', `<div>${edgeLine(eid)}</div>`);
    h+=sec('Its relation', e.relation?`<div class="text">${esc(e.relation)}</div>`:'<div class="empty">(none)</div>');}
  current=null; panel.innerHTML=h; wire();
}
function showConj(tag){
  const [src, tgt] = tag.split('|');
  let h=`<h2><span class="kind">conjunction link</span>${esc(src)} & → ${esc(tgt)}</h2>`;
  h+=sec('Member', `<div>${ref('node:'+src,src)}</div><div class="prop">${propOf(src)}</div>`);
  h+=sec('Conjunctive conclusion', `<div>${ref('node:'+tgt,tgt)}</div><div class="prop">${propOf(tgt)}</div>`);
  current=null; panel.innerHTML=h; wire();
}
function select(id){
  document.querySelectorAll('.sel').forEach(el=>el.classList.remove('sel'));
  const el=document.getElementById(id); if(el) el.classList.add('sel');
  selected=id;
  if(id.startsWith('hit:node:')) showNode(id.slice(9));
  else if(id.startsWith('hit:edge:')) showEdge(id.slice(9));
  else if(id.startsWith('hit:undercut:')) showUndercut(id.slice(13));
  else if(id.startsWith('hit:conj:')) showConj(id.slice(9));
}
function wire(){
  panel.querySelectorAll('a.ref').forEach(a=>a.addEventListener('click',()=>{
    const r=a.dataset.ref; select('hit:'+r);}));
  panel.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>{view=b.dataset.v; if(current) current();}));
}
document.querySelectorAll('[id^="hit:"]').forEach(el=>el.addEventListener('click',ev=>{ev.stopPropagation();select(el.id);}));
document.querySelectorAll('[id^="badge:"]').forEach(el=>el.addEventListener('click',ev=>{ev.stopPropagation();select(el.id.slice(6));}));
document.addEventListener('keydown',ev=>{if(ev.key==='Escape'){document.querySelectorAll('.sel').forEach(el=>el.classList.remove('sel'));current=null;panel.innerHTML=HINT;}});
// zoom: 100% = the figure's natural size (viewBox points -> CSS px), scrollable;
// "fit" scales to the pane width
let zoom=1; const wrap=document.querySelector('#graph .wrap');
const svgEl=document.getElementById('graph-svg');
const natW=(svgEl.viewBox.baseVal.width||900)*96/72;
function setZoom(z){zoom=Math.max(.3,Math.min(5,z));wrap.style.width=Math.round(natW*zoom)+'px';
  document.getElementById('zl').textContent=Math.round(zoom*100)+'%';}
document.getElementById('zin').onclick=()=>setZoom(zoom*1.25);
document.getElementById('zout').onclick=()=>setZoom(zoom/1.25);
document.getElementById('zreset').onclick=()=>setZoom(1);
document.getElementById('zfit').onclick=()=>{const pane=document.getElementById('graph');
  setZoom((pane.clientWidth-24)/natW);};
setZoom(1);
const HINT = panel.innerHTML;
const sel = document.getElementById('picker');
Object.keys(D.nodes).sort().forEach(n=>{const o=document.createElement('option');o.value='hit:node:'+n;o.textContent=n;sel.appendChild(o);});
Object.keys(D.edges).sort((a,b)=>parseInt(a.slice(1))-parseInt(b.slice(1))).forEach(e=>{const o=document.createElement('option');o.value='hit:edge:'+e;o.textContent=e+'  ('+D.edges[e].source+' → '+D.edges[e].target+')';sel.appendChild(o);});
sel.onchange=()=>{if(sel.value) select(sel.value);};
"""


def build_html(svg, ninfo, einfo, beliefs, title, subtitle, hyp_id=None,
               semantics=C.DEFAULT_SEMANTICS):
    data = {"nodes": ninfo, "edges": einfo, "beliefs": beliefs,
            "hypothesis": hyp_id, "semantics": C.check_semantics(semantics)}
    data_js = json.dumps(data).replace("</", "<\\/")
    if semantics == "odds":
        numbers = ("the explicit baseline probability (given none of the "
                   "node's causes) / odds ratio")
    else:
        numbers = "the explicit prior probability / likelihood ratio"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style></head>
<body>
<header><h1>{html.escape(title)}</h1><span class="meta">{html.escape(subtitle)}</span>
<span class="zoom"><select id="picker"><option value="">jump to…</option></select>
<button id="zout">−</button><span id="zl">100%</span><button id="zin">+</button>
<button id="zreset">100%</button><button id="zfit">fit</button></span></header>
<main>
<div id="graph"><div class="wrap">{svg}</div></div>
<aside id="panel"><div class="hint">Click any node (disc/box) or edge (its curve or
its <b>eNN</b> badge) to read its text here. <b>Numeric (judge)</b> shows the
proposition with {numbers} (number semantics: <b>{semantics}</b>); <b>Fuzzy</b>
shows the fuzzy field only; <b>Parts</b> shows the raw blurb / reason + template. Links in
the panel jump to neighbours; Esc clears; ±/100%/fit zoom; the picker lists every
id.</div></aside>
</main>
<script>const DATA = {data_js};</script>
<script>{JS}</script>
</body></html>"""


def write_viewer(source, out, title=None, layout_name="radial"):
    """Render `source` (dict or path: native superset gold, legacy graph,
    or a decorated dir) to a self-contained viewer.html at `out`. Returns
    the output path. A probability-flow 1.2 (causal-graph) decoration or
    document is handed to `nl_wrapper.cg_viewer`, which draws pf's own
    tree picture (its `layout_name`: tree | layered). The radial argument
    picture is this 0.x viewer's: 0.x graphs are always radial, and the
    default `layout_name` here maps to the tree for 1.x documents."""
    from . import cg_viewer
    try:
        probe = cg_viewer._load_source(source)[0]
    except Exception:            # noqa: BLE001 — not a readable gold; fall through
        probe = None
    if isinstance(probe, dict) and probe.get("schema") == "causal-graph":
        return cg_viewer.write_viewer(
            source, out, title=title,
            layout_name="tree" if layout_name == "radial" else layout_name)
    if isinstance(source, (str, Path)):
        legacy, ninfo, einfo, stem, hyp_id, semantics = load(source)
    else:
        legacy, ninfo, einfo, stem, hyp_id, semantics = prepare(source, "")
    n_nodes, n_edges = len(legacy["nodes"]), len(legacy["edges"])
    title = title or f"{stem or 'graph'} — decorated graph"
    svg = render_svg(legacy, einfo, title=f"{n_nodes} nodes, {n_edges} edges")
    from probability_flow.aspic.argument import _Claim
    from probability_flow.aspic.compile import _reachable
    from probability_flow.core import LoopySolver
    arg = pf_core.to_argument(legacy["nodes"], legacy["edges"],
                              legacy.get("conjunctions"))
    m = LoopySolver(arg.bn).marginals(None)
    beliefs = {c.name: float(m[c][1]) for c in _reachable(arg.target)
               if isinstance(c, _Claim)}
    hyp_p = beliefs.get(hyp_id)
    subtitle = (f"{n_nodes} nodes · {n_edges} edges"
                + (f" · hypothesis P={hyp_p:.3f}" if hyp_p is not None else ""))
    page = build_html(svg, ninfo, einfo, beliefs, title, subtitle,
                      hyp_id=hyp_id, semantics=semantics)
    out = Path(out)
    out.write_text(page)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(
        description="Interactive viewer for a decorated graph.")
    ap.add_argument("graph", help="decorated dir (with gold-graph.json) or "
                                  "a native/legacy graph json")
    ap.add_argument("-o", "--out", default=None,
                    help="output html (default: <dir>/viewer.html or "
                         "<graph>.viewer.html)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--layout", default="radial",
                    choices=["radial", "tree", "layered"],
                    help="1.x documents: tree — pf's own picture, the default "
                         "(the 0.x default name 'radial' maps to it) — or "
                         "layered (plain SVG); 0.x graphs are always radial")
    args = ap.parse_args(argv)
    p = Path(args.graph)
    out = Path(args.out) if args.out else (
        p / "viewer.html" if p.is_dir() else p.with_suffix(".viewer.html"))
    write_viewer(args.graph, out, title=args.title, layout_name=args.layout)
    print(f"Wrote {out}  ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
