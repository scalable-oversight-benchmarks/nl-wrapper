# ruff: noqa: E501 — embedded CSS/JS and long table rows
"""The viewer's page: its HTML, CSS and script around the data
(`build_html`). Two modes share it: the internal viewer of a run (the
document with its QC report: `JS_QC`) and the outsider's (the final graph
with its issues file and ledger: `outsider.JS_FINAL`)."""
import html
import json

from . import outsider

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
header select{max-width:220px}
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
#panel .num{font-size:14px;line-height:1.5;padding:8px 10px;background:#eef3fb;
            border-left:3px solid #4a6fb5;border-radius:4px}
#panel .conn{margin-top:14px;padding-top:8px;border-top:1px dashed var(--line)}
header #issuesbtn{margin-right:8px}
#panel a.back{display:inline-block;margin-bottom:8px;font-size:12.5px;color:#4a6fb5;cursor:pointer}
#panel details.iss{margin:6px 0;border-left:3px solid #bbb;padding:4px 8px;background:#fcfcfa;border-radius:3px}
#panel details.iss>summary{cursor:pointer;font-size:12.5px;line-height:1.45;list-style-position:outside}
#panel details.iss .ihead{color:#333;margin-top:2px}
#panel details.iss .irow{font-size:12px;margin:5px 0 0;white-space:pre-wrap;line-height:1.4;color:#444}
#panel details.iss .irow b{color:var(--muted);font-weight:600;text-transform:uppercase;font-size:10.5px;letter-spacing:.05em;display:block}
#panel details.more{margin-top:6px}
#panel details.more>summary{cursor:pointer;font-size:12px;color:var(--muted)}
#panel .dec{white-space:pre-wrap;font-size:14.5px;line-height:1.55;padding:10px 12px;background:#fff;
            border:1px solid var(--line);border-radius:4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:11.5px;color:var(--muted);padding:4px 16px;border-bottom:1px solid var(--line);background:#fff}
.legend span::before{content:"";display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
.legend .hyp::before{background:#fbf1cc;border:2px solid #b8860b}
.legend .root::before{background:#eef3fb;border:1px solid #4a6fb5}
.legend .claim::before{background:#fff;border:1px solid #4a6fb5}
.legend .def::before{background:#e8f5e9;border:1px dashed #2e7d32}
.legend .ev::before{background:#f2f2f2;border:1px dashed #888}
.legend .gate::before{background:#8a3ab9;border-radius:50%}
.legend .tree-hyp::before{background:#fff;border:2px solid #1b1f24}
.legend .tree-def::before{background:#f4f7fb;border:1px solid #9aa5b1}
#tip{position:fixed;display:none;max-width:360px;padding:6px 9px;background:#1f2328;color:#fff;
     font-size:12px;line-height:1.4;border-radius:5px;pointer-events:none;z-index:10}
@media (max-width: 900px){
  header{flex-wrap:wrap} .legend{flex-wrap:wrap}
  main{flex-direction:column;height:auto} #graph{max-height:60vh}
  #panel{width:auto;border-left:none;border-top:1px solid var(--line)}
}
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


#: the internal viewer's own styles (its tabs, status colours and issue list)
CSS_QC = """
#panel .tabs{display:flex;gap:4px;margin:10px 0 6px;border-bottom:1px solid var(--line)}
#panel .tab{border:1px solid var(--line);border-bottom:none;background:#f4f2ec;border-radius:6px 6px 0 0;
            padding:4px 10px;font-size:12.5px;cursor:pointer;color:var(--muted)}
#panel .tab.on{background:#fff;color:var(--ink);font-weight:600;position:relative;top:1px}
#panel .unres{margin:4px 0 10px;padding:8px 10px;background:#fdf1ec;border-left:3px solid #c0502a;border-radius:4px}
#panel .unres-h{font-size:12px;font-weight:600;color:#a03c1c;margin-bottom:3px}
#panel .unres-l{font-size:12.5px;line-height:1.45;color:#5a3022;margin-top:3px}
header #issuesbtn.bad{border-color:#c0502a;color:#a03c1c;font-weight:600}
#panel .ilegend{font-size:12px;color:var(--muted);margin:6px 0 12px;line-height:1.6}
#panel .irule{margin-top:10px;line-height:1.45}
#panel .ihow{margin-top:14px;padding-top:8px;border-top:1px dashed var(--line)}
#panel details.kind{margin:8px 0;border:1px solid var(--line);border-radius:6px;background:#fff}
#panel details.kind>summary{padding:7px 10px;cursor:pointer;font-weight:600;font-size:13.5px}
#panel details.kind>summary .cnt{float:right;font-weight:400}
#panel .kbody{padding:0 10px 8px}
#panel .kdesc{font-size:12.5px;color:#555;line-height:1.45;margin:0 0 8px;padding:6px 8px;background:#f7f6f2;border-radius:4px}
#panel .st{display:inline-block;font-size:10.5px;border-radius:9px;padding:0 7px;margin-right:4px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
#panel .st-unresolved{background:#fbe3da;color:#a03c1c} #panel details.iss.s-unresolved{border-left-color:#c0502a;background:#fdf6f3}
#panel .st-disputed{background:#e4eaf7;color:#35538f} #panel details.iss.s-disputed{border-left-color:#4a6fb5}
#panel .st-unconfirmed{background:#eeeeea;color:#666} #panel details.iss.s-unconfirmed{border-left-color:#bbb}
#panel .st-error{background:#f6ead0;color:#8a5a00} #panel details.iss.s-error{border-left-color:#c9a227}
#panel .st-known{background:#e4eaf7;color:#35538f} #panel details.iss.s-known{border-left-color:#4a6fb5}
#panel .st-unchecked{background:#eeeeea;color:#666} #panel details.iss.s-unchecked{border-left-color:#bbb}
#panel .itag{font-size:11px;color:var(--muted);margin-right:4px}
#panel .unjudged{font-size:12px;color:#666;margin-top:8px}
#panel .clean{font-size:12px;color:var(--muted);margin-top:14px;line-height:1.5}
#panel .subtabs{display:flex;gap:6px;margin:12px 0 6px}
#panel .subtab{border:1px solid var(--line);background:#f4f2ec;border-radius:12px;padding:2px 11px;
               font-size:12px;cursor:pointer;color:var(--muted)}
#panel .subtab.on{background:#4a6fb5;border-color:#4a6fb5;color:#fff;font-weight:600}
#panel .decnote{color:var(--muted);font-size:12px;margin-bottom:6px}
#panel .ctx{font-size:13px;line-height:1.5;color:#444;padding:8px 10px;background:#fbf8ef;border-radius:4px}
#panel .ctx .arrow{color:var(--muted);margin:0 4px}
#panel .ctxlabel{font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
"""


#: shared by both modes: helpers, selection, zoom, the tooltip. A mode's
#: script (JS_QC here, `outsider.JS_FINAL`) defines showNode, showEdge,
#: showGate, showEvidence, showConj, showIssues, saveOpen and pickLabel;
#: JS_RUN then wires the page
JS_CORE = r"""
const D = DATA;
const panel = document.getElementById('panel');
let selected = null, view = 'numbers', decView = 'fuzzy', current = null;
function esc(s){return String(s ?? '').replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function ref(id, label){return `<a class="ref" data-ref="${esc(id)}">${esc(label||id)}</a>`;}
function sec(title, body){return `<section><h3>${title}</h3>${body}</section>`;}
function num(s){return `<div class="num">${s}</div>`;}
function f3(x){return x==null?'—':Number(x).toFixed(3);}
const ISS = D.issues;              // the issue list, or null without one
let fromIssues = false;            // an item opened from the issue list: offer the way back
function propOf(nid){const n=D.nodes[nid];return n&&n.proposition?esc(n.proposition):'<span class="empty">(no proposition)</span>';}
function edgeLine(eid){const e=D.edges[eid];if(!e)return esc(eid);
  return `${ref('edge:'+eid, eid)} &nbsp;<span style="color:#666">${esc(e.source)} → ${esc(e.target)}</span>`;}
"""


#: the internal viewer's panels (a run's document with its QC report): the
#: Numbers / Decorations tabs and the issue list by kind of check
JS_QC = r"""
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
// ── QC issues (D.issues, from the run's qc_report.json; null without one) ──
const openKinds = new Set();       // the kinds left open in the issue list
const stBadge = s=>`<span class="st st-${s}" title="${esc(ISS.status[s][1])}">${esc(ISS.status[s][0])}</span>`;
function issueCard(it){
  const rows=it.rows.map(([k,v])=>`<div class="irow"><b>${esc(k)}</b>${esc(v)}</div>`).join('');
  return `<details class="iss s-${it.status}"><summary>${stBadge(it.status)}${it.tag?`<span class="itag">${esc(it.tag)}</span>`:''}`
    +`${it.refs.map(r=>ref(r[0],r[1])).join(' · ')}<div class="ihead">${esc(it.head)}</div></summary>${rows}</details>`;
}
function countLine(items){
  return Object.keys(ISS.status).map(s=>[s,items.filter(i=>i.status===s).length])
    .filter(([,n])=>n).map(([s,n])=>`${n} ${ISS.status[s][0]}`).join(' · ');
}
function issuesHtml(){
  const c=ISS.counts, live=ISS.kinds.filter(k=>k.items.length||k.unjudged.length);
  let h=`<h2><span class="kind">qc</span>Issues</h2><div class="sub">${countLine(ISS.kinds.flatMap(k=>k.items))||'no issues'}, across ${live.length} kind${live.length===1?'':'s'} of check</div>`;
  h+=`<div class="ilegend">${Object.keys(ISS.status).map(s=>`${stBadge(s)} ${esc(ISS.status[s][1])}`).join('<br>')}`
    +`<div class="irule">${esc(ISS.rule||'')}</div>`
    +`<div class="ihow">Open a kind for what it checks; open an issue for its details; links jump to the items.</div></div>`;
  for(const k of live){
    // each unchecked item as its own key, the claims in it linked
    const keyHtml=u=>u.key.split(/(->|\/|\|)/).map(w=>{const r=u.refs.find(r=>r[1]===w);
      return r?ref(r[0],w):w==='->'?'→':esc(w);}).join('');
    const un=k.unjudged.length?`<div class="unjudged">Unchecked: ${k.unjudged.length} item${k.unjudged.length>1?'s':''} changed after this check last judged ${k.unjudged.length>1?'them':'it'}, and went unjudged on the final text — ${k.unjudged.map(keyHtml).join(' · ')}</div>`:'';
    h+=`<details class="kind" data-k="${esc(k.key)}"${openKinds.has(k.key)?' open':''}><summary>${esc(k.title)}<span class="cnt">${countLine(k.items)||(k.unjudged.length+' unjudged')}</span></summary>`
      +`<div class="kbody"><div class="kdesc">${esc(k.desc||'(no description for this check)')}</div>${k.items.map(issueCard).join('')}${un}</div></details>`;
  }
  const clean=ISS.kinds.filter(k=>!k.items.length&&!k.unjudged.length);
  if(clean.length) h+=`<div class="clean">No issues: ${clean.map(k=>esc(k.title)).join(' · ')}</div>`;
  return h;
}
function showIssues(){
  document.querySelectorAll('.sel').forEach(el=>el.classList.remove('sel'));
  selected=null; fromIssues=false;
  current=()=>{panel.innerHTML=issuesHtml(); panel.dataset.view='issues'; wire();
    panel.querySelectorAll('details.kind').forEach(d=>d.addEventListener('toggle',()=>{
      if(d.open) openKinds.add(d.dataset.k); else openKinds.delete(d.dataset.k);}));};
  current(); panel.scrollTop=0;
}
// the issues one item is named in (its partners shown on each card)
function itemIssues(vid){
  if(!ISS) return null;
  const mine=ISS.kinds.flatMap(k=>k.items.filter(it=>it.refs.some(r=>r[0]===vid)).map(it=>({...it, tag:k.title+(it.tag?' · '+it.tag:'')})));
  if(!mine.length) return '';
  const un=mine.filter(i=>i.status==='unresolved'), rest=mine.filter(i=>i.status!=='unresolved');
  let h='';
  if(un.length) h+=`<div class="unres"><div class="unres-h">⚠ shipped with ${un.length} unresolved QC issue${un.length>1?'s':''}</div>${un.map(issueCard).join('')}</div>`;
  if(rest.length) h+=`<details class="more"><summary>${rest.length} QC note${rest.length>1?'s':''} (${countLine(rest)})</summary>${rest.map(issueCard).join('')}</details>`;
  return h;
}
function render(h2, sub, views, connections, item){
  const box=selected!=null?itemIssues(selected.slice(4)):null;
  let h=(fromIssues?'<a class="back">← back to the issue list</a>':'')
    +`<h2>${h2}</h2><div class="sub">${sub}</div>`+(box==null?unresolvedBox(item):box)+tabs();
  h+=`<div class="view">${views[view]||'<div class="empty">(nothing for this view)</div>'}</div>`;
  if(connections) h+=`<div class="conn">${connections}</div>`;
  panel.innerHTML=h; panel.dataset.view='item'; wire();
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
function saveOpen(){
  panel.querySelectorAll('details.kind').forEach(d=>{if(d.open) openKinds.add(d.dataset.k); else openKinds.delete(d.dataset.k);});
}
// the picker's label for one item, by its kind
function pickLabel(kind, k, x){
  const warn=(x&&x.unresolved&&x.unresolved.length)?'⚠ ':'';
  return warn+({node:k, edge:k+'  ('+x.source+' → '+x.target+')', gate:'gate '+k,
                conj:'constituent '+k, ev:'evidence '+k+' ('+x.claim+')'}[kind]);
}
"""


JS_RUN = r"""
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
  panel.querySelectorAll('a.ref').forEach(a=>a.addEventListener('click',ev=>{
    ev.preventDefault(); ev.stopPropagation();
    if(panel.dataset.view==='issues'){ fromIssues=true; saveOpen(); }
    select('hit:'+a.dataset.ref); panel.scrollTop=0;}));
  panel.querySelectorAll('a.back').forEach(a=>a.addEventListener('click',showIssues));
  panel.querySelectorAll('.tab').forEach(b=>b.addEventListener('click',()=>{view=b.dataset.v; if(current) current();}));
  panel.querySelectorAll('.subtab').forEach(b=>b.addEventListener('click',()=>{decView=b.dataset.d; if(current) current();}));
}
document.querySelectorAll('[id^="hit:"]').forEach(el=>el.addEventListener('click',ev=>{ev.stopPropagation();fromIssues=false;select(el.id);}));
document.querySelectorAll('[id^="badge:"]').forEach(el=>el.addEventListener('click',ev=>{ev.stopPropagation();fromIssues=false;select(el.id.slice(6));}));
document.addEventListener('keydown',ev=>{if(ev.key==='Escape'){document.querySelectorAll('.sel').forEach(el=>el.classList.remove('sel'));current=null;selected=null;fromIssues=false;panel.innerHTML=HINT;panel.dataset.view='';}});
const ibtn=document.getElementById('issuesbtn'); if(ibtn) ibtn.onclick=showIssues;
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
function opt(v, t){const o=document.createElement('option');o.value=v;o.textContent=t;sel.appendChild(o);}
const natural=(a,b)=>a.localeCompare(b, undefined, {numeric:true});
Object.keys(D.nodes).sort(natural).forEach(n=>opt('hit:node:'+n, pickLabel('node', n, D.nodes[n])));
Object.keys(D.edges).sort((a,b)=>parseInt(a.slice(1))-parseInt(b.slice(1))).forEach(e=>opt('hit:edge:'+e, pickLabel('edge', e, D.edges[e])));
Object.keys(D.gates).sort(natural).forEach(k=>opt('hit:gate:'+k, pickLabel('gate', k, D.gates[k])));
Object.keys(D.conj).sort(natural).forEach(k=>opt('hit:conj:'+k, pickLabel('conj', k, D.conj[k])));
Object.keys(D.evidence).sort(natural).forEach(k=>opt('hit:ev:'+k, pickLabel('ev', k, D.evidence[k])));
sel.onchange=()=>{if(sel.value){fromIssues=false;select(sel.value);}};
// what an item is, on hover: a box shows its id and a few of its words only
const tip=document.createElement('div'); tip.id='tip'; document.body.appendChild(tip);
function tipText(id){
  const [kind, k]=[id.split(':')[1], id.split(':').slice(2).join(':')];
  const cut=s=>{s=String(s||''); return s.length>220?s.slice(0,217)+'…':s;};
  if(kind==='node'&&D.nodes[k]) return k+': '+cut(D.nodes[k].proposition);
  if(kind==='ev'&&D.evidence[k]) return 'report on '+D.evidence[k].claim+': '+cut(D.evidence[k].observation);
  if(kind==='edge'&&D.edges[k]) return D.edges[k].source+' → '+D.edges[k].target+': '+cut((D.edges[k].decorations||{}).fuzzy);
  if(kind==='gate'&&D.gates[k]) return 'gate '+D.gates[k].node+' on '+D.gates[k].source+' → '+D.gates[k].target;
  if(kind==='conj'&&D.conj[k]) return 'part '+D.conj[k].source+' of '+D.conj[k].target;
  return '';
}
document.querySelectorAll('[id^="hit:"]').forEach(el=>{
  el.addEventListener('mousemove',ev=>{const t=tipText(el.id); if(!t){tip.style.display='none';return;}
    tip.textContent=t; tip.style.display='block';
    tip.style.left=Math.min(ev.clientX+14, window.innerWidth-380)+'px'; tip.style.top=(ev.clientY+16)+'px';});
  el.addEventListener('mouseleave',()=>{tip.style.display='none';});});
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


_HINT_QC = """
<b>Numbers</b> shows the proposition with the numbers the text must land —
starting credence, the two odds factors, the gated pair, the observation's
likelihoods — and pf's posteriors; <b>Decorations</b> shows the item's
<code>metadata.decorations</code>: <b>Numeric</b> (exact numbers, for checking),
<b>Template</b> (band words) and <b>Fuzzy</b> (the generated text). Links jump to
neighbours; Esc clears; ±/100%/fit zoom; the picker lists every id. Semantics: <b>{semantics}</b>."""


def build_html(svg, data, title, subtitle, wrap_class="", final=False):
    """The page around the picture. `final`: the outsider's viewer (the
    final graph, its issues file and ledger: `outsider`), which says nothing
    of the pipeline; else the internal one, with the run's QC report."""
    data_js = json.dumps(data).replace("</", "<\\/")
    tree = wrap_class == "mpl"
    iss = data.get("issues")
    if final:
        legend = outsider.LEGEND if tree else _LEGEND_LAYERED
        hint, css, js = outsider.HINT, CSS + outsider.CSS_FINAL, outsider.JS_FINAL
        button = outsider.button(iss) if iss else ""
    else:
        legend = _LEGEND_TREE if tree else _LEGEND_LAYERED
        hint, css, js = _HINT_TREE if tree else _HINT_LAYERED, CSS + CSS_QC, JS_QC
        button = ""
        if iss:
            c = iss["counts"]
            notes = sum(n for s, n in c.items() if s != "unresolved")
            button = (f'<button id="issuesbtn" class="{"bad" if c["unresolved"] else ""}">'
                      f'{iss.get("title", "QC issues")}: '
                      f'{c["unresolved"]} unresolved · {notes} other</button>')
            hint += (" <b>QC issues</b> (top right) lists every finding and advisory "
                     "note of the run's checks by kind.")
        hint += _HINT_QC.format(semantics=html.escape(str(data.get("semantics"))))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{css}</style></head>
<body>
<header><h1>{html.escape(title)}</h1><span class="meta">{html.escape(subtitle)}</span>
<span class="zoom">{button}<select id="picker"><option value="">jump to…</option></select>
<button id="zout">−</button><span id="zl">100%</span><button id="zin">+</button>
<button id="zreset">100%</button><button id="zfit">fit</button></span></header>
{legend}
<main>
<div id="graph"><div class="wrap {wrap_class}">{svg}</div></div>
<aside id="panel"><div class="hint">{hint}</div></aside>
</main>
<script>const DATA = {data_js};</script>
<script>{JS_CORE}{js}{JS_RUN}</script>
</body></html>"""