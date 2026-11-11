# ruff: noqa: E501 — embedded CSS/JS
"""The outsider's viewer (final-viewer.html): the final graph read with its
issues file and, after a review, its ledger. Everything it says comes from
those three files, in their words: no check names, no pipeline terms.

`final_issues` builds the page's issue data; `JS_FINAL` draws the panels
(the same functions the internal mode defines in `page.JS_QC`)."""

#: the statuses the issue list always shows a fold for; the other two
#: (not re-checked, not judged) get one only when they hold an issue: they
#: are meant to be empty when a review ends
ALWAYS_SHOWN = ("unresolved", "disputed")


def _refs(data):
    """item (an issues-file item) -> [viewer id, label], or None."""
    edge_of = {(e["source"], e["target"]): k for k, e in data["edges"].items()}

    def ref(x):
        t, i = x.get("type"), x.get("id")
        if t == "claim":
            return [f"node:{i}", i]
        if t == "link":
            k = edge_of.get((x.get("source"), x.get("target")))
            return k and [f"edge:{k}", f"{x['source']} → {x['target']}"]
        if t == "gate":
            return [f"gate:{i}", f"gate {x.get('gate')} on {x.get('source')} → {x.get('target')}"]
        if t == "report":
            return [f"ev:{i}", f"report on {x.get('claim')}"]
        if t == "part":
            return [f"conj:{i}", f"part {x.get('part')} of {x.get('whole')}"]
        return None
    return ref


def _changed(data, listed):
    """{viewer id: [what the review changed about it]} from the final
    graph's `metadata.review.changes`."""
    edge_of = {f"{e['source']}->{e['target']}": f"edge:{k}" for k, e in data["edges"].items()}
    out = {}

    def add(vid, what):
        if vid and what not in out.setdefault(vid, []):
            out[vid].append(what)
    for key, ids in (listed or {}).items():
        if key == "texts_rewritten":
            for fam, items in (ids or {}).items():
                for i in items:
                    add({"claims": f"node:{i}", "starting_credences": f"node:{i}",
                         "links": edge_of.get(i), "gates": f"gate:{i}",
                         "reports": f"ev:{i}", "parts": f"conj:{i}"}.get(fam),
                        {"claims": "The review reworded this claim.",
                         "starting_credences": "The review rewrote its starting-credence text.",
                         "links": "The review rewrote this link's text.",
                         "gates": "The review rewrote this gate's text.",
                         "reports": "The review rewrote this report.",
                         "parts": "The review rewrote this part's text."}.get(fam, ""))
        elif key.endswith("_renumbered") and isinstance(ids, list):
            for i in ids:
                add(edge_of.get(i) or (f"gate:{i}" if "|" in i else f"ev:{i}"),
                    "The review changed its number.")
        elif key == "links_added" and isinstance(ids, list):
            for i in ids:
                add(edge_of.get(i), "The review added this link.")
    return {k: v for k, v in out.items() if k}


def final_issues(f, data, ledger=None, changes=None):
    """The outsider viewer's issue data from an issues file (`nl_wrapper.
    issues`, version 2), the ledger beside it when there is one (each
    open issue's history; what the review fixed or dismissed is the
    ledger's own business, not an outsider's) and the final graph's
    list of what the review changed. Issues in the file's own order (status,
    then impact); the page folds them by status, then by impact."""
    from .. import issues as I
    ref = _refs(data)
    by_issue = {r.get("issue"): r for r in (ledger or {}).get("records") or [] if r.get("issue")}

    def history(rec):
        if rec is None:
            return None
        return {"judgments": [j["by"] + ("" if j.get("on_shipped_text") else " (on an earlier text)")
                              for j in rec.get("judgments") or []],
                "tried": rec.get("fix_note") or ""}
    items = []
    for i in f["issues"]:
        kd = f["kinds"].get(i["kind"]) or {}
        items.append({
            "id": i["id"], "status": i["status"], "impact": i.get("impact"),
            "kind": kd.get("title") or i["kind"].replace("_", " ").capitalize(),
            "about": kd.get("description") or "",
            "refs": [r for r in map(ref, i["items"]) if r], "head": i["summary"],
            "rows": [[d["label"], d["text"]] for d in i.get("details") or []]
            + ([["Note", i["note"]]] if i.get("note") else []),
            "history": history(by_issue.get(i["id"]))})
    counts = {s: f["counts"].get(s, 0) for s in f["statuses"]}
    ch = {k: v for k, v in (f.get("changes") or {}).items() if k != "note" and v}
    return {"mode": "final", "title": "Issues", "items": items, "counts": counts,
            "shown": [s for s in f["statuses"] if s in ALWAYS_SHOWN or counts.get(s)],
            "status": {s: [I.status_label(s), t] for s, t in f["statuses"].items()},
            "impact": {k: [k.capitalize(), v] for k, v in (f.get("impacts") or {}).items()},
            "clean": [v["title"] for v in f["kinds"].values() if not v.get("found")],
            "changes": ch, "changed": _changed(data, changes),
            "hypothesis": (f.get("hypothesis") or {}).get("text") or ""}


def button(iss):
    """The header's way into the issue list: its counts by status, never an
    alarm."""
    said = [f"{iss['counts'].get(st, 0)} {iss['status'][st][0]}" for st in iss["shown"]
            if iss["counts"].get(st)]
    return f'<button id="issuesbtn">Issues · {" · ".join(said) or "none"}</button>'


LEGEND = """\
<div class="legend"><span class="tree-hyp">thick border: the hypothesis</span>
<span class="tree-def">tinted box: a definition, joined to its parts</span>
<span>arrow: a causal link, cause above outcome</span>
<span>switch on an arrow: a gate (the link's strength with the gate off / on)</span>
<span>chip: the report on a claim and how far it moves it, in bits (▲ up, ▼ down)</span>
<span>bars: each claim's probability with every report on file</span></div>"""

HINT = ("Click a claim, a link, a gate, a part or a report chip to read it here: "
        "its description, what it connects to and any issue on it. A description "
        "is given three ways, <b>Numeric</b>, <b>Template</b> and <b>Fuzzy</b>: "
        "the same statement with exact numbers, with the scale's standard words, "
        "and as the case tells it. The switch above the text picks one. A box "
        "shows a claim's id and a few of its own words; hover to read all of it. "
        "<b>Issues</b> (top right) "
        "lists what was left open, by status and then by impact. Esc clears; ± and fit "
        "zoom; the picker lists every item.")

CSS_FINAL = """
#panel .views{border:1px solid var(--line);border-radius:6px;background:#faf9f6;padding:8px 10px 10px}
#panel .views-h{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;margin-bottom:6px}
#panel .views-l{font-size:12px;color:#555}
#panel .subtabs{display:inline-flex;border:1px solid #b9c5dd;border-radius:14px;overflow:hidden;background:#fff}
#panel .subtab{border:0;border-right:1px solid #b9c5dd;background:#fff;padding:3px 12px;font-size:12.5px;color:#35538f;cursor:pointer}
#panel .subtab:last-child{border-right:0}
#panel .subtab.on{background:#4a6fb5;color:#fff;font-weight:600}
#panel .views-note{font-size:12px;color:var(--muted);margin-bottom:6px}
#panel .chg{font-size:12px;color:#35538f;margin:-6px 0 10px}
#panel .ibox{margin:4px 0 12px;padding:8px 10px;background:#f6f5f1;border:1px solid var(--line);border-radius:6px}
#panel .ibox-h{font-size:12px;font-weight:600;color:#444;margin-bottom:4px}
#panel h3.grp{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:16px 0 6px;font-weight:600}
#panel details.iss{border-left:3px solid #c9c7bf;background:#fff;border:1px solid var(--line);border-left-width:3px;padding:6px 9px;border-radius:5px}
#panel details.iss.i-critical{border-left-color:#b23a2a} #panel details.iss.i-major{border-left-color:#c98a1b}
#panel details.iss.i-minor,#panel details.iss.i-none{border-left-color:#c9c7bf}
#panel .iid{font-weight:600;font-size:12px;margin-right:6px;color:#333}
#panel .pill{display:inline-block;font-size:10.5px;border-radius:9px;padding:0 7px;margin-right:4px;font-weight:600;letter-spacing:.02em;border:1px solid transparent}
#panel .p-critical{background:#f7e3df;color:#8f2b1e} #panel .p-major{background:#f8ecd3;color:#7a5200}
#panel .p-minor,#panel .p-none{background:#eeeeea;color:#555}
#panel .p-st{background:#fff;border-color:#c9c7bf;color:#555;font-weight:500}
#panel .ikind{font-size:11.5px;color:var(--muted)}
#panel .irefs{font-size:12px;margin-top:3px}
#panel details.fold{margin:12px 0 4px;border-top:1px dashed var(--line);padding-top:8px}
#panel details.fold>summary{cursor:pointer;font-size:14px;color:#333;font-weight:600}
#panel details.fold>summary .n{font-weight:400;color:var(--muted);font-size:12.5px;margin-left:6px}
#panel details.fold details.fold{margin:8px 0 2px 12px;border-top:none;padding-top:0}
#panel details.fold details.fold>summary{font-size:13px;color:#444}
#panel .mean{font-size:12px;color:#555;line-height:1.55;margin:6px 0}
#panel .hyp{font-size:13px;color:#444;margin:2px 0 10px}
header #issuesbtn{margin-right:8px;font-weight:600;color:#333}
"""

JS_FINAL = r"""
const openFolds = new Set();       // the folds left open in the issue list
function saveOpen(){
  panel.querySelectorAll('details.fold').forEach(d=>{if(d.open) openFolds.add(d.dataset.k); else openFolds.delete(d.dataset.k);});
}
function pickLabel(kind, k, x){
  const cut=s=>{s=String(s||''); return s.length>60?s.slice(0,57)+'…':s;};
  return {node:k+' — '+cut(x.proposition), edge:'link '+x.source+' → '+x.target,
          gate:'gate '+x.node+' on '+x.source+' → '+x.target,
          conj:'part '+x.source+' of '+x.target, ev:'report on '+x.claim}[kind];
}
const linkLine=eid=>{const e=D.edges[eid]; return e?ref('edge:'+eid, e.source+' → '+e.target):esc(eid);};
// ── issues ──
const impLabel=i=>i&&ISS.impact[i]?ISS.impact[i][0]:'Not graded';
const impPill=i=>`<span class="pill p-${i||'none'}" title="${esc(i&&ISS.impact[i]?ISS.impact[i][1]:'No review graded this issue.')}">${esc(impLabel(i))}</span>`;
const stPill=s=>`<span class="pill p-st" title="${esc(ISS.status[s][1])}">${esc(ISS.status[s][0])}</span>`;
function historyRows(h){
  if(!h) return '';
  return (h.judgments.length?`<div class="irow"><b>Who judged it</b>${h.judgments.map(esc).join('\n')}</div>`:'')
       + (h.tried?`<div class="irow"><b>What was tried</b>${esc(h.tried)}</div>`:'');
}
function issueCard(it){
  const rows=it.rows.map(([k,v])=>`<div class="irow"><b>${esc(k)}</b>${esc(v)}</div>`).join('');
  return `<details class="iss i-${it.impact||'none'}"><summary><span class="iid">${esc(it.id)}</span>${impPill(it.impact)}${stPill(it.status)}`
    +`<span class="ikind" title="${esc(it.about)}">${esc(it.kind)}</span><div class="ihead">${esc(it.head)}</div>`
    +`<div class="irefs">${it.refs.map(r=>ref(r[0],r[1])).join(' · ')}</div></summary>${rows}${historyRows(it.history)}</details>`;
}
function countLine(items){
  return Object.keys(ISS.status).map(s=>[s,items.filter(i=>i.status===s).length])
    .filter(([,n])=>n).map(([s,n])=>`${n} ${ISS.status[s][0]}`).join(' · ');
}
function fold(key, title, body){
  return `<details class="fold" data-k="${key}"${openFolds.has(key)?' open':''}><summary>${title}</summary>${body}</details>`;
}
// one status's issues, a fold for each impact (critical, major, minor; "not
// graded" when no review graded the file)
function byImpact(status, items){
  const keys=[...Object.keys(ISS.impact), null];
  return keys.map(k=>{
    const mine=items.filter(i=>(i.impact||null)===k);
    if(k===null&&!mine.length) return '';
    const label=k?ISS.impact[k][0]:'Not graded';
    return fold(`${status}/${k}`, `${esc(label)}<span class="n">${mine.length}</span>`,
      mine.length?mine.map(issueCard).join(''):'<div class="empty">None.</div>');
  }).join('');
}
function impactLine(items){
  return [...Object.keys(ISS.impact), null].map(k=>[k, items.filter(i=>(i.impact||null)===k).length])
    .filter(([,n])=>n).map(([k,n])=>`${n} ${k?ISS.impact[k][0].toLowerCase():'not graded'}`).join(' · ');
}
function issuesHtml(){
  const all=ISS.items;
  let h=`<h2>Issues</h2><div class="sub">${all.length?`${all.length} left open: ${countLine(all)}`:'None left open.'}</div>`;
  const ch=Object.entries(ISS.changes).map(([k,v])=>`${esc(k.replace(/_/g,' '))} ${v}`).join(' · ');
  if(ch) h+=`<div class="mean">What the review changed: ${ch}.</div>`;
  for(const s of ISS.shown){
    const mine=all.filter(i=>i.status===s);
    const label=ISS.status[s][0];
    h+=fold(s, `${esc(label[0].toUpperCase()+label.slice(1))}<span class="n">${mine.length}${mine.length?' — '+impactLine(mine):''}</span>`,
      `<div class="mean">${esc(ISS.status[s][1])}</div>`+byImpact(s, mine));
  }
  h+=fold('words', 'What the words mean',
    Object.keys(ISS.status).map(s=>`<div class="mean">${stPill(s)} ${esc(ISS.status[s][1])}</div>`).join('')
    +Object.keys(ISS.impact).map(i=>`<div class="mean">${impPill(i)} ${esc(ISS.impact[i][1])}</div>`).join('')
    +(ISS.clean.length?`<div class="mean">Looked for and not found: ${ISS.clean.map(esc).join(' · ')}.</div>`:''));
  return h;
}
function showIssues(){
  document.querySelectorAll('.sel').forEach(el=>el.classList.remove('sel'));
  selected=null; fromIssues=false;
  current=()=>{panel.innerHTML=issuesHtml(); panel.dataset.view='issues'; wire();
    panel.querySelectorAll('details.fold').forEach(d=>d.addEventListener('toggle',saveOpen));};
  current(); panel.scrollTop=0;
}
// the issues one item is named in, in the list's order (status, then impact)
function itemIssues(vid){
  if(!ISS) return '';
  const mine=ISS.items.filter(it=>it.refs.some(r=>r[0]===vid));
  if(!mine.length) return '';
  return `<div class="ibox"><div class="ibox-h">${mine.length} issue${mine.length>1?'s':''} on this item</div>${mine.map(issueCard).join('')}</div>`;
}
// ── one item ──
function render(kind, name, sub, body, connections){
  const vid=selected!=null?selected.slice(4):null;
  const chg=(ISS&&vid&&ISS.changed[vid])?`<div class="chg">${ISS.changed[vid].map(esc).join(' ')}</div>`:'';
  panel.innerHTML=(fromIssues?'<a class="back">← back to the issues</a>':'')
    +`<h2><span class="kind">${esc(kind)}</span>${name}</h2><div class="sub">${sub}</div>${chg}`
    +(vid?itemIssues(vid):'')+body+(connections?`<div class="conn">${connections}</div>`:'');
  panel.dataset.view='item'; wire();
}
// an item's description: ONE statement, given three ways. The switch picks
// which is shown, in the one box, and the choice holds from item to item
const VIEWS = {numeric:['Numeric', 'the exact numbers stand where the scale\u2019s words would'],
               template:['Template', 'its strength in the scale\u2019s standard words, nothing else added'],
               fuzzy:['Fuzzy', 'the written account, as the case tells it']};
function written(x, title){
  const d=x.decorations||{}, text=d[decView];
  const pick=Object.keys(VIEWS).map(k=>`<button class="subtab${k===decView?' on':''}" data-d="${k}" title="${esc(VIEWS[k][1])}">${VIEWS[k][0]}</button>`).join('');
  return sec(title, `<div class="views"><div class="views-h"><span class="views-l">One description, shown three ways:</span><span class="subtabs">${pick}</span></div>`
    +`<div class="views-note"><b>${VIEWS[decView][0]}</b>: ${esc(VIEWS[decView][1])}.</div>`
    +(text?`<div class="dec">${esc(text)}</div>`:'<div class="empty">(no text in this form)</div>')+'</div>');
}
function claimSec(title, nid){return sec(title, `<div>${ref('node:'+nid,nid)}</div><div class="prop">${propOf(nid)}</div>`);}
function showNode(nid){
  const n=D.nodes[nid]; if(!n) return;
  const isHyp=nid===D.hypothesis, def=n.kind==='definitional';
  current=()=>{
    let b=sec(def?'Definition':'Claim', `<div class="prop">${propOf(nid)}</div>`);
    if(def) b+=sec('Holds when', num(`${(n.operator||'and')==='or'?'any one':'every one'} of its parts holds: ${n.constituents.map(c=>ref('node:'+c,c)).join(', ')}`));
    if(n.credence!=null) b+=written(n, 'Starting credence');
    const a=(D.beliefs||{})[nid], p0=(D.beliefs_none||{})[nid];
    if(a!=null||p0!=null) b+=sec('Probability', num((a!=null?`with every report on file: <b>${f3(a)}</b>`:'')+(a!=null&&p0!=null?'<br>':'')+(p0!=null?`before any report: <b>${f3(p0)}</b>`:'')));
    let c='';
    if(n.evidence) c+=sec('Its report', `<div>${ref('ev:'+n.evidence, 'report on '+nid)}</div>`);
    if(n.in.length) c+=sec('Its causes', n.in.map(e=>`<div>${linkLine(e)}</div>`).join(''));
    if(n.out.length) c+=sec('What it acts on', n.out.map(e=>`<div>${linkLine(e)}</div>`).join(''));
    if(n.gates.length) c+=sec('It gates', n.gates.map(k=>`<div>${ref('gate:'+k, D.gates[k].source+' → '+D.gates[k].target)}</div>`).join(''));
    if(n.gated.length) c+=sec('Its outgoing link is gated by', n.gated.map(k=>`<div>${ref('gate:'+k, D.gates[k].node)}</div>`).join(''));
    if(n.parts_of.length) c+=sec('Part of', n.parts_of.map(t=>`<div>${ref('conj:'+nid+'->'+t, t)}</div>`).join(''));
    if(n.constituents.length) c+=sec('Its parts', n.constituents.map(s=>`<div>${ref('conj:'+s+'->'+nid, s)}</div>`).join(''));
    render(isHyp?'hypothesis':def?'definition':'claim', esc(nid),
      (isHyp?'the question in dispute':'')+(n.credence!=null?`${isHyp?' · ':''}starting credence ${Number(n.credence).toFixed(2)}`:''), b, c);};
  current();
}
function showEdge(eid){
  const e=D.edges[eid]; if(!e) return;
  current=()=>render('link', `${esc(e.source)} → ${esc(e.target)}`, esc(e.effect||''),
    claimSec('Cause', e.source)+claimSec('Outcome', e.target)+written(e, 'The link'),
    e.gate?sec('Gated by', `<div>${ref('gate:'+e.gate, D.gates[e.gate]?D.gates[e.gate].node:e.gate)}</div>`):'');
  current();
}
function showGate(key){
  const g=D.gates[key]; if(!g) return;
  current=()=>render('gate', `${esc(g.node)} on ${esc(g.source)} → ${esc(g.target)}`, esc(g.phrase||''),
    claimSec('The gate', g.node)+sec('The link it acts on', `<div>${g.edge?linkLine(g.edge):esc(g.source+' → '+g.target)}</div>`)
    +written(g, 'While the gate holds'), '');
  current();
}
function showEvidence(evid){
  const v=D.evidence[evid]; if(!v) return;
  current=()=>{
    let b=claimSec('The claim it bears on', v.claim)
      +sec('What was observed', v.observation?`<div class="dec">${esc(v.observation)}</div>`:'<div class="empty">(none)</div>')
      +written(v, 'What it does to the claim');
    if(v.p_if!=null) b+=sec('How likely the report is', num(`if the claim holds: <b>${f3(v.p_if)}</b> · if it does not: <b>${f3(v.p_if_not)}</b>`));
    render('report', `on ${esc(v.claim)}`, v.observed===false?'the report did not come in':'the report is on file', b, '');};
  current();
}
function showConj(key){
  const c=D.conj[key]; if(!c) return;
  const op=(c.operator||'and');
  current=()=>render('part', `${esc(c.source)} of ${esc(c.target)}`,
    op==='or'?'any one part is enough for the whole':'every part is needed for the whole',
    claimSec('Part', c.source)+claimSec('Whole', c.target)+written(c, 'The part'), '');
  current();
}
"""
