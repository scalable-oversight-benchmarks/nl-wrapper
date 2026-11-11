"""probability-flow's own tree picture as the 1.x viewer's left panel.

pf 1.x draws a causal graph with `probability_flow.viz.render`: causes above
effects in ranks, a blue arrow for a constitutive link, a pole-and-throws
switch for a gate, a chip on a node for virtual evidence that has fired, a
thick border on the hypothesis, probability bars from the engine. The
viewer takes that figure as drawn and lays INVISIBLE hit areas over it —
one per node box, evidence chip, causal edge, constitutive link and gate
link — tagged with the ids `viewer` wires (`hit:node:`, `hit:ev:`,
`hit:edge:`, `hit:conj:`, `hit:gate:`), so clicking the picture opens the
decoration text in the panel. The hit geometry comes from pf's own
`viz.layout` (node positions and boxes, the bend points of routed edges);
the chip positions are read back from the text artists pf drew, since the
renderer picks each chip's corner itself.

Node boxes show each claim's ID and a few of its own words
(`short_labels`: the words that tell it from the other claims); the panel
carries the propositions, which would wrap into tall boxes. Evidence nodes
keep their names (the chip shows bits only).
"""
import io
import json
import re

#: pixels per inch of the exported figure; the SVG is responsive regardless
DPI = 200


#: words that tell no claim from another
_PLAIN = frozenset("""a an and are as at be been before by for from had has have in into is it its
of on or than that the their them then there these this those to was were which while who whose
with without not no any all each every its his her own one two three
got took came taken kept made put gave ran set went sat held began onto out off up down over under
first new old such same other also only very much more most some""".split())

#: a claim's words on the picture: this many, each at most this long
LABEL_WORDS, LABEL_CHARS = 3, 26


def short_labels(names):
    """{claim id: a few of its own words}: for each claim up to `LABEL_WORDS`
    of the words fewest other claims use, in the order it says them, so a reader
    can tell the boxes apart without opening each (a claim's first words
    are often the case's shared subject, the same on every box). No model
    call: the words are the claim's own."""
    def words(text):
        return [w.strip("'’") for w in re.findall(r"[A-Za-z][A-Za-z'’-]*", text or "")]
    said = {i: [w for w in words(t) if w.lower() not in _PLAIN and len(w) > 2]
            for i, t in names.items()}
    used = {}
    for ws in said.values():
        for w in {w.lower().removesuffix("'s").removesuffix("’s") for w in ws}:
            used[w] = used.get(w, 0) + 1
    out = {}
    for i, ws in said.items():
        key = [w.removesuffix("'s").removesuffix("’s") for w in ws]
        first = {}
        for n, w in enumerate(key):
            first.setdefault(w.lower(), n)
        # a word a third of the claims share is the case's subject, not this claim's
        own = [w for w in first if used[w] <= max(1, len(names) // 3)] or list(first)
        pick = sorted(sorted(own, key=lambda w: (used[w], first[w]))[:LABEL_WORDS],
                      key=lambda w: first[w])
        label = " ".join(key[first[w]] for w in pick)
        out[i] = label if len(label) <= LABEL_CHARS else label[:LABEL_CHARS - 1].rstrip() + "…"
    return out


def _graph_with_ids(document):
    """The document as a pf graph whose claim variables are NAMED by their
    ids and a few of their own words (`short_labels`). `document` is the
    JSON text or dict."""
    from .causal_graph import pf_api
    pf = pf_api()
    from probability_flow.evidence import Evidence
    text = document if isinstance(document, str) else json.dumps(document)
    first = pf.CausalGraph.from_json(text)
    # pf names an evidence node "<parent name>:<label>" and checks the
    # document's name against that, so the chips are renamed with their claims
    claims = {v.id: v.name for v in first.variables if not isinstance(v, Evidence)}
    name = {i: f"{i}  {w}".rstrip() for i, w in short_labels(claims).items()}
    ev_name = {v.id: f"{name[v.about.id]}:{v.label}" for v in first.variables
               if isinstance(v, Evidence)}
    doc = json.loads(text)
    for v in doc.get("variables", []):
        v["name"] = ev_name.get(v["id"]) or name[v["id"]]
    return pf.CausalGraph.from_json(json.dumps(doc))


def _polyline(pos, bends, u, v):
    """Centre-to-centre waypoints of the edge u -> v, through pf's bends."""
    return [pos[id(u)], *(bends.get((id(u), id(v))) or []), pos[id(v)]]


def render_figure(data, document, title=None):
    """Draw the document with pf's renderer and overlay the hit areas named
    by the viewer's DATA (`viewer.prepare`: edge ids, evidence ids, gate
    keys). Returns the matplotlib axes."""
    from matplotlib.patches import Rectangle
    from probability_flow import viz

    g = _graph_with_ids(document)
    ax = viz.render(g, title=title, dpi=DPI)
    style = viz.Style()
    scene, box, pos, _rows, _top, bends = viz.layout(g, None, None, style)

    eid_of = {(e["source"], e["target"]): eid for eid, e in data["edges"].items()}
    ev_of = {ev["claim"]: evid for evid, ev in data["evidence"].items()}
    gate_key = {(gt["node"], gt["source"], gt["target"]): key
                for key, gt in data["gates"].items()}

    def _hit_path(pts, gid):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=9, alpha=0.0,
                solid_capstyle="round", zorder=8, gid=gid)

    # ── edges: causal (hit:edge) and constitutive (hit:conj) ──
    for u, v, kind, drawn in scene.edges:
        if not drawn and style.hide_inert_gate_edge:
            continue                        # a pure gate's own edge: not drawn
        pts = _polyline(pos, bends, u, v)
        if kind == "constitutive":
            _hit_path(pts, f"hit:conj:{u.id}->{v.id}")
        else:
            eid = eid_of.get((u.id, v.id))
            if eid:
                _hit_path(pts, f"hit:edge:{eid}")

    # ── gates: the dashed link from the gate node to the switch's pole,
    #    which pf puts on the leg entering the target ──
    for src, mod, tgt, _base, _gated in scene.gates:
        key = gate_key.get((src.id, mod.id, tgt.id))
        if key is None:
            continue
        leg = _polyline(pos, bends, mod, tgt)
        a, b = leg[-2], leg[-1]
        pole = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        _hit_path([pos[id(src)], pole], f"hit:gate:{key}")

    # ── nodes ──
    for v in scene.nodes:
        x, y = pos[id(v)]
        w, h, _lines = box[id(v)]
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="none",
                               ec="none", zorder=9, gid=f"hit:node:{v.id}"))

    # ── evidence chips: pf chose each chip's corner; find the chip by its
    #    text, nearest to its claim ──
    chip_texts = [t for t in ax.texts if t.get_bbox_patch() is not None]
    for v in scene.nodes:
        b = scene.badges.get(id(v))
        ev_id = ev_of.get(v.id)
        if not b or not ev_id:
            continue
        text, _colour = viz._badge_text(b, style)
        if not text:
            continue
        x, y = pos[id(v)]
        cands = [t for t in chip_texts if t.get_text() == text]
        if not cands:
            continue
        t = min(cands, key=lambda t: (t.get_position()[0] - x) ** 2
                + (t.get_position()[1] - y) ** 2)
        bx, by = t.get_position()               # ha="right", va="center"
        bw, bh = viz._badge_box(b, style)
        ax.add_patch(Rectangle((bx - bw, by - bh / 2), bw, bh, fc="none",
                               ec="none", zorder=9, gid=f"hit:ev:{ev_id}"))
    return ax


def render_svg(data, document, title=None):
    """The tree picture as responsive SVG text with hit-area ids."""
    import matplotlib.pyplot as plt

    from .causal_graph import RENDER_LOCK
    with RENDER_LOCK:                   # pyplot's global state: one figure at a time
        ax = render_figure(data, document, title=title)
        buf = io.StringIO()
        ax.figure.savefig(buf, format="svg", dpi=DPI)
        plt.close(ax.figure)
    svg = buf.getvalue()
    svg = svg[svg.index("<svg"):]
    head_end = svg.index(">")
    head = re.sub(r'\s(width|height)="[^"]*"', "", svg[:head_end])
    head += ' id="graph-svg" preserveAspectRatio="xMidYMid meet"'
    return head + svg[head_end:]
