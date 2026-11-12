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

Node boxes show each claim's ID and a phrase of its own words
(`short_labels`: the run of words that tells it from the other claims); the
panel carries the propositions, which would wrap into tall boxes. Evidence nodes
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
first new old such same other also only very much more most some
after above across against along around beneath beside between during instead through toward
towards until upon within""".split())

#: a claim's words on the picture: at most this many characters a line
LABEL_CHARS = 26
#: how much a stretch of words loses for starting late in its claim (the
#: claim's own point tends to come right after its subject)
_LATE = 0.5


def _fits(words, chars, lines):
    """Whether `words` wrap into at most `lines` lines of `chars`."""
    n, room = 1, chars
    for w in words:
        if len(w) > chars:
            return False
        if len(w) > room:
            n, room = n + 1, chars
        room -= len(w) + 1
    return n <= lines


def short_labels(names, chars=LABEL_CHARS, lines=1):
    """{claim id: a stretch of its own words}: the run of CONSECUTIVE words,
    fitting `lines` lines of `chars` characters, that holds the most of
    what tells the claim from the others, so a box reads as a phrase of the
    claim ("garden were propped open") and not as loose words ("air garden
    propped"). A word counts for less the more claims use it, and for
    nothing when a third of them do (the case's shared subject) or when it
    is a filler; the run starts and ends on a word that counts, and never
    ends on a possessive. No model call: the words are the claim's own."""
    def key(w):
        return w.lower().removesuffix("'s").removesuffix("’s")
    toks = {i: [w.strip("'’") if not w.endswith(("s'", "s’")) else w
                for w in re.findall(r"[^\W_][\w'’-]*", t or "")]
            for i, t in names.items()}
    used = {}
    for ws in toks.values():
        for k in {key(w) for w in ws}:
            used[k] = used.get(k, 0) + 1
    shared = max(1, len(names) // 3)

    def weight(w):
        k = key(w)
        if k in _PLAIN or len(k) <= 2 or used[k] > shared:
            return 0.0
        return 1.0 / used[k]

    def owns(w):
        return w.endswith(("'s", "’s", "s'", "s’"))
    out = {}
    for i, ws in toks.items():
        w8 = [weight(w) for w in ws]
        if not any(w8):                     # nothing of its own: every word counts alike
            w8 = [0.0 if key(w) in _PLAIN or len(key(w)) <= 2 else 1.0 for w in ws]
        best, top = "", -1.0
        for a in range(len(ws)):
            if not w8[a]:
                continue
            for b in range(a, len(ws)):
                if not _fits(ws[a:b + 1], chars, lines):
                    break
                score = sum(w8[a:b + 1]) * (1 - _LATE * a / len(ws))
                last = b == len(ws) - 1
                if w8[b] and (last or not owns(ws[b])) and score > top + 1e-9:
                    best, top = " ".join(ws[a:b + 1]), score
        if not best:                        # one word longer than the line, or no words
            word = next((w for w, x in zip(ws, w8, strict=True) if x), "")
            best = word if len(word) <= chars else word[:chars - 1] + "…"
        out[i] = best
    return out


def wrap_label(text, chars=LABEL_CHARS):
    """`text` on one line, or on two of at most `chars` each, broken at the
    word boundary that best evens them (a text `short_labels` made for two
    lines always has one)."""
    if len(text) <= chars:
        return [text]
    ws, best = text.split(), None
    for n in range(1, len(ws)):
        one, two = " ".join(ws[:n]), " ".join(ws[n:])
        if len(one) <= chars and len(two) <= chars:
            if best is None or abs(len(one) - len(two)) < abs(len(best[0]) - len(best[1])):
                best = [one, two]
    return best or [text[:chars - 1] + "…"]


def _graph_with_ids(document):
    """The document as a pf graph whose claim variables are NAMED by their
    ids and a phrase of their own words (`short_labels`). `document` is the
    JSON text or dict."""
    from .causal_graph import pf_api
    pf = pf_api()
    from probability_flow.evidence import Evidence
    text = document if isinstance(document, str) else json.dumps(document)
    first = pf.CausalGraph.from_json(text)
    # pf names an evidence node "<parent name>:<label>" and checks the
    # document's name against that, so the chips are renamed with their claims
    claims = {v.id: v.name for v in first.variables if not isinstance(v, Evidence)}
    # the two-line phrase: the picture's boxes wrap and grow to their text
    name = {i: f"{i}  {w}".rstrip() for i, w in short_labels(claims, lines=2).items()}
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
