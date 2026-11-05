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
the numbers the text has to land (the judge-combining-rules design doc)
and pf's enumerator posteriors
under the document's recorded observations and with nothing observed.

    write_viewer(document_or_dir, "viewer.html", title=...)

Reads the decorated document itself (`decorated-causal-graph.json`; a dict,
JSON text, a path, or an output folder holding it): the text from its
names, descriptions and `metadata.decorations`, the numbers from pf
through the adapter (`causal_graph.load`). An undecorated causal-graph
document renders as a skeleton. With the run's QC report (`qc_report.json`
beside the document, or `qc_report=`) the page also gets a QC issues list
(`issues`): every record of the report's `final` section by kind of
check, each kind with what it checks, each issue with its status and links
to every item it names; an item's panel shows the issues that name it.
Command line:

    python -m nl_wrapper.cg_viewer <decorated-dir | document.json> \
        [-o viewer.html] [--title "..."] [--layout tree|layered] [--qc qc_report.json]
"""
import argparse
import html
import json
import re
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


# ── QC issues (the run's qc_report.json) ───────────────────────────────────

#: every kind of issue the QC report's `final` section can list: (title, what
#: the check asks). Kinds missing here (older reports) show under their key.
ISSUE_KINDS = {
    # claim checks
    "coparent_gate": ("Co-parent causes", "An outcome's causes, read side by side, must not depend on each other: if one cause's claim makes another's likelier, the two links count the same support twice."),
    "cluster_gate": ("Cross-strand coupling","Two claims on different strands of the case must not share an unstated fact (the carrier) that makes each one evidence for the other. A screen proposes pairs; further judgments confirm them."),
    "restatement_gate": ("Restatement", "A linked cause and outcome must be two different facts: the cause must not reword, deny or entail the outcome, and must be something that can bring it about."),
    "gate_family_gate": ("Gate family", "A gated link's cause and its gates must be independent of each other before anything downstream is known."),
    "definition_gate": ("Definition", "A definition's parts must fit its rule read plainly: for AND, the whole is true only when every part is; for OR, whenever any part is. No two parts may be one fact."),
    "cause_order_gate": ("Cause order", "Measured, never repaired. Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently."),
    "isolation_gate": ("Isolation", "Measured, never repaired. Two claims the graph leaves unconnected must not inform each other once each one's causes are known. Each link names the other claim, the carrier (the words that couple them) and which claim holds them."),
    "plan_fidelity_gate": ("Plan fidelity", "Measured, never repaired. Each claim should still state the fact its stage-1 plan entry planned; a departure lists what changed."),
    "gate_alone_gate": ("Gate acts alone", "Measured, never repaired. A gate may only change how strongly its link's cause acts; apart from that it must not make the outcome likelier or less likely. Each flag quotes the gate's words carrying the tie."),
    # text checks
    "edge_gate": ("Link strength", "A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers."),
    "mechanism_gate": ("Link mechanism", "A link's account must be about the two claims as stated (not a nearby version of either), give a way the cause brings the outcome about, and keep both its halves inside the case's setting."),
    "link_consistency_gate": ("Link consistency", "The accounts of one outcome's incoming links, read together, must not assume opposite things about the same unstated fact."),
    "credence_gate": ("Starting credence", "A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band."),
    "evidence_gate": ("Report strength", "A judge reads a report and grades how far it moves its claim's odds; the grade must land within one band of the real factor."),
    "observation_gate": ("Observation", "A report must bear on its own claim only (not on another claim once its own is settled), and must not merely restate, deny or say nothing about its claim."),
    "gate_text_gate": ("Gate text", "A gate's text must convey the gated link's two factors while the gate holds, and the effect it claims (strengthened, weakened, removed …)."),
    "constituent_gate": ("Part texts", "No part's text may reveal anything about the definition's other parts."),
    # zero-call screens
    "duplicate": ("Duplicate claims", "Two claims with the same prose."),
    "negation": ("Negation", "A linked cause and outcome where one is the other negated or restated."),
    "dangling": ("Dangling reference", "A claim that refers to something it never introduces; every claim must stand on its own."),
    "verdict": ("Verdict wording", "A claim worded as a verdict or a causal denial instead of a fact."),
    "claim_inference": ("Inference in a claim", "A claim that builds in an inference (“which marks …”, “a sign that”) instead of stating a fact."),
    "prop_variety": ("Shared entity across strands", "Unlinked claims on independent strands that share an invented entity or phrase."),
    "blurb_echo": ("Empty starting-credence text", "A starting-credence text that says nothing beyond its band."),
    "blurb_variety": ("Reused source", "One named source vouching for two claims, in starting-credence texts or reports."),
    "stale_blurb_frames": ("Stale starting-credence text", "A starting-credence text that quotes an outdated version of its claim."),
    "inference_language": ("Inference language", "A link account that argues from cause to outcome (“implies”, “means that”) instead of describing how the cause brings it about."),
    "band_words": ("Band words", "A text that uses a word reserved for another strength band."),
    "necessity_words": ("Necessity words", "Near-certainty wording (“cannot”, “requires”, “only”) in a faint-to-moderate clause."),
    "observation_overlap": ("Observation overlap", "A report that repeats its claim's distinctive words and names no instrument of its own."),
    "dangling_observation": ("Dangling report reference", "A report that points at something (“for that quarter”, “those entries”) neither it nor its own claim states; a report is read beside its claim only."),
    "constituent_screen": ("Part-text leak","A part's text that points at the definition's other parts (“also”, “both”, “the other”)."),
    "entity_sources": ("Shared report source", "One source behind the reports on two claims."),
    "unreasoned_edges": ("Missing link account", "A link left without its account: generation failed."),
}

#: an issue's status: (label, meaning) — the order the panel lists them in
ISSUE_STATUS = {
    "unresolved": ("unresolved", "confirmed, and the repairs ran out: the text shipped with it"),
    "measured": ("measured", "confirmed by a check that measures and never repairs: for the whole-case review"),
    "unconfirmed": ("unconfirmed", "flagged once but not confirmed by further judgments: advisory only"),
    "error": ("judge error", "the judge call failed, so the item went unjudged"),
}

#: how a judged check confirms a flag (qc.majority), for the legend
CONFIRM_RULE = ("How a judged check confirms a flag: one judgment; if it flags, a second; "
                "if both flag, it is confirmed; if they split, a third decides. Confirmed "
                "means 2 of 2 or 2 of 3 judgments flagged it; unconfirmed, 1 of 3. "
                "The zero-call screens (duplicate claims, band words …) are rule-based: "
                "what they find is unresolved.")

# record fields that name graph items, at any depth
_ID_KEYS = ("node", "nodes", "source", "target", "gate", "whole", "part", "parts",
            "other", "pair", "offending", "weaker", "stronger", "beyond_claim",
            "same_as", "carrier_in")
_EVIDENCE_KINDS = ("evidence_gate", "observation_gate", "observation_overlap",
                   "dangling_observation")
# record fields the card shows elsewhere (its head, tag and item links) or
# that carry no information for a reader
_SKIP = {"check", "confirmed", "advisory", "measure_only", "note", "kind", "level",
         "node", "nodes", "source", "target", "gate", "whole", "strands"}
_LABELS = {"texts": "claims", "offending_texts": "claims", "offending": "coupled causes",
           "screen_carrier": "the screen's carrier", "held": "causes held known",
           "unknown": "left unknown", "carrier_in": "carrier lies in"}
# zero-call checks that only ever warn: never listed as clean
_WARNINGS_ONLY = {"entity_names", "prose_warnings"}
_BARE = {"stale_blurb_frames": "the starting-credence text quotes an outdated version of its claim",
         "unreasoned_edges": "no link account was written"}


def _measuring():
    """The gates that never repair (decoration.MEASURE_ONLY_GATES and
    ADVISORY_ONLY_GATES) as report keys, and the pipeline's order of every
    check."""
    try:
        from . import decoration as dc
        never = {f"{g}_gate" for g in (*dc.MEASURE_ONLY_GATES, *dc.ADVISORY_ONLY_GATES)}
        return never, [*dc.QC_DET, "unreasoned_edges", *dc.QC_GATES]
    except Exception:            # noqa: BLE001 — the viewer runs without the pipeline
        return ({"isolation_gate", "plan_fidelity_gate", "cause_order_gate"},
                list(ISSUE_KINDS))


def _ids_in(f):
    """Every id a record names under `_ID_KEYS`, at any depth, in order."""
    out = []

    def walk(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and key in _ID_KEYS and x not in out:
            out.append(x)
    walk(f)
    return out


def _fmt(v):
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def _flat(x):
    if isinstance(x, dict):
        return "\n".join(f"{k.replace('_', ' ')}: {_flat(v)}" for k, v in x.items()
                         if v not in (None, "", [], {}) and v is not False)
    if isinstance(x, list):
        return ", ".join(_flat(v) for v in x)
    return _fmt(x)


def _rows(f):
    """[label, text] rows for a record's details: every field the card's
    head does not already show."""
    rows, nums = [], []
    for k, v in f.items():
        if k in _SKIP or v in (None, "", [], {}) or v is False:
            continue
        if k in ("links", "carriers") and f.get("note"):    # the note spells them out
            continue
        lab = _LABELS.get(k, k.replace("_", " "))
        if v is True:
            nums.append(lab)
        elif isinstance(v, (int, float)):
            nums.append(f"{lab} {_fmt(v)}")
        elif isinstance(v, str):
            rows.append([lab, v])
        elif isinstance(v, dict):
            rows.append([lab, _flat(v)])
        elif all(not isinstance(x, (dict, list)) for x in v):
            rows.append([lab, ", ".join(map(_fmt, v))])
        else:
            rows.append([lab, "\n\n".join(_flat(x) for x in v)])
    if nums:
        rows.append(["also", " · ".join(nums)])
    return rows


def _cap(s, ids):
    """Each line of `s` starting with a capital — unless it starts with an
    item id, which keeps its own case."""
    def one(line):
        tok = re.match(r"[^\s:,;()]+", line)
        if not line[:1].islower() or (tok and tok.group(0) in ids):
            return line
        return line[0].upper() + line[1:]
    return "\n".join(one(x) for x in str(s).split("\n"))


def _head(kind, f):
    """One line saying what was found."""
    if isinstance(f, str):
        return _BARE.get(kind, "flagged")
    if f.get("screen_carrier") and not f.get("confirmed"):
        # an unconfirmed screen flag: its note says only that it failed to
        # confirm; what the screen suspected is the substance
        return f"suspected shared fact (the screen's): {f['screen_carrier']}"
    if f.get("note"):
        return f["note"]
    if f.get("links"):
        return "; ".join(f"informs {x.get('other')}: {x.get('inference') or x.get('carrier') or ''}"
                         for x in f["links"])
    return f.get("carrier") or f.get("phrase") or f.get("error") or "flagged"


def issues(report, data):
    """The viewer's issue list from a QC report (`qc_report.json`): every
    record in its `final` section, grouped by kind in the pipeline's order
    of checks, each record with a status (ISSUE_STATUS), the viewer items it
    involves (`refs`: [viewer id, label], every claim it names included),
    a one-line head and its other fields as detail rows. None without a
    report."""
    # the pipeline's in-memory report may hold tuples and sets: read it as
    # qc_report.json does
    report = json.loads(json.dumps(report or {}, default=str))
    final = report.get("final")
    if not isinstance(final, dict):
        return None
    nodes = data["nodes"]
    edge_of = {(e["source"], e["target"]): k for k, e in data["edges"].items()}
    conj_of = {(c["source"], c["target"]): k for k, c in data["conj"].items()}
    gate_of = {(g["node"], g["source"], g["target"]): k for k, g in data["gates"].items()}
    gate_on = {(g["node"], g["target"]): k for k, g in data["gates"].items()}
    ev_of = {nid: n["evidence"] for nid, n in nodes.items() if n.get("evidence")}

    def refs(kind, f):
        out = []

        def add(vid, label):
            if vid and [vid, label] not in out:
                out.append([vid, label])

        def pair(s, t):
            if (s, t) in edge_of:
                add(f"edge:{edge_of[(s, t)]}", f"{s} → {t}")
            elif (s, t) in conj_of:
                add(f"conj:{conj_of[(s, t)]}", f"part {s} of {t}")
            elif (s, t) in gate_on:
                add(f"gate:{gate_on[(s, t)]}", f"gate {s} on → {t}")
        if isinstance(f, str):
            ids = f.split("->", 1)
            if len(ids) == 2:
                pair(*ids)
            ids_named = ids
        else:
            s, t, g = f.get("source"), f.get("target"), f.get("gate")
            if g and (g, s, t) in gate_of:
                add(f"gate:{gate_of[(g, s, t)]}", f"gate {g} on {s} → {t}")
            elif s and t:
                pair(s, t)
            whole = f.get("whole")
            for p in [*(f.get("parts") or []), *(m.get("part") for m in f.get("misfits") or [])]:
                if isinstance(p, dict):
                    p = p.get("part")
                if whole and p:
                    pair(p, whole)
            if kind in _EVIDENCE_KINDS and f.get("node") in ev_of:
                add(f"ev:{ev_of[f['node']]}", f"report on {f['node']}")
            ids_named = _ids_in(f)
            if t and not s:          # an outcome's record: the links into it it names
                for x in ids_named:
                    if (x, t) in edge_of:
                        pair(x, t)
        for x in ids_named:
            if x.endswith("/evidence") and x[:-9] in ev_of:
                add(f"ev:{ev_of[x[:-9]]}", f"report on {x[:-9]}")
            elif x in nodes:
                add(f"node:{x}", x)
        return out

    ids = {*nodes, *data["edges"], *data["evidence"]}

    def card(kind, f, status):
        if not isinstance(f, dict):
            return {"status": status, "refs": refs(kind, f), "head": _cap(_head(kind, f), ids),
                    "tag": None, "rows": []}
        tag, head = f.get("kind"), _head(kind, f)
        note = f.get("note")
        rows = _rows(f) + ([["verdict", note]] if note and note != head else [])
        return {"status": status, "refs": refs(kind, f), "head": _cap(head, ids),
                "tag": tag.replace("_", " ") if tag and tag != kind else None,
                "rows": [[k, _cap(v, ids)] for k, v in rows]}

    never, order = _measuring()
    coverage = final.get("coverage") or {}
    kinds = []
    for key in [*order, *(k for k in final if k not in order)]:
        v = final.get(key)
        cards = []
        if isinstance(v, list):
            cards = [card(key, f, "unresolved") for f in v]
        elif isinstance(v, dict) and key != "coverage" and any(
                s in v for s in ("remaining", "advisory", "gate_errors")):
            cards = [card(key, f, "unresolved") for f in v.get("remaining") or []]
            for f in v.get("advisory") or []:
                sure = f.get("measure_only") or (key in never and f.get("confirmed"))
                cards.append(card(key, f, "measured" if sure else "unconfirmed"))
            cards += [card(key, f, "error") for f in v.get("gate_errors") or []]
        else:
            continue
        # what carries no passing judgment on its final text (decoration's
        # `uncovered`: a claim, a pair "a->b", or a strand pair "a->b->c/gate"
        # — every claim named), less what an unresolved card already shows:
        # the rest changed after its last judgment and went unchecked
        failing = [{r[0] for r in c["refs"]} for c in cards if c["status"] == "unresolved"]
        unjudged = []
        for u in (coverage.get(key) or {}).get("unjudged_final") or []:
            rs = refs(key, {"nodes": [x for x in re.split(r"->|/|\|", str(u)) if x in nodes]})
            if not any({r[0] for r in rs} <= fl for fl in failing):
                unjudged.append({"key": str(u), "refs": rs})
        if not cards and not unjudged and key in _WARNINGS_ONLY:
            continue
        title, desc = ISSUE_KINDS.get(key, (key.replace("_gate", "").replace("_", " ").capitalize(), ""))
        cards.sort(key=lambda c: list(ISSUE_STATUS).index(c["status"]))
        kinds.append({"key": key, "title": title, "desc": desc, "never_repaired": key in never,
                      "items": cards, "unjudged": unjudged})
    counts = {s: sum(c["status"] == s for k in kinds for c in k["items"]) for s in ISSUE_STATUS}
    return {"kinds": kinds, "counts": counts, "status": ISSUE_STATUS, "rule": CONFIRM_RULE}


def issues_from_file(f, data):
    """The viewer's issue list from an outsider issues file (`nl_wrapper.
    issues`, final-issues.json) instead of the QC report: its kinds,
    statuses and issues as they stand, each item mapped to the viewer's
    click target."""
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
    kinds = []
    for k, kd in f["kinds"].items():
        cards = [{"status": i["status"], "refs": [r for r in map(ref, i["items"]) if r],
                  "head": i["summary"], "tag": i.get("severity"),
                  "rows": [[d["label"], d["text"]] for d in i.get("details") or []]
                  + ([["judgments", i["judgments"]]] if i.get("judgments") else [])}
                 for i in f["issues"] if i["kind"] == k]
        kinds.append({"key": k, "title": kd["title"], "desc": kd["description"],
                      "never_repaired": not kd.get("repaired", True), "items": cards,
                      "unjudged": []})
    return {"kinds": kinds,
            "counts": {s: f["counts"].get(s, 0) for s in f["statuses"]},
            "status": {s: (s, t) for s, t in f["statuses"].items()},
            "rule": f.get("judgment_rule", ""), "title": "Issues"}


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
header #issuesbtn{margin-right:8px}
header #issuesbtn.bad{border-color:#c0502a;color:#a03c1c;font-weight:600}
#panel a.back{display:inline-block;margin-bottom:8px;font-size:12.5px;color:#4a6fb5;cursor:pointer}
#panel .ilegend{font-size:12px;color:var(--muted);margin:6px 0 12px;line-height:1.6}
#panel .irule{margin-top:10px;line-height:1.45}
#panel .ihow{margin-top:14px;padding-top:8px;border-top:1px dashed var(--line)}
#panel details.kind{margin:8px 0;border:1px solid var(--line);border-radius:6px;background:#fff}
#panel details.kind>summary{padding:7px 10px;cursor:pointer;font-weight:600;font-size:13.5px}
#panel details.kind>summary .cnt{float:right;font-weight:400}
#panel .kbody{padding:0 10px 8px}
#panel .kdesc{font-size:12.5px;color:#555;line-height:1.45;margin:0 0 8px;padding:6px 8px;background:#f7f6f2;border-radius:4px}
#panel details.iss{margin:6px 0;border-left:3px solid #bbb;padding:4px 8px;background:#fcfcfa;border-radius:3px}
#panel details.iss>summary{cursor:pointer;font-size:12.5px;line-height:1.45;list-style-position:outside}
#panel details.iss .ihead{color:#333;margin-top:2px}
#panel details.iss .irow{font-size:12px;margin:5px 0 0;white-space:pre-wrap;line-height:1.4;color:#444}
#panel details.iss .irow b{color:var(--muted);font-weight:600;text-transform:uppercase;font-size:10.5px;letter-spacing:.05em;display:block}
#panel .st{display:inline-block;font-size:10.5px;border-radius:9px;padding:0 7px;margin-right:4px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
#panel .st-unresolved{background:#fbe3da;color:#a03c1c} #panel details.iss.s-unresolved{border-left-color:#c0502a;background:#fdf6f3}
#panel .st-measured{background:#e4eaf7;color:#35538f} #panel details.iss.s-measured{border-left-color:#4a6fb5}
#panel .st-unconfirmed{background:#eeeeea;color:#666} #panel details.iss.s-unconfirmed{border-left-color:#bbb}
#panel .st-error{background:#f6ead0;color:#8a5a00} #panel details.iss.s-error{border-left-color:#c9a227}
#panel .st-known{background:#e4eaf7;color:#35538f} #panel details.iss.s-known{border-left-color:#4a6fb5}
#panel .st-unchecked{background:#eeeeea;color:#666} #panel details.iss.s-unchecked{border-left-color:#bbb}
#panel .itag{font-size:11px;color:var(--muted);margin-right:4px}
#panel .unjudged{font-size:12px;color:#666;margin-top:8px}
#panel .clean{font-size:12px;color:var(--muted);margin-top:14px;line-height:1.5}
#panel details.more{margin-top:6px}
#panel details.more>summary{cursor:pointer;font-size:12px;color:var(--muted)}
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
// ── QC issues (D.issues, from the run's qc_report.json; null without one) ──
const ISS = D.issues;
let fromIssues = false;            // an item opened from the issue list: offer the way back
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
    if(panel.dataset.view==='issues'){ fromIssues=true;
      panel.querySelectorAll('details.kind').forEach(d=>{if(d.open) openKinds.add(d.dataset.k); else openKinds.delete(d.dataset.k);}); }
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
function opt(v, t, x){const o=document.createElement('option');o.value=v;
  o.textContent=((x&&x.unresolved&&x.unresolved.length)?'⚠ ':'')+t;sel.appendChild(o);}
Object.keys(D.nodes).sort().forEach(n=>opt('hit:node:'+n, n, D.nodes[n]));
Object.keys(D.edges).sort((a,b)=>parseInt(a.slice(1))-parseInt(b.slice(1))).forEach(e=>opt('hit:edge:'+e, e+'  ('+D.edges[e].source+' → '+D.edges[e].target+')', D.edges[e]));
Object.keys(D.gates).sort().forEach(k=>opt('hit:gate:'+k, 'gate '+k, D.gates[k]));
Object.keys(D.conj).sort().forEach(k=>opt('hit:conj:'+k, 'constituent '+k, D.conj[k]));
Object.keys(D.evidence).sort().forEach(k=>opt('hit:ev:'+k, 'evidence '+k+' ('+D.evidence[k].claim+')', D.evidence[k]));
sel.onchange=()=>{if(sel.value){fromIssues=false;select(sel.value);}};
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
    iss = data.get("issues")
    button = ""
    if iss:
        c = iss["counts"]
        notes = sum(n for s, n in c.items() if s != "unresolved")
        button = (f'<button id="issuesbtn" class="{"bad" if c["unresolved"] else ""}">'
                  f'{iss.get("title", "QC issues")}: '
                  f'{c["unresolved"]} unresolved · {notes} note{"s" if notes != 1 else ""}</button>')
        hint += (" <b>QC issues</b> (top right) lists every finding and advisory "
                 "note of the run's checks by kind.")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style></head>
<body>
<header><h1>{html.escape(title)}</h1><span class="meta">{html.escape(subtitle)}</span>
<span class="zoom">{button}<select id="picker"><option value="">jump to…</option></select>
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


def _report_beside(source):
    """The run's qc_report.json next to a document path or in an output
    folder, as a dict; None for anything else."""
    if isinstance(source, dict) or (isinstance(source, str)
                                    and source.lstrip().startswith("{")):
        return None
    p = Path(source)
    q = (p if p.is_dir() else p.parent) / "qc_report.json"
    return json.loads(q.read_text()) if q.exists() else None


def write_viewer(source, out, title=None, layout_name="tree", qc_report=None,
                 issues_file=None):
    """Render a decorated causal-graph document (see `_load_source`) to a
    self-contained viewer.html at `out`. `layout_name` is "tree" (default —
    probability-flow's own picture, `viz.render`: causes above effects,
    switches for gates, chips for evidence, engine probabilities; needs
    matplotlib, and falls back to "layered" without it) or "layered"
    (nl-wrapper's plain SVG, causes above effects, no numbers).
    `qc_report` (a dict or a path; default: the qc_report.json beside the
    document) adds the Issues list (`issues`); `issues_file` (an outsider
    issues file, `nl_wrapper.issues`, as a dict or a path) builds it from
    that file alone instead (final-viewer.html). Returns the output path."""
    document, stem = _load_source(source)
    data = prepare(document)
    if issues_file is not None:
        if isinstance(issues_file, (str, Path)):
            issues_file = json.loads(Path(issues_file).read_text())
        data["issues"] = issues_from_file(issues_file, data)
    else:
        if isinstance(qc_report, (str, Path)):
            qc_report = json.loads(Path(qc_report).read_text())
        data["issues"] = issues(qc_report if qc_report is not None
                                else _report_beside(source), data)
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
                + (f" · ⚠ {n_unres} item(s) with unresolved QC issues"
                   if n_unres and not data["issues"] else "")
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
    ap.add_argument("--qc", default=None,
                    help="the run's qc_report.json (default: the one beside "
                         "the document)")
    args = ap.parse_args(argv)
    p = Path(args.graph)
    out = Path(args.out) if args.out else (
        p / "viewer.html" if p.is_dir() else p.with_suffix(".viewer.html"))
    write_viewer(args.graph, out, title=args.title, layout_name=args.layout,
                 qc_report=args.qc)
    print(out)


if __name__ == "__main__":
    main()
