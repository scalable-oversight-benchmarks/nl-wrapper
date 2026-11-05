"""Steps 4-6, staging: numbers and structure into the pf graph, the model's
movement against its budget, the notes each element's rewrite reads.

A structure edit is staged on the pf graph first, then the live
decoration follows it (D-53).
"""

from .. import causal_graph
from .bands import band_factor, band_index, item_rng, weight_for_factor
from .catalogue import MODEL_MAX_TOTAL_BITS, REWRITE_CAP
from .legality import action_direction, touch_keys
from .state import UnitFailed


def refresh_numbers(st, doc):
    """Copy the numbers of document `doc` into the live skeleton (edges'
    factors, gates, reports, starting credences), structure unchanged."""
    d = st.d
    sk = causal_graph.skeleton(causal_graph.load(doc, hypothesis=d.hyp_id),
                               evidence_observed=causal_graph.EVIDENCE_OBSERVED)
    edges = {(e["source"], e["target"]): e for e in sk["edges"]}
    for k, e in d.emap.items():
        if k in edges:
            for f in ("up", "down", "gate", "gate_id"):
                if f in edges[k]:
                    e[f] = edges[k][f]
    gates = {(g["node"], g["source"], g["target"]): g for g in sk.get("gates") or []}
    for g in d.graph.get("gates") or []:
        new = gates.get((g["node"], g["source"], g["target"]))
        if new:
            g.update(new)
    for nid, ev in (sk.get("evidence") or {}).items():
        if nid in (d.graph.get("evidence") or {}):
            d.graph["evidence"][nid].update(ev)
    cred = {n["id"]: n["credence"] for n in sk["nodes"]}
    for n in d.graph["nodes"]:
        if n["id"] in cred:
            n["credence"] = cred[n["id"]]


def restore(st, snap):
    st.d.restore(snap)
    refresh_numbers(st, st.doc)


def _skeleton(st, doc):
    return causal_graph.skeleton(causal_graph.load(doc, hypothesis=st.d.hyp_id),
                                 evidence_observed=causal_graph.EVIDENCE_OBSERVED)


def stage_structure(st, graph, p):
    """Apply one structure edit to the pf graph (every starting credence
    kept, asserted in the adapter); returns the edit record."""
    a, it = p.action, list(p.action.items)
    if a.type == "add_edge":
        x, y = it
        fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"w:{x}->{y}"))
        bits = weight_for_factor(fac, st.q.get(x, causal_graph.Q_DEFAULT),
                                 1 if action_direction(a) == "promotes" else -1)
        rec = causal_graph.add_link(graph, x, y, bits)
    elif a.type == "delete_node":
        rec = causal_graph.remove_claim(graph, it[0])
    else:
        raise UnitFailed(f"{a.type} is a proposal only")
    return {"action": a.type, "items": it, **rec}


def model_impact(st, new_doc):
    """How far a unit's model edits move the hypothesis where the reveal
    game ends (every claim revealed, the reports as observed): the unit
    alone (recorded), and the review so far — every round's edits together —
    against the pipeline's graph (at most `MODEL_MAX_TOTAL_BITS`; over it,
    the unit fails). The caller records `h_now` on commit."""
    hyp = st.d.hyp_id
    if st.h_now is None:
        st.h_now = causal_graph.full_reveal_credence(
            causal_graph.graph_from_document(st.doc), hyp)
    if st.history.h_start is None:
        st.history.h_start = st.h_now
    if st.h_start is None:
        st.h_start = st.history.h_start
    h0, h1 = st.h_now, causal_graph.full_reveal_credence(
        causal_graph.graph_from_document(new_doc), hyp)
    shift = abs(causal_graph.logit2(h1) - causal_graph.logit2(h0))
    total = abs(causal_graph.logit2(h1) - causal_graph.logit2(st.h_start))
    if total > MODEL_MAX_TOTAL_BITS:
        raise UnitFailed(f"the review so far moves the hypothesis's full-reveal credence "
                         f"{st.h_start:.3f} -> {h1:.3f} ({total:.2f} bits > "
                         f"{MODEL_MAX_TOTAL_BITS})")
    return {"hypothesis_full_reveal": (h0, h1), "shift_bits": shift,
            "round_shift_bits": total}


def apply_structure(st, new_doc, recs):
    """The live decoration follows the committed-to-be document: texts of
    what was deleted go, then every structure table is rebuilt from the
    new skeleton, the claim order included."""
    d = st.d
    for r in recs:
        if r["action"] == "delete_node":
            d.drop_claim(r["items"][0])
            st.edited.add(("node", r["items"][0]))
        elif r["action"] == "add_edge":
            st.edited.add(("edge", tuple(r["items"])))
    d.follow_structure(_skeleton(st, new_doc))


def unit_feedback(p):
    f = p.finding
    why = (p.action.rationale if p.action is not None else "") or ""
    return (f"- [{(f.severity or 'minor').upper()}] the whole-case review found: "
            f"{f.why_it_misleads}"
            + (f" (the words at fault: \"{f.quote}\")" if f.quote else "")
            + (f"\n  what to change: {why}" if why else ""))


def _finding_keys(st, f):
    """The text elements a finding is about, from its items (and its
    category for a bare claim id): links, gate texts, part texts, reports,
    starting-credence texts, claims."""
    d = st.d
    ev_of = {(e or {}).get("id"): c for c, e in (d.graph.get("evidence") or {}).items()}
    keys = set()
    for item in f.items:
        item = item.strip()
        if item.startswith("report of "):
            keys.add(("report", item[len("report of "):]))
        elif "->" in item:
            a, b = item.split("->", 1)
            if (a, b) in d.emap:
                keys.add(("link", a, b))
            keys |= {("gate",) + k for k in d.gate_keys if k[0] == a and k[2] == b}
            if (a, b) in d.conj_pairs:
                keys.add(("part", a, b))
            if ev_of.get(b) == a:
                keys.add(("report", a))
        elif item in ev_of:
            keys.add(("report", ev_of[item]))
        else:
            cat = (f.category or "").lower()
            keys.add(("cred", item) if cat == "credence_text" else
                     ("report", item) if cat in ("report_scope", "report_direction",
                                                 "object_clash") else
                     ("claim", item))
    return keys


def build_notes(st, planned):
    """The round's notes table: for every text element, the labelled
    feedback of EVERY finding about it — the ones whose own action rewrites
    it, and recorded, over-the-limit or proposal-only ones too — except
    findings the permission check refused (judged not real) and edits
    refused as contradictory. Each element's single rewrite reads them all."""
    notes, seen = {}, set()
    for p in planned:
        if p.status == "refused":
            continue
        keys = _finding_keys(st, p.finding)
        if p.action is not None:
            keys |= touch_keys(st, p.action)[0]
        line = unit_feedback(p)
        for k in keys:
            if (k, line) in seen:
                continue
            seen.add((k, line))
            notes.setdefault(k, []).append(line)
    st.notes = {k: "\n".join(v) for k, v in notes.items()}
    return st.notes


def note_for(st, notes, key, fallback=""):
    """The feedback for one element: the round's notes table (every finding
    about it), else the unit's own."""
    return st.notes.get(key) or notes.get(key) or fallback


def write_once(st, key):
    """Claim a text element for THE rewrite of this round: a second rewrite
    of the same element in a later unit is a bug, and fails that unit."""
    if key in st.written:
        raise UnitFailed(f"{key} was already rewritten this round; a text is "
                         f"rewritten once, with every finding about it")
    n = st.history.rewrites.get(key, 0)
    if n >= REWRITE_CAP:
        raise UnitFailed(f"{key} was already rewritten {n} times in earlier rounds "
                         f"(at most {REWRITE_CAP})")
    st._unit_written.add(key)


def stage_numbers(st, graph, p):
    """Apply one number edit to the pf graph; returns the edit record."""
    a, it = p.action, list(p.action.items)
    t = a.type
    if t in ("shift_weight", "flip_sign"):
        x, y = it
        w = causal_graph.edge_weight(graph, x, y)
        if t == "flip_sign":
            new = -w
        else:
            q = st.q.get(x, causal_graph.Q_DEFAULT)
            fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"w:{x}->{y}"))
            new = weight_for_factor(fac, q, w)
        rec = causal_graph.set_edge_weights(graph, y, {x: new})
        st.edited.add(("edge", (x, y)))
        if t == "shift_weight":
            st.fitted.add(("edge", (x, y)))
        _gate_follows(st, [(x, y)], fitted=(t == "shift_weight"))
        return {"action": t, "items": it, **rec}
    if t == "swap_weights":
        y, x1, x2 = it
        w1, w2 = causal_graph.edge_weight(graph, x1, y), causal_graph.edge_weight(graph, x2, y)
        rec = causal_graph.set_edge_weights(graph, y, {x1: w2, x2: w1})
        st.edited |= {("edge", (x1, y)), ("edge", (x2, y))}
        st.fitted |= {("edge", (x1, y)), ("edge", (x2, y))}
        _gate_follows(st, [(x1, y), (x2, y)], fitted=True)
        return {"action": t, "items": it, **rec}
    x = it[0]
    p1, p0 = causal_graph.report_rows(graph, x)
    if t == "flip_report":
        rec = causal_graph.set_report_rows(graph, x, p0, p1)
    else:
        lr = p1 / p0
        fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"r:{x}"))
        lr_new = fac if lr >= 1 else 1.0 / fac
        n1, n0 = lr_new * p0, p0
        if not n1 < 0.999:
            n1, n0 = p1, p1 / lr_new
        if not (0.0 < n0 < 1.0 and 0.0 < n1 < 1.0):
            raise UnitFailed(f"report of {x}: no probabilities give LR+ {lr_new:.3g}")
        rec = causal_graph.set_report_rows(graph, x, n1, n0)
        st.fitted.add(("evidence", x))
    st.edited.add(("evidence", x))
    return {"action": t, "items": it, **rec}


def _gate_follows(st, links, *, fitted):
    """A gate on an edited link has its gated weight scaled with it: it is
    edited too and, under a shift or swap (texts kept), number-fitted like
    the link, so its band-word hits are left by design."""
    for k in st.d.gate_keys:
        if (k[1], k[2]) in links:
            st.edited.add(("edge", (k[0], k[2])))
            if fitted:
                st.fitted.add(("edge", (k[0], k[2])))
