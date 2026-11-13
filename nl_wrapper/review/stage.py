"""Steps 4-6, staging: numbers and structure into the pf graph, the model's
movement against its budget, the notes each element's rewrite reads.

A structure edit is staged on the pf graph first, then the live
decoration follows it (D-53).
"""

from .. import causal_graph
from .actions import action_of
from .catalogue import MINOR_MAX_BITS, MODEL_MAX_TOTAL_BITS, REWRITE_CAP
from .legality import touch_keys
from .state import OverImpact, RewrittenThisRound, UnitFailed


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
    kept, asserted in the adapter); returns the edit record. Only an
    executed structure edit has a `stage` in the registry."""
    a, rec = p.action, action_of(p.action)
    if rec is None or rec.kind != "structure" or rec.stage is None:
        raise UnitFailed(f"{a.type} is a proposal only")
    return {"action": a.type, "items": list(a.items), **rec.stage(st, graph, a)}


def model_impact(st, new_doc, minor=False):
    """How far a unit's model edits move the hypothesis where the reveal
    game ends (every claim revealed, the reports as observed): the unit
    alone (recorded; at most `MINOR_MAX_BITS` for a `minor` unit, one whose
    model edits are all minor findings' shifts, D-226), and the review so
    far — every round's edits together — against the pipeline's graph (at
    most `MODEL_MAX_TOTAL_BITS`). Over either, the unit fails. The caller
    records `h_now` on commit."""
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
    if minor and shift > MINOR_MAX_BITS:
        raise OverImpact(f"a minor finding's shift moves the hypothesis's full-reveal "
                         f"credence {h0:.3f} -> {h1:.3f} ({shift:.2f} bits > "
                         f"{MINOR_MAX_BITS})")
    if total > MODEL_MAX_TOTAL_BITS:
        raise OverImpact(f"the review so far moves the hypothesis's full-reveal credence "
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
    """One finding as its writer reads it: the reviewer's reason, the words
    at fault and what to change — never its severity (P14, D-118)."""
    f = p.finding
    why = (p.action.rationale if p.action is not None else "") or ""
    return (f"- a review of the whole case found: {f.why_it_misleads}"
            + (f" (the words at fault: \"{f.quote}\")" if f.quote else "")
            + (f"\n  what to change: {why}" if why else "")
            # what the permission check expects to go wrong with it (D-187)
            + "".join(f"\n  a check of this change warned: {w}" for w in p.warnings))


def finding_keys(st, f):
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
                                                 "object_clash", "report_restates") else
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
        keys = finding_keys(st, p.finding)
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
    about it), else the unit's own; on a unit's second attempt, what was
    wrong with its first (`ReviewState.retry_note`, D-184)."""
    base = st.notes.get(key) or notes.get(key) or fallback
    return "\n".join(x for x in (base, st.retry_note) if x)


def write_once(st, key):
    """Claim a text element for THE rewrite of this round: a second rewrite
    of the same element in a later unit is a bug, and fails that unit."""
    if key in st.written:
        raise RewrittenThisRound(f"{key} was already rewritten this round; a text is "
                                 f"rewritten once, with every finding about it")
    n = st.history.rewrites.get(key, 0)
    if n >= REWRITE_CAP:
        raise UnitFailed(f"{key} was already rewritten {n} times in earlier rounds "
                         f"(at most {REWRITE_CAP})")
    st._unit_written.add(key)


def stage_numbers(st, graph, p):
    """Apply one number edit to the pf graph (the registry's `stage`);
    returns the edit record."""
    a = p.action
    return {"action": a.type, "items": list(a.items), **action_of(a).stage(st, graph, a)}
