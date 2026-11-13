"""Checking the plan: the shape audit of each strand, the audit of the
entries' wording, and the plan check (per-slot isolation, gate-alone and
the hypothesis's definition, judged in parallel)."""
import re

from .. import errors
from ..schemas import EntryAudit, ShapeAudit
from ..util import ThreadPool
from . import slots
from .plan import plan_lines
from .prompts import ENTRY_AUDIT_SYSTEM, SHAPE_AUDIT_SYSTEM


def either_majority(judge, flags):
    """Two judgments, always (in parallel); a finding both raise is
    confirmed, one only one of them raises goes to a third judgment, which
    decides. Unlike `qc.majority` a finding the FIRST judgment missed is
    still in play: a shape problem (a one-object strand) one reading misses
    is often the one the other names. Returns (confirmed, unconfirmed,
    verdicts)."""
    with ThreadPool(max_workers=2) as ex:
        v1, v2 = ex.map(judge, (0, 1))
    f1, f2 = set(flags(v1)), set(flags(v2))
    confirmed, split, verdicts = f1 & f2, f1 ^ f2, [v1, v2]
    if split:
        v3 = judge(2)
        verdicts.append(v3)
        confirmed |= split & set(flags(v3))
    return confirmed, (f1 | f2) - confirmed, verdicts


def plain_label(s, known):
    """A strand label or slot id as a judgment wrote it — bare, bracketed,
    or followed by more words ("[k] CAUSE strand") — reduced to the label
    when one of `known` can be read off it; else unchanged."""
    s = str(s or "").strip()
    if s in known:
        return s
    m = re.match(r"\[([^\]]+)\]", s)
    head = (m.group(1) if m else s.split(maxsplit=1)[0] if s else "").strip()
    return head if head in known else s


def kept_apart(sk, members):
    """Whether any two of `members` are slots the sketch keeps apart: one
    of them must tell nothing about the other (it is among its isolation
    targets)."""
    ms = set(members)
    return any(ms & (set(sk["contexts"].get(n, ([], [], []))[2]) - {n})
               for n in ms)


def audit_system(system, sk, hypothesis):
    """An audit's system prompt: its constant, then the run-stable
    hypothesis and sketch (D-76's layout); the plan is the user message
    # G9 P31"""
    return "\n".join([system, "", f"HYPOTHESIS: {hypothesis}", "",
                      *slots.sketch_lines(sk)])


def audit_plan(client, sk, hypothesis, plan, scope="entries"):
    """One holistic audit of the plan. `scope` "shape" (SHAPE_AUDIT_SYSTEM,
    the shape phase): one-object strands — the finding about a strand as a
    whole, kept only for a strand with two slots the sketch keeps apart
    (`kept_apart`). "entries" (ENTRY_AUDIT_SYSTEM, beside every slot check):
    cross-references and broken links — each about one slot; a broken link
    the sketch does not draw, or one between a definition's part and its
    whole (a definition's fit is not the entry audit's, D-09, G9 P25), is
    dropped, and a gate's broken link named against its link's source is
    read against that link's outcome (G9 S1-26). Neither audit asks for
    argumentative entries (D-07), so that list is always empty. Each
    finding either of two judgments raises is decided by
    `either_majority`. Returns
    (argumentative, one_object, cross_refs, number of unconfirmed findings,
    broken_links) — the lists the other scope asks for empty."""
    user = "\n".join(["THE PLAN:", *plan_lines(plan, sk)])
    labels = {s["label"] for s in sk["strands"] + sk["gates"]}
    ids = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}
    shape = scope == "shape"
    schema, system = ((ShapeAudit, SHAPE_AUDIT_SYSTEM) if shape
                      else (EntryAudit, ENTRY_AUDIT_SYSTEM))
    system = audit_system(system, sk, hypothesis)
    part_of = {(p, w) for w, (_o, ps) in sk["defs"].items() for p in ps}
    # a gate's link: its source -> its outcome, per gate
    gate_src = {}
    for (s_, t_), gnodes in sk["gated"].items():
        for g in gnodes:
            gate_src.setdefault(g, {})[s_] = t_

    def drawn(x):                 # a broken link the sketch draws
        return (not shape and x.where in ids and x.other != x.where
                and (x.other in sk["parents"].get(x.where, ())
                     or x.other in sk["children"].get(x.where, ())))

    def co_causes(x):             # two causes the sketch draws into one entry
        return (not shape and x.where in ids and x.other in ids and x.other != x.where
                and bool(set(sk["children"].get(x.where, ()))
                         & set(sk["children"].get(x.other, ()))))

    def judged_link(x):           # a drawn link the entry audit judges
        return (drawn(x) and (x.where, x.other) not in part_of
                and (x.other, x.where) not in part_of)

    def keys(a):
        return ({("obj", x.where) for x in a.one_object
                   if shape and x.where in apart}
                | {("xref", x.where, x.other)
                   for x in a.cross_refs
                   if not shape and x.where in ids and x.other in ids}
                | {("link", x.where, x.other)
                   for x in a.broken_links if judged_link(x)}
                | {("borrow", x.where, x.other)
                   for x in a.borrowed if drawn(x)}
                | {("opposed", x.where, x.other)
                   for x in a.opposed if co_causes(x)})

    known = labels | ids | {sk["hyp"]}
    # a one-object strand needs two slots the sketch keeps apart: a strand
    # that is one cause and the effect it brings about has none # D-08
    apart = {s["label"] for s in sk["strands"] + sk["gates"]
             if kept_apart(sk, s["slots"])}

    def judge(_i):
        a = client.structured(kind="subtopic_audit", schema=schema,
                              system=system, user=user)
        return _read_audit(a, sk, known, gate_src)
    confirmed, unconfirmed, audits = either_majority(judge, keys)
    obj, xref, links = _first_wording(audits, confirmed)
    return [], obj, xref, len(unconfirmed), links


def _read_audit(a, sk, known, gate_src):
    """One audit judgment, its findings named as the sketch names them: a
    judgment often names a strand the way the plan shows it, bracketed or
    with more words after it (`plain_label`, D-08); each link finding's
    kind set; a gate's broken link read against its link's outcome; and the
    hypothesis, which is fixed, never the end that must change."""
    for x in (a.one_object + a.cross_refs + a.broken_links + a.borrowed + a.opposed):
        x.where, x.other = plain_label(x.where, known), plain_label(x.other, known)
    for x in a.borrowed:
        x.kind = "borrowed"
    for x in a.opposed:
        x.kind = "opposed"
    for x in a.broken_links:
        # "its link" read as the source end: the gate's drawn link is into
        # the outcome # G9 S1-26
        t_ = gate_src.get(x.where, {}).get(x.other)
        if t_ is not None and x.other not in sk["children"].get(x.where, ()):
            x.other = t_
    for x in (a.broken_links + a.borrowed + a.opposed):
        if x.where == sk["hyp"]:      # the hypothesis is fixed: its end changes
            x.where, x.other = x.other, x.where
    return a


def _first_wording(audits, confirmed):
    """(one-object strands, cross-references, link findings): each
    confirmed finding as the first judgment that raised it worded it."""
    seen, obj, xref, links = set(), [], [], []
    for a in audits:
        for x in a.one_object:
            k = ("obj", x.where)
            if k in confirmed and k not in seen:
                seen.add(k)
                obj.append(x)
        for x in a.cross_refs:
            k = ("xref", x.where, x.other)
            if k in confirmed and k not in seen:
                seen.add(k)
                xref.append(x)
        for x in (a.broken_links + a.borrowed + a.opposed):
            k = ({"borrowed": "borrow", "opposed": "opposed"}.get(x.kind, "link"),
                 x.where, x.other)
            if k in confirmed and k not in seen:
                seen.add(k)
                links.append(x)
    return obj, xref, links


def check_plan(client, graph, sk, hypothesis, plan, judged, workers=8,
               say=None, label="plan check", world=None):
    """One PLAN CHECK, slot-level only: the per-slot isolation calls (every
    slot whose entry, or an ancestor's, changed since it was last judged
    clean — all in parallel) beside the ENTRY audit (`audit_plan` scope
    "entries"). `judged` {slot: fingerprint of the entries it was judged
    clean against} is updated; `say` gets a line when the check starts.
    Returns {"pairs": {pair: finding}, "argumentative", "one_object" (always
    empty: a strand's shape is the shape phase's), "cross_refs",
    "broken_links", "unconfirmed", "judged_slots", "flagged_in" (the slots
    whose own call raised a confirmed link), "definitions" (the hypothesis's
    own definition, `check_hyp_definition`; empty for any other graph)}.
    Only the hypothesis's own definition is checked here: the claim phase
    can never repair it whole (the hypothesis is fixed); other definitions
    are the claim phase's definition check's (D-09)."""

    from .. import qc as qc_checks
    ent = slots.check_texts(plan, hypothesis, sk["hyp"])
    anc = qc_checks.isolation_ancestors(graph)
    gated = qc_checks.gated_outcomes(graph)

    def fp(a):
        # a gate is also judged against the outcomes of the links it gates
        # (descendants, so not among its ancestors): a replan of one of
        # them re-judges the gate
        base = (ent.get(a), tuple(ent.get(x) for x in anc.get(a, ())))
        if a not in gated:
            return base
        return base + (tuple(ent.get(t) for _s, t in gated[a]),)
    only = {a for a in ent if judged.get(a) != fp(a)}
    hd = slots.hyp_definition(sk)
    if say:
        say(f"{label} started: {len(only)} slot(s) to judge in parallel, "
            f"the entries' wording audited beside them"
            + (", and the hypothesis's definition" if hd else ""))
    with ThreadPool(max_workers=3) as ex:
        iso = ex.submit(qc_checks.run_plan_isolation, client, graph, ent,
                        workers, only)
        aud = ex.submit(audit_plan, client, sk, hypothesis, plan, "entries")
        # a definition is judged on the plain entries (the claims to be)
        dfn = (ex.submit(check_hyp_definition, client, graph, sk,
                         {**slots.entries_of(plan), sk["hyp"]: hypothesis}, judged,
                         world)
               if hd else None)
        (fails, ran), (argued, one_obj, xrefs, unconf, links) = \
            iso.result(), aud.result()
        defs, def_unconf = dfn.result() if dfn else ([], 0)
    unconf += def_unconf
    pairs, flagged_in = {}, set()
    for a in ran:
        rows = fails.get(a, [])
        if any(errors.no_verdict(f) for f in rows):
            continue                          # no verdict: judged again next time
        found = [f for f in rows if f.get("confirmed")]
        unconf += sum(len(f.get("links") or []) for f in rows if f.get("advisory"))
        if not found:
            judged[a] = fp(a)
            continue
        judged.pop(a, None)
        flagged_in.add(a)
        for f in found:
            for x in f["links"]:
                key = tuple(sorted((a, x["other"])))
                pairs.setdefault(key, {"node": a, "held": f.get("held") or [],
                                       **x})
    return {"pairs": pairs, "argumentative": argued, "one_object": one_obj,
            "cross_refs": xrefs, "broken_links": links, "definitions": defs,
            "unconfirmed": unconf, "judged_slots": len(ran),
            "flagged_in": flagged_in}


#: the `judged` key of the hypothesis's definition (slot keys are bare ids)
HYP_DEF_KEY = "def:hypothesis"


def check_hyp_definition(client, graph, sk, ent, judged, setting=None):
    """The claim phase's definition judge (`qc.check_definition`, read
    plainly) on the hypothesis's OWN definition, as its PLANNED entries
    stand — only when the hypothesis is a definition's whole
    (`slots.hyp_definition`). The hypothesis is fixed, so the claim phase
    can only move the parts: the parts must fit it before any claim is
    written. Judged again only when an entry changed since it was judged
    clean (`judged[HYP_DEF_KEY]`). `setting`: the case's world line; the
    judge reads the claims in it (with none it reads a part that omits a
    detail of the whole, a year say, as true of another year). Returns
    (confirmed findings — the judge's misfit / overlap dicts —,
    unconfirmed flags)."""
    from .. import qc as qc_checks
    hd = slots.hyp_definition(sk)
    if not hd:
        return [], 0
    op, parts = hd
    w = sk["hyp"]
    if not all(p in ent for p in parts):
        return [], 0
    texts = {p: ent[p] for p in parts}
    ups, linked = qc_checks.part_geometry(graph, texts)
    shared = {k: [(u, ent.get(u, "")) for u in us] for k, us in ups.items()}
    linked = [(a, b, [(m, ent.get(m, "")) for m in mid]) for a, b, mid in linked]
    # everything the judge reads: the hypothesis, its parts, the shared
    # upstream entries and a connector's entries (D-40, D-137)
    fp = (ent[w], tuple(ent[p] for p in parts),
          tuple(sorted((k, tuple(v)) for k, v in shared.items())),
          tuple((a, b, tuple(mid)) for a, b, mid in linked))
    if judged.get(HYP_DEF_KEY) == fp:
        return [], 0
    r = qc_checks.run_guarded({"check": "definition_gate", "whole": w},
                         lambda: qc_checks.check_definition(
                             client, w, ent[w], texts, op=op or "and",
                             shared=shared, linked=linked, hypothesis=ent[w],
                             setting=setting))
    rows = qc_checks.as_rows(r)
    if any(errors.no_verdict(f) for f in rows):
        return [], 0                        # no verdict: judged again next time
    mine = [f for f in rows if f.get("confirmed")]
    unconf = sum(len(f.get("misfits") or []) + len(f.get("overlaps") or [])
                 for f in rows if f.get("advisory"))
    if mine:
        judged.pop(HYP_DEF_KEY, None)
    else:
        judged[HYP_DEF_KEY] = fp
    return mine, unconf
