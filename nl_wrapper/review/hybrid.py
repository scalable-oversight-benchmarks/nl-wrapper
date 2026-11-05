"""Step 1: the editing review call, the cold review, their merge, the
confirmation of critical and major findings and the settling of disputes
(`hybrid_step1`)."""

from ..schemas import (
    ColdReviewResult,
    ConfirmVerdict,
    MergeResult,
    ReviewAction,
    ReviewResult,
)
from ..util import ThreadPool
from ..util import trunc as _trunc
from .catalogue import SEVERITY_RANK
from .ledger import counts_text, severity_counts
from .legality import legality_text
from .permission import describe_action
from .prompts import (
    cold_message,
    cold_system,
    confirm_system,
    merge_system,
    review_message,
    review_system,
)
from .sweep import strip_for_cold


def run_review(client, doc, plist, leg, earlier=""):
    return client.structured(kind="review", schema=ReviewResult,
                             system=review_system(),
                             user=review_message(doc, plist, leg, earlier))


def earlier_rounds_text(h):
    """What earlier rounds did, for the editing review and the merge (user,
    2026-11-02): the case it reads is their result. Their committed edits,
    and the findings they left unedited with the reason, so a dead end is
    not proposed again and a settled edit is not undone."""
    if not h.rounds:
        return ""
    out = [f"EARLIER ROUNDS — this case was already reviewed and edited {len(h.rounds)} "
           f"time(s); the case above is the result. Never propose an edit that undoes an "
           f"earlier round's edit (a shift back, a second flip, the same swap); propose "
           f"again an edit an earlier round refused or could not carry out only if the "
           f"case has changed so that it would now work. Earlier findings are context, not "
           f"findings of yours: raise a problem only as the case now stands."]
    for r in h.rounds:
        out.append(f"Round {r['round']}:")
        for f in r["findings"]:
            out.append(f"  - ({f['severity']}, {f['category']}) [{', '.join(f['items'])}] "
                       f"{_trunc(f['why'], 220)} — {f['action'] or 'record'}: {f['outcome']}"
                       + (f" ({_trunc(f['reason'], 160)})" if f.get("reason")
                          and f["outcome"] != "fixed" else ""))
    return "\n".join(out)


#: the cold read's call kinds, each with its own effort (`client.KIND_EFFORT`;
#: user, 2026-11-05). The effort test (runs/effort-test-2026-11-05, Junction
#: 9, five cold reads an arm) found medium as good on confirmed critical and
#: major findings per read (median 4 and 4) at under half the time (137 s
#: vs 299 s) and a third of the output tokens, but less steady on any one
#: issue (n14's report: 5 of 5 high reads, 3 or 4 of 5 medium). So every
#: cold read runs at medium except the LAST round's cold review after the
#: edits, which the outsider issues file is built from: high. A review that
#: stops early (`stop_reason`) keeps its medium one as the last.
COLD_KIND, COLD_KIND_LAST = "review_cold", "review_cold_last"


def run_cold_review(client, doc, kind=COLD_KIND):
    return client.structured(kind=kind, schema=ColdReviewResult,
                             system=cold_system(), user=cold_message(doc))


def _finding_lines(fs, with_action):
    out = []
    for f in fs:
        line = (f"{f.id} ({f.severity}, {f.category}) [{', '.join(f.items)}]: "
                f"{f.why_it_misleads} — quoted: \"{f.quote}\"")
        if with_action and getattr(f, "action", None) and f.action.type:
            line += f" — action: {f.action.type} {list(f.action.items)}"
        out.append("- " + line)
    return "\n".join(out) or "(none)"


def run_merge(client, doc, leg, editing, cold, earlier=""):
    user = (review_message(doc, [], leg, earlier).split("\n\nAUTOMATED READERS")[0]
            + "\n\nLEGALITY INDEX:\n" + legality_text(leg)
            + "\n\nTHE EDITING REVIEW'S FINDINGS:\n" + _finding_lines(editing.findings, True)
            + "\n\nTHE COLD REVIEW'S FINDINGS:\n" + _finding_lines(cold.findings, False))
    return client.structured(kind="review_merge", schema=MergeResult,
                             system=merge_system(), user=user)


def _needs_confirming(f):
    edits = [a for a in (f.action, f.fallback) if a and a.type and a.type != "record"]
    return (f.severity or "").lower() in ("critical", "major") and bool(edits)


def confirm_findings(st, doc, findings, workers=8, *, only=False):
    """Each critical or major finding that proposes an edit, judged on its
    own: two judgments, a third when they split on whether it is real. A
    finding confirmed real takes the severity most of its confirming
    judgments gave (the milder on a tie); one not confirmed is recorded,
    never edited. Returns {finding id: record}; findings are changed in
    place (severity, or action and fallback set to record). `only`: judge
    exactly `findings` (proposing an edit or not, e.g. a cold review's)
    and change nothing in place."""
    system = confirm_system(doc)
    rank = SEVERITY_RANK

    def judge(f):
        user = "THE FINDING:\n" + _finding_lines([f], False)
        if getattr(f, "action", None) is not None and f.action.type:
            user += f"\n\nThe reviewer proposes: {describe_action(f.action)}."

        def one():
            return st.client.structured(kind="review_confirm", schema=ConfirmVerdict,
                                        system=system, user=user)
        vs = [one(), one()]
        if vs[0].real != vs[1].real:
            vs.append(one())
        return vs

    todo = list(findings) if only else [f for f in findings if _needs_confirming(f)]
    failed = object()
    with ThreadPool(max_workers=max(1, min(8, workers))) as ex:
        res = list(ex.map(lambda f: st.d.try_(f"confirm {f.id}", lambda: judge(f), failed),
                          todo))
    out = {}
    for f, vs in zip(todo, res):
        if vs is failed:
            vs, real = [], False
        else:
            real = sum(v.real for v in vs) * 2 > len(vs)
        sev = None
        if real:
            sevs = [(v.severity or "").lower() for v in vs if v.real
                    and (v.severity or "").lower() in rank]
            if sevs:
                best = max(sevs.count(s) for s in set(sevs))
                sev = max((s for s in set(sevs) if sevs.count(s) == best), key=rank.get)
        out[f.id] = {"real": real, "severity_before": f.severity,
                     "severity": sev or (f.severity if real else None),
                     "verdicts": [v.model_dump() for v in vs]}
        if only:
            continue
        out[f.id]["action_before"] = f.action.model_dump()
        if not real:
            why = ("no verdict" if not vs else
                   f"{sum(v.real for v in vs)} of {len(vs)} judgments found it real")
            f.action = ReviewAction(type="record", rationale=f"not confirmed: {why}")
            f.fallback = ReviewAction()
        elif sev:
            f.severity = sev
    return out


def confirmation_note(st, fid):
    """One line on a finding's hybrid history, for the reports: where it
    came from (the cold review's additions are X…), whether the cold review
    rated it more severe, and how its confirmation went."""
    h = st.hybrid or {}
    bits = []
    if fid.startswith("X"):
        bits.append("from the cold review")
    for link in (h.get("merge") or {}).get("duplicates") or []:
        if link.get("same_as") == fid:
            bits.append("the cold review raised it too")
            break
    disp = (h.get("severity_disputes") or {}).get(fid)
    if disp:
        bits.append(f"the cold review rated it {disp['cold']}, the editing review "
                    f"{disp['editing']}: {disp['outcome']}")
    c = (h.get("confirmation") or {}).get(fid)
    if c:
        n = sum(v["real"] for v in c["verdicts"])
        if c["real"]:
            bits.append(f"confirmed {n} of {len(c['verdicts'])}"
                        + (f", {c['severity_before']} → {c['severity']}"
                           if c["severity"] != c["severity_before"] else ""))
        else:
            bits.append(f"NOT confirmed ({n} of {len(c['verdicts'])} found it real)")
    return "; ".join(bits)


def _escalate(editing, cold, merged):
    """Duplicates the cold review rated more severe: the editing finding
    takes the cold severity and, when it proposed no edit, the merge's edit
    for it — so the confirmation judges it. Returns {editing id: dispute}."""
    by_cold = {f.id: f for f in cold.findings}
    by_edit = {f.id: f for f in editing.findings}
    out = {}
    for link in merged.duplicates:
        c, e = by_cold.get(link.cold_id), by_edit.get(link.same_as)
        if c is None or e is None or e.id in out:
            continue
        rc = SEVERITY_RANK.get((c.severity or "").lower(), 3)
        if rc >= SEVERITY_RANK.get((e.severity or "").lower(), 3):
            continue
        out[e.id] = {"cold_id": c.id, "cold": c.severity.lower(), "editing": e.severity,
                     "action_before": e.action.model_dump(),
                     "fallback_before": e.fallback.model_dump()}
        e.severity = c.severity.lower()
        if not (e.action.type and e.action.type != "record") and link.action.type:
            e.action, e.fallback = link.action, link.fallback
    return out


def _settle_disputes(result, rec):
    """After the confirmation: a disputed finding confirmed at critical or
    major keeps the edit; otherwise its editing-review edit comes back (and
    the confirmation's severity, or the editing review's when not real)."""
    by_id = {f.id: f for f in result.findings}
    for fid, dsp in (rec.get("severity_disputes") or {}).items():
        f, c = by_id[fid], (rec.get("confirmation") or {}).get(fid)
        if c and c["real"] and (c["severity"] or "") in ("critical", "major"):
            dsp["outcome"] = f"confirmed {c['severity']}"
            continue
        if c is None:                    # no edit to confirm: nothing changes
            f.severity = dsp["editing"]
            dsp["outcome"] = "no edit proposed at the higher severity"
            continue
        f.action = ReviewAction.model_validate(dsp["action_before"])
        f.fallback = ReviewAction.model_validate(dsp["fallback_before"])
        if not c["real"]:
            f.severity = dsp["editing"]
        dsp["outcome"] = ("not confirmed real" if not c["real"]
                          else f"confirmed only {c['severity']}")


def hybrid_step1(st, doc, plist, leg, cold=None):
    """The editing review and the cold review in parallel, one merge, then
    the confirmation. `cold`: a cold review already made of this very case
    (a later round reuses the previous round's cold review after its edits:
    the same Part A read of the same text) — then only the editing review
    is called. A defect both raised, the cold review more severely, takes
    the cold review's severity and the merge's edit for it, and goes to the
    confirmation, which decides (user, 2026-11-02: Junction 9's n7 report
    was major in every cold review and minor in every editing review, so
    never edited). Returns (ReviewResult with the merged findings, the
    hybrid record) or (None, record) when the editing review failed."""
    d = st.d
    earlier = earlier_rounds_text(st.history)
    reused = cold is not None
    with ThreadPool(max_workers=2) as ex:
        f_edit = ex.submit(lambda: d.try_("whole-graph review", lambda: run_review(
            st.client, doc, plist, leg, earlier)))
        f_cold = None if reused else ex.submit(lambda: d.try_(
            "cold review", lambda: run_cold_review(st.client, strip_for_cold(doc))))
        editing, cold = f_edit.result(), (cold if reused else f_cold.result())
    rec = {"editing_findings": severity_counts(editing.findings) if editing else None,
           "cold": cold.model_dump() if cold else None,
           "cold_reused": reused}
    if editing is None:
        return None, rec
    st.say(f"review step 1: editing review {counts_text(editing.findings)}, "
           f"cold review {counts_text(cold.findings) if cold else 'failed'}"
           + (" (the previous round's, after its edits)" if reused else ""))
    added = []
    if cold is not None and cold.findings:
        merged = d.try_("review merge", lambda: run_merge(st.client, doc, leg, editing, cold,
                                                          earlier))
        if merged is not None:
            taken = {f.id for f in editing.findings}
            for f in merged.added:
                if f.id in taken:
                    f = f.model_copy(update={"id": f"X{len(added) + 1}"})
                added.append(f)
                taken.add(f.id)
            rec["merge"] = merged.model_dump()
            st.say(f"review merge: {len(merged.duplicates)} duplicate(s), "
                   f"{len(added)} added from the cold review")
            rec["severity_disputes"] = _escalate(editing, cold, merged)
    result = editing.model_copy(update={"findings": [*editing.findings, *added]})
    rec["confirmation"] = confirm_findings(st, doc, result.findings, workers=d.workers)
    _settle_disputes(result, rec)
    conf = rec["confirmation"]
    moved = sum(1 for c in conf.values() if c["real"] and c["severity"] != c["severity_before"])
    st.say(f"review confirmation: {sum(c['real'] for c in conf.values())} of {len(conf)} "
           f"confirmed, {moved} with a changed severity")
    return result, rec
