"""Step 1: the editing review call, the cold review, their merge, the
confirmation of every finding and the settling of disputes
(`hybrid_step1`).

One full read finds about half the problems, and severity drifts between
reads (D-50). So two reads run side by side: the editing review (with the
pipeline's findings) and a cold review (rubric Part A only, no findings).
One call merges them, and every finding is confirmed by separate judgments
before any edit is planned (D-176). A cold review is itself two readings
made side by side and joined (`cold_readings`, D-196).
"""

from .. import issues as issues_file
from .. import qc as qc_checks
from ..schemas import (
    ColdReviewResult,
    ColdUnion,
    ConfirmVerdict,
    MergeResult,
    ReviewAction,
    ReviewResult,
    SeverityGrade,
)
from ..util import ThreadPool
from ..util import trunc as _trunc
from . import rejected
from .catalogue import SEVERITY_RANK, severity_rank
from .ledger import counts_text, severity_counts
from .legality import legality_text
from .permission import describe_action
from .prompts import (
    COLD_UNION_SYSTEM,
    case_message,
    cold_message,
    cold_system,
    cold_union_message,
    confirm_system,
    grade_system,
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
    """What earlier rounds did, for the editing review and the merge (D-50):
    the case it reads is their result. Their committed edits,
    and the findings they left unedited with the reason, so a refused edit
    is not proposed again, a failed one may be (its writer reads why it
    failed, D-194) and a settled edit is not undone."""
    if not h.rounds:
        return ""
    out = [f"EARLIER ROUNDS — this case was already reviewed and edited {len(h.rounds)} "
           f"time(s); the case above is the result. Never propose an edit that undoes an "
           f"earlier round's edit (a shift back, a second flip, the same swap); propose "
           f"again an edit an earlier round refused only if the case has changed so that "
           f"it would now work. An edit an earlier round tried and could not carry out may "
           f"be proposed again: its writer is told what the failed attempt wrote and why "
           f"it failed. Earlier findings are "
           f"context, not findings of yours: raise a problem only as the case now stands."]
    for r in h.rounds:
        out.append(f"Round {r['round']}:")
        for f in r["findings"]:
            out.append(f"  - ({f['severity']}, {f['category']}) [{', '.join(f['items'])}] "
                       f"{_trunc(f['why'], 220)} — {f['action'] or 'record'}: "
                       f"{OUTCOME_WORDS.get(f['outcome'], f['outcome'])}"
                       + (f" ({_trunc(f['reason'], REASON_CUT)})" if f.get("reason")
                          and f["outcome"] != "fixed" else "")
                       # the refusal's suggested change: the judge read the whole
                       # case (D-163)
                       + (f" The refusal suggested instead: {_trunc(f['amendment'], 300)}"
                          if f.get("amendment") else ""))
    return "\n".join(out)


#: how much of a reason the next round's reviewer reads: the judges' one
#: sentence whole (D-183; a median of about 170 characters and at most 259
#: on the first 1.2.0 runs)
REASON_CUT = 260

#: an earlier round's outcome as the editing review reads it (G9 REV-21:
#: no internal status codes). An edit's is its re-check's verdict (D-182).
OUTCOME_WORDS = {"fixed": "edited, and judged fixed",
                 "persisting": "edited, but the problem persists",
                 "committed": "edited; not judged since",
                 "refused": "refused", "carry_over": "failed when carried out",
                 "not_applied": "not tried (over the round's limit)",
                 "proposal": "proposed only", "record": "recorded",
                 "pending": "not carried out"}


#: the cold read's call kinds, each with its own effort (`client.KIND_EFFORT`;
#: both medium since D-123): the LAST round's cold review after the edits,
#: which the outsider issues file is built from, keeps its own kind so a run
#: can raise it alone (`advanced.effort_by_kind`). A review that ends before
#: its cap (D-216) made that round's read with the first kind # D-51, D-123
COLD_KIND, COLD_KIND_LAST = "review_cold", "review_cold_last"


def run_cold_review(client, doc, kind=COLD_KIND):
    return client.structured(kind=kind, schema=ColdReviewResult,
                             system=cold_system(), user=cold_message(doc))


#: how many cold readings are made of one case, side by side (D-196)
COLD_READINGS = 2


def cold_readings(st, doc, kind=COLD_KIND):
    """A cold review of one case: `COLD_READINGS` readings made side by
    side and joined into one (D-196). One call says which of the second
    reading's findings repeat one of the first's; the rest are added under
    new ids, and a repeated finding takes the graver of its two severities
    (the confirmation rates every finding afresh). A reading that failed is
    left out; the join failing adds every finding of the second reading,
    repeats and all. Returns the joined review (None when every reading
    failed) and records the counts (`st.cold_readings`)."""
    d = st.d
    with ThreadPool(max_workers=COLD_READINGS) as ex:
        got = [f.result() for f in [
            ex.submit(lambda: d.try_("cold review", lambda: run_cold_review(
                st.client, doc, kind=kind))) for _ in range(COLD_READINGS)]]
    got = [g for g in got if g is not None]
    rec = {"kind": kind, "readings": [len(g.findings) for g in got]}
    st.cold_readings.append(rec)
    if len(got) < 2:
        return got[0] if got else None
    first, second = got
    again = [f.model_copy(update={"id": f"S{i}"}) for i, f in enumerate(second.findings, 1)]
    same = {}
    if first.findings and again:
        union = d.try_("cold review join", lambda: st.client.structured(
            kind="review_cold_union", schema=ColdUnion, system=COLD_UNION_SYSTEM,
            user=cold_union_message(finding_lines(first.findings),
                                    finding_lines(again))))
        rec["joined"] = union is not None
        ids, theirs = {f.id for f in first.findings}, {f.id for f in again}
        same = {r.second_id: r.same_as for r in (union.repeats if union else [])
                if r.same_as in ids and r.second_id in theirs}
    out, taken = {f.id: f for f in first.findings}, {f.id for f in first.findings}
    for f in again:
        if f.id in same:
            old = out[same[f.id]]
            if severity_rank(f.severity) < severity_rank(old.severity):   # the graver
                out[old.id] = old.model_copy(update={"severity": f.severity})
            continue
        new = next(f"F{i}" for i in range(1, len(taken) + 2) if f"F{i}" not in taken)
        taken.add(new)
        out[new] = f.model_copy(update={"id": new})
    rec.update(repeats=len(same), union=len(out))
    st.say(f"cold review: two readings, {rec['readings'][0]} and {rec['readings'][1]} "
           f"finding(s); {len(same)} repeated, {len(out)} in all")
    return first.model_copy(update={
        "verdict": "ready" if first.verdict == second.verdict == "ready" else "not_ready",
        "findings": list(out.values())})


#: the verdict recorded for a cold read after the edits that gave no
#: answer: never a model's answer (the schema allows ready / not_ready)
COLD_FAILED = "failed"


def failed_cold():
    """The record of a cold read that gave no answer: no findings, verdict
    `COLD_FAILED` (built unvalidated, as no model may give that verdict)."""
    return ColdReviewResult.model_construct(verdict=COLD_FAILED, case_map_notes="",
                                            findings=[])


def cold_of(review):
    """A round record's cold read after the edits, or None when it failed
    (its findings are unknown, never none)."""
    rec = review["cold_review"]
    return None if rec.get("verdict") == COLD_FAILED else ColdReviewResult.model_validate(rec)


def finding_lines(fs, *, action=False, severity=True, summary=False):
    """Findings as the merge and the confirmation read them. `severity`:
    False for the confirmation, which rates it afresh (G9 ruling P30, D-50:
    severity drifts between reads, so the reviewer's rating is not shown);
    `summary`: the merge copies each cold finding's summary (REV-06)."""
    out = []
    for f in fs:
        tag = f"{f.severity}, {f.category}" if severity else f.category
        line = (f"{f.id} ({tag}) [{', '.join(f.items)}]: "
                f"{f.why_it_misleads} — quoted: \"{f.quote}\"")
        if summary and getattr(f, "summary", ""):
            line += f" — summary: {f.summary}"
        if action and getattr(f, "action", None) and f.action.type:
            line += f" — action: {f.action.type} {list(f.action.items)}"
        out.append("- " + line)
    return "\n".join(out) or "(none)"


def run_merge(client, doc, leg, editing, cold, earlier=""):
    user = (case_message(doc, earlier)
            + "\n\nLEGALITY INDEX:\n" + legality_text(leg)
            + "\n\nTHE EDITING REVIEW'S FINDINGS:\n"
            + finding_lines(editing.findings, action=True, summary=True)
            + "\n\nTHE COLD REVIEW'S FINDINGS:\n"
            + finding_lines(cold.findings, summary=True))
    return client.structured(kind="review_merge", schema=MergeResult,
                             system=merge_system(), user=user)


def free_id(taken):
    """The first X<n> not in `taken`: the id of a cold-review finding whose
    own id an editing finding already has."""
    return next(f"X{i}" for i in range(1, len(taken) + 2) if f"X{i}" not in taken)


def confirm_findings(st, doc, findings, workers=8, *, only=False, note=None):
    """EVERY finding, judged on its own (D-176: minor ones and those that
    propose no edit too, so nothing one reading raised goes unjudged): two
    judgments, a third when they differ on whether it is real OR on its
    severity, and then the middle of the three on the scale not real,
    minor, major, critical (`qc.graded`, D-207; before, a third only on a
    "real" split and the HARSHER severity on a tie, ruling Q14b, so one
    judge of three could make a major). A finding not
    confirmed is recorded, never edited, and dismissed from the issues
    file. Returns {finding id: record}; findings are changed in place
    (severity, or action and fallback set to record). `only`: change
    nothing in place (a cold review's findings, which carry no edit);
    `note`: {finding id: text added to its message} (a re-check's:
    `prompts.RECHECK_NOTE` and the items as they now stand)."""
    system = confirm_system(doc)
    rank = SEVERITY_RANK

    def judge(f):
        user = "THE FINDING:\n" + finding_lines([f], severity=False)
        if getattr(f, "action", None) is not None and f.action.type:
            user += f"\n\nThe reviewer proposes: {describe_action(f.action)}."
        if (note or {}).get(f.id):
            user += f"\n\n{note[f.id]}"

        def one(_i):
            return st.client.structured(kind="review_confirm", schema=ConfirmVerdict,
                                        system=system, user=user)

        def level(v):
            # not real 0, minor 1, major 2, critical 3; a judgment that
            # calls it real and names no severity keeps the finding's own
            if not v.real:
                return 0
            return 3 - rank.get(v.severity if v.severity in rank else f.severity, rank["major"])
        return qc_checks.graded(one, level)

    todo = list(findings)
    # a finding an earlier round rejected, on claims whose texts have not
    # changed since, stays rejected with no call (D-130)
    memory = not only and hasattr(st, "history")
    kept = {f.id: r for f in todo if (r := rejected.carried(st, f))} if memory else {}
    judged = [f for f in todo if f.id not in kept]
    failed = object()
    def tried(f):
        """A confirmation whose call fails is asked once more (D-179): a
        finding with no verdict would be left not judged."""
        for _attempt in (1, 2):
            got = st.d.try_(f"confirm {f.id}", lambda: judge(f), failed)
            if got is not failed:
                return got
        return failed
    with ThreadPool(max_workers=max(1, min(8, workers))) as ex:
        res = list(ex.map(tried, judged))
    out = {}
    for f in todo:
        if f.id in kept:
            out[f.id] = {"real": False, "severity_before": f.severity, "severity": None,
                         "verdicts": [], "carried_from": kept[f.id],
                         "action_before": f.action.model_dump()}
            f.action = ReviewAction(type="record", rationale=(
                f"not confirmed: rejected in round {kept[f.id]}, and nothing it reads "
                "has changed since"))
            f.fallback = ReviewAction()
    by_level = {3 - r: s for s, r in rank.items()}
    for f, vs in zip(judged, res, strict=True):
        lvl, vs = (0, []) if vs is failed else vs
        real, sev = lvl > 0, by_level.get(lvl)
        out[f.id] = {"real": real, "severity_before": f.severity, "severity": sev,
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
    if memory:
        rejected.remember(st, todo, out)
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
    if c and c.get("carried_from"):
        bits.append(f"NOT confirmed (rejected in round {c['carried_from']}; nothing it "
                    "reads has changed since)")
    elif c:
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
        if severity_rank(c.severity) >= severity_rank(e.severity):
            continue
        out[e.id] = {"cold_id": c.id, "cold": c.severity, "editing": e.severity,
                     "action_before": e.action.model_dump(),
                     "fallback_before": e.fallback.model_dump()}
        e.severity = c.severity
        if not (e.action.type and e.action.type != "record") and link.action.type:
            e.action, e.fallback = link.action, link.fallback
    return out


def settle_disputes(result, rec):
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
    confirmation, which decides (D-50). Returns (ReviewResult with the merged findings, the
    hybrid record) or (None, record) when the editing review failed."""
    d = st.d
    earlier = earlier_rounds_text(st.history)
    reused = cold is not None
    with ThreadPool(max_workers=2) as ex:
        f_edit = ex.submit(lambda: d.try_("whole-graph review", lambda: run_review(
            st.client, doc, plist, leg, earlier)))
        f_cold = None if reused else ex.submit(
            lambda: cold_readings(st, strip_for_cold(doc)))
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
                    f = f.model_copy(update={"id": free_id(taken)})
                added.append(f)
                taken.add(f.id)
            rec["merge"] = merged.model_dump()
            st.say(f"review merge: {len(merged.duplicates)} duplicate(s), "
                   f"{len(added)} added from the cold review")
            rec["severity_disputes"] = _escalate(editing, cold, merged)
    result = editing.model_copy(update={"findings": [*editing.findings, *added]})
    # the confirmation reads the case as the cold one does: without the
    # pipeline's notes (`metadata.unresolved`), so one rule reads one case
    # (G9 REV-26)
    rec["confirmation"] = confirm_findings(st, strip_for_cold(doc), result.findings,
                                           workers=d.workers)
    settle_disputes(result, rec)
    conf = rec["confirmation"]
    moved = sum(1 for c in conf.values() if c["real"] and c["severity"] != c["severity_before"])
    st.say(f"review confirmation: {sum(c['real'] for c in conf.values())} of {len(conf)} "
           f"confirmed, {moved} with a changed severity")
    return result, rec


def _issue_lines(x):
    """One stage-2 issue as the grader reads it: its kind, summary, items
    and details, the way the issues file states them."""
    title = (issues_file.KINDS.get(x["kind"]) or (x["kind"].replace("_", " "),))[0]
    lines = [f"{title}: {x.get('summary') or ''}"]
    lines += [f"- {i['id']}: \"{i.get('text', '')}\"" for i in x.get("items") or []]
    lines += [f"{d['label']}: {d['text']}" for d in x.get("details") or []
              if d.get("label") and d.get("text")]
    return "\n".join(lines)


def grade_issues(d, doc, todo, log, workers=8):
    """The severity of each stage-2 issue in `todo` the reviewer gave none
    (D-143): one grading call each, by A5, set in place. An issue whose call
    fails keeps no severity, and the log says so."""
    system = grade_system(doc)

    def one(x):
        return d.try_(f"grade {x['kind']}", lambda: d.client.structured(
            kind="review_grade", schema=SeverityGrade, system=system,
            user="THE FINDING:\n" + _issue_lines(x)))
    with ThreadPool(max_workers=max(1, min(8, workers))) as ex:
        res = list(ex.map(one, todo))
    for x, g in zip(todo, res):
        if g is not None:
            x["severity"] = g.severity
            x.setdefault("review", {})["graded"] = g.severity
    n = sum(g is not None for g in res)
    log(f"review: graded {n} of {len(todo)} stage-2 issue(s) the reviewer gave no severity")
