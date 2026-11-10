"""Step 3, the permission check: a cheap guard that an edit is for a real
defect (and a flip for a clear mismatch). What it expects to go wrong with
the edit, that it will not fix the defect or will create another, no longer
refuses it (D-187): the writer is warned, and the edit gate judges the
result."""

from .. import qc as qc_checks
from ..schemas import (
    PermissionVerdict,
)
from ..util import ThreadPool
from .actions import action_of
from .legality import action_kind


def describe_action(a):
    """What the permission check is told an edit does (the registry's
    `describe`)."""
    rec = action_of(a)
    return rec.describe(a) if rec else a.type


def refusal_grounds(v, known, flip):
    """Why one permission verdict refuses its edit, in plain words; empty
    when it grants it. `known`: the defect was confirmed before the check;
    `flip`: the edit flips a sign. A verdict's doubts about the edit itself
    are `warnings`, never grounds (D-187)."""
    out = []
    if not (v.defect_real or known):
        out.append("the defect is not real")
    if flip and not v.sign_mismatch_clear:
        out.append("the sign mismatch is not clear")
    return out


def warnings(v):
    """What one verdict expects to go wrong with an edit, in plain words:
    it may not fix the defect, or may create another problem. The edit is
    made all the same (D-187): its writer is told, and the edit gate judges
    the text it wrote (`gate.judge`)."""
    out = []
    if not v.edit_fixes_it:
        out.append("it may not fix the problem")
    if v.creates_problem:
        out.append("it may create a new problem")
    return out


def _warn(p, verdicts, known, flip):
    """A granted edit's warnings, set on it: the lines its writer reads
    (`Planned.warnings`), the problem a judge fears it creates
    (`Planned.feared`: the gate puts it to the confirmers as a finding), and
    a judge's suggested change, which REPLACES the rationale (as an
    amendment does, with no second asking: the result is judged)."""
    soft = [v for v in verdicts if warnings(v) and not refusal_grounds(v, known, flip)]
    p.warnings = list(dict.fromkeys(
        f"{'; '.join(warnings(v))}" + (f": {' '.join(v.reason.split())}" if v.reason else "")
        for v in soft))
    p.feared = next((" ".join(v.reason.split()) or "the edit creates a new problem"
                     for v in soft if v.creates_problem), "")
    change = next((v.amendment.strip() for v in soft if v.amendment.strip()), "")
    if change and not p.amended:
        p.action = p.action.model_copy(update={"rationale": change})
        p.amended = True


def refusal_reason(verdicts, known, flip, limit=400):
    """A refused edit's reason: the refusing verdicts' grounds first, then
    one judge's own reason, cut from the front when long, since a judge
    states the defect first and the refusal last (the G4 rows that read
    like approvals)."""
    refusing = [v for v in verdicts if refusal_grounds(v, known, flip)]
    grounds = list(dict.fromkeys(g for v in refusing for g in refusal_grounds(v, known, flip)))
    why = next((v.reason for v in refusing if v.reason), "")
    if len(why) > limit:
        tail = why[-limit:]
        cut = tail.find(". ")
        why = "… " + (tail[cut + 2:] if 0 <= cut < limit // 3 else tail)
    return f"permission refused ({'; '.join(grounds)})" + (f": {why}" if why else "")


def _verdict_key(p):
    a = p.action
    return (f"{p.finding.id}|{a.type}|{','.join(a.items)}|{a.to_band}|{a.direction}"
            + ("|amended" if p.amended else ""))


def permission(st, system, units, progress=None):
    """Ask the permission check of every unit's edits, in parallel: two
    judgments, a third on a split (`qc.balanced`). An edit the majority
    refuses (the defect is not real; a flip's mismatch is not clear) is
    recorded, never staged — except that a refusal naming a
    change that would make the edit acceptable (`amendment`) has the edit
    asked once more with that change AS its rationale (D-127). With
    `progress`, each verdict is saved as it arrives and a saved one is
    reused."""
    jobs = [p for u in units for p in u
            if action_kind(p.action) in ("number", "edge_text", "restricted", "structure")]
    _judge(st, system, jobs, progress)
    again = [p for p in jobs if p.status == "refused" and p.amendment and not p.amended]
    for p in again:
        # the amendment REPLACES the rationale: appended, the judges read
        # both wordings and refused 10 of 23 again, citing the old one
        p.action = p.action.model_copy(update={"rationale": p.amendment})
        p.amended, p.status, p.reason = True, "pending", ""
    _judge(st, system, again, progress)
    return [[p for p in u if p.status == "pending"] for u in units]


def _judge(st, system, jobs, progress):
    """The permission verdicts on `jobs`, recorded on each planned edit."""
    d = st.d
    saved = (progress.data.get("permission") or {}) if progress else {}
    confirmed = {i for i, c in ((st.hybrid or {}).get("confirmation") or {}).items()
                 if c.get("real")}

    def ask_saving(p):
        k = _verdict_key(p)
        if k in saved:
            conf, verdicts = saved[k]
            return (set(conf), set(), [PermissionVerdict.model_validate(v) for v in verdicts])
        r = ask(p)
        if progress:
            progress.put_verdict(k, [sorted(r[0]), [v.model_dump() for v in r[2]]])
        return r

    def ask(p):
        f, a = p.finding, p.action
        flip = a.type in ("flip_sign", "flip_report")
        # a defect the hybrid review confirmed is not judged again: the
        # check judges the edit (does it fix it, does it make a problem)
        known = f.id in confirmed
        user = (f"FINDING ({f.severity}, {f.category}) on {', '.join(f.items)}:\n"
                f"  quoted: {f.quote}\n  why it misleads: {f.why_it_misleads}\n\n"
                f"PROPOSED EDIT: {describe_action(a)}.\n  rationale: {a.rationale}"
                + ("\n\nThis defect was CONFIRMED by independent judgments: answer "
                   "defect_real true and judge the edit." if known else "")
                + ("\n\nThis is a FLIP: answer sign_mismatch_clear carefully." if flip else ""))

        def judge(i):
            return st.client.structured(kind="review_permission",
                                        schema=PermissionVerdict,
                                        system=system, user=user)

        def refuses(v):
            return bool(refusal_grounds(v, known, flip))
        # two judgments always, a third on a split, as confirmation (Q14a)
        refused, verdicts = qc_checks.balanced(judge, refuses)
        return ({"refuse"} if refused else set()), set(), verdicts
    failed = object()
    with ThreadPool(max_workers=max(1, min(8, d.workers))) as ex:
        res = list(ex.map(lambda p: d.try_(f"permission {p.finding.id}",
                                           lambda: ask_saving(p), failed), jobs))
    for p, r in zip(jobs, res, strict=True):
        if r is failed:
            # no verdict is no permission # D-68
            p.permission = []
            p.status = "refused"
            p.reason = "permission check failed: no verdict, so no edit"
            continue
        conf, _unconf, verdicts = r
        p.permission = [v.model_dump() for v in verdicts]
        if "refuse" in conf:
            known, flip = p.finding.id in confirmed, p.action.type in ("flip_sign", "flip_report")
            p.status = "refused"
            p.reason = refusal_reason(verdicts, known, flip)
            p.amendment = next((v.amendment.strip() for v in verdicts
                                if refusal_grounds(v, known, flip) and v.amendment.strip()), "")
        else:
            _warn(p, verdicts, p.finding.id in confirmed,
                  p.action.type in ("flip_sign", "flip_report"))
