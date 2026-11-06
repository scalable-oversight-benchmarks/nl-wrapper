"""Step 3, the permission check: a cheap guard that an edit fixes a real
defect without creating another."""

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


def _verdict_key(p):
    a = p.action
    return f"{p.finding.id}|{a.type}|{','.join(a.items)}|{a.to_band}|{a.direction}"


def permission(st, system, units, progress=None):
    """Ask the permission check of every unit's edits, in parallel: two
    judgments, a third on a split (`qc.balanced`). An edit the majority
    refuses is recorded, never staged. With
    `progress`, each verdict is saved as it arrives and a saved one is
    reused."""
    d = st.d
    saved = (progress.data.get("permission") or {}) if progress else {}

    def ask_saving(p):
        k = _verdict_key(p)
        if k in saved:
            conf, verdicts = saved[k]
            return (set(conf), set(), [PermissionVerdict.model_validate(v) for v in verdicts])
        r = ask(p)
        if progress:
            progress.put_verdict(k, [sorted(r[0]), [v.model_dump() for v in r[2]]])
        return r

    confirmed = {i for i, c in ((st.hybrid or {}).get("confirmation") or {}).items()
                 if c.get("real")}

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
            return not ((v.defect_real or known) and v.edit_fixes_it
                        and not v.creates_problem and (v.sign_mismatch_clear or not flip))
        # two judgments always, a third on a split, as confirmation (Q14a)
        refused, verdicts = qc_checks.balanced(judge, refuses)
        return ({"refuse"} if refused else set()), set(), verdicts
    jobs = [p for u in units for p in u
            if action_kind(p.action) in ("number", "edge_text", "restricted", "structure")]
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
            p.status = "refused"
            p.reason = "permission refused: " + "; ".join(
                v.reason for v in verdicts if v.reason)[:400]
    return [[p for p in u if p.status == "pending"] for u in units]
