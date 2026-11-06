"""Step 3, the permission check: a cheap guard that an edit fixes a real
defect without creating another."""

from .. import qc as qc_checks
from ..schemas import (
    PermissionVerdict,
)
from ..util import ThreadPool
from .legality import action_direction, action_kind


def describe_action(a):
    t, it = a.type, list(a.items)
    base = {"shift_weight": lambda: (f"move the link {it[0]}->{it[1]} to {a.to_band} "
                                     "(same direction); its strength words are then "
                                     "rewritten to the new step, its account kept"),
            "align_links": lambda: (f"rewrite the accounts of {it[1]}->{it[0]} and "
                                    f"{it[2]}->{it[0]} together, both taking as given: "
                                    f"{a.shared_fact!r}; each keeps its mechanism and "
                                    "its strength"),
            "swap_weights": lambda: (f"exchange the strengths of {it[1]}->{it[0]} and "
                                     f"{it[2]}->{it[0]}; each link's strength words are "
                                     "then rewritten to its new strength, its account "
                                     "kept"),
            "shift_report": lambda: (f"move the report of {it[0]} to {a.to_band} "
                                     "(same direction); its observation stays, and its "
                                     "'Given this, …' sentence is rewritten for the new "
                                     "number, carrying strength only (any fact of its own "
                                     "dropped)"),
            "flip_sign": lambda: (f"reverse the direction of {it[0]}->{it[1]} at the same "
                                  "strength; its direction words follow"),
            "flip_report": lambda: (f"make the report of {it[0]} count the other way at "
                                    "the same strength"),
            "regen_relation": lambda: f"rewrite the account of {it[0]}->{it[1]}",
            "regen_gate_text": lambda: f"rewrite gate {it[0]}'s text about the link into {it[1]}",
            "regen_part_text": lambda: f"rewrite part {it[0]}'s text for the whole {it[1]}",
            "regen_report_effect": lambda: (f"rewrite the 'Given this, …' clause of "
                                            f"{it[0]}'s report"),
            "regen_credence": lambda: f"rewrite {it[0]}'s starting-credence text",
            "regen_observation": lambda: f"rewrite {it[0]}'s report (its observation)",
            "rewrite_claim": lambda: (f"rewrite claim {it[0]} (smallest change), then "
                                      "every text around it"),
            "replace_fact": lambda: (f"replace the fact at fault in claim {it[0]} (only the "
                                     "words the finding names) with a different fact that "
                                     "carries no tie to the other claims, then every text "
                                     "around it"),
            "rewrite_definition": lambda: (f"rewrite definition member {it[0]}, then "
                                           "check the whole structure"),
            "add_edge": lambda: (f"ADD the causal link {it[0]}->{it[1]} ({action_direction(a)}, "
                                 f"{a.to_band}) and write its account; every starting "
                                 "credence is kept"),
            "delete_node": lambda: (f"DELETE claim {it[0]} with its report and every link "
                                    "at it; every other starting credence is kept")}
    return base.get(t, lambda: t)()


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
    for p, r in zip(jobs, res):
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
