"""Stage 2's QC report: its structure (`structure_qc_report`: the final
section, each phase's record, the first judgments' counts)."""

from typing import TYPE_CHECKING

from .table import CHECK_BY_KEY, CHECK_ROWS, QC_CHECKS, QC_DET, QC_META, item_key, item_name

if TYPE_CHECKING:
    from ..contracts import QcReport


def pass1_counts(entry):
    """One check's `pass-1` entry as counts: items checked, failures on the
    first judgment and left at the end of its phase, and its first
    judgment's advisory flags, judge errors and warnings."""
    def n(k):
        v = entry.get(k)
        return len(v) if isinstance(v, (list, dict)) else (v or 0)
    out = {"checked": entry.get("checked", 0), "failed_first": n("failures"),
           "left_at_end": n("remaining")}
    if "gate_errors" in entry:
        out["advisory_first"] = n("advisory_pass1")
        out["gate_errors_first"] = n("gate_errors")
    if "warnings" in entry:
        out["warnings_first"] = n("warnings_pass1")
    return out


def structure_qc_report(report, pass1_records=False) -> "QcReport":
    """Reshape the flat decoration report into the persisted qc_report
    layout:

      - `final` — shipped-text state only: each zero-call check's live
        failures, each gate's residuals ({"remaining", "gate_errors",
        "advisory"}; a finding stage 2's final judgment raised carries
        `final_pass`), coverage, edges left without relation text, the
        zero-call checks' warnings on the shipped text (`warnings`: {check:
        [warnings]}), the judge calls that still failed (`judge_failures`:
        {check: [{"item", "error"}]}), the final judgment's counts
        (`final_pass`) and the issue count;
      - `pass-1` — every check's FIRST judgment against what its phase
        left: counts (`pass1_counts`: checked, failed_first, left_at_end,
        advisory_first, gate_errors_first, warnings_first) — the writers'
        first-draft quality, check by check. With `pass1_records` the full
        records instead (`failures`, `advisory`, `gate_errors`, `checked`,
        `remaining`) — for writer and prompt experiments (D-47);
      - `claims` / `texts` — each phase's passes (findings per check, the
        round's edit plan, what was repaired, reverted and changed), its
        residuals, and its plan at the end (findings deferred and never
        attempted, how the changed claims were changed);
      - run metadata top-level."""
    final = {}
    for k in QC_DET:
        e = report.get(k)
        final[k] = list(e.get("remaining", [])) if isinstance(e, dict) else []
    for g in CHECK_ROWS:
        e = report.get(g.report_key) or {}
        final[g.report_key] = {"remaining": e.get("remaining", []),
                               "gate_errors": e.get("final_gate_errors",
                                                    e.get("gate_errors", []))}
        final[g.report_key]["advisory"] = e.get("advisory", [])
    for k in ("coverage", "unreasoned_edges", "unwritten", "judge_failures", "final_pass"):
        if k in report:
            final[k] = report[k]
    # the zero-call checks' warnings on the SHIPPED text (their last
    # reading; reported, never repaired) — `pass-1` keeps only their count
    final["warnings"] = {k: list(report[k].get("warnings") or [])
                         for k in QC_DET
                         if isinstance(report.get(k), dict) and "warnings" in report[k]}
    final["issues"] = (sum(len(final[k]) for k in QC_DET)
                       + sum(len(final[g]["remaining"]) for g in QC_CHECKS)
                       + sum(len(v) for v in (final.get("unwritten") or {}).values()))
    out = {"final": final,
           "pass-1": {k: (report[k] if pass1_records else pass1_counts(report[k]))
                      for k in (*QC_DET, *QC_CHECKS) if isinstance(report.get(k), dict)}}
    for ph, rec in (report.get("phases") or {}).items():
        out[ph] = rec
    for k in QC_META:
        if k in report:
            out[k] = report[k]
    return out


# ── decorate's report half: what the run adds once its phases are done ────

def add_unwritten(d):
    """Edges left without an account and texts never written."""
    report = d.report
    report["unreasoned_edges"] = [f"{s}->{t}" for s, t in d.unreasoned()]
    report["unwritten"] = {
        k: [("->".join(x) if isinstance(x, tuple) else x) for x in v]
        for k, v in d.unwritten().items() if k != "reason"}
    if report["unwritten"]:
        d.lines.append("WARNING: texts never written: " + "; ".join(
            f"{k} {', '.join(v)}" for k, v in report["unwritten"].items()))


def add_final_judgment(d):
    """Judge calls that still failed in the final judgment (reported here,
    never as issues: D-37), and each check's coverage: after the final
    judgment every item was last judged on its final text, and anything
    else is a bug."""
    report = d.report
    failed = {g.report_key: (report.get(g.report_key) or {}).get(
                  "final_gate_errors",
                  (report.get(g.report_key) or {}).get("gate_errors")) or []
              for g in CHECK_ROWS}
    report["judge_failures"] = {
        rk: [{"item": item_name(CHECK_BY_KEY[rk].fkey(f)),
              "error": f.get("note") or f.get("error") or ""} for f in errs]
        for rk, errs in failed.items() if errs}
    if report["judge_failures"]:
        d.lines.append("WARNING: judge call(s) failed in the final judgment, "
                       "not judged: " + "; ".join(
                           f"{CHECK_BY_KEY[rk].title} "
                           + ", ".join(x["item"] for x in v)
                           for rk, v in report["judge_failures"].items()))
    report["coverage"] = {}
    for g in CHECK_ROWS:
        errored = {item_key(g.fkey(f)) for f in failed[g.report_key]}
        left = sorted(item_name(k) for k in d.stale(g, d.glossary) - errored)
        report["coverage"][g.report_key] = {"items": len(g.universe(d, d.glossary)),
                                            "unjudged_final": left}
    late = {rk: v["unjudged_final"] for rk, v in report["coverage"].items()
            if v["unjudged_final"]}
    if late:
        d.lines.append("WARNING (a bug): item(s) not judged on their final text "
                       "after the final judgment: " + "; ".join(
                           f"{CHECK_BY_KEY[rk].title} {', '.join(v)}"
                           for rk, v in late.items()))


def add_rounds_and_spend(d, qc_rounds, marks):
    """The rounds requested and run per phase, generation errors, and the
    spend of each part of the run (`marks`: the usage before the claims,
    after the claims, after generation, after the texts, after the final
    judgment)."""
    report, lines = d.report, d.lines
    claim_rounds, text_rounds = qc_rounds
    u0, u1, u2, u3, u4 = marks
    phases = report.get("phases", {})
    report["qc_rounds"] = {
        "requested": {"claims": claim_rounds, "texts": text_rounds},
        "run": {p: v["repair_rounds"] for p, v in phases.items()}}
    if d.gen_errors:
        report["generation_errors"] = d.gen_errors
    d_claims, d_gen, d_texts = d.delta(u0, u1), d.delta(u1, u2), d.delta(u2, u3)
    d_final = d.delta(u3, u4)
    report["usage"] = {"claims": d_claims, "generation": d_gen,
                       "texts": d_texts, "final": d_final,
                       "decoration_total": d.delta(u0, u4)}
    residual = {p: sum(len(v) for v in ph["residuals"].values())
                for p, ph in phases.items()}
    lines.append("residuals: " + ", ".join(f"{p} {n}" for p, n in residual.items()))
    lines.append(
        f"spend: claims ${d_claims['cost']:.4f} ({d_claims['calls']} calls), "
        f"generation ${d_gen['cost']:.4f} ({d_gen['calls']}), texts "
        f"${d_texts['cost']:.4f} ({d_texts['calls']}), final judgment "
        f"${d_final['cost']:.4f} ({d_final['calls']}) — decoration total "
        f"${d_claims['cost'] + d_gen['cost'] + d_texts['cost'] + d_final['cost']:.4f}")

