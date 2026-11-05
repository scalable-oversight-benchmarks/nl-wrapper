"""Stage 2's QC report: its structure (`structure_qc_report`: the final
section, each phase's record, the first judgments' counts)."""

from .table import GATES, QC_DET, QC_GATES, QC_META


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


def structure_qc_report(report, pass1_records=False):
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
        `remaining`) — for writer and prompt experiments (2026-11-02: the
        records were half the report and describe drafts nobody receives);
      - `claims` / `texts` — each phase's passes (findings per check, the
        round's edit plan, what was repaired, reverted and changed), its
        residuals, and its plan at the end (findings deferred and never
        attempted, how the changed claims were changed);
      - run metadata top-level."""
    final = {}
    for k in QC_DET:
        e = report.get(k)
        final[k] = list(e.get("remaining", [])) if isinstance(e, dict) else []
    for g in GATES:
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
                       + sum(len(final[g]["remaining"]) for g in QC_GATES)
                       + sum(len(v) for v in (final.get("unwritten") or {}).values()))
    out = {"final": final,
           "pass-1": {k: (report[k] if pass1_records else pass1_counts(report[k]))
                      for k in (*QC_DET, *QC_GATES) if isinstance(report.get(k), dict)}}
    for ph, rec in (report.get("phases") or {}).items():
        out[ph] = rec
    for k in QC_META:
        if k in report:
            out[k] = report[k]
    return out
