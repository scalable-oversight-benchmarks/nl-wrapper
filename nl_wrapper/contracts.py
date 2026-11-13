"""The run's files as types (cleanup E25): what `qc_report.json`,
`review.json` and `summary.json` hold, and the shape of a check's finding.
The checkpoint's is `checkpoint.CheckpointData`; the outsider issues file's
is `issues` (its own `format` / `version`).

These are TypedDicts: they write the contract down where a reader can find
it, and a type checker can hold code to it; nothing is validated at run
time but the `format` / `version` stamp (`stamped`, `check_stamp`).
"""
from typing import Dict, List, TypedDict

from .checkpoint import CheckpointData, PhaseRounds  # noqa: F401  (the contract's home)

#: the stamps on the two JSON reports, as the issues file has its own
QC_REPORT_FORMAT, QC_REPORT_VERSION = "nl-wrapper/qc-report", 1
REVIEW_FORMAT, REVIEW_VERSION = "nl-wrapper/review", 1


class Finding(TypedDict, total=False):
    """One finding of a check (a zero-call screen's or a judged check's), as
    it stands in a report. Which item fields it has is the check's own
    (`catalogue` / `stage2.table`: a claim `node`, a link `source` and
    `target`, a gate text's `gate`, a definition's `whole`, …)."""
    check: str                # the check's report key ("edge_gate", "duplicate")
    kind: str                 # what is wrong; "gate_error": a judge call failed
    note: str                 # one line; an advisory one opens with
    #                           qc.ADVISORY_NOTE
    confirmed: bool           # two judgments (or the majority of three) raised it
    advisory: bool            # reported, never repaired
    final_pass: bool          # raised by the last judgment: no repair was left
    carried_over: bool        # stage 3's sweep kept the pipeline's verdict
    tally: str                # "k of n judgments"
    node: str
    source: str
    target: str
    gate: str
    whole: str


class CheckFinal(TypedDict):
    """One judged check's entry in `qc_report.final`."""
    remaining: List[Finding]      # findings left on the shipped text
    gate_errors: List[Finding]    # items whose last judge call failed
    advisory: List[Finding]       # unconfirmed or measure-only flags


class QcFinal(TypedDict, total=False):
    """`qc_report.final`: every check's findings on the shipped text. Besides
    these keys: one per check (`catalogue.ORDER`): a screen's list of
    findings, a judged check's `CheckFinal`."""
    issues: int               # findings that count against the text
    unwritten: Dict[str, list]    # {text family: items never written}
    judge_failures: Dict[str, list]   # {check: [{"item", "error"}]}
    coverage: dict            # each check's items and whether each was judged
    warnings: Dict[str, list]     # the screens' warnings on the shipped text
    final_pass: dict          # the last judgment's record (stage 2)
    sweep: dict               # stage 3's sweep: {check: rejudged/kept/carried}


class QcReport(TypedDict, total=False):
    """`qc_report.json` (stage 2's, and the review's own)."""
    format: str               # QC_REPORT_FORMAT
    version: int              # QC_REPORT_VERSION
    semantics: str            # the number semantics (calibration.SEMANTICS)
    final: QcFinal
    planning: dict            # stage 1's plan check
    claims: dict              # the claim phase: its rounds and repairs
    texts: dict               # the text phase
    qc_rounds: list
    usage: dict
    # the review's own report only
    final_report: dict        # the shipped round's report
    review: dict              # rounds, shipped_round, stopped, committed, usage
    judge_failures: Dict[str, list]


class ReviewRound(TypedDict, total=False):
    """One row of `review.json`'s `rounds` table (`report.round_row`)."""
    round: int
    findings: int             # critical/major findings of the round's review
    minor_findings: int
    confirmed: int
    not_confirmed: int
    committed: int            # edits committed
    cold_verdict: str         # "ready" / "not_ready", or "failed" (no answer)
    open_critical_major: int  # left in the cold read after the edits
    confirmed_open: int       # of those, confirmed real (two judgments, Q34)
    open: dict                # by the round's ledger: unresolved critical, major, and
                              # critical/major still unsettled (D-180); what picks the
                              # round that ships
    open_minor: int
    issues: int
    total_shift_bits: float   # the hypothesis's movement, every round together
    calls: int
    cost: float


class ReviewJson(TypedDict, total=False):
    """`review.json`: the whole review's record (the SHIPPED round's, D-174:
    the round with the fewest confirmed critical/major findings, with every
    round's table and the edits up to it)."""
    format: str               # REVIEW_FORMAT
    version: int              # REVIEW_VERSION
    step1: dict               # the editing review, its merge and confirmation
    cold_review: dict         # the cold read after the shipped round's edits
    sweep: QcReport           # the shipped round's sweep
    edits: list               # every committed edit up to the shipped round
    gate_checks: list         # the shipped round's edit-gate verdicts (D-184)
    rounds: List[ReviewRound]
    stopped: str              # why the review stopped
    shipped_round: int        # the round whose case ships (D-174)
    earlier_rounds: list      # the rounds before it, full records
    later_rounds: list        # the rounds after it, full records (not shipped)
    plan_entries: dict        # the plan entries the review replaced
    last_cold_confirmation: dict
    final_issues: dict        # the outsider issues file
    ledger: dict              # every finding's history (`review_ledger`, D-175)
    report: dict
    usage: dict


class Summary(TypedDict, total=False):
    """`summary.json`: one run, as the runner leaves it."""
    nl_wrapper_version: str   # the package version that ran it (CHANGELOG.md)
    graph: str
    start: str
    end: str
    status: str               # "ok" / "stopped" / "failed" / "running"
    stopped_at: str           # a stopped run's point
    error: str                # a failed run's "Type: message"
    issues: int               # stage 2's qc_report.final.issues
    unwritten: Dict[str, list]
    judge_failures: Dict[str, list]
    generation_errors: List[dict]   # stage 2's failed writes and repairs ({"stage", "error"})
    review: dict              # stage 3: folder, issues, judge_failures, rounds, verdict,
                              # cold_read_failed (rounds), error / skipped when it did not run
    calls: int
    cost_usd: float
    notional_usd: float
    written: List[str]
    wall_s: float
    internal_errors: List[dict]   # programming errors a real run recorded (errors)
    checks: Dict[str, dict]   # the end-of-run checks (`run_checks`): {name: {"ok", …}}


def stamped(report, fmt, version):
    """`report` with its `format` and `version` first (as written)."""
    return {"format": fmt, "version": version,
            **{k: v for k, v in report.items() if k not in ("format", "version")}}


def check_stamp(report, fmt, version, where):
    """Refuse a report of another format, or of a version newer than this
    code reads; one with no stamp (written before E25) is read as version
    1."""
    got_fmt, got_ver = report.get("format", fmt), report.get("version", 1)
    if got_fmt != fmt:
        raise ValueError(f"{where}: a {got_fmt!r} file, not {fmt!r}")
    if not isinstance(got_ver, int) or got_ver > version:
        raise ValueError(f"{where}: {fmt} version {got_ver!r}; this code reads up to "
                         f"{version}")
    return report
