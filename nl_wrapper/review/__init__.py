"""Stage 3: the whole-graph review (graph-review spec, draft 10).

After the decoration pipeline has finished, one model reads the WHOLE
decorated graph against the rubric (nl_wrapper/graph-review-rubric.md) with the
pipeline's own unresolved findings, and picks one edit per finding from a
fixed catalogue. Code pre-screens the plan (legality, merging,
contradictions, limits by priority), asks a permission check per edit,
stages each edit on a working copy, writes the texts it needs, and commits
it only when everything it needs succeeded. Then, in parallel and
independently, every pipeline check runs once over the whole new graph
(the sweep) and a COLD REVIEW (rubric Part A alone, no pipeline findings)
reads the new graph. That is one round; the review runs again on its own
output (`review_rounds`). The review of the whole structure is the last
round's: its reviewed graph and every finding still standing.

Two principles govern every edit (D-49): INTERNAL CONSISTENCY of
the invented world, and NUMBERS FIRST — fit the number to the text; text is
changed only when no number edit resolves the finding.

Entry point: `review_folder`, over a finished run folder (rebuilt from
its checkpoint; the runner's stage 3, `run.end = "stage3.end"`). It runs
`review_rounds`; one round is `review_decoration`.

The modules, in import order: `catalogue` (actions, limits, the rubric),
`bands`, `state` (`ReviewState`, `History`, `Planned`), `ledger`,
`legality`, `prompts`, `sweep`, `permission`, `hybrid` (step 1), `plan`
(step 2, the pre-screen), `stage` (steps 4-6), `recheck`, `writers`,
`claims`, `gate` (the edit gate), `commit` (`execute_unit`), `report`,
`progress`, `rounds`. This
package's names are its modules' public names, imported here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import contracts, review_issues
from .. import layout as L
from ..checkpoint import rebuild_decoration
from .bands import (  # noqa: F401  (the package's API)
    band_factor,
    band_index,
    current_band,
    item_rng,
    link_band,
    report_band,
    weight_for_factor,
)
from .catalogue import (  # noqa: F401  (the package's API)
    ALL_ACTIONS,
    BAND_NAMES,
    DEAD_END_CAP,
    EDGE_TEXT_ACTIONS,
    K_SHIFT,
    K_SHIFT_REPORT,
    K_SHIFT_TOTAL,
    LIMITS,
    MINOR_MAX_BITS,
    MODEL_MAX_TOTAL_BITS,
    NUMBER_ACTIONS,
    RECORD_ONLY_CATEGORIES,
    RECORD_ONLY_CHECKS,
    RESTRICTED_ACTIONS,
    REWRITE_CAP,
    ROUNDS,
    RUBRIC_PATH,
    SCREENS,
    SEVERITY_RANK,
    SIZE_CAP,
    STRUCTURE_ACTIONS,
    STRUCTURE_EXECUTED,
    STRUCTURE_SIZE,
    W_CLAIM_SIDE,
    W_EDGE,
    W_NUMBER,
    rubric,
)
from .claims import (  # noqa: F401  (the package's API)
    CLAIM_RULES,
    check_claim_edit,
    check_gates_at,
    check_replaced_gate,
    check_strength_after_rewrite,
    claim_cascade,
    new_words,
    rewrite_claim_text,
    rewrite_definition,
)
from .commit import (  # noqa: F401  (the package's API)
    execute_unit,
)
from .gate import borrowed_words, report_questions  # noqa: F401  (the package's API)
from .hybrid import (  # noqa: F401  (the package's API)
    COLD_KIND,
    COLD_KIND_LAST,
    COLD_READINGS,
    cold_readings,
    confirm_findings,
    confirmation_note,
    earlier_rounds_text,
    hybrid_step1,
    run_cold_review,
    run_merge,
    run_review,
)
from .ledger import (  # noqa: F401  (the package's API)
    counts_text,
    findings_list,
    findings_list_text,
    item_label,
    severity_counts,
    split_md,
)
from .legality import (  # noqa: F401  (the package's API)
    action_direction,
    action_kind,
    action_size,
    check_action,
    check_proposal,
    edit_sig,
    legality,
    legality_text,
    move_sign,
    record_round_moves,
    touch_keys,
)
from .permission import (  # noqa: F401  (the package's API)
    describe_action,
    permission,
)
from .plan import (  # noqa: F401  (the package's API)
    MINOR_NUMBER,
    MINOR_RESTRICTED,
    alternative_units,
    gate_rewrite_for,
    prescreen,
    refill,
    split_failed,
)
from .progress import (  # noqa: F401  (the package's API)
    ST_SAVED,
    Progress,
    plan_from_review,
    restore_decoration,
    restore_saved,
)
from .prompts import (  # noqa: F401  (the package's API)
    CLAIM_EDIT_SYSTEM,
    COLD_UNION_SYSTEM,
    CONFIRM_TASK,
    EDIT_SYSTEM,
    GATE_FEARED_NOTE,
    GATE_NOTE,
    GATE_REPORT_NOTE,
    GRADE_TASK,
    MERGE_TASK,
    PERMISSION_TASK,
    cold_message,
    cold_system,
    confirm_system,
    grade_system,
    merge_system,
    permission_system,
    review_message,
    review_system,
)
from .recheck import (  # noqa: F401  (the package's API)
    recheck_item,
    run_recheck,
)
from .report import (  # noqa: F401  (the package's API)
    REVIEWED_FILE,
    ROUND_SUMMARY_FILES,
    SUMMARY_FILES,
    annotate_document,
    output_files,
    render_md,
    render_summary_md,
    review_summary,
    round_report,
    round_row,
    rounds_table_md,
    sum_usage,
)
from .rounds import (  # noqa: F401  (the package's API)
    best_round,
    confirm_last_cold,
    gate_verdicts,
    label_edits,
    open_counts,
    recheck_shipped,
    review_decoration,
    review_rounds,
    settled,
)
from .stage import (  # noqa: F401  (the package's API)
    apply_structure,
    build_notes,
    model_impact,
    note_for,
    refresh_numbers,
    restore,
    stage_numbers,
    stage_structure,
    unit_feedback,
    write_once,
)
from .state import (  # noqa: F401  (the package's API)
    History,
    Planned,
    ReviewState,
    UnitFailed,
    gate_cluster,
    gate_key,
    hyp_of,
    links_at,
    whole_of,
)
from .sweep import (  # noqa: F401  (the package's API)
    SWEEP_FULL_CHECKS,
    document_text,
    strip_for_cold,
    sweep,
    sweep_judge_failures,
)
from .writers import (  # noqa: F401  (the package's API)
    BARE_CURRENT,
    BARE_STRENGTH,
    SMALLEST,
    fit_report_to_claim,
    fix_gate_direction,
    fix_relation_direction,
    fix_relation_strength,
    off_band_words,
    regen_credence,
    regen_gate,
    regen_observation,
    regen_parts,
    regen_relations,
    report_passes_observation,
    report_reads_at_its_number,
    rewrite_effect,
)


def write_outputs(out, res, *, title=None, log=print):
    """The review's files into `out` (`output_files`, its QC report and its
    pictures); `log` reports what could not be drawn."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in output_files(res["document"], res["review"], res["qc_report"],
                                   res.get("markdown")).items():
        (out / name).write_text(text)
    qc = contracts.stamped(res["qc_report"], contracts.QC_REPORT_FORMAT,
                           contracts.QC_REPORT_VERSION)
    (out / L.QC_REPORT_FILE).write_text(json.dumps(qc, indent=2))
    from .. import viewer
    viewer.write_pictures(out, res["document"], viewer=L.VIEWER_FILE,
                             title=title or out.name, log=log)
    review_issues.write_final_pictures(out, title=title or out.name, log=log)


def review_folder(folder, client, *, out=None, seed=0, report_only=False,
                  workers=8, log=print, resume=False, plan_from=None, rounds=ROUNDS):
    """Review a finished run folder into `out`, in at most `rounds` rounds
    (`review_rounds`; each round's record in out/round-k/). `resume`
    continues from the saved progress in `out`; `plan_from` (a review.json
    of an earlier review of this run) supplies round 1's step-1 result
    instead of a review call."""
    out = Path(out or Path(folder) / L.REVIEW_DIR)
    out.mkdir(parents=True, exist_ok=True)
    d, doc, qc = rebuild_decoration(folder, client, workers=workers, log=log,
                                    scratch=out)
    plan = plan_from_review(plan_from) if plan_from else None
    # the saved progress belongs to the case, not to the pipeline's notes on
    # it: a re-judged residual's note must not orphan finished rounds
    key = hashlib.sha256("\n".join([
        strip_for_cold(doc), str(seed), str(report_only),
        json.dumps(plan["result"], sort_keys=True) if plan else ""]).encode()).hexdigest()[:16]
    if report_only:
        progress = Progress(out, key, resume=resume, log=log)
        res = review_decoration(d, doc, qc, seed=seed, report_only=True, log=log,
                                progress=progress, plan_from=plan)
    else:
        res = review_rounds(d, doc, qc, rounds=rounds, out=out, resume=resume, key=key,
                            log=log, plan_from=plan, seed=seed)
    write_outputs(out, res, title=Path(folder).name, log=log)
    return res
