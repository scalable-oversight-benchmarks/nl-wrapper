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

Two principles govern every edit (user rulings): INTERNAL CONSISTENCY of
the invented world, and NUMBERS FIRST — fit the number to the text; text is
changed only when no number edit resolves the finding.

Entry point: `review_folder`, over a finished run folder (rebuilt from
its checkpoint; the runner's stage 3, `run.end = "stage3.end"`). It runs
`review_rounds`; one round is `review_decoration`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .. import layout as L
from .. import review_issues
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
    _FUNCTION_WORDS,
    _PASSAGE_RULE,
    _REMOVE_RULE,
    _REPLACE_RULE,
    _WORD_RE,
    CLAIM_EDITS,
    CLAIM_RULES,
    _plan_anchor,
    check_claim_edit,
    check_gates_at,
    check_replaced_gate,
    check_strength_after_rewrite,
    claim_cascade,
    new_words,
    rewrite_claim_text,
    rewrite_definition,
    subtract_only,
)
from .commit import (  # noqa: F401  (the package's API)
    _plan_follows,
    _text_diff,
    _write_unit_texts,
    execute_unit,
)
from .hybrid import (  # noqa: F401  (the package's API)
    COLD_KIND,
    COLD_KIND_LAST,
    _escalate,
    _finding_lines,
    _needs_confirming,
    _settle_disputes,
    confirm_findings,
    confirmation_note,
    earlier_rounds_text,
    hybrid_step1,
    run_cold_review,
    run_merge,
    run_review,
)
from .ledger import (  # noqa: F401  (the package's API)
    _SCALE_WORDS,
    _SHARED_RE,
    _is_cm,
    _not_a_defect,
    _sev,
    _tidy_ledger,
    counts_text,
    findings_list,
    findings_list_text,
    item_label,
    severity_counts,
    split_md,
)
from .legality import (  # noqa: F401  (the package's API)
    _PRIMARY,
    _across_rounds,
    _band_targets,
    _check_static,
    _key_label,
    _need,
    _parts_joined,
    _primary_key,
    _primary_keys,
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
    _verdict_key,
    describe_action,
    permission,
)
from .plan import (  # noqa: F401  (the package's API)
    _as_definition_rewrite,
    _record_only,
    _shift_to_reading,
    _text_alternative,
    alternative_units,
    gate_rewrite_for,
    prescreen,
)
from .progress import (  # noqa: F401  (the package's API)
    ST_SAVED,
    Progress,
    _apply_plan_edits,
    plan_from_review,
    restore_decoration,
    restore_saved,
)
from .prompts import (  # noqa: F401  (the package's API)
    _OUTPUT_COLD,
    _OUTPUT_EDIT,
    CLAIM_EDIT_SYSTEM,
    CONFIRM_TASK,
    EDIT_SYSTEM,
    MERGE_TASK,
    PERMISSION_TASK,
    _compact,
    cold_message,
    cold_system,
    confirm_system,
    merge_system,
    permission_system,
    review_message,
    review_system,
)
from .recheck import (  # noqa: F401  (the package's API)
    _gate_by_name,
    recheck_item,
    run_recheck,
)
from .report import (  # noqa: F401  (the package's API)
    REVIEWED_FILE,
    ROUND_SUMMARY_FILES,
    SUMMARY_FILES,
    _items_of_unresolved,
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
    _complete_stances,
    _record_dead_ends,
    _report_only,
    _round_record,
    _settled,
    confirm_last_cold,
    review_decoration,
    review_rounds,
    stop_reason,
)
from .stage import (  # noqa: F401  (the package's API)
    _finding_keys,
    _gate_follows,
    _skeleton,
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
    SWEEP_FULL_GATES,
    document_text,
    strip_for_cold,
    sweep,
    sweep_judge_failures,
)
from .writers import (  # noqa: F401  (the package's API)
    _REASONING_RE,
    BARE_CURRENT,
    BARE_STRENGTH,
    _band_words,
    _edit_clauses,
    fit_report_to_claim,
    fix_gate_direction,
    fix_relation_direction,
    fix_relation_strength,
    regen_credence,
    regen_gate,
    regen_observation,
    regen_parts,
    regen_relations,
    report_reads_at_its_number,
    rewrite_effect,
)

# ── the catalogue and its limits (spec §6, §7) ─────────────────────────────


# ── bands and numbers ───────────────────────────────────────────────────────


# ── the state the review works on ───────────────────────────────────────────


# ── R0: the findings list and the legality index ────────────────────────────


# ── prompts ─────────────────────────────────────────────────────────────────


# ── step 1: the review call ─────────────────────────────────────────────────


# ── step 1, hybrid (user, 2026-11-02) ───────────────────────────────────────
# One full read finds about half the problems (Junction 9: four reads, ~23
# distinct issues, 11-13 each), and severity drifts between reads. So two
# reads run side by side — the editing review (with the pipeline's
# findings) and a cold review (rubric Part A only, no findings) — one call
# merges them, and every critical or major finding that proposes an edit
# is confirmed by separate judgments before any edit is planned.


# ── step 2: the pre-screen ──────────────────────────────────────────────────


# ── step 3: the permission check ────────────────────────────────────────────


# ── steps 4–6: stage, write, commit ─────────────────────────────────────────


# ── structure edits (2026-10-27): pf first, then the live decoration ───────


# ── step 7: the sweep and the cold review ───────────────────────────────────


# ── step 8: the report ──────────────────────────────────────────────────────


# ── entry points ────────────────────────────────────────────────────────────


def write_outputs(out, res, *, title=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in output_files(res["document"], res["review"], res["qc_report"],
                                   res.get("markdown")).items():
        (out / name).write_text(text)
    (out / L.QC_REPORT_FILE).write_text(json.dumps(res["qc_report"], indent=2, default=str))
    from .. import cg_viewer

    def log(m):
        print(m, flush=True)
    cg_viewer.write_pictures(out, res["document"], viewer=L.VIEWER_FILE,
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
    key = hashlib.sha256("\n".join([
        doc, str(seed), str(report_only),
        json.dumps(plan["result"], sort_keys=True) if plan else ""]).encode()).hexdigest()[:16]
    if report_only:
        progress = Progress(out, key, resume=resume, log=log)
        res = review_decoration(d, doc, qc, seed=seed, report_only=True, log=log,
                                progress=progress, plan_from=plan)
    else:
        res = review_rounds(d, doc, qc, rounds=rounds, out=out, resume=resume, key=key,
                            log=log, plan_from=plan, seed=seed)
    write_outputs(out, res, title=Path(folder).name)
    return res
