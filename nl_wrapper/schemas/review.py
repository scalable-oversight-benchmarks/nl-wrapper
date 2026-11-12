"""Stage 3's answer schemas: the whole-graph review."""
from typing import List

from pydantic import BaseModel

from .common import Severity, _choice


# ── the whole-graph review (graph-review spec) ───────────────────────────
class ReviewAction(BaseModel):
    """One edit of Part B, or "record". `items` are ids in the action's own
    order (the OUTPUT block lists them). An empty `type` means no action."""
    # the catalogue: nl_wrapper/graph-review-rubric.md Part B, review.catalogue
    type: str = ""
    items: List[str] = []
    to_band: str = ""       # shift_weight / shift_report / add_edge: the
    #                         target scale word (faint … overwhelming)
    # add_edge: "promoting", "raises", "+" … read the same way; any other
    # word is no direction (the edit is then refused, never the review)
    direction: _choice("promotes", "inhibits", "", other="", prefixes={
        "promotes": ("promot", "rais", "increas", "+"),
        "inhibits": ("inhibit", "lower", "decreas", "-")}) = ""
    shared_fact: str = ""   # align_links: the one fact both link accounts
    #                         take as given (a sentence about the case's world)
    also_resolves: List[str] = []   # structure proposals: other finding ids
    rationale: str = ""


class ReviewFinding(BaseModel):
    id: str
    severity: Severity
    category: str = "other"
    items: List[str] = []   # claim ids and "x->y" links
    quote: str = ""
    why_it_misleads: str = ""
    # one plain sentence for an outsider (the issues file, 2026-11-04)
    summary: str = ""
    action: ReviewAction = ReviewAction()
    # used when `action` is refused or fails when carried out; a legal
    # add_edge / delete_node runs before a claim rewrite (Q37, D-68)
    fallback: ReviewAction = ReviewAction()
    # further rewrites of this finding, one for each OTHER text it names
    # that carries the fault itself; carried out in the action's unit and
    # judged with it (text and report rewrites only, D-211)
    also: List[ReviewAction] = []


class FindingStance(BaseModel):
    ref: str                # "P3"
    stance: _choice("endorse", "dismiss")
    # by A5; for a dismissed entry, the severity it would have as a defect
    # (D-143). Optional: a stance without one is graded at the end
    severity: _choice("critical", "major", "minor", "") = ""
    reason: str = ""


class SeverityGrade(BaseModel):
    """The severity of one stage-2 issue the reviewer gave none (D-143)."""
    severity: _choice("critical", "major", "minor")
    reason: str = ""


class ReviewResult(BaseModel):
    """The editing review: verdict, map, stances and findings with edits."""
    verdict: _choice("ready", "not_ready")
    case_map_notes: str = ""
    findings_list: List[FindingStance] = []
    findings: List[ReviewFinding] = []


class ColdReviewFinding(BaseModel):
    id: str
    severity: Severity
    category: str = "other"
    items: List[str] = []
    quote: str = ""
    why_it_misleads: str = ""
    summary: str = ""       # one plain sentence for an outsider


class MergeLink(BaseModel):
    cold_id: str            # the cold review's finding
    same_as: str            # the editing review's finding it duplicates
    # when the cold review rated the defect MORE severe than the editing
    # review: the edit at the cold review's severity (the confirmation
    # judges then decide the severity; 2026-11-02)
    action: ReviewAction = ReviewAction()
    fallback: ReviewAction = ReviewAction()


class MergeResult(BaseModel):
    """The cold review's findings: each either a duplicate of an editing
    review's finding or added with an action of its own (ids X1, X2, …)."""
    # the hybrid review's merge (2026-11-02, D-50)
    duplicates: List[MergeLink] = []
    added: List[ReviewFinding] = []


class ColdRepeat(BaseModel):
    second_id: str          # a finding of the second reading
    same_as: str            # the first reading's finding it repeats


class ColdUnion(BaseModel):
    """The second reading's findings that repeat one of the first's."""
    # two cold reviews of one case, joined (D-196); `repeats` is REQUIRED
    # (empty when nothing repeats): no answer is never "all new"
    repeats: List[ColdRepeat]


class ConfirmVerdict(BaseModel):
    """One judgment on one finding: is it real, and how severe."""
    # `real` is REQUIRED: a missing answer must never read as a confirmed
    # defect (the hybrid review's confirmation, D-50)
    real: bool
    severity: _choice("critical", "major", "minor", "") = ""   # when real
    reason: str = ""


class ColdReviewResult(BaseModel):
    """A review that judges the case and proposes no edits."""
    # rubric Part A, no pipeline findings: beside the editing review, and
    # after each round's edits (D-50)
    verdict: _choice("ready", "not_ready")
    case_map_notes: str = ""
    findings: List[ColdReviewFinding] = []


class PermissionVerdict(BaseModel):
    """The permission check on one proposed edit."""
    # every field REQUIRED: a missing answer must never read as permission
    defect_real: bool
    edit_fixes_it: bool
    creates_problem: bool
    sign_mismatch_clear: bool          # flips only; answer true otherwise
    amendment: str = ""                # a refusal: the change that would make the
    #                                    edit acceptable, if one would (D-127)
    reason: str = ""


class ClaimEditCheck(BaseModel):
    """One claim edit that brought in new words: what kind of edit it is."""
    # `kind` REQUIRED: a missing answer must never read as a harmless edit
    # (D-65)
    kind: _choice("subtractive", "substitutive", "additive")
    new_content: str = ""              # additive: what the new words add
    reason: str = ""


class StanceList(BaseModel):
    """Stances on the automated findings listed."""
    findings_list: List[FindingStance] = []


class EditedClauses(BaseModel):
    """A minimal rewrite of one text's clauses (direction fixes, effect
    clauses). Unused fields stay empty."""
    if_true: str = ""
    if_false: str = ""
    observation: str = ""
    effect: str = ""
