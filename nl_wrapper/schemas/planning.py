"""Stage 1's answer schemas: the plan, its audits and the topic."""
from typing import Dict, List

from pydantic import AliasChoices, BaseModel, Field
from pydantic.json_schema import SkipJsonSchema


# ── Stage 1: topic / world ────────────────────────────────────────────────
class SlotEntry(BaseModel):
    """One slot of the plan: the statement the claim for `node_id` will be
    written from, and what holds instead when it fails."""
    node_id: str
    entry: str              # one statement that can hold or fail, at most 30
                            # words (4-40 enforced, stage1.plan.ENTRY_WORDS)
    if_false: str = ""      # what holds instead when it fails, as short


class BranchHint(BaseModel):
    """One strand of the plan: one entry per slot."""
    branch_id: str          # the strand's label (its head node id)
    slots: List[SlotEntry] = []   # one planned entry per slot of the strand
    # the strand's TERRITORY (a theme every slot sat in) — retired
    # 2026-10-27: it pulled a strand's slots toward one object, and only
    # the entries are checked. Read from old topics, never asked.
    domain: SkipJsonSchema[str] = ""
    # pre-slot plans (checkpoints before 2026-10-27): an unkeyed ladder of
    # entries — read from old checkpoints, never asked of the model (every
    # schema field is REQUIRED in a structured answer)
    subtopics: SkipJsonSchema[List[str]] = []


class GateHint(BaseModel):
    """One GATE STRAND: the gated link it belongs to, and one entry per
    slot."""
    # Planned at stage 1 with every strand (2026-10-27): the plan must
    # cover every gate. Gate hints sit on `Topic.gate_strands`; their gate
    # clusters are strands for the cluster gate and the claim writer's
    # strand-mates.
    edge: str               # "source->target" exactly as given in the prompt
    slots: List[SlotEntry] = []   # planned at stage 1 (2026-10-27): one
                                  # entry per slot of the gate strand
    # the gate strand's territory — retired with BranchHint.domain
    gate_domain: SkipJsonSchema[str] = ""


class EntryEdit(BaseModel):
    """One passage edit of a slot's entry in a replan: `old`, copied
    verbatim from the current entry, is replaced by `new`; every other word
    stays. `if_false` (optional) replaces the slot's if_false when the edit
    changes what holds instead."""
    node_id: str
    old: str
    new: str
    if_false: str = ""


class BranchPlan(BaseModel):
    """The plan, written as a whole: one entry per slot of every strand
    and every gate strand."""
    branch_hints: List[BranchHint]
    gate_strands: List[GateHint] = []


class BranchReplan(BranchPlan):
    """A slot replan: new entries for the slots rewritten whole, and
    `edits` for the slots edited in place (a link's first attempt)."""
    edits: List[EntryEdit] = []


class CoupledPair(BaseModel):
    """One suspected cross-cluster dependence from the strand screen."""
    a: str                  # claim id from the first cluster
    b: str                  # claim id from the second cluster
    carrier: str            # the shared thing, named in one line


class StrandScreen(BaseModel):
    """The pairs of claims, one from each strand, that read as depending
    on each other, each with the shared thing that carries it."""
    coupled: List[CoupledPair]
    reasoning: str = ""


class SubtopicOverlap(BaseModel):
    """One flagged pair from the stage-1 strand-independence audit."""
    a: str                  # strand label (branch id, or "edge/side")
    b: str
    note: str               # the shared carrier, named concretely


class ArgumentativeEntry(BaseModel):
    """An entry of the plan that states a conclusion, a reading of the
    facts or an argument instead of subject matter."""
    strand: str             # the strand label exactly as given
    entry: str              # the entry's words, quoted
    note: str = ""          # one line


class PlanFlag(BaseModel):
    """A strand (`where` = its label) read as one object's successive
    states; a slot (`where` = its id) whose entry points at an unlinked
    slot (`other`); or a slot whose entry must change because a drawn link
    to `other` does not hold."""
    where: str
    other: str = ""
    note: str = ""
    # a broken link's kind, set in code: "" (the entries do not carry it),
    # "borrowed" (an entry takes the linked slot's fact for granted) or
    # "opposed" (two causes of one entry assume opposite things, D-165)
    kind: SkipJsonSchema[str] = ""


class SubtopicAudit(BaseModel):
    """The audit of the plan's shape: argumentative entries, one-object
    strands and cross-references."""
    # RETIRED: the one audit before it was split into ShapeAudit (the shape
    # phase) and EntryAudit (beside each slot check); test stubs still
    # answer with it, as it carries every field of both. `overlaps` (the
    # retired cross-strand question) is never asked of the model.
    overlaps: SkipJsonSchema[List[SubtopicOverlap]] = []
    argumentative: List[ArgumentativeEntry] = []
    one_object: List[PlanFlag] = []
    cross_refs: List[PlanFlag] = []
    broken_links: List[PlanFlag] = []
    borrowed: List[PlanFlag] = []
    opposed: List[PlanFlag] = []
    reasoning: str = ""


class ShapeAudit(BaseModel):
    """The audit of each strand as a whole: strands whose entries read one
    object."""
    # kind "subtopic_audit" (SHAPE_AUDIT_SYSTEM), the shape phase only;
    # the answer is REQUIRED (empty when every strand is sound) and comes
    # first, `reasoning` last: no answer is never a pass (G9 S1-24, J-09)
    one_object: List[PlanFlag]
    # never asked here (EntryAudit's): present so both audits read alike
    cross_refs: SkipJsonSchema[List[PlanFlag]] = []
    broken_links: SkipJsonSchema[List[PlanFlag]] = []
    borrowed: SkipJsonSchema[List[PlanFlag]] = []
    opposed: SkipJsonSchema[List[PlanFlag]] = []
    reasoning: str = ""


class EntryAudit(BaseModel):
    """The audit of each entry and each drawn link: cross-references, and
    links the entries do not carry."""
    # kind "subtopic_audit" (ENTRY_AUDIT_SYSTEM), beside every slot check;
    # argumentative entries are no longer asked (D-07). The answers are
    # REQUIRED (empty when every entry is clean) and come first,
    # `reasoning` last (G9 S1-24, J-09)
    cross_refs: List[PlanFlag]
    broken_links: List[PlanFlag]
    borrowed: List[PlanFlag]
    opposed: List[PlanFlag]        # two causes of one entry, opposite assumptions (D-165)
    # never asked here (ShapeAudit's): present so both audits read alike
    one_object: SkipJsonSchema[List[PlanFlag]] = []
    reasoning: str = ""


class Topic(BaseModel):
    hypothesis: str         # the contested proposition (the hypothesis node)
    world: str              # setting / who is debating / what's at stake
    tone: str
    branch_hints: List[BranchHint]
    # the gate strands, planned at stage 1: the planner's own field name
    # (`BranchPlan.gate_strands`), so a topic and a plan read alike; topics
    # saved before the cleanup (D0) call it `gate_hints`
    gate_strands: List[GateHint] = Field(
        default=[], validation_alias=AliasChoices("gate_strands", "gate_hints"))
    subtopic_overlaps: List[SubtopicOverlap] = []   # audit residuals after
                                                    # the last repair round
    subtopic_argumentative: List[ArgumentativeEntry] = []   # argumentative
                                                    # entries left after it
    # one record per audit of the strand plan (stage1.select.
    # select_branch_subtopics)
    subtopic_rounds: List[dict] = []
    # plan findings still open at the end of stage 1, per slot: handed to
    # that claim's annotation call (and its repairs) as PLAN NOTES
    slot_notes: Dict[str, List[str]] = {}


