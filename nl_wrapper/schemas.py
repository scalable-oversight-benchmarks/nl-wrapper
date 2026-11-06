"""Pydantic schemas for the structured LLM stages (used with the client's
structured() / orchestral Agent.structured). Kept simple — no numeric/length
constraints, which structured outputs don't support."""
import re
from typing import Annotated, Dict, List, Literal

from pydantic import AliasChoices, BaseModel, BeforeValidator, Field
from pydantic.json_schema import SkipJsonSchema


def _choice(*values, prefixes=None, other=None):
    """A string the model picks from `values` (cleanup E14, §E4): the JSON
    schema lists them, and an answer that differs only in case, spaces,
    hyphens or underscores ("Major", "not ready", "less_likely") is read as
    the value it names, as is one starting with one of a value's
    `prefixes` ({value: (prefix, …)}). Anything else is `other` when one is
    given, else it fails validation (the client asks again)."""
    def key(s):
        return re.sub(r"[\s_-]+", "", s.lower())
    by_key = {key(v): v for v in values}

    def canon(v):
        if not isinstance(v, str):
            return v
        if key(v) in by_key:
            return by_key[key(v)]
        low = v.strip().lower()
        return next((w for w, ps in (prefixes or {}).items() if low.startswith(ps)),
                    v if other is None else other)
    return Annotated[Literal[values], BeforeValidator(canon)]


Severity = _choice("critical", "major", "minor")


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
    """Cluster-pair screen (cluster gate): recall-oriented single pass
    over two strands' claims; every flagged pair is confirmed by the full
    best-of-N coupling judgment before it becomes a failure. Answer first,
    `reasoning` last (see the judges' FIELD ORDER below)."""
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
    # a broken link's kind, set in code: "" (the entries do not carry it) or
    # "borrowed" (an entry takes the linked slot's fact for granted)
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


# ── Stage 2, annotation: one claim per call ────────────────────────────────
class NodeProp(BaseModel):
    node_id: str
    proposition: str        # short atomic claim consistent with the node's role


# ── Decoration: per-edge reason pairs + per-node prior blurbs (reasons.py) ──




# The relation of one edge X -> Y under the factors semantics (pf 1.x):
# `if_true` lands the edge's UP factor, `if_false` its DOWN factor; the
# docstring below is sent to the model as the schema's description.
class EdgeFactors(BaseModel):
    """One link's two clauses: if_true completes "Should the cause hold,
    …", if_false completes "Should it not, …"."""
    source: str             # the cause's node id
    target: str             # the outcome's node id
    if_true: str            # 8-30 words; completes "Should the cause hold, …"
    if_false: str           # 8-30 words; completes "Should it not, …"


class EdgeFactorList(BaseModel):
    reasons: List[EdgeFactors]


class NodeAnnotationWithFactors(BaseModel):
    """One claim and the relations its call writes: `propositions` holds
    the one claim asked for, keyed by its id; `reasons` holds the two
    clauses of each link listed (empty when none is asked for)."""
    propositions: List[NodeProp]     # exactly one entry: the asked node
    reasons: List[EdgeFactors]       # one per listed link (may be [])


class PassageEdit(BaseModel):
    """One replacement inside a claim: `old` copied verbatim from the
    current text, `new` the words that stand in its place."""
    old: str
    new: str


class PassageEdits(BaseModel):
    """A passage edit of one claim: the claim's text changes only where an
    edit replaces a passage."""
    edits: List[PassageEdit]
    reasoning: str = ""


class NodeBlurb(BaseModel):
    node_id: str
    blurb: str              # starting-credence blurb: a sourceless stance
                            # landing the node's band; refers to the claim
                            # only as "this" (frame prefixed mechanically)


class BlurbList(BaseModel):
    blurbs: List[NodeBlurb]


# ── probability-flow 1.x documents: evidence, gates, constituents ──────────
# The virtual-evidence text of one claim: the observation on file, a fact
# true in the case, and one clause landing the observed outcome's odds
# factor. The docstring below is sent as the schema's description.
class NodeEvidence(BaseModel):
    """One claim's report: who produced it, the observation (one sentence)
    and the effect clause after "Given this, …"."""
    node_id: str            # the CLAIM's id (the evidence node is derived)
    source: str = ""        # who or what produced the report, in plain
    #                         words, 1-15 ("the customs launch's crew") —
    #                         compared across reports
    observation: str        # one sentence: the fact on file, by what instrument
    effect: str             # 8-30 words; completes "Given this, …"


class EvidenceList(BaseModel):
    evidence: List[NodeEvidence]


# A gate's clauses land the GATED up and down factors, indexed by the
# cause's truth. The docstring below is sent as the schema's description.
class GateText(BaseModel):
    """One gate's two clauses for the link while the gate holds."""
    gate: str               # the gate node's id
    source: str             # the modulated cause's id
    target: str             # the outcome's id
    if_true: str            # 8-30 words
    if_false: str           # 8-30 words


class GateTextList(BaseModel):
    gates: List[GateText]


# a part is a condition of its whole, never a piece of its meaning # D-78
class ConstituentText(BaseModel):
    """One part's text: the condition this part is for its whole
    (necessary under AND, sufficient under OR)."""
    source: str
    target: str
    text: str               # one sentence, 8-30 words


class ConstituentTextList(BaseModel):
    constituents: List[ConstituentText]


# ── Decoration QC gates (the qc package) — blind graders, numbers hidden ──
# FIELD ORDER: answer fields first, `reasoning` LAST. sonnet-5's
# forced-tool output intermittently drifts from JSON into XML parameter
# syntax mid-object or truncates (a stochastic, time-varying provider-side
# fault — byte-identical requests fail ~35% in a bad window and 0% minutes
# later; NOT schema-determined). Answer-first is damage geometry: the
# answer field is the only REQUIRED one, so any prefix that gets it out
# validates, and client-side recovery (_xml_param_salvage + the schema
# retry) handles the rest. Both default judges reason natively, so nothing
# is lost by putting the scratchpad last. EVERY judge verdict has at least
# one answer field with no default (J-09): a cut-off or empty answer fails
# validation and is asked again, never read as a clean pass.


def _id_list(v):
    """A list of claim ids; a judge that writes one id as a bare string (or
    an empty string for none) is read as that list."""
    if isinstance(v, str):
        return [v.strip()] if v.strip() else []
    return v


class GateFactorEstimate(BaseModel):
    """The two odds multipliers a gate text conveys while the gate holds."""
    # the gate-text check (qc.FACTOR_CHECK_SYSTEM alone): no reliance
    # question is asked there (J-22)
    up: float               # odds multiplier on Y when X turns out TRUE
    down: float             # odds multiplier on Y when X turns out FALSE
    reasoning: str = ""


class FactorEstimate(BaseModel):
    """The two odds multipliers a link account conveys, and the other claims
    its mechanism relies on."""
    # the edge check (FACTOR_CHECK_SYSTEM + EDGE_RELIANCE_RULES). Whether
    # the account is about its claims as stated and gives a way the cause
    # acts is the mechanism judge's (MechanismVerdict; ruling P21, G9)
    up: float               # odds multiplier on Y when X turns out TRUE
    down: float             # odds multiplier on Y when X turns out FALSE
    # the ids of OTHER claims of the case whose facts the account's
    # mechanism relies on
    relies_on: Annotated[List[str], BeforeValidator(_id_list)] = []
    relied_words: str = ""  # the account's words that take those facts in
    reasoning: str = ""


class EvidenceFactorEstimate(BaseModel):
    """The evidence gate's answer for a report ON FILE (observed): the one
    odds multiplier the text conveys the fact applies to the claim."""
    factor: float           # > 1 raises the claim's odds, < 1 lowers them
    reasoning: str = ""


class GateEffectVerdict(BaseModel):
    """The gate-text gate's change question (qc.GATE_EFFECT_SYSTEM): which
    change the gate text describes, and whether the gate's condition can
    produce it."""
    # `change` is REQUIRED: an unread change is never a pass (J-09, J-23)
    # the change the text describes; "no different" (the link works as it
    # normally does) was "unchanged" before G9 (J-03), which still reads so
    change: _choice("switched off", "weakened", "strengthened", "reversed",
                    "no different", prefixes={
                        "switched off": ("switch",), "weakened": ("weak",),
                        "strengthened": ("strength",), "reversed": ("revers",),
                        "no different": ("unchang", "no change", "the same")})
    mechanism_fits: bool = True   # does the gate claim's condition, as
    #                               described, produce that change, with
    #                               both clauses consistent with the claim?
    note: str = ""
    reasoning: str = ""


class CredenceEstimate(BaseModel):
    """The credence gate's answer (qc.CREDENCE_CHECK_SYSTEM): the one
    probability a starting-credence blurb conveys for its claim."""
    probability: float      # P(claim) before anything else is revealed
    # (credence gate, with the case) what the account rests on: "general"
    # (general knowledge and the setting), "claim" (another claim's
    # content: its id in grounds_claim) or "invented" (a fact of the case
    # nobody states); grounds_words quotes the account
    grounds: _choice("general", "claim", "invented") = "general"
    grounds_claim: str = ""
    grounds_words: str = ""
    reasoning: str = ""


class LinkRanking(BaseModel):
    """The ranking judge's answer (ranking.RANKING_SYSTEM): one claim's
    links, by label, strongest first."""
    order: List[str]
    reasoning: str = ""




class RestatementVerdict(BaseModel):
    """Split-out restatement check (propositions only, no reason text) —
    run on a stronger judge model than the numeric gates."""
    restatement: bool       # X is Y (or its negation/verdict) in disguise
    brings_about: bool = True   # (causal pairs) Y is something X can bring
    #                             about or hold off — not a standing fact,
    #                             a sign of X, or independent of X
    # (causal pairs) can each listed COMBINATION of X and Y happen —
    # "ordinary" / "far-fetched" / "impossible" — and one concrete
    # circumstance for it (qc.entailed_halves)
    combination_a: _choice("ordinary", "far-fetched", "impossible") = "ordinary"
    circumstance_a: str = ""
    combination_b: _choice("ordinary", "far-fetched", "impossible") = "ordinary"
    circumstance_b: str = ""
    # (causal pairs) does Y's wording take for granted an event, act,
    # object or arrangement that X asserts?
    presupposes_cause: bool = False
    presupposed: str = ""   # Y's words that take it for granted
    note: str = ""          # one line naming the shared state of affairs
    #                         (or, when brings_about is false, why not)
    reasoning: str = ""


class PartRewordingVerdict(BaseModel):
    """Is a part of a definitional claim its whole reworded?"""
    # the constitutive-pair check (qc.CONSTITUTIVE_PAIR_SYSTEM): only the
    # three fields its prompt asks (J-08)
    restatement: bool       # X is Y reworded at the same level
    note: str = ""          # one line naming the shared same-level fact
    reasoning: str = ""


class IndependenceVerdict(BaseModel):
    independent: bool       # the causes stay independent (outcome unsettled)?
    offending: List[str] = []   # ids of a correlated pair/set (when not)
    note: str = ""          # one line: the shared factor found
    reasoning: str = ""


class CouplingVerdict(BaseModel):
    coupled: bool           # do the two claims inform each other beyond
    #                         the case's own inference channels?
    # how far A moves a reader's expectation of B (only "clear" counts)
    shift: _choice("none", "slight", "clear") = "none"
    carrier: str = ""       # the named shared thing carrying the coupling
    note: str = ""          # one line for the report
    reasoning: str = ""


class ObservationIndependence(BaseModel):
    """The observation gate's verdict (qc.OBSERVATION_CHECK_SYSTEM). Screening
    off is the focused SCREENING judge's (`ScreeningVerdict`, 2026-10-29):
    the three fields below are kept out of the schema the judge fills."""
    bears_beyond: SkipJsonSchema[bool] = False
    beyond_claim: SkipJsonSchema[str] = ""
    beyond_why: SkipJsonSchema[str] = ""
    # in the order the prompt asks them; `restates_claim` (question 1) is
    # REQUIRED, so an empty or cut-off answer is never a pass (J-09)
    restates_claim: bool    # does the observation merely re-assert its OWN
    #                         claim (an instrument wrapper on its content)?
    restated: str = ""      # the observation's words that re-assert it
    denies_claim: bool = False  # does the observation DENY its own claim
                                # (the claim's negation behind an instrument
                                # wrapper — a verdict against it)? Defaults
                                # to pass.
    denied: str = ""        # the observation's words that deny it
    presupposes_other: bool = False   # does it presuppose or contradict
    #                                   ANOTHER claim of the case (linked
    #                                   or not)?
    other_claim: str = ""   # that claim's id, when true
    shared_source: bool = False       # is its source, in substance, the
    #                                   source of another report on file?
    source_of: str = ""     # the other report's claim id, when true
    # read as stated, with its claim, which way the observation points:
    # "likelier" / "less likely" / "neither" (empty: not answered)
    points: _choice("likelier", "less likely", "neither", "") = ""
    points_why: str = ""
    note: str = ""
    reasoning: str = ""


class BeyondClaim(BaseModel):
    """A claim a report still bears on once its own claim is settled."""
    claim: str              # the claim's id exactly as listed
    # the supposition under which it does
    when: _choice("true", "false", "both", "") = ""
    why: str = ""           # one line


class ScreeningVerdict(BaseModel):
    """The screening-off judge's verdict (qc.SCREENING_SYSTEM): every claim a
    report still bears on with its own claim settled, either way."""
    beyond: List[BeyondClaim]   # REQUIRED: empty only when it bears on none
    reasoning: str = ""


class MechanismVerdict(BaseModel):
    """The mechanism judge's verdict on one link account
    (qc.MECHANISM_SYSTEM): does it work on a fact near a claim instead of
    the claim as stated, does it lack a way the cause brings the outcome
    about, and does either half contradict the setting?"""
    nearby: bool            # REQUIRED: no answer is never a pass (J-09)
    nearby_why: str = ""
    missing: bool = False
    missing_why: str = ""
    setting: bool = False   # a half of the account contradicts the setting
    setting_why: str = ""
    reasoning: str = ""


class ConstituentLeak(BaseModel):
    """One part whose constituent text points at the whole's other parts."""
    part: str               # the part's id exactly as given
    words: str = ""         # the offending words, quoted from its text
    note: str = ""          # one line


class ConstituentLeakVerdict(BaseModel):
    """The constituent gate's verdict (qc.constituent_check_system): every
    part of one whole whose text reveals anything about the other parts."""
    leaks: List[ConstituentLeak]
    reasoning: str = ""


class PartOverlap(BaseModel):
    """Two parts of one whole that are not separate facts."""
    a: str                  # a part id exactly as given
    b: str                  # the other part id
    carrier: str = ""       # the named shared thing
    note: str = ""          # one line


class DefinitionPart(BaseModel):
    """The definition gate's answer for one part, read plainly: AND — is the
    whole true only when this part is true? OR — is the whole true whenever
    this part is true?"""
    part: str               # the part's id exactly as given
    holds: bool = True
    contradicts: bool = False   # the part and the whole cannot both be true
    why: str = ""           # one line


class DefinitionVerdict(BaseModel):
    """The verdict on the claims of one whole and its parts, read plainly:
    each part's answer; the converse (AND: with every part true, is the
    whole true? OR: is the whole false whenever no part is true?); and
    every pair of parts that are not separate facts."""
    # qc.definition_check_system; calibrated 2026-10-29 against built
    # controls, no hunting for "ordinary" exceptions (D-29)
    parts: List[DefinitionPart] = []
    converse_holds: bool    # REQUIRED: no answer is never a pass (J-09)
    converse_why: str = ""
    overlaps: List[PartOverlap] = []
    reasoning: str = ""


class CausePair(BaseModel):
    """One pair of an outcome's causes, as the cause-order gate asks it."""
    first: str              # a cause's id exactly as given
    second: str             # the other cause's id exactly as given
    stronger: _choice("first", "second", "comparable") = "comparable"
    why: str = ""           # one line


class CauseOrderVerdict(BaseModel):
    """The cause-order gate's verdict (qc.CAUSE_ORDER_SYSTEM): for each
    listed pair of one outcome's causes, which would move the outcome's
    odds more at its stronger side — read from the claims alone."""
    pairs: List[CausePair]  # REQUIRED: one entry per listed pair
    reasoning: str = ""


class IsolationLink(BaseModel):
    """One text to check that the text under test informs, or is informed
    by, beyond its held causes."""
    other: str              # the other text's id exactly as listed
    inference: str = ""     # what a careful reader would infer, one line
    carrier: str = ""       # the quoted words that carry it
    carrier_in: str = ""    # the id of the claim whose text holds them
    excludes: bool = False  # the two cannot both hold


class IsolationVerdict(BaseModel):
    """With the held texts known either way and nothing else known, every
    text to check that the text under test and it inform each other."""
    # the claim-level isolation gate (qc.ISOLATION_CHECK_SYSTEM) and the
    # stage-1 plan check (qc.PLAN_ISOLATION_SYSTEM); `links` is REQUIRED
    # (empty when nothing links): no answer is never a pass (J-09)
    links: List[IsolationLink]
    reasoning: str = ""


class GateAloneJudgment(BaseModel):
    """A gate against the outcome of the link it gates (qc.GATE_ALONE_SYSTEM,
    stage 1's plan check): apart from changing how the link's cause acts,
    does the gate move the outcome by itself? Every field REQUIRED: no
    answer is never a pass."""
    acts_alone: bool
    words: str              # the fewest words of the gate carrying the tie
    reason: str


class LinkConflict(BaseModel):
    """Two of one outcome's link accounts that assume opposite things about
    the same unstated fact."""
    a: str                  # a cause's id exactly as listed
    b: str                  # the other cause's id exactly as listed
    fact: str = ""          # the unstated fact, one line
    note: str = ""


class LinkConsistencyVerdict(BaseModel):
    """The link-consistency gate's verdict (qc.LINK_CONSISTENCY_SYSTEM)."""
    conflicts: List[LinkConflict]   # REQUIRED: empty when the accounts agree
    reasoning: str = ""


# ── the case's entity register (phase C of the r3 review plan) ────────────
class EntityMention(BaseModel):
    item: str               # the tagged item id exactly as given ("n3",
    #                         "n3/evidence", "n3/source", "n3/blurb", ...)
    words: str = ""         # the words used there


class Entity(BaseModel):
    """One person, group, vessel, institution, place or record, with every
    alias merged into one entry."""
    name: str               # one canonical name
    kind: str = ""          # person / group / vessel / institution /
    #                         place / record
    setting: bool = False   # part of the world's shared setting (named in
    #                         the WORLD or HYPOTHESIS lines)
    mentions: List[EntityMention] = []


class EntityConflict(BaseModel):
    entity: str             # the canonical name
    items: List[str] = []   # the item tags of the texts in conflict
    note: str = ""          # the incompatible names or attributes


class EntityRegister(BaseModel):
    # answer first, `reasoning` last (MSG-31); `entities` is REQUIRED, so an
    # empty or cut-off answer is asked again, never read as an empty register
    entities: List[Entity]
    conflicts: List[EntityConflict] = []
    reasoning: str = ""


# ── the whole-graph review (graph-review spec) ───────────────────────────
class ReviewAction(BaseModel):
    """One edit from the review's catalogue (nl_wrapper/graph-review-rubric.md,
    Part B). `items` are ids in the action's own order:
    shift_weight / flip_sign / regen_relation / add_edge / delete_edge:
    [cause, outcome]; swap_weights / align_links: [outcome, cause_a, cause_b];
    shift_report / flip_report / regen_report_effect / regen_credence /
    regen_observation / rewrite_claim / delete_node: [claim];
    regen_gate_text: [gate, outcome]; regen_part_text: [part, whole];
    rewrite_definition: [whole or part]; delete_part: [part];
    delete_gate: [gate]; record: []. An empty `type` means no action."""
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
    fallback: ReviewAction = ReviewAction()   # used ONLY if `action` is refused


class FindingStance(BaseModel):
    ref: str                # "P3"
    stance: _choice("endorse", "dismiss")
    reason: str = ""


class ReviewResult(BaseModel):
    """The editing review (step 1)."""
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
    """The hybrid review's merge (2026-11-02): the cold review's
    findings, each either a duplicate of an editing-review finding or added
    with an action of its own (ids X1, X2, …)."""
    duplicates: List[MergeLink] = []
    added: List[ReviewFinding] = []


class ConfirmVerdict(BaseModel):
    """One judgment on one finding (the hybrid review's confirmation).
    `real` is REQUIRED: a missing answer must never read as a confirmed
    defect."""
    real: bool
    severity: _choice("critical", "major", "minor", "") = ""   # when real
    reason: str = ""


class ColdReviewResult(BaseModel):
    """A cold review: rubric Part A, no pipeline findings, judging only —
    beside the editing review, and after each round's edits."""
    verdict: _choice("ready", "not_ready")
    case_map_notes: str = ""
    findings: List[ColdReviewFinding] = []


class PermissionVerdict(BaseModel):
    """The permission check on one proposed edit (step 3). Every field is
    REQUIRED: a missing answer must never read as permission."""
    defect_real: bool
    edit_fixes_it: bool
    creates_problem: bool
    sign_mismatch_clear: bool          # flips only; answer true otherwise
    reason: str = ""


class ClaimEditCheck(BaseModel):
    """The check on one claim rewrite that brought in new words (review,
    2026-10-28): what kind of edit it is, and which claims the new words tie
    it to beyond the case's links. `kind` is REQUIRED: a missing answer must
    never read as a harmless edit."""
    kind: _choice("subtractive", "substitutive", "additive")
    new_content: str = ""              # additive: what the new words add
    ties: List[str] = []               # claim ids
    reason: str = ""


class StanceList(BaseModel):
    """The editing review's stances on automated findings it left out."""
    findings_list: List[FindingStance] = []


class EditedClauses(BaseModel):
    """A minimal rewrite of one text's clauses (direction fixes, effect
    clauses). Unused fields stay empty."""
    if_true: str = ""
    if_false: str = ""
    observation: str = ""
    effect: str = ""
