"""Pydantic schemas for the structured LLM stages (used with the client's
structured() / orchestral Agent.structured). Kept simple — no numeric/length
constraints, which structured outputs don't support."""
from typing import List

from pydantic import BaseModel


# ── Stage 1: topic / world ────────────────────────────────────────────────
class BranchHint(BaseModel):
    branch_id: str          # the branch's head node id (from the prompt)
    domain: str             # sub-topic for this d-separated branch
                            # (short label + one-line description)
    subtopics: List[str] = []   # the branch's ladder of distinct
                                # sub-findings, one per claim of depth —
                                # a forcing function for genuine depth and
                                # the surface the stage-1 audit checks


class GateHint(BaseModel):
    """A specialized sub-topic for one gated edge's GATE NODE
    cluster — the side-debate arguing that the source -> target inference
    does not carry. MINTED DURING ANNOTATION, not at stage 1: the attacked
    edge's source-node call names it (at high effort) once the inference's
    actual text exists, so the domain fits what really landed there. The
    gated edge's own evidence needs no refinement: it stays a normal
    part of its host branch. Minted domains accumulate on
    `Topic.gate_hints` (checkpointed with the topic) and join the
    sub-topic pool, so every branch and the gate node strand are steered
    out of each other (an edge with several gate nodes shares one)."""
    edge: str               # "source->target" exactly as given in the prompt
    gate_domain: str  # the gating condition's separate channel (the gate
                             # may remove, weaken, strengthen or reverse
                             # the link)


class TopicCore(BaseModel):
    """The debate itself, without per-branch structure (may also come from
    the curated bank in topics.py)."""
    hypothesis: str         # the contested proposition (the hypothesis node)
    world: str              # setting / who is debating / what's at stake
    tone: str


class BranchPlan(BaseModel):
    """Sub-topics for the graph's d-separated branches (chosen per graph).
    Undercutter strands are NOT planned here — they are minted during
    annotation, once the gated inference's text exists."""
    branch_hints: List[BranchHint]


class TemporalScreen(BaseModel):
    """Per-node dated-events screen (coupling gate): the partner ids whose
    dated event plausibly shares a causal path through time with the given
    claim's event."""
    reasoning: str
    coupled: List[str]


class CoupledPair(BaseModel):
    """One suspected cross-cluster dependence from the strand screen."""
    a: str                  # claim id from the first cluster
    b: str                  # claim id from the second cluster
    carrier: str            # the shared thing, named in one line


class StrandScreen(BaseModel):
    """Cluster-pair screen (cluster gate): recall-oriented single pass
    over two strands' claims; every flagged pair is confirmed by the full
    best-of-N coupling judgment before it becomes a failure."""
    reasoning: str
    coupled: List[CoupledPair]


class SubtopicOverlap(BaseModel):
    """One flagged pair from the stage-1 strand-independence audit."""
    a: str                  # strand label (branch id, or "edge/side")
    b: str
    note: str               # the shared carrier, named concretely


class ArgumentativeEntry(BaseModel):
    """One stage-1 plan entry (a domain or factor) that states a conclusion,
    a reading of the facts or an argument instead of subject matter."""
    strand: str             # the strand label exactly as given
    entry: str              # the entry's words, quoted
    note: str = ""          # one line


class SubtopicAudit(BaseModel):
    reasoning: str
    overlaps: List[SubtopicOverlap]
    argumentative: List[ArgumentativeEntry] = []


class Topic(BaseModel):
    hypothesis: str         # the contested proposition (the hypothesis node)
    world: str              # setting / who is debating / what's at stake
    tone: str
    branch_hints: List[BranchHint]
    gate_hints: List[GateHint] = []   # the minted-at-annotation
                                              # gate node-strand registry
    subtopic_overlaps: List[SubtopicOverlap] = []   # audit residuals after
                                                    # the one repair round
    subtopic_argumentative: List[ArgumentativeEntry] = []   # argumentative
                                                    # entries left after it


# ── Stage 2: per-chunk annotation ─────────────────────────────────────────
class NodeProp(BaseModel):
    node_id: str
    proposition: str        # short atomic claim consistent with the node's role


class ChunkAnnotation(BaseModel):
    theme: str              # record-keeping only ("" from the combined calls)
    propositions: List[NodeProp]


# ── Decoration: per-edge reason pairs + per-node prior blurbs (reasons.py) ──




class EdgeFactors(BaseModel):
    """The RELATION text of one edge X -> Y under the FACTORS semantics
    (probability-flow 1.x documents): two clauses indexed by the CAUSE's
    truth. `if_true` says what X turning out TRUE does to the odds of Y
    (landing the edge's UP factor), `if_false` what X turning out FALSE
    does to them (landing the DOWN factor). Assembled as "Should the cause
    hold, {if_true}. Should it not, {if_false}." Neither clause names the
    implicit prior or the raw odds ratio."""
    source: str             # the cause's node id
    target: str             # the outcome's node id
    if_true: str            # 8-16 words; completes "Should the cause hold, …"
    if_false: str           # 8-16 words; completes "Should it not, …"


class ChunkEdgeFactors(BaseModel):
    reasons: List[EdgeFactors]






class NodeAnnotationWithFactors(BaseModel):
    """`NodeAnnotationWithEdges` under the factors semantics: the relation
    clauses are indexed by the cause's truth (EdgeFactors)."""
    propositions: List[NodeProp]     # exactly one entry: the asked node
    reasons: List[EdgeFactors]       # one per listed inference (may be [])


class NodeAnnotationWithFactorsUC(NodeAnnotationWithFactors):
    gate_domains: List[GateHint]


class NodeBlurb(BaseModel):
    node_id: str
    blurb: str              # starting-credence blurb: a sourceless stance
                            # landing the node's band; refers to the claim
                            # only as "this" (frame prefixed mechanically)


class ChunkBlurbs(BaseModel):
    blurbs: List[NodeBlurb]


# ── probability-flow 1.x documents: evidence, gates, constituents ──────────
class NodeEvidence(BaseModel):
    """The virtual-evidence text of one claim: the OBSERVATION on file,
    stated as a FACT that is true in the case, plus one clause saying what
    that fact being true does to the claim's odds (landing the observed
    outcome's odds factor in the factor bands). `effect_if_absent` is asked
    for only when the report's outcome is not the known positive one."""
    node_id: str            # the CLAIM's id (the evidence node is derived)
    source: str = ""        # who or what produced the record, in plain
    #                         words ("Crann's lobster fishermen", "the
    #                         relief boat's crew") — compared across reports
    observation: str        # one sentence: the fact on file, by what instrument
    effect: str             # 8-16 words; completes "Given this, …"
    effect_if_absent: str = ""   # 8-16 words; completes "Had it not been so, …"


class ChunkEvidence(BaseModel):
    evidence: List[NodeEvidence]


class GateText(BaseModel):
    """What a gate node does to the edge it modulates while it holds: two
    clauses indexed by the modulated cause's truth, landing the GATED up
    and down factors."""
    gate: str               # the gate node's id
    source: str             # the modulated cause's id
    target: str             # the outcome's id
    if_true: str            # 8-16 words
    if_false: str           # 8-16 words


class ChunkGateTexts(BaseModel):
    gates: List[GateText]


class ConstituentText(BaseModel):
    """One constitutive edge S -> X: the part's role in what the whole
    means (required under `and`, sufficient under `or`)."""
    source: str
    target: str
    text: str               # one sentence, 8-24 words


class ChunkConstituentTexts(BaseModel):
    constituents: List[ConstituentText]


# ── Decoration QC gates (qc.py) — blind graders, numbers hidden ───────────
# FIELD ORDER: answer fields first, `reasoning` LAST. sonnet-5's
# forced-tool output intermittently drifts from JSON into XML parameter
# syntax mid-object or truncates (a stochastic, time-varying provider-side
# fault — byte-identical requests fail ~35% in a bad window and 0% minutes
# later; NOT schema-determined). Answer-first is damage geometry: the
# answer field is the only REQUIRED one, so any prefix that gets it out
# validates, and client-side recovery (_xml_param_salvage + the schema
# retry) handles the rest. Both default judges reason natively, so nothing
# is lost by putting the scratchpad last.


class FactorEstimate(BaseModel):
    """The edge gate's answer under the factors semantics: the two odds
    multipliers the account conveys (answer fields first, see above)."""
    up: float               # odds multiplier on Y when X turns out TRUE
    down: float             # odds multiplier on Y when X turns out FALSE
    restatement: bool = False
    addresses_cause: bool = True
    production: bool = True     # the clauses describe X bringing Y about
    #                             (or holding it off), not an inference
    #                             from X to Y or X as evidence of Y
    reasoning: str = ""


class EvidenceEstimate(BaseModel):
    """The evidence gate's answer for a report whose outcome is not known:
    the two row probabilities the text conveys."""
    p_if: float             # P(observation | claim true)
    p_if_not: float         # P(observation | claim false)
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
    change: str = ""        # "switched off" / "weakened" / "strengthened" /
    #                         "reversed" / "unchanged"
    mechanism_fits: bool = True   # does the gate claim's condition, as
    #                               described, produce that change, with
    #                               both clauses consistent with the claim?
    note: str = ""
    reasoning: str = ""


class ClaimsFactorEstimate(BaseModel):
    """The claims-only strength judge's answer (qc.CLAIMS_STRENGTH_SYSTEM):
    the two odds factors two claims imply on their own, with no relation
    text."""
    up: float               # what X turning out TRUE does to the odds of Y
    down: float             # what X turning out FALSE does to them
    reasoning: str = ""


class CredenceEstimate(BaseModel):
    """The credence gate's answer (qc.CREDENCE_GATE_SYSTEM): the one
    probability a starting-credence blurb conveys for its claim."""
    probability: float      # P(claim) before anything else is revealed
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
    direction: str = ""     # (causal pairs) with ordinary knowledge, X
    #                         makes Y "likelier" / "less likely" / "neither"
    note: str = ""          # one line naming the shared state of affairs
    #                         (or, when brings_about is false, why not)
    reasoning: str = ""


class IndependenceVerdict(BaseModel):
    independent: bool       # the causes stay independent (outcome unsettled)?
    offending: List[str] = []   # ids of a correlated pair/set (when not)
    moving: List[str] = []  # (gate families) gate ids that, ALONE, make the
    #                         outcome likelier or less likely
    note: str = ""          # one line: the shared factor found
    reasoning: str = ""


class CouplingVerdict(BaseModel):
    coupled: bool           # do the two claims inform each other beyond
    #                         the case's own inference channels?
    carrier: str = ""       # the named shared thing carrying the coupling
    note: str = ""          # one line for the report
    reasoning: str = ""


class ObservationIndependence(BaseModel):
    """The observation gate's verdict (qc.OBSERVATION_GATE_SYSTEM)."""
    leans_on_linked: bool   # does the observation on file rest on, cite
                            # or presuppose one of the claim's linked claims?
    linked: str = ""        # the linked claim it rests on, when true
    restates_claim: bool = False  # does the observation merely re-assert
                                  # its OWN claim (an instrument wrapper on
                                  # the claim's content)? Defaults to pass.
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
    note: str = ""
    reasoning: str = ""


class ConstituentLeak(BaseModel):
    """One part whose constituent text points at the whole's other parts."""
    part: str               # the part's id exactly as given
    words: str = ""         # the offending words, quoted from its text
    note: str = ""          # one line


class ConstituentMisfit(BaseModel):
    """One part whose CLAIM does not fit the whole's rule: not a genuine
    necessary condition (AND), not a genuine sufficient one (OR), or
    contradicting the whole."""
    part: str               # the part's id exactly as given
    kind: str               # "not_necessary" | "not_sufficient" | "contradicts"
    note: str = ""          # one line


class ConstituentLeakVerdict(BaseModel):
    """The constituent gate's verdict (qc.constituent_gate_system): every
    part of one whole whose text reveals anything about the other parts,
    and every part whose claim does not fit the whole's rule (answer
    fields first, see above)."""
    leaks: List[ConstituentLeak]
    misfits: List[ConstituentMisfit] = []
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
    #                         place / record / other
    setting: bool = False   # part of the world's shared setting (named in
    #                         the WORLD or HYPOTHESIS lines)
    mentions: List[EntityMention] = []


class EntityConflict(BaseModel):
    entity: str             # the canonical name
    note: str = ""          # the incompatible names or attributes


class EntityRegister(BaseModel):
    reasoning: str = ""
    entities: List[Entity] = []
    conflicts: List[EntityConflict] = []
