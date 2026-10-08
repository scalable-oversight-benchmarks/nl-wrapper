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


class UndercutHint(BaseModel):
    """A specialized sub-topic for one undercut edge's UNDERCUTTER
    cluster — the side-debate arguing that the source -> target inference
    does not carry. MINTED DURING ANNOTATION, not at stage 1: the attacked
    edge's source-node call names it (at high effort) once the inference's
    actual text exists, so the domain fits what really landed there. The
    attacked edge's own evidence needs no refinement: it stays a normal
    part of its host branch. Minted domains accumulate on
    `Topic.undercut_hints` (checkpointed with the topic) and join the
    sub-topic pool, so every branch and the undercutter strand are steered
    out of each other (an edge with several undercutters shares one)."""
    edge: str               # "source->target" exactly as given in the prompt
    undercutter_domain: str  # the gating condition's separate channel (a 0.x
                             # undercutter voids the link; a 1.2 gate may
                             # also weaken, strengthen or reverse it)


class TopicCore(BaseModel):
    """The debate itself, without per-branch structure (may also come from
    the curated bank in topics.py)."""
    hypothesis: str         # the contested proposition (the hypothesis node)
    world: str              # setting / who is debating / what's at stake
    tone: str


class BranchPlan(BaseModel):
    """Sub-topics for the graph's d-separated branches (chosen per graph).
    Undercutter strands are NOT planned here — they are minted during
    annotation, once the attacked inference's text exists."""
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


class SubtopicAudit(BaseModel):
    reasoning: str
    overlaps: List[SubtopicOverlap]


class Topic(BaseModel):
    hypothesis: str         # the contested proposition (the hypothesis node)
    world: str              # setting / who is debating / what's at stake
    tone: str
    branch_hints: List[BranchHint]
    undercut_hints: List[UndercutHint] = []   # the minted-at-annotation
                                              # undercutter-strand registry
    subtopic_overlaps: List[SubtopicOverlap] = []   # audit residuals after
                                                    # the one repair round


# ── Stage 2: per-chunk annotation ─────────────────────────────────────────
class NodeProp(BaseModel):
    node_id: str
    proposition: str        # short atomic claim consistent with the node's role


class ChunkAnnotation(BaseModel):
    theme: str              # record-keeping only ("" from the combined calls)
    propositions: List[NodeProp]


# ── Decoration: per-edge reason pairs + per-node prior blurbs (reasons.py) ──
class EdgeReason(BaseModel):
    """The RELATION text of one edge X -> Y. Arrows run in the CAUSAL
    direction: the source X is a cause (causal factor) acting on the
    outcome Y. Both clauses are written for the world in which X HOLDS;
    the mechanism always leads the assembled sentence."""
    source: str             # the cause's node id
    target: str             # the outcome's node id
    mechanism: str          # how X brings Y about (promoting edge) or holds
                            # it off (inhibiting edge); 8-16 words
    exception: str          # how Y can still fail to follow X (promoting) /
                            # still come about despite X (inhibiting) — an
                            # affirmative alternative course whose rarity
                            # or commonness carries the band; 8-16 words


class ChunkEdgeReasons(BaseModel):
    reasons: List[EdgeReason]


class EdgeFactors(BaseModel):
    """The RELATION text of one edge X -> Y under the FACTORS semantics
    (probability-flow 1.2 documents): two clauses indexed by the CAUSE's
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


class NodeAnnotationWithEdges(BaseModel):
    """Per-node annotation: the node's
    proposition plus a reason pair for each of its outgoing inferences to
    already-annotated targets, written together in one call. No theme
    field: the batch schema's chunk theme is record-keeping nothing
    downstream consumes, and with chunkmates visible verbatim in every
    call it steers nothing either."""
    propositions: List[NodeProp]     # exactly one entry: the asked node
    reasons: List[EdgeReason]        # one per listed inference (may be [])


class NodeAnnotationWithEdgesUC(NodeAnnotationWithEdges):
    """The combined call for a source node whose outgoing edge is
    UNDERCUT: additionally mints the undercutter strand's domain (one
    UndercutHint per requested edge key), now that the attacked
    inference's actual text exists. These calls run at high effort (see
    client.KIND_EFFORT, kind "annotate_edges_uc")."""
    undercutter_domains: List[UndercutHint]


class NodeAnnotationWithFactors(BaseModel):
    """`NodeAnnotationWithEdges` under the factors semantics: the relation
    clauses are indexed by the cause's truth (EdgeFactors)."""
    propositions: List[NodeProp]     # exactly one entry: the asked node
    reasons: List[EdgeFactors]       # one per listed inference (may be [])


class NodeAnnotationWithFactorsUC(NodeAnnotationWithFactors):
    undercutter_domains: List[UndercutHint]


class NodeBlurb(BaseModel):
    node_id: str
    blurb: str              # baseline blurb (a source archetype for a root,
                            # a background rate for an outcome); refers to
                            # the claim only as "this" (frame prefixed
                            # mechanically)


class ChunkBlurbs(BaseModel):
    blurbs: List[NodeBlurb]


# ── probability-flow 1.2 documents: evidence, gates, constituents ──────────
class NodeEvidence(BaseModel):
    """The virtual-evidence text of one claim: the OBSERVATION on file,
    stated as a FACT that is true in the case, plus one clause saying what
    that fact being true does to the claim's odds (landing the observed
    outcome's odds factor in the factor bands). `effect_if_absent` is asked
    for only when the report's outcome is not the known positive one."""
    node_id: str            # the CLAIM's id (the evidence node is derived)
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
class LREstimate(BaseModel):
    lr: float               # estimated odds multiplier on Y — the odds
                            # ratio odds(Y|X)/odds(Y|not-X) under "odds"
                            # semantics, the Bayes factor under "lr" (the
                            # gate prompt defines it; calibration.SEMANTICS)
    restatement: bool = False   # X is essentially Y (or its negation) reworded
    addresses_cause: bool = True   # relation text engages the cause X as
                                   # stated (not a weakened/altered version)
    lead_direction: str = ""   # which way the FIRST clause (the mechanism)
                               # pushes Y: "promotes" | "inhibits" |
                               # "unclear" ("" = not asked)
    reasoning: str = ""     # scratchpad; kept last (see note above)


class FactorEstimate(BaseModel):
    """The edge gate's answer under the factors semantics: the two odds
    multipliers the account conveys (answer fields first, see above)."""
    up: float               # odds multiplier on Y when X turns out TRUE
    down: float             # odds multiplier on Y when X turns out FALSE
    restatement: bool = False
    addresses_cause: bool = True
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


class PriorEstimate(BaseModel):
    probability: float      # estimated standalone P(claim true) in [0, 1]
    reasoning: str = ""


class RestatementVerdict(BaseModel):
    """Split-out restatement check (propositions only, no reason text) —
    run on a stronger judge model than the numeric gates."""
    restatement: bool       # X is Y (or its negation/verdict) in disguise
    note: str = ""          # one line naming the shared state of affairs
    reasoning: str = ""


class IndependenceVerdict(BaseModel):
    independent: bool       # the causes stay independent (outcome unsettled)?
    offending: List[str] = []   # ids of a correlated pair/set (when not)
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
    note: str = ""
    reasoning: str = ""


class BlurbIndependence(BaseModel):
    based_on_causes: bool   # does the outcome's baseline blurb rest on,
                            # presuppose, or cite one of its listed causes?
    note: str = ""
    reasoning: str = ""
