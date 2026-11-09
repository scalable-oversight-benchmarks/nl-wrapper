"""Stage 2's writers' answer schemas: claims, link texts, credence
texts, reports, gate texts and part texts."""
from typing import List

from pydantic import BaseModel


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


