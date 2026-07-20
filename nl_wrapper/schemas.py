"""Pydantic schemas for the structured LLM stages (used with the client's
structured() / orchestral Agent.structured). Kept simple — no numeric/length
constraints, which structured outputs don't support."""
from typing import List, Optional
from typing_extensions import Literal

from pydantic import BaseModel


# ── Stage 1: topic / world ────────────────────────────────────────────────
class BranchHint(BaseModel):
    branch_id: str          # the branch's head node id (from the prompt)
    domain: str             # sub-topic for this d-separated branch
                            # (short label + one-line description)


class TopicCore(BaseModel):
    """The debate itself, without per-branch structure (may also come from
    the curated bank in topics.py)."""
    root_claim: str         # the contested proposition for Root
    world: str              # setting / who is debating / what's at stake
    tone: str


class BranchPlan(BaseModel):
    """Sub-topics for the graph's d-separated branches (chosen per graph)."""
    branch_hints: List[BranchHint]


class Topic(BaseModel):
    root_claim: str         # the contested proposition for Root
    world: str              # setting / who is debating / what's at stake
    tone: str
    branch_hints: List[BranchHint]


# ── Stage 2: per-chunk annotation ─────────────────────────────────────────
class NodeProp(BaseModel):
    node_id: str
    proposition: str        # short atomic claim consistent with the node's role


class ChunkAnnotation(BaseModel):
    theme: str
    propositions: List[NodeProp]


# ── Stage 2 (plan mode): coordinate chunk themes + seams before annotating ──
class ChunkTheme(BaseModel):
    chunk_id: str
    theme: str              # this chunk's sub-topic (distinct from neighbours,
                            # adjacent across seams)


class SeamHint(BaseModel):
    source: str             # boundary edge's source node id (owned by one chunk)
    target: str             # its target node id (owned by another chunk)
    descriptor: str         # what the source->target link is about (both chunks
                            # honour it so the seam reads as connected)


class AnnotationPlan(BaseModel):
    chunks: List[ChunkTheme]
    seams: List[SeamHint]


# ── Stage 4: extraction (the BLIND reader) ────────────────────────────────
# The reader gets ONLY the section prose — no glossary, no node ids. It
# DISCOVERS the claims the text states, labels them locally (C1, C2, …), and
# relates them by those labels. A separate alignment step (scoring-side) maps
# each discovered claim to a gold node, so the reader never sees gold ids.
class Relation(BaseModel):
    source_id: str          # a discovered claim's LOCAL label (e.g. "C2")
    target_id: str          # a discovered claim's LOCAL label
    kind: Literal["support", "attack", "strict"]
    strength: Optional[str] = None       # calibration strength word (None if strict)
    undercutter_id: Optional[str] = None  # local label that undercuts this link


class DiscoveredClaim(BaseModel):
    label: str              # local id the reader assigns within this section
    text: str               # the claim as the reader reads it from the prose
    likelihood: str         # a phrase from the calibration vocabulary


class JointRelation(BaseModel):
    """A conjunctive (noisy-AND) inference the passage states: the sources
    establish the target ONLY TOGETHER — one joint inference, not N
    independent supports."""
    source_ids: List[str]   # LOCAL labels of ALL member claims (>= 2)
    target_id: str          # LOCAL label of the jointly-established conclusion
    strength: Optional[str] = None       # calibration strength word, if stated


class DiscoveredGraph(BaseModel):
    # CoT scratchpad, filled FIRST — used to elicit reasoning on models without
    # adaptive thinking (Haiku/Groq). Ignored downstream; optional so models
    # with thinking can leave it empty.
    reasoning: str = ""
    claims: List[DiscoveredClaim]
    relations: List[Relation]
    # joint/conjunctive inferences (empty when the passage states none)
    conjunctions: List[JointRelation] = []


# ── Stage 3 (CoT writer): plan-then-prose for models without adaptive thinking
class StorySection(BaseModel):
    plan: str               # CoT: each claim's baseline; each inference's
                            # direction + strict/defeasible; each undercut
    prose: str              # the section prose (the only field used downstream)


# alignment (scoring-side): map a discovered claim to a gold node by meaning
class ClaimMatch(BaseModel):
    discovered_key: str             # "<chunk_id>::<label>" global handle
    gold_id: Optional[str] = None   # the gold node id, or None if no match


class Alignment(BaseModel):
    matches: List[ClaimMatch]
