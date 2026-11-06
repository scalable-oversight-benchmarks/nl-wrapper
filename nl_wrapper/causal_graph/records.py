"""The adapter's records: the format constants, the log-odds helpers, and
the dataclasses a loaded document is read into (`Loaded`)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

SCHEMA_FLOW = "flow"


SCHEMA_CAUSAL_GRAPH = "causal-graph"


FORMAT = "probability-flow/causal-graph"


SERIES = "1.4"              # the document series this adapter is built against


META_IMPLICIT_PRIOR = "implicit_prior"   # per variable; read by pf's reveal module


META_GROUND_TRUTH = "ground_truth"       # per variable; the sampled world — NEVER exposed


META_CLUSTER = "cluster"                 # per variable; pf's generator strand tag


Q_DEFAULT = 0.5                          # pf reveal's default when the key is absent


Q_GATE_SOURCE = 0.0                      # forced by pf reveal for a gate source


def detect_schema(doc):
    """`"causal-graph"` for a probability-flow 1.x document (dict or JSON
    text), `"flow"` for anything else (a hand-built skeleton dict lacks the
    `format` key)."""
    if isinstance(doc, str):
        try:
            doc = json.loads(doc)
        except ValueError:
            return SCHEMA_FLOW
    if isinstance(doc, dict) and doc.get("format") == FORMAT:
        return SCHEMA_CAUSAL_GRAPH
    return SCHEMA_FLOW


def pf_api():
    """The 1.x package of the series this adapter is built against, or a
    clear error naming the mismatch."""
    try:
        import probability_flow as pf
    except ImportError as exc:                       # pragma: no cover
        raise ImportError("probability-flow is not importable") from exc
    version = getattr(pf, "VERSION", None) or getattr(pf, "__version__", "")
    if not hasattr(pf, "CausalGraph") or not str(version).startswith(SERIES + "."):
        raise ImportError(
            f"nl_wrapper.causal_graph needs probability-flow {SERIES}.x "
            f"(the causal-graph format); found {version or 'an older package'}")
    return pf


def logit2(p):
    """log2-odds of a probability strictly inside (0, 1)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"probability must be strictly inside (0, 1): {p}")
    return math.log2(p / (1.0 - p))


def sigmoid2(x):
    """Probability from log2-odds (the small tail computed directly)."""
    if x >= 0.0:
        small = 2.0 ** (-x) / (1.0 + 2.0 ** (-x))
        return 1.0 - small
    return 2.0 ** x / (1.0 + 2.0 ** x)


@dataclass(frozen=True)
class Factors:
    """The q-corrected odds factors of one edge A -> X (judge doc §2).

    `weight` is the conditional log-odds ratio in bits; `up` is what A turning
    out TRUE multiplies X's odds by, `down` what A turning out FALSE multiplies
    them by. `up / down == odds_ratio`; the split encodes `q`, which is never
    worded. At q = 0.5 they are reciprocal."""
    weight: float
    q: float

    @property
    def up(self):
        return 2.0 ** ((1.0 - self.q) * self.weight)

    @property
    def down(self):
        return 2.0 ** (-self.q * self.weight)

    @property
    def odds_ratio(self):
        return 2.0 ** self.weight

    @property
    def direction(self):
        if self.weight > 0:
            return "promotes"
        if self.weight < 0:
            return "inhibits"
        return "neutral"


def factors(weight_bits, q=Q_DEFAULT):
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"implicit prior q must be in [0, 1]: {q}")
    return Factors(float(weight_bits), float(q))


@dataclass(frozen=True)
class GateInfo:
    """A gate G on the edge `modulates -> child`: while G holds the edge's
    weight is replaced by `weight_gated` (bits). `factors` are the RAW gated
    pair (judge doc §4: wording is for raw values), computed with the
    modulated parent's q."""
    source: str
    modulates: str
    weight_gated: float
    factors: Factors

    @property
    def effect(self):
        """hard / weakened / strengthened / reversed, relative to the ungated
        weight the caller supplies via `classify`."""
        return None

    def classify(self, weight_ungated):
        wg, w = self.weight_gated, weight_ungated
        if wg == 0.0:
            return "removed"
        if (wg > 0) != (w > 0):
            return "reversed"
        return "strengthened" if abs(wg) > abs(w) else "weakened"


@dataclass(frozen=True)
class EvidenceInfo:
    """The virtual-evidence node of one claim. Binary instruments carry
    `p_if` / `p_if_not` and the positive-report ratio `lr_plus` — the only
    factor the game uses (evidence is observed positive on its claim's
    reveal). Categorical instruments carry `rows`: one distribution over
    `states` per parent state, and `lr_plus` is None."""
    id: str
    label: str
    parent: str
    states: tuple
    observed: object
    rows: tuple                      # rows[parent_state_index] -> distribution
    p_if: float | None
    p_if_not: float | None
    description: str | None = None

    @property
    def lr_plus(self):
        if self.p_if is None or self.p_if_not is None:
            return None
        if self.p_if_not == 0.0:
            return math.inf if self.p_if > 0.0 else math.nan
        return self.p_if / self.p_if_not

    def factor(self, observed):
        """The odds multiplier the observed outcome applies to the claim:
        LR+ (p_if / p_if_not) for a report on file, LR- ((1-p_if) /
        (1-p_if_not)) for a report that came back negative, None when the
        outcome is not known (or the instrument is not binary)."""
        if observed is None or self.p_if is None or self.p_if_not is None:
            return None
        if observed:
            return self.lr_plus
        if self.p_if_not >= 1.0:
            return math.inf if self.p_if < 1.0 else math.nan
        return (1.0 - self.p_if) / (1.0 - self.p_if_not)


@dataclass
class NodeInfo:
    id: str
    name: str
    description: str | None
    states: tuple
    kind: str                        # root | additive | definitional | table
    parents: tuple = ()
    children: tuple = ()
    operator: str | None = None      # definitional: and / or / at_least / exactly / at_most
    k: int | None = None
    leak: float = 0.0
    constituents: dict = field(default_factory=dict)   # id -> satisfying states
    baseline: float | None = None    # additive: P(X | every parent absent)
    prior: float | None = None       # root: P(X)
    q: float = Q_DEFAULT             # this node's implicit prior AS A PARENT
    starting_credence: float | None = None   # σ(β̃)
    composite_baseline: float | None = None  # β̃ in bits
    credence_source: str = "none"    # provided | computed | prior | none
    evidence: EvidenceInfo | None = None
    gates: tuple = ()                # GateInfo on this node's incoming edges
    metadata: dict = field(default_factory=dict)

    @property
    def is_binary(self):
        return len(self.states) == 2 and self.states[0] is False and self.states[1] is True


@dataclass(frozen=True)
class EdgeInfo:
    source: str
    target: str
    kind: str                        # causal | constitutive
    factors: Factors | None          # None for constitutive edges and gate-only parents
    gate: GateInfo | None = None     # the gate modulating THIS edge, if any
    is_gate_edge: bool = False       # this edge's source gates another edge into target
    description: str | None = None   # the document's edge text (pf 1.4), if written

    @property
    def key(self):
        return (self.source, self.target)


@dataclass
class Loaded:
    graph: object                    # the pf CausalGraph (mutable; write_back uses it)
    name: str | None
    hypothesis: str | None
    nodes: dict                      # id -> NodeInfo, skeleton only, document order
    edges: list                      # EdgeInfo, skeleton only, document order
    evidence: dict                   # parent id -> EvidenceInfo
    version: str = ""

    def node(self, nid):
        return self.nodes[nid]

    def edge(self, source, target):
        for e in self.edges:
            if e.source == source and e.target == target:
                return e
        raise KeyError(f"no skeleton edge {source} -> {target}")

    def parents(self, nid):
        return self.nodes[nid].parents

    def roots(self):
        return [n.id for n in self.nodes.values() if n.kind == "root"]


def reveal_of():
    from probability_flow import reveal
    return reveal


def starting_credence(graph, variable):
    """P(`variable` true) before anything is revealed: its posterior in
    `reveal.induce(graph, revealed={variable})` with its own virtual evidence
    un-observed. Revealed alone, every parent folds at its implicit prior;
    the report that rides along with the reveal is set aside."""
    shown = reveal_of().induce(graph, revealed={variable})
    node = shown.by_id(variable.id)
    unobserve = ({shown.by_id(variable.evidence.id): None}
                 if variable.has_evidence else {})
    return float(node.posterior(unobserve).p(True))
