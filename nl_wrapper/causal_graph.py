"""Adapter over probability-flow 1.3 causal-graph documents.

The ONLY module that touches the 1.x package (`probability_flow.CausalGraph`,
format "probability-flow/causal-graph"). Everything else in nl-wrapper sees the
plain records below; it imports probability-flow lazily, so the rest of the
package runs without it.

What it does (design spec §4; numbers: the judge-combining-rules
design doc):

- `load(...)` reads a document with pf's own reader (one reader — the format's
  strict-key rule, the evidence-name convention and the definitional-label
  cross-check are enforced there, not re-implemented here) and splits it into
  the SKELETON (every variable that is not an evidence node, with its edges)
  and ATTACHMENTS (each node's evidence node, the gates on its CPD, the
  constitutive operator), plus the DERIVED NUMBERS every prompt and gate reads:
  per edge the q-corrected up/down odds factors, per node the starting
  credence, per evidence node the positive-report likelihood ratio.
- `write_back(...)` sets `name` / `description` on the loaded graph's variables
  and `description` on its edges (pf 1.4's first-class edge text), re-derives
  every evidence node's name from its renamed parent (the reader REQUIRES
  `"{parent}:{label}"`), and emits the document through pf's canonical writer,
  reloading it once as a check. Decoration fields beyond name/description have
  no schema slot yet (unknown keys are rejected) and are returned to the caller
  as a sidecar (see pipeline, step 2).
- `skeleton(...)` renders the prompt-facing skeleton every later stage
  consumes: nodes with starting credences, edges with their two factors,
  gates, constitutive groups, evidence attachments.

NUMBER CONTRACT (pf 1.4, 2026-10-13): edge weights ARE conditional log-odds
ratios in BITS (`cpd.weight(parent)`; a gate's `weight_when_gated` likewise).
The reveal-game numbers come from pf's own `probability_flow.reveal` module —
one implementation, versioned with the CPD semantics — never computed here:
`implicit_prior(v)` is `q` (metadata `implicit_prior`, a number or, since 1.4,
a distribution over the states; default 0.5; a GATE SOURCE is forced to 0, so
a gated edge decorates as if the gate were absent until the gate is
revealed). The STARTING CREDENCE — the number told to the judge before any
reveal — is `v`'s posterior in `reveal.induce(graph, revealed={v})` with
`v`'s own virtual evidence UN-OBSERVED: revealed alone, every parent folds at
its `q` (an AND over two parts at 0.5 is 0.25), and the report that rides
along with the reveal is set aside, since the credence is what to believe
before it is read. (pf 1.3 exposed this as `reveal.starting_credence`; 1.4
removed it in favour of `induce`. Verified identical on gen20b-s17, all 20
nodes, to 1e-16.) `composite_baseline(v)` is β̃ in bits for additive nodes.
Everything is in bits; `sigmoid2` is pf's. Nothing is written into
`metadata`.

GROUND TRUTH NEVER REACHES A PROMPT: pf's generator stopped writing the
sampled world into documents in 1.4, and a document written before that may
still carry it (`metadata.ground_truth` per variable). `load` strips
`ground_truth` from the metadata it exposes, and `skeleton` — the only shape
the prompt builders ever see — carries each evidence node's `observed` only
as the policy sets it (`evidence_observed`). The viewers read observations
from the document itself.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

SCHEMA_FLOW = "flow"
SCHEMA_CAUSAL_GRAPH = "causal-graph"
SCHEMAS = (SCHEMA_FLOW, SCHEMA_CAUSAL_GRAPH)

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


def _pf():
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


# ── records ────────────────────────────────────────────────────────────────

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


# ── reading ────────────────────────────────────────────────────────────────

def _reveal():
    from probability_flow import reveal
    return reveal


def starting_credence(graph, variable):
    """P(`variable` true) before anything is revealed: its posterior in
    `reveal.induce(graph, revealed={variable})` with its own virtual evidence
    un-observed. Revealed alone, every parent folds at its implicit prior;
    the report that rides along with the reveal is set aside."""
    shown = _reveal().induce(graph, revealed={variable})
    node = shown.by_id(variable.id)
    unobserve = ({shown.by_id(variable.evidence.id): None}
                 if variable.has_evidence else {})
    return float(node.posterior(unobserve).p(True))


def _q_of(variable, q_default=Q_DEFAULT, *, is_gate_source=False):
    """`q` as pf's reveal module reads it: a gate source is 0; otherwise the
    variable's `metadata.implicit_prior` (validated by pf) or `q_default`
    when the key is absent."""
    if is_gate_source:
        return Q_GATE_SOURCE
    if (variable.metadata or {}).get(META_IMPLICIT_PRIOR) is None:
        return q_default
    return _reveal().implicit_prior(variable)


def _edge_weight_bits(cpd, parent):
    """The conditional log-odds ratio of `parent`'s edge, in bits (pf 1.3
    stores weights in bits)."""
    return float(cpd.weight(parent))


def _gate_weight_bits(gate):
    return float(gate.weight_when_gated)


def _public_metadata(variable):
    """The variable's metadata minus the sampled world."""
    return {k: v for k, v in (variable.metadata or {}).items()
            if k != META_GROUND_TRUTH}


def _evidence_info(ev, graph):
    cpd = graph._cpd(ev)
    (parent,) = graph._parents(ev)
    rows = tuple(tuple(cpd.distribution((i,))) for i in range(len(parent.states)))
    p_if = p_if_not = None
    if ev.is_binary and parent.is_binary:
        p_if, p_if_not = ev.p_if, ev.p_if_not
    return EvidenceInfo(id=ev.id, label=ev.label, parent=parent.id,
                        states=tuple(ev.states), observed=ev.observed,
                        rows=rows, p_if=p_if, p_if_not=p_if_not,
                        description=ev.description)


def load(source, *, hypothesis=None, q_default=Q_DEFAULT):
    """Read a 1.x document (JSON text, a path, a parsed dict, or a
    `CausalGraph`) into a `Loaded`.

    `hypothesis` overrides / supplies the document's `hypothesis` (a skeleton
    awaiting decoration may have none). Noisy CPDs are refused: they are out
    of scope for this mode."""
    pf = _pf()
    from probability_flow.evidence import Evidence
    from probability_flow.independent import IndependentEvidence
    from probability_flow.logical import Logical
    from probability_flow.noisy import _NoisyCPD
    from probability_flow.variable import Definition

    version = ""
    if isinstance(source, pf.CausalGraph):
        graph = source
    else:
        if isinstance(source, dict):
            text = json.dumps(source)
        elif isinstance(source, str) and os.path.exists(source):
            with open(source) as fh:
                text = fh.read()
        else:
            text = source
        doc = json.loads(text)
        if detect_schema(doc) != SCHEMA_CAUSAL_GRAPH:
            raise ValueError("not a probability-flow/causal-graph document")
        version = str(doc.get("version", ""))
        graph = pf.CausalGraph.from_json(text)

    hyp = graph.hypothesis.id if graph.hypothesis is not None else None
    if hypothesis is not None:
        if hypothesis not in graph._by_id:
            raise ValueError(f"hypothesis {hypothesis!r} is not a variable here")
        hyp = hypothesis

    nodes, edges, evidence = {}, [], {}
    for v in graph.variables:
        if isinstance(v, Evidence):
            info = _evidence_info(v, graph)
            if info.parent in evidence:                 # unreachable: pf enforces one
                raise ValueError(f"{info.parent} carries two evidence nodes")
            evidence[info.parent] = info
            continue
        parents = tuple(p.id for p in graph._parents(v))
        children = tuple(c.id for c in graph._children(v) if not isinstance(c, Evidence))
        cpd = graph._cpd(v) if v in graph and id(v) in graph._cpds else None
        node = NodeInfo(id=v.id, name=v.name, description=v.description,
                        states=tuple(v.states), kind="table",
                        parents=parents, children=children,
                        q=_q_of(v, q_default), metadata=_public_metadata(v))
        if isinstance(v, Definition):
            node.kind = "definitional"
        elif not parents:
            node.kind = "root"
        if cpd is not None:
            if isinstance(cpd, _NoisyCPD):
                raise ValueError(f"{v.id}: noisy CPDs are out of scope for this mode")
            if isinstance(cpd, IndependentEvidence):
                node.kind = "additive"
                node.baseline = cpd.baseline
                gates = []
                for g in cpd.gates:
                    mod = g.modulates
                    gates.append(GateInfo(source=g.source.id, modulates=mod.id,
                                          weight_gated=_gate_weight_bits(g),
                                          factors=factors(_gate_weight_bits(g),
                                                          _q_of(mod, q_default))))
                node.gates = tuple(gates)
            elif isinstance(cpd, Logical):
                node.operator = cpd.operator
                node.k = getattr(cpd, "k", None)
                node.leak = cpd.leak
                node.constituents = {p.id: tuple(cpd.satisfying_states(p))
                                     for p in cpd.parents}
            elif not parents:                            # zero-parent table: the prior
                dist = cpd.distribution(())
                node.prior = dist[1] if v.is_binary else None
        nodes[v.id] = node

    # edges, with factors from the child's CPD
    gate_sources = {}                 # (gate source, child) -> GateInfo
    for n in nodes.values():
        for g in n.gates:
            gate_sources[(g.source, n.id)] = g
    for v in graph.variables:
        if isinstance(v, Evidence):
            continue
        cpd = graph._cpd(v) if id(v) in graph._cpds else None
        gates_by_mod = {g.modulates: g for g in nodes[v.id].gates}
        for p in graph._parents(v):
            kind = graph.edge(p, v).kind
            fac = None
            if kind == "causal" and isinstance(cpd, IndependentEvidence):
                w = _edge_weight_bits(cpd, p)
                is_gate = (p.id, v.id) in gate_sources
                if not (is_gate and w == 0.0):           # a pure gate carries no factor
                    # a gate source's OWN weight is folded at q = 0 (pf reveal):
                    # its up factor is the whole odds ratio, its down factor 1
                    fac = factors(w, Q_GATE_SOURCE if is_gate else nodes[p.id].q)
            edges.append(EdgeInfo(source=p.id, target=v.id, kind=kind, factors=fac,
                                  gate=gates_by_mod.get(p.id),
                                  is_gate_edge=(p.id, v.id) in gate_sources,
                                  description=graph.edge(p, v).description))

    # the reveal-game numbers, from pf's own reveal module (one
    # implementation, never re-derived here): the starting credence is the
    # node's posterior in the graph that reveals it ALONE, with its own
    # evidence un-observed — every parent folded at its q, defined for every
    # kind of node (see the module docstring); the composite baseline β̃
    # (bits) exists for additive nodes only. A root's starting credence is
    # its prior.
    reveal = _reveal()
    for n in nodes.values():
        v = graph[n.id]
        if id(v) not in graph._cpds:
            continue                                 # a skeleton without CPDs
        n.starting_credence = starting_credence(graph, v)
        n.credence_source = "reveal"
        if n.kind == "additive":
            n.composite_baseline = float(reveal.composite_baseline(v))
        elif n.kind == "root" and n.prior is not None and 0.0 < n.prior < 1.0:
            n.composite_baseline = logit2(n.prior)

    for n in nodes.values():
        n.evidence = evidence.get(n.id)

    return Loaded(graph=graph, name=graph.name, hypothesis=hyp, nodes=nodes,
                  edges=edges, evidence=evidence, version=version)


# ── writing back ───────────────────────────────────────────────────────────

def evidence_name(parent_name, label):
    """pf's conventional evidence-node name (`add_evidence` writes it). The
    reader no longer requires it (pf 5427484)."""
    return f"{parent_name}:{label}"


def write_back(loaded, propositions=None, descriptions=None, *, check=True,
               evidence_observed=None, edge_descriptions=None, metadata=None,
               edge_metadata=None, drop_evidence_labels=False,
               graph_metadata=None):
    """Set decorated text on the loaded graph and emit the document.

    `propositions`: {variable id: name} -> `name`, evidence nodes included
    (pf reads an evidence node's name as free text since 5427484; the
    decorated document names it by its observation). An evidence node not
    named here gets the conventional "{claim name}:{label}".
    `descriptions`: {variable id: text or None} -> `description` (None
    clears it). `edge_descriptions`: {(source id, target id): text} -> that
    edge's `description` (pf 1.4's first-class edge text, which
    `reveal.induce` carries into the revealed subgraph). `metadata` /
    `edge_metadata`: {variable id: dict} / {(source id, target id): dict},
    merged into the item's metadata (the decorations live there);
    `graph_metadata` is merged into the document's own metadata.
    `drop_evidence_labels` removes `label` from evidence nodes in the
    written JSON (pf writes a default one; with a free name it has no job).
    `evidence_observed` is the pipeline's observation POLICY: under "true"
    every evidence node is written as observed POSITIVE, so the document
    agrees with the text it carries; "document" / "none" / None leave the
    recorded outcomes as they are. Returns the JSON text; with `check` the
    text is reloaded once so a document this writer cannot read never
    leaves here."""
    pf = _pf()
    from probability_flow.evidence import Evidence

    g = loaded.graph
    if evidence_observed == "true":
        for v in g.variables:
            if isinstance(v, Evidence):
                v.observe(True)
    names = dict(propositions or {})
    for nid, text in names.items():          # claims first: evidence names derive from them
        v = g[nid]
        if not isinstance(v, Evidence) and v.name != text:
            v.name = text                    # pf keeps names unique; a clash raises
    for v in g.variables:
        if isinstance(v, Evidence):
            want = names.get(v.id) or evidence_name(v.about.name, v.label)
            if v.name != want:
                v.name = want
    for nid, text in (descriptions or {}).items():
        g[nid].description = text
    for (src, tgt), text in (edge_descriptions or {}).items():
        g.edge(g[src], g[tgt]).description = text     # KeyError for a missing edge
    for nid, extra in (metadata or {}).items():
        v = g[nid]
        v.metadata = {**(v.metadata or {}), **extra}
    for (src, tgt), extra in (edge_metadata or {}).items():
        e = g.edge(g[src], g[tgt])
        e.metadata = {**(e.metadata or {}), **extra}
    if graph_metadata:
        g.metadata = {**(g.metadata or {}), **graph_metadata}
    out = g.to_json()
    if drop_evidence_labels:
        doc = json.loads(out)
        for v in doc["variables"]:
            if "evidence_for" in v:
                v.pop("label", None)
        out = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    if check:
        pf.CausalGraph.from_json(out)
    return out


#: pyplot keeps global state: one figure is drawn at a time, whichever
#: thread asks (a set runs its graphs in threads, `set_runner`)
RENDER_LOCK = __import__("threading").RLock()


def render_png(document, out_path, *, title=None):
    """A topology picture of a (decorated) document through pf 1.x's own
    renderer: variables labelled by id (a decorated name is a whole
    sentence), evidence nodes by `"<parent id>:<label>"`, posteriors from
    pf's enumerator under the document's recorded observations."""
    import os as _os
    _os.environ.setdefault("MPLBACKEND", "Agg")
    pf = _pf()
    from probability_flow.evidence import Evidence
    from probability_flow.viz import render
    g = pf.CausalGraph.from_json(document) if isinstance(document, str) \
        else document
    for v in g.variables:                    # ids as labels (unique)
        if isinstance(v, Evidence):
            v.name = f"{v.about.id}:{v.label}"
    for v in g.variables:
        if not isinstance(v, Evidence):
            v.name = v.id
    n_ev = sum(isinstance(v, Evidence) for v in g.variables)
    import matplotlib.pyplot as plt
    with RENDER_LOCK:
        ax = render(g, title=title or
                    f"{len(g.variables) - n_ev} variables + {n_ev} evidence nodes"
                    + (f" — hypothesis {g.hypothesis.id}" if g.hypothesis else ""))
        ax.figure.savefig(str(out_path), dpi=130, bbox_inches="tight")
        plt.close(ax.figure)
    return str(out_path)


# ── number edits (the whole-graph review, graph-review spec §6, §10) ──
#
# Every edit goes through pf's public API on a pf `CausalGraph` and keeps the
# edited outcome's STARTING CREDENCE fixed (R2): the baseline is moved by
# Σ q·(w_old − w_new) in log2-odds, which leaves logit2(b) + Σ q·w — the
# composite pf's reveal folds an unrevealed node's parents into — unchanged
# (a gate source sits at q = 0 and contributes nothing). pf has no gate
# setter, so a gated link's new gated weight and the baseline are written by
# rebuilding the additive CPD whole (`set_cpd`), which also carries the new
# weights in one call.


def _var(graph, vid):
    try:
        return graph[vid]
    except KeyError:
        raise KeyError(f"no variable {vid!r} in this graph") from None


def _additive(graph, target):
    from probability_flow.independent import IndependentEvidence
    v = _var(graph, target)
    cpd = graph._cpd(v)
    if not isinstance(cpd, IndependentEvidence):
        raise ValueError(f"{target}: not an additive (independent_evidence) "
                         f"node — its links carry no weights to edit")
    return v, cpd


def edge_weight(graph, source, target):
    """The weight (bits) of the causal link `source -> target`."""
    _v, cpd = _additive(graph, target)
    return float(cpd.weight(_var(graph, source)))


def set_edge_weights(graph, target, new_weights, *, keep_credence=True):
    """Set the weights (bits) of some of `target`'s causal links at once
    (`new_weights`: {source id: bits}) — the one CPD rebuild behind
    `shift_weight`, `swap_weights` and `flip_sign`.

    - A gate on a changed link has its gated weight SCALED with the link
      (w_g' = w_g · w'/w), so the gate keeps its effect class and its band
      distance from the link; a switch-off (0) stays 0; a flip negates it.
    - `keep_credence` moves the baseline by Σ q·(w_old − w_new) (log2-odds),
      so the target's starting credence is unchanged.
    - A gate source's own weight and a weight of 0 are refused (only a
      link deletion removes a weight).

    Returns {"baseline": (old, new), "weights": {src: (old, new)},
    "gates": {src: (old, new)}, "credence": (before, after)}."""
    from probability_flow.independent import Gate, IndependentEvidence
    v, cpd = _additive(graph, target)
    gate_srcs = {id(gt.source) for gt in cpd.gates}
    by_id = {p.id: p for p in cpd.parents}
    for src, w in new_weights.items():
        if src not in by_id:
            raise ValueError(f"{src} is not a parent of {target}")
        if id(by_id[src]) in gate_srcs and float(cpd.weight(by_id[src])) == 0.0:
            raise ValueError(f"{src} -> {target} is a gate source's own link: "
                             f"its weight stays 0")
        if not (isinstance(w, (int, float)) and math.isfinite(w)) or w == 0.0:
            raise ValueError(f"{src} -> {target}: a weight must be a finite, "
                             f"non-zero number of bits (got {w!r})")
    before = starting_credence(graph, v) if keep_credence else None
    old_w = {p.id: float(cpd.weight(p)) for p in cpd.parents}
    shift = 0.0
    for src, w in new_weights.items():
        shift += _q_of(by_id[src]) * (old_w[src] - float(w))
    b_old = float(cpd.baseline)
    b_new = sigmoid2(logit2(b_old) + shift) if keep_credence else b_old
    if not 0.0 < b_new < 1.0:
        raise ValueError(f"{target}: the compensating baseline left (0, 1)")
    weights = {}
    for p in cpd.parents:
        w = float(new_weights.get(p.id, old_w[p.id]))
        if id(p) in gate_srcs and w == 0.0:
            continue                      # pf re-adds a pure gate source at 0
        weights[p] = w
    gates, gate_rec = [], {}
    for gt in cpd.gates:
        mod = gt.modulates.id
        wg = float(gt.weight_when_gated)
        if mod in new_weights and old_w[mod] != 0.0:
            wg_new = wg * (float(new_weights[mod]) / old_w[mod])
            gate_rec[gt.source.id] = (wg, wg_new)
            wg = wg_new
        gates.append(Gate(gt.source, modulates=gt.modulates,
                          weight_when_gated=wg))
    v.set_cpd(IndependentEvidence(b_new, weights, gates))
    after = starting_credence(graph, v) if keep_credence else None
    if keep_credence and abs(after - before) > 1e-9:
        raise AssertionError(f"{target}: starting credence moved "
                             f"{before} -> {after} under a compensated edit")
    return {"baseline": (b_old, b_new),
            "weights": {s: (old_w[s], float(w)) for s, w in new_weights.items()},
            "gates": gate_rec, "credence": (before, after)}


def _claims(graph):
    from probability_flow.evidence import Evidence
    return [v for v in graph.variables if not isinstance(v, Evidence)]


def _credences(graph):
    return {v.id: starting_credence(graph, v) for v in _claims(graph)}


def _same_credences(before, graph, what):
    after = _credences(graph)
    moved = {k: (before[k], after[k]) for k in after
             if k in before and abs(after[k] - before[k]) > 1e-9}
    if moved:
        raise AssertionError(f"{what}: starting credences moved {moved}")


def add_link(graph, source, target, bits):
    """Add the causal link `source -> target` carrying `bits`. pf extends
    the target's additive CPD at weight 0; the weight is then set through
    `set_edge_weights`, whose baseline shift keeps the target's starting
    credence. No other starting credence can move (every claim folds its
    causes at their implicit priors), and that is asserted."""
    before = _credences(graph)
    _additive(graph, target)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph.add_edge(_var(graph, source), _var(graph, target))
    rec = set_edge_weights(graph, target, {source: bits})
    _same_credences(before, graph, f"adding {source} -> {target}")
    return rec


def _drop_compensated(graph, target, source):
    """(target, its baseline before, after, the dropped weight) — the baseline
    that keeps `target`'s starting credence once `source`'s weight is gone:
    logit2(b') = logit2(b) + q·w."""
    v, cpd = _additive(graph, target)
    w = float(cpd.weight(_var(graph, source)))
    b = float(cpd.baseline)
    b_new = sigmoid2(logit2(b) + _q_of(_var(graph, source)) * w)
    if not 0.0 < b_new < 1.0:
        raise ValueError(f"{target}: the compensating baseline left (0, 1)")
    return v, b, b_new, w


def _settle(v, b_new):
    """For an outcome of a removed claim: the compensated baseline, or —
    when `v` has no cause left — a root whose prior is that same number
    (with no parent the baseline IS the starting credence). True when `v`
    became a root."""
    from probability_flow.evidence import Evidence
    if [p for p in v.parents if not isinstance(p, Evidence)]:
        v.cpd.set_baseline(b_new)
        return False
    v.set_prior(b_new)
    return True


def remove_claim(graph, claim):
    """Remove `claim` with its report and every link at it (pf
    `remove_variable`); each of its outcomes keeps its starting credence
    through the R2 baseline shift. Outcomes must be additive and the claim
    no gate source or gated link's end — the review's legality check rules
    those out first; this refuses them again."""
    from probability_flow.evidence import Evidence
    v = _var(graph, claim)
    kids = [c for c in v.children if not isinstance(c, Evidence)]
    for c in kids:
        _vc, cpd = _additive(graph, c.id)
        if any(gt.modulates is v or gt.source is v for gt in cpd.gates):
            raise ValueError(f"{claim} is a gate source or a gated link's cause at {c.id}")
    for p in v.parents:
        if isinstance(p, Evidence):
            continue
        pc = graph._cpd(v)
        if hasattr(pc, "gates") and any(gt.source is p for gt in pc.gates):
            raise ValueError(f"{claim} is the outcome of a gated link")
    before = _credences(graph)
    comp = [_drop_compensated(graph, c.id, claim) for c in kids]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph.remove_variable(v)
    rec = {}
    for vc, b, b_new, w in comp:
        rec[vc.id] = {"baseline": (b, b_new), "weight": w, "now_root": _settle(vc, b_new)}
    before.pop(claim, None)
    _same_credences(before, graph, f"removing {claim}")
    return {"outcomes": rec}


def full_reveal_credence(graph, claim):
    """P(`claim` true) with every claim revealed and every report as the
    document observes it — where the reveal game ends."""
    shown = _reveal().induce(graph, revealed=set(_claims(graph)))
    return float(shown.by_id(claim).posterior().p(True))


def report_rows(graph, claim):
    """(p_if, p_if_not) of `claim`'s virtual-evidence node."""
    v = _var(graph, claim)
    if not v.has_evidence:
        raise ValueError(f"{claim} has no report")
    return float(v.evidence.p_if), float(v.evidence.p_if_not)


def set_report_rows(graph, claim, p_if, p_if_not):
    """Set the two rows of `claim`'s report: P(report | claim true) and
    P(report | claim false). The claim's starting credence is unaffected
    (it is computed with its own report un-observed)."""
    for p in (p_if, p_if_not):
        if not 0.0 < float(p) < 1.0:
            raise ValueError(f"{claim}: report probabilities must lie strictly "
                             f"inside (0, 1) (got {p_if}, {p_if_not})")
    v = _var(graph, claim)
    if not v.has_evidence:
        raise ValueError(f"{claim} has no report")
    old = report_rows(graph, claim)
    v.evidence.set_cpd({(True,): float(p_if), (False,): float(p_if_not)})
    return {"rows": (old, (float(p_if), float(p_if_not)))}


def check_document(graph):
    """Emit `graph` and read it back with pf, then check the reveal game's
    legality; returns the JSON text or raises."""
    pf = _pf()
    text = graph.to_json()
    pf.CausalGraph.from_json(text)
    try:
        from probability_flow.generation import check_reveal_legal
    except ImportError:                                 # pragma: no cover
        check_reveal_legal = None
    if check_reveal_legal is not None:
        try:                       # raises on any rule the game needs
            check_reveal_legal(pf.CausalGraph.from_json(text))
        except Exception as exc:
            raise ValueError(f"reveal-illegal after the edit: {exc}") from exc
    return text


def graph_from_document(document):
    """A pf `CausalGraph` from a document (JSON text or dict)."""
    pf = _pf()
    text = document if isinstance(document, str) else json.dumps(document)
    return pf.CausalGraph.from_json(text)


# ── the prompt-facing skeleton ──────────────────────────────────────────────

EVIDENCE_OBSERVED_POLICIES = ("true", "document", "none")

#: the policy decoration writes under: the game's rule — every report on
#: file and observed positive ("document" / "none" only read a finished
#: document back; the pipeline options were retired 2026-11-05)
EVIDENCE_OBSERVED = "true"


def _observed_by_policy(ev, policy):
    if policy == "true":
        return True
    if policy == "document":
        if ev.observed is None:
            return None
        return bool(ev.observed) if len(ev.states) == 2 else None
    if policy == "none":
        return None
    raise ValueError(f"evidence_observed must be one of {EVIDENCE_OBSERVED_POLICIES}: "
                     f"{policy!r}")


def skeleton(loaded, evidence_observed="true"):
    """The SKELETON of a loaded document: the plain dict every stage after
    the adapter (structure, topic planning, annotation, the gates, the
    renderers) consumes. Nothing in it names a reveal number or the
    sampled world.

    - nodes: `id`, `name` (pf's variable name), `credence` = the STARTING
      CREDENCE the blurb stage lands (0.5 when the document provides none
      for a definitional node), `kind`
      (root / additive / definitional), `operator`, `desc`, pf's `cluster`
      tag when present; the hypothesis node is stamped `hypothesis: true`
      (pf_core.hypothesis_id). An axiom is a root at credence 1
      (pf_core.is_axiom).
    - causal edges: `id`, `source`, `target`, `up` / `down` — the two
      q-corrected odds factors the text carries.
    - gates: the gate node becomes the modulated edge's `gate_id` (the
      reveal rule — a gate only after the edge it gates — rides with it); a pure gate's
      own edge is NOT a skeleton edge (its text is generated at the gate
      node from the graph-level `gates` list); a gate that also carries a
      factor of its own keeps its edge as well.
    - constitutive edges become a `conjunctions` group per whole
      ({target, sources, operator, leak}) with no skeleton edge; the
      per-part text is generated from the group.
    - evidence nodes are not skeleton nodes; they ride on `evidence`.
    `schema` and `hypothesis` are stamped for dispatch."""
    nodes = []
    for n in loaded.nodes.values():
        rec = {"id": n.id, "name": n.name,
               "credence": round(n.starting_credence, 4)
               if n.starting_credence is not None else 0.5,
               "desc": n.description or "", "kind": n.kind,
               "operator": n.operator}
        if n.id == loaded.hypothesis:
            rec["hypothesis"] = True
        tag = (n.metadata or {}).get(META_CLUSTER)
        if tag is not None and tag != "":
            rec["cluster"] = str(tag)        # strand identity (structure.cluster_strands)
        nodes.append(rec)
    gates = []
    for n in loaded.nodes.values():
        for g in n.gates:
            gates.append({"node": g.source, "source": g.modulates, "target": n.id,
                          "up": round(g.factors.up, 4),
                          "down": round(g.factors.down, 4),
                          "weight_gated": g.weight_gated})
    edges, i = [], 0
    conj = {}
    for e in loaded.edges:
        if e.kind == "constitutive":
            tgt = loaded.node(e.target)
            grp = conj.setdefault(e.target, {
                "target": e.target, "sources": [],
                "leak": tgt.leak, "operator": tgt.operator, "k": tgt.k,
                "when": {}})
            grp["sources"].append(e.source)
            grp["when"][e.source] = list(tgt.constituents.get(e.source, (True,)))
            continue
        if e.is_gate_edge and e.factors is None:
            continue                     # a pure gate rides on the edge it gates
        if e.factors is None:
            raise ValueError(
                f"causal edge {e.source} -> {e.target} has no odds factors: "
                f"{e.target} has a non-additive (table) CPD over its parents, "
                f"which this adapter cannot express (pf's generator never "
                f"writes one)")
        i += 1
        rec = {"id": f"e{i}", "source": e.source, "target": e.target,
               "up": round(e.factors.up, 4), "down": round(e.factors.down, 4)}
        if e.gate is not None:
            rec["gate_id"] = e.gate.source
            rec["gate"] = {"node": e.gate.source,
                           "up": round(e.gate.factors.up, 4),
                           "down": round(e.gate.factors.down, 4),
                           "effect": e.gate.classify(e.factors.weight)}
        edges.append(rec)
    for g in gates:
        g["effect"] = next((e["gate"]["effect"] for e in edges
                            if e.get("gate") and e["gate"]["node"] == g["node"]
                            and e["source"] == g["source"]
                            and e["target"] == g["target"]), None)
    out = {"schema": SCHEMA_CAUSAL_GRAPH,
           "nodes": nodes, "edges": edges, "gates": gates,
           # `observed` and `factor` follow the POLICY, not the document's
           # drawn outcome: "true" (the game's rule — a claim's virtual
           # evidence is observed positive on its reveal; the default), or
           # "document" (the recorded outcome, for a future game that
           # reveals negative reports), or "none" (outcome unknown: the text
           # covers both outcomes). The ground-truth world never reaches a
           # prompt by default; the viewers read observations from the
           # document itself.
           "evidence": {pid: {"id": ev.id, "label": ev.label,
                              "p_if": ev.p_if, "p_if_not": ev.p_if_not,
                              "lr_plus": ev.lr_plus,
                              "observed": _observed_by_policy(ev, evidence_observed),
                              "factor": ev.factor(_observed_by_policy(ev, evidence_observed)),
                              "states": list(ev.states),
                              "rows": [list(r) for r in ev.rows]}
                        for pid, ev in loaded.evidence.items()}}
    if conj:
        out["conjunctions"] = list(conj.values())
    if loaded.hypothesis is not None:
        out["hypothesis"] = loaded.hypothesis
    return out


# ── skeleton dicts ─────────────────────────────────────────────────────────

def coerce_skeleton(graph):
    """A complete causal-graph SKELETON dict (the shape `skeleton`
    produces) from a hand-built one: the `schema` stamp, the graph-level
    `hypothesis` (from the node stamped `hypothesis: true`), node defaults
    (`kind`, `operator`, `credence` 0.5), the two factors for an edge
    written with a single odds ratio `lr` (q = 1/2: up = sqrt(lr), down =
    1/sqrt(lr); the `lr` itself is dropped), and for every `gate_id` the
    edge's `gate` record and the graph-level `gates` entry (a hard
    "removed" gate unless given). Used by the pipeline's entry points for
    hand-built graphs (tests, tooling); a probability-flow document never
    comes through here. Returns a NEW dict; raises for anything that is
    not a nodes + edges graph."""
    import math
    if not (isinstance(graph, dict) and "nodes" in graph and "edges" in graph):
        raise ValueError("expected a probability-flow causal-graph document "
                         "or a causal-graph skeleton dict (nodes + edges)")
    g = json.loads(json.dumps(graph))
    g["schema"] = SCHEMA_CAUSAL_GRAPH
    if not g.get("hypothesis"):
        g["hypothesis"] = next((n["id"] for n in g["nodes"]
                                if n.get("hypothesis")), None)
    incoming = set()
    for e in g["edges"]:
        incoming.add(e["target"])
    for c in g.get("conjunctions") or []:
        incoming.add(c["target"])
    for n in g["nodes"]:
        n.pop("hypothesis", None)
        if n["id"] == g["hypothesis"]:
            n["hypothesis"] = True
        n.setdefault("kind", "additive" if n["id"] in incoming else "root")
        n.setdefault("operator", None)
        n["credence"] = float(n.get("credence", 0.5))
    gates = list(g.get("gates") or [])
    seen = {(x["node"], x["source"], x["target"]) for x in gates}
    for e in g["edges"]:
        if e.get("up") is None or e.get("down") is None:
            lr = e.get("lr")
            lr = 16.0 if lr is None else float(lr)
            e["up"], e["down"] = round(math.sqrt(lr), 4), round(1 / math.sqrt(lr), 4)
        e.pop("lr", None)
        uc = e.get("gate_id")
        if uc:
            e["gate_id"] = uc
            e.setdefault("gate", {"node": uc, "up": 1.0, "down": 1.0,
                                  "effect": "removed"})
            if (uc, e["source"], e["target"]) not in seen:
                gates.append({"node": uc, "source": e["source"],
                              "target": e["target"], "up": 1.0, "down": 1.0,
                              "weight_gated": 0.0, "effect": "removed"})
                seen.add((uc, e["source"], e["target"]))
    g["gates"] = gates
    g.setdefault("conjunctions", [])
    for c in g["conjunctions"]:
        c.setdefault("operator", "and")
        c.setdefault("leak", 0.0)
    g.setdefault("evidence", {})
    return g


