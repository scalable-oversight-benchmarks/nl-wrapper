"""Adapter over probability-flow 1.x causal-graph documents.

The ONLY module that touches the 1.x package (`probability_flow.CausalGraph`,
format "probability-flow/causal-graph"). Everything else in nl-wrapper sees the
plain records below; it imports probability-flow lazily, so the rest of the
package runs without it.

What it does (docs/history/cpt-schema-mode-spec.md §4; the numbers:
docs/document-format.md, "The arithmetic behind the numbers"):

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

NUMBER CONTRACT (pf 1.4): edge weights ARE conditional log-odds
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

from .edits import (  # noqa: F401  (the package's API)
    add_link,
    check_document,
    edge_weight,
    full_reveal_credence,
    graph_from_document,
    remove_claim,
    report_rows,
    set_edge_weights,
    set_report_rows,
)
from .reading import (  # noqa: F401  (the package's API)
    load,
    q_of,
)
from .records import (  # noqa: F401  (the package's API)
    FORMAT,
    META_CLUSTER,
    META_GROUND_TRUTH,
    META_IMPLICIT_PRIOR,
    Q_DEFAULT,
    Q_GATE_SOURCE,
    SCHEMA_CAUSAL_GRAPH,
    SCHEMA_FLOW,
    SERIES,
    EdgeInfo,
    EvidenceInfo,
    Factors,
    GateInfo,
    Loaded,
    NodeInfo,
    detect_schema,
    factors,
    logit2,
    pf_api,
    reveal_of,
    sigmoid2,
    starting_credence,
)
from .skeleton import (  # noqa: F401  (the package's API)
    EVIDENCE_OBSERVED,
    EVIDENCE_OBSERVED_POLICIES,
    coerce_skeleton,
    skeleton,
)
from .writing import (  # noqa: F401  (the package's API)
    RENDER_LOCK,
    evidence_name,
    render_png,
    write_back,
)

#
