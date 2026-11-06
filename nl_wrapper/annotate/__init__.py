"""Stage 2, annotation — one proposition per node, written ONE NODE PER CALL from the
hypothesis outward, each call also writing the relation text of the
node's outgoing edges (the combined node+edge annotation).

Produces the GLOSSARY (node_id -> proposition), the shared key every later
stage uses, and the SEED relations step 3 of decoration keeps while both
endpoint propositions stand. Propositions must be unique across the graph.

The system prompt is assembled by `combined_system_prompt()`:
the one-node-per-call intro, the proposition rules, the STRENGTH-NEUTRAL
block (node text stays strength-neutral; the relation text carries the
connection) and the rules for relations, followed by the run-stable context (world, tone,
bounds, hypothesis, strand map) so the whole prefix caches.

`repair_node` is the QC-repair path: one flagged node rewritten against
the same ledger and neighbourhood, with the finding quoted.
"""

from .context import (  # noqa: F401  (the package's API)
    CASE_HEADER,
    CASE_RULES,
    MATERIAL_ANCHORS,
    REPAIR_LEDGER_HEADER,
    Geometry,
    case_ledger_lines,
    material_anchor,
    neighbourhood_lines,
    planned_material_lines,
    render_case_block,
    repair_order,
    strand_lines,
)
from .repair import (  # noqa: F401  (the package's API)
    PASSAGE_MAX_SHARE,
    apply_passage_edits,
    edit_node,
    reannotate,
    repair_node,
)
from .system import (  # noqa: F401  (the package's API)
    STRENGTH_NEUTRAL,
    SYSTEM_RULES,
    combined_system_prompt,
    prop_error,
    run_context,
)
from .writer import (  # noqa: F401  (the package's API)
    annotate_claims,
)

# ── per-node annotation: proposition + outgoing relations ───────────────────────

# ── QC repair: one flagged node, rewritten against the same ledger ─────────

