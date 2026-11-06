"""Decoration stage — LLM-written edge relations and baseline blurbs.

THE CAUSAL CONVENTION. Edges point in the causal direction: an edge
X -> Y puts its source X forward as a CAUSE (causal factor) acting on the
outcome Y — X is Y's parent. The number on the edge (an odds ratio under
the default semantics) is how much X, when it holds, multiplies Y's odds:
above 1 X PROMOTES Y, below 1 X INHIBITS it. Everything this module
writes and every judge in qc.py reads the graph that way.

Runs AFTER annotation (the glossary exists; see README "Decoration
modes"). Every generator writes for ONE claim per call:

  * `claim_relations` — for every causal edge the claim NARRATES
    (its source on the cause side of the hypothesis, its target on the
    effect side), a two-clause RELATION, one clause per truth state of
    the cause X (`if_true` / `if_false`, 8-30 words each): `if_true`
    says what X turning out TRUE does to the odds of Y (and through what
    mechanism), `if_false` what X turning out FALSE does to them; each
    clause lands one of the edge's q-corrected odds factors (up / down)
    in its own band. Assembled mechanically by `assemble_factor_relation`
    as "Should the cause hold, {if_true}. Should it not, {if_false}."
    (`split_factor_relation` is its inverse; `is_framed_relation` is the
    invariant every stored relation must satisfy). Every edge the claim
    narrates — promoting or inhibiting — goes in ONE call under
    EDGE_FACTORS_SYSTEM (schema `EdgeFactorList`); each clause carries
    its own direction.

  * `claim_blurb` — for a claim that is not an axiom (the hypothesis
    included), a STARTING-CREDENCE blurb that refers to the claim only as
    "this": a sourceless stance landing what to believe before anything
    else in the case is revealed, in the node's band. The
    frame '"<claim>": <blurb>' is applied deterministically, so the claim
    text appears exactly once, outside the blurb. The credence a blurb
    must land is stated as a band word (`CREDENCE_SYSTEM`).

Both validate the model output and retry ONCE with the error quoted back.
Relations degrade PER EDGE — pairs that still fail are absent from the
result (reported by the pipeline as unreasoned and retried in healing
rounds) — while blurbs that still fail fall back to the rung's
deterministic template.
"""

from .assembly import (  # noqa: F401  (the package's API)
    FACTOR_FRAME_FALSE,
    FACTOR_FRAME_TRUE,
    FRAME_SUFFIX,
    assemble_factor_relation,
    blurb_eligible,
    blurb_ok,
    blurb_problems,
    fill_blurb,
    frame_ok,
    internal_ids,
    is_framed_relation,
    normalize_clause,
    restates_its_claim,
    split_factor_relation,
    strip_blurb_frame,
    unframed,
)
from .credence import (  # noqa: F401  (the package's API)
    CREDENCE_SYSTEM,
    claim_blurb,
)
from .evidence import (  # noqa: F401  (the package's API)
    EVIDENCE_FRAME_ABSENT,
    EVIDENCE_FRAME_EFFECT,
    EVIDENCE_SYSTEM,
    assemble_evidence,
    claim_evidence,
    effect_clause,
    effect_clause_problem,
    evidence_effect_sentence,
    evidence_factor_line,
    evidence_observation_sentence,
)
from .gates import (  # noqa: F401  (the package's API)
    GATE_FRAME_FALSE,
    GATE_FRAME_TRUE,
    GATE_SYSTEM,
    assemble_gate_relation,
    claim_gate_texts,
)
from .parts import (  # noqa: F401  (the package's API)
    CONSTITUENT_SYSTEM,
    constituent_system,
    whole_constituent_texts,
)
from .relations import (  # noqa: F401  (the package's API)
    COMBINED_FACTOR_BLOCK,
    EDGE_FACTORS_SYSTEM,
    LIKELIHOOD_WORDS,
    NECESSITY_RULE,
    ONE_WORLD_RULE,
    PLAIN_LANGUAGE_RULE,
    RESERVED_CREDENCE_RULE,
    RESERVED_FACTOR_RULE,
    claim_relations,
    clause_errors,
    combined_edge_ask_lines,
    combined_edge_block,
    conditional_line,
    edge_case_line,
    edge_id,
    edge_number_phrase,
)

# ── assembly helpers (deterministic) ───────────────────────────────────────

# ── edge reasons ───────────────────────────────────────────────────────────

# ── per-node annotation: proposition + outgoing relations ───────────────────────
# The load-bearing note appended to the per-node combined call's relation
# rules (annotate.annotate_claims, COMBINED_FACTOR_BLOCK).

# ── the FACTORS-semantics relation contract (probability-flow 1.x) ─────────
# The relation rules of the per-node combined call: cause and outcome,
# causal direction, division of labour, as-stated, no new facts, and two
# clauses indexed by the CAUSE's truth, each landing one q-corrected odds
# factor.

# ── prior blurbs ───────────────────────────────────────────────────────────

# ── the FACTORS-semantics blurb: a sourceless starting-credence stance ──────
# Every node's blurb lands its STARTING credence (already pricing whatever
# the case has not shown). No vouching party: the claim's one attestation
# channel is its evidence node, so a source-credibility blurb would be a
# second attestation on the same variable. The register is the band word
# carried directly, with story flavour that is not evidence.

# ── probability-flow 1.x documents: evidence, gate and constituent text ─────
