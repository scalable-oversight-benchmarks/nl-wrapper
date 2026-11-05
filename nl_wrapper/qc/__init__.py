"""Decoration QC — deterministic validators + blind LLM gates.

Primitives only: stage 2 (`decoration`) runs the checks and their repair
rounds; everything here either checks text
deterministically or asks one blind judge question per item, with all gold
numbers hidden from the judge. Every check returns None on pass or a
JSON-serializable failure dict; batch runners fan out over a thread pool and
return the failure list (plus counts).

Gates are the deliberate seam for the deferred generate -> blind-guess ->
revise iteration: each is exactly the loop's inner measurement.
"""

from .claim_screens import (  # noqa: F401  (the package's API)
    _ANAPHOR_RE,
    _CLAIM_INFERENCE_RE,
    _PERIOD_WORDS,
    _PREPS,
    _PRONOUN_NEXT,
    _THAT_TIME_RE,
    _VAGUE_MODIFIERS,
    _VERDICT_RE,
    _dangling_phrases,
    claim_inference,
    dangling_observations,
    dangling_refs,
    negation_pairs,
    prop_variety,
    verdict_shaped,
)
from .definition import (  # noqa: F401  (the package's API)
    _CONSTITUENT_RULES,
    _DEFINITION_CONVERSE_Q,
    _DEFINITION_PART_Q,
    _constituent_user,
    _definition_user,
    check_constituents,
    check_definition,
    constituent_check_system,
    definition_check_system,
    run_constituent_check,
    run_definition_check,
)
from .entity import (  # noqa: F401  (the package's API)
    _TAG_RE,
    ENTITY_REGISTER_SYSTEM,
    _tag_node,
    build_entity_register,
    conflict_pairs,
    conflict_tags,
    entity_cluster_hints,
    entity_name_warnings,
    entity_shared_sources,
    own_report_counter,
)
from .factors import (  # noqa: F401  (the package's API)
    _EVEN_CHANCE,
    _SEVERITY,
    CHANGE_OF,
    CREDENCE_CASE_RULES,
    CREDENCE_CHECK_SYSTEM,
    CREDENCE_TOL,
    EDGE_RELIANCE_RULES,
    EVIDENCE_FACTOR_CHECK_SYSTEM,
    FACTOR_BIN_TOL,
    FACTOR_CHECK_SYSTEM,
    GATE_EFFECT_SYSTEM,
    _credence_verdict,
    _factor_verdict,
    _norm_change,
    _with_gate,
    check_credence,
    check_evidence,
    check_factors,
    check_gate_effect,
    credence_case_system,
    credence_user,
    credence_verdict,
    edge_case_system,
    factor_verdict,
    run_credence_check,
    run_edge_check,
    run_evidence_check,
    run_gate_text_check,
)
from .geometry import (  # noqa: F401  (the package's API)
    CAUSE_ORDER_GAP,
    PairGeometry,
    _descendants,
    cause_order_pairs,
    claim_links,
    coparent_sets,
    evidence_geometry,
    gate_families,
    gate_head_pairs,
    gated_outcomes,
    hypothesis_of,
    isolation_ancestors,
    isolation_contexts,
    licensed_coparent_pairs,
    link_consistency_targets,
    link_strength_band,
    linked_claims,
    multi_parent_targets,
    pair_geometry,
    part_geometry,
)
from .independence import (  # noqa: F401  (the package's API)
    _COUPLING_FRAMES,
    _COUPLING_MEET_SHARED,
    _COUPLING_MEET_UNRELATED,
    _COUPLING_TEST_SHARED,
    _COUPLING_TEST_UNRELATED,
    _SIDE_TAG,
    COPARENT_CHECK_SYSTEM,
    COUPLING_CHECK_SYSTEM,
    GATE_FAMILY_SYSTEM,
    STRAND_SCREEN_SYSTEM,
    _agreed_ids,
    _confirm_screen_flag,
    check_coparents,
    check_coupling,
    check_gate_family,
    check_strand_pair,
    coupling_system,
    gate_family_system,
    merge_chain_flags,
    run_cluster_check,
    run_coparent_check,
    run_gate_family_check,
)
from .isolation import (  # noqa: F401  (the package's API)
    GATE_ALONE_SYSTEM,
    ISOLATION_CHECK_SYSTEM,
    PLAN_ISOLATION_SYSTEM,
    check_gate_alone,
    check_isolation,
    isolation_case_system,
    isolation_user,
    run_gate_alone_check,
    run_isolation_check,
    run_plan_isolation,
)
from .judge import (  # noqa: F401  (the package's API)
    _guard,
    _tally,
    hint_line,
    majority,
    run_guarded,
    tally_note,
)
from .lexical import (  # noqa: F401  (the package's API)
    _NEGATORS,
    _PN_LINKS,
    _PN_STOP,
    OVERLAP_STOP,
    PV_CALENDAR,
    VARIETY_STOP,
    WORD_RE,
    content_tokens,
    content_words,
    named_words,
    norm_token,
    pn_phrases,
    stem,
    word_tokens,
    wordlist,
)
from .links import (  # noqa: F401  (the package's API)
    CAUSE_ORDER_SYSTEM,
    LINK_CONSISTENCY_SYSTEM,
    MECHANISM_SYSTEM,
    check_cause_order,
    check_link_consistency,
    check_mechanism,
    mechanism_case_system,
    run_cause_order_check,
    run_link_consistency_check,
    run_mechanism_check,
)
from .observation import (  # noqa: F401  (the package's API)
    OBSERVATION_CHECK_SYSTEM,
    SCREENING_SYSTEM,
    check_observation,
    check_screening,
    observation_case_system,
    run_observation_check,
    screening_case_system,
    strong_against,
)
from .restatement import (  # noqa: F401  (the package's API)
    _EXCEPTIONS,
    _PAIR_RULE,
    CONSTITUTIVE_PAIR_SYSTEM,
    DENIAL_OK_BAND,
    ENTAILMENT_OK_BAND,
    NEAR_CERTAIN_BAND,
    RESTATEMENT_SYSTEM,
    _gold_direction,
    check_constitutive_pair,
    check_restatement,
    entailed_halves,
    run_restatement_check,
)
from .text_screens import (  # noqa: F401  (the package's API)
    _CONSTITUENT_IDENTITY_RE,
    _CONSTITUENT_LEAK_RE,
    _ECHO_STOP,
    _EDGE_ORDINARY_BEFORE,
    _INFERENCE_RE,
    _MODEL_VOCAB_RE,
    _NECESSITY_RE,
    _PART_NOUNS,
    ECHO_MIN_WORDS,
    INFERENCE_PHRASES,
    NECESSITY_MAX_BAND,
    OVERLAP_MIN_SHARED,
    OVERLAP_RATIO,
    REPEAT_MIN,
    REPEAT_SHARE,
    REPEAT_WORDS,
    _band_clauses,
    _band_fail,
    _core_windows,
    _ordinary_edge,
    _vocab_stem,
    band_word_screen,
    blurb_core,
    blurb_echoes,
    blurb_variety,
    constituent_identity_phrases,
    constituent_leak_phrases,
    constituent_leaks,
    inference_language,
    inference_phrases,
    model_vocabulary,
    necessity_phrases,
    necessity_screen,
    observation_overlap,
    observation_overlap_scores,
    repeated_closings,
    repeated_endings,
)

# ── deterministic: negation / restatement between linked claims ────────────


# ── deterministic: verdict-shaped propositions (causal denials) ────────────


# ── deterministic: dangling references — every claim must stand alone ──────


# ── deterministic: inference language in relation clauses ─────────────────


# ── deterministic: reserved band words ─────────────────────────────────────


# ── blind gate: the two odds factors (factors semantics, pf 1.x) ───────────

# ── the judgment rule every check follows (user, 2026-10-16) ─────────────
# One judgment; if it flags, a second; if both flag, the finding is
# CONFIRMED (2 calls); if they split, a third decides. A pass costs one
# call, and no single judgment ever repairs anything: an unconfirmed
# finding is reported as advisory.


# ── blind gate: evidence text (the report's odds factor) ───────────────────


# ── blind gate: a blurb's starting credence ───────────────────────────────
# A blurb carries a claim's STARTING CREDENCE in words (reasons.CREDENCE_SYSTEM:
# the band word or a close equivalent, as a sourceless stance). The judge
# reads the claim and the blurb — no numbers — and states the one
# probability it conveys. The credence bands are few and wide, so the pass
# rule is the gold's own band, or within CREDENCE_TOL of the exact number
# (slack at a band edge: 0.62 read as 0.58 passes). A flag is confirmed by
# one independent re-judgment before any repair; unconfirmed, advisory.


# ── deterministic: a starting-credence text that only states its band ──────
# The writer falls back to "Going in, this <band predicate>." when its
# blurbs fail validation twice; a model blurb can also shrink to the band
# alone ("very unlikely, starting out"). Either way the reader gets no
# reason the claim starts where it does. What is left once the band words
# and the stance vocabulary are removed must be at least ECHO_MIN_WORDS
# words.


# ── deterministic: blurb source-variety net ────────────────────────────────
# Source variety is the one GLOBAL cross-item constraint on blurbs: a single
# source (or same-type source) vouching for several claims re-correlates
# channels the graph treats as independent. Until now it was enforced by
# prompt trust + the serial used-list alone — never verified. This net is
# the verification: zero API calls, two collision species:
#   * named_source — the same proper-noun phrase (a named person, guild,
#     registry, place) appears in two different nodes' blurb cores; always
#     level="failure" (one instance must never attest twice);
#   * shared_phrase — two cores share a >= `min_ngram`-word run of content
#     wording; level="failure" for CO-PARENT pairs (sources of a common
#     target — the BN-critical scope), level="warning" elsewhere.
# Only the model-written CORE is compared (the frame quotes the claim and
# carries fixed boilerplate; both are stripped), and windows made entirely
# of prescribed language are ignored: register scaffolding — attribution verbs, hedge adverbs, and
# rumor-tier nouns are HOW a rung talks, not WHICH source is talking.


# ── blind gate: restatement (propositions only — the split-out check) ──────
# (Until 2026-10-16 this ran on a separate judge client: the audit showed the
# cheap judge NEVER fires this sub-check inside the edge gate (0 of 37, vs
# 5 real cases), and rubric tightening alone recovered only 1 of 5. The
# check needs only the two propositions — no reason text — so a stronger
# judge costs ~300 tokens per causal edge; one model judges everything now,
# and per-task routing can still send it elsewhere.) It also covers edges
# the edge gate cannot see (unreasoned ones).


# ── blind gate: co-parent independence (the God-test, both polarities) ───────


# ── blind gate: gate families (source x gates at the gated edge) ──────────
# In the target's CPT a gate on the S -> T edge is a co-parent of T with
# S: the family {S} + gates must be MARGINALLY independent (they interact
# only once T is conditioned on). The co-parent gate never sees the family
# as such, and the anchor nets deliberately exempt its pairs
# (`gate_head_pairs`: the gate must engage the gated inference's
# machinery, so surface overlap is sanctioned). This gate is the judged
# check those exemptions defer to.


# ── the pairwise coupling judge (the cluster gate's confirmer) ─────────────
# A pair of propositions in DIFFERENT strands whose content couples them
# directly — contradiction, entailment, a shared instrument or unstated
# condition — so that revealing one moves a reader's implicit prior on the
# other through a channel the graph does not model. The cluster gate screens
# every cross-strand pair a strand pair at a time; a pair its screen flags
# is confirmed here, best-of-N. (A standalone coupling gate over a lexical
# pre-filter ran alongside until 2026-10-16: it never found a candidate —
# the writers' variety rules keep claims from sharing wording — and was
# removed; unconnected pairs within one strand are the whole-case review's.)


# ── blind gate: cluster pairs (cross-strand screen, anchor-free) ───────────
# The anchor pre-filter cannot see couplings carried by latent semantics
# (one actor's assessment, a physical chain, a shared unstated state) —
# blind-confirmed misses: seed130's Ardmore pairs, seed840's cement/
# pore-throat pair. NLI entailment probes do not separate them either
# (2026-08-27: 0/6 recall; couplings are probabilistic, not entailment).
# So the general case runs as judged SCREENS at STRAND-pair granularity:
# one recall-oriented call per pair of strands, dumping both clusters'
# claims with the meeting claim explicitly undecided; every flagged
# cross-cluster node pair is then confirmed by the best-of-N
# `check_coupling` before it becomes a failure. Stage-1 audit residuals
# ride along as hints. O(strand-pairs) per graph, ~one extra gate's cost.


# ── blind gate: a claim's observation on file vs its linked claims ─────────
# The virtual-evidence counterpart of the blurb gate (ruling 2026-10-08:
# under the factors semantics the blurb gates retire — a starting-credence
# blurb is a sourceless band stance — and this gate takes their place).
# The instrument reads on ITS claim only: an observation that cites,
# presupposes or is produced by a LINKED claim (a cause, an effect, a
# fellow part or the whole, a gate on one of its edges) re-correlates
# channels the graph treats as separate, and a reveal of the observation
# leaks the linked claim. Nor may it merely RE-ASSERT its own claim (team
# review 2026-10-13: v12's observation re-read the claim's own plate
# collection for the claim's own regularity) — the gate's second question,
# asked of every observation whether or not its claim has linked claims.


# ── deterministic: an observation vs its OWN claim (word-overlap screen) ───
# The zero-call companion of the observation gate's restatement question.
# The claim is the state of the world; the observation is an instrument's
# reading. An observation that repeats a large share of the claim's
# DISTINCTIVE wording — the content words no other claim of the case and no
# furniture text (hypothesis, world) uses — is likely the claim again
# behind an instrument wrapper. Shared case vocabulary never counts, and
# neither does the topic's subject ("KIC-9"): words that recur across the
# case are furniture, not this claim's own content.
#
# Calibrated on gen20b-s17 (KIC-9, 19 claim/observation pairs, 2026-10-13):
# v12/v31 — the same plate collection re-read — repeats 3 of its claim's 11
# distinctive words (0.27). Lexical overlap cannot see a paraphrase, so the
# screen is levelled: a hit whose observation names an instrument of its
# OWN (a capitalized name neither the claim nor the furniture uses — "The
# Ilbery pattern-speed analysis") is a warning — it reads through a
# separate instrument and the overlap is it identifying its subject — while
# a hit that names nothing the claim did not (v12 re-reads "the Bellamy
# collection") is a failure. On the pack: failures v10, v12, v15; warnings
# v14, v19. The judged observation gate is the decider.


# ── constituent text: atomic parts (deterministic screen + blind gate) ──────
# A definitional whole's parts are revealed one at a time, so each part's
# constituent text must speak only of ITS OWN part and the whole: pointing at
# the existence, number or content of any other part leaks the definition's
# structure before those parts are revealed. A part may still say what it
# does and does not settle about the whole (AND: the whole cannot hold
# without it, it does not by itself make the whole true; OR: it suffices,
# the whole can hold without it) — that is the operator's meaning for this
# one part, not a pointer at another.


# ── blind gate: is each link account about its two claims as stated? ───────
# The edge gate reads a link account for its strength, blind. Two s145
# reviews (opus-29-oct) found accounts that work on a fact NEAR a claim
# ("pier shore risks" for cargo insurance; "before pledging" for the release
# of a lien; "the owners' own families" for the master's) or give no way the
# cause brings the outcome about; a judge of its own found 5 of their 8 with
# 2 further, both real. One call per account; a finding regenerates it.


# ── blind gate: one outcome's link accounts, read together ─────────────────
# Each link account is judged on its own by the edge gate. Two accounts of
# the same outcome can each pass and still take opposite views of one
# unstated fact (s145 opus-19-oct: n13 -> n14 has the crew holding cash,
# n15 -> n14 has them without it). One call per outcome with two or more
# written accounts; a conflicting pair rewrites both accounts.


# ── blind gate: the order of one outcome's causes, from the claims ─────────
# The numbers fix how strongly each cause moves its outcome; the claims
# imply a strength of their own. Read alone, an absolute strength is not a
# fair question (context legitimately changes it); a COMPARISON between two
# causes of the same outcome is: a reader ranks the near-sufficient cause
# above the minor condition. Every outcome with two or more causes whose
# strongest and weakest links are at least CAUSE_ORDER_GAP bands apart is
# a candidate; every pair of its causes that far apart is asked (a pair in
# one band has no order to keep). A judge that ranks the numerically
# weaker cause clearly stronger is an inversion. ADVISORY ONLY (user,
# 2026-10-20): rewriting the weaker claim to read as a lesser push
# changed claims ad hoc (s145 opus-19-oct: n9 softened to "a modest
# margin" inverted both of its own causes), so inversions are recorded for
# the whole-case review and never repaired here.


# ── blind gate: a claim says nothing beyond its causes (isolation) ─────────
# The local Markov property: every claim is independent of its
# non-descendants given its parents. Over the CLAIMS (reports stay unknown:
# the check runs in the claim phase, before any report exists), for each
# claim A: its parents P are HELD (known either way), its descendants D stay
# UNKNOWN, and every other claim is a target. The model makes A and every
# target independent in that context, so a judge that finds them informing
# each other has found a link the graph lacks: words in one text that hint
# at the other's outcome (handoff 2026-10-26, s145 opus-19-oct: n14's
# transfers "worth several months' wages apiece" read as a payoff for the
# scuttling once n13 was settled). One call per claim, all its targets at
# once; each (A, target) pair decided by `majority`. A confirmed link is a
# finding (rewrite the claim whose text carries it); an unconfirmed one is
# advisory.


# ── the case's entity register (judged extraction + deterministic rules) ──
# r3 review (user, 2026-10-15): a name-matching net cannot see that
# "creel-men", "lobster-men" and "the fisher households" are one group, or
# that one relief boat sourced three reports under three names. One call
# lists every named or specifically described thing with its aliases
# merged; deterministic rules then read the register: one source behind
# two reports fails, a thing under two names or places warns, an invented
# thing in two strands becomes a hint the cluster gate re-judges.


# ── deterministic warnings: model vocabulary, repeated endings ───────────
# r3 review (user, 2026-10-15): "prior" in a report; most relation clauses
# ending "…, mildly raising those odds" and most blurbs "this is unlikely
# going in". Both are WARNINGS (reported, never repaired).


