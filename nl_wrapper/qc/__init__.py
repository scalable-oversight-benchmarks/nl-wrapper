"""The QC checks: zero-call screens and judged checks (cleanup D3).

Primitives only: stage 2 (`stage2`) runs the checks and their repair
rounds. Everything here either checks text deterministically or asks one
blind judge question per item, with every gold number hidden from the
judge. A check returns None on a pass or a JSON-serializable failure dict;
the batch runners (`run_<x>_check`) fan out over a thread pool and return
the failure list (plus counts). The judgment rule is `judge`'s (D-15).

The modules, leaves first:
- `lexical`: tokenisers, stemmers, stop lists, proper-noun phrases;
- `judge`: the guarded call, `majority`, the tally and hint lines;
- `geometry`: the case's graph geometry (no text judged);
- `claim_screens`, `text_screens`: the zero-call screens;
- `entity`: the entity register;
- the judged check families: `factors`, `restatement`, `independence`,
  `observation`, `definition`, `links`, `isolation`, `premise`.

This package's names are its modules' public names, imported here.
"""
from .claim_screens import (  # noqa: F401  (the package's API)
    claim_inference,
    dangling_observations,
    dangling_refs,
    negation_pairs,
    prop_variety,
    verdict_shaped,
)
from .definition import (  # noqa: F401  (the package's API)
    check_constituents,
    check_definition,
    constituent_check_system,
    definition_check_system,
    run_constituent_check,
    run_definition_check,
)
from .entity import (  # noqa: F401  (the package's API)
    ENTITY_REGISTER_SYSTEM,
    build_entity_register,
    conflict_pairs,
    conflict_tags,
    entity_cluster_hints,
    entity_name_warnings,
    entity_shared_sources,
    own_report_counter,
)
from .factors import (  # noqa: F401  (the package's API)
    CHANGE_OF,
    CREDENCE_CASE_RULES,
    CREDENCE_CHECK_SYSTEM,
    CREDENCE_TOL,
    EDGE_RELIANCE_RULES,
    EVIDENCE_FACTOR_CHECK_SYSTEM,
    FACTOR_BIN_TOL,
    FACTOR_CHECK_SYSTEM,
    GATE_EFFECT_SYSTEM,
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
    CAUSE_ORDER_RATIO,
    PairGeometry,
    cause_order_pairs,
    chain_marks,
    claim_links,
    claim_list,
    claim_marks,
    coparent_sets,
    evidence_geometry,
    gate_families,
    gate_head_pairs,
    gate_link_end_pairs,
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
    COPARENT_CHECK_SYSTEM,
    COUPLING_CHECK_SYSTEM,
    GATE_FAMILY_SYSTEM,
    STRAND_SCREEN_SYSTEM,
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
    GATE_STRAND_SYSTEM,
    ISOLATION_CHECK_SYSTEM,
    PLAN_ISOLATION_SYSTEM,
    check_gate_alone,
    check_gate_strand,
    check_isolation,
    gate_strand_claims,
    hyp_tie_pairs,
    isolation_case_system,
    isolation_user,
    run_gate_alone_check,
    run_gate_strand_check,
    run_hyp_tie_check,
    run_isolation_check,
    run_plan_isolation,
)
from .judge import (  # noqa: F401  (the package's API)
    ADVISORY_NOTE,
    advisory,
    as_rows,
    balanced,
    finalize,
    hint_line,
    majority,
    run_guarded,
    run_guarded_jobs,
    run_jobs,
    split_by_confirmed,
    standing,
    tally_note,
)
from .lexical import (  # noqa: F401  (the package's API)
    PV_CALENDAR,
    VARIETY_STOP,
    WORD_RE,
    content_tokens,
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
from .premise import (  # noqa: F401  (the package's API)
    PREMISE_SYSTEM,
    check_premise,
    premise_links,
    premise_system,
    run_premise_check,
)
from .restatement import (  # noqa: F401  (the package's API)
    CONSTITUTIVE_PAIR_SYSTEM,
    EXCEPTION_GAPS,
    NEAR_CERTAIN_BAND,
    RESTATEMENT_SYSTEM,
    check_constitutive_pair,
    check_restatement,
    entailed_halves,
    run_restatement_check,
)
from .text_screens import (  # noqa: F401  (the package's API)
    ECHO_MIN_WORDS,
    INFERENCE_PHRASES,
    NECESSITY_MAX_BAND,
    REPEAT_MIN,
    REPEAT_SHARE,
    REPEAT_WORDS,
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
    repeated_closings,
    repeated_endings,
)
