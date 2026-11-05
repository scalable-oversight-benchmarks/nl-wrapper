"""Stage 2 after annotation — DECORATION, in two QC phases around the
writing of the generated texts (D-39):

  CLAIMS — the zero-call claim screens (`STEP1_DETS`) and the claim gates
  (`CLAIM_CHECKS`) judge every claim, the gates concurrently; every finding
  is repaired at once, merged per claim; what the changed claims touch is
  judged again; up to the claim round cap. The claims are then FROZEN.
  GENERATION — the relations of rewritten claims are regenerated once;
  blurbs, evidence, gate and constituent texts are written against the
  frozen claims.
  TEXTS — the zero-call text screens (`TEXT_DETS`), the entity register and
  the text checks (`TEXT_CHECKS`) the same way; a text repair never touches a
  claim.
  FINAL JUDGMENT — every check once more, no repairs, on exactly the items
  whose fingerprint changed since their last judgment (`final_pass`).

Every judged QC family is one `_Check` row (how to run it, the items it
covers, how a failure is keyed, fingerprinted and routed to a repair) and
every zero-call validator is one `_Det` row. The `Decoration` object holds
the run's state and the operations the rows share — one phase engine
(`run_phase`: judge, merged repair, re-judge), the repair routers
(`_apply` for claims, `_apply_texts` for texts) and a per-phase repair
memory (`Ratchet`) — so adding a check is adding a row, not a block.

The modules: `common` (the glossary, points, item keys), `memory`
(`Ratchet`), `routes` and `text_routes` (a finding -> its repair items),
`fixes` (a finding's alternative edits), `view` (`RepairView`, what a route
reads), `table` (the check rows), `phases` and `texts` (the two parts of
`Decoration`), `decoration` (the run's state and `decorate`), `report`. This
package's names are its modules' public names, imported here."""
from .common import (  # noqa: F401  (the package's API)
    EV_SUFFIX,
    build_glossary,
    case_fp,
    duplicate_claims,
    norm_text,
    pkey,
    point,
    split_advisory,
    split_judge_errors,
)
from .decoration import (  # noqa: F401  (the package's API)
    Decoration,
    decorate,
)
from .fixes import (  # noqa: F401  (the package's API)
    _FIX_BUILDERS,
    _ID_FIELDS,
    ITEM_CLAIMS,
    PASSAGE_FAMILIES,
    _failure_claims,
    _fid,
    _fixes_cluster,
    _fixes_coparent,
    _fixes_definition,
    _fixes_isolation,
    _fixes_link_consistency,
    _fixes_prop_variety,
    _pair_fid,
    _pair_options,
    _paired,
    claim_items,
    fixes_of,
    implicated,
    is_passage,
)
from .memory import (  # noqa: F401  (the package's API)
    Ratchet,
)
from .phases import (  # noqa: F401  (the package's API)
    Phases,
)
from .report import (  # noqa: F401  (the package's API)
    pass1_counts,
    structure_qc_report,
)
from .routes import (  # noqa: F401  (the package's API)
    _DEF_FORM,
    _MISFIT,
    _PART_FORM,
    _WHOLE_MISFITS,
    KEEP,
    SHARED_INVENTION,
    _def_anchor,
    _part_after_whole_line,
    _whole_line,
    cluster_item,
    coparent_item,
    iso_fp,
    iso_hints,
    isolation_carrier,
    isolation_item,
    overlap_item,
    prop_variety_item,
    route_claim_inference,
    route_cluster,
    route_coparent,
    route_dangling,
    route_definition,
    route_duplicate,
    route_gate_family,
    route_isolation,
    route_misfit,
    route_negation,
    route_overlap,
    route_presupposition,
    route_prop_variety,
    route_restatement,
    route_verdict,
    run_isolation,
    shared_invention,
)
from .table import (  # noqa: F401  (the package's API)
    _KEY_FIELDS,
    ADVISORY_ONLY_CHECKS,
    BAND_SCREEN,
    BLURB_ECHO,
    BLURB_VARIETY,
    CHECK_BY_KEY,
    CHECK_ROWS,
    CLAIM_CHECKS,
    CONSTITUENT_SCREEN,
    DANGLING_OBSERVATION,
    DETS,
    ENTITY_NAMES,
    ENTITY_SOURCES,
    INFERENCE_SCREEN,
    ITEM_GROUPS,
    MEASURE_ONLY_CHECKS,
    NECESSITY_SCREEN,
    OBSERVATION_OVERLAP,
    PROSE_WARNINGS,
    QC_CHECKS,
    QC_DET,
    QC_META,
    REGISTER_CHECKS,
    REGISTER_DETS,
    STALE_FRAMES,
    STEP1_DETS,
    TEXT_CHECKS,
    TEXT_DETS,
    USAGE_KEYS,
    _Check,
    _Det,
    _necessity,
    _obs_overlap,
    _pair,
    _prose_warnings,
    _reports,
    cluster_reads,
    definition_reads,
    end_of_phase,
    is_measure_only,
    item_key,
    item_name,
    judge_error,
    measure_only,
)
from .text_routes import (  # noqa: F401  (the package's API)
    _ATOMIC,
    _PRODUCTION,
    conflict_item,
    route_band_words,
    route_blurb_echo,
    route_blurb_variety,
    route_constituent,
    route_constituent_screen,
    route_credence,
    route_dangling_observation,
    route_edge,
    route_entity_sources,
    route_evidence,
    route_gate_text,
    route_inference_language,
    route_link_consistency,
    route_mechanism,
    route_necessity_words,
    route_observation,
    route_observation_overlap,
    route_stale_frame,
    shared_source_items,
)
from .texts import (  # noqa: F401  (the package's API)
    Texts,
)
