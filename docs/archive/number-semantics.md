# Number semantics — what landed, and what the prompt pass still has to decide

> **Historical (0.x).** The `odds` / `lr` modes, `--semantics` and
> `run(semantics=)` were removed on 2026-10-12 with the 0.x path; the only
> reading is `factors` (see `docs/cpt-schema-mode-spec.md` §7g).

## The fact

probability-flow's `IndependentEvidenceCPD` computes

    logit P(node | inputs) = logit(prior) + Σ over TRUE inputs of log(lr)

so in every graph nl-wrapper ingests:

- an edge's `lr` is an **odds ratio**: `odds(Y | X true) / odds(Y | X false)`, all
  other inputs fixed — the factor Y's odds are multiplied by when X holds;
- a node's `prior` is the **baseline** `P(node | all inputs false)`; for a root
  (a node with no parents — nothing bears on it) that is just its probability.

Neither is a likelihood ratio `P(X|Y)/P(X|¬Y)` or a marginal prior, which is
what the wrapper's text used to say.

## The mode (`--semantics`, `run(semantics=)`; default `odds`)

`calibration.SEMANTICS = ("odds", "lr")`. Every sentence that *states what a
number means* routes through calibration and renders per mode; bins, band words,
and the numbers themselves are untouched. `lr` reproduces the previous wording
byte-for-byte (old artefacts, and the slot for a future input schema that
really carries LRs + marginal priors — nothing converts today).

| Where | `odds` (default) | `lr` (legacy) |
|---|---|---|
| `describe.node_fuzzy` / `prior_template` | "If none of the evidence bearing on it in this case held, the claim … would be likely to be true"; roots (no parents): "Taken on its own, the claim … is likely to be true"; hypothesis: "…If none of the evidence in the case held, it would be…" | "Before the other evidence in the case is weighed, the claim … is likely to be true" |
| `calibration.lr_effect_phrase` (combined-annotation ledger + YOUR EDGES lines, viewer) | "moderate evidence for Y — if established, it multiplies the odds that Y is true by 7.6x, relative to those odds when it is not established" | "… this evidence is 7.6x more likely to occur if Y is true than if Y is false" |
| `qc.lr_gate_system` (edge gate) | "Estimate the ODDS RATIO … NUMBER = odds(Y given X) / odds(Y given not-X)" | "Estimate the Bayes factor … NUMBER = P(X given Y) / P(X given not-Y)" |
| `qc.prior_gate_system` (prior gate) | "…given ONLY the attestation — with none of the case's other evidence bearing on it holding (treat every other piece of evidence in the case as not established)" | "…before any other evidence in the case is considered" |
| `reasons.prior_system` (blurb writer) | "how much to believe a claim when NONE of the case's other evidence bearing on it holds (the credence a judge holds before any of that evidence is revealed)" | "…BEFORE any of the case's other evidence is weighed" |
| `calibration.vocabulary_block` header | "baseline likelihood — how likely it is when none of the evidence bearing on it holds" | "prior probability" |
| viewer Numeric tab | "Baseline probability" / "Odds ratio", `OR =` | "Prior probability" / "Likelihood ratio", `LR =` |

Recorded in: enriched gold (`semantics` top-level, also on the native superset),
`qc_report.json` (`semantics`), the checkpoint (resume under another mode logs a
WARNING), `run()`'s result, the viewer's `DATA`. A gold graph without the key is
shown under `odds` (the numbers are pf numbers whatever the run said).

Mode-neutral (unchanged, already correct under both readings): the edge template
("… being true would lend moderate support to …"), `calibration.odds_phrase`
("multiplies the odds by roughly 7x") used in the reason-generation user lines,
healing feedback lines, the deterministic checks, the co-parent/coupling/cluster/
undercut/restatement gates.

## Resolved by the causal convention (2026-09-03, same day)

Items 1–5 of the earlier inventory were closed when the prompt corpus was
rewritten for the causal convention (arrows run cause → effect; see the README
section "The causal convention"):

- **Clause contract** — `EdgeReason` is now `mechanism` + `exception`, both
  written for the world in which the cause holds; `assemble_relation` always
  leads with the mechanism (no direction-dependent swap). This is the
  odds-ratio decomposition the engine uses: on reveal the judge multiplies the
  outcome's odds by the stated factor. The edge gate's slot check became
  `lead_direction` ("promotes" / "inhibits" / "unclear"; failure kind
  `lead_direction`), `addresses_evidence` became `addresses_cause`.
- The "ratio of the two probabilities IS the strength" sentences and the
  attack prompt's LR framing are gone; the inhibitor prompt's exception menu is
  OVERRIDE / LEAK / BYPASS / LAPSE, the promoter's COUNTERACTION /
  INSUFFICIENCY / MISFIRE.
- **Internal-node blurbs** are BACKGROUND RATES ("Absent any of the factors
  this case puts forward, this seldom comes about on its own" — new
  `SOURCE_LADDER[*]["internal"]` texts), which is literally `P(node | all
  causes false)`; the blurb gate (`based_on_causes`) checks the stance does not
  rest on a listed cause; the internal fallback blurb uses the rung's
  background-rate text.
- The strict-edge aside now speaks of the outcome's *baseline* being higher
  than the cause's.

Still open:

6. **Review docs** `docs/combined-annotation-prompt.md`, `docs/qc-gates-review.md`
   quote the pre-causal prompts verbatim (evidence/target framing, old ledger
   line, Bayes-factor definition) — regenerate them from the current constants.
7. **External drivers** (`build_benchmark/tools/decorate_graphs.py`,
   `claude-code-harness/examples/decorate_nl_wrapper.py`) call `pipeline.run`
   without `semantics` → default `odds`; their manifests don't record it yet
   (and they still use the pre-rename `negate_root` / `root_claim` API).
8. **Pilot artefacts** were decorated under the evidential framing: their
   propositions are evidence-shaped (records, traces) and their relations are
   target-true/target-false clause pairs. They are NOT valid under the causal
   convention and need re-decoration, not re-labelling.
9. **Calibration**: the strength band words were measured in the evidential
   template frames ("lend X support" / "X grounds to doubt"); those frames are
   kept verbatim for that reason, but a re-measurement in the causal reading
   (mechanism + exception text) is due.

## Effect-side edges (2026-09-04)

An edge into the hypothesis's effect side (`hypothesis -> E`, or a co-cause
`K -> E`) carries the same odds ratio on `E` as any other edge, and is shown
to writers and judges as that odds ratio — the decision taken when effect
cones landed. The number a *reveal* of `E` applies to the hypothesis is the
diagnostic likelihood ratio `P(E | H) / P(E | not H)`; with `E`'s other
causes clamped false that is `calibration.diagnostic_lr(odds_ratio,
baseline_E, observed)`. It is computed on request for the benchmark side and
NOT rendered anywhere in nl-wrapper (ledger, edge text, viewer all show the
odds ratio). If the reveal protocol ever settles on a different clamp
convention (co-causes at their baselines rather than false), only that
helper changes.
