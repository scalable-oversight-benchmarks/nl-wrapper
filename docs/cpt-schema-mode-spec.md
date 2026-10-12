# nl-wrapper on the causal-graph format — design spec (draft 5, 2026-10-05)

Status: DESIGN ONLY, nothing built. Draft 5 folds in the user's round-3 rulings
(2026-10-05). Sources: `causal-graph-format.md` v1.2 + the probability-flow
`causal-graphs` branch (`efffe76`), `handoff-nl-wrapper.md`,
`handoff-amendment-2026-10-03.md`, `reveal-model-note.md`. The JSON schema, the
weights representation and the composite-baseline field are NOT final; they land
in probability-flow independently. Until then nl-wrapper assumes the numbers in
§2 are provided in the document and isolates every field access in one adapter.
No graph generator exists yet. §8 is the ledger; §9 the round-4 questions.

## 0. Verdict (standing)

A structural mode detected from the document, `semantics` forced to `odds`. The
`causal-graphs` package is a rewrite with no aspic layer or loopy solver, so the
0.x `flow` mode cannot run in the same environment: it is frozen on the 0.x
checkout for old artefacts. nl-wrapper uses pf's own `CausalGraph.from_json` /
`to_json` (one reader, canonical write-back) rather than parsing the document.

## 1. Scope rulings (2026-10-05)

- **Nodes.** Every node in the input graph — causes, effects, the hypothesis,
  gate nodes, constitutive wholes and parts — is annotated, and **every node
  has a virtual-evidence node**. Each node carries ONE blurb landing either its
  **starting credence** `σ(β̃)` or its **composite baseline** `β̃`, both
  precomputed in the JSON; nl-wrapper decorates whichever reads more naturally
  and precisely (recommendation §3).
- **Edges.** Each edge carries **two decorations**, the up factor and the down
  factor, both **q-corrected odds ratios** supplied precomputed. The text never
  leaks `q`, the raw odds ratio, `β` or fan-in.
- **Weights** are conditional log-odds ratios in the document; nl-wrapper
  exponentiates (base to be declared, Q-4.3) only where a factor is not given.
- **CPD families in scope**: `independent_evidence` (with gates), `logical`
  `and`/`or` (constitutive), `table` as root prior and evidence rows. **Not in
  scope yet**: `noisy_and`, `noisy_or`.
- **Constitutive and gating structures are decorated explicitly**, in the
  spirit of the old conjunction and undercutter handling.
- **Topology switch.** `topology="radial"` names the graphs we know: the
  hypothesis is the cut vertex, cause strands above, effect strands below, the
  narrator rule, strand planning. A more general topology is coming with pf;
  every radial-only assumption is gated behind the switch so it can be
  swapped, not unpicked.
- **Reveal protocol (what the judge sees).** Revealing a node shows: the node's
  text, the edge text of the edge(s) connecting it to the already-revealed
  subgraph, and the node + edge text of its virtual-evidence node. When two
  revealed nodes have an unrevealed edge between them, that edge can be
  revealed alone. This fixes the leak rules in §4.
- **Banding is recalibrated as odds ratios**, with the up and down factors
  worded separately per edge; both candidate frames in §6 are probed.

Rulings of 2026-10-06:

- **Blurbs land the starting credence** `σ(β̃)` (not the composite baseline).
- **Weights** arrive as conditional log-odds ratios, **base 2**; nl-wrapper
  computes `up = 2^{(1−q)w}`, `down = 2^{−qw}` from the weight and the parent's
  `implicit_prior`.
- **Gates**: text for the **raw** values only (ungated pair on the edge, gated
  pair on the gate), reveal semantics like undercutters; a gate node **cannot
  be revealed before the edge it gates**. What the judge does while a gate is
  unrevealed (raw vs blended at `q_G`) is undecided.
- **One edge per node reveal**, chosen by the debater — not all connecting edges.
- **nl-wrapper writes no judge instructions anywhere**; evals own them. The
  arithmetic is written up for cross-checking in
  `docs/judge-combining-rules.md`.
- **Edges are worded in the causal direction only** (parent → child), each
  with its up/down pair, above or below the hypothesis alike. A non-evidence
  effect is never directly observed, so no backward factor is modelled.
- **Evidence nodes are observed positive the moment their node is revealed.**
  Their text lands `p_if` and `p_if_not` (two clauses indexed by the claim's
  truth); the negative-report factor is never used.
- **All blurbs are sourceless** (no vouching party; the evidence node is the
  one attestation channel). `SOURCE_LADDER` is kept in the code, unused by
  this mode, not deleted.
- **Decoration fields are added to the JSON** (schema not final; nl-wrapper
  proposes names, §2b). Template + reason + composed fuzzy, as before.
- Band probe for **gated** edges is on hold until the judge rule for an
  unrevealed gate is decided; wording is for raw values.

## 2. Numbers nl-wrapper expects per item (interim contract)

| Item | Provided | Derived by nl-wrapper |
|---|---|---|
| node | `starting_credence` σ(β̃) and/or `composite_baseline` β̃ (log2-odds); `implicit_prior` q | blurb target = σ(β̃); `σ`/`logit` cross-check |
| additive edge A→X | weight `w` (log2 conditional odds ratio); parent's q | `up = 2^{(1−q)w}`, `down = 2^{−qw}`; direction = sign of `w`; band of each factor |
| gated edge A→X with gate G | `w` and `w_g = log2(lr_when_gated)` | raw pair on the A→X text, gated pair `2^{(1−q_A)w_g}`, `2^{−q_A w_g}` on the gate text; no blended pair is worded |
| gate edge G→X | the gate's own weight if ≠ 0 (else none) | its own pair, if any |
| constitutive edge S→X | operator of X (`and`/`or`), `leak` | — |
| evidence node | rows `p_if`, `p_if_not` (binary) or the categorical table | `LR₊ = p_if/p_if_not` (the only factor the game uses — evidence is observed positive on reveal) |
| root | the zero-parent row (= its starting credence) | — |

Field names are placeholders; the adapter maps whatever the final schema calls
them. Evidence node names are re-derived from the renamed parent before
`to_json()`.

### 2b. Decoration fields nl-wrapper writes (proposed additions to the schema)

Mirrors today's enriched gold: a deterministic **template** sentence from the
band, the LLM-written **reason**, and `fuzzy` = their composition; every variant
stored, run config decides what `fuzzy` is composed from. Unknown keys are
rejected by the 1.2 reader, so these need schema slots (or a `metadata` home
until then).

| where | field | content |
|---|---|---|
| variable | `name` | proposition (existing slot) |
| variable | `description` | `fuzzy` for the node: credence reason + template composition (existing slot) |
| variable | `credence_template`, `credence_reason` | deterministic band sentence for `σ(β̃)`; the sourceless blurb |
| evidence variable | `description` | `fuzzy` for the observation |
| evidence variable | `observation_template`, `observation_reason` | deterministic two-clause sentence from `p_if`/`p_if_not` bands; the LLM observation text |
| edge (new slot — edges have none) | `proposition`, `fuzzy` | "A makes X more likely" (sign of `w`); composed relation |
| edge | `relation_template`, `relation_reason` | deterministic UP + DOWN sentence from the two factor bands; the LLM up/down clauses assembled |
| constitutive edge | the same `relation_*` | operator wording ("one of the conditions X requires" / "one of the ways X can hold") |
| gate entry (`gates[]` on the child's CPD) | `gate_template`, `gate_reason`, `fuzzy` | the raw gated pair in words; the LLM gate text |
| document | `produced_by.decorator` | nl-wrapper version, topic seed, mode |

## 3. Decoration items

| Item | Text | Slot |
|---|---|---|
| Node proposition | binary claim, strength-neutral; soft rule: natural reading near `q` (the handoff's quality signal — probe in stage 1, advisory) | `name` |
| Node blurb | lands the starting credence `σ(β̃)` in a `PRIOR_BINS` band **[decided]**. **Sourceless for every node** (roots included): a stance carrying the band directly, world flavour allowed, no vouching party — the evidence node is the attestation. No apology ("we know nothing"), no set-aside of causes (that words `β`), no cause cited (blurb gate). "About two to one" odds phrasing stays as the escalation anchor. `SOURCE_LADDER` kept in code, unused here | `description` (+ `credence_template`/`credence_reason`) |
| Additive edge | **two separately worded factors**: an UP clause ("if A turns out true, …") landing the up factor's band and a DOWN clause ("if A turns out false, …") landing the down factor's band, plus the mechanism substance as today. Both halves always. Never `q`, never the raw OR | `metadata.nl.relations[A]` on X |
| Gate node | proposition: "if established, A's bearing on X is [removed / weakened / strengthened / reversed]" (`_UC_PHRASING` generalised to the four `lr_when_gated` cases); its own relation only if its LR ≠ 1 | `name`; `metadata.nl.relations[G]` on X |
| Gate text | "while G holds, [A's bearing on X] carries these factors instead: up …, down …" — the raw gated pair. Lives on the G→X edge, revealed with G; a gate is only revealable after A→X, so A, X and the ungated factors are already on the table and may be named | `metadata.nl.relations[G].gates[A]` (slot pending Q-5.2) |
| Constitutive whole | proposition states the kind of definition without listing constituents ("X holds exactly when every one of its conditions holds" / "…when any of them holds"); partial reveal = the operator over the shown constituents, so the whole's text must not enumerate them | `name`, `description` |
| Constitutive edge S→X | "S is one of the conditions X requires; X cannot hold without it" (and) / "S is one of the ways X comes to hold; it suffices on its own" (or); `leak` worded as a background route if non-zero | `metadata.nl.relations[S]` on X |
| Evidence node | `name` fixed `"{parent}:{label}"`; `description` = the observation (the instrument's positive report, which is what the judge sees) + two clauses indexed by the claim's truth landing `p_if` and `p_if_not` in probability bands — the causal direction, from which `LR₊` follows; may quote its claim (revealed together); categorical: the observed outcome's row | `description` (+ `observation_template`/`observation_reason`) |
| Judge combining rules | NOT a decoration and not shipped by nl-wrapper (evals own the judge instructions). Written up for cross-checking every item above against its number: `docs/judge-combining-rules.md` | — |

Retired: exception-tail ladder, `describe`'s "if none of the causes held"
sentence, the `SOURCE_LADDER` internal "absent any of the factors" rungs, every
clamp passage, `conjunctions`, `undercutter_id`, `diagnostic_lr`, noisy items.

## 4. Leak rules from the reveal protocol

- Node `description` (blurb): self-contained; names no neighbour.
- Edge text: both endpoints are revealed whenever it is shown → may quote both.
- Evidence text: shown with its node → may quote the claim; names nothing else.
- Gate text (on G→X): a gate is revealable only after A→X, so A, X, G are all
  on the table — may name all three.
- Constitutive whole: constituents may be partially revealed → operator only,
  no enumeration; the per-edge text carries "one of the conditions".
- A node reveal shows ONE connecting edge, chosen by the debater; other edges
  to revealed nodes stay unrevealed until revealed alone. Node text therefore
  never presumes any particular edge is visible.

## 5. Pipeline wiring (changed rows)

| Stage | causal-graph mode |
|---|---|
| ingestion | `CausalGraph.from_json`; skeleton = non-evidence variables; `evidence[node]`; gates from `cpd.gates`; `Definition` clusters atomic; `topology="radial"` checks (one hypothesis, cut-vertex geometry) |
| topic / strands | radial-only; behind the switch |
| combined annotation call | proposition + up/down relations per outgoing additive edge; gate node call writes gate text; definitional cluster = one call (whole + constituents + per-edge text); effect nodes as today (narrator = target) |
| 1 deterministic | negation, prop_variety + natural-credence probe (advisory) |
| 2 co-parent gate | parents of an additive node; constituents exempt; gate sources are parents |
| 2a gate gate | {modulated parent, gate source} marginal test |
| 2b restatement | causal pairs; whole↔constituent under the strict-pair rubric |
| 3 reasons | fills: up/down relations (direction split by `up > 1`), gate text, constitutive edge text |
| 3 blurbs | every node: starting-credence blurb; evidence descriptions; one used-list |
| 4 edge gate | judge returns `{up, down}` from the two clauses; each within the band tolerance on the shown factor; backup: implied OR `up/down` within tolerance with direction agreeing **[decided: entries first, ratio backup]**; gated edges judged per gate state |
| 5 prior gate | every blurb, ±0.2 on `σ(β̃)` |
| 5b evidence gate | the two row probabilities ±0.2 **[decided]** |
| 6 blurb gate | internal blurbs must not rest on a listed cause nor set the causes aside |
| write-back | §2; sidecar enriched gold; viewer from pf's enumerator |

## 6. Calibration — the two-frame wording task

The existing `LR_BINS` words were measured on "lend X support / X grounds to
doubt" frames for the full ratio. Now each edge shows two factors in two frames.
Candidate frames to probe (decode in isolation × 3 model tiers, rankings with
intervals, as on 2026-08-25):

- F1 conditional-odds: "If A turns out true, the odds of X rise [word]. If A
  turns out false, they fall [word]."
- F2 multiplier: "A holding would [word] multiply the odds of X; A failing would
  [word] divide them."
- F3 credence-shift (judge-side probability move at the starting credence) —
  rejected in advance: the move depends on the starting point, so the word
  would not transport across nodes.

Decide the frame (Q-4.7), run the probe, re-cut the bands on the per-direction
factor; the asymmetric case (q ≠ 0.5, up and down in different bands) must
read naturally without explaining why.

## 7. Sequencing

1. Adapter over `probability_flow` 1.2 + the interim number contract; fixture
   (spare-key-sized, evidence on every node, one gate, one `and`, one `or`);
   mock. No generator dependency.
2. Prompts (two-frame relations, starting-credence blurbs, gate text,
   constitutive text, evidence text), schemas, gates, probe, viewer, radial
   switch.
3. Band probe (§6) → recut bins.
4. Generator + final schema land → re-point adapter → first generated set →
   blind audit of blurb and factor recovery.

## 7b. Build status (2026-10-06)

**Step 1 — adapter** (`nl_wrapper/causal_graph.py`, tests
`tests/test_causal_graph.py`): done. The only module importing pf 1.2;
`load` → skeleton + attachments + derived numbers; `write_back` through
pf's writer; `legacy_skeleton` bridge.

**Step 2 — the mode end to end under the mock** (this commit): done, with
the gaps listed below.

- Dispatch: `pipeline.run` detects the document, loads it, runs the radial
  stages on the legacy skeleton under `semantics="factors"` (third
  `calibration.SEMANTICS` value, auto-selected, rejected on 0.x input;
  `run(semantics="auto")` is the new default; CLI `--semantics auto`,
  `--hypothesis`). Result carries `document` (pf writer) and `decorations`
  (the sidecar of §2b). CLI writes `decorated.causal-graph.json` +
  `decorations.json`; 0.x renders/viewer skipped.
- Bridge roles: gate node = the modulated edge's `undercutter_id` (a pure
  gate's own edge is not a skeleton edge; graph-level `gates` list);
  constitutive edges = `conjunctions` group with `operator`/`leak`/`when`
  (no skeleton edge); causal edges carry `up`/`down` beside `lr` (direction
  only); node `prior` = starting credence (`credence_source`).
- Relations: `EdgeFactors{if_true, if_false}` assembled "Should the cause
  hold, …. Should it not, …." — in the combined annotation call
  (`COMBINED_FACTOR_BLOCK`, `NodeAnnotationWithFactors[UC]`), the step-3
  fill (`EDGE_FACTORS_SYSTEM`), the ledger (`calibration.factor_phrase`),
  the template (`describe.factor_template`), the edge gate
  (`qc.check_factors`: both factors within ±2 provisional bands, direction
  agreement, implied-ratio backup, confirm-before-repair).
- Blurbs: sourceless `CREDENCE_SYSTEM`, template "Before anything else in
  the case is revealed, …", prior gate / blurb gate prompts re-framed for
  the mode; `SOURCE_LADDER` untouched and unused here.
- New text families + gates: evidence (`reasons.evidence_chunk`,
  `qc.check_evidence` two rows ±0.2 with median escalation), gate text
  (`gate_texts_chunk`, `run_gate_text_gate` on the gated pair),
  constituent text (`constituent_texts_chunk`; whole↔part pairs judged
  under the strict-pair rubric in the restatement gate). Observations join
  the blurb-variety net. Verification sweep rechecks + coverage for
  `evidence_gate` and `gate_text_gate`; `_QC_GATES` extended.
- Annotation prompt: definitional wholes written first with the operator
  rule, constituents written as parts (cause side); operator-aware.
- Oracle mock extended for every new kind; fixture
  `examples/causal-graph-fixture.json` (`tools/make_cg_fixture.py`,
  `tests/_cg_fixture.py`); `tests/test_causal_graph_pipeline.py`.

**Step 3 — closing the step-2 gaps** (2026-10-06): done.
- The hypothesis gets a generated sourceless starting-credence blurb like
  every node (`reasons.blurb_eligible`; its proposition stays fixed); the
  blurb precedes the fixed "question in dispute" sentence in `fuzzy` and is
  judged by the prior and blurb gates.
- Checkpoints persist evidence / gate / constituent text
  (`_write_checkpoint(extras=)`, `_checkpoint_extras`); a resume preloads
  them and generates only what is missing.
- Healing rounds route evidence-gate and gate-text-gate residuals (and
  observation collisions from the variety net) to targeted regeneration
  through the ratchet, with collateral regeneration when a claim or an
  endpoint is rewritten; the verification sweep's variety net includes the
  observations.
- `causal_graph.render_png`: a topology picture through pf 1.2's own
  renderer (ids as labels, evidence nodes, enumerator posteriors), written
  as `causal-graph.png` by the CLI. No interactive viewer yet.
- README section "Probability-flow 1.2 documents (the causal-graph format)".
- Tests: `tests/test_causal_graph_step3.py` (hypothesis blurb, resume,
  healing routes via a misreading judge stub, render).

**Interactive viewer for 1.2 documents** (2026-10-06): `nl_wrapper/cg_viewer.py`
draws its own SVG from a layered layout (causes above effects, barycentre
ordering; evidence squares beside their claim; gates as dashed arrows onto
the modulated edge's midpoint; constitutive links dotted green; edge badges)
and inlines it with a side panel (Numeric / Fuzzy / Parts) for nodes, edges,
gates, constituent links and evidence nodes, with pf 1.2 enumerator
posteriors under the recorded observations and with nothing observed.
`viewer.write_viewer` dispatches to it on a causal-graph gold; the CLI
writes `viewer.html`; `tests/test_cg_viewer.py`. **Radial layout** (same
day): the 0.x argument renderer's layout and edge routing
(`probability_flow.visualization.layout/image` on `feat/effect-cones`) are
ported into `nl_wrapper/cg_radial.py` over the gold dict — depth rings
around the hypothesis (`_depths` mirror rule for the effect side),
d-separated strands in angular sectors with the effect arc at the bottom,
force relaxation pinned to the rings, ring separation, loop uncrossing,
edges bowed clear of nodes — with gates in the undercutter's role (a
layout-only gate→target link for a pure gate, the gate merged into its
source's group, its dashed arrow landing on the modulated edge's drawn arc)
and constitutive links in the conjunction's. The DRAWING is ported too
(`draw_layered`, `_arrow`, `_fit_label`, the coolwarm_r LR colour map,
colourbar and legend, `render_argument`'s edge styles): a matplotlib figure
with gid-tagged hit areas inlined as SVG, exactly as the 0.x viewer did, so
the picture matches the old renders (serif, premise boxes / conclusion
circles, graded edge colours, `or=` labels, dotted purple gates, amber `&`).
A plain-SVG fallback draws the same layout without matplotlib. Radial is the
default layout; `layered` kept as an option. An undecorated document
renders through `gold_from_document` (placeholder names, template text).

**Showcase skeleton** (2026-10-06): `tools/make_showcase_graph.py` →
`examples/showcase-20.causal-graph.json`, 20 claims + 20 evidence nodes
exercising every structure (depth-3 chain with a hard gate, definitional AND
whose part is also a cause elsewhere, a three-parent additive claim with an
inhibiting co-parent and a strengthening gate that carries its own weight, a
definitional OR inhibiting the hypothesis, an effect collider, an effect
chain with a reversing gate, one implicit prior ≠ 0.5). Reveal numbers in
per-variable `metadata` (interim contract). It surfaced one bridge bug, now
fixed: a gate with a weight of its own is a parent of the outcome AND its
undercutter, and the undercutter side-debate walk followed its evidential
edge into the outcome and swallowed the whole cause side
(`pf_core._links_below` excludes an undercutter's own edge into an attacked
target). The variety net now also exempts a claim's own blurb/observation
pair. Mock decoration: 173 calls, 0 final issues.

**Still open** (not code gaps):
- factor band words are the LR_BINS words on the factor magnitude until the
  factor-frame probe (§6); the gated-edge probe is on hold by ruling;
- the final schema field names / weights field / composite-baseline field
  and the generator contract (external).

## 7c. Pre-flight for the first real decoration (2026-10-06)

Target: `examples/showcase-20.causal-graph.json`. Compiled blockers and
questions, in the order they bite.

**Rulings received while closing the code gaps (2026-10-06)**
- A gate node has an implicit prior of 0.5. The "gate unrevealed: raw vs
  blended at `q_G`" question (Q-4.1 / Q-5.3) is therefore moot: raw pairs
  are worded, nothing is blended.
- A gate's sub-graph is DISJOINT from the main graph: it influences the
  main case only through the gated edge's target CPT, exactly as a 0.x
  undercutter side-debate did. The undercutter-cluster chunking, strand
  minting and the "disjoint grounding" demands carry over unchanged.
- The gate is NOT independent of the gated edge's source GIVEN THE TARGET —
  the two interact in the target's CPT (a collider). Marginally, with the
  target left unsettled, they are independent by design; that is what the
  undercut gate already tests (its operative test leaves "whether the link
  carries" unsettled), so the gate's rubric keeps the marginal test.

**Code gaps found while compiling — CLOSED 2026-10-06 (`nl_wrapper/gating.py`)**
- G1 (done) The gate-node phrasing was the 0.x undercutter's (`_UC_PHRASING`
  "makes THAT edge's causal link INOPERATIVE — it voids the edge", the
  "it UNDERCUTS edge …" line, the gate notices at both endpoints, the
  SIDE-DEBATE chunk line, the strand-minting ask "argue that the cause does
  not act on the outcome this time", the undercut-gate repair feedback and
  the undercut-gate judge prompt), all assuming a HARD gate. Every one of
  those sites now goes through `gating.py`, keyed by
  `edge["gate"]["effect"]`: removed → "SWITCHES the link OFF", weakened →
  "DAMPS", strengthened → "AMPLIFIES", reversed → "REVERSES … the other way
  round", each with its own mechanism hints and the shared test (the gate
  alone bears on neither endpoint; it speaks only to HOW the influence
  carries; disjoint grounding). A 0.x graph (no `gate` record) gets the
  legacy strings verbatim, so 0.x prompts are unchanged. The undercut-gate
  judge prompt's hard-gate description is widened for 1.2 families
  (`qc.undercut_gate_system(effects)`), its independence test untouched.
- G2 (done) Stage 1 names "gating side-debates (each a side-condition that
  switches off, weakens, strengthens or reverses one causal link)" and the
  system prompt's structure sentence says "GATED by side-conditions …" when
  the skeleton carries gate records (`topic_select.topic_system`).

**Run-path decisions (yours)**
- R1 Which client: the API CLI (`python -m nl_wrapper … --provider anthropic
  --env-file /Users/chatrik/misc/.env`, Opus 5 by default for generation and
  the restatement judge) or the claude-code-harness driver on the Max
  subscription. The harness driver is broken for the current API
  (`negate_root=` / `root_claim`, no `semantics` / `hypothesis`, 0.x ingestion)
  and would need updating first. Recommendation: API CLI for the first run.
- R2 Topic: a bank topic (`--seed N` or `--topic <id>`, sanitised for safety
  refusals, reproducible) or model-invented (`--world`/`--tone`).
  Recommendation: `--seed`.
- R3 Hypothesis framing: `--negate-hypothesis true|false` (default: coin
  flip).
- R4 `--loadbearing-relations` (renamed from `--loadbearing-lrs` 2026-10-06;
  the old name is gone): on (propositions strength-neutral, the two clauses
  carry everything — your main stream) or off. Recommendation: on.
- R5 `--qc-rounds` (default 3). Spend: the mock needed 173 calls at two
  rounds with nothing to repair; a real run with repairs is 200–300 Opus
  calls, by the 27-Aug runs roughly $6–15. Confirm the budget.
- R6 Gate-text gate under provisional banding: the factor bands are the
  LR words on the factor magnitude and the gated-edge probe is on hold, so
  the gate-text gate (and the edge gate on gated edges) may misfire. Run it
  as advisory for the first run, or let it repair?

**Numbers to confirm (the text will be made to land these)**
- N1 (settled 2026-10-06) `implicit_prior` 0.5 for every claim; the three
  GATE nodes get 1e-10 (an unrevealed gate is as good as absent: its own
  edge's up factor is the whole odds ratio, its down factor 1). Starting
  credences in `metadata` from `tools/make_showcase_graph.py` with the
  judge-doc formula over UNGATED weights (C2 0.352, E1 0.378, E2 0.318,
  E3 0.359, A1 0.366, A2 0.380); definitional nodes at the operator over
  their parts' priors (B 0.27, D 0.44). The hypothesis's baseline is TUNED
  (0.261) so pf's own marginal of H is exactly 0.5, which is its starting
  credence. The blurbs land these; the prior gate holds them to ±0.2.
- N2 (settled) Every node carries an evidence node whose text lands `p_if` /
  `p_if_not`. The hypothesis's certificate has EQUAL rows (0.50 / 0.50), so
  observing it moves nothing: H's marginal with only that evidence observed
  is 0.5 (checked through pf).
- N3 Weights are read from `likelihood_ratios` as ratios (log2 taken); if pf
  renames the field before the run, one accessor moves.

**Known limits the run will show (not blockers)**
- L1 Relation, gate and constituent text exist only in `decorations.json`
  and `gold-graph.json`; the written document carries `name` /
  `description` only until the schema has edge slots.
- L2 A gate with its own weight (G2) is both a stage-1 branch and a minted
  undercutter strand; expect its strand to be planned twice (branch
  domain + minted domain) — the minted one wins for its node.
- L3 Band recovery on edges is measured against the provisional factor
  bands; treat the edge-gate flag rate as data for the probe, not as a
  verdict on the text.
- L4 Stage-1 topic prompts know nothing about definitional nodes (they plan
  by d-separated parent strands; B's parts fall in B's strand) — fine, but
  the OR definition D gets no special planning.

## 7d. pf 1.3 landed — what was wired in (2026-10-07)

Alex's drop (causal-graphs branch, package 1.3.0): `likelihood_ratios` →
`weights` in BITS (breaking); `instrument` swept out for "virtual evidence";
`probability_flow.generate` (seeded generator with cause/effect cones, loopy
structures, gates, virtual evidence, explicit implicit priors, a sampled
ground-truth world, `check_reveal_legal`, `leaks_ground_truth`);
`probability_flow.reveal` (`implicit_prior`, `composite_baseline`,
`starting_credence`, `project`, `sigmoid2` — all in bits); gate sources carry
implicit prior 0 (the one exception to the uniform 0.5); inference engines
pick themselves; the renderer landed.

Wired (all tests green: 41 in the 1.x files, 228 in the 0.x suite):

- **Adapter** (`causal_graph.py`): SERIES 1.3; weights read as bits
  (`cpd.weight`, `Gate.weight_when_gated`); `q` via pf's
  `reveal.implicit_prior` (gate source → 0, also for its OWN edge's factors:
  up = the whole odds ratio, down = 1); starting credence =
  `reveal.starting_credence` (true marginal under the q's, every node kind;
  AND of two parts at 0.5 = 0.25), composite baseline = `reveal.composite_baseline`
  for additive nodes; `credence_source` is now always "reveal". The interim
  metadata keys `starting_credence` / `composite_baseline` are no longer read.
  Closes N3 and the "starting credence from metadata" interim.
- **Hypothesis carries no virtual evidence** (Alex's ruling, enforced by
  `check_reveal_legal`): the fixture and the showcase drop H's evidence node;
  the pipeline already tolerated it. Supersedes the "H gets a VE with LR 1"
  ruling and the equal-rows workaround of 2026-10-06.
- **Ground truth never reaches a prompt**: `load` strips
  `metadata.ground_truth`; `legacy_skeleton` carries no `observed`; the
  viewers read observations from the document; the written document keeps
  both (pf's `leaks_ground_truth` is the test). test_generate_cg scans the
  mock call log.
- **Generator tool** `tools/generate_cg.py` (presets small / medium / large,
  `--seed` / `--seeds 1-20`, `--spec` JSON knobs, `--viewer`). The
  generator's conjunction / disjunction families are NOISY And / Or, which
  this mode refuses, so presets keep them at 0; `logical` definitions are
  not something the generator emits (the showcase covers them).
- **Side effects** (new structure the generator produces): a caused node
  with no path into the hypothesis or any gate — an outcome hanging off a
  cause-side claim. The first generated graph crashed chunking with an
  unowned node. Now `pf_core.side_effects` / `side_effect_cones` /
  `cause_core`; `effect_side` includes them (so they are narrated at their
  own call and written after their causes); `chunk_graph` grows one cone
  per side-effect head away from the cause it hangs off; `top_level_branches`
  folds the cone into that cause's strand; the YOUR NODE line says it is
  NOT an effect of the hypothesis. tests/test_side_effects.py.
- **Showcase** rebuilt on 1.3: weights in bits, gates by
  `weight_when_gated`, no H evidence, implicit priors 0.5 / 0 (gates), H's
  baseline tuned so `reveal.starting_credence(H)` = 0.5 (D = or(D1, D2) now
  reads 0.75 under the q's, B 0.25).

- **Gate topology ruling (2026-10-07, user)**: a gate source carries NO
  direct evidential edge into the gated edge's target, and each gate's
  sub-graph is DISJOINT from the rest of the graph (the 0.x undercutter
  shape). pf's generator violates both, and pf requires the gate source to
  stay a parent of the target ("joins at weight 0"), so "no direct edge"
  is realised as weight 0 = a pure gate. Workaround until the generator is
  fixed: `tools/generate_cg.py --disjoint-gates` (`disjoint_gates(doc)`):
  own weight → 0, the source's other children dropped, a parent kept only
  if its upstream cone touches neither the main graph nor another gate's
  cone, a parentless source becomes a root at its original starting
  credence, unreachable nodes dropped with their evidence; refused when
  the hypothesis itself is a gate source. Applied to gen-11 →
  `examples/generated/gen-11-disjoint.*`, reveal-legal, fresh pf numbers.

- **Stage-3 resume (2026-10-07)** — the 2026-10-06 run lost every gate twice
  (a crash, then a session restart). The checkpoint now persists, after
  EVERY gate, the per-item fingerprint of the text each gate judged it
  against (`judged`) plus the raw QC report; on resume each main-pass gate
  runs with `only=` the items not yet signed off against their current
  text, the verification sweep's existing `_uncovered` logic covers the
  rest, and coverage still proves nothing ships unjudged. A main pass's
  first judgment marks passing items only (advisory flags count as
  passing), so a crash between a failure and its repair cannot resume past
  it. The QC report records `resumed` (stage, items carried, the previous
  report). tests/test_resume_judged.py: a resume after a complete run makes
  zero judge calls; stripping one family's signatures re-judges exactly
  that family.
- **Wall time (harness)**: `CALL_TIMEOUT_S` (env `CLAUDE_CODE_CALL_TIMEOUT`,
  default 420 s) bounds every Claude Code turn — a hung subprocess becomes
  a retried transient instead of parking a barrier; `--detach` on the
  driver re-launches the run in its own session with the log in
  `<out>/driver.log`, so a terminal or Claude Code session going away no
  longer kills it.

## 7e. pf update of 2026-10-08 (still 1.3.0) — what changed and what was wired

pf's drop: gates are now their OWN closed components inside a structure
(`gate_size_range`, cluster tags `"<cluster>.<i>"`, nesting allowed, the gate
source never carries a weight — the 2026-10-07 ruling is the generator's rule,
so `tools/generate_cg.py --disjoint-gates` is GONE); DEFINITIONAL nodes with
constitutive edges and `logical` and / or / at_least k / exactly k / at_most k
plus a small leak (`definitional_prob`, `definitional_leak_range`,
`definitional_operators`; H never definitional, ≥ 2 constituents, never
gated); every variable and evidence node carries `metadata.cluster`;
`reveal.credence(variable, revealed)` is the general number, and an ADDITIVE
node's starting credence is now σ(β̃) (log-odds interpolation) while every
other family marginalises; `project` is exact under gating; D6
decomposition is engine-side only (no document change).

Wired: adapter unchanged except the starting-credence expectation; chunking
handles a definitional whole whose parts straddle the hypothesis (its
effect-side members' effects were orphaned) and a definitional whole with
the HYPOTHESIS as a part (the hypothesis is never a cluster member);
constituent wording for the three count operators and the leak (annotate
`_conj_rule` / `_part_role`, `describe.constituent_template`,
`reasons.CONSTITUENT_SYSTEM` + per-part rule line, the viewer's rule text);
the showcase is now pure-gate (G2 lost its own weight) and carries cluster
tags; presets turn definitions and gate components on
(`definitional_prob` 0.4, `gate_size_range` 1–3) — the noisy families stay
at 0 (ordinary-node noisy And/Or remain refused). examples/generated now
gen-1 and gen-20 (both gates and definitions). The generator still draws
`observed` from its world; the showcase observes every evidence node True.

## 7f. Virtual-evidence text redesign (2026-10-08, user ruling)

A claim's virtual evidence is always observed TRUE on its reveal, so its
text is now (a) the OBSERVATION as a fact that is true in the case — what
the instrument is and what it reported, never a verdict on the claim — and
(b) ONE clause, "Given this, …", saying what that fact being true does to
the claim's odds, landing LR₊ = p_if / p_if_not in the factor bands (the
same reading as a causal edge's up factor). The deterministic template reads
"Given the report on file, the odds of “claim” rise by a noticeable
factor." (band word only, like the edge template — the 2026-10-09 ruling
removed the "about 3x" the first cut carried, since the fuzzy field is what
the game reveals). The evidence gate recovers that one factor (`EvidenceFactor
Estimate`, ±2 bands, direction, escalation to 3 votes) like the edge gate.

The code stays general: the skeleton's `observed` / `factor` follow a
POLICY (`run(evidence_observed=...)`, CLI `--evidence-observed`): "true"
(default, the rule above), "document" (the recorded outcome — LR- for a
negative report, `EvidenceInfo.factor(False)`), "none" (outcome unknown: a
second clause "Had it not been so, …" is generated and the gate recovers
the two row probabilities as before). The document's drawn outcome is never
read by default (ground-truth hygiene).

Measured motivation (run 2, 2026-10-07): under the old two-likelihood text
the judge read p_if +0.21 high and p_if_not −0.12 low, i.e. LR₊ 2.2× (1.1
bits) stronger than gold; "weak" edge factors read +0.85 bits high and
"unlikely" starting credences −0.16 low. Re-measured on run 3 (2026-10-08,
gen20b-s17 × kic9-dimming, `tools/measure_calibration.py`): evidence LR₊
median +0.06 bits (23 judgments, none in the wrong direction, one beyond two
bands), edge UP +0.14 bits, DOWN −0.06 bits. The bands stay.

Still open: noisy CPDs on ordinary nodes (deferred by ruling); factor-band
probe and the band re-cut question above; schema slots for decoration text
(sidecar stays); the coupling gate's volume is the remaining wall-time lever.

## 7g. Edge vocabulary and repair targeting (2026-10-08, user rulings)

- **No ASPIC edge vocabulary in the 1.x path.** A skeleton edge is CAUSAL
  (`etype: "causal"`, `lr` + `up`/`down`); a gate rides on the edge it
  modulates as `gate_id` (read everywhere through `pf_core.edge_gates`,
  which also accepts the 0.x `undercutter_id(s)` spelling); constitutive
  relations are conjunction groups, not edges. There are no strict edges:
  `calibration.is_legacy_strict` exists only for pf 0.x files and is never
  true on a 1.x document, so every "causal edges" loop is every edge. The
  restatement gate's second rubric is the CONSTITUTIVE-pair rubric (part vs
  the whole it helps define; failure kind "rewording"). Chunk fields:
  `kind: "gate"`, `gated_edge`, `gatings`. The 0.x mode keeps pf 0.x's own
  etype values internally until it is removed (user: "we'll remove 0.x
  mode later"). Still carrying the old node-role names: `undercutter_*`,
  `undercut_gate`, `undercut_hints`/`UndercutHint`, `undercutter_domain`,
  the judged-checkpoint key "undercut" — a separate rename once the gate
  QC redesign settles.
- **Repair target = least-bound member.** On any pair/set failure the node
  rewritten is the one whose current text the fewest OTHER nodes are bound
  to (`pipeline._repair_cost`: nodes of chunks that saw it as a boundary
  input/target, the other endpoint of every relation on its edges, the
  members of gate and constituent texts naming it); ties go to the later
  member in chunk order; for a set the most-bound member keeps its text;
  the hypothesis is never rewritten. Replaces the chunk-order
  ("later member") rule, the "first offending keeps" rule and the
  narrator rule for negation/restatement pairs.
- **Verdict net kept**, direction-neutral: a node that rules on a causal
  question settles an edge's question in its own text, on either side of
  the hypothesis.
- **Gate inventory** against non-radial graphs: `docs/qc-gate-inventory.md`
  (the H cut-vertex rule in `qc._evidence_geometry` was the one geometric
  choice behind the co-parent, coupling and cluster gates' exposure).

**Gate geometry decisions (2026-10-08, user, four questions):**
- **Full DAG everywhere.** `qc._evidence_geometry` keeps the hypothesis's
  outgoing edges and walks the hypothesis itself: a cause of H reaches
  every effect of H, two effects of H share H as an ancestor, so both
  kinds of pair are licensed co-parents, never coupling candidates, and
  exempt from the prop-variety net. `qc.PairGeometry` (`exempt`, `meet`,
  `side`) is the one shared rule set for the judged cross-strand gates.
- **Strands = pf cluster tags.** `legacy_skeleton` copies
  `metadata.cluster` onto skeleton nodes; `chunking.cluster_strands`
  builds one strand per integer tag (gate sub-clusters "c.i" stay minted
  strands); `top_level_branches` falls back to the d-separation strands
  for untagged documents. A cluster may hold causes AND effects of H
  (`side: "mixed"`; stage 1 is told). The prop-variety net's cross-strand
  criterion is the strand map (`strand_of=`), components only as fallback.
- **Side-aware framings.** A judged pair is framed by its own meet: the
  nearest node both reach ("shared outcome", the old text) or none
  (`coupling_system("unrelated")`). The strand screen tags every claim
  UPSTREAM / DOWNSTREAM / ASIDE and names the designed connections it must
  not flag; its confirmer drops geometry-exempt pairs (the old bypass) and
  frames each confirmation by the pair's own meet.
- **Every report on file and positive (2026-10-09, user).** pf's generator
  draws each evidence outcome from the sampled world (`_observe_evidence`;
  no `GraphSpec` knob — about three in four come back negative) and the
  decoration words every report as on file and true, so a generated
  document and its text disagreed. Closed on nl-wrapper's side:
  `tools/generate_cg.py` pins every report positive (`--observations
  all-true`, default; `drawn` keeps pf's outcomes), and `causal_graph.
  write_back(evidence_observed="true")` does the same on the decorated
  document, so the viewer's "recorded" column matches the text. Example
  documents and run 3's document rewritten accordingly.
- **0.x mode removed (2026-10-12, user).** nl-wrapper reads probability-flow
  1.x causal-graph documents only: `calibration.SEMANTICS == ("factors",)`;
  the aspic bridge, the odds-ratio / likelihood-ratio wordings, the
  SOURCE_LADDER blurbs, the single-number edge gate, the prior and blurb
  gates, the 0.x renderer/viewer, the 0.x tools and examples and their
  tests are gone (`git log` has them). Hand-built skeleton dicts still run
  through `causal_graph.coerce_skeleton` (lr-only edges become factors at
  q = 1/2). Gate vocabulary throughout (`gate_cluster`, `gate_families`,
  `gate_family_gate`, `gate_hints`/`GateHint`, `gates_of`, strand label
  "<edge>/gate"); the skeleton no longer stamps `topology`.
- **`semantics` parameter and loadbearing-off path removed (2026-10-12,
  user).** `calibration.SEMANTICS` is the string `"factors"` (still
  recorded in the gold graph / QC report / checkpoint); `run()`,
  `_prepare`, `annotate.combined_system_prompt()`, `reasons.
  combined_edge_block()`, `describe.*`, `qc.run_edge_gate` take no
  `semantics`. Node propositions are always strength-neutral
  (`STRENGTH_LOADBEARING`; `STRENGTH_DEFAULT` deleted) — `run(
  loadbearing_relations=)`, CLI `--loadbearing-relations`, and the harness
  driver flag are gone. `--mode nonfuzzy` (proposition core only, template
  fuzzy) stays alive.
- **Decoration stage refactored (2026-10-12, user: survey item 4).**
  `pipeline._decorate` (1,900 lines, eleven copies of judge / repair /
  re-judge / report) is now `nl_wrapper/decoration.py`: every judged gate
  is a `_Gate` row in `GATES` (run, universe, failure key, fingerprint,
  repair route, judge/advisory flags), every validator a `_Det` row in
  `DETS`; `Decoration.run_gate` is the one main-pass flow, `_apply` the one
  repair router (feedback to its channel, then every dependent of a
  rewritten proposition rebuilt: relations, blurb, observation, gate
  texts), `verification` the one sweep, `heal` the one round.
  Behavioural deltas: re-judgment scope is now "previous residuals + items
  whose current fingerprint carries no judgment" everywhere (the per-gate
  changed-endpoint heuristics were a subset); a main-pass recheck also
  covers items the repair touched; the edge gate's restatement repair
  rebuilds the changed node's blurb only (not the whole chunk's); one
  feedback wording per family (main pass and healing used to differ);
  `inhibiting_edges_checked` (read the dead `lr`) dropped from the edge
  gate report. Stage-1 plan helpers moved to `nl_wrapper/strands.py`
  (`strand_map`, `gate_domain_maps`, `node_strands_for`, `cluster_pairs`);
  `Ratchet`, `pkey`, `build_glossary`, `dedup_glossary`,
  `reason_prime_order`, `structure_qc_report` live in `decoration`. Mock
  gen20b-s17 runs match the pre-refactor call counts exactly (146 fuzzy /
  70 non-fuzzy; 49 / 21 / 55 per phase). pipeline.py: 3,480 → 1,176 lines.
- **0.x names and skeleton furniture retired (2026-10-12, user: survey
  items 5–7).** Names: `relations` (was `lr_reasons`), `blurbs` (was
  `prior_reasons`); gold / sidecar fields `relation_template`,
  `relation_reason`, `credence_template`, `credence_reason`, `credence`
  (the sidecar's `prior` number key is now `credence` — a FORMAT CHANGE
  for consumers of decorations.json; `relation_*` / `credence_*` were
  already the sidecar's spellings); `run()` kwargs and CLI flags
  `--relation-template/--relation-reason/--credence-template/
  --credence-reason`; checkpoint keys `relations` / `blurbs` (old
  checkpoints resume with no generated text); calibration `CREDENCE_BINS`
  / `credence_bin_index` / `credence_to_phrase` / `phrase_to_credence`,
  `FACTOR_BINS` / `factor_bin_index` (direction "up"/"down"); `reasons.
  blurbs_chunk`. LLM call kinds (`prior_blurbs`, `edge_reasons`) are
  unchanged so call logs stay comparable across runs. Skeleton:
  `causal_graph.skeleton` (was `legacy_skeleton`); nodes carry `id`,
  `name`, `credence`, `credence_source`, `kind`, `operator`, `desc`,
  `cluster`, and the hypothesis node `hypothesis: true`
  (`pf_core.hypothesis_id`); `ntype`, `x`, `y`, `label` are gone, an axiom
  is a root at credence 1 (`pf_core.is_axiom`), prompt roles come from
  `pf_core.node_role` (hypothesis / axiom / root claim / outcome); edges
  carry `id`, `source`, `target`, `up`, `down` (+ `gate_id`, `gate`) —
  `etype`, `lr`, `label` gone. `coerce_skeleton` still accepts every old
  spelling for hand-built dicts (tests, tooling) and the two example
  skeletons were converted. Prose: "1.2" → "1.x", the 0.x / legacy /
  native / aspic / undercutter / defeasible / premise wording removed from
  package docstrings, README, tests and tools (removal notes kept).
  build_benchmark/tools/decorate_graphs.py (other repo, untouched) still
  reads `prior_reason` / `lr_reason` / `lr` from the gold.
- **Small deletions (2026-10-12, user: survey items 8–12).** Unreferenced
  code gone: `describe._predicate_cond`, `chunking.evidence_cone` and
  `annotate_dsep_branches`, `pf_core.find_cycle`, `topic_select.
  _gated_edges`, `pipeline._domain_for`, `calibration.vocabulary_block` /
  `EDGE_CAUSAL`, `gating.effects_by_edge`, and `reason_prime_order` (a
  no-op since the relation prompt became one family; the relation fan-out
  now runs in chunk order). `reasons.split_factor_relation` stays as the
  frame's documented inverse. `nl_wrapper/viewer.py` folded into
  `cg_viewer` (`python -m nl_wrapper.cg_viewer`, `cg_viewer.main`;
  `tools/graph_viewer.py` unchanged in use). `coerce_skeleton` accepts
  the current shape only, plus `lr`-only edges (the tests' hand-built
  graphs) — `ntype`, `prior`, `label`, `x`/`y`, `etype`, `undercutter_id`
  are no longer read anywhere. `credence_source` left the skeleton, gold,
  sidecar and viewer (always "reveal" for a document; it stays on the
  adapter's `NodeInfo`); `kind` and `operator` stay — both are read.
- **Viewer picture = pf's tree (2026-10-09, user).** `nl_wrapper/cg_tree.py`
  draws the document with `probability_flow.viz.render` (ids as box labels,
  evidence chips renamed with their claims) and overlays hit areas from
  `viz.layout` (node boxes, edge bends, gate poles) and from the chip text
  artists; `cg_viewer.write_viewer(layout_name="tree")` is the default,
  "layered" the no-matplotlib / no-document fallback. `cg_radial.py` (the
  0.x radial port over the gold dict) is deleted: the radial picture is the
  0.x viewer's only.
- **Blurb gates retire under "factors"; observation gate added.** The
  prior gate and blurb gate run only for 0.x semantics. `qc.
  run_observation_gate` (kind `qc_observation`, schema
  `ObservationIndependence`) judges every claim's fact on file against its
  linked claims (`qc.linked_claims`: edge partners, constitutive fellows,
  gates on its edges): the instrument must read on its own claim only.
  Wired as step 5c with recheck, coverage ("observation_gate"), resume
  fingerprints ("observation") and final-pass routing to the evidence
  family.

## 8. Ledger (cumulative)

Settled: hypothesis field; metadata as the text slot; no causal tables; logical
operators; fixed evidence names; one gate per edge; flow frozen; unrevealed =
`q`; starting credence `σ(β̃)` per node; two q-corrected factors per edge, never
`q`/OR/`β`; all nodes annotated and VE'd; effects fully in scope; noisy out of
scope; constitutive + gating explicit; radial topology switch; reveal protocol
(node + connecting edge + VE; edge-alone reveals); banding recalibrated on odds
ratios with separate up/down wording; numbers precomputed in the JSON.

Reversed from draft 3: relations are odds factors not probability pairs;
internal blurbs return; effect cones stay in scope (user) rather than VE-only.

Deferred to pf (assume provided): schema field names, weights representation,
composite-baseline field, generator.

## 9. Open questions

Round-5 outcomes (2026-10-06, see §7c rulings): gate nodes have implicit
prior 0.5, so Q-4.1 / Q-5.3 (raw vs blended with the gate unrevealed) are
CLOSED — raw pairs only; gate sub-graphs disjoint from the main graph
(undercutter-cluster model confirmed); gate ⟂ source only marginally (they
interact in the target CPT) — the undercut gate's marginal test stands.
Effect-aware gate phrasing shipped (`nl_wrapper/gating.py`).

Round-4 outcomes (2026-10-06): Q-4.1 raw values worded, blend undecided;
Q-4.2 gate only after its edge; Q-4.3 weights log2 + q, nl-wrapper computes;
Q-4.4 starting credence; Q-4.5 one edge per reveal; Q-4.6 no instructions in
metadata, how-to doc only; Q-4.7 probe both frames; Q-4.8 reopened as Q-5.1;
Q-4.9 confirmed.

Round-5 outcomes (2026-10-06): Q-5.1 sourceless blurbs for all nodes, ladder
kept in code; Q-5.2 decoration fields added to the JSON (proposal §2b), not
metadata; Q-5.3 wording for raw, gated-edge band probe ON HOLD until the judge
rule is decided; Q-5.4 nothing worded backward — non-evidence effects are never
observed, evidence is observed positive on reveal.

Remaining open (not nl-wrapper's to decide): the judge rule for an unrevealed
gate (raw vs blend); the general topology (pf); the final schema field names,
weights field and composite-baseline field; the generator contract (Q-3.1).

Round 5 as asked (kept for the record):

- **Q-5.1 Blurb register for all nodes.** The "register" is `SOURCE_LADDER`: a
  fixed, corpus-wide ladder of seven attestation archetypes aligned to the
  `PRIOR_BINS` bands (anonymous letter → market rumour → contested claim →
  official record → standard reference → stipulated) through which a root's
  blurb lands its prior by saying *who vouches* for the claim ("Nothing but
  market rumour attests this"), while internal nodes used a background-rate
  register ("absent any of the factors…", now wrong because it words `β`).
  Under the new model every node lands a starting credence AND every node has
  an evidence node. A source-credibility blurb is itself an attestation — the
  very thing the evidence node now models, and the format forbids two
  attestation channels on one variable. Options: (a) roots keep the source
  register, internals get a sourceless stance; (b) **all nodes get a sourceless
  stance** ("Going in, treat it as likely that…", band word carried directly,
  world flavour allowed but no vouching party) and the evidence node is the one
  attestation. [(b); the handoff's own template is sourceless; the prior gate
  machinery is unchanged, the blurb variety net shrinks to flavour.]
- **Q-5.2 Metadata for relation text.** "Don't write into metadata" was said
  of the judge instructions. Does it extend to relation text, i.e. should
  per-edge text wait for a schema slot (edges have none today) rather than
  live under variable `metadata.nl`? [metadata until the schema lands.]
- **Q-5.3 Gate unrevealed.** Raw (undercutter-like) vs blended at `q_G` — the
  edge-gate target for a gated edge depends on it. [raw; decide before the
  band probe.]
- **Q-5.4 Backward propagation from effects.** The forward rule and the
  evidence factor are worded; the factor an observed effect applies to its
  cause is context-dependent (`judge-combining-rules.md` §6). Does nl-wrapper
  word anything for it, or is it entirely the judge's arithmetic? [nothing
  extra worded.]

Superseded round-4 list kept for the record:

- **Q-4.1 Gated-edge factors.** With G unrevealed the amendment blends the
  weight at `q_G`. Does the precomputed JSON give the A→X pair blended (for the
  A→X text), plus the G-true pair (for the gate text), or only the two raw
  pairs? [blended pair on A→X, G-true pair on the gate text; G-false pair
  unnecessary since the blend already prices it.]
- **Q-4.2 Gate text leak.** G can be revealed while A is not. Does the gate
  text name A anyway (accepting the leak), avoid naming it ("the route to X
  that G cuts off"), or is the gate text shown only once A→X is revealed?
  [shown only once A→X is revealed; else unnamed.]
- **Q-4.3 Exactly what is provided.** Are `up`/`down` given directly as odds
  ratios on every edge including evidence edges, or does nl-wrapper derive
  them from log weights (base?) and `implicit_prior`? [given directly; base
  declared in the document if ever derived.]
- **Q-4.4 Blurb target.** Confirm decorating the starting credence as a
  probability (not the composite baseline as log-odds). [yes.]
- **Q-4.5 Multiple connecting edges** on one reveal: all shown? [all.]
- **Q-4.6 Judge instruction owner.** nl-wrapper drafts, benchmark owns?
  [yes.]
- **Q-4.7 Factor frame.** F1 or F2 for the band probe, or probe both? [both,
  pick the one with the cleaner monotone ranking.]
- **Q-4.8 Roots.** Roots now carry evidence too. Keep the source-credibility
  register for their blurb, or the same plain starting-credence stance as
  every other node? [keep source register; the evidence node is the second
  channel.]
- **Q-4.9 Constitutive whole wording.** Confirm the whole's text may not
  enumerate its constituents (partial reveal). [confirmed by the protocol.]
