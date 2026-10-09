# nl-wrapper

Dress a **Bayesian-network argument graph** in **natural language**: a
one-line proposition for every claim, plus worded, blind-QC-gated
descriptions of every prior (source-credibility blurbs) and every
causal link (two-clause relations: mechanism + exception) — the decorated **gold graph**
that debate benchmarks consume.

```
   graph.json ──▶  gold-graph.json  (+ glossary.json, qc_report.json)
   (gold BN)       (every node/edge: proposition + worded `fuzzy`)
```

The pipeline reads a formatted graph JSON in and writes out the glossary,
the enriched gold graph, a per-gate QC report, PNG visualizations, and a
full API call log.

---

## Pipeline

| # | Stage | Module | What it does |
|---|-------|--------|--------------|
| 0 | Chunk | `chunking` | Split the graph into d-separation-aware chunks (usually ≤5 nodes, the hypothesis always alone in a chunk, undercutter heads co-located with the chunk that narrates the edge they attack; effect cones below the hypothesis chunked after the cause side). |
| 1 | Topic | `topic_select`, `topics` | Pick / generate the debate's hypothesis, world, tone, and per-branch sub-topics. |
| 2 | Annotate | `annotate` | Write a one-line **proposition** for every node → the glossary. By default one node per call, serially from the hypothesis outward, each call also writing the relations of the node's outgoing edges against the case ledger so far (see [Annotation](#annotation)); per-node salvage: one bad proposition costs only its own node's retry. |
| 3 | Decorate | `reasons`, `qc` | LLM-written edge relations (mechanism + exception) + baseline blurbs, deterministic validators, blind QC gates with targeted repair, then verification / healing rounds (see [QC](#qc-gates-verification-healing)). |

Supporting modules the stages call — not steps in the sequence:

| Module | Role |
|--------|------|
| `describe` | Add `proposition` + `fuzzy` (numbers → words) to every node/edge, composing the fuzzy from the reason/blurb components per the mode flags. |
| `reasons` | Per-edge two-clause relations (a *mechanism* — how the cause brings its outcome about or holds it off — and an *exception* — how the outcome can still go the other way; promoting and inhibiting edges get separate dedicated prompts) and per-node baseline blurbs registered to the calibration `SOURCE_LADDER` (a source archetype for a root, a background rate for an outcome with causes). |
| `qc` | Decoration QC: deterministic validators (negation/restatement, dangling references, verdict-shaped claims, blurb source-variety) + blind judge gates (edge-strength recovery / restatement / cause-as-stated / mechanism direction, baseline band, co-parent independence, baseline-vs-causes independence). |
| `pf_core` | Adapter over the `probability-flow` engine (typing, inference, d-separation, cycles). |
| `calibration` | Map node / edge numbers ↔ calibrated phrases ("unlikely", "weak support", …), the source-credibility ladder, and the **number semantics** (what `lr` and `prior` mean — see [Number semantics](#number-semantics)). |
| `schemas` | The Pydantic types exchanged with the model. |
| `client` | The single LLM client (`LLMClient`), built on native **orchestral**. One class, two providers (`--provider anthropic\|groq`); structured output, provider-native reasoning, prompt caching, retries with backoff, running usage/cost, CSV logging, and an offline mock. See [Providers](#providers). |
| `batch_client` | The same `structured()`/`text()` surface over the providers' batch APIs at 50% token price (`--batch`). |
| `render` | Graph → PNG. Runs in the CLI (`main()`), **not** `run()`. |
| `pipeline` | The orchestrator. `run()` does all computation and returns data; the CLI `main()` is the only part that touches the filesystem (writes JSON, calls `render`). |

Benchmark building (generate graphs → pin hypothesis priors → tune LRs →
decorate → package with an HTML explorer) lives in the **benchmarks repo**
(`tools/make_benchmark.py` there); this repo is the decoration engine it
calls, and it accepts the generator's native graphs directly (see
[Input format](#input-format)).

**Decorating a SET of graphs** (50–100): use `tools/decorate_set.py` —
one process, every graph in a thread, all sharing ONE API budget
(`--budget N` = max in-flight calls process-wide; the cap is counted per
actual API call at the client). Per-graph resume is on by default, so
rerunning the tool after a crash or Ctrl-C continues from each graph's
checkpoint; a summary table and `set_summary.json` land at the output
root. Do NOT launch big sets as one CLI process per graph — the caps
don't coordinate and you'll hit rate-limit storms.

---

## Install

Requires Python ≥ 3.11.

```bash
pip install -e .
```

This installs the dependencies: `probability-flow`, `orchestral-ai`,
`pydantic`, and `matplotlib`. Batch mode needs the extras:
`pip install -e ".[batch]"`.

---

## Providers

There is **one** LLM client (`nl_wrapper.client.LLMClient`), built on native
**orchestral**. It exposes exactly what `run()` calls — `structured()` /
`text()` / `usage_total()` — and the *only* per-provider difference is which
`orchestral.llm` class it instantiates. Pick the provider with `--provider`
(and optionally `--model`):

| `--provider` | orchestral class | Default model | Needs | Reasoning knob |
|--------------|------------------|---------------|-------|----------------|
| `groq` (default) | `orchestral.llm.Groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` | `reasoning_effort` |
| `anthropic` | `orchestral.llm.Claude` | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` | adaptive thinking + effort |

```bash
# same graph, either provider — key is read from the env / --env-file
python -m nl_wrapper examples/example-graph.json --provider anthropic -o out/ --env-file /path/.env
python -m nl_wrapper examples/example-graph.json --provider groq      -o out/ --env-file /path/.env
```

The client errors clearly at construction if the selected provider's key is
missing. Structured stages use orchestral's structured output (native
json-schema constrained decoding on Groq; a schema-validated forced-tool
fallback on Claude); cost comes from orchestral's per-Agent accounting (no
hard-coded rate table).

**Prompt caching** is requested by default on every call
(`LLMClient(prompt_cache=True)`; Groq ignores the knob). The pipeline is
shaped to exploit it on Anthropic models: run-stable context lives in the
system prompts (one cacheable prefix per prompt family), and every parallel
fan-out **primes** the cache — the first call completes before the rest fan
out and read the entry at 0.1×. Cache reads/writes are tracked in
`usage_total()` and the CSV log.

**Why Groq.** The open models come back schema-valid by construction on the
structured stages and are far cheaper/faster. Measured on argument-graph
decoration (the default pipeline):

- single 43-node graph: **~$0.008 / ~6 s** (gpt-oss-120b) vs ~$0.20 / ~106 s (Sonnet 4.6)
- full 16-graph batch: **~$0.11 / ~29 s** (graphs run in parallel) vs ~$3.0 / ~30 min (Anthropic, sequential)

→ roughly **26× cheaper** per graph and **60× faster** on the batch.

**Default model distribution.** A blind-judge audit (see
`client.DEFAULT_MODELS`) showed the cheap open model judges the prior,
edge-direction, co-parent, and blurb gates at or near the strong model's
level, but is blind to restatement. The default is therefore: **generation
and all gates on groq/gpt-oss-120b, the restatement gate on
claude-sonnet-5** (`--judge-provider` / `--judge-model` override it;
`--judge-provider none` puts everything on the main client). The judge's
spend is reported separately in `qc_report.json`'s `usage` section.

**Per-task routing.** Any task can run on any model: pass
`run(..., models={...})` — a dict mapping task names (`topic`, `annotate`,
`reasons`, `blurbs`, `edge_gate`, `prior_gate`, `coparent_gate`,
`blurb_gate`, `restatement_gate`, `default`) to a `"provider/model"` spec
or a ready `LLMClient` — or the CLI `--models` flag with the same dict as
JSON. Spec-built clients inherit the main client's effort/caching/log
settings, identical specs share one client, and per-model spend appears
as `usage.by_model`. An explicit `judge_client` wins over a
`restatement_gate` entry.

---

## Quick start

The repo bundles a sample input graph at `examples/example-graph.json` (a
19-node / 18-edge debate graph with strict edges, undercutters, and axioms).

**Offline** — exercise the whole pipeline with no API key (a built-in oracle
mock stands in for the model):

```bash
python -m nl_wrapper examples/example-graph.json --mock -o out/
```

**Real run** — needs `ANTHROPIC_API_KEY`. Either export it, or point at a
`KEY=VALUE` file with `--env-file` (the file is read for credentials only):

```bash
python -m nl_wrapper examples/example-graph.json -o out/ \
    --env-file /path/to/.env --world "a courtroom drama"
```

**Reproducible debate** — pin the hypothesis/world/tone from the bundled topic bank:

```bash
python -m nl_wrapper examples/example-graph.json -o out/ --seed 42 --env-file ...
```

> The seed pins only the *debate* (hypothesis, world, tone). Model outputs
> still vary run-to-run: adaptive thinking forces temperature 1 and the API
> exposes no sampling seed.

---

## Outputs (in `-o <dir>/`)

| File | Contents |
|------|----------|
| `glossary.json` | `node_id → one-line proposition`. |
| `gold-graph.json` | Input graph + this run's propositions + the gold numbers, each node/edge carrying a `proposition` and a `fuzzy` (words-not-numbers) description — plus every composed fuzzy variant whatever the flags: `prior_template` / `lr_template` and the raw `prior_reason` / `lr_reason` (the both-on composition is `fuzzy` itself). A top-level `semantics` key records the number reading the text was rendered under (see [Number semantics](#number-semantics)). |
| `qc_report.json` | Per-gate QC results: what was checked, flagged, repaired, and left unresolved; the verification sweep(s); healing-round before/after diffs; and the spend breakdown. |
| `decoration_checkpoint.json` | Atomic progress checkpoint (topic, annotations, reasons, blurbs) — see `--resume`. |
| `input-graph.png` | The input graph (generic node labels). |
| `gold-graph.png` | The input topology with the gold propositions as node labels. |
| `api_log_<ts>.csv` | One row per model call: full inputs, outputs, thinking, tokens (incl. cache reads/writes), cost, timing, and a stage/round `context` stamp. |

---

## Input format

The pipeline accepts **either schema** and detects which it was given:

- **native** — a probability-flow `Argument.to_dict()` payload (nodes carry
  `type`: root/premise/conclusion — `root` being probability-flow's own
  name for the hypothesis node; edges `support/defeas`/`rebut`/
  `undermine`/`strict`), exactly as the generator writes it. It is
  converted internally (`pf_core.from_native`), and `gold-graph.json` is
  then the **superset**: the native payload with every decoration field
  grafted onto its nodes and edges (`desc` dropped — `proposition` is the
  canonical claim field).
- **legacy** — the pipeline's working shape, below; `gold-graph.json` is
  then the enriched legacy graph.

A legacy graph is `{"nodes": [...], "edges": [...]}` in this shape:

```jsonc
{
  "nodes": [
    {"id": "hypothesis", "label": "Hypothesis", "ntype": "hypothesis",      "prior": 0.39, "desc": "", "x": 0, "y": 0},
    {"id": "node-1", "label": "...", "ntype": "ordinary",  "prior": 0.55, "desc": "", "x": 0, "y": 0},
    {"id": "node-7", "label": "...", "ntype": "axiomatic",  "prior": 1.0,  "desc": "", "x": 0, "y": 0}
  ],
  "edges": [
    {"id": "e1", "source": "node-1", "target": "hypothesis",
     "etype": "defeas", "lr": 4.82, "label": "", "undercutter_id": "node-5"}
  ]
}
```

- **Node `ntype`**: `hypothesis` (the contested question — files written
  before the terminology switch say `root` here and still load), `ordinary` / `conclusion`
  (defeasible claims carrying a `prior` number), or `axiomatic` (taken as
  given).
- **Edge `etype`**: `defeas` (a defeasible causal link, direction encoded by
  the `lr` number — `>1` the cause promotes the outcome, `<1` it inhibits
  it) or `strict` (the cause necessarily brings the outcome about,
  `lr: null`). `undercutter_id` (optional) names a node that, if true,
  *voids the link* (the cause does not act on the outcome that time)
  rather than acting on the outcome itself.
- **What the numbers mean** is governed by the number semantics below; the
  field names are historical.

`x`/`y` are layout hints (unused by the pipeline). To generate your own test
graphs, see `tools/` (`make_example_graph.py`, `generate_graph.py`).

---

## The causal convention

Edges point in the **causal direction**: an edge `X -> Y` means the
source `X` (the **parent**) is a *cause* — a condition, act, or event —
acting on the outcome `Y` (the **child**). Nodes with no parents are
**roots** (conditions the case gives no cause for); the **hypothesis** is
the outcome in question. Edges may run into it (its causes, and their
causes above them) and out of it (its **effects** — see below). Every
stage reads the graph this way:

- **Annotation** writes each proposition as a condition or event that sits
  *upstream* of the outcomes it points to — never a record, trace,
  symptom, or measurement *of* an outcome (those are its effects, and an
  arrow from them would run backwards). Co-parents must be independent
  causes of their shared outcome; propositions never rule on the outcome
  ("conditions, not verdicts") and never append the outcome ("no causal
  tails").
- **Relations** are two clauses, both written for the world in which the
  cause holds: the *mechanism* (how the cause brings the outcome about,
  or holds it off) always leads; the *exception* (how the outcome can
  still go the other way despite the cause) follows after "That said,"
  and its rarity or commonness carries the calibrated band.
- **Baselines**: a root's blurb is a source archetype vouching for the
  condition; an outcome's blurb is a *background rate* — how often such
  an outcome comes about when none of the causes the case puts forward
  for it hold, which is exactly the engine's `P(node | all causes false)`.
- **QC** judges in the same direction: the edge gate estimates how much
  the cause multiplies the outcome's odds and checks that the mechanism
  clause pushes the stated way; the co-parent gate checks that the causes
  of one outcome are independent with the outcome unsettled; the
  undercut gate checks that an undercutter voids the link without making
  the cause itself more or less likely; the baseline gate checks that an
  outcome's background rate does not rest on any of its listed causes.

### Effect cones below the hypothesis

A graph may also carry edges **out of** the hypothesis. The nodes reached
that way are its **effects** (`pf_core.downstream_ids`): what the
hypothesis would bring about, what those bring about in turn, and any
independent **co-causes** of those effects (a root feeding an effect
alongside the hypothesis). Each child of the hypothesis heads an **effect
cone** (`pf_core.downstream_cone`: its descendants plus their co-causes),
and children whose cones overlap form one strand; effect strands are
d-separated from each other and from every cause strand *given* the
hypothesis, which is therefore the case's single cut vertex.

What changes on the effect side, and what does not:

- **Narration.** Every edge's relation is written at ONE endpoint, its
  **narrator** (`pf_core.narrator`, `chunking.narrators`): the *source* for
  an edge on the cause side, the *target* for an edge into the effect
  side — always the endpoint written later. The hypothesis is never a
  narrator (its proposition is fixed by the topic stage). Step-3
  generation, repairs, seed invalidation, healing, and undercutter
  co-location all key off the narrator.
- **Order.** Annotation runs hypothesis-outward in both directions:
  every cause strand first (targets-first, as before), then every effect
  strand, parents-first — an effect's call comes after all of its causes
  and writes its proposition together with the relations of its
  **incoming** edges. An undercutter of an effect-side edge follows the
  effect that narrates it.
- **Prompts.** An effect node is told it lies below the hypothesis and is
  held to the mirror of the cause rule (`EFFECT NODES` in the annotation
  rules): it must be what its causes *produce* — a consequence, record,
  trace, measurement, or later event — never a verdict on or restatement
  of a cause, and a *separate* consequence from its fellow effects given
  their shared cause. The topic stage plans effect strands as
  consequences (`_branch_table`, `BRANCH_SYSTEM`, the strand audit) and
  the strand map tags them `(EFFECT strand)`.
- **Numbers.** An effect-side edge is shown as its odds ratio exactly like
  any other edge. The likelihood ratio a *reveal* of an effect applies to
  the hypothesis (`calibration.diagnostic_lr`, other causes clamped
  false) is computed on request but not rendered.
- **Gates.** The relation contract, the edge gate, the restatement gate,
  the undercut gate and the baselines are unchanged (an effect gets a
  background-rate blurb; a co-cause root gets a source archetype). The
  co-parent gate now also covers an effect's causes, and never rewrites
  the hypothesis when it is named — the other cause is repaired. The
  variety nets and the coupling pre-filter treat the hypothesis as a cut
  vertex: ancestry through it exempts nothing, so two effects sharing an
  invented entity, or an effect sharing one with a cause, are
  cross-strand failures. There is no separate co-child gate yet.

Known limits: probability-flow still compiles only the hypothesis's
*ancestors*, so posteriors, beliefs and the rendered pictures
(`input-graph.png`, `gold-graph.png`, the viewer's map) omit effect nodes
until the engine's closure includes descendants; conjunctions on the
effect side are untested. `examples/example-graph-downstream.json` is the
sample graph with two effect cones (a co-cause, an undercut effect edge,
a strict effect link).

---

## Number semantics

The `lr` and `prior` fields are *named* after likelihood ratios and prior
probabilities, but that is not what the engine does with them. A node's
conditional distribution in probability-flow is

```
logit P(node | inputs) = logit(prior) + Σ over TRUE inputs of log(lr)
```

so an edge's `lr` is an **odds ratio** — the factor the outcome's odds are
multiplied by when the cause holds, relative to when it does not, all
else fixed — and a node's `prior` is its **baseline probability**: how
likely the claim is when *none* of its causes hold (for a root — a node
with no parents — simply its probability). Every worded rendering of
a number in nl-wrapper — the deterministic template sentences, the ledger
lines in the combined annotation calls, the blurb brief, the definitional
paragraph of each blind judge gate, the viewer's Numeric tab — states the
number's meaning per the **`--semantics`** mode (`run(semantics=...)`):

| Mode | Edge `lr` reads as | Node `prior` reads as |
|------|--------------------|-----------------------|
| **`odds`** (default) | an odds ratio: "promotes *Y* (moderate) — if it holds, it multiplies the odds that *Y* is true by *N*x, relative to it not holding" ("inhibits … divides …" below 1) | the baseline given none of the node's causes: "If none of the causes the case puts forward for it held, the claim … would be likely to be true" (roots — no parents: "Taken on its own, the claim … is likely to be true") |
| `lr` (legacy) | a likelihood ratio: "this evidence is *N*x more likely to occur if *Y* is true than if *Y* is false" | a marginal prior: "Before the other evidence in the case is weighed, the claim … is likely to be true" |

`odds` is the reading that matches the engine and is the default. `lr` is
kept so artefacts decorated before the switch reproduce byte-for-byte, and
as the slot for a future input schema that carries genuine likelihood
ratios and marginal priors (which would need converting before inference —
nothing converts today; the mode changes *wording only*). The calibrated
band words and bins are shared by both modes. The enriched gold graph
(`semantics`), the QC report (`semantics`), the checkpoint (a resume under
a different mode logs a warning) and the viewer all record the mode; a
graph without the key is shown under the engine's (`odds`) reading.

In the debate game an unrevealed claim is treated as *not holding*, so the
odds reading is also the operational one: a judge starts each outcome at
its baseline and multiplies its odds by the edge's factor when a cause is
revealed — exactly the engine's computation. The relation text is written
the same way (both clauses for the world in which the cause holds — see
[The causal convention](#the-causal-convention)).

---

## Probability-flow 1.3 documents (the causal-graph format)

A document in probability-flow's 1.3 format (`"format":
"probability-flow/causal-graph"` — variables, `causal`/`constitutive` edges,
a tagged-union CPD per variable with **weights in bits**, virtual-evidence
nodes, gates, a top-level `hypothesis`) is detected on input and decorated
under the **`factors`** semantics, the reveal-game reading (design:
`docs/cpt-schema-mode-spec.md`; the judge's arithmetic it has to match:
`docs/judge-combining-rules.md`). The reveal-game numbers come from pf's
own `probability_flow.reveal` module, never re-derived here:

- a node's number is its **starting credence** — `reveal.starting_credence`,
  the node's marginal with every unrevealed parent at its implicit prior
  (`metadata.implicit_prior`, 0.5 by prescription; a **gate source is 0**,
  so a gated edge decorates as if the gate were absent until the gate is
  revealed) — and every node, the hypothesis included, gets a **sourceless**
  blurb landing it;
- an edge carries **two q-corrected odds factors**: what the cause turning
  out TRUE multiplies the outcome's odds by, and what it turning out FALSE
  multiplies them by; the relation is two clauses, one per truth state
  ("Should the cause hold, …. Should it not, …."), and the edge gate recovers
  both factors;
- a **gate** (a parent that replaces another edge's weight while it holds)
  rides the undercutter machinery — it is revealable only after the edge it
  gates — and gets its own two-clause text for the gated pair;
- a **definitional** node (constitutive edges, `logical` `and`/`or`) is
  written first, its constituents as parts of it; each part gets a sentence
  on its role in the definition;
- every claim's **evidence node** — every claim but the hypothesis, which is
  what the game infers — gets its observation written as a FACT on file
  (the game's rule: a claim's virtual evidence is observed positive on its
  reveal) plus one clause saying what that fact being true does to the
  claim's odds, landing LR₊ in the factor bands and judged as one factor
  (`--evidence-observed true`, the default; `document` writes for the
  recorded outcome, `none` words both outcomes — kept for a future game);
- a **side effect** — an outcome hanging off a cause-side claim that is an
  effect of neither the hypothesis nor a gate (pf's generator grows them
  freely) — is an effect-side node: chunked in its own cone grown away from
  the cause it hangs off, written after it, in that cause's strand.

Edges of a 1.x skeleton are **causal** only (`etype: "causal"`); a gate rides
on the edge it modulates as `gate_id`, constitutive relations are conjunction
groups. Strands are pf's **cluster tags** (`metadata.cluster`, copied onto
skeleton nodes; one strand per integer tag, a strand may hold causes and
effects of the hypothesis alike), falling back to the d-separation grouping
for untagged documents. The QC geometry is the **full DAG**: dependence
through the hypothesis is modelled like any other, so a cause and an effect
of the hypothesis (or two of its effects) are never judged for coupling;
judged pairs are framed by the nearest claim both reach, or as unrelated.
Under the factors semantics the prior and blurb gates do not run (a
starting-credence blurb is a sourceless band stance); the **observation
gate** judges every claim's fact on file against its linked claims instead
(the instrument must read on its own claim only). On any pair or set
failure the node rewritten is the one bound to the fewest other nodes'
existing decorations.

A generated document carries the sampled **ground-truth world** (per
variable `metadata.ground_truth`). pf draws each evidence node's `observed`
outcome from that world too (no generator knob), but the reveal game has
every report on file and positive, so `tools/generate_cg.py` pins every
report `observed: true` (`--observations drawn` keeps pf's outcomes) and the
write-back does the same under `--evidence-observed true`, so the decorated
document agrees with its text. Neither ever reaches a prompt: the adapter strips the world from
what it exposes and the prompt-facing skeleton carries no observations; the
written document carries both through untouched (pf's own `leaks_ground_truth`
is the test).

`nl_wrapper/causal_graph.py` is the only module that imports the 1.x package
(`probability_flow.CausalGraph`, the 1.3 series); the 0.x adapter (`pf_core`)
and it cannot share one environment — the two packages have the same import
name — so the 0.x imports are lazy and the 1.x tests skip themselves under 0.x:

```bash
# the 1.3 mode (pf checkout on the causal-graphs branch)
PYTHONPATH="<pf checkout>:." python -m pytest tests/test_causal_graph.py tests/test_causal_graph_pipeline.py tests/test_generate_cg.py
PYTHONPATH="<pf checkout>:." python -m nl_wrapper examples/causal-graph-fixture.json --mock -o out/
# graphs with real numbers, through pf's own generator (seeded, reveal-legal)
PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seeds 1-10 --preset medium --viewer
```

Outputs add `decorated.causal-graph.json` (the input document with `name` /
`description` written back through pf's own writer — ids untouched, evidence
names re-derived) and `decorations.json`, the sidecar of every text field the
schema has no slot for yet (templates, reasons, per-edge relations, gate and
constituent text), `causal-graph.png` (pf's renderer) and `viewer.html` —
the interactive viewer for these decorations (`nl_wrapper.cg_viewer`, also
reached through `tools/graph_viewer.py <dir-or-document> [--layout
tree|layered]`): by default pf's own tree picture (`probability_flow.viz.
render`, wired in `nl_wrapper.cg_tree`) — causes above effects in ranks,
routed edges, a blue arrow for a constitutive link, a pole-and-throws switch
for a gate with both weights labelled, a chip on a claim for virtual
evidence (a ring while the instrument is idle; once it has fired, which way
it moved the claim and by how many bits, read from the document's recorded
observations), a thick border on the hypothesis and the engine's probability
bars — with invisible hit areas laid over every node box, chip, edge,
constitutive link and gate link, so each item is clickable and opens the
text and the numbers it must land, plus pf's posteriors, in the side panel.
Boxes show variable ids; the propositions live in the panel. Without
matplotlib (or without the document) a plain layered SVG is drawn instead.
The radial argument picture is the 0.x viewer's (`nl_wrapper.viewer`,
pf 0.x's own renderer); it no longer draws 1.x documents. The viewer
renders an undecorated document too (placeholder names, template text).
`--hypothesis`
supplies the debated variable for a skeleton that names none. Noisy CPDs are
out of scope — which is why `tools/generate_cg.py`'s presets keep the
generator's noisy conjunction / disjunction families at 0 (its "definitional"
nodes are noisy And / Or); the hand-built showcase covers `logical`
definitions. Factor band words are the LR band words on the factor
magnitude until the factor-frame probe re-cuts them.

## Decoration modes

**Two pipelines** (`--mode`): `fuzzy` (default) is the full pipeline —
blurbs and relations generated and blind-QC-gated on top of the
propositions. `nonfuzzy` is the proposition core only: annotation plus the
proposition-level QC (deterministic checks, co-parent gate, restatement
gate) with **no** prior/LR text generation and none of the QC related to
those two; the gold graph then carries the deterministic template fuzzy
only.

On the fuzzy pipeline the gold graph's `fuzzy` text is composed per four
flags (all **on** by default; at least one of each pair must stay on). The
flags only choose what `fuzzy` is composed from: reasons and blurbs are
**always generated and gated**, and every composed variant is stored
alongside `fuzzy` regardless of the flags, so any fuzzy mode can be re-cut
from one run's output. (On undercut edges the two `lr_*template` variants
carry the undercut suffix exactly as `fuzzy` would; the raw `lr_reason`
never does.)

- **`--lr-template`** — the deterministic strength sentence ("… being true
  would lend moderate support to …").
- **`--lr-reason`** — an LLM-written relation per defeasible edge
  ("{how the cause brings the outcome about, or holds it off}. That said,
  {how the outcome can still go the other way despite it}."), mechanism
  first, calibrated to the edge's number. Promoting and inhibiting edges
  are generated in separate calls under dedicated prompts. Both on →
  "{relation} Overall, {template}".
- **`--prior-template`** — the deterministic baseline sentence ("If none of
  the causes the case puts forward for it held, …"; wording per
  [Number semantics](#number-semantics)).
- **`--prior-reason`** — an LLM-written baseline blurb per node (roots —
  nodes with no parents: a source archetype from the fixed ladder in
  `calibration.py`; outcomes with causes: a background rate stated with
  the case's causes set aside; hypothesis/axioms keep their fixed
  framing). Both on → "{blurb} Overall, {template}".
- **`--loadbearing-relations`** — node propositions stay strength-neutral;
  the edge relations carry direction and strength.
- **`--min-node-text-length N` / `--max-node-text-length N`** — proposition
  word bounds, enforced with one retry.

## QC (gates, verification, healing)

**Deterministic validators** always run (even `--no-qc`): the
negation/restatement check between linked claims, the dangling-reference
check (every proposition must stand alone), the verdict check (a cause
states a condition, never a ruling on its outcome), and the **blurb
source-variety net** — a zero-API post-hoc check that no named source
vouches for two claims and that co-parent blurbs (causes of a common
outcome) share no content wording; non-co-parent wording overlaps are
reported as warnings.

**Blind judge gates** (`--qc`, default on) ask one blind question per item,
with the gold numbers hidden: edge-strength recovery (the judge estimates
how much the cause multiplies the outcome's odds, as defined by the
[number semantics](#number-semantics); plus restatement, relation
addresses the cause as stated, and mechanism-clause direction), baseline
band (the blurb alone must land the judge's credence in the node's band),
co-parent independence (the causes of one outcome, outcome unsettled),
undercut-family independence, cross-strand coupling, and baseline-vs-causes
independence (an outcome's background rate must not rest on its listed
causes). The
**restatement gate** runs pre-generation on the judge client (see split
judge above). Each gate repairs its failures once — **targeted**: only the
flagged edges/nodes regenerate; untouched chunkmates keep their text and
are passed back as context — and re-checks; survivors are recorded, not
fatal.

**Verification** then re-measures the finished text: full deterministic
re-sweeps plus scoped re-judgments of exactly what changed after each gate
signed off, recorded under `verification` in `qc_report.json`.

**Healing** (`--qc-rounds N`, default 1 = log-only sweep): with N>1,
verification findings feed targeted repair rounds until clean or N rounds.
A per-item **ratchet** stops repair churn: feedback accumulates per
violation kind, and a repair that trades one violation for a new one is
reverted to the original text with both violations quoted on the next
attempt. `qc_report.json` keeps the full per-round history
(`verification_rounds`; round 1 = what `--qc-rounds 1` would have
reported), before/after text of everything healing changed
(`healing_rounds`, with per-round spend), and a `usage` section splitting
the decoration spend into node-text QC / generation / gates (+ the
restatement judge when split).

## Robustness (large runs)

- **Retries with backoff** — every API call retries on 429/5xx/timeouts
  with exponential backoff + jitter (`util.call_with_retries`; sync and
  batch transports).
- **Global concurrency cap** — `NL_WRAPPER_MAX_CONCURRENCY` caps in-flight
  API calls process-wide (across all stages and graphs), on top of the
  per-wave `--concurrency`.
- **Checkpoint / `--resume`** — decoration progress (topic, annotations,
  reasons, blurbs) is checkpointed atomically after each stage and healing
  round. `--resume` reuses everything the checkpoint holds — down to
  individual blurbs within a partially-finished chunk — and re-runs only
  the missing generation plus the QC gates.

## Batch mode

`--batch` routes every call through the provider's **batch API** (Anthropic
Message Batches / Groq Batch API) at **50% of standard token prices** — no
orchestral involvement; `nl_wrapper.batch_client.BatchLLMClient` talks to
the providers directly with the same `structured()`/`text()` surface.
Calls block until their batch lands, so each thread-parallel pipeline stage
coalesces into one batch automatically; the trade is wall time (one batch
round trip per sequential stage — typically minutes each, provider window
24h). In batch mode prior blurbs are generated in one parallel batch rather
than serially per chunk (forgoing the cross-chunk used-sources list; the
blurb gates and the deterministic source-variety net still apply), and
there is no per-call CSV log. Costs are computed from the batch results
against `batch_client.BATCH_RATES` (standard $/MTok halved) — extend that
table when adding models. (The benchmarks repo's `make_benchmark.py
--batch` uses the same client per graph; run it with enough `--workers`
that graphs overlap in wall time.)

## Annotation

Annotation is **one node per call, from the hypothesis outward**. Chunks
(the d-separated branches into the hypothesis, the effect cones below it,
plus undercutter asides) are annotated one at a time: every cause-side
chunk after the chunks its edges point into, then every effect-side chunk
after the chunks its edges come from. Within a cause-side chunk the order
is targets-first, so every outcome a node acts on is written before the
node itself; within an effect-side chunk it is parents-first. Each call
writes the node's proposition *together with* the relation text
(mechanism + exception) of all the edges it narrates — its outgoing edges
toward already-fixed outcomes on the cause side, its incoming edges from
already-fixed causes on the effect side (see [Effect cones below the
hypothesis](#effect-cones-below-the-hypothesis)). Every call carries THE
CASE SO FAR — an append-only, id-keyed ledger of every proposition and
relation already written anywhere in the graph — plus the node's own
neighbourhood (what it acts on or is an effect of, its fellow causes or
fellow effects and the independence demand on them, undercut relations,
the neighbours that will be written after it) and its strand from the
stage-1 strand map, so distinct strands
cannot silently converge on the same fact, actor or wording. The
run-stable context (world, tone, bounds, hypothesis, strand map) rides in
the system prompt so it caches; only the ledger tail and the per-node ask
change from call to call. Relations written this way are *seeds*: step 3
of decoration keeps a seed only while both endpoint propositions still
read exactly as they did when it was written, and regenerates the rest.
At set scale the serial order costs per-graph latency only, since
throughput is budget-bound across graphs.

QC repairs and the global-uniqueness pass reuse the same prompt for one
node at a time (`annotate.repair_node`): the case ledger minus the node
being rewritten, its neighbourhood and strand, then a TARGETED REPAIR
block quoting the current text and the finding. Only the proposition is
asked for; the relations touching the node are regenerated by step 3 or
healing once the new text stands, and unflagged chunkmates ship
byte-identical.

## CLI options

```
python -m nl_wrapper <graph.json> [options]

  -o, --out DIR         output directory (default: llm_out/)
  --provider NAME       LLM provider: groq (default) or anthropic
  --model NAME          model override for the selected provider
  --world TEXT          domain/world hint for the debate
  --tone TEXT           tone hint
  --topic ID            seed the debate from a bundled topic id
  --seed N              deterministically pick a bundled debate (pins hypothesis/world/tone only)
  --negate-hypothesis / --no-negate-hypothesis      force the hypothesis's framing:
                        negation (contains "not") vs affirmative. Default: a
                        50/50 coin per run (deterministic under --seed); the
                        choice is reported as `hypothesis_negated` in the result
  --mode fuzzy|nonfuzzy full decoration (default) vs the proposition core
                        only (no blurbs/reasons or their gates)
  --semantics odds|lr   what the graph's lr/prior numbers MEAN and how every
                        worded rendering of them is phrased: odds (default)
                        = odds ratios + baselines given none of a node's
                        causes, the engine's reading; lr = the legacy
                        likelihood-ratio / prior wording (see Number
                        semantics)
  --lr-template / --no-lr-template      edge template sentence (default on)
  --lr-reason / --no-lr-reason          edge relation, mechanism + exception (default on)
  --prior-template / --no-prior-template  baseline template sentence (default on)
  --prior-reason / --no-prior-reason    baseline blurb (default on)
  --loadbearing-relations / --no-loadbearing-relations
                        strength-neutral node text; the edge relations carry
                        the direction and strength (default ON — the
                        benchmark-build mode)
  --min-node-text-length N / --max-node-text-length N
                        proposition word bounds as stated to the model
                        (defaults 8 / 25; enforced with silent slack,
                        4 / 30 at the defaults; 0 disables)
  --qc / --no-qc        blind QC gates + targeted repair (default on)
  --qc-rounds N         verify -> heal -> re-verify rounds (default 1 =
                        one repair pass + log-only sweep; N>1 heals)
  --judge-provider NAME / --judge-model NAME
                        separate judge client for the restatement gate
                        (default: anthropic/claude-sonnet-5; "none" puts
                        everything on the main client)
  --models JSON         per-task model routing, e.g.
                        '{"coparent_gate": "anthropic/claude-sonnet-5"}'
  --batch               route calls through the provider batch API (50% price)
  --resume              resume from <out>/decoration_checkpoint.json
  --effort LEVEL        reasoning effort for every client: low | medium
                        (default) | high. low cuts per-call latency; judge
                        quality at low is unmeasured — A/B before trusting
  --concurrency N       max parallel API calls per wave (default 8)
  --mock                offline oracle mock (no API key)
  --env-file PATH       load credentials from a KEY=VALUE file
  --log PATH            API-log CSV path (default: <out>/api_log_<ts>.csv)
```

---

## Tests

```bash
python -m pytest tests/ -q
```

189 offline tests (no API key needed): chunking, the unified client and
batch client, fuzzy composition and reason assembly, the deterministic
validators and QC repair paths, the blurb source-variety net, decoration
modes, prompt-cache plumbing, annotation salvage, checkpoint/resume and
retry behavior — all against the mock pipeline. The client tests' live
structured+text round trips run only when `ANTHROPIC_API_KEY` /
`GROQ_API_KEY` are set (skipped otherwise).
