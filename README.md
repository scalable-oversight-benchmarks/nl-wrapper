# nl-wrapper

Dress a **Bayesian-network argument graph** in **natural language**: a
one-line proposition for every claim, plus worded, blind-QC-gated
descriptions of every prior (source-credibility blurbs) and every
evidential link (two-clause reason pairs) — the decorated **gold graph**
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
| 0 | Chunk | `chunking` | Split the graph into d-separation-aware chunks (usually ≤5 nodes, root always alone in a chunk, undercutter heads co-located with the edge they attack). |
| 1 | Topic | `topic_select`, `topics` | Pick / generate the debate's root claim, world, tone, and per-branch sub-topics. |
| 2 | Annotate | `annotate` | Per chunk, write a one-line **proposition** for every node → the glossary (per-node salvage: one bad proposition costs only its own node's retry). |
| 3 | Decorate | `reasons`, `qc` | LLM-written edge reason pairs + prior blurbs, deterministic validators, blind QC gates with targeted repair, then verification / healing rounds (see [QC](#qc-gates-verification-healing)). |

A legacy story mode (`--story`) still exists — see
[Legacy story mode](#legacy-story-mode---story) at the end.

Supporting modules the stages call — not steps in the sequence:

| Module | Role |
|--------|------|
| `describe` | Add `proposition` + `fuzzy` (numbers → words) to every node/edge, composing the fuzzy from the reason/blurb components per the mode flags. |
| `reasons` | Per-edge two-clause reason pairs (the two conditionals whose ratio IS the LR; support and attack edges get separate dedicated prompts) and per-node source-credibility blurbs registered to the calibration `SOURCE_LADDER`. |
| `qc` | Decoration QC: deterministic validators (negation/restatement, dangling references, verdict-shaped claims, blurb source-variety) + blind judge gates (edge LR recovery / restatement / as-stated / slot fidelity, prior band, sibling independence, internal-blurb independence). |
| `pf_core` | Adapter over the `probability-flow` engine (typing, inference, d-separation, cycles). |
| `calibration` | Map probabilities / likelihood-ratios ↔ calibrated phrases ("unlikely", "weak support", …) and the source-credibility ladder. |
| `schemas` | The Pydantic types exchanged with the model. |
| `client` | The single LLM client (`LLMClient`), built on native **orchestral**. One class, two providers (`--provider anthropic\|groq`); structured output, provider-native reasoning, prompt caching, retries with backoff, running usage/cost, CSV logging, and an offline mock. See [Providers](#providers). |
| `batch_client` | The same `structured()`/`text()` surface over the providers' batch APIs at 50% token price (`--batch`). |
| `render` | Graph → PNG. Runs in the CLI (`main()`), **not** `run()`. |
| `pipeline` | The orchestrator. `run()` does all computation and returns data; the CLI `main()` is the only part that touches the filesystem (writes JSON, calls `render`). |
| `story` | The legacy story round trip (`--story`), built on the shared front half. |

Benchmark building (generate graphs → pin root priors → tune LRs →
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
edge-direction, sibling, and blurb gates at or near the strong model's
level, but is blind to restatement. The default is therefore: **generation
and all gates on groq/gpt-oss-120b, the restatement gate on
claude-sonnet-5** (`--judge-provider` / `--judge-model` override it;
`--judge-provider none` puts everything on the main client). The judge's
spend is reported separately in `qc_report.json`'s `usage` section.

**Per-task routing.** Any task can run on any model: pass
`run(..., models={...})` — a dict mapping task names (`topic`, `annotate`,
`reasons`, `blurbs`, `edge_gate`, `prior_gate`, `sibling_gate`,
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
A committed run of it lives under `example_output/` (note: from the legacy
story mode — decoration runs produce the [Outputs](#outputs-in--o-dir)
below instead).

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

**Reproducible debate** — pin the root/world/tone from the bundled topic bank:

```bash
python -m nl_wrapper examples/example-graph.json -o out/ --seed 42 --env-file ...
```

> The seed pins only the *debate* (root claim, world, tone). Model outputs
> still vary run-to-run: adaptive thinking forces temperature 1 and the API
> exposes no sampling seed.

---

## Outputs (in `-o <dir>/`)

| File | Contents |
|------|----------|
| `glossary.json` | `node_id → one-line proposition`. |
| `gold-graph.json` | Input graph + this run's propositions + gold priors/LRs, each node/edge carrying a `proposition` and a `fuzzy` (words-not-numbers) description — plus every composed fuzzy variant whatever the flags: `prior_template` / `lr_template`, raw `prior_reason` / `lr_reason`, and `prior_reason_and_template` / `lr_reason_and_template`. |
| `qc_report.json` | Per-gate QC results: what was checked, flagged, repaired, and left unresolved; the verification sweep(s); healing-round before/after diffs; and the spend breakdown. |
| `decoration_checkpoint.json` | Atomic progress checkpoint (topic, annotations, reasons, blurbs) — see `--resume`. |
| `input-graph.png` | The input graph (generic node labels). |
| `gold-graph.png` | The input topology with the gold propositions as node labels. |
| `api_log_<ts>.csv` | One row per model call: full inputs, outputs, thinking, tokens (incl. cache reads/writes), cost, timing, and a stage/round `context` stamp. |

`--story` runs additionally write `story.md` and (with `--max-rounds` ≥ 1)
`recovered-graph.json` / `recovered-graph.png`.

---

## Input format

The pipeline accepts **either schema** and detects which it was given:

- **native** — a probability-flow `Argument.to_dict()` payload (nodes carry
  `type`: root/premise/conclusion, edges `support/defeas`/`rebut`/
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
    {"id": "root", "label": "Root", "ntype": "root",      "prior": 0.39, "desc": "", "x": 0, "y": 0},
    {"id": "node-1", "label": "...", "ntype": "ordinary",  "prior": 0.55, "desc": "", "x": 0, "y": 0},
    {"id": "node-7", "label": "...", "ntype": "axiomatic",  "prior": 1.0,  "desc": "", "x": 0, "y": 0}
  ],
  "edges": [
    {"id": "e1", "source": "node-1", "target": "root",
     "etype": "defeas", "lr": 4.82, "label": "", "undercutter_id": "node-5"}
  ]
}
```

- **Node `ntype`**: `root` (the contested question), `ordinary` / `conclusion`
  (defeasible claims with a prior), or `axiomatic` (taken as given).
- **Edge `etype`**: `defeas` (defeasible support/attack, direction encoded by the
  likelihood ratio `lr` — `>1` supports, `<1` attacks) or `strict` (necessary
  implication, `lr: null`). `lr` is the Bayes factor; `undercutter_id`
  (optional) names a node that, if true, *voids the inference* rather than
  bearing on the target.

`x`/`y` are layout hints (unused by the pipeline). To generate your own test
graphs, see `tools/` (`make_example_graph.py`, `generate_graph.py`).

---

## Decoration modes

**Two pipelines** (`--mode`): `fuzzy` (default) is the full pipeline —
blurbs and reason pairs generated and blind-QC-gated on top of the
propositions. `nonfuzzy` is the proposition core only: annotation plus the
proposition-level QC (deterministic checks, sibling gate, restatement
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
- **`--lr-reason`** — an LLM-written pair of clauses per defeasible edge
  ("{why the evidence is expected if the target holds}. That said, {why it
  retains probability if not}."), ordered by direction, calibrated to the
  numeric LR. Support and attack edges are generated in separate calls
  under dedicated prompts. Both on → "{reasons} Overall, {template}".
- **`--prior-template`** — the deterministic prior sentence ("Before the
  other evidence in the case is weighed, …").
- **`--prior-reason`** — an LLM-written source-credibility blurb per node
  (leaves: a source archetype from the fixed ladder in `calibration.py`;
  internal nodes: a pre-investigation stance; root/axioms keep their fixed
  framing). Both on → "{blurb} Overall, {template}".
- **`--loadbearing-lrs`** — node propositions stay strength-neutral; the
  edge text carries direction and strength.
- **`--min-node-text-length N` / `--max-node-text-length N`** — proposition
  word bounds, enforced with one retry.

## QC (gates, verification, healing)

**Deterministic validators** always run (even `--no-qc`): the
negation/restatement check between linked claims, the dangling-reference
check (every proposition must stand alone), the verdict check (causal
rulings, not evidence), and the **blurb source-variety net** — a zero-API
post-hoc check that no named source vouches for two claims and that
sibling blurbs (sources of a common target) share no content wording;
non-sibling wording overlaps are reported as warnings.

**Blind judge gates** (`--qc`, default on) ask one blind question per item,
with the gold numbers hidden: edge LR recovery (plus restatement,
reasons-address-the-evidence-as-stated, and lead-clause slot fidelity),
prior band (the blurb alone must land the judge's credence in the node's
band), sibling independence, and internal-blurb independence. The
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

## Annotation modes

Adjacent chunks meet at *seams* (an edge from a node in one chunk to a node in
another); their propositions should be thematically close but not overlap. A
single branch sub-topic covers this for small graphs, but for large graphs
`--annotate-mode` coordinates the seams directly:

- **`waves`** (default) — annotate chunks outward from Root, in waves. Each
  chunk is handed *only* the propositions of the claims directly across its
  outgoing boundary (already written in earlier waves), so its nodes connect to
  real neighbouring text. Exact, and the prompt stays small regardless of graph
  size; more serial (≈ chunk-depth waves).
- **`plan`** — one upfront call assigns every chunk a theme and every seam a
  shared link descriptor, then all chunks annotate fully in parallel. Cheaper
  and fully parallel; the coordination is a plan rather than the neighbour's
  final text.

## Legacy story mode (`--story`)

The repo's original mode — turn the graph into a **debate story**, then
reconstruct the graph *blind* from that story as a faithfulness check —
lives in `nl_wrapper/story.py` (with `writer`, `reader`, `compare`). A
reader that never sees the graph rebuilds the network from the *text
alone*; its claims are aligned to the gold nodes scoring-side, and the
round trip gates on structure, prior bins, acyclicity, and the root
posterior (|Δ| ≤ `--tol`, up to `--max-rounds` revision rounds). Recovered
nodes carry an `origin` flag (`"gold"` / `"invented"`); spurious and
disconnected artifacts are counted informationally. `--cot` (explicit
plan/reasoning fields for models without adaptive thinking) applies here.
New features land on the decoration path; the story path is kept working
but frozen.

## CLI options

```
python -m nl_wrapper <graph.json> [options]

  -o, --out DIR         output directory (default: llm_out/)
  --provider NAME       LLM provider: groq (default) or anthropic
  --model NAME          model override for the selected provider
  --world TEXT          domain/world hint for the debate
  --tone TEXT           tone hint
  --topic ID            seed the debate from a bundled topic id
  --seed N              deterministically pick a bundled debate (pins root/world/tone only)
  --negate-root / --no-negate-root      force the root claim's framing:
                        negation (contains "not") vs affirmative. Default: a
                        50/50 coin per run (deterministic under --seed); the
                        choice is reported as `root_negated` in the result
  --mode fuzzy|nonfuzzy full decoration (default) vs the proposition core
                        only (no blurbs/reasons or their gates)
  --lr-template / --no-lr-template      edge template sentence (default on)
  --lr-reason / --no-lr-reason          edge reason pair (default on)
  --prior-template / --no-prior-template  prior template sentence (default on)
  --prior-reason / --no-prior-reason    prior source blurb (default on)
  --loadbearing-lrs / --no-loadbearing-lrs
                        strength-neutral node text; edge text carries the
                        LR (default ON — the benchmark-build mode)
  --min-node-text-length N / --max-node-text-length N
                        proposition word bounds as stated to the model
                        (defaults 8 / 25; enforced with silent slack,
                        4 / 30 at the defaults; 0 disables)
  --qc / --no-qc        blind QC gates + targeted repair (default on)
  --qc-rounds N         verify -> heal -> re-verify rounds (default 3;
                        1 = log-only sweep)
  --judge-provider NAME / --judge-model NAME
                        separate judge client for the restatement gate
                        (default: anthropic/claude-sonnet-5; "none" puts
                        everything on the main client)
  --models JSON         per-task model routing, e.g.
                        '{"sibling_gate": "anthropic/claude-sonnet-5"}'
  --annotate-mode M     how adjacent chunks are kept thematically connected:
                        waves (default) | plan (see Annotation modes)
  --batch               route calls through the provider batch API (50% price)
  --resume              resume from <out>/decoration_checkpoint.json
  --effort LEVEL        reasoning effort for every client: low | medium
                        (default) | high. low cuts per-call latency; judge
                        quality at low is unmeasured — A/B before trusting
  --concurrency N       max parallel API calls per wave (default 8)
  --mock                offline oracle mock (no API key)
  --env-file PATH       load credentials from a KEY=VALUE file
  --log PATH            API-log CSV path (default: <out>/api_log_<ts>.csv)

  legacy story mode:
  --story               run the legacy story pipeline (prose + blind round trip)
  --max-rounds N        0 = write story.md only; N>=1 = round trip with up
                        to N revision rounds (default 1)
  --tol FLOAT           max |Δ| root posterior for the round-trip gate
                        (default 0.2)
  --cot                 explicit chain-of-thought for models without
                        adaptive thinking (off by default)
```

---

## Tests

```bash
python -m pytest tests/ -q
```

81 offline tests (no API key needed): chunking, the unified client and
batch client, fuzzy composition and reason assembly, the deterministic
validators and QC repair paths, the blurb source-variety net, decoration
modes, prompt-cache plumbing, annotation salvage, checkpoint/resume and
retry behavior — all against the mock pipeline. The client tests' live
structured+text round trips run only when `ANTHROPIC_API_KEY` /
`GROQ_API_KEY` are set (skipped otherwise).
