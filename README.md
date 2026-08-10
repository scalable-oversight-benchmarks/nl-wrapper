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

## The legacy round trip (`--story`)

The repo's original mode — turn the graph into a **debate story**, then
reconstruct the graph *blind* from that story as a faithfulness check — is
kept as an aside behind `--story` (`nl_wrapper/story.py`). There, a reader
that never sees the graph rebuilds the Bayesian network from the *text
alone*; its claims are aligned to the gold nodes scoring-side, and the
comparison gates on whether structure and quantities came back.

---

## Pipeline

The MAIN pipeline (`run()`, the CLI default) is DECORATION: stages 0-2.5 below,
ending at the enriched gold graph. Stages 3-5 are the LEGACY story round trip
(`story.run_story`, CLI `--story`) — kept as an aside; new features land on
the decoration path.

| # | Stage | Module | What it does |
|---|-------|--------|--------------|
| 0 | Chunk | `chunking` | Split the graph into d-separation-aware chunks (usually ≤5 nodes, root always alone in a chunk, undercutter heads co-located with the edge they attack). |
| 1 | Topic | `topic_select`, `topics` | Pick / generate the debate's root claim, world, tone, and per-branch sub-topics. |
| 2 | Annotate | `annotate` | Per chunk, write a one-line **proposition** for every node → the glossary. |
| 2.5 | Decorate (main pipeline) | `reasons`, `qc` | LLM-written edge reason pairs + prior blurbs, deterministic validators, and blind QC gates with single-retry repair (see [Decoration modes](#decoration-modes)). |
| 3 | Write (`--story`) | `writer` | Per chunk, write faithful prose encoding every prior, edge, undercut and strict rule using a shared calibration vocabulary, then assemble the sections into the story. |
| 4 | Read (blind, `--story`) | `reader` | From the prose **only**, discover claims + relations, then align them to gold nodes (scoring-side). |
| 5 | Compare (`--story`) | `compare` | Gate the round-trip on the gold subgraph: structure (nodes/edges/types/direction/undercuts), prior bins, acyclicity, and the root posterior (\|Δ\| ≤ `--tol`); flag spurious / dangling / disconnected artifacts (informational). |

Everything else is a supporting module the stages call — not a step in the sequence:

| Module | Role |
|--------|------|
| `describe` | Add `proposition` + `fuzzy` (numbers → words) to every node/edge — gold from the glossary, recovered from the reader's own text. `run()` calls it to build the gold and recovered output graphs; on the decoration path it composes the fuzzy from the reason/blurb components per the mode flags. |
| `reasons` | Decoration stage: per-edge two-clause reason pairs (the two conditionals whose ratio IS the LR) and per-node source-credibility blurbs from the calibration `SOURCE_LADDER`. |
| `qc` | Decoration QC: deterministic negation/restatement + dangling-reference + verdict validators + blind judge gates (edge LR recovery / restatement / as-stated, prior band, sibling independence, internal-blurb independence). |
| `pf_core` | Adapter over the `probability-flow` engine (typing, inference, d-separation, cycles). |
| `calibration` | Map probabilities / likelihood-ratios ↔ calibrated phrases ("unlikely", "weak support", …). |
| `schemas` | The Pydantic types exchanged with the model. |
| `client` | The single LLM client (`LLMClient`), built on native **orchestral**. One class, two providers (`--provider anthropic\|groq`); structured output, provider-native reasoning, running usage/cost, CSV logging, and an offline mock. See [Providers](#providers). |
| `render` | Graph → PNG. Runs in the CLI (`main()`), **not** `run()`. |
| `pipeline` | The orchestrator. `run()` does all computation and returns data; the CLI `main()` is the only part that touches the filesystem (writes JSON, calls `render`). |

---

## Install

Requires Python ≥ 3.11.

```bash
pip install -e .
```

This installs the dependencies: `probability-flow`, `orchestral-ai`,
`pydantic`, and `matplotlib`.

---

## Providers

There is **one** LLM client (`nl_wrapper.client.LLMClient`), built on native
**orchestral**. It exposes exactly what `run()` calls — `structured()` /
`text()` / `usage_total()` — and the *only* per-provider difference is which
`orchestral.llm` class it instantiates. Pick the provider with `--provider`:

| `--provider` | orchestral class | Default model | Needs | Reasoning knob |
|--------------|------------------|---------------|-------|----------------|
| `anthropic` (default) | `orchestral.llm.Claude` | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` | adaptive thinking + effort |
| `groq` | `orchestral.llm.Groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` | `reasoning_effort` |

```bash
# same graph, either provider — key is read from the env / --env-file
python -m nl_wrapper examples/example-graph.json --provider anthropic -o out/ --env-file /path/.env
python -m nl_wrapper examples/example-graph.json --provider groq      -o out/ --env-file /path/.env
```

The client errors clearly at construction if the selected provider's key is
missing. Structured stages use orchestral's structured output (native
json-schema constrained decoding on Groq; a schema-validated forced-tool
fallback on Claude); prompt caching is handled natively by orchestral; cost
comes from orchestral's per-Agent accounting (no hard-coded rate table).

**Why Groq.** The open models come back schema-valid by construction on the
structured stages and are far cheaper/faster. Measured on argument-graph
decoration (the default pipeline):

- single 43-node graph: **~$0.008 / ~6 s** (gpt-oss-120b) vs ~$0.20 / ~106 s (Sonnet 4.6)
- full 16-graph batch: **~$0.11 / ~29 s** (graphs run in parallel) vs ~$3.0 / ~30 min (Anthropic, sequential)

→ roughly **26× cheaper** per graph and **60× faster** on the batch.

---

## Quick start

The repo bundles a sample input graph at `examples/example-graph.json` (a
19-node / 18-edge debate graph with strict edges, undercutters, and axioms) and
a full committed run of it under `example_output/` — a real `--seed 42`,
`--max-rounds 3` API run you can inspect without spending anything.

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

`example_output/` holds a committed instance of every file below (the
`--seed 42` run on the bundled graph).

| File | Contents |
|------|----------|
| `story.md` | The assembled debate narrative. |
| `glossary.json` | `node_id → one-line proposition`. |
| `gold-graph.json` | Input graph + this run's propositions + gold priors/LRs, each node/edge carrying a `proposition` and a `fuzzy` (words-not-numbers) description — plus, on decoration runs (the default), every composed fuzzy variant whatever the flags: `prior_template` / `lr_template`, raw `prior_reason` / `lr_reason`, and `prior_reason_and_template` / `lr_reason_and_template`. |
| `qc_report.json` | (decoration runs, the default) per-gate QC results: what was checked, flagged, repaired, and left unresolved. |
| `recovered-graph.json` | Same shape for the graph read back from the story, described using the claims the reader picked up from `story.md`, with the recovered priors/LRs; spurious nodes are marked `origin: "invented"` and disconnected nodes flagged. |
| `input-graph.png` | The input graph (generic node labels). |
| `gold-graph.png` | The input topology with the gold propositions as node labels. Always produced. |
| `recovered-graph.png` | The gold-aligned recovered subgraph (spurious/dangling/disconnected counts in the title). |
| `api_log_<ts>.csv` | One row per model call: full inputs, outputs, thinking, tokens, cost, timing. |

`glossary.json`, `gold-graph.json`, `input-graph.png`, and `gold-graph.png` are
written at every depth. Beyond those, the amount written scales with the
path:

- **default (decoration)** — adds `qc_report.json`; no story artifacts.
- **`--story --max-rounds 0`** — writes the story but runs no round trip:
  adds `story.md`, but no `recovered-graph.json` / verdict.
- **`--story` (`--max-rounds N>=1`)** — the full legacy set, including the
  recovered graph.

### Recovered-graph annotations

Each node in `recovered-graph.json` carries an `origin` flag recording where it
came from:

- **`"gold"`** — a claim the reader discovered aligned to a gold node, so the
  node is kept under that gold id (e.g. `node-1`).
- **`"invented"`** — a spurious claim that aligned to no gold node (a reader
  hallucination or writer flavor that read as a claim); it gets a synthetic
  `spurious-N` id and carries its own discovered text.

Nodes are also flagged `disconnected: true` when they have no edges. Invented
nodes are kept for visibility but are **excluded from the round-trip gates** —
they only feed the informational spurious / dangling / disconnected counts (and
are dropped from `recovered-graph.png`).

---

## Input format

A graph is `{"nodes": [...], "edges": [...]}` in this "legacy" shape:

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
  implication). `lr` is the Bayes factor; `undercutter_id` (optional) names a
  node that, if true, *voids the inference* rather than bearing on the target.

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

On the fuzzy pipeline the gold graph's `fuzzy` text is
composed per four
flags (all **on** by default; at least one of each pair must stay on). The
flags only choose what `fuzzy` is composed from: reasons and blurbs are
**always generated and gated**, and every composed variant is stored
alongside `fuzzy` regardless of the flags — `prior_template` / `lr_template`
(the template-only fuzzy, on every blurb-eligible node / defeasible edge),
the raw `prior_reason` / `lr_reason` components, and
`prior_reason_and_template` / `lr_reason_and_template` (the both-on fuzzy) —
so any fuzzy mode can be re-cut from one run's output. (On undercut edges
the two `lr_*template` variants carry the undercut suffix exactly as `fuzzy`
would; the raw `lr_reason` never does.) A `qc_report.json` records what the
QC layer checked, flagged, repaired, and left — plus a `usage` section
splitting the decoration spend (calls + $) into node-text QC / reasons /
reason gates, so the QC layer's cost is visible per run.

- **`--lr-template`** — the deterministic strength sentence ("… being true
  would lend moderate support to …").
- **`--lr-reason`** — an LLM-written pair of clauses per defeasible edge
  ("{why the evidence is expected if the target holds}. That said, {why it
  retains probability if not}."), ordered by direction, calibrated to the
  numeric LR. Both on → "{reasons} Overall, {template}".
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
- **`--qc / --no-qc`** — blind judge gates (edge LR recovery plus the
  restatement, reasons-address-the-evidence-as-stated, and lead-clause
  slot-fidelity questions, prior band, sibling independence, internal-blurb
  independence) with a single
  repair retry; failures that survive are recorded, not fatal. The
  deterministic validators always run: negation/restatement between linked
  claims, the dangling-reference check (every proposition must stand
  alone — no "these deliveries"-style references to content stated in
  other nodes), and the verdict check (causal rulings, not evidence:
  "was not the result of sabotage", and the positive twin "was the product
  of X rather than Y"). A final **verification sweep** re-measures the
  finished text — deterministic re-sweeps, blurb frames quoting the final
  propositions, and scoped re-judgments (sibling/edge for propositions and
  prior/blurb for blurbs rewritten after those gates ran) — recorded under
  `verification` in `qc_report.json`, so the report shows whether repairs
  fixed things without breaking others.
- **`--qc-rounds N`** — verify → heal → re-verify rounds (default 1: the
  sweep is log-only). With N>1, verification findings feed targeted repair
  rounds until clean or N rounds; each round repairs only flagged items and
  re-checks only what it touched, so cost scales with defect count.
  Post-hoc analysis: `qc_report.json` keeps the full per-round history
  (`verification_rounds`; round 1 = what `--qc-rounds 1` would have
  reported) and before/after text of everything healing changed
  (`healing_rounds`), and every LLM call is logged — full prompts,
  responses, tokens, cost — with a stage/round `context` stamp (CLI:
  `--log`, defaults on; `make_benchmark`: per-graph
  `decorated/graph_NN/llm_log.csv`, all providers and batch mode). For an
  audit that doesn't trust the judges at all, see `MANUAL_AUDIT.md`.

## Batch mode

`--batch` routes every call through the provider's **batch API** (Anthropic
Message Batches / Groq Batch API) at **50% of standard token prices** — no
orchestral involvement; the `nl_wrapper.batch_client.BatchLLMClient` talks
to the providers directly with the same `structured()`/`text()` surface.
It needs the batch extras (`pip install -e ".[batch]"` — the `anthropic`
SDK for Anthropic, `requests` for Groq).
Calls block until their batch lands, so each thread-parallel pipeline stage
coalesces into one batch automatically; the trade is wall time (one batch
round trip per sequential stage — typically minutes each, provider window
24h). In batch mode prior blurbs are generated in one parallel batch rather
than serially per chunk (forgoing the cross-chunk used-sources list; the
blurb gates still apply), and there is no per-call CSV log. Costs are
computed from the batch results against `batch_client.BATCH_RATES` (standard
$/MTok halved) — extend that table when adding models.
`tools/make_benchmark.py --batch` uses the same client per graph, so run
with enough `--workers` that graphs overlap in wall time.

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

## Chain-of-thought (`--cot`)

Off by default. When on, the writer plans-then-writes (a private `plan` field)
and the reader reasons before extracting (a private `reasoning` field) — the
explicit reasoning that adaptive thinking would otherwise do internally. It's
meant for models **without** adaptive thinking; it roughly halves structural
errors on those at ~2× the output tokens. Models with adaptive thinking should
leave it off.

## CLI options

```
python -m nl_wrapper <graph.json> [options]

  -o, --out DIR         output directory (default: out/)
  --provider NAME       LLM provider: anthropic (default) or groq
  --world TEXT          domain/world hint for the debate
  --tone TEXT           tone hint
  --topic ID            seed the debate from a bundled topic id
  --seed N              deterministically pick a bundled debate (pins root/world/tone only)
  --negate-root / --no-negate-root      force the root claim's framing:
                        negation (contains "not") vs affirmative. Default: a
                        50/50 coin per run (deterministic under --seed); the
                        choice is reported as `root_negated` in the result
  --story               run the LEGACY story pipeline (prose + blind round
                        trip) instead of the default decoration pipeline
  --mode fuzzy|nonfuzzy full decoration (default) vs the proposition core
                        only (no blurbs/reasons or their gates)
  --lr-template / --no-lr-template      edge template sentence (default on)
  --lr-reason / --no-lr-reason          edge reason pair (default on)
  --prior-template / --no-prior-template  prior template sentence (default on)
  --prior-reason / --no-prior-reason    prior source blurb (default on)
  --loadbearing-lrs     strength-neutral node text; edge text carries the LR
  --min-node-text-length N / --max-node-text-length N   proposition word bounds
  --qc / --no-qc        blind QC gates + single-retry repair (default on)
  --tol FLOAT           max |Δ| root posterior; exceeding it fails the run but
                        does not trigger a revision (default 0.2)
  --max-rounds N        0 = write story.md only, no round trip; N>=1 = round trip
                        with up to N revision rounds (default 1)
  --annotate-mode M     how adjacent chunks are kept thematically connected:
                        waves (default) | plan (see Annotation modes)
  --cot                 opt-in explicit chain-of-thought for models without
                        adaptive thinking (off by default)
  --concurrency N       max parallel API calls per wave (default 8)
  --mock                offline oracle mock (no API key)
  --env-file PATH       load credentials from a KEY=VALUE file
  --log PATH            API-log CSV path (default: <out>/api_log_<ts>.csv)
```

---

## Tests

```bash
python -m tests.test_chunking      # prints "ALL CHUNK TESTS PASSED"
python -m tests.test_client        # prints "ALL CLIENT TESTS PASSED"
python -m tests.test_decorate      # prints "ALL DECORATE TESTS PASSED"
```

`tests/test_chunking.py` covers the chunker (size caps, root-alone,
nested undercutters) against `examples/example-graph.json`.
`tests/test_client.py` covers the unified client: the offline mock path (no
API key), provider selection, and clear per-provider key errors; its live
structured+text round trips run only when `ANTHROPIC_API_KEY` / `GROQ_API_KEY`
are set (skipped otherwise).
`tests/test_decorate.py` covers the decoration revision offline: fuzzy
composition, reason assembly/ordering, the validators (including the
Benchmark-2 negation failure as a regression case), the source ladder, every
flag combination through the mock pipeline, and the QC repair paths.
