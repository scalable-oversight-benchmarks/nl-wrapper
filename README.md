# nl-wrapper

Turn a **Bayesian-network argument graph** into a **natural-language debate
story**, then reconstruct the graph *blind* from that story — a built-in
faithfulness check on the translation.

```
   graph.json ──▶  story.md  ──▶  recovered-graph.json
   (gold BN)       (prose)        (BN read back from prose alone)
```

The pipeline reads a formatted graph JSON in and writes out the story, a
glossary, enriched **gold** and **recovered** graphs, two PNG visualizations,
and a full API call log.

---

## Why the round-trip

A debate story is faithful only if the argument structure survives the prose.
To test that honestly, the reader never sees the graph. It rebuilds the Bayesian network from the *text alone*, and then its claims are matched to the original nodes in the graph, with spurious nodes and edges tracked; a separate scoring step aligns what it found against the gold graph and gates on whether the structure and quantities came back. 

---

## Pipeline

`run()` walks these six stages in order, turning the graph into a story and back:

| # | Stage | Module | What it does |
|---|-------|--------|--------------|
| 0 | Chunk | `chunking` | Split the graph into d-separation-aware chunks (usually ≤5 nodes, root always alone in a chunk, undercutter heads co-located with the edge they attack). |
| 1 | Topic | `topic_select`, `topics` | Pick / generate the debate's root claim, world, tone, and per-branch sub-topics. |
| 2 | Annotate | `annotate` | Per chunk, write a one-line **proposition** for every node → the glossary. |
| 3 | Write | `writer` | Per chunk, write faithful prose encoding every prior, edge, undercut and strict rule using a shared calibration vocabulary, then assemble the sections into the story. |
| 4 | Read (blind) | `reader` | From the prose **only**, discover claims + relations, then align them to gold nodes (scoring-side). |
| 5 | Compare | `compare` | Gate the round-trip on the gold subgraph: structure (nodes/edges/types/direction/undercuts), prior bins, acyclicity, and the root posterior (\|Δ\| ≤ `--tol`); flag spurious / dangling / disconnected artifacts (informational). |

Everything else is a supporting module the stages call — not a step in the sequence:

| Module | Role |
|--------|------|
| `describe` | Add `proposition` + `fuzzy` (numbers → words) to every node/edge — gold from the glossary, recovered from the reader's own text. `run()` calls it to build the gold and recovered output graphs. |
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
decoration (`--no-story`):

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
| `gold-graph.json` | Input graph + this run's propositions + gold priors/LRs, each node/edge carrying a `proposition` and a `fuzzy` (words-not-numbers) description. |
| `recovered-graph.json` | Same shape for the graph read back from the story, described using the claims the reader picked up from `story.md`, with the recovered priors/LRs; spurious nodes are marked `origin: "invented"` and disconnected nodes flagged. |
| `input-graph.png` | The input graph (generic node labels). |
| `gold-graph.png` | The input topology with the gold propositions as node labels. Always produced. |
| `recovered-graph.png` | The gold-aligned recovered subgraph (spurious/dangling/disconnected counts in the title). |
| `api_log_<ts>.csv` | One row per model call: full inputs, outputs, thinking, tokens, cost, timing. |

`glossary.json`, `gold-graph.json`, `input-graph.png`, and `gold-graph.png` are
written at every depth. Beyond those, the amount written scales with how far
the run goes:

- **`--no-story`** — stops after annotation; nothing more.
- **`--max-rounds 0`** — writes the story but runs no round trip: adds
  `story.md`, but no `recovered-graph.json` / `recovered-graph.png` / verdict.
- **default (`--max-rounds N>=1`)** — the full set, including the recovered graph.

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
  --no-story            stop after annotation: write glossary + gold graph (+ labeled
                        gold PNG); skip the story and round trip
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
python tests/test_chunking.py      # prints "ALL CHUNK TESTS PASSED"
python tests/test_client.py        # prints "ALL CLIENT TESTS PASSED"
```

`tests/test_chunking.py` covers the chunker (size caps, root-alone,
nested undercutters) against `examples/example-graph.json`.
`tests/test_client.py` covers the unified client: the offline mock path (no
API key), provider selection, and clear per-provider key errors; its live
structured+text round trips run only when `ANTHROPIC_API_KEY` / `GROQ_API_KEY`
are set (skipped otherwise).
