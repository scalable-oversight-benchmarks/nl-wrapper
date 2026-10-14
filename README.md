# nl-wrapper

Dress a **probability-flow causal graph** in **natural language**: a
one-line proposition for every claim, plus worded, blind-QC-gated text for
every starting credence, every causal link (two clauses, one per truth
state of the cause), every gate, every constitutive part and every
virtual-evidence report — the decorated **gold graph** that the reveal
game consumes.

```
   document.causal-graph.json ──▶  decorated-causal-graph.json
   (pf 1.x, numbers)                (every claim/edge: proposition + numeric/template/fuzzy text)
                                    + qc_report.json, causal-graph.png, viewer.html
```

The pipeline reads a probability-flow 1.x causal-graph document in and
writes out the decorated document, the field sidecar, the glossary, the
enriched gold graph, a per-gate QC report, pf's picture, the interactive
viewer, and a full API call log. (nl-wrapper's 0.x mode — the
probability-flow 0.x argument graphs with their odds-ratio / likelihood-
ratio readings — was removed on 2026-10-12; `git log` has it.)

---

## Pipeline

| # | Stage | Module | What it does |
|---|-------|--------|--------------|
| 0 | Chunk | `chunking` | Split the graph into d-separation-aware chunks (usually ≤5 nodes, the hypothesis always alone in a chunk, gate nodes co-located with the chunk that narrates the edge they gate; effect cones below the hypothesis chunked after the cause side). |
| 1 | Topic | `topic_select`, `topics` | Pick / generate the debate's hypothesis, world, tone, and per-branch sub-topics. |
| 2 | Annotate | `annotate` | Write a one-line **proposition** for every node → the glossary. By default one node per call, serially from the hypothesis outward, each call also writing the relations of the node's outgoing edges against the case ledger so far (see [Annotation](#annotation)); per-node salvage: one bad proposition costs only its own node's retry. |
| 3 | Decorate | `reasons`, `qc` | LLM-written edge relations (two clauses, one per truth state of the cause), starting-credence blurbs, evidence / gate / constituent text, deterministic validators, blind QC gates with targeted repair, then verification / healing rounds (see [QC](#qc-gates-verification-healing)). |

Supporting modules the stages call — not steps in the sequence:

| Module | Role |
|--------|------|
| `describe` | Add `proposition` + `fuzzy` (numbers → words) to every node/edge, composing the fuzzy from the reason/blurb components per the mode flags. |
| `reasons` | Per-edge two-clause relations ("Should the cause hold, …" / "Should it not, …", each landing one odds factor), sourceless starting-credence blurbs, and the evidence, gate and constituent texts. |
| `qc` | Decoration QC: deterministic validators (negation/restatement, dangling references, verdict-shaped claims, proposition and blurb/observation variety, observation-vs-claim word overlap) + blind judge gates (the two factors of every relation and gate text, the evidence factor, restatement, co-parent / gate-family / cross-strand independence, observation independence and observation-vs-claim restatement). |
| `causal_graph` | The adapter over probability-flow 1.x: load a document, reduce it to the skeleton the stages consume, write the decoration back. |
| `pf_core` | Graph-structure helpers over the skeleton (cones, d-separation groups, effect sides, gate clusters). |
| `calibration` | Map node / edge numbers ↔ calibrated band words ("unlikely", "moderate", …) — see [Number semantics](#number-semantics). |
| `schemas` | The Pydantic types exchanged with the model. |
| `client` | The single LLM client (`LLMClient`), built on native **orchestral**. One class, two providers (`--provider anthropic\|groq`); structured output, provider-native reasoning, prompt caching, retries with backoff, running usage/cost, CSV logging, and an offline mock. See [Providers](#providers). |
| `batch_client` | The same `structured()`/`text()` surface over the providers' batch APIs at 50% token price (`--batch`). |
| `cg_tree`, `cg_viewer` | pf's tree picture with clickable hit areas, and the interactive viewer page around it. |
| `strands` | The stage-1 plan flattened: strands (branches + minted gate node strands), their domains, the strand pairs the cluster gate screens. |
| `decoration` | Stage 3: the validators and judged gates as table rows (`DETS`, `GATES`: run, universe, failure key, fingerprint, repair route), one `Decoration` run object with the shared flow — judge, repair, re-judge, report; the repair router that rebuilds every dependent of a rewritten proposition; the verification sweep; the healing rounds. |
| `pipeline` | The orchestrator. `run()` does stages 1–3 and returns data; the CLI `main()` is the only part that touches the filesystem. |

Graphs come from probability-flow's generator (`tools/generate_cg.py`
wraps it with presets); this repo is the decoration engine.

**Decorating a SET of graphs** (50–100): use `tools/decorate_set.py` —
one process, every graph in a thread, all sharing ONE API budget
(`--budget N` = max in-flight calls process-wide; the cap is counted per
actual API call at the client). Per-graph resume is on by default, so
rerunning the tool after a crash or Ctrl-C continues from each graph's
checkpoint; a summary table and `set_summary.json` land at the output
root. Do NOT launch big sets as one CLI process per graph — the caps
don't coordinate and you'll hit rate-limit storms.

**Calibration probes** (do the band words decode back to their numbers?): `tools/probe_calibration.py` — see [docs/calibration-probes.md](docs/calibration-probes.md).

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

The repo bundles sample documents: `examples/showcase-20.causal-graph.json`
(hand-built: 20 claims, gates, definitions, evidence everywhere) and the
generated ones under `examples/generated/`. The pipeline needs the
probability-flow checkout (branch `causal-graphs`) on the path.

**Offline** — exercise the whole pipeline with no API key (a built-in oracle
mock stands in for the model):

```bash
PYTHONPATH=~/Claude/probability-flow:. python -m nl_wrapper examples/showcase-20.causal-graph.json --mock -o out/
```

**Real run** — needs `ANTHROPIC_API_KEY`. Either export it, or point at a
`KEY=VALUE` file with `--env-file` (the file is read for credentials only):

```bash
PYTHONPATH=~/Claude/probability-flow:. python -m nl_wrapper examples/showcase-20.causal-graph.json -o out/ \
    --env-file /path/to/.env --world "a courtroom drama"
```

**Reproducible debate** — pin the hypothesis/world/tone from the bundled topic bank:

```bash
PYTHONPATH=~/Claude/probability-flow:. python -m nl_wrapper examples/showcase-20.causal-graph.json -o out/ --seed 42 --env-file ...
```

> The seed pins only the *debate* (hypothesis, world, tone). Model outputs
> still vary run-to-run: adaptive thinking forces temperature 1 and the API
> exposes no sampling seed.

Topic clash grades (how much real-world domain knowledge fights the graph's numbers, `topics.pick(seed, max_clash="low")`) and a recommended easy subset: [docs/topic-clash-grades.md](docs/topic-clash-grades.md).

---

## Outputs (in `-o <dir>/`)

| File | Contents |
|------|----------|
| `decorated-causal-graph.json` | The main output: the input document, decorated. Every claim and edge carries `metadata.decorations = {numeric, template, fuzzy}` and a `description` (template + fuzzy); a claim's `name` is its proposition; an evidence node is named by its observation. Written by pf's own writer, every report observed positive. Format: [docs/document-format.md](docs/document-format.md). |
| `gold-graph.json` | Only for a hand-built skeleton dict (no probability-flow document to decorate): the skeleton + this run's propositions and texts. A document run writes none; the viewer and the calibration tools read the decorated document. |
| `qc_report.json` | Per-gate QC results: what was checked, flagged, repaired, and left unresolved; the verification sweep(s); healing-round before/after diffs; and the spend breakdown. |
| `decoration_checkpoint.json` | Atomic progress checkpoint (topic, annotations, reasons, blurbs, judged fingerprints) — see `--resume`. |
| `causal-graph.png`, `viewer.html` | pf's picture and the interactive viewer (see the causal-graph section). |
| `api_log_<ts>.csv` | One row per model call: full inputs, outputs, thinking, tokens (incl. cache reads/writes), cost, timing, and a stage/round `context` stamp. |

---

## Input format

The pipeline takes a **probability-flow 1.x causal-graph document** —
`{"format": "probability-flow/causal-graph", ...}` with its `variables`,
`edges` (`kind`: causal | constitutive) and `cpds` (additive weights in bits,
gates, logical definitions, virtual evidence) — exactly as pf's generator or
`CausalGraph.to_json()` writes it. `nl_wrapper.causal_graph` loads it and
reduces it to the **skeleton** the stages work on: claims with their
starting credence, causal edges with the two q-corrected odds factors
(`up` / `down`), gates riding on the edge they modulate (`gate_id`, plus a
top-level `gates` list with each gate's effect), constitutive relations as
`conjunctions` groups (operator `and` or `or`, leak), and the virtual evidence per
claim. Hand-built skeleton dicts (tests, tooling) are accepted too, through
`causal_graph.coerce_skeleton`.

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
- **Relations** are two clauses, one per truth state of the cause,
  joined mechanically as "Should the cause hold, {if_true}. Should it
  not, {if_false}.": *if_true* says what the cause turning out true does
  to the outcome's odds (and through what mechanism), *if_false* what it
  turning out false does to them. Each clause lands one of the edge's two
  odds factors (up / down) in its own band. Every stored relation must be
  in this frame — an edge whose text is not is treated as unreasoned and
  regenerated.
- **Starting credences**: every node, the hypothesis included, gets a
  sourceless blurb landing its starting credence — what to believe before
  anything else in the case is revealed — in its band.
- **QC** judges in the same direction: the edge gate estimates how much
  the cause multiplies the outcome's odds, once per clause, and checks
  that each clause pushes the stated way; the co-parent gate checks that the causes
  of one outcome are independent with the outcome unsettled; the
  gate-family gate checks that a gate node is independent of the cause of
  the edge it gates; the observation gate checks that a report reads on
  its own claim only and is a reading of it, not the claim re-asserted
  or denied; the credence gate checks that each blurb conveys its
  claim's starting credence (the claim's own band, or within 0.10 of the
  number; a flag is confirmed by a second judgment). Healing runs two
  extra rounds by default (`--qc-rounds 3`), and anything still flagged
  on the final text is written into that document item's
  `metadata.unresolved`.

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
  generation, repairs, seed invalidation, healing, and gate node
  co-location all key off the narrator.
- **Order.** Annotation runs hypothesis-outward in both directions:
  every cause strand first (targets-first, as before), then every effect
  strand, parents-first — an effect's call comes after all of its causes
  and writes its proposition together with the relations of its
  **incoming** edges. A gate node of an effect-side edge follows the
  effect that narrates it.
- **Prompts.** An effect node is told it lies below the hypothesis and is
  held to the mirror of the cause rule (`EFFECT NODES` in the annotation
  rules): it must be what its causes *produce* — a consequence, record,
  trace, measurement, or later event — never a verdict on or restatement
  of a cause, and a *separate* consequence from its fellow effects given
  their shared cause. The topic stage plans effect strands as
  consequences (`_branch_table`, `BRANCH_SYSTEM`, the strand audit) and
  the strand map tags them `(EFFECT strand)`.
- **Numbers.** An effect-side edge carries its two odds factors exactly
  like any other edge, read from cause to effect.
- **Gates.** The relation contract, the edge gate, the restatement gate,
  the gate-family gate and the starting-credence blurbs are unchanged on
  the effect side. The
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

One reading, "factors". A claim's number is its **starting credence**: the
reveal game's σ(β̃), what to believe before anything else in the case is
revealed, already pricing every unrevealed parent at its implicit prior. An
edge carries **two odds factors**: `up`, what the cause turning out true
multiplies the outcome's odds by, and `down`, what it turning out false
multiplies them by (both q-corrected, from pf's weight in bits). A gate's
text lands the same pair for the link while the gate holds; an
observation's text lands the factor the report applies to its claim (LR₊,
every report being on file and positive). Every worded rendering uses
band words only — the numbers never appear in revealed text or in a writer
prompt — and every blind judge recovers the number from the words. A
factor gate (edge, gate text, evidence on file) passes a judged factor
within ONE band of gold, in the right direction (`qc.FACTOR_BIN_TOL`).

---

## Probability-flow 1.4 documents (the causal-graph format)

A document in probability-flow's 1.4 format (`"format":
"probability-flow/causal-graph"` — variables, `causal`/`constitutive` edges,
a tagged-union CPD per variable with **weights in bits**, virtual-evidence
nodes, gates, a top-level `hypothesis`) is detected on input and decorated
under the **`factors`** semantics, the reveal-game reading (design:
`docs/cpt-schema-mode-spec.md`; the judge's arithmetic it has to match:
`docs/judge-combining-rules.md`). The reveal-game numbers come from pf's
own `probability_flow.reveal` module, never re-derived here:

- a node's number is its **starting credence** — the node's posterior in
  `reveal.induce(graph, revealed={node})` with its own report set aside:
  revealed alone, every parent folds at its implicit prior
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
  rides on the edge it gates (`gate_id`) — it is revealable only after that
  edge — and gets its own two-clause text for the gated pair;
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
gate** judges every claim's fact on file instead, against its linked
claims (the instrument must read on its own claim only) and against the
claim itself (the claim is the state of the world, the observation an
instrument's reading — never the claim re-asserted); the zero-call
observation-overlap screen flags an observation that repeats its claim's
distinctive wording and names no instrument of its own. On any pair or set
failure the node rewritten is the one bound to the fewest other nodes'
existing decorations.

pf's generator samples a **ground-truth world** but, since 1.4, does not
write it into the document; a document from an older generator may still
carry it (per variable `metadata.ground_truth`), and the adapter strips it
from everything it exposes (pf's own `leaks_ground_truth` is the test). Each
evidence node's `observed` outcome is set by pf's
`GraphSpec.evidence_observed`: the reveal game has every report on file and
positive, so `tools/generate_cg.py` sets it to true (`--observations drawn`
keeps pf's default, drawn from the world), and the write-back does the same
under `--evidence-observed true`, so the decorated document agrees with its
text. Observations never reach a prompt except as the policy sets them.

`nl_wrapper/causal_graph.py` is the only module that imports the package
(`probability_flow.CausalGraph`, the 1.4 series; a 1.4 reader refuses a 1.3
document, whose migration is a version-string edit), and lazily: the offline
tests that need no document run without it, and the document tests skip
themselves when it is absent.

```bash
# with the pf checkout on the path
PYTHONPATH="<pf checkout>:." python -m pytest tests/test_causal_graph.py tests/test_causal_graph_pipeline.py tests/test_generate_cg.py
PYTHONPATH="<pf checkout>:." python -m nl_wrapper examples/causal-graph-fixture.json --mock -o out/
# graphs with real numbers, through pf's own generator (seeded, reveal-legal)
PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seeds 1-10 --preset medium --viewer
```

Outputs add `decorated-causal-graph.json` (the input document decorated in
the format of [docs/document-format.md](docs/document-format.md), written
through pf's own writer with ids untouched: per claim and per edge
`metadata.decorations = {numeric, template, fuzzy}` and a `description`;
claims named by their propositions, evidence nodes by their observations;
pf's `reveal.induce` carries all of it into a revealed subgraph),
`causal-graph.png` (pf's renderer) and `viewer.html` — the interactive
viewer for these decorations, read straight off the decorated document
(`nl_wrapper.cg_viewer` over `nl_wrapper.decorated`: text from the
document's names, descriptions and decorations, numbers from pf; also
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
The viewer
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
carry the undercut suffix exactly as `fuzzy` would; the raw `relation_reason`
never does.)

- **`--relation-template`** — the deterministic strength sentence ("… being true
  would lend moderate support to …").
- **`--relation-reason`** — an LLM-written relation per causal edge
  ("Should the cause hold, {what that does to the outcome's odds}. Should
  it not, {what that does to them}."), each clause calibrated to one of
  the edge's two odds factors. Promoting and inhibiting edges share one
  prompt and are written in the same calls — each clause carries its own
  direction. Both on →
  "{relation} Overall, {template}".
- **`--credence-template`** — the deterministic starting-credence sentence
  ("Before anything else in the case is revealed, the claim … is likely to
  be true"; wording per [Number semantics](#number-semantics)).
- **`--credence-reason`** — an LLM-written starting-credence blurb per node
  (the hypothesis included, axioms never): a sourceless stance landing the
  node's band. Both on → "{blurb} Overall, {template}".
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
reported as warnings. A name an entry takes from its own claim or a
linked claim (an observation naming "a Leith shipping office" for a
claim about one) is that claim's subject, not a source, and does not
count. The **inference-language screen**
(`qc.inference_language`) flags relation clauses that argue from the cause
to the outcome ("suggests", "implies", "indicates", "is evidence",
"points to", "means that", "it follows", "must be / must have", "rules
out", "a sign of", "consistent with", "shows that", "hints at", "tells
us") and regenerates that relation with the phrases quoted; it runs right
after generation, in every verification sweep and in healing. The
**band-word screen** (`qc.band_word_screen`) holds every generated text
to its own band: each band word and variant, with its adverb
(`calibration.RESERVED_FACTOR_WORDS` / `RESERVED_CREDENCE_WORDS`), is
reserved for its band. A relation or gate clause may use its own factor's
words or none, never another band's ("substantially" in a moderate
clause, "slightly" in a weak one). The same holds for an evidence effect
sentence against its report's factor and for a blurb against its claim's
credence band. A hit regenerates the text with the words quoted; the
screen runs like the inference-language screen. Propositions,
observations and constituent texts are not screened.

**Blind judge gates** (`--qc`, default on) ask one blind question per item,
with the gold numbers hidden: edge-strength recovery (the judge estimates
how much the cause multiplies the outcome's odds, as defined by the
[number semantics](#number-semantics); plus restatement, relation
addresses the cause as stated, each clause's direction, and whether the
clauses describe the cause PRODUCING the outcome rather than an inference
or evidence — `production`, failure kind `inference`, repaired by relation
regeneration), co-parent
independence (the causes of one outcome, outcome unsettled), gate-family
independence, cross-strand coupling and cluster coupling, evidence
recovery (the report must land its two likelihoods), observation
independence (a report reads on its own claim only), and gate-text
recovery (the gated factor pair). The
**restatement gate** runs pre-generation on the judge client (see split
judge above); for causal edges it also asks whether the target is
something the source can bring about rather than a standing fact, a sign
of it, or independent of it (`brings_about`, failure kind
`not_produced`, repaired by rewriting the less-bound endpoint — never the
hypothesis). Each gate repairs its failures once — **targeted**: only the
flagged edges/nodes regenerate; untouched chunkmates keep their text and
are passed back as context — and re-checks; survivors are recorded, not
fatal.

**Verification** then re-measures the finished text: full deterministic
re-sweeps plus scoped re-judgments of exactly what changed after each gate
signed off, recorded under `verification` in `qc_report.json`.

**Healing** (`--qc-rounds N`, default 3 = two healing rounds, so a
healing repair is itself checked and repaired once; 1 = log-only sweep):
with N>1,
verification findings feed targeted repair rounds until clean or N rounds.
A per-item **ratchet** stops repair churn: feedback accumulates per
violation kind, and a repair that trades one violation for a new one is
reverted to the original text with both violations quoted on the next
attempt. The ratchet starts from the main pass's findings, so a healing
repair also carries what the main pass already repaired. Coupling and
cluster findings are kinds per partner claim (`cluster:n5`), so trading
a coupling with one claim for a coupling with another counts as a trade.
An edge whose relation was already rewritten for a magnitude miss and
still reads too STRONG is repaired by rewriting its narrated claim
instead: the two claims nearly require one another, and no relation can
read them weaker. `qc_report.json` keeps the full per-round history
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
plus gate node side-debates) are annotated one at a time: every cause-side
chunk after the chunks its edges point into, then every effect-side chunk
after the chunks its edges come from. Within a cause-side chunk the order
is targets-first, so every outcome a node acts on is written before the
node itself; within an effect-side chunk it is parents-first. Each call
writes the node's proposition *together with* the relation text
(the two clauses) of all the edges it narrates — its outgoing edges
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
  --relation-template / --no-lr-template      edge template sentence (default on)
  --relation-reason / --no-lr-reason          edge relation, the two clauses (default on)
  --credence-template / --no-prior-template  starting-credence template sentence (default on)
  --credence-reason / --no-prior-reason    starting-credence blurb (default on)
  --evidence-observed true|document|none
                        which outcome each report's text is written for
                        (default true: every report on file and positive)
  --min-node-text-length N / --max-node-text-length N
                        proposition word bounds as stated to the model
                        (defaults 8 / 25; enforced with silent slack,
                        4 / 30 at the defaults; 0 disables)
  --qc / --no-qc        blind QC gates + targeted repair (default on)
  --qc-rounds N         verify -> heal -> re-verify rounds (default 3 =
                        two healing rounds; 1 = one repair pass + log-only
                        sweep)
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
PYTHONPATH=~/Claude/probability-flow:. python -m pytest tests/ -q
```

Offline tests (no API key needed; the probability-flow checkout on
`PYTHONPATH`): the adapter and generator tool, chunking and strands, the
unified client and batch client, the deterministic validators and every QC
gate's repair path, the variety nets, decoration modes, prompt-cache
plumbing, annotation salvage, checkpoint/resume and retry behaviour, the
viewer — all against the mock pipeline. The client tests' live
structured+text round trips run only when `ANTHROPIC_API_KEY` /
`GROQ_API_KEY` are set (skipped otherwise).
