# Calibration probes

`tools/probe_calibration.py` measures whether fuzzy's band words carry
their numbers. A blind judge reads ONE text (no gold anywhere in the
prompt) and returns the number(s) it conveys; the probe scores the decode
against gold in **bits** and in **bands**. The deterministic TEMPLATE
and the model-GENERATED text of each family are measured separately.

## Families

| family | number(s) probed | template | generated text (gold field) | judge |
|---|---|---|---|---|
| `credence` | the node's starting credence | `describe.node_fuzzy` | `credence_reason` (old: `prior_reason`) | new `CREDENCE_PROBE_SYSTEM` + `CredenceEstimate` (in the probe module) |
| `relation` | UP (cause true) and DOWN (cause false) factors | `describe.factor_template` | `relation_reason` (old: `lr_reason`) | `qc.FACTOR_GATE_SYSTEM` + `FactorEstimate` |
| `gate` | the GATED factor pair | `describe.gate_template` | `gate_reason` | the same, with the gate gate's "Established gate: …" context line |
| `evidence` | the report's odds factor (LR+ = p_if / p_if_not on file) | `describe.evidence_template` | `observation_reason` | `qc.EVIDENCE_FACTOR_GATE_SYSTEM` + `EvidenceFactorEstimate` |
| `evidence-rows` (group) | p_if and p_if_not (and their LR+) for a report whose outcome is not known | `describe.evidence_template` | `observation_reason` | `qc.EVIDENCE_GATE_SYSTEM` + `EvidenceEstimate` |

The relation, gate and evidence prompts are **captured** from the
production gates themselves (`qc.run_edge_gate`, `run_gate_text_gate`,
`run_evidence_gate`, driven by a client that records the first call and
aborts it). The probe asks exactly what the gate asks, and keeps asking it
if the gates change. Templates are always rendered by the `describe.*`
functions, so a template rewording is picked up automatically.

Evidence is the urgent family. A reviewed item had p_if 0.50 / p_if_not
0.20 (LR+ 2.5) but read like LR+ 8–9, and both the ±0.2 row gate and a
median-only summary hid it. The probe scores LR+ in bits and lists the
worst items individually.

## Items

- `--source synthetic` (templates only) covers every band deterministically,
  using neutral placeholder claims ("Factor K is present in the case"):
  - credence: every `CREDENCE_BINS` band, in both the claim frame and the
    hypothesis frame. A credence of 1 is placed on a node with causes,
    because a root at 1 is an axiom with fixed framing.
  - relation: the full cross product of UP × DOWN over {exactly 1} ∪
    every factor band up ∪ every factor band down. That is (2·7+1)² = 225
    items.
  - gate: each effect (weakened / strengthened / reversed) × every band ×
    promote/inhibit, plus one `removed` gate.
  - evidence: a report on file at every signed factor band, plus the 5×5
    grid of row bands for an unknown outcome.
  - `--points-per-band k` uses k interior points per band instead of the
    representative. Relations grow as (14k+1)².
- `--source run --run-dir D` harvests a decorated run: `D` is a graph's
  output directory (it holds `decorated-causal-graph.json`), a set/pack
  directory whose subdirectories hold one, or a document path. The
  document is read directly (`nl_wrapper.decorated`): each item's
  template and generated text are its `metadata.decorations.template`
  and `.fuzzy` (for evidence, the observation — the evidence node's
  name — followed by the edge's fuzzy, the text the evidence gate
  judges); the numbers come from pf through the adapter. A folder
  decorated before the document carried its decorations falls back to
  its `gold-graph.json` (templates re-rendered, generated texts from the
  gold, filled from `decorations.json`; current and pre-rename field
  names). Anything left out is counted under `skipped`: axioms, edges
  with only an `lr`, categorical evidence, and items with no generated
  text.
- `--limit N` keeps at most N items per group, for a cheap pilot.

## Running

```bash
export PYTHONPATH=/path/to/probability-flow:.
# 1. ALWAYS dry-run first: item counts per group + planned model calls
python tools/probe_calibration.py --source synthetic --dry-run
python tools/probe_calibration.py --source run --run-dir runs/<pack> --dry-run
# 2. offline plumbing check (oracle stub, zero error expected)
python tools/probe_calibration.py --source synthetic --mock -o /tmp/probe-mock
# 3. the real probe (API key via --env-file; or a subscription client)
python tools/probe_calibration.py --source run --run-dir runs/<pack> \
    --votes 3 -o out/probe --env-file /path/.env [--provider anthropic --model ...]
python tools/probe_calibration.py --source synthetic --families evidence -o out/probe-ve \
    --client-class claude_code_harness.nl_client:ClaudeCodeClient --model claude-opus-5
```

Other flags: `--families credence,relation,gate,evidence`,
`--variants template,generated`, `--repeats R`, `--concurrency N`, and
`--worst K` (how many worst items to list per group). In code,
`probe(client, items, votes=, repeats=)` accepts any object with
`LLMClient`'s `structured()` surface.

**Cost:** calls = items × votes × repeats. The probe prints this before
it runs, and `--dry-run` prints only this. At the defaults (votes 3,
repeats 1):

- synthetic, all families: 322 items → 966 calls.
- the gen20b-s17 pack: 112 items → 336 calls.

## Reading the output

`-o DIR` gets three files:

- `probe_results.json`: the config, item counts, skipped counts and
  usage. Under `summary[group]` it has stats for each quantity and the
  worst items. Every item is listed with its text and judge prompt, and
  every result keeps each vote's decode and score.
- `probe_summary.md`: one table row for each group × quantity, then the
  worst items for each group (gold → decoded, bits, bands, text) and the
  band confusion lists.
- `llm_log.csv`: the client's call log.

What each measure means:

- **Bits.** The error is log2 of the decoded/gold factor ratio, or of the
  odds ratio for a probability. Probabilities are clamped to [0.01, 0.99]
  first. One factor band is about 0.6–0.9 bits wide.
- **Signed error / bias.** For factors, + means the judge read the factor
  STRONGER than gold (further from 1). For probabilities, + means it read
  the claim as MORE LIKELY. A family-wide positive bias means the words
  overstate.
- **Band hit.** The decoded band equals the gold band. For a gold factor
  of exactly 1 ("unchanged"), anything inside the faint band either way
  counts as a hit, as in the production gate. The confusion lists count
  gold band → decoded band.
- **Wrong direction.**
  - Factor: the odds were read moving the other way.
  - Probability: gold is below 0.4 and the decode is above 0.5, or gold
    is at least 0.6 and the decode is below 0.5.
- **Votes.** A result aggregates its votes: the median, or the geometric
  median for factors. The `vote band hit` and `vote p90` columns score
  every single vote, so a bad minority that the median hides still
  shows.
- **Worst items.** For each group, results are ranked by their largest
  absolute error and listed individually. Read these, not just the
  medians.
- **Flags.** The factor judge also answers `restatement` and
  `addresses_cause`. The probe counts the results where any vote raised
  one.

**Comparing template and generated text.** The template's error is the
floor that band quantisation sets. If the generated text is much worse
than its template, the writer is drifting. If the template itself misses,
the band words or the template frame are at fault.
