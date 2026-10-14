# Calibration probes

`tools/probe_calibration.py` measures whether fuzzy's band words carry
their numbers. A blind judge reads ONE text (no gold anywhere in the
prompt) and returns the number(s) it conveys; the probe scores the decode
against gold in **bits** and in **bands**. The deterministic TEMPLATE
and the model-GENERATED text of each family are measured separately.

## Families

| family | number(s) probed | template | generated text (gold field) | judge |
|---|---|---|---|---|
| `credence` | the node's starting credence | the claim's `decorations.template` | the claim's `decorations.fuzzy` (the blurb) | `qc.CREDENCE_GATE_SYSTEM` + `CredenceEstimate` (the credence gate's own) |
| `relation` | UP (cause true) and DOWN (cause false) factors | the edge's `decorations.template` | the edge's `decorations.fuzzy` (the two clauses) | `qc.FACTOR_GATE_SYSTEM` + `FactorEstimate` |
| `gate` | the GATED factor pair | the gate edge's `decorations.template` | the gate edge's `decorations.fuzzy` | the same, with the gate-text gate's "Established gate: …" context line |
| `evidence` | the report's odds factor (LR+ on file) | the claim → evidence edge's `decorations.template` | the observation (the evidence node's name) + the edge's `decorations.fuzzy` ("Given this, …") | `qc.EVIDENCE_FACTOR_GATE_SYSTEM` + `EvidenceFactorEstimate` |

The credence prompt is the credence gate's own (`qc.CREDENCE_GATE_SYSTEM`,
call kind `qc_credence`). The relation, gate and evidence prompts are
**captured** from the production gates themselves (`qc.run_edge_gate`, `run_gate_text_gate`,
`run_evidence_gate`, driven by a client that records the first call and
aborts it). The probe asks exactly what the gate asks, and keeps asking it
if the gates change. Templates are always rendered by the `describe.*`
functions, so a template rewording is picked up automatically.

**Template items carry one probe-only line** (`TEMPLATE_CONTEXT`),
prefixed to their user message: the production prompts describe the
generated text's frames ("Should the cause hold, … Should it not, …"),
while a relation template reads "Taking X: should it turn out true, …".
The line tells the judge which half is which, so a template decode
measures the band words rather than the frame mismatch. Generated-text
items get no such line, and the production prompts are unchanged.

**The judge is the production one** by default: Opus through the harness
(`claude_code_harness.nl_client:ClaudeCodeClient`, `claude-opus-5`, the
checkout from `--harness`), at the production effort. `--client-class api`
uses nl-wrapper's own API client instead (`--provider`, `--env-file`).

Evidence is the urgent family. A reviewed item had p_if 0.50 / p_if_not
0.20 (LR+ 2.5) but read like LR+ 8–9, and both the ±0.2 row gate and a
median-only summary hid it. The probe scores LR+ in bits and lists the
worst items individually.

## Items

- `--source synthetic` (templates only) covers every band with ONE point
  per band (the band's representative: a band's template text is the same
  at every point inside it), using neutral placeholder claims ("Factor K
  is present in the case"):
  - credence: the five bands a starting credence can take, in both the
    claim frame and the hypothesis frame (10 items). 0 and 1 are not
    starting credences; an axiom carries no credence sentence.
  - relation: the pairs a causal edge can carry — PROMOTE (up > 1 > down)
    and INHIBIT (up < 1 < down), every up band against every down band,
    plus the no-bearing pair (1, 1): 2·7·7 + 1 = 99 items.
  - gate: each effect (weakened / strengthened / reversed) once per band,
    promote and inhibit alternating so every band is probed both ways
    across the effects, plus one `removed` gate (22 items). The gate
    template is a one-line effect lead-in on the factor sentence the
    relation grid already covers in full.
  - evidence: a report on file at every signed factor band, plus the
    unchanged report (15 items).
- `--source run --run-dir D` harvests a decorated run: `D` is a graph's
  output directory (it holds `decorated-causal-graph.json`), a set/pack
  directory whose subdirectories hold one, or a document path. The
  document is read directly (`nl_wrapper.decorated`): each item's
  template and generated text are its `metadata.decorations.template`
  and `.fuzzy` (for evidence, the observation — the evidence node's
  name — followed by the edge's fuzzy, the text the evidence gate
  judges); the numbers come from pf through the adapter. Only decorated
  probability-flow 1.x documents are read. Anything left out is counted
  under `skipped`: axioms, categorical evidence, and items with no
  generated text.
- `--limit N` keeps at most N items per group, for a cheap pilot.

## Running

```bash
export PYTHONPATH=/path/to/probability-flow:.
# 1. ALWAYS dry-run first: item counts per group + planned model calls
python tools/probe_calibration.py --source synthetic --dry-run
python tools/probe_calibration.py --source run --run-dir runs/<pack> --dry-run
# 2. offline plumbing check (oracle stub, zero error expected)
python tools/probe_calibration.py --source synthetic --mock -o /tmp/probe-mock
# 3. the real probe, with the production judge (Opus through the harness)
python tools/probe_calibration.py --source synthetic --votes 3 -o out/probe
python tools/probe_calibration.py --source run --run-dir runs/<pack> --votes 3 -o out/probe-run
```

Other flags: `--families credence,relation,gate,evidence`,
`--variants template,generated`, `--repeats R`, `--concurrency N`, and
`--worst K` (how many worst items to list per group). In code,
`probe(client, items, votes=, repeats=)` accepts any object with
`LLMClient`'s `structured()` surface.

**Cost:** calls = items × votes × repeats. The probe prints this before
it runs, and `--dry-run` prints only this. At the defaults (votes 3,
repeats 1):

- synthetic, all families: 146 items → 438 calls.
- the gen20-s142 lighthouse run: 114 items → 342 calls.

## Reading the output

`-o DIR` gets three files:

- `probe_results.json`: the config, item counts, skipped counts and
  usage. Under `summary[group]` it has stats for each quantity and the
  worst items. Every item is listed with its text and judge prompt, and
  every result keeps each vote's decode and score.
- `probe_summary.md`: one table row for each group × quantity; the
  per-band verdict table; then the worst items for each group (gold →
  decoded, bits, bands, text) and the band confusion lists.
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
  - Probability: the credence gate's own rule — gold at or above 0.6 read
    below 0.4, or gold at or below 0.4 read above 0.6.
- **Band verdict (the pass rule).** Per gold band, over every single vote
  (one point per band leaves too few items for a rate): a band PASSES when
  at least 80% of its decodes land within the matching production gate's
  own tolerance (factors: one band, the right direction; credence: the
  claim's band or within 0.10) and its median signed error is under 0.5
  bits. The bands are provisional — a FAIL is the signal to re-cut a band
  or re-word a template.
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

## Known results (2026-10-14, Opus through the harness)

- **First template probe** (`runs/probes/templates-14-oct`): credence
  templates calibrated; factor words read on a compressed scale
  ("moderate" ≈ "noticeable" ≈ 2.5, "compelling" ≈ 6).
- **Word probe** (`runs/probes/words-14-oct`): 17 candidate words in six
  template positions. The factor bands were re-cut from it
  (`calibration.FACTOR_BINS`: faint, weak, moderate, substantial,
  powerful, dramatic, overwhelming).
- **Validation probe** (`runs/probes/templates-recut-14-oct`): bands
  passing went from 35 to 65 of 80; relation true halves 97% in band.
- **Accepted positional lean** (user, 2026-10-14), one word per band in
  every position:
  - a relation's or gate's FALSE half reads weaker than its band for
    strong links (relation false halves: 50% in band, bias −0.29 b;
    "powerful" / "dramatic" down factors about −0.7 b) — the same word
    reads about 0.7× as strong in a false half;
  - a report on file reads stronger from "substantial" up (+0.5 to
    +1.3 b) — the report's present-tense frame amplifies;
  - both stay within the gates' one-band tolerance, so templates do not
    trigger repairs.

  Choosing the word per position (for example "massive" for a false half
  that must convey ~10×, "powerful" for a report of ~10×) was measured and
  set aside; the word probe's per-position readings are the starting
  point if it is revisited. The evaluation pipeline is expected to show
  how much the lean matters to the judges that read the documents.

- **First generated-text probe** (`runs/probes/generated-r2-14-oct`, the
  r2 lighthouse decoration `runs/gen20-s142/opus-14-oct-r2`):
  - The relation writer shifted band words. 13 of 15 relations used a
    neighbouring band's adverb: "substantially" for moderate, "slightly"
    for weak, "powerfully" for substantial. Moderate true halves read
    +0.88 b (their templates +0.48 b).
  - Since then every band word is reserved for its band
    (`qc.band_word_screen`; see the README's deterministic validators).
  - Evidence text read better than its template (bias −0.17 b against
    +0.44 b).
  - "Unlikely" blurbs and templates read low (about −0.9 to −1.3 b): this
    graph's unlikely claims sit at 0.30–0.39, and the word reads about
    0.2. It stays within the credence gate's tolerance.

- **After the reserved-word rule** (`runs/probes/generated-r3-15-oct`,
  relation and gate only, on the r3 run `runs/gen20-s142/opus-14-oct-r3`):
  - Every relation used its own band's words.
  - Moderate true halves read +0.55 b, the same as their templates
    (r2: +0.88 b against +0.48 b).
  - False halves read +0.11 b against −0.06 b for their templates (r2:
    +0.36 b against −0.07 b).
  - Gate text read +0.04 b.
  - The remaining true-half lean comes from the claims: real claim pairs
    read moderate links about +0.5 b strong even in the template, which
    the synthetic placeholder probe does not show.
  - Link ranking (`runs/ranking/lighthouse-r3-15-oct`): 2/18 text-mode
    inversions, both within-band ties between two weak causes.

**Comparing template and generated text.** The template's error is the
floor that band quantisation sets. If the generated text is much worse
than its template, the writer is drifting. If the template itself misses,
the band words or the template frame are at fault.

## Link ranking (`tools/measure_ranking.py`)

A claim with two or more causes (or two or more outcomes) carries one
number per link, but the claims suggest strengths of their own. The
ranking judge (`nl_wrapper.ranking`) reads one claim and its linked
claims and ranks the links strongest first. A link's strength is
|log2(UP / DOWN)|. A pair of links is scored when their strengths
differ by at least 0.5 b. Each set is read in three modes:

| mode | the judge sees | measures |
|---|---|---|
| `claims` | the claims alone | the strength the pairings themselves imply |
| `text` | the claims and each link's relation text (`decorations.fuzzy`) | what a reader of the document sees |
| `template` | the claims and each link's template at the current band words | a control: what the band words alone carry |

Votes show the links in a rotated order, so position does not decide the
rank. The command takes `--document` (a document or a run directory),
`--modes`, `--votes`, `--mock` and `--dry-run`. Calls = sets × modes ×
votes.

**Baseline (2026-10-14, gen20-s142 lighthouse, 5 sets, 6 scored pairs,
3 votes; `runs/ranking/lighthouse-baseline-14-oct`):**

| mode | inverted scored pair-votes |
|---|---|
| `claims` | 10 / 18 |
| `text` | 2 / 18 |
| `template` | 3 / 18 |

The claims alone often imply the opposite order: all of H's causes
reversed, and the shut oil cock read as the stronger cause of the
leftover oil. The generated text overrides most of that. Its two
inversions are on one claim, the coble, whose two outcome links were
written in near-identical weak words. The template inversions are a
within-band tie: 1.92 and 1.56 both read "weak", so the claims break
the tie.
