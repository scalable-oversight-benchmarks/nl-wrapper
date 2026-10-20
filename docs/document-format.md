# The decorated document format

nl-wrapper writes its main output, `decorated-causal-graph.json`, as a
probability-flow causal-graph document (pf 1.4.2 or later) with the decoration
text laid out as described here. The graph, its CPDs and every number are the
input document's; decoration adds names, descriptions and
`metadata.decorations`, and the document's `metadata.setting`: the case's
world line, also stated in the hypothesis's text.

## The three decoration fields

Every claim and every edge carries `metadata.decorations` with three strings:

| Field | Content |
|---|---|
| `template` | a fixed sentence built mechanically from the item's numbers, with **band words** in place of numbers |
| `numeric` | the same sentence with the band words replaced by the exact numbers |
| `fuzzy` | the model-written text for the item, which conveys the same strength in prose |

The item's `description` is `template + " " + fuzzy`. The run's composition
flags (`--credence-template`, `--credence-reason` for claims;
`--relation-template`, `--relation-reason` for edges) can leave either part out
of the description; the decorations always hold all three.

`numeric` states the answer exactly. It is for checking and calibration, never
for a judge. pf's `reveal.induce` keeps metadata in a revealed subgraph, so
whatever renders text for a judge must not show `metadata`, or at least
`decorations.numeric`.

An item whose text shipped with an issue the QC could not resolve also
carries `metadata.unresolved`: a list of one-line notes, one per issue
(for example `"edge_gate (magnitude): judge landed 3 bands from gold
(dramatic vs weak); CONFIRMED by an independent second judgment …"`). Claims
carry their proposition, blurb and independence findings; edges their
relation, gate or constituent findings; the claim → evidence edge the
observation and evidence findings (the evidence node has no metadata).
Items with no open issue have no `unresolved` field; the full record is
`qc_report.json`.

## Variables

**Claims.** `name` is the claim's proposition. `metadata.decorations`:

- `template`: the claim's **starting credence** (what to believe before
  anything else in the case is revealed) in band words, without restating the
  proposition: "Before anything else in the case is revealed, this claim is as
  likely as not to be true." The hypothesis begins "This is the question in
  dispute." and then states the case's setting, "The setting: …" (the world
  line every text may draw on, so a reader sees it too); an axiom (a root at
  credence 1) reads "This is taken as given".
- `numeric`: "… this claim has a probability of 0.4214 of being true."
- `fuzzy`: the starting-credence blurb, a sourceless stance that refers to the
  claim as "this".

The starting credence is the claim's posterior in
`reveal.induce(graph, revealed={claim})` with the claim's own evidence
un-observed: revealed alone, every parent folds in at its implicit prior.

**Evidence nodes.** `name` is the **observation**, what the instrument
registered. No `description`, no `metadata.decorations`, no `label`. The
report's text lives on the claim → evidence edge (below). The report's
`source` (who or what produced it), which the QC compares across reports,
is kept in the run's checkpoint, not in the document. `evidence_for` names
the claim and `observed` is `true` under the game's rule that every report is
on file and positive. How the report bears on its claim is decorated on the
claim → evidence edge.

## Edges

| Edge | Recognised by | `template` / `numeric` | `fuzzy` |
|---|---|---|---|
| Causal | `kind: "causal"`, not a gate source | both odds factors in band words / exact | "Should the cause hold, … Should it not, …" |
| Constitutive (part → whole) | `kind: "constitutive"` | the part's role under `and` / `or`, plus the leak / the exact leak | the part's text, about its own part and the whole only |
| Gate | `kind: "causal"`, source listed in the target CPD's `gates` | the gated link's factors while the gate holds / exact | "While the gate holds, should “cause” hold, … Should it not, …" |
| Evidence (claim → evidence) | target is an evidence node | the report's effect on the claim / the exact LR+ | "Given this, …", without repeating the observation |

- **Odds factors.** For an edge of weight `w` bits whose cause has implicit
  prior `q`: up = 2^((1−q)·w) is what the cause turning out true multiplies
  the outcome's odds by; down = 2^(−q·w) is what it turning out false does.
- **Gates.** A gate source has weight 0 on the target; while it holds, the
  modulated parent's weight is replaced by `weight_when_gated`. The gate's text
  sits on the gate's own edge and describes the modulated link while the gate
  holds, with the gated factors.
- **Evidence.** LR+ = P(report | claim true) / P(report | claim false). Under
  the positive-report rule it is the only number the evidence contributes.
- **Leak.** The probability that a definitional whole holds regardless of its
  parts. The template mentions it only at 0.005 or above.

## Band words

| Starting credence | Band | | Factor (or its inverse) | Band |
|---|---|---|---|---|
| 0 | impossible | | 1 – 1.37 | faint |
| 0 – 0.15 | very unlikely | | 1.37 – 2.12 | weak |
| 0.15 – 0.40 | unlikely | | 2.12 – 3.46 | moderate |
| 0.40 – 0.60 | an even chance | | 3.46 – 5.02 | substantial |
| 0.60 – 0.85 | likely | | 5.02 – 7.94 | powerful |
| 0.85 – 1 | very likely | | 7.94 – 15.81 | dramatic |
| 1 | beyond dispute | | above 15.81 | overwhelming |

The factor bands were re-cut on 2026-10-14 from how the production judge
decodes each word (`tools/probe_calibration.py`, the template and word
probes): a band's representative is its word's median reading in a
relation's "true" half. The same word reads about 0.7× as strong in a
relation's "false" half, and stronger at the top in a report on file.

## Definitions

A definitional whole is a different fact from each of its parts, tied to
them by conditions (user ruling 2026-10-15): under `and` every part is a
necessary condition and together they guarantee the whole; under `or`
each part on its own guarantees it. A constitutive edge's `fuzzy` says
what its part is a condition for, about that part and the whole only.
Generated graphs whose definitions cannot be written as separate facts —
the hypothesis among the parts (a provisional rule), or two parts linked
by a path — are skipped by `tools/generate_cg.py` and warned about at
decoration (`input_warnings` in `qc_report.json`).

## Ids and open items

- **Ids.** pf's generator assigns claim ids `n0`, `n1`, … and gives each
  evidence node its claim's id plus `-ve` (`n12-ve`). nl-wrapper keeps
  whatever ids its input has.
- **`evidence_for`.** Proposed for removal once pf identifies evidence by its
  id; until then it stays, because pf finds evidence nodes through it.
- **Other output files.** `decorations.json`, `glossary.json` and
  `gold-graph.json` are no longer written for a document; the run writes
  the decorated document, `qc_report.json`, `causal-graph.png`,
  `viewer.html`, the call log and the checkpoint. nl-wrapper's own tools
  (the viewer, `tools/probe_calibration.py`, `tools/measure_calibration.py`)
  read the decorated document (`nl_wrapper.decorated`); the probe tool
  falls back to `gold-graph.json` only for folders decorated before the
  document carried its decorations.
