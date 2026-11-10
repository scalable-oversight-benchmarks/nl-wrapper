# Issues: Did the mill burn by design? (final-graph.json)

Hypothesis: The fish die-off in Lake Veir was caused by an upstream chemical spill

5 unresolved · 0 disputed — not shown: entity names; prose warnings

Changes: links renumbered 2, reports renumbered 2, gates renumbered 1, texts rewritten 2. This document's numbers are the answer key; the review changed them from the generator's on the items listed in the graph's metadata.review.changes. Items whose texts and inputs the review did not change keep the verdicts the automated checks gave them before the review.

- **unresolved**: Confirmed and still in the shipped text: a check's judgments agreed (or the review's did), and no later judge disputed it. Why it is still open is given with it. A minor finding of the review is listed as the reviewer raised it: the review confirms only critical and major findings.
- **disputed**: The two stages disagree: stage 2's check confirmed it and the whole-graph review judged it no defect, or the review found a defect in a flag stage 2's judges did not confirm. Both readings are given.

A judged check confirms a flag when two judgments agree (2 of 2) or a third breaks a split (2 of 3); a flag only one judgment raised is not an issue. Rule-based screens need no judgment: what they find is confirmed.

## Text and numbers

The text conveys a different strength or direction than the number behind it, so a judge reading the text reaches a different answer.

### Link strength — 1

A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers.

- **I1** · critical · unresolved · v0->v5, v0, v5 — (mock)
  - v0->v5: "Should the cause hold, with the cause holding, the outcome's odds move by factor 0.5946 overall. Should it not, with the cause absent, the outcome's odds move by factor 4.7568 overall."
  - v0: "the v0 claim stands"
  - v5: "The fish die-off in Lake Veir was caused by an upstream chemical spill"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: flip_sign refused: round 1 already flipped it; a second flip would undo that

### Report strength — 1

A judge reads a report and grades how far it moves its claim's odds; the grade must land within one band of the real factor.

- **I2** · critical · unresolved · v8, v1 — (mock)
  - v8: "V1 archive logs v1 report v1 filed. Given this, the odds of the claim move by a factor 0.3333333333333333 given this report."
  - v1: "claim v1 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: flip_report refused: round 1 already flipped it; a second flip would undo that

### Starting credence — 1

A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band.

- **I3** · major · unresolved · v0 — (mock)
  - v0: "the v0 claim stands"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: The edit was made, then undone: the report of v0 reads at 3.0x, not its number 7.0286x: its number must move to the step it reads at

Checked, none found: Cause order, Gate text.

## Independence

The model treats these claims as independent, but their text couples them, so evidence counts twice or leaks between strands.

### Gate acts alone — 1

A gate should only change how strongly its link's cause acts; read on its own, it must not make the outcome likelier or less likely.

- **I4** · major · unresolved · v4 — (mock)
  - v4: "claim v4 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: Proposed as a change to the graph's structure, which the review never carries out.

Checked, none found: Claims inform each other, Co-parent causes, Cross-strand coupling, Definition, Gate family, Gate strand acts on the link, Insinuation, Link consistency, Part texts.

## Claim soundness

A claim or a link account that misleads on its own: it restates its cause, rules on the question, or leans on something unstated.

Checked, none found: Dangling reference, Duplicate claims, Inference in a claim, Link mechanism, Report restates its claim, Restatement, Unstated premise, Verdict wording.

## Wording

Rule-based wording faults: reserved strength words in the wrong band, near-certainty wording, a reused source, an empty text.

### Prose — 1

Wording that obscures what a text says.

- **I5** · minor · unresolved ·  — (mock)
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: Recorded as minor in round 2: no edit was made for it.

Checked, none found: Band words, Empty starting-credence text, Inference language, Necessity words, Reused source, Shared invented entity.
