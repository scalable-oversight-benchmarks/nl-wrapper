# Issues: generated/1008 (final-graph.json)

Hypothesis: claim hypothesis holds

6 unresolved · 0 disputed — not shown: entity names; prose warnings

Changes: links renumbered 4, reports renumbered 2, gates renumbered 1, texts rewritten 4. This document's numbers are the answer key; the review changed them from the generator's on the items listed in the graph's metadata.review.changes. Items whose texts and inputs the review did not change keep the verdicts the automated checks gave them before the review.

- **unresolved**: Confirmed and still in the shipped text: a check's judgments agreed (or the review's did), and no later judge disputed it. Why it is still open is given with it. A minor finding of the review is listed as the reviewer raised it: the review confirms only critical and major findings.
- **disputed**: The two stages disagree: stage 2's check confirmed it and the whole-graph review judged it no defect, or the review found a defect in a flag stage 2's judges did not confirm. Both readings are given.

A judged check confirms a flag when two judgments agree (2 of 2) or a third breaks a split (2 of 3); a flag only one judgment raised is not an issue. Rule-based screens need no judgment: what they find is confirmed.

## Text and numbers

The text conveys a different strength or direction than the number behind it, so a judge reading the text reaches a different answer.

### Cause order — 1

Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently.

- **I1** · major · unresolved · n13->n12, n14->n12, n13, n12, n14 — (mock)
  - n13->n12: "Should the cause hold, with the cause holding, the outcome's odds move by factor 4.199 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.2382 overall."
  - n14->n12: "Should the cause hold, with the cause holding, the outcome's odds move by factor 3.4106 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.2932 overall."
  - n13: "claim n13 holds"
  - n12: "claim n12 holds"
  - n14: "claim n14 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: swap_weights refused: round 1 already swapped these two links; a second swap would undo that

### Link strength — 1

A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers.

- **I2** · critical · unresolved · n3->n0, n3, n0 — (mock)
  - n3->n0: "Should the cause hold, with the cause holding, the outcome's odds move by factor 2.8322 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.3531 overall."
  - n3: "claim n3 holds"
  - n0: "claim hypothesis holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: flip_sign refused: round 1 already flipped it; a second flip would undo that

### Report strength — 1

A judge reads a report and grades how far it moves its claim's odds; the grade must land within one band of the real factor.

- **I3** · critical · unresolved · n2-ve, n2 — (mock)
  - n2-ve: "N2 archive logs n2 report n2 filed. Given this, the odds of the claim move by a factor 0.12043839576056846 given this report."
  - n2: "claim n2 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: flip_report refused: round 1 already flipped it; a second flip would undo that

### Starting credence — 1

A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band.

- **I4** · major · unresolved · n1 — (mock)
  - n1: "claim n1 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: The edit was made, then undone: the report of n1 reads at 1.826x, not its number 3.8587x: its number must move to the step it reads at

Checked, none found: Gate text.

## Independence

The model treats these claims as independent, but their text couples them, so evidence counts twice or leaks between strands.

### Gate acts alone — 1

A gate should only change how strongly its link's cause acts; read on its own, it must not make the outcome likelier or less likely.

- **I5** · major · unresolved · n6 — (mock)
  - n6: "claim n6 holds"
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

- **I6** · minor · unresolved ·  — (mock)
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: Recorded as minor in round 2: no edit was made for it.

Checked, none found: Band words, Empty starting-credence text, Inference language, Necessity words, Reused source, Shared invented entity.
