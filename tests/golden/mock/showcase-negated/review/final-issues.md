# Issues: Showcase: twenty claims, every structure (final-graph.json)

Hypothesis: claim hypothesis holds

7 unresolved · 0 disputed — not shown: entity names; prose warnings

Changes: links renumbered 4, reports renumbered 2, texts rewritten 4. This document's numbers are the answer key; the review changed them from the generator's on the items listed in the graph's metadata.review.changes. Items whose texts and inputs the review did not change keep the verdicts the automated checks gave them before the review.

- **unresolved**: Confirmed and still in the shipped text: a check's judgments agreed (or the review's did), and no later judge disputed it. Why it is still open is given with it. A minor finding of the review is listed as the reviewer raised it: the review confirms only critical and major findings.
- **disputed**: The two stages disagree: stage 2's check confirmed it and the whole-graph review judged it no defect, or the review found a defect in a flag stage 2's judges did not confirm. Both readings are given.

A judged check confirms a flag when two judgments agree (2 of 2) or a third breaks a split (2 of 3); a flag only one judgment raised is not an issue. Rule-based screens need no judgment: what they find is confirmed.

## Text and numbers

The text conveys a different strength or direction than the number behind it, so a judge reading the text reaches a different answer.

### Cause order — 1

Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently.

- **I1** · major · unresolved · B2->C2, C1->C2, B2, C2, C1 — (mock)
  - B2->C2: "Should the cause hold, with the cause holding, the outcome's odds move by factor 1.4142 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.7071 overall."
  - C1->C2: "Should the cause hold, with the cause holding, the outcome's odds move by factor 2.0 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.5 overall."
  - B2: "claim B2 holds"
  - C2: "claim C2 holds"
  - C1: "claim C1 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: swap_weights refused: round 1 already swapped these two links; a second swap would undo that

### Link strength — 2

A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers.

- **I2** · critical · unresolved · A0->A1, A0, A1 — (mock)
  - A0->A1: "Should the cause hold, with the cause holding, the outcome's odds move by factor 0.5774 overall. Should it not, with the cause absent, the outcome's odds move by factor 1.7321 overall."
  - A0: "claim A0 holds"
  - A1: "claim A1 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: flip_sign refused: round 1 already flipped it; a second flip would undo that
- **I3** · minor · unresolved · A1->A2, A1, A2 — The link account reads as moderate; the number behind it is powerful.
  - A1->A2: "Should the cause hold, with the cause holding, the outcome's odds move by factor 2.4495 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.4082 overall."
  - A1: "claim A1 holds"
  - A2: "claim A2 holds"
  - Number: powerful
  - Read as: moderate
  - Why still open: Flagged when stage 3 ran the checks again after the review's last edits: no round was left to edit it.

### Report strength — 1

A judge reads a report and grades how far it moves its claim's odds; the grade must land within one band of the real factor.

- **I4** · critical · unresolved · v21, A1 — (mock)
  - v21: "A1 archive logs A1 report A1 filed. Given this, the odds of the claim move by a factor 0.4286326618088298 given this report."
  - A1: "claim A1 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: flip_report refused: round 1 already flipped it; a second flip would undo that

### Starting credence — 1

A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band.

- **I5** · major · unresolved · A0 — (mock)
  - A0: "claim A0 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: The edit was made, then undone: the report of A0 reads at 4.25x, not its number 11.0099x: its number must move to the step it reads at

Checked, none found: Gate text.

## Independence

The model treats these claims as independent, but their text couples them, so evidence counts twice or leaks between strands.

### Gate acts alone — 1

A gate should only change how strongly its link's cause acts; read on its own, it must not make the outcome likelier or less likely.

- **I6** · major · unresolved · G1 — (mock)
  - G1: "claim G1 holds"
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

- **I7** · minor · unresolved ·  — (mock)
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: Recorded as minor in round 2: no edit was made for it.

Checked, none found: Band words, Empty starting-credence text, Inference language, Necessity words, Reused source, Shared invented entity.
