# Issues: generated/9 (final-graph.json)

Hypothesis: claim hypothesis holds

7 unresolved · 0 disputed — not shown: entity names; prose warnings

Changes: links renumbered 1, reports renumbered 2, texts rewritten 3. This document's numbers are the answer key; the review changed them from the generator's on the items listed in the graph's metadata.review.changes. Items whose texts and inputs the review did not change keep the verdicts the automated checks gave them before the review.

- **unresolved**: Confirmed and still in the shipped text: a check's judgments agreed (or the review's did), and no later judge disputed it. Why it is still open is given with it. A minor finding of the review is listed as the reviewer raised it: the review confirms only critical and major findings.
- **disputed**: The two stages disagree: stage 2's check confirmed it and the whole-graph review judged it no defect, or the review found a defect in a flag stage 2's judges did not confirm. Both readings are given.

A judged check confirms a flag when two judgments agree (2 of 2) or a third breaks a split (2 of 3); a flag only one judgment raised is not an issue. Rule-based screens need no judgment: what they find is confirmed.

## Text and numbers

The text conveys a different strength or direction than the number behind it, so a judge reading the text reaches a different answer.

### Cause order — 1

Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently.

- **I1** · major · unresolved · n0->n16, n15->n16, n0, n16, n15 — (mock)
  - n0->n16: "Should the cause hold, with the cause holding, the outcome's odds move by factor 3.0658 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.3262 overall."
  - n15->n16: "Should the cause hold, with the cause holding, the outcome's odds move by factor 1.3245 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.755 overall."
  - n0: "claim hypothesis holds"
  - n16: "claim n16 holds"
  - n15: "claim n15 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: The edit was made, then undone: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.263 (1.80 bits > 1.5)

### Link strength — 2

A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers.

- **I2** · critical · unresolved · n1->n0, n1, n0 — (mock)
  - n1->n0: "Should the cause hold, with the cause holding, the outcome's odds move by factor 2.4154 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.414 overall."
  - n1: "claim n1 holds"
  - n0: "claim hypothesis holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: The edit was made, then undone: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.799 (1.68 bits > 1.5)
- **I3** · minor · unresolved · n9->n0, n9, n0 — The link account reads as weak; the number behind it is substantial.
  - n9->n0: "Should the cause hold, with the cause holding, the outcome's odds move by factor 1.937 overall. Should it not, with the cause absent, the outcome's odds move by factor 0.5163 overall."
  - n9: "claim n9 holds"
  - n0: "claim hypothesis holds"
  - Number: substantial
  - Read as: weak
  - Why still open: Flagged when stage 3 ran the checks again after the review's last edits: no round was left to edit it.

### Report strength — 1

A judge reads a report and grades how far it moves its claim's odds; the grade must land within one band of the real factor.

- **I4** · critical · unresolved · n2-ve, n2 — (mock)
  - n2-ve: "N2 archive logs n2 report n2 filed. Given this, the odds of the claim move by a factor 0.42625745950554134 given this report."
  - n2: "claim n2 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: flip_report refused: round 1 already flipped it; a second flip would undo that

### Starting credence — 1

A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band.

- **I5** · major · unresolved · n1 — (mock)
  - n1: "claim n1 holds"
  - Why it misleads: (mock)
  - Words at fault: (mock)
  - Why still open: The edit was made, then undone: the report of n1 reads at 0.162x, not its number 0.0447x: its number must move to the step it reads at

Checked, none found: Gate text.

## Independence

The model treats these claims as independent, but their text couples them, so evidence counts twice or leaks between strands.

### Gate acts alone — 1

A gate should only change how strongly its link's cause acts; read on its own, it must not make the outcome likelier or less likely.

- **I6** · major · unresolved · n3 — (mock)
  - n3: "claim n3 holds"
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
