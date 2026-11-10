# Whole-graph review: 2 round(s)

Stopped: the round cap (2)

Shipped: round 1's case

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 7 | ready | 0 (0) | 0 | 0 | 0.22 | 184 | $0.00 |
| 2 | 9 | 0 | 9 | 2 | ready | 0 (0) | 0 | 0 | 0.34 | 167 | $0.00 |

# Round 1

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 0

## Findings (10 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [n3->n0] {confirmed 2 of 2} — flip_sign: persisting
- **F2** (major, relative_strength) [n4->n0] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, relative_strength) [n13->n12, n14->n12] {confirmed 2 of 2} — swap_weights: persisting
- **F4** (major, non_parent_mechanism) [n2->n1] {confirmed 2 of 2} — regen_relation: persisting
- **F5** (major, relative_strength) [n1] {confirmed 2 of 2} — shift_report: persisting
- **F6** (critical, report_direction) [n2] {confirmed 2 of 2} — flip_report: persisting
- **F7** (major, claim_meaning) [n5] {confirmed 2 of 2} — rewrite_claim: persisting
- **F8** (major, gate_alone) [n6] {confirmed 2 of 2} — delete_gate: proposal — illegal proposal: the gate's cluster has other claims
- **F8** (major, gate_alone) [n6] {confirmed 2 of 2} — regen_gate_text: persisting
- **F9** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record

## Regressions (edited items, newly flagged)

- none

## Spill-over (untouched items, newly flagged)

- none

## Persisting

- none

## Band words left by design after a number fit

- none

## The cold review after the edits (0 critical/major and 0 minor finding(s))

- none

## Model edits carried out (the hypothesis at full reveal)

- F1: flip_sign ['n3', 'n0'] — 0.389 → 0.497 (0.63 bits; the review so far 0.63)
- F6: flip_report ['n2'] — 0.497 → 0.415 (0.48 bits; the review so far 0.15)
- F2: shift_weight ['n4', 'n0'] — 0.415 → 0.425 (0.06 bits; the review so far 0.22)
- F5: shift_report ['n1'] — 0.425 → 0.426 (0.00 bits; the review so far 0.22)
- F3: swap_weights ['n12', 'n13', 'n14'] — 0.426 → 0.426 (0.00 bits; the review so far 0.22)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['n6'] — illegal proposal: the gate's cluster has other claims

# Round 2

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 0

## Findings (10 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [n3->n0] {confirmed 2 of 2} — record: record — flip_sign refused: round 1 already flipped it; a second flip would undo that
- **F2** (major, relative_strength) [n4->n0] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, relative_strength) [n13->n12, n14->n12] {confirmed 2 of 2} — record: record — swap_weights refused: round 1 already swapped these two links; a second swap would undo that
- **F4** (major, non_parent_mechanism) [n2->n1] {confirmed 2 of 2} — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F5** (major, relative_strength) [n1] {confirmed 2 of 2} — shift_report: carry_over — unit failed: UnitFailed: the report of n1 reads at 1.826x, not its number 3.8587x: its number must move to the step it reads at
- **F6** (critical, report_direction) [n2] {confirmed 2 of 2} — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F7** (major, claim_meaning) [n5] {confirmed 2 of 2} — rewrite_claim: persisting
- **F8** (major, gate_alone) [n6] {confirmed 2 of 2} — delete_gate: proposal — illegal proposal: the gate's cluster has other claims
- **F8** (major, gate_alone) [n6] {confirmed 2 of 2} — regen_gate_text: persisting
- **F9** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record

## Regressions (edited items, newly flagged)

- none

## Spill-over (untouched items, newly flagged)

- none

## Persisting

- none

## Band words left by design after a number fit

- none

## The cold review after the edits (0 critical/major and 0 minor finding(s))

- none

## Model edits carried out (the hypothesis at full reveal)

- F2: shift_weight ['n4', 'n0'] — 0.426 → 0.447 (0.12 bits; the review so far 0.34)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['n6'] — illegal proposal: the gate's cluster has other claims
