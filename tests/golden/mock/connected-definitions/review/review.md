# Whole-graph review: 2 round(s)

Stopped: the round cap (2)

Shipped: round 1's case

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 8 | ready | 0 (0) | 0 | 0 | 0.41 | 218 | $0.00 |
| 2 | 9 | 0 | 9 | 4 | ready | 0 (0) | 0 | 0 | 0.94 | 206 | $0.00 |

# Round 1

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 0

## Findings (11 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [n11->n0] {confirmed 2 of 2} — flip_sign: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.436 -> 0.706 (1.63 bits > 1.5)
- **F2** (major, relative_strength) [n15->n0] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, relative_strength) [n1->n2, n3->n2] {confirmed 2 of 2} — swap_weights: persisting
- **F4** (major, non_parent_mechanism) [n4->n1] {confirmed 2 of 2} — regen_relation: persisting
- **F5** (major, relative_strength) [n1] {confirmed 2 of 2} — shift_report: persisting
- **F6** (critical, report_direction) [n2] {confirmed 2 of 2} — flip_report: persisting
- **F7** (major, claim_meaning) [n6] {confirmed 2 of 2} — rewrite_claim: persisting
- **F8** (major, gate_alone) [n12] {confirmed 2 of 2} — delete_gate: proposal — legal proposal
- **F8** (major, gate_alone) [n12] {confirmed 2 of 2} — regen_gate_text: persisting
- **F9** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record
- **F1** (critical, sign) [n11->n0] {confirmed 2 of 2} — regen_relation: persisting — after flip_sign failed: unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.436 -> 0.706 (1.63 bits > 1.5)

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

- F6: flip_report ['n2'] — 0.436 → 0.352 (0.51 bits; the review so far 0.51)
- F2: shift_weight ['n15', 'n0'] — 0.352 → 0.358 (0.04 bits; the review so far 0.47)
- F5: shift_report ['n1'] — 0.358 → 0.360 (0.01 bits; the review so far 0.46)
- F3: swap_weights ['n2', 'n1', 'n3'] — 0.360 → 0.367 (0.05 bits; the review so far 0.41)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['n12'] — legal proposal

# Round 2

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 0

## Findings (10 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [n11->n0] {confirmed 2 of 2} — flip_sign: persisting
- **F2** (major, relative_strength) [n15->n0] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, relative_strength) [n1->n2, n3->n2] {confirmed 2 of 2} — record: record — swap_weights refused: round 1 already swapped these two links; a second swap would undo that
- **F4** (major, non_parent_mechanism) [n4->n1] {confirmed 2 of 2} — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F5** (major, relative_strength) [n1] {confirmed 2 of 2} — shift_report: carry_over — unit failed: UnitFailed: the report of n1 reads at 3.682x, not its number 9.4441x: its number must move to the step it reads at
- **F6** (critical, report_direction) [n2] {confirmed 2 of 2} — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F7** (major, claim_meaning) [n6] {confirmed 2 of 2} — rewrite_claim: persisting
- **F8** (major, gate_alone) [n12] {confirmed 2 of 2} — delete_gate: proposal — legal proposal
- **F8** (major, gate_alone) [n12] {confirmed 2 of 2} — regen_gate_text: persisting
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

- F1: flip_sign ['n11', 'n0'] — 0.367 → 0.607 (1.42 bits; the review so far 1.00)
- F2: shift_weight ['n15', 'n0'] — 0.607 → 0.597 (0.06 bits; the review so far 0.94)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['n12'] — legal proposal
