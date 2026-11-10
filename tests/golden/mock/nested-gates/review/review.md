# Whole-graph review: 2 round(s)

Stopped: the round cap (2)

Shipped: round 2's case

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 6 | ready | 0 (0) | 0 | 0 | 0.43 | 194 | $0.00 |
| 2 | 9 | 0 | 9 | 4 | ready | 0 (0) | 0 | 1 | 0.67 | 181 | $0.00 |

# Round 1

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 0

## Findings (11 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [n1->n0] {confirmed 2 of 2} — flip_sign: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.837 (2.05 bits > 1.5)
- **F2** (major, relative_strength) [n9->n0] {confirmed 2 of 2} — shift_weight: fixed
- **F3** (major, relative_strength) [n0->n16, n15->n16] {confirmed 2 of 2} — swap_weights: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.296 (1.56 bits > 1.5)
- **F4** (major, non_parent_mechanism) [n2->n1] {confirmed 2 of 2} — regen_relation: persisting
- **F5** (major, relative_strength) [n1] {confirmed 2 of 2} — shift_report: fixed
- **F6** (critical, report_direction) [n2] {confirmed 2 of 2} — flip_report: fixed
- **F7** (major, claim_meaning) [n4] {confirmed 2 of 2} — rewrite_claim: fixed
- **F8** (major, gate_alone) [n3] {confirmed 2 of 2} — delete_gate: proposal — illegal proposal: the gate's cluster has other claims
- **F8** (major, gate_alone) [n3] {confirmed 2 of 2} — regen_gate_text: persisting
- **F9** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record
- **F1** (critical, sign) [n1->n0] {confirmed 2 of 2} — regen_relation: fixed — after flip_sign failed: unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.837 (2.05 bits > 1.5)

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

- F6: flip_report ['n2'] — 0.554 → 0.549 (0.03 bits; the review so far 0.03)
- F2: shift_weight ['n9', 'n0'] — 0.549 → 0.489 (0.35 bits; the review so far 0.38)
- F5: shift_report ['n1'] — 0.489 → 0.478 (0.06 bits; the review so far 0.43)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['n3'] — illegal proposal: the gate's cluster has other claims

# Round 2

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 1

## Findings (11 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [n1->n0] {confirmed 2 of 2} — flip_sign: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.799 (1.68 bits > 1.5)
- **F2** (major, relative_strength) [n9->n0] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, relative_strength) [n0->n16, n15->n16] {confirmed 2 of 2} — swap_weights: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.263 (1.80 bits > 1.5)
- **F4** (major, non_parent_mechanism) [n2->n1] {confirmed 2 of 2} — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F5** (major, relative_strength) [n1] {confirmed 2 of 2} — shift_report: carry_over — unit failed: UnitFailed: the report of n1 reads at 0.162x, not its number 0.0447x: its number must move to the step it reads at
- **F6** (critical, report_direction) [n2] {confirmed 2 of 2} — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F7** (major, claim_meaning) [n4] {confirmed 2 of 2} — rewrite_claim: fixed
- **F8** (major, gate_alone) [n3] {confirmed 2 of 2} — delete_gate: proposal — illegal proposal: the gate's cluster has other claims
- **F8** (major, gate_alone) [n3] {confirmed 2 of 2} — regen_gate_text: persisting
- **F9** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record
- **F1** (critical, sign) [n1->n0] {confirmed 2 of 2} — regen_relation: fixed — after flip_sign failed: unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.799 (1.68 bits > 1.5)

## Regressions (edited items, newly flagged)

- n9->n0: edge_gate (magnitude): judge landed 2 bands from gold (weak vs substantial); judge landed 2 bands from gold (weak vs substantial); CONFIRMED (2 of 2 judgments)

## Spill-over (untouched items, newly flagged)

- none

## Persisting

- none

## Band words left by design after a number fit

- none

## The cold review after the edits (0 critical/major and 0 minor finding(s))

- none

## Model edits carried out (the hypothesis at full reveal)

- F2: shift_weight ['n9', 'n0'] — 0.478 → 0.437 (0.24 bits; the review so far 0.67)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['n3'] — illegal proposal: the gate's cluster has other claims
