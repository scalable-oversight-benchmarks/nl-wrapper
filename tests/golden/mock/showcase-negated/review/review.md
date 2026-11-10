# Whole-graph review: 2 round(s)

Stopped: the round cap (2)

Shipped: round 1's case

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 8 | ready | 0 (0) | 0 | 0 | 0.02 | 173 | $0.00 |
| 2 | 9 | 0 | 9 | 3 | ready | 0 (0) | 0 | 1 | 0.05 | 158 | $0.00 |

# Round 1

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 0

## Findings (10 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [A0->A1] {confirmed 2 of 2} — flip_sign: persisting
- **F2** (major, relative_strength) [A1->A2] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, relative_strength) [B2->C2, C1->C2] {confirmed 2 of 2} — swap_weights: persisting
- **F4** (major, non_parent_mechanism) [C3->C2] {confirmed 2 of 2} — regen_relation: persisting
- **F5** (major, relative_strength) [A0] {confirmed 2 of 2} — shift_report: persisting
- **F6** (critical, report_direction) [A1] {confirmed 2 of 2} — flip_report: persisting
- **F7** (major, claim_meaning) [K] {confirmed 2 of 2} — rewrite_claim: persisting
- **F8** (major, gate_alone) [G1] {confirmed 2 of 2} — delete_gate: proposal — legal proposal
- **F8** (major, gate_alone) [G1] {confirmed 2 of 2} — regen_gate_text: persisting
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

- F1: flip_sign ['A0', 'A1'] — 0.780 → 0.777 (0.03 bits; the review so far 0.03)
- F6: flip_report ['A1'] — 0.777 → 0.768 (0.07 bits; the review so far 0.10)
- F2: shift_weight ['A1', 'A2'] — 0.768 → 0.764 (0.04 bits; the review so far 0.13)
- F5: shift_report ['A0'] — 0.764 → 0.764 (0.00 bits; the review so far 0.14)
- F3: swap_weights ['C2', 'B2', 'C1'] — 0.764 → 0.778 (0.12 bits; the review so far 0.02)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['G1'] — legal proposal

# Round 2

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 1

## Findings (10 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [A0->A1] {confirmed 2 of 2} — record: record — flip_sign refused: round 1 already flipped it; a second flip would undo that
- **F2** (major, relative_strength) [A1->A2] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, relative_strength) [B2->C2, C1->C2] {confirmed 2 of 2} — record: record — swap_weights refused: round 1 already swapped these two links; a second swap would undo that
- **F4** (major, non_parent_mechanism) [C3->C2] {confirmed 2 of 2} — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F5** (major, relative_strength) [A0] {confirmed 2 of 2} — shift_report: carry_over — unit failed: UnitFailed: the report of A0 reads at 4.25x, not its number 11.0099x: its number must move to the step it reads at
- **F6** (critical, report_direction) [A1] {confirmed 2 of 2} — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F7** (major, claim_meaning) [K] {confirmed 2 of 2} — rewrite_claim: persisting
- **F8** (major, gate_alone) [G1] {confirmed 2 of 2} — delete_gate: proposal — legal proposal
- **F8** (major, gate_alone) [G1] {confirmed 2 of 2} — regen_gate_text: persisting
- **F9** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record

## Regressions (edited items, newly flagged)

- A1->A2: edge_gate (magnitude): judge landed 2 bands from gold (moderate vs powerful); judge landed 2 bands from gold (moderate vs powerful); CONFIRMED (2 of 2 judgments)

## Spill-over (untouched items, newly flagged)

- none

## Persisting

- none

## Band words left by design after a number fit

- none

## The cold review after the edits (0 critical/major and 0 minor finding(s))

- none

## Model edits carried out (the hypothesis at full reveal)

- F2: shift_weight ['A1', 'A2'] — 0.778 → 0.775 (0.03 bits; the review so far 0.05)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F8: delete_gate ['G1'] — legal proposal
