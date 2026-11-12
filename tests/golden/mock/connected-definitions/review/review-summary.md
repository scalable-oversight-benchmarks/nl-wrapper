# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 0 · edits committed: 13

## Rounds

Stopped: the round cap (2)

Shipped: round 2's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 8 | ready | 0 (0) | 0 | 0 | 0.41 | 237 | $0.00 |
| 2 | 9 | 0 | 9 | 5 | ready | 0 (0) | 0 | 0 | 0.94 | 221 | $0.00 |

Plan entries replaced by the review: n6

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- none

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 6 critical/major and 0 minor finding(s)

- **F6** (critical, report_direction) [n2] — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F3** (major, relative_strength) [n1->n2, n3->n2] — record: record — swap_weights refused: round 1 already swapped these two links; a second swap would undo that
- **F5** (major, relative_strength) [n1] — shift_report: carry_over — unit failed: UnitFailed: the report of n1 reads at 3.682x, not its number 9.4441x: its number must move to the step it reads at
- **F8** (major, gate_alone) [n12] — delete_gate: proposal — legal proposal
- **F8** (major, gate_alone) [n12] — regen_gate_text: persisting
- **F9** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F8: delete_gate ['n12'] — legal proposal

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
