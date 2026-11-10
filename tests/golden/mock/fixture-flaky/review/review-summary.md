# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 0 · edits committed: 8

## Rounds

Stopped: the round cap (2)

Shipped: round 2's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7 | 0 | 7 | 5 | ready | 0 (0) | 0 | 0 | 0.78 | 52 | $0.00 |
| 2 | 7 | 0 | 7 | 3 | ready | 0 (0) | 0 | 0 | 0.69 | 35 | $0.00 |

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- none

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 6 critical/major and 0 minor finding(s)

- **F1** (critical, sign) [v0->v5] — record: record — flip_sign refused: round 1 already flipped it; a second flip would undo that
- **F5** (critical, report_direction) [v1] — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F4** (major, relative_strength) [v0] — shift_report: carry_over — unit failed: UnitFailed: the report of v0 reads at 3.0x, not its number 7.0286x: its number must move to the step it reads at
- **F6** (major, gate_alone) [v4] — delete_gate: proposal — legal proposal
- **F6** (major, gate_alone) [v4] — regen_gate_text: persisting
- **F7** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F6: delete_gate ['v4'] — legal proposal

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
