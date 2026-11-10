# Review summary: the findings still standing

Verdict (the last cold review): **ready** · issues: 0 · edits committed: 10

## Rounds

Stopped: the round cap (2)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 1 | 8 | 7 | ready | 0 (0) | 0 | 0 | 0.22 | 182 | $0.00 |
| 2 | 8 | 1 | 8 | 3 | ready | 0 (0) | 0 | 0 | 0.34 | 168 | $0.00 |

Plan entries replaced by the review: n5

## The last cold review of the reviewed graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- none

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 5 critical/major and 1 minor finding(s)

- **F1** (critical, sign) [n3->n0] — record: record — flip_sign refused: round 1 already flipped it; a second flip would undo that
- **F6** (critical, report_direction) [n2] — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F3** (major, relative_strength) [n13->n12, n14->n12] — record: record — swap_weights refused: round 1 already swapped these two links; a second swap would undo that
- **F5** (major, relative_strength) [n1] — shift_report: carry_over — unit failed: UnitFailed: the report of n1 reads at 1.826x, not its number 3.8587x: its number must move to the step it reads at
- **F8** (major, gate_alone) [n6] — delete_gate: proposal — illegal proposal: the gate's cluster has other claims

Minor (1):

- **F9** (minor, prose) [] — record: record

## Structure proposals (never carried out)

- F8: delete_gate ['n6'] — illegal proposal: the gate's cluster has other claims

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
