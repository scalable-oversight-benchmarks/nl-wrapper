# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 1 · edits committed: 10

## Rounds

Stopped: the round cap (2)

Shipped: round 2's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 6 | ready | 0 (0) | 0 | 0 | 0.43 | 194 | $0.00 |
| 2 | 9 | 0 | 9 | 4 | ready | 0 (0) | 0 | 1 | 0.67 | 181 | $0.00 |

Plan entries replaced by the review: n4

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- n9->n0: edge_gate (magnitude): judge landed 2 bands from gold (weak vs substantial); judge landed 2 bands from gold (weak vs substantial); CONFIRMED (2 of 2 judgments)

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 9 critical/major and 0 minor finding(s)

- **F1** (critical, sign) [n1->n0] — flip_sign: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.799 (1.68 bits > 1.5)
- **F6** (critical, report_direction) [n2] — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F2** (major, relative_strength) [n9->n0] — shift_weight: persisting
- **F3** (major, relative_strength) [n0->n16, n15->n16] — swap_weights: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.263 (1.80 bits > 1.5)
- **F4** (major, non_parent_mechanism) [n2->n1] — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F5** (major, relative_strength) [n1] — shift_report: carry_over — unit failed: UnitFailed: the report of n1 reads at 0.162x, not its number 0.0447x: its number must move to the step it reads at
- **F8** (major, gate_alone) [n3] — delete_gate: proposal — illegal proposal: the gate's cluster has other claims
- **F8** (major, gate_alone) [n3] — regen_gate_text: persisting
- **F9** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F8: delete_gate ['n3'] — illegal proposal: the gate's cluster has other claims

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
