# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 1 · edits committed: 11

## Rounds

Stopped: the round cap (2)

Shipped: round 2's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 8 | ready | 0 (0) | 0 | 0 | 0.02 | 189 | $0.00 |
| 2 | 9 | 0 | 9 | 3 | ready | 0 (0) | 0 | 1 | 0.05 | 164 | $0.00 |

Plan entries replaced by the review: K

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- A1->A2: edge_gate (magnitude): judge landed 2 bands from gold (moderate vs powerful); judge landed 2 bands from gold (moderate vs powerful); CONFIRMED (2 of 2 judgments)

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 9 critical/major and 0 minor finding(s)

- **F1** (critical, sign) [A0->A1] — record: record — flip_sign refused: round 1 already flipped it; a second flip would undo that
- **F6** (critical, report_direction) [A1] — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F2** (major, relative_strength) [A1->A2] — shift_weight: persisting
- **F3** (major, relative_strength) [B2->C2, C1->C2] — record: record — swap_weights refused: round 1 already swapped these two links; a second swap would undo that
- **F4** (major, non_parent_mechanism) [C3->C2] — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F5** (major, relative_strength) [A0] — shift_report: carry_over — unit failed: UnitFailed: the report of A0 reads at 4.25x, not its number 11.0099x: its number must move to the step it reads at
- **F8** (major, gate_alone) [G1] — delete_gate: proposal — legal proposal
- **F8** (major, gate_alone) [G1] — regen_gate_text: persisting
- **F9** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F8: delete_gate ['G1'] — legal proposal

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
