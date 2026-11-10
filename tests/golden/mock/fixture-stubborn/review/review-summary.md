# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 7 · edits committed: 7

## Rounds

Stopped: the round cap (2)

Shipped: round 2's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7 | 0 | 7 | 5 | ready | 0 (0) | 0 | 7 | 0.78 | 53 | $0.00 |
| 2 | 7 | 0 | 7 | 2 | ready | 0 (0) | 0 | 7 | 0.69 | 30 | $0.00 |

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- v0->v5: restatement_gate (restatement): source is the target (or its negation/verdict) in different words; edge_gate (direction): judge read the odds moving up (1.2x), gold moves them down; judge read the odds moving down (0.9x), gold moves them up; CONFIRMED (2 of 2 judgments)
- v3->v5: restatement_gate (restatement): source is the target (or its negation/verdict) in different words
- v5->v6: restatement_gate (restatement): source is the target (or its negation/verdict) in different words; edge_gate (magnitude): judge landed 3 bands from gold (faint vs substantial); judge landed 3 bands from gold (faint vs substantial); CONFIRMED (2 of 2 judgments)
- v1->v3: restatement_gate (rewording): the part rewords the whole at the same level of description — a part should read as one concrete step, not a paraphrase
- v2->v3: restatement_gate (rewording): the part rewords the whole at the same level of description — a part should read as one concrete step, not a paraphrase

## Pipeline checks newly flagging items the review edited

- none

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 7 critical/major and 0 minor finding(s)

- **F1** (critical, sign) [v0->v5] — record: record — flip_sign refused: round 1 already flipped it; a second flip would undo that
- **F5** (critical, report_direction) [v1] — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F3** (major, non_parent_mechanism) [v5->v6] — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F4** (major, relative_strength) [v0] — shift_report: carry_over — unit failed: UnitFailed: the report of v0 reads at 3.0x, not its number 7.0286x: its number must move to the step it reads at
- **F6** (major, gate_alone) [v4] — delete_gate: proposal — legal proposal
- **F6** (major, gate_alone) [v4] — regen_gate_text: persisting
- **F7** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F6: delete_gate ['v4'] — legal proposal

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
