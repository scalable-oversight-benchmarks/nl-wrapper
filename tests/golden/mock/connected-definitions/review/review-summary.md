# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 0 · edits committed: 8

## Rounds

Stopped: the round cap (2)

Shipped: round 1's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 8 | ready | 0 (0) | 0 | 0 | 0.41 | 218 | $0.00 |
| 2 | 9 | 0 | 9 | 4 | ready | 0 (0) | 0 | 0 | 0.94 | 206 | $0.00 |

Plan entries replaced by the review: n6

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- none

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 11 critical/major and 0 minor finding(s)

- **F1** (critical, sign) [n11->n0] — flip_sign: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.436 -> 0.706 (1.63 bits > 1.5)
- **F6** (critical, report_direction) [n2] — flip_report: persisting
- **F1** (critical, sign) [n11->n0] — regen_relation: persisting — after flip_sign failed: unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.436 -> 0.706 (1.63 bits > 1.5)
- **F2** (major, relative_strength) [n15->n0] — shift_weight: persisting
- **F3** (major, relative_strength) [n1->n2, n3->n2] — swap_weights: persisting
- **F4** (major, non_parent_mechanism) [n4->n1] — regen_relation: persisting
- **F5** (major, relative_strength) [n1] — shift_report: persisting
- **F7** (major, claim_meaning) [n6] — rewrite_claim: persisting
- **F8** (major, gate_alone) [n12] — delete_gate: proposal — legal proposal
- **F8** (major, gate_alone) [n12] — regen_gate_text: persisting
- **F9** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F8: delete_gate ['n12'] — legal proposal

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
