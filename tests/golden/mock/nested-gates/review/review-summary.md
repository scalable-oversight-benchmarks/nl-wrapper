# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 0 · edits committed: 6

## Rounds

Stopped: the round cap (2)

Shipped: round 1's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 6 | ready | 0 (0) | 0 | 0 | 0.43 | 180 | $0.00 |
| 2 | 9 | 0 | 9 | 3 | ready | 0 (0) | 0 | 1 | 0.67 | 170 | $0.00 |

Plan entries replaced by the review: n4

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- none

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 11 critical/major and 0 minor finding(s)

- **F1** (critical, sign) [n1->n0] — flip_sign: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.837 (2.05 bits > 1.5)
- **F6** (critical, report_direction) [n2] — flip_report: persisting
- **F1** (critical, sign) [n1->n0] — regen_relation: persisting — after flip_sign failed: unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.837 (2.05 bits > 1.5)
- **F2** (major, relative_strength) [n9->n0] — shift_weight: persisting
- **F3** (major, relative_strength) [n0->n16, n15->n16] — swap_weights: carry_over — unit failed: UnitFailed: the review so far moves the hypothesis's full-reveal credence 0.554 -> 0.296 (1.56 bits > 1.5)
- **F4** (major, non_parent_mechanism) [n2->n1] — regen_relation: persisting
- **F5** (major, relative_strength) [n1] — shift_report: persisting
- **F7** (major, claim_meaning) [n4] — rewrite_claim: persisting
- **F8** (major, gate_alone) [n3] — delete_gate: proposal — illegal proposal: the gate's cluster has other claims
- **F8** (major, gate_alone) [n3] — regen_gate_text: persisting
- **F9** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F8: delete_gate ['n3'] — illegal proposal: the gate's cluster has other claims

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
