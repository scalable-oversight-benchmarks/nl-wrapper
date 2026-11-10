# Review summary: the findings still standing

Verdict (the shipped round's cold review): **ready** · issues: 0 · edits committed: 7

## Rounds

Stopped: the round cap (2)

Shipped: round 1's case (the least left open by the ledger)

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9 | 0 | 9 | 7 | ready | 0 (0) | 0 | 0 | 0.22 | 184 | $0.00 |
| 2 | 9 | 0 | 9 | 2 | ready | 0 (0) | 0 | 0 | 0.34 | 167 | $0.00 |

Plan entries replaced by the review: n5

## The cold review of the shipped graph (rubric Part A, no pipeline findings): 0 critical/major and 0 minor finding(s)

- none

## Pipeline checks still flagging (flagged before the review too)

- none

## Pipeline checks newly flagging items the review edited

- none

## Pipeline checks newly flagging items the review left alone

- none

## Findings of the last round not fixed: 10 critical/major and 0 minor finding(s)

- **F1** (critical, sign) [n3->n0] — flip_sign: persisting
- **F6** (critical, report_direction) [n2] — flip_report: persisting
- **F2** (major, relative_strength) [n4->n0] — shift_weight: persisting
- **F3** (major, relative_strength) [n13->n12, n14->n12] — swap_weights: persisting
- **F4** (major, non_parent_mechanism) [n2->n1] — regen_relation: persisting
- **F5** (major, relative_strength) [n1] — shift_report: persisting
- **F7** (major, claim_meaning) [n5] — rewrite_claim: persisting
- **F8** (major, gate_alone) [n6] — delete_gate: proposal — illegal proposal: the gate's cluster has other claims
- **F8** (major, gate_alone) [n6] — regen_gate_text: persisting
- **F9** (major, prose) [] — record: record

## Structure proposals (never carried out)

- F8: delete_gate ['n6'] — illegal proposal: the gate's cluster has other claims

## Advisory categories (recorded, never edited)

- era: 0 in the last review, 0 in the last cold review
- insinuation: 0 in the last review, 0 in the last cold review
