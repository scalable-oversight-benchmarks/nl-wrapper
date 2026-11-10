# Whole-graph review: 2 round(s)

Stopped: the round cap (2)

Shipped: round 1's case

| round | critical/major findings | minor findings | confirmed | committed | cold review verdict | critical/major left (confirmed) | minor left | issues | bits moved (total) | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7 | 0 | 7 | 5 | ready | 0 (0) | 0 | 7 | 0.78 | 41 | $0.00 |
| 2 | 7 | 0 | 7 | 2 | ready | 0 (0) | 0 | 7 | 0.69 | 26 | $0.00 |

# Round 1

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 7

## Findings (8 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [v0->v5] {confirmed 2 of 2} — flip_sign: persisting
- **F2** (major, relative_strength) [v3->v5] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, non_parent_mechanism) [v5->v6] {confirmed 2 of 2} — regen_relation: persisting
- **F4** (major, relative_strength) [v0] {confirmed 2 of 2} — shift_report: persisting
- **F5** (critical, report_direction) [v1] {confirmed 2 of 2} — flip_report: persisting
- **F6** (major, gate_alone) [v4] {confirmed 2 of 2} — delete_gate: proposal — legal proposal
- **F6** (major, gate_alone) [v4] {confirmed 2 of 2} — regen_gate_text: persisting
- **F7** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record

## Regressions (edited items, newly flagged)

- none

## Spill-over (untouched items, newly flagged)

- none

## Persisting

- v0->v5: restatement_gate (restatement): source is the target (or its negation/verdict) in different words; edge_gate (direction): judge read the odds moving up (1.2x), gold moves them down; judge read the odds moving down (0.9x), gold moves them up; CONFIRMED (2 of 2 judgments)
- v3->v5: restatement_gate (restatement): source is the target (or its negation/verdict) in different words
- v5->v6: restatement_gate (restatement): source is the target (or its negation/verdict) in different words; edge_gate (magnitude): judge landed 3 bands from gold (faint vs substantial); judge landed 3 bands from gold (faint vs substantial); CONFIRMED (2 of 2 judgments)
- v1->v3: restatement_gate (rewording): the part rewords the whole at the same level of description — a part should read as one concrete step, not a paraphrase
- v2->v3: restatement_gate (rewording): the part rewords the whole at the same level of description — a part should read as one concrete step, not a paraphrase

## Band words left by design after a number fit

- none

## The cold review after the edits (0 critical/major and 0 minor finding(s))

- none

## Model edits carried out (the hypothesis at full reveal)

- F5: flip_report ['v1'] — 0.545 → 0.462 (0.48 bits; the review so far 0.48)
- F1, F6: flip_sign ['v0', 'v5'], regen_gate_text ['v4', 'v5'] — 0.462 → 0.414 (0.28 bits; the review so far 0.76)
- F2: shift_weight ['v3', 'v5'] — 0.414 → 0.428 (0.09 bits; the review so far 0.68)
- F4: shift_report ['v0'] — 0.428 → 0.411 (0.10 bits; the review so far 0.78)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F6: delete_gate ['v4'] — legal proposal

# Round 2

# Whole-graph review

Review verdict: **not_ready** · the cold review's after the edits: **ready** · issues: 7

## Findings (8 critical/major and 0 minor finding(s))

- **F1** (critical, sign) [v0->v5] {confirmed 2 of 2} — record: record — flip_sign refused: round 1 already flipped it; a second flip would undo that
- **F2** (major, relative_strength) [v3->v5] {confirmed 2 of 2} — shift_weight: persisting
- **F3** (major, non_parent_mechanism) [v5->v6] {confirmed 2 of 2} — record: record — regen_relation refused: round 1 rewrote it for the same problem and the problem was judged still there after the edit: the text is not the fault (edit a claim instead, or record it)
- **F4** (major, relative_strength) [v0] {confirmed 2 of 2} — shift_report: carry_over — unit failed: UnitFailed: the report of v0 reads at 3.0x, not its number 7.0286x: its number must move to the step it reads at
- **F5** (critical, report_direction) [v1] {confirmed 2 of 2} — record: record — flip_report refused: round 1 already flipped it; a second flip would undo that
- **F6** (major, gate_alone) [v4] {confirmed 2 of 2} — delete_gate: proposal — legal proposal
- **F6** (major, gate_alone) [v4] {confirmed 2 of 2} — regen_gate_text: persisting
- **F7** (major, prose) [] {confirmed 2 of 2, minor → major} — record: record

## Regressions (edited items, newly flagged)

- none

## Spill-over (untouched items, newly flagged)

- none

## Persisting

- v0->v5: restatement_gate (restatement): source is the target (or its negation/verdict) in different words; edge_gate (direction): judge read the odds moving up (1.2x), gold moves them down; judge read the odds moving down (0.9x), gold moves them up; CONFIRMED (2 of 2 judgments)
- v3->v5: restatement_gate (restatement): source is the target (or its negation/verdict) in different words
- v5->v6: restatement_gate (restatement): source is the target (or its negation/verdict) in different words; edge_gate (magnitude): judge landed 3 bands from gold (faint vs substantial); judge landed 3 bands from gold (faint vs substantial); CONFIRMED (2 of 2 judgments)
- v1->v3: restatement_gate (rewording): the part rewords the whole at the same level of description — a part should read as one concrete step, not a paraphrase
- v2->v3: restatement_gate (rewording): the part rewords the whole at the same level of description — a part should read as one concrete step, not a paraphrase

## Band words left by design after a number fit

- none

## The cold review after the edits (0 critical/major and 0 minor finding(s))

- none

## Model edits carried out (the hypothesis at full reveal)

- F2: shift_weight ['v3', 'v5'] — 0.411 → 0.426 (0.09 bits; the review so far 0.69)

## Advisory categories (recorded, never edited)

- era: 0 in the review, 0 in the cold review after the edits
- insinuation: 0 in the review, 0 in the cold review after the edits

## Structure proposals

- F6: delete_gate ['v4'] — legal proposal
