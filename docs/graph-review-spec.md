# Whole-graph review — design spec (draft 11, 2026-10-26)

Status: BUILT 2026-10-23 (`nl_wrapper/review.py`; harness
`examples/review_nl_wrapper.py`), mock-tested; validation (§12) pending, so
`--review` is off by default. The first report-only replay met the editing
bar (§16). Not built: the viewer's review panel (on hold). Every rule is a user ruling unless it is
marked **[my call]** or **[proposal]**. Open points are in §13. The rubric
the reviewers read is a SEPARATE document,
[`docs/graph-review-rubric.md`](graph-review-rubric.md) (§4.3).

## 1. What it is

A stage that runs AFTER the existing decoration pipeline has finished.

1. One model reads the whole decorated graph against a rubric of holistic
   heuristics about the story, together with the pipeline's own reports.
2. It compiles findings and picks one edit per finding from a fixed
   catalogue.
3. Code stages the edits, writes the few texts they need, and commits each
   edit only if everything it needs succeeded.
4. Then, in parallel and independently:
   - every pipeline check runs over the whole new graph;
   - a fresh review reads the new graph with only the rubric.

**Two principles for every edit (user):**
- **Internal consistency.** The synthetic world must not contradict itself.
  Real-world knowledge is not the standard, as long as each claim and its
  links describe the situation well enough to follow.
- **Numbers first.** Fit the numbers to the text. Text changes only when no
  number edit resolves the finding.

The pipeline's focused checks are not rebuilt here.

## 2. Scope of v1

**In:**
- one review → one set of edits → the sweep ∥ the final review;
- number edits;
- edge-text rewrites;
- restricted claim-side edits.

**Proposed only** (recorded with the findings each would resolve, never
executed): ALL structure edits — `add_edge`, `delete_edge`, `delete_node`,
`delete_part`, `delete_gate`. The user, 2026-10-23: first see how much text
rewrites and number edits can fix, then work out where an addition or
deletion fixes many things that would otherwise need many edits.

**Out:**
- local repair;
- a second round (planned; a finding that failed carries over to it);
- `add_node`, `set_gate_effect`, `set_operator`, `shift_credence`;
- era edits;
- editing the setting;
- seed flags.

**Size cap:** 50 claims; reports do not count.

**How it runs:** model calls through the pipeline's own client, like every
other nl-wrapper stage. It needs no interactive Claude session. The same
code runs on the API (`LLMClient`) or through the harness on the Max
subscription (`ClaudeCodeClient`), whichever the run uses. New call kinds,
all under the routable task `review` (`--models '{"review": …}'`):
- `review` — steps 1 and 7b; a long call at HIGH effort (user,
  2026-10-26), harness ceiling 600 s;
- `review_permission` — step 3 (default effort);
- `review_edit` — the minimal text edits: a flip's direction words, a
  report's effect clause written alone (default effort).

As built, the definition sanity check (§6.6) is the pipeline's own
definition check (`qc_definition`) run on the one whole, and the A4
re-checks are its credence and observation checks run on the one claim;
the writers and the sweep reuse the pipeline's existing kinds.

**Position:**
- **In the pipeline:** `pipeline.run(..., review=True)` / CLI `--review` /
  the harness driver flag. Off until validated (§12).
- **Standalone:** `python -m nl_wrapper.review <run folder>
  [--report-only]`.
- **Code:** `nl_wrapper/review.py`, plus one adapter function per action in
  `causal_graph.py` (§10).

## 3. A run, end to end

```
pipeline ─► R0 set-up ─► 1 review ─► 2 pre-screen ─► 3 permission check ─► 4 stage
   ─► 5 write needed texts ─► 6 commit ─┬─► 7a sweep (every check, whole graph) ─┬─► 8 report + write
                                        └─► 7b final review (graph + rubric)   ─┘
```

| Step | Calls | What happens |
|---|---|---|
| **R0 Set-up** | 0 | Save the pre-review document (for diffing only). Apply the size cap. Snapshot the CPDs. Re-run the zero-call screens on the final text. Build the findings list: every residual AND advisory, numbered P1…Pn (§4.2). |
| **1 Review** | 1 | Input: the graph JSON, the findings list, the legality index, the rubric with its editing part (§4). Output: a verdict, a stance on every P, findings with ONE action and an optional fallback (§5). |
| **2 Pre-screen** | 0 | A catch-all legality check; merges same-item edits; refuses contradictions; applies the limits by priority (§7). Structure edits are recorded as proposals. |
| **3 Permission check** | ~1–3 per edit | A second opinion per edit (§7.3). A refused edit is recorded. |
| **4 Stage** | 0 | Apply the edits on a working copy, each with its `shift_baseline` (R2). Validate in pf. Recompute the templates and numeric texts. |
| **5 Write needed texts** | ~10–25 | Direction fixes for flips, edge-text rewrites, restricted rewrites and their cascades (§6.4, §6.6), all against the staged numbers. |
| **6 Commit** | 0 | A unit (an edit, or a merged group) is committed only if it validated AND every text it needs was written. A failed unit is not committed, is logged in full, and is marked to carry over to the next round (§7.4). |
| **7a Sweep** | ~150 | Every pipeline check, once, over the whole new graph. No repairs. |
| **7b Final review** | 1 | The new graph and the rubric, NOTHING else: no findings, no history, no sweep output (user, 2026-10-23). Parallel to 7a. |
| **8 Report + write** | 0 | The final report (§8); the document with `metadata.review`; the pre-review copy; `review.json`, `review.md`, `qc_report.json`; the viewer. |

## 4. What the reviewer is given

### 4.1 Inputs to step 1

1. The decorated graph JSON, whole: names, descriptions,
   `metadata.decorations`, CPDs, cluster tags, implicit priors,
   `metadata.unresolved`.
2. The findings list (§4.2).
3. A legality index (computed): per item, which actions are legal, plus each
   claim's parents and children.
4. The rubric (§4.3): Part A (what to judge) and Part B (the editing
   actions, used in step 1 only).

The reviewer is told WHAT the pipeline found, never HOW its checks work.

The final review (7b) gets only the graph JSON (with `metadata.review`,
`metadata.review_edited` and every `review:` line stripped) and Part A of
the rubric.

### 4.2 The findings list (step 1 only)

Each pipeline residual and advisory is one entry: the items; the pipeline's
own note; confirmed or advisory. The reviewer endorses or dismisses each,
with a reason. These are recorded only:
- strand-level cluster findings (gate strand × host branch, strand ×
  strand);
- era findings.

### 4.3 The rubric

A separate document, `docs/graph-review-rubric.md` (user, 2026-10-23: kept
independent of `docs/decorated-graph-review-brief.md`, so the two can be
compared). It is built on internal consistency and numbers first. It covers:
- the severity scale;
- the sign test;
- reading strength;
- the independence the model assumes;
- underdescribed claims and links;
- object identity;
- definitions;
- gates;
- reports;
- claims;
- the case as a whole;
- what is by design.

Part B, for step 1 only, carries the action catalogue in plain words and
the output format.

## 5. Reviewer output

```
verdict: "ready" | "not_ready"
case_map_notes: str
findings_list: [ {ref: "P3", stance: endorse|dismiss, reason} ]   # step 1 only
findings: [ {
    id: "F07", severity: critical | major | minor,
    category: sign | report_direction | contradiction | object_clash |
              definition | relative_strength | hidden_link | report_scope |
              gate_alone | gate_mechanism | non_parent_mechanism |
              underdescribed | shared_detail | claim_meaning | prose | other,
    items: [ids / "x->y"], quote: str, why_it_misleads: str,
    action:   {type, args, rationale},           # step 1 only
    fallback: {type, args, rationale} | null     # ONLY if `action` is refused
} ]
```

`action` and `fallback` are alternatives, never a sequence.

**Severity** (user, 2026-10-23; written out in the rubric):

| Severity | Meaning |
|---|---|
| **critical** | The judge would move the wrong way, or the world contradicts itself: a link or report whose text (read with its claims) runs against its number; two claims that contradict; TWO REPORTS ON ONE OBJECT THAT CLASH; a definition its parts cannot settle; a missing text. |
| **major** | Strength badly misread (two bands or more, or a cause order inverted), or a connection the model lacks: a hidden link, a report bearing beyond its claim, a gate acting alone, an effect branch read as direct evidence, a mechanism through a claim that is not its cause, an UNDERDESCRIBED claim or link (it works only if an unstated fact holds). |
| **minor** | Clarity or prose that does not change what a careful judge would conclude. |

## 6. Legal actions

**Order of preference:**
1. number edits;
2. edge-text rewrites;
3. restricted claim-side edits.

Structure edits are proposals only in v1.

### 6.0 Notation and the three rules

**Notation.**
- A causal link x → y has weight `w` (bits); x has implicit prior `q` (0.5
  for claims, 0 for gate sources).
- up = 2^((1−q)·w); down = 2^(−q·w).
- y's starting credence is c_y = σ₂(logit₂ b_y + Σ q_i·w_i), which depends
  only on y's own CPD.
- A link's band is the scale band of its stronger half.
- A report's strength is LR+ = P(report | true) / P(report | false).

**R1 — Text after a number edit (user, 2026-10-23).**
- The template and numeric texts are recomputed with the new number and its
  band.
- The written (fuzzy) text is LEFT UNCHANGED, band words included. Changing
  a band word could push the text's strength further, which would need
  another number shift: a loop.
- Flips are the only exception: their direction words are rewritten
  (minimally), because they were taken from the old sign.
- Consequence: the sweep's zero-call band-word screen will flag every
  number-edited text whose band word differs from its new band. The final
  report lists these under their own heading, "band word left by design
  after a number fit", and does not count them as issues **[my call]**.

**R2 — Starting credences stay put.** Every edit to y's incoming weights is
paired with `shift_baseline(y)`:

  logit₂ b′ = logit₂ b + Σ q·(w_old − w_new)

Edits on one CPD compose. Report edits need none, because a claim's
starting credence is computed with its own report un-observed.

**R3 — The hypothesis and other fixed things (user, 2026-10-23).**
- On links touching the hypothesis, the number edits are ALLOWED:
  `shift_weight`, `swap_weights` and `flip_sign`, with their
  `shift_baseline`. (The hypothesis has no report.)
- Edge-text rewrites on those links are allowed on the same terms as any
  other, and they come FIRST among edge-text rewrites, because these texts
  need to be good.
- Never at the hypothesis: rewriting its starting-credence text or its
  statement.
- Always fixed:
  - a gate source's own weight (stays 0);
  - a report's link to its claim;
  - no weight goes to 0;
  - REPORTS ARE NEVER DELETED (they leave only with their claim, in a
    proposal).

**Setting a number.** The reviewer names a TARGET BAND, at most 2 bands from
the current one. The executor sets the number NEAR THAT BAND'S MEDIAN, with
noise (user, 2026-10-23). The medians are the measured readings of each
band's word: 1.25, 1.5, 3, 4, 6.3, 10, 25. The noise:
- the number is drawn in log space, uniformly within ±1/2 of the distance
  from the median to the nearer band edge, so it can never leave the band;
- the open-ended top band (overwhelming) draws within ×0.8–×1.25 of 25,
  floored at its lower edge;
- the noise is seeded from the run's seed and the item id, so a run is
  reproducible.

The ±1/2 width is the user's (2026-10-23); the seeding is **[my call]**.

### 6.1 Number edits (preferred)

| Action | Changes in the graph | Keeps | Use it when | Text afterwards |
|---|---|---|---|---|
| `shift_weight(x, y, to=band)` | the link's weight, same sign, near the band median + `shift_baseline(y)` | the sign; y's starting credence | the link and its claims read stronger or weaker than the number | none |
| `swap_weights(y, x1, x2)` | exchanges two same-sign causes' weights + `shift_baseline(y)` if their q differ | the signs; y's weights as a set; y's starting credence | two causes of y read in the opposite order to their numbers (including the hypothesis's causes) | none |
| `shift_report(x, to=band)` | the report's LR+, near the band median, same side of 1 | the direction; the observation; x's starting credence | the observation reads stronger or weaker than its number | none |
| `flip_sign(x, y)` | w → −w + `shift_baseline(y)` | the band; y's starting credence | ONLY a clear sign mismatch: the link's text, read with its two claims, runs against w. Allowed at the hypothesis. | direction words fixed |
| `flip_report(x)` | swaps the report's two rows (LR+ → 1/LR+) | the band; the observation | ONLY a clear sign mismatch between the observation, read with its claim, and LR+ | direction words of the effect clause fixed |

**Gates.** A gate on a shifted or swapped link has its gated weight scaled
with the link (w_g′ = w_g·w′/w); under a flip it is negated. The gate's text
follows R1: unchanged, except for a flip's direction words.

### 6.2 Edge-text rewrites (only when no number edit resolves it)

| Action | Rewrites | Use it when |
|---|---|---|
| `regen_relation(x→y)` | the link's text ("Should the cause hold, … Should it not, …") | the account is wrong: through a non-parent, co-cause texts that clash, an UNDERDESCRIBED link (it relies on an unstated fact — state it in the link, or drop the reliance), a connective error |
| `regen_gate_text(g→y)` | the gate's own sentence ("While the gate holds, should X hold, …") | the mechanism does not hold, the text has no subject, or the text makes the gate act alone |
| `regen_part_text(p→w)` | a definition part's text | it leaks other parts or misstates the condition |
| `regen_report_effect(x→x-ve)` | the report's "Given this, …" clause | it misreads the report, or has a connective error |

Order: links touching the hypothesis first, then the rest.

### 6.3 Structure edits — PROPOSALS ONLY in v1

The reviewer may propose `add_edge`, `delete_edge`, `delete_node`,
`delete_part` or `delete_gate`, naming EVERY finding the change would
resolve. The proposal is checked for legality and recorded, never executed.
The proposals are the data for designing where structure edits pay off
(user, 2026-10-23).

Legality, applied to proposals:
- **G1** no directed cycle;
- **G2** nothing cut off from the hypothesis;
- **G3** a link is added only within one cluster, never at the hypothesis
  or a gate cluster;
- **G4** definitions and gates:
  - no link creates a path between two parts of one definition;
  - definitional links are never added;
  - a gate-controlled link is never deleted;
  - a whole is never deleted;
  - `delete_part` only if ≥ 2 parts remain;
  - `delete_gate` only for a gate whose cluster is the gate claim alone;
- **G5** one link per pair;
- **reports are never deleted on their own.**

### 6.4 Restricted edits

RESTRICTED means text that belongs to a CLAIM or a REPORT NODE: a claim's
statement, its starting-credence text, a report's observation. Other texts
were written against them, so a change can clash elsewhere.
- Only for a critical or major finding that no number edit or edge-text
  rewrite resolves.
- Never the hypothesis's statement or starting-credence text.
- **5 per round, of ANY type** (user, 2026-10-23: no separate cap on
  rewrites).

| Action | What changes | Cascade (written in step 5, committed with it) |
|---|---|---|
| `regen_credence(x)` | the starting-credence text | none |
| `regen_observation(x)` | the report's observation + its effect clause | none. It is also the tool for separating objects, when two reports observe the same or similar objects. |
| `rewrite_claim(x)` | the claim's statement, as the smallest change | every edge text at x: relations in and out, gate texts on those links, x's part text if x is a part, x's report effect clause. Then x's starting-credence text and observation are re-checked and rewritten if flagged (A4). |
| `rewrite_definition(whole \| part)` | a definition's whole or one part | §6.6 |

### 6.5 Record

`record`: no edit. The finding goes to the final report and to
`metadata.unresolved`.

### 6.6 Definitions: `rewrite_definition(whole | part)`

Definitions need care: a rewrite at either end cascades into the edge texts
around BOTH the whole and its parts (user, 2026-10-23).

1. **Rewrite the target**, as the smallest change.
   - **Whole:** the parts are fixed, and the whole must be settled by them
     (AND: each part necessary, all together sufficient; OR: each part
     sufficient, one needed). Kinds and bounds, not one design or exact
     figure; a comparison keeps its fixed side in the whole.
   - **Part:** the whole is fixed. The part must stay a condition of it,
     never the whole reworded, never naming a sibling.
2. **Sanity check** of the whole structure (one judged call, majority rule).
   It reads the whole, the operator, and every part's claim and text:
   - Does each part play its role?
   - Do the parts settle the whole?
   - Is there any contradiction or overlap between parts?
   - Does anything no longer fit?
3. **If the check flags:** ANOTHER FIX OF THE SAME TARGET, with the check's
   findings as added feedback. A part is fixed again as that part; a whole
   as that whole.
4. **Re-check once.** If it still fails, the unit is not committed (it
   carries over, §7.4).
5. **Cascade**, written only after the check passes:
   - **Whole rewritten:**
     - EVERY part's text (one call for the whole, since each says what its
       part is a condition for);
     - the whole's relations in and out, and the gate texts on them;
     - the whole's report effect clause;
     - the whole's starting-credence text and observation, re-checked and
       rewritten if flagged.
   - **Part rewritten:**
     - that part's text;
     - the part's relations in and out, and the gate texts on them;
     - its report effect clause;
     - its starting-credence text and observation, re-checked and rewritten
       if flagged.

     The siblings' texts are untouched, since they speak only of their own
     part and the whole.

Every text in the cascade belongs to the same unit, and the unit commits
whole or not at all. **Never:** changing the operator, adding a part, making
the hypothesis a part.

## 7. Pre-screen, priority, permission, commit

### 7.1 Pre-screen

- Check each finding's `action`, else its `fallback`, else `record` it.
  Structure actions are recorded as proposals.
- **Merge** edits that touch one item:
  - band moves in one direction add (capped at 2);
  - baseline shifts on one CPD add;
  - every text is written once, with all its findings' notes.
- **Refuse contradictions:** opposite moves, two flips, or a flip against a
  shift on one quantity. Both findings are recorded.

### 7.2 Priority and limits

**Priority:** severity first, then the smaller change, then the reviewer's
order.

**Limits per round:**

| Kind | Limit |
|---|---|
| number edits | 10 |
| restricted edits | 5, any type |
| edge-text rewrites | none |
| structure | proposals only |

Because each limit is per kind, an action's SIZE only orders edits that
compete for the SAME limit: number edits among themselves, restricted edits
among themselves.

**Size = the individual changes the action makes, cascade included
[proposal, built from the user's numbers].** Each change is weighted:

| Change | Weight | Why |
|---|---|---|
| a number change (a weight, a report table) | 1 | the baseline shift and template recompute come free |
| a generated EDGE text | 1 | |
| a generated CLAIM-SIDE text | 3 | other texts were written against it |

This reproduces the user's figures. Counted on opus-19-oct's real links:

| Action | Changes | Size |
|---|---|---|
| `shift_weight`, `shift_report` (1 or 2 bands) | 1 number | **1** |
| `swap_weights` | 2 numbers | **2** |
| `flip_sign` | 1 number + direction words on 1 edge text (+1 if gated) | **2** (3 if gated) |
| `flip_report` | 1 table + 1 effect clause | **2** |
| `regen_credence` | 1 claim-side text | **3** |
| `regen_observation` | 1 observation (claim-side) + 1 effect clause | **4** |
| `rewrite_claim(n9)` | statement 3 + relations n8→n9, n10→n9, n9→n0 (3) + report effect 1 + starting-credence text 3 + observation 3 | **13** |
| `rewrite_claim(n14)` | 3 + relations 3 + gate text on n15→n14 1 + effect 1 + 3 + 3 | **14** |
| `rewrite_claim(n18)` | 3 + 2 + 1 + 3 + 3 | **12** |
| `rewrite_definition(n1, whole)` | statement 3 + 2 part texts + 2 relations + effect 1 + 3 + 3 (+3 if the sanity check forces a second fix) | **14** (17) |
| `rewrite_definition(n2, part)` | statement 3 + its part text 1 + effect 1 + 3 + 3 (+3) | **11** (14) |

SIZES ARE DYNAMIC (user, 2026-10-23). The rows above are opus-19-oct's
values, shown as examples. At pre-screen, each action's size is computed from
the CURRENT graph: for every claim it would rewrite, count its incoming and
outgoing causal links, the gate texts on them, its part or whole texts and
its report effect clause, then weight them as above. The starting-credence
text and observation are counted as rewritten (A4). A definition unit
counts the cascade around EVERY claim it changes, plus the sanity check's
possible second fix. Merged edits are sized together.

For the proposals, kept for the structure design (user's figures):
- `delete_edge` 4;
- `delete_gate` 5;
- `delete_node` and `delete_part` 6.

### 7.3 Permission check

A second opinion before staging: one independent call per edit, with the
rubric and the graph cached and the finding and edit in the message. It
asks: is the defect real, and does this edit fix it without creating
another? For a flip it also asks: is the sign mismatch clear?

The majority rule applies (1–3 calls). A refused edit is recorded and never
staged.

### 7.4 Commit; failures carry over

- A UNIT (an edit, a merged group, or a definition unit) is committed only
  when its staging validated AND every text it needs was written. So no
  critical-class defect is left behind, and nothing needs undoing (user,
  2026-10-23).
- A failed unit is not committed. Its finding is marked `carry_over` for a
  fresh try in the next round (in v1, one round, it stays open in the final
  report).
- Every failure is logged VERBOSELY in `review.json` and in
  `metadata.unresolved`:
  - the finding and the edit;
  - the stage that failed;
  - each attempt's output;
  - every rejecting validator or screen, with its message;
  - a plain-language reason.

## 8. Final measurement and report

**7a — Sweep.** Every pipeline check over the whole new graph, once, no
repairs. Code compares it with the pre-review state:
- **regressions:** on edited items that were clean before;
- **spill-over:** new findings on untouched items;
- **persisting:** findings the edits did not clear;
- **band word left by design:** the band-word screen's hits on
  number-fitted texts (R1), not counted.

**7b — Final review.** Same rubric (Part A), the new graph only (edit
markers stripped). No findings list and no history. Parallel to 7a and
independent of it.

**The report** (`qc_report.json` `final_report`, `review.md`,
`metadata.unresolved`):
- 7b's verdict;
- `issues` = 7b's open critical + major findings + the sweep's confirmed
  findings (band words left by design excluded);
- round 1's findings: fixed / persisting / not attempted / carried over;
- regressions and spill-over;
- 7a–7b agreement, and what each saw alone;
- the structure proposals, each with the findings it would resolve.

## 9. Outputs

- **`decorated-causal-graph.json`:**
  - `metadata.review = {verdict, edits: [{action, items, before, after,
    finding}], proposals}`;
  - `metadata.review_edited` on edited items;
  - `review:` and `sweep:` lines in `metadata.unresolved`.
- **The pre-review document and QC report.**
- **`review.json`:**
  - round 1's result;
  - per edit: pre-screen, permission, staged, texts, committed or carried
    over (with the log);
  - the proposals;
  - 7a; 7b.
- **`review.md`;** the **viewer** (edited items marked — NOT BUILT yet; the
  viewer's existing ⚠ box already shows the `review:` and sweep lines in
  `metadata.unresolved`).

## 10. pf calls (as built, pf 1.4.3)

pf 1.4.3 has `add_edge`, `remove_edge`, `remove_variable`, `set_weight`,
`set_cpd` and, since 2026-10-22, `set_baseline(probability)` — an
ABSOLUTE setter. The relative `shift_baseline` was dropped upstream, so in
this spec "`shift_baseline`" names the R2 baseline shift, which the adapter
computes itself. Each action is one adapter function in `causal_graph.py`
(`set_edge_weights`, `set_report_rows`, `check_document`):

| Action | pf calls |
|---|---|
| `shift_weight`, `swap_weights`, `flip_sign` | ONE `set_cpd(IndependentEvidence(b′, weights′, gates′))`: the new weights, the R2 baseline and the scaled gated weight together (pf has no gate setter); the starting credence is asserted unchanged to 1e-9 |
| `shift_report`, `flip_report` | `set_cpd` on the report: {(True,): P(report│true), (False,): P(report│false)} |
| every unit | stage on a copy of the document → `to_json` → reload, the reveal-legality check (`generation.check_reveal_legal`) |

Structure proposals are legality-checked on the skeleton (G1–G5), not in pf,
and never executed.

## 11. Cost and time (estimate, 20-claim graph)

| Step | Calls | Wall |
|---|---|---|
| Pipeline (measured, opus-20-oct) | 328 | 35 min |
| 1 Review | 1 | ~7 min |
| 3 Permission | ~20–30 | ~2 min |
| 5 Texts | ~15–40 (5 restricted edits with cascades) | ~6–10 min |
| 7a Sweep ∥ 7b Final review | ~150 + 1 | ~10 min |
| **Whole run** | **~520–550** | **~60–65 min** |

## 12. Validation

1. **Report-only replay** of step 1 on opus-16-oct, opus-19-oct, r3 and
   opus-20-oct against the human reviews. **Bar before editing is switched
   on:** ≥ 2 of 4 critical findings on each of 16-oct and 19-oct, and
   precision ≥ 70%.
2. **Edit dry-run** on opus-19-oct (Appendix B).
3. **One live run.** It measures how much one round fixes and breaks, and
   which structure proposals recur, which feeds the round-2 and structure
   design.

## 13. Open questions

Open as of draft 11: the blind-spot remedy (§16.1, check 3: variance check,
forced coverage, or a second narrow call). Watch: how often claim rewrites fail the
direction re-check (if often, the claim sanity loop in §14's 2026-10-26
note). Q-1 … Q-7 were ruled on
2026-10-23 (§14).
Everything ruled "for now" is to be re-checked after the first run:
- every structure edit being a proposal;
- stripping `metadata.unresolved` for the final review;
- Part B living in the rubric document;
- the deferred actions.

## 14. Rulings log

- **2026-10-20.**
  - The stage runs after the pipeline: rubric + graph + advisories and
    residuals → findings → legal actions.
  - Claim rewording is avoided; edge texts are easy; claim-side texts are
    restricted.
  - Structure edits: no cycles, nothing unreachable, links added within one
    cluster.
- **2026-10-21.**
  - Number edits; flips on a clear sign mismatch.
  - `delete_gate` / `delete_part`.
  - Q1–Q18:
    - deletions remove the claim; a stranding deletion is refused;
    - `add_node` out;
    - K_SHIFT 2; R2; gated weights scale with their link;
    - G3; `metadata.review` in the document;
    - a permission check; the reviewer acts on endorsed findings;
    - the bar is 2 of 4; the size cap; the same model.
  - Combining.
  - A1 (the sign read with the claims), A2, A3 (contradictions refused), A4
    (a rewritten claim's starting-credence text and observation in the same
    step).
- **2026-10-22.**
  - One round + a final report; pf 1.4.3's deletions.
  - The pre-review document is for diffing.
  - The cap is 50 claims.
  - All residuals and advisories are numbered.
  - Numbers first; 10 number edits.
  - Priority: severity, then size.
  - The constitutive protocol; a verbose failure log.
  - The checks cover the whole new graph.
  - No local repair or round 2.
- **2026-10-23 (a).**
  - 5 restricted edits.
  - Static written text; direction words fixed for flips.
  - The sweep and the final review are parallel and independent.
  - No critical-class defect may be left behind.
  - The reviewer sees the whole JSON and the pipeline's reports, not how the
    checks work.
  - Number fixes at the hypothesis.
  - Strand-level findings are advisory.
  - INTERNAL CONSISTENCY over real-world fit.
  - `rewrite_definition` with a sanity check.
  - `add_edge` needs its own design.
  - Era held.
  - `regen_observation` separates objects.
  - Every shift comes with `shift_baseline`.
  - No stale ledgers.
  - Setting, seed flag and `shift_credence` held; task-4 watch items
    analysed separately.
- **2026-10-23 (b), Q-n … Q-z.**
  - n: written text unchanged, band words too (avoids a loop); the template
    and numeric texts are updated.
  - o: edge-text rewrites on the hypothesis's links are allowed like any
    other, and come first.
  - p: `delete_gate` is proposal-only, like `add_edge`; additions and
    deletions are designed after the first run.
  - q: 5 restricted edits of any type, with no rewrite cap.
  - r: a part's rewrite → sanity check → another fix of the same part with
    added feedback; rewrites cascade into the edge texts around the nodes.
  - s: the final review gets only the graph and the rubric.
  - t: two clashing reports on one object are CRITICAL; the rest confirmed.
  - u: the rubric is a separate document.
  - v: unstated setting → the "underdescribed" category.
  - w: stage-then-commit accepted; a failed finding carries over to the
    next round.
  - x: a shift sets the number near the band median, with noise inside the
    band.
  - y: `flip_sign` may act on the hypothesis's links.
  - z: sizes from the user's figures (1 / 2 / 3 / 4 edge deletion / 5 gate
    deletion / 6 / 8 + cascade), checked against counted changes (§7.2).
    Observations are never deleted.
- **2026-10-23 (c), Q-1 … Q-7.**
  - 1: band-word screen hits on number-fitted texts are left by design; if
    everything the sweep flags is of that kind, it is a good sign.
  - 2: noise within ±1/2 of the distance to the nearer band edge.
  - 3: every structure edit is a proposal, for now.
  - 4: a whole's rewrite gets the same check-then-fix-again rule. The edges
    into and out of the structure are rewritten only once the structure's
    internal consistency is settled.
  - 5: sizes are DYNAMIC, computed from the graph's links around each claim
    to be rewritten.
  - 6: the final review's graph also has `metadata.unresolved` stripped, for
    now.
  - 7: Part B stays in the rubric, for now.
- **2026-10-26.**
  - The review call runs at high effort.
  - Commit to the existing branches (harness `causal-graph-decoration`,
    nl-wrapper `main`), never new ones; commit only when told.
  - This spec stays out of commits, and so do changes to the human review
    brief; the README does not link the spec.
  - Hold the viewer's review panel.
  - A gate-text rewrite always runs before a proposed `delete_gate`.
  - The ledger filter (check 1).
  - The independent review's fixes (§16.3).
  - ONE REWRITE PER ELEMENT PER ROUND (user, 2026-10-26): the text of any
    element (claim, starting-credence text, relation, gate text, part text,
    report) is rewritten at most once in a round, and that rewrite is
    informed by EVERY finding about the element, each labelled critical /
    major / minor — including findings only recorded, over a limit, or
    proposal-only; not ones the permission check refused. Built: a
    round-wide notes table (`build_notes`), a flip claiming its gate's text
    so the two merge into one unit, and a guard (`_write_once`) that fails
    a unit trying to rewrite an element a committed unit already rewrote.
    The definition protocol's sanity re-fix of its target counts as part
    of that one rewrite.
  - The definition protocol's sanity re-fix counting as part of the one
    rewrite: confirmed (user, 2026-10-26).
  - NOTE for later (user, 2026-10-26): if claim rewrites keep getting
    rejected by the new direction re-check of their links (§16.3 #3), give
    claim rewrites the same sanity-check loop as definitions — rewrite,
    re-check the links, fix the SAME claim once more with the re-check's
    findings, re-check once, and only then fail — counted as one rewrite.

## 15. Empirical tasks to handle

Everything the decoration pipeline has explicitly handed to this stage
(spec §7g, user decisions 2026-10-16 → 2026-10-21), with the run evidence
behind each. The pipeline either detects these and leaves them advisory or
residual, or cannot see them at all, because they need the whole case in
view. Reviews: `~/Claude/reviews/gen20-s145-opus-{16,19,20}-oct-review.md`
(s145, Meridian; the same numeric graph each time, all text rewritten).

**Detected by the pipeline, left for this stage** (arrive as findings, §4
item 4):

1. **Claim-order inversions** (advisory by design; user 2026-10-20: no
   claim rewrites from link-strength order in the pipeline). A cause whose
   claim reads clearly stronger than a numerically stronger fellow cause.
   Every run: n9 (over-insurance, faint) reads above n1 and n12 at n0;
   opus-19-oct n14 (n13 moderate above n15 powerful). Opus-20-oct review C2
   raises it to critical when the setting names the weaker cause as the
   motive ("sank her … to collect the payout"). Options: `swap_weights` /
   `shift_weight`; reword the setting; a weaker n9 still produced by n8;
   flag the seed. Bands are now the document's own (2026-10-21 fix: the
   gate had used 2^w).
2. **Gate strand × host branch cluster flags** (advisory when the host-side
   claim is an end of the gated link; otherwise judged and repaired, and
   a residual when rewording fails). Opus-19-oct n18 × n16 (the same cash);
   opus-20-oct n18 × n16 (one quayless harbour).
3. **Link-consistency conflicts rooted in the claims** (user 2026-10-21:
   option B → here). Two of one outcome's link texts assume opposite
   things about an unstated fact, and the conflict lives in the CLAIMS, so
   rewriting the link texts cannot clear it. Opus-20-oct: n1 → n3 vs
   n4 → n3 (deep water beyond the gear vs shelf ground inside 120 fathoms
   — n1 against n4); n0 → n13 vs n19 → n13 (the boat drill). Also: n1 → n3
   is wrong on its own (deep ground does not make a sonar contact likelier).
4. **Definitions that still misfit** after the pipeline's whole-and-parts
   rewrite (2026-10-21; four runs shipped an AND part that was not
   necessary: opus-16 n1 = n2 ∧ n5 exact figures; opus-19 n2 one valve
   design; opus-20 a comparison split across the parts). Ruling 5 allows a
   whole-claim rewrite for s145's n1. Watch: the "both sides shifted past
   the shared threshold together" case; the cause-side vs effect-side
   difference in definition and part texts.

**Not seen by any pipeline check** (the reviewer's own reading):

5. **Effect branches read as direct evidence of the hypothesis.**
   Opus-19-oct M3: the crew branch reads as payment for complicity
   (several months' wages apiece, land in kin's names, arrears cleared).
   Opus-20-oct M2: the abandonment branch reads as premeditation (chests
   landed dry and crated inland, a boat "heavy with chests", an unscored
   keel).
6. **Hidden links: mechanisms through claims that are not the link's
   parent**, beyond what the edge check's screening-off question catches.
   Opus-16-oct C3: n0 → n18 and n15 → n14 run through n13's leak.
   Opus-20-oct M2: n13 → n14 "at leisure" (planning is n0), n0 → n18 "heavy
   with chests" (n14 / n17). Also unlinked pairs within one strand.
7. **Real-world fit.** Opus-16-oct M5: n0 → n13's bunker story, n0 → n18
   "close inshore" against a trench wreck. Opus-19-oct: n11's broker
   circular cannot steer buyers' bids; n1's starting credence ("shipyards
   keep openings awkward") is wrong for real ships. Opus-20-oct: n1 → n3
   (above).
8. **Era consistency** (now also a rule for the planner, the claim writer
   and every text writer, 2026-10-21; the reviewer verifies). Opus-20-oct
   C1: sonar and remote vehicles in a case of steam tramps and sea chests,
   and a 1,000-fathom line that makes n2 trivially true.
9. **Unstated setting.** Opus-19-oct: n16 assumes the crew are paid in
   Hallowmere; n13 and n19 both hold trivially if the landing port is the
   home port.
10. **One object, several counts or places across claims and reports.**
    Opus-20-oct M1: "the Meridian's boat" (n14, n18) against three boats at
    Ossary Bay (n13-ve) and a boat surveyed at Lochbuie (n18-ve). The
    entity register saw it only as a warning.
11. **Shared details between linked claims.** Opus-19-oct: n6's "starboard
    rail" encodes n4's starboard heel.
12. **Gates that act on their own or move their cause** (user 2026-10-19:
    left out of the pipeline for now). Opus-19-oct and opus-20-oct n7
    ("snagged gear is cut away unseen anyway"); n11's mechanism does not
    hold; opus-20-oct n16 bears on n15, the cause it gates (calm spells),
    and on n14 by itself. `delete_gate` (ruling 1) is the last resort.
13. **Gate texts with no subject** (user 2026-10-21: option D → here).
    Opus-20-oct n7: "should '…' hold, leaves the plating within reach …".
14. **Close pairings carrying modest numbers, and implied strength against
    the number** (relative or ≥ 2 bands only, §4). Opus-16-oct M6;
    opus-20-oct: n18-ve and n5-ve read stronger than weak, n14 → n17 reads
    weaker than substantial, n9's starting credence ("overstatement on
    that scale is rare") refers to a scale n9 does not state.
15. **Report relevance and unintroduced references.** Opus-19-oct: n8-ve
    says little about the price level; reports naming institutions never
    introduced ("the scheme", "the department", "the Registry").
    Opus-20-oct: n17-ve "that week", "the ratings' home village" (which
    ratings?). Also the held "since" / "though" connective errors.

**Watch while validating** (§12): false flags from the pipeline's newer
questions — the reports' and edges' screening-off questions, the
starting-credence grounds question — as the reviewer dismisses pipeline
findings with reasons.

### 15.1 Coverage by the v1 catalogue (draft 10)

| # | Task | v1 handling |
|---|---|---|
| 1 | Claim-order inversions | `swap_weights` / `shift_weight`, including at the hypothesis (n9 vs n1 / n12), with `shift_baseline`; no text change |
| 2 | Gate strand × host branch | advisory, record only; `delete_gate` proposed only |
| 3 | Claim-rooted link conflicts | internal consistency: `rewrite_claim` of one side when the claims contradict; a real-world mismatch alone is not a finding |
| 4 | Definition misfits | `rewrite_definition(whole \| part)` (§6.6); `delete_part` proposed only |
| 5 | Effect branch as direct evidence | `regen_relation`, `regen_observation`, `rewrite_claim` (watch the frequency) |
| 6 | Hidden links | `regen_relation`; `add_edge` proposed only (best where one link resolves several findings) |
| 7 | Real-world fit | replaced by internal consistency: contradictions (critical), underdescribed claims and links (major) |
| 8 | Era consistency | held: record only |
| 9 | Unstated setting | the "underdescribed" category: `regen_relation` states the assumption, or a restricted rewrite |
| 10 | One object, several counts or places | clashing reports are CRITICAL; `regen_observation` separates the objects; `shift_report`; `rewrite_claim` |
| 11 | Shared details between linked claims | `rewrite_claim` (watch the frequency) |
| 12 | Gates acting alone / moving their cause | `regen_gate_text` when egregious; `delete_gate` proposed only |
| 13 | Gate texts with no subject | `regen_gate_text` |
| 14 | Close pairings | `shift_report`, `shift_weight`, `swap_weights`, at the hypothesis too |
| 15 | Report relevance and references | `shift_report` down; `regen_observation`; `regen_report_effect` |

## 16. Draft 11 (2026-10-26): the first replay, and what changed after it

**Committed so far** (nl-wrapper `main`, unpushed): a25f879 (the module),
bc2371f (README without spec links), 701e2ae (report-only runs step 1
alone). The changes below are NOT committed yet (user: commit only when
told). Harness `causal-graph-decoration`: 1245ebe, 9381af2 committed; the
salvaged-turn token fix uncommitted.

### 16.1 The report-only replay (2026-10-26)

One review call per run, Opus 5 at high effort, through the harness:
opus-16-oct 281 s, opus-19-oct 273 s; ~20-22k output tokens, ~46k cache
write; no errors. Outputs in `runs/gen20-s145/opus-{16,19}-oct/
review-report-only/`.

| Run | Human critical findings | Caught |
|---|---|---|
| 16-oct (3) | C1 n1 parts not necessary; C2 n9 the most damning cause on the faintest link (and its text leaning on n12); C3 n0→n18 "close inshore" vs the trench, n15's drift assuming a leak | C1 ✓, C3 ✓ (rated major), C2 half (the n12 reliance, not the order at n0) |
| 19-oct (4) | C1 n1's report never written; C2 n8→n9 / n10→n9 inverted; C3 n3-ve / n13-ve read against their numbers; C4 n1's parts over-specific | C1 ✓, C2 ✓ (`flip_sign` on both), C4 ✓, C3 ✗ |

**The editing bar (§12) is met:** 2 of 3 and 3 of 4 critical findings
(the bar was written "2 of 4"; 16-oct has three); hand-checked precision on
critical + major 9/9 (19-oct) and ~8.5/9 (16-oct; F6, n13-ve read
substantial against dramatic, is debatable). Majors touched: 5 of 6 and 4
of 7, mostly in part. Missed outright: 16-oct M1 (the Kalnos docking
presupposed by its branch), 19-oct M3 (the crew branch read as a payoff),
19-oct M7 (close pairings), and both runs' hypothesis starting-credence
text inventing an insurer dispute. Out of scope by ruling (internal
consistency): 16-oct M5 and the real-world half of 19-oct M6.

**Check 1 — stances.** Both runs endorsed the residuals and dismissed the
unconfirmed advisories with sensible reasons; the whole difference (16-oct
endorsed 33 of 38, 19-oct dismissed 18 of 24) was one warning class, the
starting-credence variety warning on shared SCALE wording ("is unlikely at
the"): endorsed as boilerplate on 16-oct, dismissed as scale wording on
19-oct. → the ledger filter (16.2).

**Check 2 — 16-oct's $0.00.** The review answer carried a junk extra key in
its StructuredOutput call; the harness salvaged the answer but, ending
without a ResultMessage, logged zero tokens. → fixed in the harness (16.3);
the notional cost cannot be recovered on that path.

**Check 3 — blind spots, NOT flagged at all** (not flagged-then-dropped):
the strength order at the hypothesis (16-oct C2; that run predates the
cause-order check, so no ledger entry); reports read against their numbers
(19-oct C3 — the rubric's report sign test names the trap and it still
missed; n13-ve came up only as a minor scope note); an effect branch read
as direct evidence (19-oct M3). Remedies offered, not built: (a) force
coverage in the output (every report's natural direction, every
multi-cause outcome's order, every effect branch's reading — code compares
them with the numbers); (b) a second, narrower call on those three
questions; (c) a variance check first (re-run the 19-oct replay once).
Recommended: (c), then (a).

**Variance check (2026-10-26, opus-19-oct, same code 701e2ae, same input).**
15 findings, then 13. Every CRITICAL finding recurred with the same action
(n1's missing report, the n8→n9 and n10→n9 flips, n2's definition
rewrite), and so did 6 more (n0→n18's reliance on n15, the n16 and n7
gates, records inside claims, the starting-credence formula, n18's
credence text leaning on n15). Run 1 only: n5's part, n15-ve bearing on
n18, the n14 cause order, two minors. Run 2 only: n1→n3 needing n0's act
and n18-ve near-refuting "every rating" (both HUMAN majors run 1 missed),
n19-ve saying little. Critical recall 3 of 4 both times; the union of the
two runs covers more human majors than either. Stances swung 7/17 →
20/4 endorse/dismiss, all on the scale-wording variety warnings the ledger
filter now drops. Blind spots missed BOTH times: reports reading against
their numbers (n3-ve, n13-ve), the crew branch as a payoff, the
hypothesis's invented insurer dispute.

### 16.2 Changes from the user, 2026-10-26

- **The review call runs at high effort** (`KIND_EFFORT["review"]`; the
  permission check, text edits and stance follow-up at the default).
- **A gate-text rewrite always runs before a proposed `delete_gate`**: the
  pre-screen adds `regen_gate_text` for that gate as the edit carried out,
  ahead of the reviewer's fallback; the deletion stays a recorded proposal.
  Rubric Part B says so.
- **The ledger filter.** Variety warnings whose shared phrase is only scale
  wording or stance furniture are dropped; every remaining WARNING of one
  check is folded into one entry ("N warnings of this kind, e.g. …", items
  listed); entries are renumbered. Residuals and advisories are untouched.

### 16.3 Fixes from the independent review of the module (2026-10-26)

Its findings, each verified against the code first, all fixed:

| # | Defect | Fix |
|---|---|---|
| 1 | an errored permission check let the edit through (a flip committed with no verdicts); the verdict's fields defaulted to "allowed" | an errored check REFUSES ("no verdict, no edit"); `PermissionVerdict`'s four fields are required |
| 2 | `rewrite_claim` on a definition's whole or part skipped the definition check; on a whole it left every part text on the old wording | the pre-screen turns it into `rewrite_definition` |
| 3 | nothing re-checked link directions after a claim rewrite (the 19-oct n9 inversion, possible inside the review) | after any claim rewrite, every link at the claim is judged again by the edge check; a confirmed DIRECTION miss, or no verdict, fails the unit |
| 4 | a relation rewrite merged with a flip on the same link was skipped yet recorded as done | one text writer per unit: each text written ONCE with all its findings' notes; a requested rewrite replaces a flip's direction fix (it is written against the new numbers); reports likewise (new observation > effect rewrite > direction fix) |
| 5 | restricted edits could run on minor findings | refused in code unless the finding is critical or major |
| 6 | an errored definition check counted as a pass | it fails the unit; an errored A4 re-check rewrites the text rather than trusting it |
| — | standalone re-rendered with default composition flags | `infer_compose` reads them off the document |
| — | a gate's band-word hits after a weight shift were miscounted | a gate on a shifted / swapped link is marked edited and number-fitted with it |
| — | edit records thinner than §9 asks | one record per committed unit: its findings, actions, numbers before → after, and every text before → after |
| — | rulings held only in the prompt | now in code too: restricted edits only on critical / major; strand-level cluster findings record-only (a finding covering both claims of a record-only ledger entry); era findings record-only; a stance on every ledger entry (one `review_stances` follow-up, the rest recorded as `stances_missing`) |

**Rubric changes** (`docs/graph-review-rubric.md`): report scope and link
reliance as SCREENING OFF (the cause's own causes included; the link's own
gate exempt); the comparison test ("can the other side be revealed
false?") and the part-text rule; what gates may do (their own route, either
end's people and instruments; never acting alone); starting-credence texts
(setting only, no invented facts, a reason) as a major item; ONE WORLD, ONE
ERA as a major item, category `era`, record-only — the period and technology
no longer listed as by design; the dramatic-denial exemption; the scale
paragraph and the by-design note on scale words made consistent (one step
tolerable); the three LINK edits at the hypothesis (it has no report). The
prompt now starts at "# Part A": the document's title and draft note no
longer reach the model.

Suite after these changes: 385 passed (nl-wrapper), harness 31.

### 16.4 Rubric draft 2: aligned with the brief's 2026-10-26 rulings

The human brief (`decorated-graph-review-brief.md`, uncommitted) was
revised with new rulings and examples; the rubric now carries the same
semantics in its own words. Clashes fixed:
- **insinuation** covered effect branches only; the brief's rule covers
  any claim not linked to the hypothesis, upstream (motive, plan,
  preparation) as well as downstream (payoff). Now A6.14, with the
  isolation test ("with the connecting claims settled, either way, would a
  careful reader still learn something about the hypothesis?"), category
  `insinuation`;
- the scale gains the brief's exactly-0 ("impossible") and exactly-1
  ("beyond dispute") rows. (Axioms were added and then dropped: the
  formalism has none; `pf_core.is_axiom` is a leftover of the older one);
- **real-world fit**: "do not judge it against the real world" became "the
  case on its own terms first; a mechanism too thin for a careful reader to
  accept against what they know is a finding" (A1, A6.11).

Added (in the brief, missing from the rubric): link MECHANISM as its own
major item (cause as clue, an unchangeable outcome, a softened cause;
category `mechanism`); THE TEXT KNOWS THE TRUTH (a link half saying the
outcome happened, reports concluding on the hypothesis, a branch built on a
conclusion; category `knows_truth`); a starting-credence text carries its
scale word AND a reason, its causes counted at background chance; the
report's structure (observation states the fact, the sentence carries the
strength); definitions settle the whole fully, the sound form for a
comparison, the part-text phrasings, a part contradicting the whole; link
strength = the stronger half; order among the outcomes of one cause as well
as the causes of one outcome; close pairings spelled out (cause reworded,
negation, consequence by definition, ruling) and a report nearly settling
its claim either way; separate sub-stories; an outcome presupposing its
cause; two claims saying the same thing; claims neutral on strength, not
rulings or hedges, the world not its records; era adds "nothing from a
different kind of case" and "when the setting names no period, the claims
set it"; gate texts name the cause in quotes; real places as setting; the
order step reading each report alone first, then with the case. Part B
notes the cause-order advisories in the ledger and that outcomes of one
cause out of order are fixed with `shift_weight`.

Suite: 386 passed (no code change).

## Appendix A. Deferred actions

- **`set_gate_effect(g→y, effect, band)`.** Sets the gated weight to a
  switch-off / weakening / strengthening / reversal.
- **`set_operator(w, and|or)`.** Switches the operator; the whole's starting
  credence moves.
- **`shift_credence(x, to=band)`.** Moves a starting credence via
  `shift_baseline`; held.
- **Structure edits as executed actions:** `add_edge`, `delete_edge`,
  `delete_node`, `delete_part`, `delete_gate`. They are designed after the
  first run, from its proposals.

## Appendix B. Worked example: opus-19-oct (draft 9 rules)

The case is s145 / Meridian. The numbers are real; the findings are
modelled on the human review; the outcomes are illustrative.

**1 — Review:**

| # | Sev. | Finding | Action | Size |
|---|---|---|---|---|
| F1, F2 | crit | n8→n9 and n10→n9, read with n9, run against their signs | `flip_sign` ×2 | 2 each |
| F3, F4 | crit | n3-ve and n13-ve read opposite to their LR+ | `flip_report` ×2 | 2 each |
| F5 | crit | n1 = n2 ∧ n5, neither part necessary | `rewrite_definition(n1)` | 14 |
| F6 | major | n1→n3 needs n0's act | merged into F5's cascade | — |
| F7 | major | n13→n14 and n15→n14 clash over cash in hand | `regen_relation` ×2 | — |
| F8 | major | P3: n0→n18 relies on n15 | `regen_relation(n0→n18)`, written first (hypothesis link) | — |
| F9–F11 | major | n15-ve, n2-ve and n14-ve bear beyond their claims | `regen_observation` ×3 | 4 each |
| F12 | major | n7 acts alone | `delete_gate(n7)` → PROPOSAL; fallback `regen_gate_text(n7→n6)` executed | — |
| F13 | major | n11's mechanism does not hold | `regen_gate_text(n11→n8)` | — |
| F14 | major | n18-ve nearly refutes "every rating"; weak | `shift_report(n18, to=substantial)` | 1 |
| F15 | major | n4-ve near-conclusive; moderate | `shift_report(n4, to=dramatic)` | 1 |
| F16 | major | n0's starting-credence text invents a dispute | not allowed at the hypothesis → `record` | — |
| F17 | major | n13 reads above n15 at n14 | `shift_weight(n13,n14, to=moderate)` | 1 |
| F18 | minor | n6 carries n4's "starboard" | `record` | — |
| F19 | major | P2: at n0, n9 reads above n1 and n12 | `swap_weights(n0, n1, n9)` | 2 |
| F20 | crit | n13-ve (three boats at Ossary) and n18-ve (a boat at Lochbuie) clash over the one boat (opus-20 style) | `regen_observation(n18)` | 4 |

**2 — Pre-screen.**
- Numbers: F1–F4, F14, F15, F17, F19 = 8 of 10.
- Restricted, by severity then size: F20 (crit, 4), F5 (crit, 14), then
  the majors F9, F10, F11 (4 each). 5 of 5.
- Proposals: `delete_gate(n7)`.
- Merges: F6 into F5; F7 with F17 on n13→n14 (F17's number plus F7's new
  account, one unit).
- F12's own action is a proposal, so its fallback (the gate-text rewrite)
  is the one executed.

**3 — Permission.** F15 refused.

**4 — Stage:**
- n9's weights flipped, plus `shift_baseline(n9)`;
- the n3-ve and n13-ve rows swapped;
- n18-ve's LR+ set near 4 (a substantial median, with noise);
- n13→n14 set near 3, plus `shift_baseline(n14)`;
- n0's n1 and n9 weights swapped (equal q, no baseline change).

**5 — Texts:**
- direction fixes on n8→n9, n10→n9, n3-ve and n13-ve;
- the F5 unit (rewrite n1, sanity check, re-fix if flagged, then the part
  texts, n1→n0 (a hypothesis link), n1→n3, n1-ve's effect clause and n1's
  credence text and observation);
- account rewrites on n0→n18 (first), n13→n14 and n15→n14;
- the gate texts of n7 and n11;
- observations: n18-ve (F20), n15-ve, n2-ve, n14-ve.

**6 — Commit.** Say the F5 sanity check still fails after the second fix:
the F5 unit is not committed and is marked `carry_over`. Everything else
commits.

**7a ∥ 7b.**
- The sweep's band-word screen hits n18-ve, n13→n14 and n0's swapped links,
  listed as "left by design".
- Regressions and spill-over are computed.
- The final review reads the graph cold, with the rubric only.

**8 — Report.**

~520 calls, ~62 min.
