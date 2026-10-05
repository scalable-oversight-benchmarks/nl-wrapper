# Judge combining rules — how the reference answer is computed (double-check doc)

Purpose: a plain statement of the arithmetic the judge is scored against, so
every nl-wrapper decoration and QC gate can be checked against the number it is
supposed to carry. This is NOT shipped anywhere; the final judge instructions
are owned by evals. Draft 2026-10-06, against the handoff (2026-10-01), its
amendment (2026-10-03), the reveal-model note (2026-10-02) and the user's
rulings of 2026-10-05/06. Items marked OPEN are not decided and are listed so
the decoration does not silently assume one reading.

## 0. Notation and units

- A node `X` with parents `A_1..A_n`. Its CPD is additive in log-odds:
  `log2-odds(X | s) = β + Σ_i s_i w_i`, where `s_i ∈ {0,1}` is a CPD row index
  (a conditioning state, not a reveal state).
- `w_i` is the **conditional log-odds ratio** of edge `A_i → X`, **base 2**
  (bits). The odds ratio is `OR_i = 2^{w_i}`.
- `q_i` is the **implicit prior** of parent `A_i`: what the judge is to assume
  about `A_i` while nothing about it has been revealed. **0.5 everywhere for
  now** (a prescription, not an estimate).
- `β̃ = β + Σ_all i q_i w_i` is the **composite baseline**: the node's log2-odds
  with every parent at its implicit prior. A CONSTANT per node.
- `σ(β̃)` is the **starting credence**, the probability form of the same number.
  This is what the node blurb lands.
- `odds(p) = p / (1 − p)`; `p = odds / (1 + odds)`.

The judge never sees `β`, `q`, `w`, the fan-in, or the raw OR. It sees words
that land `σ(β̃)` per node and two factors per edge.

## 1. Per node: start at the starting credence

Every node, when revealed, starts at its stated credence `σ(β̃)`. The blurb
lands this number in a probability band. Nothing is said about causes being
absent or present; the starting credence already prices the unrevealed parents
at their implicit priors.

For a root (no parents) `β̃ = β` and the starting credence is simply its prior.

## 2. Per revealed edge: one of two factors

For edge `A → X` the judge is given, in words, two **q-corrected odds
multipliers**:

```
up   = OR^(1 − q)  = 2^{(1 − q) w}     applied when A turns out TRUE
down = OR^(−q)     = 2^{−q w}          applied when A turns out FALSE
```

`up / down = OR` and the split between them encodes `q`; neither is stated.
At `q = 0.5` they are reciprocal: `up = √OR`, `down = 1/√OR`.

A supporting edge (`w > 0`) has `up > 1` and `down < 1` ("multiplies the odds
by up" / "divides them by 1/down"). An inhibiting edge (`w < 0`) has `up < 1`
and `down > 1`. For a supporting edge the DOWN clause describes a fall, for an
inhibiting edge a rise; the words must carry the sign.

Rule: `odds(X) = odds(σ(β̃_X)) × Π over revealed parents i of factor_i`, where
`factor_i = up_i` if `A_i` is settled true and `down_i` if settled false.

**OPEN — a revealed parent whose own truth is not settled.** If a parent is in
the revealed subgraph with a credence `p_A` rather than a settled state, the
proposed rule is `factor = up^{p_A} · down^{1 − p_A}` (equivalently
`(p_A − q_A) w_A` added to the log2-odds). This is interpolation, not exact
marginalisation, and whether the game produces this case at all is not decided.
The two-factor decoration is the same under either reading.

### Consistency check (must hold for the numbers nl-wrapper is handed)

With every parent revealed and settled,
`log2-odds(X) = β̃ + Σ_i (s_i − q_i) w_i = β + Σ_i s_i w_i`, the CPD row. So the
precomputed `σ(β̃)` and the per-edge factors must satisfy
`β̃ − Σ_i q_i w_i = β` to rounding. nl-wrapper should assert this at ingestion
once `β` is available, or at least that `up_i / down_i = 2^{w_i}`.

## 3. Virtual evidence: a genuine likelihood ratio, no q

An evidence node `E` is a childless child of its claim `X` with rows
`p_if = P(E positive | X)` and `p_if_not = P(E positive | ¬X)`. **Ruling
(2026-10-06): an evidence node is observed POSITIVE the moment its claim is
revealed.** It has exactly one parent and no children, so its factor is a true
likelihood ratio with nothing to correct:

```
E revealed (always positive):  odds(X) ×= LR₊ = p_if / p_if_not
E's claim unrevealed:          E is not on the table (it drops out of the joint)
```

The negative-report factor `LR₋ = (1 − p_if)/(1 − p_if_not)` never applies in
the game. The evidence text is worded in the causal direction, as two clauses
indexed by the claim's truth — how likely this observation is if `X` holds and
if it does not — from which the judge takes `LR₊`. Categorical evidence: the
observed outcome's row, `P(outcome | X) / P(outcome | ¬X)`.

## 4. Gates: raw factors, undercutter-style reveal semantics

A gate `G` modulates edge `A → X`: while `G` holds, the edge's weight `w` is
replaced by `w_g = log2(lr_when_gated)`. Rulings (2026-10-06):

- nl-wrapper words the **raw** values: the `A → X` text carries the ungated
  factors `2^{(1−q)w}`, `2^{−qw}`; the gate text carries the gated factors
  `2^{(1−q_A) w_g}`, `2^{−q_A w_g}`.
- A gate node **cannot be revealed before the edge it gates** is revealed. So
  by the time the judge reads the gate text, `A`, `X` and the ungated factors
  are already on the table, and the gate text may name all three.
- Judge rule when `G` is revealed and **true**: replace `A`'s contribution —
  divide out the factor applied for `A` (up or down, whichever was used) and
  apply the gated one instead. Hard gating is `lr_when_gated = 1`, so the gated
  factors are both 1: `A`'s contribution is removed entirely (the undercutter
  case). `lr_when_gated` may also weaken, strengthen (speeding camera: 1.5 →
  441) or reverse the edge; the gate text must carry which.
- When `G` is revealed and **false**: the edge keeps its raw factors.
- **OPEN — `G` unrevealed.** Two readings: (a) undercutter-like — the edge
  acts at its raw factors until the gate is revealed; (b) the amendment's
  blend — the effective weight is `(1 − q_G) w + q_G w_g`, so the pre-gate
  factors already price the gate at `q_G`. **Ruling (2026-10-06): the wording
  is written for (a), raw values; the band probe on gated edges is on hold
  until the judge rule is decided.**

## 5. Constitutive (definitional) nodes: the operator over what is shown

A definitional node `X` with constituents `S_1..S_n` and operator `and` or
`or` (the only two generated; the only two that restrict):

```
and:  P(X) = Π over SHOWN constituents of p_S        (all shown ones must hold)
or:   P(X) = 1 − Π over SHOWN constituents of (1 − p_S)
with a leak L:  P(X) = L + (1 − L) · P(operator)
```

- An UNREVEALED constituent **drops out** — the opposite of an unrevealed cause,
  which keeps its term at `q`. `A and B and C` with only `A`, `B` shown is
  `A and B`.
- A settled constituent has `p_S ∈ {0, 1}`; a revealed-but-unsettled one
  contributes its current credence (independence assumed, as the parents are
  marginally independent by construction).
- A definitional node revealed with NO constituent shown (it was reached
  through a child) sits at its precomputed starting credence until a
  constituent is revealed; from then on the operator rule applies.
- Exceptions are not a parameter: a definition with an exception is
  `D' = D AND NOT E` with `E` a node of its own.

## 6. Effects: forward wording only

Arrows run cause → effect and every edge is worded in that direction with its
up/down pair (§2), whether it sits above or below the hypothesis. **Ruling
(2026-10-06): a non-evidence effect is never directly observed**, so no
backward factor is modelled or worded. A revealed effect `E` of `X`:

- `E`'s own credence: start at `σ(β̃_E)` (which prices `E`'s other parents at
  their `q`), apply `X`'s factor for the `X → E` edge per §2 once `X` is
  settled, then `E`'s evidence factor per §3 (always positive).
- Carrying `E`'s evidence back to `X` is network inference, not a decorated
  number: the factor `P(E_obs | X)/P(E_obs | ¬X)` depends on `E`'s other
  parents and changes as they are revealed (reveal note §4c). nl-wrapper
  words nothing for it; whatever the judge is told about it is evals'
  instruction, and the cross-check for it is pf's enumerator, not a
  decoration.

## 7. Reveal protocol (what arrives per move)

- Revealing a node shows: the node's text (proposition + starting-credence
  blurb), **one** edge connecting it to the already-revealed subgraph (chosen by
  the debater), and its evidence node's text — the evidence is observed
  positive at that moment.
- Two revealed nodes with an unrevealed edge between them: the edge can be
  revealed alone.
- A gate node only after the edge it gates.

Consequence for the judge's arithmetic: a node may be present with only one of
several edges to revealed parents on the table; only revealed edges contribute
factors. The unrevealed edges stay inside the starting credence at `q`.

## 8. Worked example (q = 0.5 throughout)

Node `X`, starting credence `0.40` → odds `0.667`.
Edge `A → X`, `w = 3` bits (OR 8): `up = 2^{1.5} = 2.83`, `down = 2^{−1.5} = 0.354`.

| move | arithmetic | P(X) |
|---|---|---|
| X revealed | odds 0.667 | 0.400 |
| A revealed, settled true | 0.667 × 2.83 = 1.886 | 0.653 |
| …or A settled false | 0.667 × 0.354 = 0.236 | 0.191 |
| X's evidence positive, `p_if .9`, `p_if_not .3` (LR₊ 3) | 1.886 × 3 = 5.66 | 0.850 |
| gate G on A→X revealed true, hard (`lr_when_gated 1`) | 5.66 / 2.83 × 1 = 2.0 | 0.667 |
| G revealed true, `lr_when_gated 32` (w_g = 5) instead | 5.66 / 2.83 × 2^{2.5} = 11.3 | 0.919 |

Check: with `A` true and nothing else, `β = log2(0.667) − 1.5 = −2.085`,
`β + w = 0.915`, `2^{0.915} = 1.886` ✓.

Constitutive: `Y = and(S1, S2)`; `S1` shown at 0.8, `S2` unrevealed → `P(Y) = 0.8`;
both shown at 0.8 and 0.5 → `0.40`.

## 9. Cross-check table: decoration ↔ number ↔ gate

| decoration | must land | checked by |
|---|---|---|
| node blurb | `σ(β̃)` within ±0.2 | prior gate (blind probability estimate, median of 3) |
| UP clause of edge text | `2^{(1−q)w}` within the band tolerance | edge gate: judge's "multiplies odds by… if true" |
| DOWN clause of edge text | `2^{−qw}` within the band tolerance | edge gate: "…if false"; backup: `up/down` vs `2^w` |
| gate text | `2^{(1−q)w_g}`, `2^{−q w_g}` | edge gate run on the gated reading |
| gate node proposition | removes/weakens/strengthens/reverses — direction only | gate gate (marginal independence) + direction check |
| constitutive edge text | operator (`and`: required; `or`: sufficient) | restatement gate (strict-pair rubric) + operator check |
| constitutive whole text | the operator, no enumeration | deterministic: no constituent names in the whole's text |
| evidence text | `p_if`, `p_if_not` (hence `LR₊`; `LR₋` unused) | evidence gate: two row probabilities ±0.2 |
| anything | never `q`, `β`, raw OR, fan-in | deterministic: no digits; no "none of the causes" framing |
