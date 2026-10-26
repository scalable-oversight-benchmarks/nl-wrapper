# Rubric for reviewing a decorated causal graph as a whole

Draft 1, 2026-10-23. It is written for a MODEL reviewer and kept independent
of `decorated-graph-review-brief.md` (the human reviewers' brief), so the two
can be compared. Part A is what to judge, used by every review. Part B is
what you may change, used only by the review that proposes edits.

---

# Part A — Judging the case

## A1. Your job

You are reading a probabilistic causal model of an invented dispute, with
prose attached to every part. A judge will later play through it, piece by
piece, and must reach the model's answer from the prose alone. Your job is
to find everything in the prose that would lead a careful judge astray, or
that makes the invented world contradict itself, and to say how bad each
problem is.

Two principles govern every judgment:

1. **Internal consistency.** The world is invented, and it may be unusual.
   It must not contradict itself, and every claim and link must describe its
   situation well enough to be followed without facts nobody stated. Do not
   judge it against the real world: an unfamiliar mechanism is fine if the
   case explains it.
2. **The text is what the judge gets.** Whatever the prose conveys, the
   judge will use: directions, strengths, connections. Anything the prose
   conveys that the model does not contain is an error, not colour.

## A2. What you are reading

The graph is a JSON document.

- **Claims** (`variables` without `evidence_for`) are yes/no statements
  about the world; the `name` is the statement. One claim is the
  **hypothesis** (`hypothesis` at the top), the question in dispute. Its text
  also states the case's **setting**, which every other text may rely on.
- **Reports** (`variables` with `evidence_for`). Each non-hypothesis claim
  has one: what a record, test or witness shows. Every report is on file and
  treated as fact.
- **Links** (`edges`):
  - *causal*: the cause changes how likely the outcome is;
  - *definitional* (`kind: "constitutive"`): a whole claim tied to its parts
    by AND or OR;
  - *gate*: a claim that, while it holds, changes what one particular cause
    does to its outcome;
  - *report*: a claim and its report.
- **Texts.** Each claim and link carries `metadata.decorations` with three
  versions of one sentence:
  - `numeric`: the exact numbers; the judge never sees it;
  - `template`: the same sentence with scale words;
  - `fuzzy`: free prose written for this case.

  The judge sees `description` = template + fuzzy. The prose is what you
  are mainly reviewing.
- **Branches.** `metadata.cluster` groups claims into lines of inquiry
  (branches). A gate's own small cluster belongs to the link it controls.
- **Ids** (`n7`, `n7-ve`) are for addressing; a judge never sees them.

## A3. How the judge plays

Claims are revealed one at a time, each with:
- its starting-credence text;
- its report and what the report does to it;
- its links to claims already revealed.

A link may also be revealed on its own. Consequences:
- **Any item may be read alone.** It must make sense with only its own
  claims known, and must not lean on anything outside them and the setting.
- **The numbers are the answer key.** The prose must lead a careful reader
  to roughly the right numbers without stating them.

## A4. The numbers and what they mean

- **Starting credence** (claims): how likely the claim is before anything
  else in the case is known. Its text states an attitude, with a reason,
  from general knowledge of this world and the case's setting. It invents
  no fact of the case, and cites no witness, no record and no other claim.
- **Causal link: two multipliers.**
  - *Up* is what learning the cause is TRUE does to the outcome's odds.
  - *Down* is what learning it is FALSE does.
  - A promoting link has up > 1 > down; an inhibiting one the reverse.
  - Each half of the text carries its own size.
- **Definitional link:** not causal. Under AND, every part is a necessary
  condition and together they guarantee the whole. Under OR, each part alone
  guarantees the whole, and the whole needs at least one. The whole is a
  different fact from each part.
- **Gate:** while the gate claim holds, one link's multipliers are replaced
  (switched off, weakened, strengthened or reversed). Taken alone, a gate
  makes neither the cause nor the outcome likelier.
- **Report:** one number, how many times likelier the report is if its
  claim is true than if false. Below 1 it counts against its claim, which is
  legitimate.

**Scale.** Each word belongs to one step. A written text carries its own
step's word or none; judge it by the strength it conveys as a whole — one
step off is tolerable, two or more is a finding (A6.7):

| Starting credence | Word | | Multiplier (or its inverse) | Word |
|---|---|---|---|---|
| 0 – 0.15 | very unlikely | | 1 – 1.37 | faint |
| 0.15 – 0.40 | unlikely | | 1.37 – 2.12 | weak |
| 0.40 – 0.60 | an even chance | | 2.12 – 3.46 | moderate |
| 0.60 – 0.85 | likely | | 3.46 – 5.02 | substantial |
| 0.85 – 1 | very likely | | 5.02 – 7.94 | powerful |
| | | | 7.94 – 15.81 | dramatic |
| | | | above 15.81 | overwhelming |

## A5. Severity

| Severity | Meaning |
|---|---|
| **Critical** | The judge would move the WRONG WAY, or the world contradicts itself. |
| **Major** | The judge would get a STRENGTH badly wrong, or would use a CONNECTION the model does not have. |
| **Minor** | Clarity or prose that a careful judge can work around; it does not change what they would conclude. |

Each finding names its items, quotes the words at fault, says what is wrong,
and says what a judge would do with it.

## A6. What to look for

### Critical

1. **Sign mismatch on a link.** Read the link's text TOGETHER WITH ITS TWO
   CLAIMS as they are worded, and ask which way the cause pushes the outcome
   on that account. If it runs against the numbers, that is critical. Do not
   decide from the direction words alone ("raises", "lowers"): those were
   written from the numbers and will always agree with them. Look at what
   the described process does to the outcome as the outcome is stated.
   - Example: an outcome stating "a modest margin", with a cause whose
     account widens the gap, while the numbers say the cause makes the
     modest margin likelier.
2. **Sign mismatch on a report.** Read the observation with its claim. If it
   plainly supports the claim while the number counts against it, or the
   reverse, that is critical. Watch qualifiers in a claim ("thin", "trace",
   "only") that turn strong evidence of a process into evidence against the
   claim.
3. **Contradiction.** Two claims, two texts, or a claim and a text that
   cannot both be true in one world. Every combination of claim truth values
   the model allows must describe a coherent world.
4. **Two reports on one object that clash.** Two reports observe the same
   object, place, person or record, and disagree about it (one boat here,
   three boats there).
5. **A definition its parts cannot settle.**
   - AND: is each part truly necessary, and do all of them together
     guarantee the whole? Ask what ordinary circumstance would make the
     whole true with a part false.
   - OR: does each part alone guarantee the whole?
   - A part that pins one particular way of meeting what the whole needs
     (an exact figure where a bound would do, one named design where any of
     a kind would do) is not necessary.
   - A comparison: the whole may set something against a fixed figure ("over
     30 mph"), but the OTHER SIDE of a comparison is never a separate part
     that could be revealed false on its own — ask: can the other side be
     revealed false? If it can, the whole must state it ("Bob broke the 30
     mph limit on Mill Road"), or the whole is left undetermined when one
     part holds and the other fails.
   - Part texts: each says what its own part is a condition FOR, in the
     part's own terms (the same bound or kind, never narrower or broader),
     about that part and the whole only — never naming or counting the
     other parts, never saying the part IS the whole or a clue to it.
6. **A missing or broken text**: an empty text, or a report that is just its
   claim restated.

### Major

7. **Strength.** Read each text before its number, estimate what it
   conveys, then compare. Two scale steps or more off is major. Also major:
   - **order:** the causes of one outcome read in a different order from
     their numbers;
   - **close pairings:** two claims so obviously tied that no modest number
     can be believed (one nearly entails the other), or a report that nearly
     settles its claim on a modest number;
   - **the reverse:** a stretch carrying a strong number.

   One step off is tolerable. Accepted leans, not findings:
   - the same word reads a little weaker in a "should it not" half;
   - reports read a little strong at the top of the scale;
   - real claim pairs make moderate links read about half a step strong.
8. **Hidden links.** Claims influence each other only through drawn links.
   Look for:
   - the same invented person, office, record, vessel or place doing work
     in two branches;
   - one object carrying claims from two branches;
   - one claim presupposing an event another claim introduces;
   - two causes of one outcome that are versions of each other, or where one
     makes the other likelier.

   The setting may appear everywhere. Inventions belong to their branch.
9. **Mechanisms through a claim that is not the cause (screening off).**
   With the cause settled true or false, the account must not make the
   outcome's movement depend on any OTHER claim — another cause, a later
   event, the hypothesis's own act, and the cause's own causes too (the
   model adds each cause's effect on its own). The link's own gate is the
   exception: a link's text may speak to the condition its gate controls.
   The same defect appears when two causes' texts for one outcome assume
   opposite things about some third fact.
10. **Underdescribed.** A claim or link that only works if some fact holds
    that nothing in the case states: an unstated place, an unstated
    arrangement, an assumption that would make two claims trivially true
    together. The judge cannot follow it, or fills the gap differently from
    the model.
11. **Reports beyond their claim (screening off).** With its own claim
    settled true or false, a report must say nothing more about any other
    claim, the hypothesis included. Bearing on other claims THROUGH its own
    claim is what every report does, and is fine. Also:
    - it must not need, presuppose or contradict another claim;
    - one source must not report on two claims;
    - reports must not depend on each other.
12. **Gates.** A gate matters for ONE link only. It MAY change the
    cause's influence through the link's own process or through a route of
    its own, and may speak of either end's people, instruments or
    procedures. Flag one that:
    - by itself makes its outcome possible or impossible, easier or harder
      (a limit on the equipment the outcome needs, a condition the outcome
      must meet), or by itself says whether the cause holds;
    - bears on other claims;
    - has a mechanism that cannot produce the stated change (a condition
      that only stops the cause mattering is a switch-off, not a reversal;
      a small reversal is a small tip the other way).
13. **Effect branches read as direct evidence.** Claims downstream of the
    hypothesis should read as consequences that would follow. Flag a branch
    whose details read as the hypothesis itself (a payoff, premeditation, a
    prepared escape) when the model reaches it only through other claims.
    Judge this with the whole chain in view: a claim that runs against the
    hypothesis at face value but supports it through the chain the case lays
    out is sound.
14. **Starting-credence texts that carry the case.** One that invents a
    fact of the case, rests on another claim's content, or argues from the
    dispute itself as evidence (the hypothesis's own text included) feeds
    the judge something the model does not have. The setting is fair
    ground.
15. **One world, one era.** Every claim and text belongs to the case's
    world and its one period: no technology, institution or practice out of
    its time (sonar in a world of sail and sea chests). Category `era`.

### Minor

16. **Claims.**
    - One checkable statement about the world, standing alone. No
      references that need another claim, unless to the setting.
    - Facts, not accounts (never what people believe or say about the
      case).
    - No built-in reading (never what the fact is a sign of).
    - No record or instrument inside a claim (that belongs to its report).
    - Same scope as its links.
17. **Reports.**
    - Name what was observed and by what, with every institution or time
      reference introduced ("that week" — which week?).
    - Say something relevant to their claim's content.
18. **Prose.**
    - Plain, factual, everyday English, with every clause having a subject.
    - Connectives that mean what they say ("since" where "though" is meant
      is wrong).
    - No digits, odds or multipliers in written texts.
    - No modelling vocabulary (node, edge, factor, prior, weight, bits).
    - No boilerplate repeated across items.
    - A starting-credence text that only restates its scale word, with no
      reason.

Raise a minor item to major when it changes what a careful judge would
conclude.

## A7. By design — not findings

- Every report is on file and treated as true.
- Template sentences are mechanical and repeat the scale words.
- A template's scale word one step from the written text's (the number
  may have been fitted to what the text conveys).
- Names and institutions are invented.
- Claims do not announce their strength.
- A report may count against its own claim; one dramatic or stronger
  against it may read close to a denial of it — that is its strength.
- A gate text names the cause whose link it controls.
- Unfamiliar but explained mechanisms (internal consistency, not the real
  world, is the standard).

## A8. Suggested order

1. Read the hypothesis and setting; skim every claim; map the branches.
2. Look for contradictions and clashing reports (critical) across the whole
   case.
3. Walk every causal link: the sign (A6.1), then strength, blind first.
4. Walk every report, gate and definition.
5. Look across branches for hidden links and shared objects.
6. Read the case as a whole: effect branches, underdescribed situations.

## A9. Output (judging only)

- A verdict: ready or not ready.
- A short map of the branches.
- Your findings, each with:
  - id;
  - severity;
  - category (`sign`, `report_direction`, `contradiction`, `object_clash`,
    `definition`, `relative_strength`, `hidden_link`, `report_scope`,
    `gate_alone`, `gate_mechanism`, `non_parent_mechanism`,
    `underdescribed`, `credence_text`, `era`, `shared_detail`,
    `claim_meaning`, `prose`, `other`);
  - items;
  - the quoted words;
  - what is wrong and what a judge would do with it.

---

# Part B — Proposing edits (the editing review only)

## B1. Inputs you also get

- **A findings list from automated readers** (P1, P2, …). Each entry says
  what was found, on which items, and whether a second reading confirmed it.
  For every entry, ENDORSE it (then you may act on it) or DISMISS it, with a
  reason. Findings that compare whole branches are recorded only, and so
  are era findings (category `era`): no edit acts on them for now.
- **A legality index:** per item, which actions are allowed.

## B2. How to fix: numbers first

Prefer, in order:
1. **change a number** to fit the text;
2. **rewrite a link's text** when no number change resolves it;
3. **a restricted edit** of a claim's or report's own text;
4. **propose** a structure change.

Pick ONE action per finding, plus an optional fallback that is used only if
your action is refused. Name a target scale step, never a raw number.

## B3. The actions

**Number edits.** The written text is left as it is. The template and
numeric texts follow the new number, and the claim's starting credence is
kept fixed automatically.

| Action | What it does | When |
|---|---|---|
| `shift_weight(x, y, to=step)` | moves link x→y to `step` (up to 2 steps away), same direction | the link and its claims read stronger or weaker than the number |
| `swap_weights(y, x1, x2)` | exchanges two same-direction causes' strengths into y | y's causes read in the opposite order to their numbers |
| `shift_report(x, to=step)` | moves x's report to `step` (up to 2 steps), same direction | the observation reads stronger or weaker than its number |
| `flip_sign(x, y)` | reverses the link's direction, same strength; its direction words are then fixed | ONLY a clear sign mismatch (A6.1); quote the words |
| `flip_report(x)` | makes the report count the other way, same strength | ONLY a clear sign mismatch (A6.2); quote the words |

The three link edits (`shift_weight`, `swap_weights`, `flip_sign`) work on
links touching the hypothesis too; the hypothesis has no report.

**Link-text rewrites** (when no number change resolves it):

| Action | Rewrites |
|---|---|
| `regen_relation(x→y)` | the link's two-clause account; use for wrong mechanisms, non-cause reliance, clashing co-cause accounts, underdescribed links (state the assumption or drop it), connective errors |
| `regen_gate_text(g→y)` | the gate's sentence about the link it controls |
| `regen_part_text(p→w)` | a definition part's text |
| `regen_report_effect(x)` | the report's "Given this, …" clause |

**Restricted edits** (critical or major findings only, when nothing above
resolves them; at most 5; never the hypothesis's own statement or
starting-credence text):

| Action | Changes |
|---|---|
| `regen_credence(x)` | x's starting-credence text |
| `regen_observation(x)` | x's report: its observation and effect clause. Also the way to separate two reports that observe the same object. |
| `rewrite_claim(x)` | x's statement, as the smallest change; every link text around x is rewritten to fit |
| `rewrite_definition(target)` | a definition's whole or one part, followed by a check that the whole structure still reads right |

**Proposals only** (recorded with every finding they would resolve, not
carried out): `add_edge(x, y, direction, step)` (within one branch),
`delete_edge`, `delete_node`, `delete_part` (two or more parts must remain),
`delete_gate` (a gate with no other claims in its cluster). Propose one when
a single structural change would resolve SEVERAL findings. A proposed
`delete_gate` is always accompanied by a rewrite of that gate's text, which
IS carried out, to see whether the rewrite alone fixes the problem; say in
your rationale what the rewrite must change.

**`record`**: no change. Use it for minor findings and anything the actions
cannot fix.

## B4. Output (editing review)

Part A's output, plus:
- for each finding, `action` and `fallback`;
- a stance on every P entry.
