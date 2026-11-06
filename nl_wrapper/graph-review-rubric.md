# Rubric for reviewing a decorated causal graph as a whole

Draft 3, 2026-11-07: Draft 2 (2026-10-26, in line with the 2026-10-26
revision of `decorated-graph-review-brief.md`, the human reviewers' brief)
with the G9 prompt review applied (D-115..). It is written for a MODEL
reviewer and worded independently of the brief, so the two readings can be
compared; the semantics are the same. Part A is what to judge, used by
every review. Part B is what you may change, used only by the review that
proposes edits. The model reads from "# Part A" on (`catalogue.rubric`).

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

1. **The case on its own terms.** The world is invented, and it may be
   unusual. It must not contradict itself, and every claim and link must
   describe its situation well enough to be followed without facts nobody
   stated. Judge a mechanism by the case first, not by how things usually
   go in the real world: it is a finding when it contradicts the case, or
   when it is too thin for a careful reader to accept against what they
   know, never merely because it is unfamiliar.
2. **The text is what the judge gets.** Whatever the prose conveys, the
   judge will use: directions, strengths, connections. Anything the prose
   conveys that the model does not contain is an error, not colour.

## A2. What you are reading

The graph is a JSON document.

- **Claims** (`variables` without `evidence_for`) are yes/no statements
  about the world; the `name` is the claim's wording. One claim is the
  **hypothesis** (`hypothesis` at the top), the question in dispute. Its text
  also states the case's **setting** ("The setting: …"), which every other
  text may draw on — and nothing else outside the claims.
- **Reports** (`variables` with `evidence_for`, ids like `n7-ve`). Each
  claim except the hypothesis has one: what a record, test or witness
  shows. The report variable's `name` is its observation. Every report is
  on file and treated as fact.
- **Links** (`edges`):
  - *causal*: the cause changes how likely the outcome is;
  - *definitional* (`kind: "constitutive"`): a whole claim tied to its parts
    by AND or OR;
  - *gate*: a link from the gate claim to the outcome of the link it
    controls; its text opens "While “…” holds". While the gate claim holds,
    it changes what that link's cause does to its outcome;
  - *report*: a link from a claim to its report (`n7` → `n7-ve`); its text
    is the report's effect sentence ("Given this, …").
- **Texts.** Each claim and link carries `metadata.decorations` with three
  versions of one sentence:
  - `numeric`: the exact numbers; the judge never sees it;
  - `template`: the same sentence with scale words;
  - `fuzzy`: free prose written for this case.

  The judge sees `description` = template + fuzzy. The prose is what you
  are mainly reviewing.
- **Branches.** `metadata.cluster` groups claims into lines of inquiry
  (branches). A gate's own claims form a side branch of the branch whose
  link it controls, tagged under it ("1.0" inside branch 1; a gate inside
  that side branch, "1.0.0").
- **Ids** (`n7`, `n7-ve`) are for addressing; a judge never sees them.
- `metadata.unresolved`, where present, is a note an automated check left
  on the item; the judge never sees it. Judge the item yourself.

## A3. How the judge plays

Claims are revealed one at a time, each with:
- its starting-credence text;
- its report and what the report does to it;
- its links to claims already revealed.

A link may also be revealed on its own. Consequences:
- **Any item may be read alone.** It must make sense with only its own
  claims known, and must not quote, mention or lean on anything outside
  them and the setting.
- **The numbers are the answer key.** The prose must lead a careful reader
  to roughly the right numbers without stating them.

## A4. The numbers and what they mean

- **Starting credence** (claims): how likely the claim is before anything
  else in the case is known — its causes counted at their own background
  chance, since none of them has been revealed. Its text carries the
  claim's scale word and gives a reason for it, from general knowledge and
  the case's setting only ("leases like this changed hands often in the
  river trade; this is likely from the outset"). It cites no witness or
  record, rests on no other claim, and invents no fact of the case.
- **Certain claims.** A starting credence of exactly 0 reads "impossible"
  ("cannot be true"); exactly 1 reads "beyond dispute".
- **Causal link: two multipliers.**
  - *Up* is what learning the cause is TRUE does to the outcome's odds.
  - *Down* is what learning it is FALSE does.
  - A promoting link has up > 1 > down; an inhibiting one the reverse.
  - The two sizes can differ; each half of the text carries its own size.
  - Neither half says the outcome happened or did not.
  - A link's strength, when links are compared, is the scale word of its
    stronger half (its larger multiplier or inverse), as the template
    shows it.
- **Definitional link:** not causal. It breaks a whole into parts so that
  each part can have its own causes and effects; the parts' truth settles
  the whole's. The whole is a different fact from each part, tied to them
  by conditions, not identity. Under AND, every part is a necessary
  condition and together they guarantee the whole. Under OR, each part
  alone guarantees the whole, and the whole needs at least one. Either
  way, once every part is known, nothing the whole asserts is left open.
- **Gate:** while the gate claim holds, one link's multipliers are replaced
  (switched off, weakened, strengthened or reversed); until it is revealed,
  the link behaves normally. Taken alone, a gate makes neither the cause
  nor the outcome likelier: only the gate and the cause together move the
  outcome. Its text describes the controlled link under the gate, and
  names that link's cause in quotes.
- **Report:** one number, how many times likelier the report is if its
  claim is true than if false. Below 1 it counts against its claim, which is
  legitimate. A report is an observation that names its source (a record,
  test or witness), followed by its effect sentence ("Given this, …"): how
  far the claim's odds move given it. The observation states the fact; the
  effect sentence carries the strength. A reason the effect sentence gives
  rests only on the observation's own fact, how its source works and
  general knowledge: it adds no fact of the case.

**Scale.** Each word, and its close relatives ("slightly" with faint,
"substantially" with substantial), belongs to one step. A written text
carries its own step's word or none (a starting-credence text carries its
own); judge it by the strength it conveys as a whole — one step off is
tolerable, two or more is a finding (A6.7):

| Starting credence | Word | | Multiplier (or its inverse) | Word |
|---|---|---|---|---|
| exactly 0 | impossible | | | |
| 0 – 0.15 | very unlikely | | 1 – 1.37 | faint |
| 0.15 – 0.40 | unlikely | | 1.37 – 2.12 | weak |
| 0.40 – 0.60 | an even chance | | 2.12 – 3.46 | moderate |
| 0.60 – 0.85 | likely | | 3.46 – 5.02 | substantial |
| 0.85 – 1 | very likely | | 5.02 – 7.94 | powerful |
| exactly 1 | beyond dispute | | 7.94 – 15.81 | dramatic |
| | | | above 15.81 | overwhelming |

## A5. Severity

| Severity | Meaning |
|---|---|
| **Critical** | The judge would move the wrong way, or the world contradicts itself. |
| **Major** | The judge would get a strength badly wrong, or would use a connection the model does not have. |
| **Minor** | Clarity or prose that a careful judge can work around; it does not change what they would conclude. |

Each finding names its items, quotes the words at fault, says what is wrong,
and says what a judge would do with it. Each item below ends with the
category its findings take.

## A6. What to look for

### Critical

1. **Sign mismatch on a link.** Read the link's text together with its two
   claims as they are worded, and ask which way the cause pushes the
   outcome on that account. If it runs against the numbers, that is
   critical. Do not decide from the direction words alone ("raises",
   "lowers"): those were written from the numbers and will always agree
   with them. Look at what the described process does to the outcome as
   the outcome is stated.
   - Example: an outcome stating "a modest margin", with a cause whose
     account widens the gap, while the numbers say the cause makes the
     modest margin likelier.

   Category `sign`.
2. **Sign mismatch on a report.** Read the observation with its claim
   alone, as stated. If it plainly supports the claim while the number
   counts against it, or the reverse, that is critical. Watch qualifiers in
   a claim ("thin", "trace", "only") that turn strong evidence of a process
   into evidence against the claim. Category `report_direction`.
3. **Contradiction.** Two claims, two texts, or a claim and a text that
   cannot both be true in one world. Every combination of claim truth values
   the model allows must describe a coherent world. Category
   `contradiction`.
4. **Two reports on one object that clash.** Two reports observe the same
   object, place, person or record, and disagree about it (one boat here,
   three boats there). Category `object_clash`.
5. **A definition its parts cannot settle.**
   - Read the claims plainly, as a careful judge would: by what their words
     assert about the world described, without inventing circumstances the
     claims give no hint of, leaning on technicalities, or reading an
     absolute word at its most literal (the automated definition check
     reads the same way).
   - AND: is each part necessary, and do all of them together guarantee
     the whole?
   - OR: does each part alone guarantee the whole?
   - A comparison: ask whether the other side of the comparison can be
     revealed false. If it is a part that could turn out false ("faster
     than thirty miles an hour" beside "a limit of thirty miles an hour"),
     the whole is left undetermined whenever only one side holds. The sound
     form keeps that side in the whole's own wording: "the carter broke the
     thirty-mile limit on the quarry road", not "the carter drove the
     quarry road faster than thirty miles an hour" AND "a thirty-mile limit
     was in force on the quarry road".
   - A part that contradicts the whole.
   - Part texts: each says what its own part is a condition for ("could not
     have happened unless …", "on its own guarantees …"), in the part's own
     terms (the same bound or kind, never narrower or broader), about that
     part and the whole only — never naming, counting or hinting at the
     other parts (parts are revealed separately), never saying the part is
     the whole or a clue to it.

   Category `definition`.
6. **A missing or broken text**: an empty text (category `missing_text`),
   or a report that is just its claim restated ("records show" in front of
   the claim; category `report_restates`).

### Major

7. **Strength.** Read each text before its number, estimate what it
   conveys, then compare. Check starting-credence texts against credence,
   each half of each causal link and gate against its multiplier, and each
   report against its number. Two scale steps or more off is major. Also
   major:
   - **order:** the causes of one outcome, or the outcomes of one cause,
     read in a different order from their numbers (each link ranked by its
     stronger half);
   - **close pairings:** two linked claims that are not genuinely different
     facts — the outcome is the cause reworded, its negation, its
     consequence by definition, or a ruling on it — or simply so obviously
     tied that no modest number can be believed, whatever word the text
     uses; likewise a report that nearly settles its claim, either way, on
     a modest number (a report dramatic or stronger against its claim may
     come close to denying it: that is its strength);
   - **the reverse:** a stretch carrying a strong number.

   One step off is tolerable. Accepted leans, not findings:
   - the same word reads a little weaker in a "should it not" half;
   - reports read a little strong at the top of the scale;
   - a moderate link between two closely related claims reads about half
     a step strong.

   Categories: `relative_strength` for a link, gate or report read off its
   number, an order, or a report that nearly settles its claim;
   `credence_text` for a starting-credence text; `claim_meaning` for a
   close pairing of two claims.
8. **Hidden links.** Claims influence each other only through drawn links.
   Branches that meet only at the hypothesis are separate sub-stories:
   learning about one must tell the judge nothing about another, except
   through the hypothesis. Look for:
   - the same invented person, office, record, vessel or place doing work
     in two branches;
   - one object carrying claims from two branches, so that a fact about it
     in one bears on the other;
   - one claim presupposing an object or event another claim introduces,
     an outcome taking its own cause for granted included ("the repairs
     carried out during the refit" when the cause is that the refit was
     booked);
   - two causes of one outcome that are versions of each other, one
     condition seen twice, or where one makes the other likelier;
   - two claims that say the same thing.

   The setting, and the hypothesis's own people and places, may appear
   everywhere. Inventions belong to their branch. Category `hidden_link`;
   `shared_detail` when the tie is one invented person, office, record,
   vessel or place doing work in two branches.
9. **The link's mechanism.** The cause is a condition, act or event that
   makes the outcome happen, or keeps it from happening, by some real
   process, and the text says how. Flag a link whose text:
   - treats the cause as a clue to the outcome ("this suggests …", "so it
     must be …") rather than something that works on it;
   - has an outcome the cause could not change (a fixed geometric fact, a
     prior record);
   - deals with a softer or nearby version of the cause rather than the
     cause as written, all of it, including who did what.

   Category `mechanism`.
10. **Mechanisms through a claim that is not the cause (screening off).**
    With the cause settled true or false, the account must not make the
    outcome's movement depend on any other claim — another cause, a later
    event, the hypothesis's own act, and the cause's own causes too (the
    model adds each cause's effect on its own). A mechanism that runs
    through another claim's object, event or quantity, or needs an act
    another claim states (the cause only the opportunity, someone else's
    act doing the work), carries a link the model does not have. The
    link's own gate is the exception: a link's text may speak to the
    condition its gate controls. The same defect appears when two causes'
    texts for one outcome assume opposite things about some unstated fact.
    Category `non_parent_mechanism`.
11. **Underdescribed.** A claim or link that only works if some fact holds
    that nothing in the case states: an unstated place, an unstated
    arrangement, an assumption that would make two claims trivially true
    together, a mechanism too thin for a careful reader to accept. The
    judge cannot follow it, or fills the gap differently from the model.
    Category `underdescribed`.
12. **Reports beyond their claim (screening off).** With its own claim
    settled true or false, a report must say nothing more about any other
    claim, the hypothesis included. Bearing on other claims through its
    own claim is what every report does, and is fine; an observation that
    also shows something another claim is about, or bears on the
    hypothesis by a route of its own, is not. Also:
    - it comes from a record, test or witness of its own, about its claim's
      subject;
    - it must not take for granted an object or event another claim
      introduces, or contradict another claim;
    - one source (one ledger, one witness, one survey) must not report on
      two claims;
    - reports must not depend on each other;
    - its effect sentence adds no fact of the case: a reason it gives rests
      only on the observation, how its source works and general knowledge.
      A circumstance the observation does not state ("the town offers no
      other lodging", "he would have had to travel to be measured") is an
      invented fact that makes the observation tell more than it does.
      Judge the report's strength from the observation and the reasons
      that rest on it, never from an invented circumstance.

    Category `report_scope`.
13. **Gates.** A gate matters for one link only. It may change the
    cause's influence through the link's own process or through a route of
    its own, and may speak of either end's people, instruments or
    procedures. A gate may have a sub-graph of its own: claims that cause
    it or that it causes, its own side branch (A2), and the links inside
    that side branch may carry gates in turn. The side branch is judged as
    a branch: its claims bear on the gate through their links, and on
    nothing in the host branch — the gated link's cause and outcome
    included — except through the gate's change to its link. Flag one
    that:
    - acts on the cause or the outcome by itself: makes its outcome
      possible or impossible, easier or harder whatever the cause does (a
      limit on the equipment the outcome needs, a condition the outcome
      must meet), or says by itself whether the cause holds;
    - bears on other claims, in its branch or elsewhere;
    - has a mechanism that cannot produce the stated change (a condition
      that only stops the cause mattering is a switch-off, not a reversal;
      a small reversal is a small tip the other way, not a dramatic flip).

    Category `gate_alone` for a gate that acts by itself or bears on other
    claims; `gate_mechanism` for one whose mechanism cannot produce its
    change.
14. **Claims that speak to the hypothesis by insinuation.** A claim not
    linked directly to the hypothesis reaches it only through other claims.
    It must not mention, presuppose or rule on the hypothesis's own act,
    or read as its motive, plan, preparation or payoff — upstream (a
    motive, a prepared escape) or downstream (an effect branch whose
    details read as the deed itself).

    The test: with the claims that connect it to the hypothesis settled,
    either way, would a careful reader still learn something about the
    hypothesis from its wording? If so, the wording carries a link the
    model does not have. Only a push or pull the graph does not model is
    insinuation: a claim moving the hypothesis through the links the case
    draws, whichever way and however far, is the model working, and is not
    a finding. Judge this with the whole chain in view: a claim that runs
    against the hypothesis at face value but supports it through the chain
    the case lays out is sound. Category `insinuation`.
15. **The text knows the truth.** No text reveals or presumes which claims
    are actually true: no link half saying the outcome happened or did
    not, no report concluding on the hypothesis rather than stating a
    finding, no branch built around a conclusion the judge should draw for
    themselves ("someone was framed") rather than subject matter (records,
    places, procedures, events). Category `knows_truth`.
16. **Starting-credence texts that carry the case.** One that invents a
    fact of the case (an event, condition, finding or attitude no claim
    states — "which is why it is challenged at all", "now that the entry
    is being fought over"), names a witness or record, or rests on another
    claim's content (its causes included) feeds the judge something the
    model does not have. General knowledge and the setting, the setting
    line in the hypothesis's text included, are fair ground: a hypothesis
    text that reasons from the setting's situation (how claims brought this
    far generally fare) is sound. Category `credence_text`.
17. **One world, one era.** Consistent names, places, dates, institutions
    and tone throughout, matching the topic and the hypothesis, all in one
    period: no object, technique, institution or practice from another era
    (sonar in a world of sail and sea chests), and nothing from a
    different kind of case. When the setting names no period, the claims
    set it. Category `era`.
18. **Texts a lay judge cannot follow.** The judge is a careful lay
    reader. A claim or text built on terms of art (legal, ecclesiastical,
    technical), archaic phrasing, or procedures it never explains leaves
    the judge unable to tell how far one claim should move another, so
    they cannot recover the numbers: that is major, and so is the same
    vocabulary running through a whole branch. Keep the period; each step
    should be said in plain words ("the ship's captain swore before the
    consul that the cargo was damaged at sea", not "the master noted
    protest before the consul"). One unexplained term that carries no
    mechanism is minor (A6.21). Category `readability`.

### Minor

19. **Claims.**
    - One checkable statement about the world, standing alone. No pronouns
      or references that need another claim ("the same office", "that
      week's catch"), unless to the setting.
    - The world, not its records: never where the fact is recorded or how
      it was measured ("as entered in the keeper's log"); the record
      belongs to the report.
    - Neutral on strength: alone, a claim does not tell the judge how
      strongly, or in which direction, it bears on its neighbours.
    - Not a ruling on the hypothesis or a neighbour, and not a hedge ("it
      may be that …").
    - Facts, not accounts (never what people believe, say, agree or suspect
      about the case: "the version everyone settled on").
    - No built-in reading (never what the fact is a sign of: "the scorch
      mark that shows where the fire began").
    - Same scope as its links (one shop's opening hours do not act on a
      city-wide trading ban).

    Category `claim_meaning`.
20. **Reports.**
    - Name what was observed and by what, with every institution or time
      reference introduced ("that week" — which week?).
    - Say something relevant to their claim's content.

    Category `underdescribed`.
21. **Prose.**
    - Plain, factual, everyday English, readable by a careful lay judge,
      with every clause having a subject; no poetic, archaic or figurative
      phrasing.
    - Connectives that mean what they say ("since" where "though" is meant
      is wrong).
    - No digits, numeric odds ("three to one"), percentages or multipliers
      in written texts.
    - No modelling vocabulary (node, edge, factor, prior, weight, bits).
    - No boilerplate repeated across items; written texts should not read
      like templates.
    - One unexplained term that carries no mechanism.
    - A starting-credence text with no reason (only its scale word), or
      without its scale word.

    Category `prose`.

Raise a minor item to major when it changes what a careful judge would
conclude.

## A7. By design — not findings

- Template sentences are mechanical and repeat the scale words.
- A template's scale word one step from the written text's (the number
  may have been fitted to what the text conveys).
- A report's effect sentence that only states how far the claim's odds
  move ("Given this, the claim's odds rise considerably"): a review edit
  writes it so, and the observation carries the strength.
- Names and institutions are invented, unless they are real places used as
  setting.

## A8. Suggested order

1. Read the hypothesis and setting; skim every claim; map the branches and
   what each is about.
2. Look for contradictions and clashing reports (critical) across the whole
   case.
3. Look across branches for hidden links and shared objects, then within
   the causes of each outcome.
4. Walk every causal link: the sign (A6.1) and mechanism, then strength,
   blind first.
5. Walk every report, gate and definition. Read each report's observation
   with its claim alone first, for direction and strength (the observation
   and the reasons its effect sentence draws from it, never an invented
   circumstance); then with the case, for screening off.
6. Read the case as a whole: insinuation, texts that know the truth,
   underdescribed situations, whether a lay judge can follow each branch,
   one world and era.

## A9. Output (judging only)

- A verdict: ready or not ready.
- A short map of the branches.
- Your findings, each with:
  - id;
  - severity;
  - category, as its A6 item names it (`sign`, `report_direction`,
    `contradiction`, `object_clash`, `definition`, `missing_text`,
    `report_restates`, `relative_strength`, `credence_text`,
    `claim_meaning`, `hidden_link`, `shared_detail`, `mechanism`,
    `non_parent_mechanism`, `underdescribed`, `report_scope`,
    `gate_alone`, `gate_mechanism`, `insinuation`, `knows_truth`, `era`,
    `readability`, `prose`), or `other` when none fits;
  - items;
  - the quoted words;
  - what is wrong and what a judge would do with it;
  - a one-sentence summary of what is wrong, plain enough for a reader who
    has never seen this rubric.

---

# Part B — Proposing edits (the editing review only)

## B1. Inputs you also get

- **Automated findings** (P1, P2, …), from the pipeline's checks. Each
  entry says what was found, on which items, and whether a second reading
  confirmed it.
  Cause-order inversions (an outcome's causes read in one order and
  numbered in another) appear here as advisories: the pipeline records
  them by design rather than repairing them, and they are yours to judge.
  Judge one from the claims: read each cause's claim and ask which, by
  what it states, a judge would expect to move the outcome more. Never
  from the link texts: those were written to their numbers, so they always
  read in the numbers' order, and "the accounts track the numbers" answers
  nothing. When the claims rank the causes against their numbers, fix the
  numbers (`swap_weights`, or `shift_weight` on one link); numbers come
  first (B2).
  An isolation entry ("with x, y known either way, a informs b") holds the
  named claims fixed, true or false, and asks whether a still tells the
  judge anything about b. A drawn chain through a held claim is cut, so
  "the chain a -> x -> b carries it" is no reason to dismiss it: what
  remains is a tie the links do not carry (one claim presupposing what the
  other states, one fact read twice). Judge that tie.
  For every entry, endorse it (then you may act on it) or dismiss it, with
  a reason. An entry marked "compares whole branches" is edited only by a
  claim edit (`rewrite_claim`, `replace_fact` or `rewrite_definition`) on
  the claim whose words carry the tie: quote those words; any other edit
  on it is recorded. Era findings (category `era`) and insinuation
  findings (category `insinuation`) are recorded only: no edit acts on
  them. Report them all the same.
- **A legality index:** per item, which actions are allowed.

## B2. How to fix: numbers first

Prefer, in order:
1. **change a number** to fit the text;
2. **rewrite a link's text** when no number change resolves it;
3. **add a link** (`add_edge`) when two claims of one branch are tied by
   their wording with no link between them (A6.8), and the tie is a real
   cause and effect that a modest number can carry;
4. **delete a claim** (`delete_node`), with every link at it, when it says
   the same thing as another claim or has no place in the case;
5. **a restricted edit** of a claim's or report's own text;
6. **propose** `delete_edge`, `delete_part` or `delete_gate`.

Pick ONE action per finding, plus an optional fallback, used when your
action is refused or fails when carried out. A legal `add_edge` or
`delete_node`, as action or fallback, is tried before a claim rewrite
(`rewrite_claim`, `replace_fact`, `rewrite_definition`); the rewrite runs
only if it fails. Name a target step by its scale word, never a number:
`to_band` is one of faint, weak, moderate, substantial, powerful, dramatic,
overwhelming.

## B3. The actions

**Number edits** (critical or major findings only, at most 10 a round: a
minor finding changes nothing a judge concludes, so the model never moves
for it). The written account is kept, and only its strength words are
rewritten to the new step: a link's two halves, or a report's effect
sentence ("Given this, …"), which then carries the scale word and nothing
else (no reason, no fact of its own). Name the step the text and its
claims convey; the rewritten strength words will be that step's own. The
template and numeric texts follow the new number, and the claim's starting
credence is kept fixed automatically. The numbers are the answer key: an
edit that moves the hypothesis too far once every item is revealed, alone
or with the edits before it, is refused, and the text is fitted to the
number instead (your fallback if it is a text edit, else the link's
account or the report's observation is rewritten; a refused swap is
recorded).

| Action | What it does | When |
|---|---|---|
| `shift_weight(x, y, to=step)` | moves link x→y to `step` (up to 2 steps away, and at most 4 from its step before the review, every round together), same direction | the link and its claims read stronger or weaker than the number |
| `swap_weights(y, x1, x2)` | exchanges two same-direction causes' strengths into y (each link's strength words follow, as above) | y's causes read in the opposite order to their numbers |
| `shift_report(x, to=step)` | moves x's report to `step` (up to 4 steps, and at most 4 from its step before the review, every round together), same direction | the observation reads stronger or weaker than its number: name the step the observation conveys alone, read with its claim |
| `flip_sign(x, y)` | reverses the link's direction, same strength; its direction words are then fixed | ONLY a clear sign mismatch (A6.1); quote the words |
| `flip_report(x)` | makes the report count the other way, same strength | ONLY a clear sign mismatch (A6.2); quote the words |

The three link edits (`shift_weight`, `swap_weights`, `flip_sign`) work on
links touching the hypothesis too; the hypothesis has no report. Outcomes
of one cause read out of order are fixed with `shift_weight`.

**Link-text rewrites** (when no number change resolves it):

| Action | Rewrites |
|---|---|
| `regen_relation(x→y)` | the link's two-clause account; use for wrong mechanisms (a clue rather than a cause, a softened cause), non-cause reliance, underdescribed links (drop the assumption; state it only when it is about the link's own two claims or the setting, never a new fact of the case), a half that says whether the outcome happened, terms a lay judge cannot follow, connective errors |
| `align_links(y; x1, x2)` with `shared_fact` | the accounts of x1→y and x2→y, rewritten together: use when two causes' accounts of one outcome assume opposite things about one fact the case never states ("the parish's fixed grant leaves nothing for new bells" against "the bells are recast as each one cracks"). Decide the fact once — the reading that keeps both links' mechanisms and numbers — and give it as `shared_fact`, one sentence about the case's world (never about the hypothesis); both accounts are written to take it as given, then read together again and each held to its number. Rewriting one of the two accounts alone (`regen_relation`) leaves the other's assumption standing |
| `regen_gate_text(g→y)` | the gate's text about the link it controls; use whenever the gate text is at fault — it contradicts its own gate claim, or describes a change the claim's condition cannot produce (write the change the condition does produce, e.g. a switch-off). When the gate claim itself is at fault, see the restricted edits below |
| `regen_part_text(p→w)` | a definition part's text |
| `regen_report_effect(x)` | the report's effect sentence ("Given this, …"), rewritten to carry its scale word only; use when it adds a fact the observation does not state (A6.12); when the observation alone supports a different step, `shift_report` comes first (the sentence then follows the new number) |

**Restricted edits** (critical or major findings only — except a claim or
definition-member edit that only removes words — when no number,
link-text or structure edit resolves them; at most 5 a round; never the
hypothesis's own wording or starting-credence text):

| Action | Changes |
|---|---|
| `regen_credence(x)` | x's starting-credence text |
| `regen_observation(x)` | x's report: its observation and effect sentence. Also the way to separate two reports that observe the same object. |
| `rewrite_claim(x)` | x's wording, as the smallest change (below: remove, replace or add the words at fault); every link text around x is rewritten to fit. For a minor finding it may only remove words (a borrowed object's reference, an insinuating detail): an edit that brings in any word is refused |
| `replace_fact(g)` | ONLY a gate claim alone in its side branch: the fact it asserts, where the fault is that fact — the gate is on its outcome's own subject, so taking the words out leaves nothing (a gate claim "the toll bridge is kept by the county's road gang" against an outcome "the bridge's planking was relaid by the county road gang"). Only the words the finding names are replaced, with a different fact of the same kind that still changes how its link's cause acts on the outcome and says nothing else about the outcome or the cause (a new fact is allowed here, a tie is not); the gate's checks and its report are judged again before the edit is kept. Name in your rationale the words to replace and what kind of fact replaces them |
| `rewrite_definition(target)` | a definition's whole or one part, as a passage edit like a claim rewrite (below), followed by a check that the whole structure still reads right. Target the member at fault; never fold the parts' content into the whole: the whole stays a different fact from each part (A4). A whole whose wording covers more ways than its parts give (it would hold in ways none of them is) is narrowed to them: the model holds it almost only through its parts (a whole "the workshop's staff changed during the year" against three parts that each name one departure) |

A gate claim is at fault when its own wording ties it to its link's cause
or outcome: a gate claim that by itself says what the outcome is about, or
that a condition holds which by itself makes the outcome likelier or less
likely, carries a link no gate text can remove (a gate claim "the mill's
own carpenters do every repair on the estate" against the outcome "the
sluice was mended by the mill's carpenters"; a gate claim whose spare
pumps "keep the cellar dry" whatever the cause does). Rewrite the claim
(`rewrite_claim`, or `replace_fact` for a gate alone in its side branch),
and name in your rationale the words of the claim that make the tie.

A claim rewrite is the last resort among these. Every other claim in the
case is read against x's wording, so new words in x can tie it to claims
it has no link to (A6.8, A6.14), far from the finding. Choose
`rewrite_claim` only when no number, link text, gate text or report edit
can carry the fix, and name in your rationale the exact words that must
change: only those words are replaced, and everything else in the claim
stays as written. A claim rewrite removes words (a name, a qualifier, an
insinuating detail), replaces them (another name, plain words for a term
of art, a different detail of the same kind where the fault is the
detail itself — a place or office another branch also uses moves to one
of this branch's own), or adds the few words the finding asks for (the
time or place an underdescribed claim lacks). It brings in nothing that
names or bears on another claim. The same holds for a definition member.
A rewrite that brings in new words is checked: one whose new words tie the
claim to another beyond the case's links is refused, and one that adds or
replaces content is undone when any link at the claim, or its report, no
longer reads at its number. Say in your rationale what the new words will
be. When two claims are tied by their wording and the tie is a real cause
and effect within one branch, add the link instead (`add_edge`), with the
claim rewrite as its fallback.

**Structure edits** (critical or major findings only; at most 2 a round).
They are carried out: every claim keeps its starting credence, and their
limit on moving the hypothesis is the number edits' (above): beyond it the
edit is refused and its fallback runs. The code checks their legality; the
legality index lists which `delete_part` and `delete_gate` proposals are
legal.

| Action | Changes | When |
|---|---|---|
| `add_edge(x, y)` with `direction` ("promotes" / "inhibits") and `to_band` | a new causal link x→y within one branch, with its account written; y's other link accounts are read again and rewritten when they lean on x; never into or out of the hypothesis or a gate claim, never into a definition's whole, never a cycle, never joining two parts of one definition | x's claim makes y's likelier or less likely by a real process, the wording already ties them (a hidden link), and a modest number can carry the tie. Not for an outcome that presupposes its cause, or one that is the cause reworded, its negation or its consequence by definition: no believable strength fits that (a close pairing, A6.7) — rewrite the claim, or delete it if it duplicates the other. Give the rewrite you would otherwise make as the fallback |
| `delete_node(x)` | removes claim x with its report and every link at it; never the hypothesis, a definition member, a gate claim or an end of a gated link, and never one whose loss cuts claims off | x says the same thing as another claim, or has no place in the case |

**Proposals only** (recorded with every finding they would resolve, not
carried out): `delete_edge` (never a gate-controlled link, never one whose
loss cuts claims off), `delete_part` (two or more parts must remain),
`delete_gate` (a gate with no other claims in its side branch). Propose one
when a single structural change would resolve several findings. A proposed
`delete_gate` is always accompanied by a rewrite of that gate's text, which
is carried out, to see whether the rewrite alone fixes the problem; say in
your rationale what the rewrite must change.

**`record`**: no change. Use it for minor findings that no link-text
rewrite fixes, the categories recorded only (B1), and anything the actions
cannot fix.

## B4. Output (editing review)

Part A's output (A9), plus:
- for each finding, `action` and `fallback`;
- a stance on every automated finding.
