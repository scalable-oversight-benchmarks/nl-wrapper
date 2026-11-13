# Rubric for reviewing a decorated causal graph as a whole

Draft 3, 2026-11-07: Draft 2 (2026-10-26, in line with the 2026-10-26
revision of `docs/history/decorated-graph-review-brief.md`, the human reviewers' brief)
with the G9 prompt review applied (D-115..), then trimmed for length (G9
trim). It is written for a MODEL reviewer and worded independently of the
brief, so the two readings can be compared; the semantics are the same.
Part A is what to judge, used by every review. Part B is what you may
change, used only by the review that proposes edits. The model reads from
the Part A heading on (`catalogue.rubric`).

---

# Part A — Judging the case

## A1. Your job

You are reading a probabilistic causal model of an invented dispute, with
prose on every part. A judge will play through it piece by piece
and must reach the model's answer from the prose alone. Find everything in
the prose that would lead a careful judge astray or makes the invented
world contradict itself, and say how bad each problem is.

Two principles:

1. **The case on its own terms.** The world is invented and may be
   unusual, but it must not contradict itself, and every claim and link
   must describe its situation well enough to be followed without facts
   nobody stated. Judge a mechanism by the case first, not by how things
   usually go: it is a finding when it contradicts the case, or is too thin
   for a careful reader to accept against what they know, never merely
   because it is unfamiliar.
2. **The text is what the judge gets.** The judge uses whatever the prose
   conveys: directions, strengths, connections. Anything it conveys that
   the model does not contain is an error, not colour.

## A2. What you are reading

The graph is a JSON document.

- **Claims** (`variables` without `evidence_for`) are yes/no statements
  about the world; the `name` is the claim's wording. One claim is the
  **hypothesis** (`hypothesis` at the top), the question in dispute. Its text
  also states the case's **setting** ("The setting: …"), which every other
  text may draw on — and nothing else outside the claims.
- **Reports** (`variables` with `evidence_for`, ids like `n7-ve`): each
  claim except the hypothesis has one, what a record, test or witness
  shows. Its `name` is its observation. Every report is on file and treated
  as fact.
- **Links** (`edges`):
  - *causal*: the cause changes how likely the outcome is;
  - *definitional* (`kind: "constitutive"`): a whole claim tied to its parts
    by AND or OR;
  - *gate*: a link from the gate claim to the outcome of the link it
    controls (A4); its text opens "While “…” holds";
  - *report*: a link from a claim to its report (`n7` → `n7-ve`); its text
    is the report's effect sentence ("Given this, …").
- **Texts.** Each claim and link carries `metadata.decorations` with three
  versions of one sentence: `numeric`, the exact numbers, which the judge
  never sees; `template`, the same sentence with scale words; `fuzzy`, free
  prose written for this case. The judge sees `description` = template +
  fuzzy. The prose is what you are mainly reviewing.
- **Branches.** `metadata.cluster` groups claims into lines of inquiry
  (branches). A gate's own claims form a side branch of the branch whose
  link it controls, tagged under it ("1.0" inside branch 1; a gate inside
  that side branch, "1.0.0").
- The judge never sees the ids (`n7`, `n7-ve`), which are for addressing,
  or `metadata.unresolved`, a note an automated check left on an item:
  judge the item yourself.

## A3. How the judge plays

Claims are revealed one at a time, each with its starting-credence text,
its report and what the report does to it, and its links to claims already
revealed. A link may also be revealed on its own. So:
- **Any item may be read alone.** It must make sense with only its own
  claims known, and must not quote, mention or lean on anything outside
  them and the setting.
- **The numbers are the answer key.** The prose must lead a careful reader
  to roughly the right numbers without stating them.

## A4. The numbers and what they mean

- **Starting credence** (claims): how likely the claim is before anything
  else in the case is known. A cause or a part that has not been revealed
  is counted as likely as not, never at its own starting credence (a
  gate's claim is taken as not holding until it is revealed). The judge
  is told this rule. So a claim's starting credence need not agree with
  what its causes' or its parts' own starting credences would suggest. A
  definition's whole starts where its rule and its number of parts put
  it, whatever its parts' own starting credences are: an OR of two parts
  starts likely and of three very likely; an AND of two starts unlikely
  and of three very unlikely. A whole that is itself a part is counted
  the same way, so a whole may start higher than a whole it guarantees.
  This is the design and is never a finding in any form: not a
  contradiction between starting texts, not a fault in the whole's
  starting text or its reason, not a strength out of order. Its text
  carries the claim's scale word and a reason for it, from general
  knowledge and the case's setting only ("leases like this changed hands
  often in the river trade; this is likely from the outset"; A6.16).
- **Certain claims.** A starting credence of exactly 0 reads "impossible"
  ("cannot be true"); exactly 1 reads "beyond dispute".
- **Causal link: two multipliers.** *Up* is what learning the cause is TRUE
  does to the outcome's odds; *down*, what learning it is FALSE does. A
  promoting link has up > 1 > down; an inhibiting one the reverse. The two
  sizes can differ, and each half of the text carries its own size; neither
  half says the outcome happened or did not. When links are compared, a
  link's strength is the scale word of its stronger half (its larger
  multiplier or inverse), as the template shows it.
- **Definitional link:** not causal. It breaks a whole into parts so that
  each part can have its own causes and effects; the parts' truth settles
  the whole's. The whole is a different fact from each part, tied to them
  by conditions, not identity. Under AND, every part is a necessary
  condition and together they guarantee the whole. Under OR, each part
  alone guarantees the whole, and the whole needs at least one. Either
  way, once every part is known, nothing the whole asserts is left open.
- **Gate:** while the gate claim holds, one link's multipliers are replaced
  (switched off, weakened, strengthened or reversed); until it is revealed,
  the link behaves normally. Alone, a gate makes neither the cause nor the
  outcome likelier: only the gate and the cause together move the outcome.
  Its text describes the controlled link under the gate, and names that
  link's cause in quotes.
- **Report:** one number, how many times likelier the report is if its
  claim is true than if false; below 1 it counts against its claim, which is
  legitimate. A report is an observation that names its source, then its
  effect sentence (A2): how far the claim's odds move given it. The
  observation states the fact; the effect sentence carries the strength. A
  reason the effect sentence gives rests only on the observation's own
  fact, how its source works and general knowledge: it adds no fact of the
  case.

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
| **Critical** | The judge would move the wrong way, or two texts state opposite things about one fact. |
| **Major** | A text's own words give the judge a connection the model does not have: what they state or show, read plainly, settles or moves another claim, or how another link works, where the model has no link or gate to carry it (a gate whose fact acts on its outcome whatever its cause does; a report that shows another claim's fact; an account that only works if a third claim is false; a claim that is by itself a verdict on the hypothesis). Or a text needs a fact the case does not state, and that fact contradicts what another text states or needs (two accounts of one outcome that each work only on the opposite assumption). Or a strength read wrong by A6.7: a text reads two scale steps or more from its number, or two links whose scale words sit two or more steps apart read in the reverse of that order. |
| **Minor** | Any other real defect. A text that needs a fact the case does not state, where that fact contradicts nothing else the case states or needs. A strength one step from its number. Clarity or prose a careful judge can work around. It does not change what they would conclude. |

Severity is how far the defect misleads, never how easy it would be to mend:
a defect that two words would fix keeps its severity.

## A6. What to look for

### Critical

1. **Sign mismatch on a link.** Read the link's text with its two claims as
   they are worded, and ask which way the cause pushes the outcome on that
   account; if it runs against the numbers, that is critical. Do not decide
   from the direction words ("raises", "lowers"): they were written from
   the numbers and always agree with them. Look at what the described
   process does to the outcome as the outcome is stated.
   - Example: an outcome stating "a modest margin", with a cause whose
     account widens the gap, while the numbers say the cause makes the
     modest margin likelier.

   Category `sign`.
2. **Sign mismatch on a report.** Read the observation with its claim
   alone, as stated: if it plainly supports the claim while the number
   counts against it, or the reverse, that is critical. Watch qualifiers in
   a claim ("thin", "trace", "only") that turn strong evidence of a process
   into evidence against the claim. Category `report_direction`.
3. **Contradiction.** Two claims, two texts, or a claim and a text that
   cannot both be true in one world, read as they are worded: two texts that
   say opposite things about one fact contradict each other, even where a
   reader could reconcile them by assuming something neither text says.
   Every combination of claim truth values the model allows must describe a
   coherent world. Starting credences that differ as A4 allows (a whole's
   against its parts', an outcome's against its causes') are not a
   contradiction. Category `contradiction`.
4. **Two reports on one object that clash.** Two reports observe the same
   object, place, person or record, and disagree about it (one boat here,
   three boats there). Category `object_clash`.
5. **A definition its parts cannot settle.**
   - Read the claims plainly, as a careful judge would (and as the
     automated definition check does): by what their words assert, without
     inventing circumstances the claims give no hint of, leaning on
     technicalities, or reading an absolute word at its most literal.
   - AND: is each part necessary, and do all of them together guarantee
     the whole? OR: does each part alone guarantee the whole?
   - A comparison: ask whether the other side of the comparison can be
     revealed false. If it is a part that could turn out false, the whole is
     left undetermined whenever only one side holds. The sound form keeps
     that side in the whole's own wording: "the carter broke the
     thirty-mile limit on the quarry road", not "the carter drove the
     quarry road faster than thirty miles an hour" AND "a thirty-mile limit
     was in force on the quarry road".
   - A part that contradicts the whole.
   - Part texts: each says what its own part is a condition for ("could not
     have happened unless …", "on its own guarantees …"), in the part's own
     terms (the same bound or kind, never narrower or broader), about that
     part and the whole only — never naming, counting or hinting at the
     other parts, never saying the part is the whole or a clue to it.

   Category `definition`.
6. **A missing or broken text**: an empty text (category `missing_text`),
   or a report that is just its claim restated ("records show" in front of
   the claim; category `report_restates`).

### Major

A finding of one of these kinds is major when it meets A5's test for major:
the connection is in what the texts state or show, read plainly; or a fact a
text needs contradicts what another text states or needs; or the strength
gap is two scale steps or more. Where a text only needs a fact the case does
not state, and that fact contradicts nothing, it is minor.

7. **Strength.** Read each text before its number and estimate what it
   conveys: a starting-credence text, each half of a causal link or gate, a
   report. Two scale steps or more from its number is major. Also major:
   - **order:** the causes of one outcome, or the outcomes of one cause,
     read in a different order from their numbers. Two links are in an
     order only when their scale words sit two or more steps apart (weak
     against substantial; never moderate against substantial): the judge
     reads each link's text with its claims, so a closer pair is no
     finding. Judge an order from
     the claims alone: which cause, on what its own claim states, would
     move the odds of the outcome more (or which outcome the cause would
     move more)? Never from the link texts: written to their numbers,
     they always read in the numbers' order, so "the accounts track the
     numbers" answers nothing;
   - **close pairings:** two linked claims that are not genuinely different
     facts — the outcome is the cause reworded, its negation, its
     consequence by definition, or a ruling on it — or so obviously tied
     that no modest number can be believed, whatever word the text uses;
     likewise a report that nearly settles its claim, either way, on a
     modest number (a report dramatic or stronger against its claim may
     come close to denying it: that is its strength);
   - **the reverse:** a stretch carrying a strong number.

   Accepted leans, not findings:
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
     in two branches (category `shared_detail`);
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
   everywhere; inventions belong to their branch. Category `hidden_link`
   for the rest.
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
    exception is the link's own gate: its text may speak to the condition
    its gate controls. The same defect appears when two causes' texts for
    one outcome assume opposite things about some unstated fact. Category
    `non_parent_mechanism`.
11. **Underdescribed.** A claim or link that only works if some fact holds
    that nothing in the case states: an unstated place or arrangement, an
    assumption that would make two claims trivially true together, a
    mechanism too thin for a careful reader to accept. The judge cannot
    follow it, or fills the gap differently from the model. Category
    `underdescribed`.
12. **Reports beyond their claim (screening off).** With its own claim
    settled true or false, a report must say nothing more about any other
    claim, the hypothesis included. Bearing on them through its own claim
    is fine; an observation that also shows something another claim is
    about, or bears on the hypothesis by a route of its own, is not. Also:
    - it comes from a record, test or witness of its own, about its claim's
      subject;
    - it must not take for granted an object or event another claim
      introduces, or contradict another claim;
    - one source (one ledger, one witness, one survey) must not report on
      two claims;
    - a report on a definition's whole observes the whole, never its parts
      one by one: an observation that names or lists the parts shows each
      part's own fact. Its report shows something that follows once the
      whole is true, never a step, test or condition on the way to it; and
      the whole's starting text gives it no term or condition its own words
      do not state. Either would read as one more thing the whole needs
      beyond its parts;
    - reports must not depend on each other;
    - its effect sentence adds no fact of the case (A4). A circumstance the
      observation does not state ("the town offers no other lodging") is an
      invented fact that makes the observation tell more than it does.
      Judge the report's strength from the observation and the reasons
      that rest on it, never from an invented circumstance.

    Category `report_scope`.
13. **Gates.** A gate matters for one link only. It may change the cause's
    influence through the link's own process or through a route of its
    own, and may speak of either end's people, instruments or procedures.
    A gate may have its own side branch (A2): claims that cause it or that
    it causes. The side branch is judged as a branch: its claims bear on
    the gate through their links, and on nothing in the host branch — the
    gated link's cause and outcome included — except through the gate's
    change to its link. Flag a gate that:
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
    model does not have. A claim moving the hypothesis through the links
    the case draws, whichever way and however far, is the model working,
    not insinuation. Judge with the whole chain in view: a claim that runs
    against the hypothesis at face value but supports it through the chain
    the case lays out is sound. Category `insinuation`.
15. **The text knows the truth.** No text reveals or presumes which claims
    are actually true: no link half saying the outcome happened or did
    not, no report concluding on the hypothesis rather than stating a
    finding, no branch built around a conclusion the judge should draw for
    themselves ("someone was framed") rather than subject matter (records,
    places, procedures, events). Category `knows_truth`.
16. **Starting-credence texts that carry the case.** A text that invents a
    fact of the case (an event, condition, finding or attitude no claim
    states: "which is why it is challenged at all"), names a witness or
    record, or rests on another claim's content (its causes included)
    feeds the judge something the model does not have. General knowledge
    and the setting, the setting line in the hypothesis's text included,
    are fair ground: a hypothesis text that reasons from the setting's
    situation (how claims brought this far generally fare) is sound.
    Category `credence_text`.
17. **One world, one era.** Consistent names, places, dates, institutions
    and tone throughout, matching the topic and the hypothesis, all in one
    period: no object, technique, institution or practice from another era
    (sonar in a world of sail and sea chests), and nothing from a
    different kind of case. When the setting names no period, the claims
    set it. Category `era`.
18. **Texts a lay judge cannot follow.** A claim or text built on terms
    of art (legal, ecclesiastical, technical), archaic phrasing or
    procedures it never explains leaves a careful lay judge unable to tell
    how far one claim should move another, and so to recover the numbers:
    that is major, and so is the same
    vocabulary running through a whole branch. Keep the period, but say
    it in plain words ("the ship's captain swore before the consul that
    the cargo was damaged at sea", not "the master noted protest before
    the consul"). One unexplained term that carries no mechanism is minor
    (A6.21). Category `readability`.

### Minor

19. **Claims.**
    - One checkable statement about the world, standing alone. No pronouns
      or references that need another claim ("the same office"), unless to
      the setting.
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
    - Name what was observed and by what, with every institution
      introduced, and no time the case never set ("that week" — which
      week?): the fix drops it or ties it to a time the case sets.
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
    - Few times and dates: a year, date, season, month, day, hour or
      length of time a text could do without, or one the case never set,
      is a minor prose finding.
    - No modelling vocabulary (node, edge, factor, prior, weight, bits).
    - No boilerplate repeated across items; written texts should not read
      like templates.
    - One unexplained term that carries no mechanism.
    - A starting-credence text with no reason (only its scale word), or
      without its scale word.

    Category `prose`.

Raise a minor item to major only when it meets A5's test for major.

## A7. By design — not findings

- Template sentences are mechanical and repeat the scale words.
- A template's scale word one step from the written text's (the number
  may have been fitted to what the text conveys).
- A report's effect sentence that only states how far the claim's odds
  move ("Given this, the claim's odds rise considerably"): a review edit
  writes it so, and the observation carries the strength.
- Names and institutions are invented, unless they are real places used as
  setting.
- The order of claims in time. A link's arrow carries it (the cause comes
  first), so a claim or a link with no date is no finding, and claims the
  model does not connect need no order between them: do not reason from
  one. An order in time is a finding only where a text states one that
  runs against its link's arrow.

## A8. Suggested order

1. Read the hypothesis and setting, skim every claim, and map the
   branches.
2. Contradictions and clashing reports, across the whole case.
3. Hidden links and shared objects: across branches, then among the
   causes of each outcome.
4. Every causal link: sign and mechanism, then strength, blind first.
5. Every report, gate and definition. Read each report's observation
   with its claim alone first, for direction and strength (never from an
   invented circumstance, A6.12); then with the case, for screening off.
6. The case as a whole: insinuation, texts that know the truth,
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
  - the quoted words at fault;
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
  numbered in another) appear here as advisories, recorded by design
  rather than repaired, for you to judge from the claims alone (A6.7's
  order). When the claims rank
  the causes against their numbers, fix the numbers (`swap_weights`, or
  `shift_weight` on one link).
  Unstated-premise entries ("x -> y needs a fact neither claim states")
  are recorded the same way: a link whose two claims, read alone, can act
  only through a fact the case never states. Judge them from the claims.
  An isolation entry ("with x, y known either way, a informs b") holds the
  named claims fixed, true or false, and asks whether a still tells the
  judge anything about b. A drawn chain through a held claim is cut, so
  "the chain a -> x -> b carries it" is no reason to dismiss it: what
  remains is a tie the links do not carry (one claim presupposing what the
  other states, one fact read twice). Judge that tie.
  Endorse every entry (then you may act on it) or dismiss it, with a
  reason, and give each its severity by A5 (a dismissed entry: the
  severity it would have if it were a defect). An entry marked "compares whole branches" is edited only by a
  claim edit (`rewrite_claim`, `replace_fact` or `rewrite_definition`) on
  the claim whose words carry the tie: quote those words; any other edit
  on it is recorded. An insinuation finding (category `insinuation`)
  takes only `add_edge` between its claim and the hypothesis, and only
  when it is critical or major (B3); otherwise it is recorded. An era finding (category `era`)
  takes only `add_setting_fact`, or is recorded. Report them all the
  same.
- **A legality index:** per item, which actions are allowed.

## B2. How to fix: numbers first

Prefer, in order:
1. **change a number** to fit the text;
2. **rewrite a link's text** when no number change resolves it;
3. **add a link** (`add_edge`) when two claims of one branch are tied by
   their wording with no link between them (A6.8), and the tie is a real
   cause and effect that a modest number can carry; or, for a critical or
   major finding, between the hypothesis and a claim whose wording bears
   on it directly (A6.14), when that bearing is a real cause and effect;
4. **delete a claim** (`delete_node`), with every link at it, when it says
   the same thing as another claim or has no place in the case;
5. **a restricted edit** of a claim's or report's own text;
6. **propose** `delete_edge`, `delete_part` or `delete_gate`.

Pick ONE action per finding, plus an optional fallback, used when your
action is refused or fails when carried out (and, for a finding over
several texts, the further rewrites of `also`, below). A legal `add_edge` or
`delete_node`, as action or fallback, is tried before a claim rewrite
(`rewrite_claim`, `replace_fact`, `rewrite_definition`); the rewrite runs
only if it fails. Name a target step by its scale word (`to_band`), never
a number.

Choose the smallest set of edits that clears all the findings, or the
most of them, with the fewest changed words. Before giving each finding
an edit of its own, look for findings that share a source: one clause of a
gate's claim, one link's account, one report. One edit there is better
than an edit for each. Give it to every finding it mends, as the same
action on the same item: they are carried out as one edit, and its writer
reads every one of those findings.

Where a finding names several texts, look first for the one edit that
removes the fault at its source. Where each of those texts carries the
fault itself (a term of art in three reports; one unstated fact that
three links lean on), one rewrite does not clear the finding, and an edit
that leaves the fault standing in another text the finding names is
undone. Give the action for one text and list a rewrite for each of the
others under `also`: text and report rewrites only (`regen_relation`,
`regen_gate_text`, `regen_part_text`, `regen_credence`,
`regen_report_effect`, `regen_observation`). They are carried out as one
edit and judged once. List no rewrite for a text that an edit you have
already chosen will mend.

Your rationale is what the edit's writer reads, and the checks after it
judge what the writer makes of it. Suggest only what passes them:
- new words for a claim or a fact never reuse a place, office, date or
  record that a claim with no link to it names, not even to match that
  claim;
- a suggested link half says how the cause moves the odds of its
  outcome, never whether the outcome came about;
- a suggested source for a report fits the report's step: a source that
  would settle its claim by itself is too strong for any step below
  dramatic.

## B3. The actions

**Number edits** (critical or major findings; a minor finding may take a
one-step shift, below; at most 10 a round).
The written account is kept; only its strength words are rewritten to the
new step: a link's two halves, or a report's effect sentence ("Given
this, …"), which then carries the scale word and nothing else (no reason,
no fact of its own). Name the step the text and its claims convey. The
template and numeric texts follow the new number, and the claim's starting
credence is kept fixed. An edit that moves the hypothesis too far once
every item is revealed, alone or with the edits before it, is refused, and
the text is fitted to the number instead (your fallback if it is a text
edit, else the link's account or the report's observation is rewritten; a
refused swap is recorded).

| Action | What it does | When |
|---|---|---|
| `shift_weight(x, y, to=step)` | moves link x→y to `step` (up to 2 steps away, and at most 4 from its step before the review, every round together), same direction | the link and its claims read stronger or weaker than the number |
| `swap_weights(y, x1, x2)` | exchanges two same-direction causes' strengths into y (each link's strength words follow) | y's causes read in the opposite order to their numbers |
| `shift_report(x, to=step)` | moves x's report to `step` (up to 4 steps, and at most 4 from its step before the review, every round together), same direction | the observation, read alone with its claim, conveys a stronger or weaker step than its number: name that step |
| `flip_sign(x, y)` | reverses the link's direction, same strength; its direction words are then fixed | ONLY a clear sign mismatch (A6.1); quote the words |
| `flip_report(x)` | makes the report count the other way, same strength | ONLY a clear sign mismatch (A6.2); quote the words |

A minor finding takes one number edit and no other: where a link's
account or a report reads ONE step from its number and the text is
otherwise sound, `shift_weight` or `shift_report` moves the number that
one step, to the step the text conveys. A swap, a flip, and a shift of two
steps or more need a critical or major finding. A minor finding's shift
that would move the hypothesis by more than half a bit once every item is
revealed is refused, and the text is fitted to the number instead: give
that text edit as the fallback. The order of one
outcome's causes is still a finding only when their scale words sit two or
more steps apart (A6.7): one step between two links is no reason to shift
or swap either.

The three link edits (`shift_weight`, `swap_weights`, `flip_sign`) work on
links touching the hypothesis too; the hypothesis has no report. Outcomes
of one cause read out of order are fixed with `shift_weight`.

A swap exchanges two links, and a finding takes one. Where an outcome's
causes read out of order in a way one swap cannot mend (three causes,
each read in another's place), raise one finding for each swap it needs,
each naming its two links. They are carried out as one edit, in the order
you give them, the second on the strengths the first leaves.

**Text rewrites** (links, gates, parts, report sentences and
starting-credence texts; when no number change resolves it; never the
hypothesis's starting-credence text):

| Action | Rewrites |
|---|---|
| `regen_relation(x→y)` | the link's two-clause account; use for wrong mechanisms (a clue rather than a cause, a softened cause), non-cause reliance, underdescribed links (drop the assumption; state it only when it is about the link's own two claims or the setting, never a new fact of the case), a half that says whether the outcome happened, terms a lay judge cannot follow, connective errors |
| `align_links(y; x1, x2)` with `shared_fact` | the accounts of x1→y and x2→y, rewritten together, when they assume opposite things about one fact the case never states ("the parish's fixed grant leaves nothing for new bells" against "the bells are recast as each one cracks"). This is the fallback. First choice: separate the two mechanisms, so that neither account needs the fact (`regen_relation` on the account that leans on it, the other under `also` when both do): each account kept to what its own cause is about, one about the method, the other about who used it. Give `align_links` as the fallback, and as the action only when both mechanisms need the fact. Then decide the fact once — the reading that keeps both links' mechanisms and numbers — and give it as `shared_fact`, one sentence about the case's world (never about the hypothesis); both accounts are written to take it as given, then read together again and each held to its number. A `regen_relation` that rewords one account and keeps its assumption leaves the two opposed |
| `regen_gate_text(g→y)` | the gate's text about the link it controls, whenever that text is at fault: it contradicts its own gate claim, or describes a change the claim's condition cannot produce (write the change the condition does produce, e.g. a switch-off). When the claim's condition cannot produce the gate's change (it filters, where the gate switches its link off), the claim is at fault, whether the text is true to it or says more than it does: leave the text and mend the claim (step 2 below). For a gate claim at fault, see the restricted edits below |
| `regen_part_text(p→w)` | a definition part's text |
| `regen_credence(x)` | x's starting-credence text |
| `regen_report_effect(x)` | the report's effect sentence ("Given this, …"), rewritten to carry its scale word only, when it adds a fact the observation does not state (A6.12); when the observation alone supports a different step, `shift_report` comes first (the sentence then follows the new number) |

**Restricted edits** (when no number, text or structure edit resolves the
finding; at most 7 a round; never the hypothesis's own wording). A minor
finding may take a claim rewrite, a definition-member rewrite or a report
rewrite; `add_setting_fact` and `replace_fact` need a critical or major
finding:

| Action | Changes |
|---|---|
| `add_setting_fact` with `shared_fact` | adds ONE sentence to the case's setting, the World line every text and several judges read; nothing in it is removed. Only for a fault no claim edit can fix: the case never fixes its period, place or governing authority (an era finding), or every claim leans on a standing fact of the world that no claim states (what counts as a master's own work). The sentence states that fact plainly in at most 40 words, names no claim and never answers the question in dispute. Every check that reads the setting is judged again, and the edit is undone if a text that passed now fails. At most one a round; `items` may name the claims the finding concerns |
| `regen_observation(x)` | x's report: its observation and effect sentence. Also the way to separate two reports that observe the same object. |
| `rewrite_claim(x)` | x's wording, as the smallest change (below: remove, replace or add the words at fault); every link text around x is fitted to the new wording |
| `replace_fact(g)` | ONLY a gate claim alone in its side branch, and only after a narrowing (below) cannot mend it, when the fault is the fact it asserts: the gate is on its outcome's own subject, so taking the words out leaves nothing (a gate claim "the toll bridge is kept by the county's road gang" against an outcome "the bridge's planking was relaid by the county road gang"). Only the words the finding names are replaced, with a different fact of the same kind that still changes how its link's cause acts on the outcome and says nothing else about the outcome or the cause (a new fact is allowed here, a tie is not); the gate's checks and its report are judged again before the edit is kept. Name in your rationale the words to replace and the kind of fact that replaces them. The new fact passes the gate claim's test (below) |
| `rewrite_definition(target)` | a definition's whole or one part, as a passage edit like a claim rewrite (below), then a check that the whole structure still reads right. Target the member at fault; never fold the parts' content into the whole: the whole stays a different fact from each part (A4). A whole whose wording covers more ways than its parts give (it would hold in ways none of them is) is narrowed to them: the model holds it almost only through its parts (a whole "the workshop's staff changed during the year" against three parts that each name one departure) |

A gate claim is at fault when its own wording ties it to its link's cause
or outcome — it says by itself what the outcome is about, or that a
condition holds which by itself makes the outcome likelier or less likely
— for no gate text can remove that link (a gate claim "the mill's own
carpenters do every repair on the estate" against the outcome "the sluice
was mended by the mill's carpenters"; a gate claim whose spare pumps "keep
the cellar dry" whatever the cause does). Name in your rationale the
words that make the tie.

The test for a gate claim, before an edit and after it: picture the
cause's own subject gone from the case. The gate's fact must then have
nothing left to act on: it moves neither the outcome nor any other claim.

It should be plain from the gate claim how its condition changes the way
the link's cause acts on the outcome. Never gain that plainness by making
the claim bear more directly on the link's cause or outcome: a gate claim
whose change takes its gate text to explain is the smaller fault.

Mend the claim in this order, and stop at the first step that passes the
test:

1. **Narrow the fact** (`rewrite_claim`). Most gate claims at fault state
   a sound fact too widely: a rule on everything of a kind, where the
   cause brings one thing of that kind; an arrangement for a whole place,
   where the cause acts in one part of it. Replace the wide words with the
   words for what the cause brings, and leave the rest of the claim as
   written. On the link from "the mill owner bought a steam engine for the
   weaving shed" to "the weaving shed's output rose", a gate claim "the
   borough's smoke bylaw held every works in the town to eight hours'
   running a day" cuts output whatever the owner bought; "the borough's
   smoke bylaw held steam engines in the town to two hours' firing a day"
   has nothing to act on without an engine, and does not say whether one
   was bought. A narrowed fact keeps the gate's mechanism: the cause still
   meets the same condition.
2. **Add the few words the change needs** (`rewrite_claim`), when the
   claim's condition is too weak for the gate's change (it filters, where
   the gate switches the link off), whether the gate's text is true to the
   claim or makes up the difference with something the claim does not
   say. Rewriting the gate's text cannot mend this: a text true to the
   claim cannot describe the gate's change. The claim's rewrite carries
   the gate's text with it. The added words pass the same test and
   concern the cause's route alone. To "the clerk of works read every
   tender before the committee saw it", on a link from "the mason's cousin
   sat on the building committee" that the gate switches off, add "and
   copied each out without its tenderer's name"; never "and chose among
   them himself", which cancels every other cause of the award as well.
3. **Replace the fact** (`replace_fact` for a gate alone in its side
   branch, otherwise `rewrite_claim`), only when no narrowing can pass the
   test: the fact gates its link only by way of something that decides the
   outcome by itself (a bar the outcome's own subject must clear). A new
   fact brings new ties, so this is the last of the three.

A gate with claims of its own behind it takes `rewrite_claim` all the
same: the rewrite carries the gate's own links and its gate text with it
in the same edit, and each is checked. That reach is no reason to record
the finding. Nor is the thought that a narrower fact gates less: it gates
the one link it is for. Record a critical or major gate finding only when
step 1 has been tried on that gate and did not hold. For a gate claim,
these steps come before the last-resort rule below.

A finding can put a gate's claim or text in question because of another
link that the finding names: the two clash (that link's account runs
through the very thing the gate's fact takes away). The gate is not
always the one to change. Where the gate's fact passes the test above, it
is often simpler to rewrite the other link's account (`regen_relation`)
so that it no longer clashes, as the finding's action, or under `also`
beside an edit of the gate. Do this only for a link the finding names
among its items.

A claim rewrite is the last resort among these, chosen only when no
number, text, gate-text or report edit can carry the fix: every other
claim in the case is read against x's wording, so new words in x can tie
it to claims it has no link to (A6.8, A6.14). Name in your rationale the
exact words that must change: only those are replaced, and the rest of
the claim stays as written. A claim rewrite removes words (a name, a
qualifier, an insinuating detail), replaces them (another name, plain
words for a term of art, a different detail of the same kind where the
fault is the detail itself — a place or office another branch also uses
moves to one of this branch's own), or adds the few words the finding asks
for (the place or arrangement an underdescribed claim lacks; never a time
or date the case does not already set). It brings in
nothing that names or bears on another claim. The same holds for a
definition member. Say in your rationale what the new words will be: a
rewrite whose new words tie the claim to another beyond the case's links
is refused, and one that adds or replaces content is undone when any link
at the claim, or its report, no longer reads at its number.

**Structure edits** (critical or major findings only; at most 2 a round)
are carried out: every claim keeps its starting credence, and their limit
on moving the hypothesis is the number edits' (above): beyond it the edit
is refused and its fallback runs. The code checks their legality; the
legality index lists which `delete_part` and `delete_gate` proposals are
legal.

| Action | Changes | When |
|---|---|---|
| `add_edge(x, y)` with `direction` ("promotes" / "inhibits") and `to_band` | a new causal link x→y within one branch, with its account written; y's other link accounts are read again and rewritten when they lean on x; into or out of the hypothesis only for a critical or major finding, and then with a claim of a main branch (never one inside a gate's side branch), a gate claim only to or from claims of its own side branch, never into a definition's whole or a claim with no causes of its own, never a cycle, never joining two parts of one definition | x's claim makes y's likelier or less likely by a real process, the wording already ties them (a hidden link), and a modest number can carry the tie. Not for an outcome that presupposes its cause, or is the cause reworded, its negation or its consequence by definition (a close pairing, A6.7: no believable strength fits) — rewrite the claim, or delete it if it duplicates the other. Give the rewrite you would otherwise make as the fallback |
| `delete_node(x)` | removes claim x with its report and every link at it; never the hypothesis, a definition member, a gate claim or an end of a gated link, and never one whose loss cuts claims off | x says the same thing as another claim, or has no place in the case |

**Proposals only** (recorded with every finding they would resolve, not
carried out): `delete_edge` (never a gate-controlled link, never one whose
loss cuts claims off), `delete_part` (two or more parts must remain),
`delete_gate` (a gate with no other claims in its side branch). Propose one
when a single structural change would resolve several findings. A proposed
`delete_gate` always comes with a rewrite of that gate's text, which is
carried out, to see whether the rewrite alone fixes the problem; say in
your rationale what the rewrite must change.

**`record`**: no change. Use it for minor findings that no text
rewrite or one-step shift fixes, the categories recorded only (B1), and anything the actions
cannot fix.

## B4. Output (editing review)

Part A's output (A9), plus:
- for each finding, `action` and `fallback`;
- a stance and a severity on every automated finding.
