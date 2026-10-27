# Reviewing a decorated causal graph: what should be true of it

This brief is for one reviewer reading a whole decorated graph and judging
whether it is right as a case file. It describes the model the numbers
come from, how the text will be used, and what that implies for the text,
from the level of the whole case down to single items. It deliberately
does not reuse the wording of the automated checks that ran during
decoration: the point of this review is an independent reading.

The run to review is named when the review is requested: its folder holds
`decorated-causal-graph.json`, `viewer.html` and `causal-graph.png`, and
`qc_report.json` (the decoration run's own findings, for the comparison at
the end).

## 1. What the file is

A probabilistic causal model of a fictional dispute, written as a
probability-flow causal-graph document, with prose attached to every
part.

- **Claims** (`variables` without `evidence_for`): yes/no statements about
  the world of the case. A claim's `name` is the statement itself. One
  claim is the **hypothesis**, the question the case is about
  (`hypothesis` at the top of the file). Its text states the case's
  setting ("The setting: …", also `metadata.setting`): every text may draw
  on it, and nothing else outside the claims.
- **Reports** (`variables` with `evidence_for`): one per claim, except the
  hypothesis. A report's `name` is what some record, test or witness
  shows. Every report is on file: the case treats it as a fact.
- **Links** (`edges`), of four kinds:
  - *causal*: one claim (the cause) changes how likely another (the
    outcome) is;
  - *definitional* (`kind: "constitutive"`): a whole claim tied to its
    parts by a fixed rule, AND or OR (§3);
  - *gate*: a claim that, while it holds, changes what one particular
    cause does to its outcome;
  - *report*: a claim and its report.
- **Text.** Each claim and link carries `metadata.decorations` with three
  strings:
  - `numeric`: the exact numbers in a mechanical sentence. Use it to
    check the text; a reader of the case never sees it.
  - `template`: the same sentence with words from a fixed scale (§3) in
    place of the numbers.
  - `fuzzy`: free prose written for this case. **This is the main thing
    to review.**

  The `description` field is template + fuzzy.
- `metadata.unresolved` marks the few items the decoration run itself
  flagged and could not fix. Review blind first; compare at the end.

The ids (`n0`, `n7-ve`, …) are bookkeeping and never appear in text a
reader sees.

## 2. How the case is used

A judge plays through the case. Claims are revealed one at a time, each
with:
- its starting-credence text;
- its report and what the report does to it;
- the links to claims already revealed.

A link may also be revealed on its own. The judge combines everything shown
into a belief about the hypothesis, and is scored against the model's
answer.

Three consequences shape every expectation below:

1. **Any item may be read alone.** It must make sense with only its own
   claims known, and must not quote, mention or lean on anything not part
   of it.
2. **The text is the only channel.** Whatever the text conveys, the judge
   will use, including strength and connections the model does not
   contain. Accidental extra connections are errors, not colour.
3. **The numbers are the answer key.** The prose must lead a careful
   reader to roughly the right numbers. It must not state them.

## 3. The model, and what each number means

- **Starting credence (claims).** How likely the claim is before anything
  else in the case is known. Every claim's causes count at their own
  background chance, since nothing about them has been revealed. The
  text carries the claim's scale word and gives a reason for it, drawn
  from general knowledge and the case's setting only ("leases like this
  changed hands often in the river trade; this is likely from the
  outset"). It cites no source, rests on no other claim, and invents no
  fact of the case.
- **Causal link: two factors.** The *up* factor is what learning the cause
  is TRUE does to the outcome's odds, as a multiplier. The *down* factor
  is what learning it is FALSE does. A cause that makes the outcome
  likelier has up > 1 > down; one that makes it less likely the reverse.
  The two sizes can differ, and each half of the text must carry its own
  size. Neither half may say the outcome happened or did not.
- **Definitional link.** A definitional link is not causal: it breaks the
  whole into parts so that each can have its own causes and effects, and
  the parts' truth settles the whole's. The whole is a DIFFERENT fact from
  each of its parts, tied to them by conditions, not identity:
  - under AND, the whole cannot be true unless every part is true, and
    all the parts together guarantee it — each part is a necessary
    condition;
  - under OR, any one part being true guarantees the whole, and the whole
    cannot be true when no part is — each part is a sufficient condition.

  Check that each part really is such a condition in the world described,
  and that no part contradicts the whole. A part that pins one particular
  way of meeting what the whole needs — an exact figure where a bound
  would do ("at 40 mph" where "over 30 mph" would do), one named design
  or model where any of a kind would do — leaves the whole able to hold
  with the part false: flag it. A threshold against a fixed number is
  fine ("over 30 mph"). For a whole that compares two quantities, ask
  whether the other side of the comparison can be revealed false: if it
  is a part that could turn out false ("over 30 mph" beside "a limit
  below 30 mph"), the whole is left undetermined whenever only one side
  holds — a relation between two uncertain quantities that no AND of
  thresholds can express. Flag it. The sound form keeps that side in the
  whole's own wording: "Bob broke the 30 mph limit on Mill Road" over
  "Bob drove Mill Road at over 30 mph" and "Mill Road's 30 mph limit was
  in force when he drove". Joined by the rule, the parts settle the whole
  fully: once every part is known, nothing the whole asserts is left
  open. A part's text says what the part
  is a condition FOR ("could not have happened unless …", "on its own
  guarantees …"), never that the part IS the whole or a clue to it. It
  talks about that part and the whole, nothing more, and never hints at
  how many other parts there are or what they say, because parts are
  revealed separately.
- **Gate.** Until a gate claim is revealed, the link it controls behaves
  normally. While the gate holds, that one link's factors are replaced by
  the gated ones: switched off, weakened, strengthened or reversed. A
  gate has no effect of its own on the outcome, the cause, or the rest
  of the case: taken alone it makes neither likelier; only the gate and
  the cause together move the outcome. It may change the cause's
  influence through the link's own process or through a route of its
  own, and it may speak of either end's people, instruments or
  procedures; what it never does is act on the cause or the outcome by
  itself (a limit on the equipment the outcome needs, a condition the
  outcome must meet whatever the cause does). Its text describes the controlled
  link under the gate, and the gate's condition must actually produce the
  stated change — a condition that only stops the cause mattering is a
  switch-off, never a reversal; a small reversal is a small tip the
  other way, not a dramatic flip.
- **Report.** One number: how many times likelier the report is if its
  claim is true than if it is false. Above 1 the report supports the
  claim; below 1 it counts against it, which is legitimate. The report
  is an observation that names its source (a record, test or witness),
  followed by a sentence saying how far the claim's odds move given it:
  the observation states the fact, the sentence carries the strength.

**Strength scale.** The template words, and the words the prose is
expected to stay near:

| Starting credence | Word | | Factor (or its inverse) | Word |
|---|---|---|---|---|
| exactly 0 | impossible ("cannot be true") | | | |
| 0 – 0.15 | very unlikely | | 1 – 1.37 | faint |
| 0.15 – 0.40 | unlikely | | 1.37 – 2.12 | weak |
| 0.40 – 0.60 | an even chance | | 2.12 – 3.46 | moderate |
| 0.60 – 0.85 | likely | | 3.46 – 5.02 | substantial |
| 0.85 – 1 | very likely | | 5.02 – 7.94 | powerful |
| exactly 1 | beyond dispute | | 7.94 – 15.81 | dramatic |
| | | | above 15.81 | overwhelming |

Each word and its close relatives ("slightly" belongs with faint,
"substantially" with substantial) belong to one step of the scale. A text
can carry the word of its own step, or no scale word at all; a word from
a different step misleads.

## 4. What the model assumes about independence

These assumptions are the heart of the review. Everything a reader could
link that the model does not link is a defect.

1. **Only drawn links connect claims.** Two claims influence each other
   only through a chain of links in the graph. Branches that meet only at
   the hypothesis are separate sub-stories. Learning about one branch
   must tell the reader nothing about another, except through the
   hypothesis.
   - Typical breaches:
     - the same invented person, office, record, vessel or place doing
       work in two branches;
     - one physical object carrying claims from two branches, so that a
       fact about it in one branch bears on the other;
     - one branch's claim presupposing an event from another.
   - The world's common setting (the setting line in the hypothesis's
     text, the hypothesis's own people and places, the overall situation)
     may appear everywhere. Inventions belong to their branch.
2. **Causes of the same outcome are unrelated beforehand.** Knowing one
   cause tells you nothing about another cause of the same outcome until
   the outcome itself is known. Two causes must not be versions of each
   other or one condition seen twice, and neither may make the other
   likelier.
3. **Linked claims are genuinely different facts.** A cause and its
   outcome must be different states of affairs. The outcome must not be
   the cause reworded, its negation, its consequence by definition, or a
   ruling on it. When one claim nearly entails the other, no prose can
   make the link read as weak as its numbers.
4. **Each report concerns the claim it belongs to, and nothing else.**
   - It comes from a record, test or witness of its own, about that
     claim's subject.
   - **Screening off:** with its own claim settled, true or false, the
     report says nothing more about any other claim, the hypothesis
     included. Moving other claims THROUGH its own claim is what a report
     is for; a reading that also shows something another claim is about,
     or that bears on the hypothesis by a route of its own, is a defect.
   - It does not take for granted an object or event another claim
     introduces, nor contradict another claim.
   - It is not the claim repeated with "records show" in front, nor the
     claim simply denied. A report "dramatic" or stronger against its
     claim may come close to denying it; that is accepted.
   - Read as stated, with its claim, the observation points the way its
     number does: one whose fact plainly supports the claim cannot carry
     a number that lowers it, or the reverse.
   - No single source may report on two claims: two reports from one
     ledger, one witness or one survey tie those claims together.
   - Reports are independent of each other once their claims are fixed.
5. **A gate matters for one link only.** A gate claim describes a
   condition that changes how one cause works on one outcome, through the
   link's process or a route of its own; it may speak of either end's
   people, instruments or procedures. By itself it makes neither the
   cause nor the outcome likelier, and it has no bearing on other claims,
   in its own branch or elsewhere.
6. **Starting-credence texts are opinions, not evidence.** They state how
   likely the claim is at the outset, with a reason drawn from general
   knowledge and the case's setting only. They name no witness or record,
   which is the report's job; they invent no fact of the case (an event,
   condition, finding or attitude no claim states); and they do not rest
   on the claim's causes or any other claim.

## 5. Direction and meaning of causal links

- The arrow runs from cause to outcome: the cause is a condition, act or
  event that makes the outcome happen, or keeps it from happening, by
  some real mechanism. Check every link for this. Is the outcome
  something the cause could actually bring about? Does the text describe
  how?
- A link is wrong when the text treats the cause as a clue to the outcome
  ("this suggests…", "this means…", "so it must be…") rather than as
  something that works on it. It is also wrong when the outcome is a
  fixed fact the cause could not change (a geometric fact, a prior
  record).
- The text must deal with the cause as written: all of it, including who
  did what. A text that talks about a softer or nearby version of the
  cause is wrong.
- **Screening off:** with the cause settled, true or false, the text must
  not make the outcome depend on any other claim — the cause's own causes
  included. A mechanism that runs through another claim's object, event
  or quantity, or that needs an act another claim states (the cause only
  the opportunity, someone else's act doing the work), carries a link the
  model does not have. The link's own gate never counts: it is about the
  link's mechanism by design.
- Two links into one outcome must not assume opposite things about the
  same unstated fact.

## 6. Strength fidelity

- **Each text conveys its own number.** Read the fuzzy text first without
  looking at the numbers, estimate what it conveys, then compare with
  `numeric`. One step off on the scale is tolerable; two or more is a
  defect. Check:
  - starting-credence texts against credence;
  - each half of each causal link and gate against its factor;
  - each report's text against its factor.
- **Relative order around a claim.** When a claim has several causes, or
  several outcomes, the strongest-numbered link should read strongest. A
  link's strength is the scale word of its stronger half (its larger
  factor or inverse), as the template shows it.
  The claims themselves carry implied strength: an obvious tight pairing
  reads strong whatever the words say. So a weak-numbered link between
  two claims that obviously belong together is a defect, even when its
  text uses the right word.
- **No numbers.** The texts never give digits, odds, percentages or
  multipliers. Nor do they use model vocabulary: node, edge, factor, bits,
  prior, weight.
- **Known, accepted leans** (note them, but don't count them as defects):
  - the same word reads somewhat weaker in a "should it not" half than in
    a "should the cause hold" half;
  - reports read a little strong at the top of the scale;
  - real claim pairs make moderate links read about half a step strong.

## 7. Claims

- One checkable statement about the world, standing alone. No pronouns or
  references that need another claim ("the same office", "that week's
  ledger") unless the referent is the world's common setting.
- **The world, not its records.** A claim states what is so, never where
  it is recorded or how it was measured ("as entered in the keeper's
  log", "as measured in the survey"). The record belongs to the claim's
  report.
- **Neutral on strength.** A claim alone should not tell the reader how
  strongly, or even in which direction, it bears on its neighbours. The
  link texts carry that.
- Not a ruling on the hypothesis or on a neighbour, and not a hedge
  ("it may be that…").
- **Facts, not accounts.** A claim states something that is or happened,
  never what people believe, say, agree or suspect about the case's
  question (testimony, rumour, "the version everyone settled on").
- **No built-in reading.** A claim never says what its fact is a sign of
  or points to ("the scorch mark that shows where the fire began").
- **No borrowed objects.** A claim never takes for granted an object or
  event another claim introduces ("the key recovered from the well" when
  another claim does the recovering). An outcome does not take its own
  cause for granted either ("the repairs carried out during the refit"
  when the cause is that the refit was booked).
- **Same scope as its links.** A cause and its outcome sit at the same
  scale: one shop's opening hours do not act on a city-wide trading ban.
- Distinct from every other claim: no two claims say the same thing, and
  none contradicts another. Any combination of truth values
  the model allows must be a coherent world.

## 8. The case as a whole

- **One world, one era.** Consistent names, places, dates, institutions
  and tone throughout, matching the topic and the hypothesis, and all in
  one period: no object, technique, institution or practice from another
  era (no sonar in a world of sail), and nothing from a different kind of
  case. When the setting names no period, the claims set it.
- **Every branch reads as its own line of inquiry** bearing on the
  hypothesis: causes above it argue it came about, effects below it are
  what would follow if it did. A branch is about subject matter (records,
  places, procedures, events), never a conclusion the judge should draw
  for themselves ("someone was framed").
- **No claim leans on the hypothesis by insinuation.** A claim far from
  the hypothesis must not speak to it directly — mention, presuppose or
  rule on the hypothesis's own act, or read as its motive, plan, payoff
  or preparation — when the case
  connects it to the hypothesis only through other claims: that carries a
  link the model does not have. Judge this with the whole case in view,
  not from the claim alone: a claim whose face value runs against the
  hypothesis but which supports it through the chain the case lays out
  (conservation of energy, read through the gravitational step, for a
  star that heats as it loses energy) is sound.
- **The text does not know the truth.** No text reveals or presumes which
  claims are actually true. Reports state findings, not conclusions about
  the hypothesis.
- **Prose quality:** plain, factual, everyday English — clear, specific,
  readable by a careful lay judge, with no poetic, archaic or figurative
  phrasing and no boilerplate repeated across items. Mechanical template
  sentences are by design; fuzzy texts should not read like templates.
- **Fit to real-world knowledge.** The invented mechanisms are explained
  well enough that a reader does not fight the stated strengths with
  their own knowledge. Judge the case on its own terms first: a mechanism
  is a defect when it contradicts the case, or when it is too thin for a
  reader to accept, not merely because it is unusual.

## 9. By design, not defects

- Every report is on file and is treated as true.
- The template sentences are mechanical, and repeat the scale words.
- Names and institutions are invented, unless they are real places used
  as setting.
- Claims don't announce their strength.
- A report may count against its own claim, and a report "dramatic" or
  stronger against it may come close to denying it.
- The setting line in the hypothesis's text is common ground every text
  may draw on.
- A gate text names the cause whose link it controls, in quotes.

## 10. Items the run flagged itself

Items the decoration run flagged and could not fix carry
`metadata.unresolved`, one line per issue; `qc_report.json` also lists the
run's advisory (unconfirmed) flags, including claim-order inversions,
which the run records by design rather than repairs. Judge them as you
find them, after your blind pass.

## 11. Suggested shape of the review

1. Read the hypothesis and skim every claim. Map the branches and what
   each one is about.
2. Look for anything shared across branches, then within causes of a
   common outcome (§4).
3. Walk every causal link: direction (§5), then strength (§6, blind
   first).
4. Walk every report, gate and definitional part against §3 and §4. Read
   each report's observation with its claim alone first, for direction,
   then with the case, for screening off.
5. Read the case as a whole (§8).
6. Compare your findings with `metadata.unresolved`.

Report each finding with the item, what is wrong, and why it matters to a
judge playing the case.
