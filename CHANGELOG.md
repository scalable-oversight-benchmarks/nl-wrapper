# Changelog

## How versions work

nl-wrapper follows semantic versioning. Its parts are defined by what
changes for someone who uses the package, so the same run settings and
graph give the same kind of output, or don't.

- **MAJOR** (2.0.0): something another tool or a saved file relies on stops
  working. Examples:
  - a run file's shape changes (`qc_report.json`, `review.json`,
    `summary.json`, the issues files, the decorated document);
  - a setting in `run.toml` is renamed or removed;
  - the command line changes;
  - the public Python API changes (`nl_wrapper.runner`, `pipeline.run`);
  - the kind of graph nl-wrapper reads changes.
- **MINOR** (1.1.0): the same settings and graph give a different run. This
  covers:
  - a prompt changes, in wording or in an example;
  - a check's rule, threshold or vote rule changes;
  - a repair, a review action or the review's rules change;
  - a default changes (model, effort, rounds, concurrency);
  - a new feature or setting.

  Old saved files and configs still work.
- **PATCH** (1.0.1): a fix that leaves prompts, checks, defaults and formats
  alone. Examples: a crash, a wrong count in a report, a tool, the tests, the
  docs.

Two rules travel with it:

- **Format versions are separate.** Each output file carries its own
  `format` and `version` stamp (`contracts.py`; `issues.py` for the issues
  files). A stamp changes only when that file's shape changes, and that is
  always a MAJOR release, or MINOR when the change only adds a field that
  older readers can ignore. A package release that changes no file's shape
  leaves every stamp alone.
- **Every run records the version that made it**: `summary.json` and
  `run-config.json` carry `nl_wrapper_version`. Compare runs across a MINOR
  or MAJOR step knowing that the prompts or checks differed.

### Making a release

1. Choose the level by the rules above, and say why in the entry. If a
   change could be read as a patch, the entry says why it isn't.
2. Change the version in `pyproject.toml` and `nl_wrapper/__init__.py`, and
   add the entry here, newest first. `tests/test_version.py` holds the three
   together.
3. Run the full suite, the goldens and lint. A MINOR release that changed
   prompts also reruns `tools/judge_prompt_examples.py` (a dry run first).
4. Commit, then tag the commit: `git tag -a vX.Y.Z -m "nl-wrapper X.Y.Z"`.
   `pytest -m release` checks that the tag points at HEAD and that the
   package files are committed.
5. Push the branch and the tag: `git push && git push origin vX.Y.Z`.

Changes not yet released go under **Unreleased** at the top. A release
turns that heading into its version.

## Unreleased

- Tools (patch): `tools/generate_cg.py` accounts for the two generator
  knobs probability-flow added on 2026-11-14 (`max_weight_bits`,
  `A_target`), both left at pf's defaults: no ceiling on a weight, and
  the tuner's aim, which acts only when `target_A` is set (it is not).
  Nothing the tool generates changes. Before, the guard test that every
  knob is accounted for failed on the new probability-flow; nothing in a
  decoration run uses the generator.

## 1.3.0 (2026-11-14)

A MINOR release: prompts, rules, votes and defaults changed, and the run
files only gained fields (`summary.json`: `from`, `review.cold_read_failed`,
`review.error`; `run-config.json`: `graph_sha256`, `launches`). Three
changes could be read as breaking and are not counted so, because what
they replace was a wrong result or a crash: a run whose review call failed
ends `failed` where it ended `ok`; a resume into a folder that holds
another graph file's run is refused where it mixed two runs; and the
command line refuses a Python whose default text encoding is not UTF-8,
where it crashed on its first log line. It is the version the 60 graphs of
benchmark-1 v2.7 are decorated with. The live prompt-example check was run
on 2026-11-14 and its five flagged examples reworded (below); after the
rewording the changed examples and every definition example were read
again live, the other pairs were not.

- Prompt examples (minor, prompt changes; the live example check of
  2026-11-14): five examples that a judged check flagged are reworded,
  and each now passes every check it meets on live readings.
  - The claim writer's INDEPENDENT CAUSES example: the factor of another
    kind is "The mint-master's patent paid him a fee on every coin the
    mint struck" (was a share in a trading syndicate, whose pull toward
    debasing needed a fact no claim stated).
  - Its NO CAUSAL TAILS example: the tail is "which is how the spring
    campaign was paid for" (was the covert alliance, which the war fund
    was never said to pay for).
  - The claim writer's AND-definition example: the parts are "The wharf
    crane's working day began at first light" and "... ended at the noon
    bell" (they named the crane's driver, an agent the whole does not
    need: one reading in three called a part not necessary).
  - Rubric B3's narrowed gate: a spillway under "the spring thaw raised
    the river at the corn mill" (was a smoke bylaw on steam engines under
    "the mill owner bought a steam engine", which puts the owner off
    buying, so the gate bore on its own link's cause).
  - Stage 1's worked plan: the entry that reaches the hypothesis only
    through the night watch's beat is "The assize judges lodged at the
    Crown inn on the market square in regatta week" (was the watchmen
    called as jurors, which thins the watch whatever its beat).
- Stage 1 (minor): its definition check on a hypothesis that is a
  definition's whole is given the case's setting, as stage 2's is
  (`check_plan(world=)`). With none, the judge read a part that omits a
  detail of the whole (a year) as true of another year.
- `tools/judge_prompt_examples.py` (patch): a definition example is
  judged in a built setting (one episode), since the definition check now
  reads claims in their case (D-227); and the register's two crane parts
  pointed at a whole the prompt no longer shows.
- Topic bank (minor, a new topic): `tessaly-barge-rally` ("The Greywater
  crew took the closed Blackfen drain to shorten a stage of the Tessaly
  barge rally"), a contest that runs in stages, for the benchmark graph
  that `lirren-regatta` did not fit (a chain of five; the regatta's story
  does not run in steps). `lirren-regatta` stays in the bank.
- Review rubric (minor, a prompt change, D-230): the rubric's rule for a
  starting credence now states the design: a cause or part that has not
  been revealed is counted as likely as not, never at its own starting
  credence, and the judge is told so. It had said the opposite ("its
  causes counted at their own background chance"). A definition's whole
  therefore starts where its rule and its number of parts put it, and
  the rubric says the difference from what its parts' own starting
  credences would suggest is never a finding (the contradiction rule
  says so too). On two runs of one graph the reviewer had filed that
  difference as a major finding in every round, and no edit could
  answer it. The starting-text writer is unchanged.
- Definition check (minor, a vote rule changes, D-229): a first
  judgment that raises nothing is read a second time; what the second
  raises is confirmed, or not, by a third (`qc.majority(...,
  reread_pass=True)`, `qc.lead_verdict`). Before, one passing judgment
  ended the check. On the first hand-over run a definition that the
  same instructions flagged in three test readings of three passed on
  its one reading, and the review found it critical. Measured on 151
  saved judgments: about 6% of passes would draw a flag on a second
  reading, for 0.74 more readings a judgment (about 3 calls for a graph
  with definitions). No other check's vote changes.
- Review (minor, a default changes, D-228): `stage3.rounds` is 2 again
  (it was 3 since D-222). Over the six reviews run with three rounds (the
  single-graph test and the five of the first hand-over run), a second
  round shipped a better case in five and a third in three, each time
  with one open major finding fewer; the third round took about a fifth
  of the review's calls, and each round adds to how far the review moves
  the hypothesis. `stage3.rounds = 3` still runs a third.
- Definition check (minor, a prompt change, D-227): its judge is given
  the case's setting and the question in dispute after its instructions,
  and told that a way for the whole to be true or false that the setting
  or the question in dispute supplies, and that does not run through the
  parts, counts. Before, it read the whole and its parts alone: on the
  first hand-over run it passed two definitions the review found
  critical, because the other way for the whole to hold was the case's
  own hypothesis, which it was never shown. Stage 2's definition gate and
  the review's re-check of a rewritten definition both use it; the
  check's fingerprint now holds the setting and the hypothesis's claim.
- Run files and the roll-up (minor, small fixes from the same run):
  - `run-config.json` keeps `launches`, one row for every launch into
    the folder (when, start and end point, `from`, settings digest,
    backend). Its other fields are still the latest launch's. Before, a
    second launch wrote over the only record of where a review-only run
    had read its stage 2.
  - The issues files' label for a minor issue reads "Does not change the
    conclusion: a real defect a careful judge can work around." It read
    "Clarity only: …", which a reader of the first hand-over run took for
    a kind of defect (text overstating a strength) rather than a
    severity.
  - `tools/rollup.py` counts a graph's calls from the launcher's
    `usage.json` when there is one (every call in the log, every launch
    together); `summary.json`'s `calls` is the last launch's only.
- Review (minor, a rule and the rubric change, D-226): a minor
  finding's one-step shift (D-224) is refused when it would move the
  hypothesis by more than half a bit once every item is revealed
  (`MINOR_MAX_BITS` = 0.5); the text is then fitted to the number, as
  for an edit over the review's 1.5-bit total. A unit with a critical or
  major finding's number edit is held to the total alone. On the first
  five-graph run with D-224, one minor finding's shift of a report (about
  1/50 to about 1/11) took a hypothesis from 0.695 to 0.586, out of the
  range it was built for. The reviewer's note on legal edits and rubric
  B3 say so.
- Runner (minor, fixes from the first run on another machine, Windows,
  2026-11-13):
  - **A review that gave no result fails the run.** When the review call
    failed after every retry the run still ended `status: "ok"`, with
    green checks and a review of no rounds, and read as a finished graph.
    It now ends `failed` (`runner.ReviewFailed`; `summary.json` keeps
    `review.error`), and starting it again resumes the review.
  - **A round whose cold read after the edits failed is named.**
    `summary.json`'s `review.cold_read_failed` lists the rounds, the log
    has a warning line, and `tools/rollup.py` puts the graph under WORTH A
    LOOK. Before, such a round showed only as `failed` in the rounds
    table of `review-summary.md`.
  - **A run folder is resumed by its own graph file only.**
    `run-config.json` keeps the graph file's hash (`graph_sha256`), and a
    resume into a folder that holds a run of another graph file is
    refused before any call (`runner.check_folder`). Before, the
    checkpoint was matched by claim ids alone: a second version of a
    benchmark graph with the same file name resumed onto the first
    version's texts and judgments. The source folder of a `run.start` is
    matched the same way (by hash; by path for a run-config written
    before).
  - **A run from stage 1 is refused in a folder that holds only a
    review** (a run that started at `stage2.end` from another folder).
    Before, it planned and wrote the case again under that review. A
    run that starts from another folder now names it in `summary.json`
    (`from`).
  - **UTF-8 everywhere.** The command line sets its console streams to
    UTF-8 (a log line with an arrow crashed every graph on a cp1252
    console), and refuses to start when Python's default text encoding
    is not UTF-8, saying to set `PYTHONUTF8=1`: the run files are UTF-8
    and are read and written with the default.
- Review (minor, a fix that can change which round ships, D-225): the
  ledger no longer counts one defect twice when readings name it by
  different items. A finding that matches no record's latest finding now
  joins the record that HELD a finding it is one defect with; before, it
  opened a second record. On a real 5-round review a definition defect
  named by its report in one reading and by its part links in the next
  became two critical records, and the round with fewer open findings
  (1 critical, 0 major) lost to an earlier one (1 critical, 2 major)
  because it was counted as 2 critical. The issues file and the counts in
  `review-summary.json` can differ for a case where this happened.
- Review (minor, a rule and the rubric change, D-224): a MINOR finding
  may take a number edit when it is a `shift_weight` or `shift_report`
  of exactly ONE scale step: a link or a report whose text reads one
  step from its number has the number moved to the step the text
  conveys. Before, every number edit needed a critical or major finding
  and the reviewer recorded these ("no number edit is allowed for a
  minor finding"). A swap, a flip, and a shift of two steps or more
  still need a critical or major finding, and the order of one outcome's
  causes is still a finding only at two or more steps apart. A refused
  minor shift says "a minor finding's shift_weight moves one step only".
  The rubric's B3 and the legality note say the same. Such a shift
  counts against the round's 10 number edits (after every critical and
  major finding's) and against the 1.5 bits the review may move the
  hypothesis. Not yet seen on a run.
- Writers (minor, prompt changes, D-223): the starting-text writer and
  the report writer are told, in their message, when their claim is a
  DEFINITION'S WHOLE, with its rule (all of its parts, or any one) and
  the parts. Neither was told before. The starting-text writer's new
  rule: the reason is how seldom or how often all that the claim names
  comes together, and it gives the claim no term, step, test or
  condition its own words do not state. The report writer's rule on a
  whole's report now says what serves: something that FOLLOWS once the
  whole holds, never a step, test or condition on the way to it. The
  review rubric's line on a whole's report (A6.12) says the same of both
  texts. On a real run a whole's starting text ("strict terms that few
  satisfy") and its report (a bond and an oath, "the steps a moot asks")
  each gave the whole a requirement beyond its parts: a critical finding
  that five review rounds could not mend. Not yet seen on a run.
- Review (minor, a default changes, D-222): `stage3.rounds` defaults to 3
  (was 2). A round that leaves no open critical or major finding still
  ends the review (D-216), so the third round runs only where the second
  left one open; the best round's case still ships (D-174). A review
  that goes to three rounds makes about an eighth more calls than one of
  two. `stage3.rounds = 2` gives the old behaviour.
- Checks (minor, prompt changes, D-221): every stage-2 judge that was
  told to assume "the same regularities as the real world" is now shown
  THE CASE'S SETTING after its instructions and told that the world works
  as the real one does EXCEPT for what the setting says exists or works
  there: the restatement, link-strength (edge), gate-text and
  gate-effect, report-strength (evidence), starting-credence,
  link-consistency, cause-order and unstated-premise judges (the
  mechanism judge already read it). Before, most of them saw the claims
  alone: on a world where hedge-magic is licensed the restatement judge
  ruled that a curse can cause nothing, and stage 2 spent three claim
  passes rewriting sound claims. Those checks' fingerprints now carry
  the setting, so a setting edit by the review judges them again. The
  credence check's case prompt labels the setting THE CASE'S SETTING, as
  the others do.
- Topics (minor): ten bank topics whose hypothesis said what CAUSED
  something ("the withering was caused by the gardener's curse", "the
  frigate ran aground because her chart had been altered") now ask
  whether one named party did the act at the root of it ("the dismissed
  gardener laid a blighting curse on the orchards"). Same ids, same
  worlds: `elmhallow-orchard-curse`, `ketterford-bridge-runes`,
  `kestrels-pride-chart`, `orvane-veilstone`, `saresh-moonmoths`,
  `marigold-skygas`, `fairholt-rain-engine`, `wyvern-bay-glimmerfish`,
  `velloran-wayfinders`, `tarsk-great-glass`. Negated, a cause statement
  has only rival explanations for causes and takes its own cause for
  granted: on a real run two links into such a hypothesis were flagged
  through five claim passes and could not be repaired. A run on one of
  these ten ids gets the new hypothesis.
- Topics (minor): two more bank topics, which said HOW a given event
  came about, ask whether the act was done, so that the negation takes
  nothing for granted. `lisk-barge-squall`: "the squall that sank the
  barge was raised by the banished sea-witch" is now "the banished
  sea-witch called up a squall against the Duke of Lisk's barge".
  `orsk-seer`: "found the stolen chapel silver by true sight" is now
  "saw in a true sighting where the stolen chapel silver lay". Same ids;
  each world sentence now states the event as given (the barge sank;
  she led the wardens to the silver).
- Checks (minor, checks removed, D-220): five zero-call screens that
  never fired on a run are gone: `duplicate` (two claims word for word
  the same), `negation` (a cause nearly its outcome negated), `verdict`
  (a claim worded as a causal ruling), `claim_inference` (a claim that
  says what its fact is a sign of) and `stale_blurb_frames` (a starting
  text quoting an older wording of its claim). In 57 stage-2 reports on
  disk none has a single finding; the judged restatement check covered
  the first two's ground 90 times. `qc_report.json` loses those five
  keys, the issues file's kinds `duplicate_claim`, `inference_in_claim`
  and `empty_starting_credence` go (`verdict_claim` stays: the review's
  findings use it), and five BAD prompt examples that only these screens
  caught are now caught by the judged checks alone.
- Checks (minor, checks removed, D-219): four zero-call outputs that made
  noise and no repair are gone from every run. Counted over the runs on
  disk (57 stage-2 reports, 75 review rounds):
  - the prose warnings (model vocabulary, repeated endings and closings):
    27 warnings, no repair; the reviewer dismissed 17 of the 19 entries
    it was shown;
  - the entity-name warnings (a name in two strands, a name conflict):
    63 warnings, no repair; dismissed 43 of 51 times. The register's
    name notes still reach the coupling and restatement judges as hints;
  - the two variety screens' shared-phrase WARNINGS: 333, nearly all
    scale wording ("so this is unlikely"); the reviewer was shown 110
    folded entries and no edit came of one. Their failures stay (a name
    or source shared across strands: 16 repairs in 8 runs);
  - the screen for a starting-credence text that only states its band: it
    never fired.
  `qc_report.json` loses the keys `blurb_echo`, `entity_names` and
  `prose_warnings`; the review's pipeline entries and the ledger's
  warning notes lose those rows; `nl_wrapper/wordlists/echo_stop.txt` is
  deleted. `qc.model_vocabulary` stays as the prompt examples' screen.
- Tools (patch): `tools/plan_fidelity.py` stops with a plain message when
  the folder holds no stage-2 checkpoint (a review-only run folder),
  where it raised a traceback.
- Docs (patch): the code no longer cites the two internal format
  documents; the
  README says which probability tables a graph may hold: a root's prior,
  an additive (log-odds) table and a logical `and` / `or` definition. A
  graph with any other is refused before any model call, a noisy table
  among them.
- Running (minor, a default changes, D-218): `run.end` defaults to
  `"stage3.end"`: a run ends with the review, at most `stage3.rounds` (2)
  rounds. `run.end = "stage2.end"` stops before it. Before, the review
  was off unless asked for.
- Review (minor, a prompt change, D-217): the rubric's gate steps say what
  to do when a finding puts a gate in question because of another link
  it names, and the gate's fact is sound: that link's account, which
  clashes with the gate, is rewritten (`regen_relation`), as the finding's action or under `also`
  beside an edit of the gate.
- Review (minor, a rule change, D-216): the rounds end after a round that
  leaves no open critical and no open major finding in its ledger
  (unresolved or not re-checked; disputed ones and minors do not keep it
  going), and that round's case ships. A round whose cold read failed
  never ends them, and nothing else does. Before, every review ran to
  its cap (D-173). `stopped` in `review.json` and the summary reads
  "round N left no open critical or major finding". Five of the seven
  mock goldens' reviews now end after round 1.
- Docs (patch): the README's install lines name probability-flow's
  checkout by a placeholder path, not a personal folder, and its version
  as 1.5.x.
- Topics (minor, a new feature): the 60 topics of the 2026-11-12 bank
  join the package's bank, after the first 50 (110 in all; five came
  first: `winter-regent-play`, `orsk-seer`, `arbon-siege-plans`,
  `sedge-vale-millrace`, `bellhouse-fall`), for runs that name them by
  `topic.id`. Which topic goes with which graph is a set file's business. The benchmark recipe (`topic.source = "benchmark"`) keeps
  drawing on the first 50 (`topics.BENCHMARK_TOPICS`), as its setting
  always said, so no graph's recipe topic moves; before, it took the
  index modulo the bank's length.
- Review (minor, a prompt change, D-215): the rubric says that a swap
  exchanges two links and a finding takes one, so causes read out of
  order in a way one swap cannot mend (three causes, each read in
  another's place) get one finding for each swap. Such findings share a
  link, so they were already one unit with the swaps carried out in turn;
  the reviewer was not told. Before, one finding took one swap, a pair
  stayed out of order and the edit gate undid the unit.
- Review and stage 1 (minor, prompt changes and one rule, D-212 to D-214):
  three rulings from the findings audit.
  - Two causes of one outcome whose accounts assume opposite things: the
    rubric's first choice is now to SEPARATE the two mechanisms, so that
    neither account needs the fact (`regen_relation`, the other account
    under `also`), each kept to what its own cause is about. `align_links`
    with its shared fact is the fallback, and the action only when both
    mechanisms need the fact. Before, `align_links` was the only route.
  - A claim rewrite that takes words from ANOTHER claim's report: when a
    reworded claim gains content words that, as the round began, only
    another claim's report used (no claim, the setting or its own report),
    the edit gate asks the confirmers one more finding, "<finding>~", on
    that report and the claim: does the report now show something about
    this claim too. Judged like the report question of D-205. A zero-call
    screen (`review.borrowed_words`) decides whether it is asked: two
    confirmation calls when it is. Before, the check on a claim edit's new
    words read the other claims only.
  - Gate claims: the plan's gate paragraph and the rubric's gate-claim
    test say that it should be plain from the claim how its condition
    changes the way the link's cause acts on the outcome, never gained by
    making the claim bear more directly on the link's cause or outcome.
- Outputs (viewer, patch): a claim's box in the picture shows a PHRASE of
  the claim, on one or two lines: the run of consecutive words that holds
  most of what tells the claim from the others ("air louvres onto the /
  garden were propped open"). Before, it showed up to three loose words in
  the claim's order ("air garden propped"). Both pictures show it (the tree
  picture's boxes grow to fit). No model call writes them and no run file
  changes.
- Review (minor, a rule and a prompt change, D-211): a finding may carry
  further rewrites (`also`), one for each other text it names that
  carries the fault itself: text and report rewrites only
  (`regen_relation`, `regen_gate_text`, `regen_part_text`,
  `regen_credence`, `regen_report_effect`, `regen_observation`), each held
  to its own legality and the round's limits. They are carried out in one
  unit with the finding's chosen edit, stay together when a failed unit is
  split, and the edit gate judges the finding once. The rubric asks for
  the smallest set of edits that clears all the findings, or the most.
  Before, a finding took one action: one that named several texts had one
  mended and the edit undone because the others still carried the fault
  (12 units undone in three reviews, about three failed for good each).
  The reviewer's answer gains the field `also` (an empty list when not
  used); a unit's record names each of its findings once.
- Tools (patch): `tools/rollup.py <folders> [--max-major N] [--json out]`
  makes one table over a set's run folders: whether each graph finished,
  its issues by severity, calls and minutes, each review round's confirmed
  majors, and how far the review moved the hypothesis's fully revealed
  probability against the range the benchmark built the graph for. It
  ends with the graphs worth a look (not finished, an internal error, a
  failed check, a critical issue, a hypothesis that crossed one half or
  left its range). No model call.
- Review (minor, a rule and a prompt change, D-210): `add_edge` may join
  the hypothesis and a claim of a main branch, for a critical or major
  finding, with every other rule of a new link in place (no cycle, an
  outcome with causes of its own, never a definition's whole, the 1.5-bit
  limit on how far the review moves the hypothesis). Never a claim inside
  a gate's side branch. An insinuation finding, recorded only until now
  (D-56), may take that one edit and no other. The hypothesis's own
  starting text is still never rewritten. Before, no link could be added
  at the hypothesis at all.
- Review (minor, a prompt change, D-209): the rubric tells the editor to
  choose the edit that mends the most findings with the fewest changed
  words: findings that share a source (one clause of a gate's claim, one
  link's account, one report) take the same action on the same item and
  are carried out as one edit; where a finding names several texts, the
  edit goes to the one that carries the fault at its source. Before, the
  rubric gave an order of preference by kind of edit and one action a
  finding, and a finding naming three links had one of them rewritten and
  the edit undone because the other two still carried the fault.
- Review and stage 2 (minor, two prompt changes, D-208):
  - a text the reviewer asks to have rewritten (a link's account, a
    gate's text, a part's text, a starting-credence text) goes to its
    writer with the instruction to make the smallest change: keep the
    previous text word for word and change only the words at fault, and
    write it anew only where the whole of it is at fault. The writer was
    already shown the text as it stands and nothing told it to keep the
    rest. In the findings audit the fixes the user named were deletions
    of a few words.
  - the report writer is told that the report on a definition's whole
    reads on the whole and never names or lists its parts, as the rubric
    now requires (D-206).
- Internal (patch, a move): the claim-edit actions have one name,
  `review.catalogue.CLAIM_REWRITES`; `review.claims.CLAIM_EDITS`, the
  same three under a second name, is gone (`nl_wrapper.review` no longer
  exports it).
- Review (minor, a vote rule): the confirmation asks a third judgment
  whenever its first two differ, on whether the finding is real OR on its
  severity, and takes the middle of the three on the scale not real,
  minor, major, critical (`qc.graded`, D-207). Before, a third came only
  on a "real" split, and two confirming judges who differed on severity
  gave the harsher (ruling Q14b), so one judge of three could make a
  major. On the user's 41 graded findings that rule alone made 5 of 23
  majors under the old wording; a third judgment is asked on 4 to 6 of 42
  findings more than before. The edit gate and the re-checks vote the
  same way (they share the function). The permission check's yes-or-no
  vote is unchanged.
- Review (minor, a prompt change): what "major" means (rubric A5, D-206).
  Major is now a connection that is in the texts' own words (what they
  state or show, read plainly, settles or moves another claim or another
  link's working, with no link or gate to carry it); or a fact a text
  needs that contradicts what another text states or needs; or a strength
  two scale steps or more from its number (an order between two links
  only where they sit two or more steps apart). A text that needs an
  unstated fact which contradicts nothing is minor. Critical's
  contradiction is read as worded: two texts that say opposite things
  about one fact, even where a reader could reconcile them by assuming
  something neither says. Severity never depends on how easy the fix
  would be. The kinds listed under "Major" are major only by that test,
  and a minor is raised only by it. Two rules added with it: a claim or
  link with no date is no finding (a link's arrow carries the order in
  time; rubric A7), and a report on a definition's whole must not name or
  list its parts (A6.12). Why: of 23 findings the judges confirmed as
  major, the user graded 13 as misleading a judge; put to the judges
  again, the new wording lands 26 to 28 of 41 graded findings in the
  user's class, today's 20. Expect fewer majors and more minors than
  before on the same case.
- Review (minor, a new judged question and a prompt change): when an
  edit rewords a claim, the edit gate also puts that claim's REPORT to the
  confirmers, as a problem of the edit's own (D-205): does the observation
  still show something only the claim's earlier wording stated, or does
  the claim now state something the observation does not show. Judged
  like a problem the permission check feared (D-187): not there, the edit
  is kept; critical or major, or made for a minor finding, the edit is
  made once more and then undone; a major traded for a minor, kept and
  recorded on the report and its claim. On the second attempt the report
  is fitted again with what the judges said, and the fitter may let the
  same record show what the claim gained (it could only take words out).
  Two more confirmation calls for each unit that rewords a claim; the
  review file's `gate_checks` gain entries named "<finding>=" with their
  own `items`. Why: of 26 kept claim edits in eleven reviews, 3 kept a
  report showing the old fact (one flagged as a major a reading later)
  and 3 gained words their report did not cover (two later majors).
- Review (minor, a prompt change): the rubric's second step for mending a
  gate claim (D-204) covers a gate text that says more than its claim, as
  well as one that is true to it: where the claim's condition is too weak
  for the gate's change, the claim is mended and its text follows. On the
  rule's test the reviewer read such a gate as a text fault, rewrote the
  text (its check refused it, the fourth time on that gate) and reached
  the claim only as a fallback, too late in the round.
- Review (patch, a fix): a gate-text rewrite named by its gate and the
  gated link's CAUSE is carried out. The action takes the gate and the
  link's outcome; given the cause, it was refused ("no gate n15 on a link
  into n14") and, with no fallback, a confirmed major was recorded
  unedited. A gate sits on one link, so either end names it
  (`review.state.gate_key`).
- Review (minor, a prompt change): the rubric tells the reviewer how to
  mend a gate claim at fault, in order: narrow the fact to what the gated
  link's cause brings; add the few words the gate's change needs when the
  claim only filters where the gate switches off; replace the fact only
  when no narrowing can do it. It uses the test the plan already writes
  gate claims under (the cause's subject gone from the case, the gate's
  fact has nothing left to act on). A critical or major gate finding is
  recorded only after a narrowing was tried and did not hold;
  `replace_fact` comes after a narrowing; a gate text true to its claim
  is left alone and the claim mended. Before, the rubric said to rewrite
  the claim without saying how, and the reviewer recorded 8 of 29 gate
  majors or replaced the fact (D-204). Five examples registered. What
  counts as a gate defect is unchanged.
- Tests (patch, a move): the tests find probability-flow's own examples
  beside its package (`_support.PF_EXAMPLES`), one copy for the two test
  files that read them. One test named them by an absolute path on the
  author's machine and skipped itself everywhere else.
- Numbers (patch, a fix): a factor too small for four decimals keeps its
  digits. A report that cuts its claim's odds 140,000 times over (a
  likelihood of one in a million; benchmark-1 v2.5 has 18 such reports,
  the graphs run before topped out at 14) was printed "multiplied by 0"
  in the case's numeric sentence, and recorded as 0.0 by the report
  check, whose repair then divided by zero and ended the run. The
  sentence now keeps two significant digits below 0.01 and drops the
  decimals from 1000 up; the record keeps four significant digits. The
  repair line says "an overwhelming factor". Numbers every earlier case
  showed print as before.
- Tools (patch): `tools/judge_prompt_examples.py` plans the four checks
  stage 2 gained after the tool was built, wherever an example's case
  meets them in a run: the hypothesis tie (3 examples), the unstated
  premise (13), the cause order and the gate strand (none today: no
  registered example gives two causes unequal strengths, or a gate a
  claim behind it; the plan says so). The live check's plan goes from 170
  pairs to 186. No prompt changes.
- Outputs (viewer, patch): a claim's box in the picture shows its id and
  a few of its own words (`cg_tree.short_labels`: the three words the
  fewest other claims use, in the order the claim says them), in
  `viewer.html` and `final-viewer.html`, the tree picture and the plain
  one. Before, a box showed the id alone (D-191's "not done"). No model
  call writes them, and no run file changes.
- Internal (patch, a move): `norm_item` (one spelling for a link a finding
  names) lives in `nl_wrapper.issues`, where the ledger and the review's
  report both read it; the ledger no longer imports it late from the
  review package. `nl_wrapper.review` no longer exports it.
- Review (minor, a prompt change): a minor finding may take a claim
  rewrite, a definition-member rewrite or a report rewrite, held to the
  same checks as any other finding's (D-203). Before, its claim edit
  could only remove words and it could take no report rewrite; that rule
  and its code are gone (the "remove" claim-edit mode, the refusal of an
  edit that brought in words). The setting sentence, a fact replacement,
  numbers and structure still need a critical or major finding. The
  rubric's restricted-edits passage and its `rewrite_claim` row say so.
  Over ten review rounds on two graphs the reviewer used this for 18 of
  100 minor findings, 10 edits were kept, and no later confirmed finding
  quoted anything they wrote.
- Review (minor, a prompt change): after a claim is reworded, the link,
  gate and part texts at it are fitted, not written from scratch: each
  writer is shown its text as it stands and told to change only what the
  claim's new wording requires, with the words the claim lost (D-202;
  D-119 had left this one case without the previous text). A replaced
  fact still gets new texts. On two 5-round reviews fitted texts kept
  more of their wording, and nothing got worse; the gain is small.
- Review (minor): an edit that left its finding standing always gets its
  second attempt. 1.2.0 skipped it when the edit had changed none of the
  texts its finding names (D-194); that test called a gate-text rewrite
  a miss for a finding naming the gate claim and its link (nested-1008),
  and the user dropped it (2026-11-11) rather than widen it. The reviewer
  is no longer told of that reason. With this entry the next release is
  1.3.0.
- Usage (patch, a fix): a step counts its own calls. Each step measured
  itself by two readings of the client's whole total, so calls made by
  work running beside it were counted as its own: the review's sweep took
  the cold review's calls (an end-of-phase `calls` of 2 for 1, about one
  mock run in ten). Every `util.ThreadPool` task now has a usage count of
  its own, its sub-tasks included; `client.usage_here()` reads it, and
  the stage-2 passes and the review's rounds measure with it. A client
  counts through `LLMClient.count`, the one place usage is added (the
  harness's client too: claude-code-harness needs its matching commit).
  `usage_total()` and the run's totals are unchanged.
- Review (patch, a fix): an edit gate's verdict and the shipped case's
  re-check reach the ledger record of the finding they judged. A verdict
  joined the FIRST record it could be one defect with; when a later
  reading had widened an earlier record to hold the same item, that
  record took the verdict, and the finding it was made for ended "not
  re-checked" though it had been judged gone twice (nested-1008,
  2026-11-11). Every sighting now joins the record that holds that very
  finding (its items and its words); else the one whose finding now
  names exactly its items; else one that held such a finding earlier;
  else the first as before. (The first build went by items alone, and a
  re-check still reached an older record that had once held a finding on
  the same items: the same case's 5-round review.) On the four 1.2.0
  reviews this changes three ledgers: the not-re-checked issue is fixed,
  one record that had gathered findings on two links is two records, one
  a link, and one finding moves to the record that names exactly its
  link.

## 1.2.0 (2026-11-11)

The user's ruling, 2026-11-10: this release is 1.2.0 though the issues
file's shape changes, and files of earlier versions are not kept loading
(new runs are generated instead).

- Tools (patch): `tools/generate_cg.py` accounts for the seven generator
  knobs probability-flow 1.5.0 added, all left at pf's defaults: the
  start and posterior tuning (`target_start`, `target_A` and their four
  settings) stays off, and `co_constituent_links` stays
  "no_constitutive". Nothing the tool generates changes.
- Review (minor, a fix): when the sweep asks a failed judge call once
  more (D-179) and the second try CONFIRMS a flag of a recorded check
  (cause order, the unstated premise), the flag is kept. Those checks
  mark every flag advisory, and the one-item judgment dropped anything
  advisory, so the item read as judged clean. An unconfirmed flag is
  still no finding.
- Review (minor): a claim rewrite is also held to the hypothesis-tie
  check, so a rewrite that newly ties its claim to the question in
  dispute fails as it did under the ties judgment. Stage 2 keeps that
  question out of the isolation check (D-168), so D-193's first build
  left it to the round's sweep.
- Outputs (viewer): in `final-viewer.html` an item's description is one
  box with a switch, Numeric / Template / Fuzzy: the same statement with
  exact numbers, with the scale's standard words, and as the case tells
  it. The choice holds from item to item. The first 1.2.0 build stacked
  the template and the written text and put the numbers in a section of
  their own, which read as three different things (D-199).
- Stage 1 (minor): a strand the shape audit flags as one object is
  rethought by three shape replans made side by side, each audited
  again; the one that leaves the fewest such strands is the plan
  (`stage1.select.SHAPE_REPLANS`, D-198). It was one replan and one
  re-check. The log says when none cleared it; check 0's `shape` record
  adds `tried` (what each replan left) and `kept`.
- Ledger (minor): two findings of one kind are one defect only when one's
  principal items (links, gates, parts, reports) are all among the
  other's. One shared item, where each names another too, no longer
  joins them (D-197).
- Review (minor): every cold review is two readings made side by side and
  joined into one (D-196). A new call, `review_cold_union`, says which of
  the second reading's findings repeat one of the first's; the others are
  added, and every finding is confirmed as before. About one more reading
  and one small call per cold review (three cold reviews in a two-round
  run). A round's `review.json` records the counts (`cold_readings`).
- Review (minor): a NEW report (`regen_observation`) that passes its own
  check but reads at another step of its direction is kept, and its
  number moves to that step (D-195). For a critical or major finding with
  a legal step to move to, the unit fails with no second attempt and the
  finding goes to a `shift_report` to the step read, which writes the
  strength sentence under the kept report. Any other miss still gets the
  writer's one more attempt.
- Review (minor, contract): the next round's reviewer is told that an
  edit an earlier round tried and could not carry out may be proposed
  again (its writer reads what the failed attempt wrote and why it
  failed), and to propose an edit that changes the finding's texts where
  the last one changed none of them. A refused edit is still proposed
  again only if the case has changed (D-194).
- Review (minor): two changes to an edit's second chances (D-194).
  - What a failed edit's last attempt wrote, and what was wrong with it,
    is kept (`History.failed_writes`) and told to the writer of the same
    edit in a later round, on its first attempt there.
  - No second attempt in the round when the edit gate finds the finding
    still standing and the edit changed none of the texts the finding
    names: the same edit cannot reach the defect. The failure's reason
    says so; the finding's fallback edit runs as before.
- Review (minor, a fix): a unit undone after its SECOND attempt is fully
  undone. Restoring a snapshot handed the snapshot's own tables to the
  live case, so the second attempt wrote into the snapshot and the second
  undo put its texts back: a failed second attempt's link, credence,
  report, gate and part texts stayed in the case, with no edit on record
  (claim texts were always put back). On the first 1.2.0 runs three
  shipped texts came from such attempts: nested's report n12-ve;
  connected's gate text n7|n6->n5 and link n6->n2. A kept second attempt
  would also have recorded an empty text change. `Decoration.restore`
  now copies from the snapshot.
- Internal (patch): `qc.chain_marks` is removed with the ties question it
  served.
- Review (minor, contract): the claim-edit judge is asked only what kind
  of edit a rewrite is (removal, substitution, addition) and no longer
  for the claims its new words tie it to; it is no longer shown the
  case's other claims. `ClaimEditCheck.ties` is gone (D-193).
- Review (minor): a claim rewrite that brought in words is judged by stage
  2's isolation check on the rewritten claim, and fails only on a claim it
  informs now and did not when the round began (D-193). The claim-edit
  judge's own list of ties no longer fails a rewrite; its kind is still
  recorded. An edit's record names what the claim already informed
  (`claim_checks[x].informs`).
- Ledger (minor): three faults the first 1.2.0 runs showed.
  - A check's record that two review findings join keeps both findings'
    attempts; the second had replaced the first's, so an edit the gate
    judged fixed was labelled "edited; not judged since".
  - Two review findings are joined only by the ledger's own stricter
    match, never again through a check's looser one.
  - An edit whose finding has no record of its own (it names no item, as a
    setting edit) is labelled by the gate's verdict.
- Review (minor, contract): a reason in the next round's reviewer's
  message is cut at 260 characters (was 160). The judges' one-sentence
  reasons ran to a median of about 170 and at most 259 on the first runs.

- Outputs (run files, viewer): the outsider's viewer and its files are
  cleaned up for a reader who knows nothing of the pipeline (D-191).
  - `final-viewer.html` is its own mode of the viewer (`viewer/outsider.py`),
    built from the final graph, the issues file and the ledger alone. It
    speaks only their words (unresolved, disputed, not re-checked, not
    judged; critical, major, minor): no check names, "QC", pf or
    decoration field names. Each item shows its text as written, the same
    in numbers, what it connects to, what the review changed about it and
    the issues on it.
  - Its issue list is folded by status and then by impact: a fold for
    unresolved and one for disputed (and for not re-checked or not judged
    only when they hold an issue), each with a fold for critical, major
    and minor ("not graded" too when no review graded the file); then what
    the words mean. What the review fixed or dismissed is not shown: it
    is the ledger's, not an outsider's. Every
    issue carries its id (I1 …) and, from the ledger, who judged it and
    what was tried. The header button gives the counts by status, with no
    alarm.
  - Both viewers: hovering an item says what its id stands for; the page
    holds at narrow widths; the picker no longer pushes the panel away.
  - The internal viewer's status words follow the issues file and the
    ledger: "dismissed" (was "unconfirmed"), "not judged" (was "judge
    error").
  - "not re-checked" is spelled so in every `.md` (was "not rechecked").
  - `final-graph.json` gains `metadata.decorated_by`: the tool, its
    version and the name of its issues file.
  - `viewer.issues_from_file` is gone (`viewer.final_issues` replaces it).

- Review (minor, contract): two rubric lines.
  - A6.7: two links are in an order only when their scale words sit two or
    more steps apart (D-192; a first version said 1.37 times, D-190).
  - A gate claim at fault whose gate has claims of its own behind it takes
    `rewrite_claim`; that the rewrite carries the gate's own links with it
    is no reason to record the finding (nested-1008: recorded in both
    rounds as "replace_fact is unavailable").

- Stage 2 (minor): the cause-order check ranks two causes only when their
  links are TWO or more strength bands apart (`qc.CAUSE_ORDER_GAP` 2, was
  1; D-192). A judge always reads a link's text with its claims, so an
  order read from the claims alone counts only where it clashes hard with
  the graph. (A first version, D-190, kept the one-band gap and added a
  1.37 factor ratio; two bands apart is never under 1.45, so the ratio is
  gone.) The check's outcomes now follow the numbers as they stand.
- Review (minor): the sweep carries a check's old flag only while the
  item's inputs stand (D-192). An item that changed and that its check did
  not judge again lost nothing before: two cause-order flags made before
  the review moved the weights shipped as disputed major issues.

- Review (minor): a reworded claim's report that misses its number is
  written anew (D-189). After a claim or definition rewrite the report was
  only refitted: same source, no new evidence. When the report check then
  reads it off its number, a new report is written once for the claim as
  it now stands, and judged again; only a miss that survives fails the
  edit.

- Review (contract): a line for the report writer, used when a reworded
  claim's kept report no longer reads at its number (`claims.REWORDED_REPORT`,
  D-189). Nothing sends it yet.

- Review (minor): the review's own rewrites are held to their checks, and
  a re-check's judges see the text the finding is about (D-188).
  - A starting-credence text and a gate text the reviewer rewrites are
    judged by the credence and gate-text checks before the edit is kept; a
    new report (`regen_observation`) is also read for its number. A flag
    gives the edit its one more attempt with the check's lines; no verdict
    lets it stand.
  - No text a unit wrote may say near-certainty words under a faint, weak
    or moderate number (the necessity screen, no calls).
  - The re-check's and the edit gate's messages list every text of the
    items a finding names: a claim's starting-credence text beside its
    wording, each gate and part text. A finding on a credence or gate text
    was shown the claim's wording only.

- Review (minor): the permission check warns where it refused (D-187).
  A verdict that the edit "does not fix it" or "creates a new problem" no
  longer refuses the edit. The edit is made: a judge's suggested change
  becomes its rationale (no second asking), the warning goes into its
  writer's note, and the edit gate puts the feared problem to the
  confirmers as a finding on the text the edit wrote. Confirmed critical
  or major, or confirmed at all when the edit's own finding was minor, the
  edit is made once more and then undone ("the edit created a new problem:
  …"). Confirmed minor for a critical or major finding, the edit is kept
  and the minor problem recorded: a record of its own in the ledger and an
  issue in the issues file ("Made by round k's edit for F…"). Still
  refused before it is made: a defect the judges find not real, and a flip
  whose mismatch is not clear.

- Review (contract): a second line for the edit gate's message
  (`prompts.GATE_FEARED_NOTE`): the finding shown is a problem a check
  feared the edit would create, to be judged on the case the edit left.
  The mock answers it "not there". Nothing asks it yet (D-187 follows).

- Review (minor, contract): three prompt fixes.
  - The permission check is told that an edit's rationale is the
    reviewer's sketch, not the text: a writer writes it afterwards and it
    is checked. Its judges had refused edits on the wording of a sketch's
    example ("creates a new problem" was 19 of 26 refusing grounds on 1.1.0).
  - The rubric's editing part cited the cause-order rule as "A7's order";
    it is A6.7.
  - Both readings are told how to spell an item: claim ids, "x->y" links
    and report ids such as "n7-ve". The cold reading had no spelling and
    wrote "n6-n4" and "n16-n16-ve".

- Review (minor): three fixes to edits that were blocked before they ran.
  - The bar on rewriting a link text a second time for a problem that
    persisted is gone (D-186, was D-161). Since the edit gate a failed
    rewrite is undone, so "persisting" is a partial fix, and a second
    rewrite is how it is finished.
  - A failed unit's edits, run one by one, go the heaviest first: the
    gravest finding, then a claim edit before a text edit before a number
    (D-134). A lighter edit that committed first had taken the text a
    critical definition rewrite needed.
  - A permission refusal's suggested change replaces the edit's rationale
    when the edit is asked again (D-127); it was appended, so the judges
    read both wordings.

- Review (minor): a round makes no re-check of its own (D-185). The edit
  gate's verdict is the edit's label and the ledger's judgment; a verdict
  made before a later edit of the same round touched what the finding
  rests on is kept as a judgment of an earlier text (a finding judged fixed
  stays fixed, a partial fix waits for the shipped case's re-check). Gone:
  the round-end re-check calls and the `rechecked` entry of a round's saved
  progress. The shipped case's re-check after the last round is unchanged.
  In the ledger a gate verdict reads "the judges of round k's edit".

- Review (minor): the edit gate (D-184). An edit is judged before it is
  kept, and gets one more attempt before it is undone.
  - After a unit's new texts pass their checks, the confirmers judge each
    finding the unit was made for, on the case as the unit leaves it. Gone,
    or real at a lower severity (a partial fix): kept. Still real at its
    severity or above: the unit is undone.
  - Before it is undone for good, a unit with a text edit is made once
    more, its writers told what the first attempt wrote and what was wrong
    with it: the judges' reasons, or the lines of the check its new text
    failed. This now holds for every judged check on a unit's new text (a
    claim rewrite that ties claims together, a link or report that no
    longer reads at its number or direction, a gate that fails, an aligned
    pair that clashes, a setting edit that breaks an item); it was only the
    mechanism and observation checks. A number edit gets its verdict and no
    second attempt.
  - The round's re-check takes the gate's verdict when nothing the finding
    rests on changed later in the round, and asks again only for the rest.
  - A failed edit's reason in the round report can now read "the edit left
    its finding standing: …".

- Review (contract): a new line for the confirmation's message, used when
  an edit's result is judged right after it is made (the edit gate, D-184):
  it says the case shown is the round's starting one and lists the
  finding's items as they now stand and every text and number the round
  has changed so far (`prompts.GATE_NOTE`, `gate_note`). The mock answers
  it "fixed". `review.json` gains `gate_checks`. Nothing asks it yet.

- Review (minor, contract): the confirmation's and the permission check's
  judges give their reason in one sentence of at most 25 words (was one
  paragraph) (D-183). The reason travels to the next round's reviewer, cut
  to 160 characters; measured on 1.1.0 it ran to a median of 776
  characters (confirmation) and 439 (permission).

- Review (minor, contract): the next round's reviewer reads an earlier
  edit's re-check verdict in words: "edited, and judged fixed" (was
  "edited"), "edited, but the problem persists", or "edited; not judged
  since". The refusal of a second link rewrite says the problem "was
  judged still there after the edit" (was "the read after the edits found
  the problem again").

- Review (minor): the re-check is split in two, and its verdict labels
  the edits (D-182).
  - After each round, only the findings that round edited are re-checked
    (it was every open finding near an edit). The verdict is the edit's
    outcome in the round's report and in what the next round's reviewer
    reads: `fixed` (judged gone), `persisting` (still found), or
    `committed` (no verdict). Before, `fixed` meant only that the cold
    reading after the edits did not raise the finding again. The rule
    against rewriting a link text a second time for a problem that
    persisted (D-161) reads the same label, so it now follows the re-check.
  - The other findings an edit left unjudged are re-checked once, on the
    shipped round's case, after the round is chosen. A reading's finding
    whose judges gave no verdict is asked once more there too.
  - The round is chosen counting a finding not yet re-checked as open
    (it was "unsettled"); a round's `open` row counts the same way.
  - A number edit now unsettles the findings around it as a rewrite does:
    a finding's purview holds each item's numbers (D-181). A weight swap or
    a report shift left its finding "unresolved" on the old judgment before.
  - A round's files are written after its re-check (and again on a resume).

- Ledger (run files): each entry of a record's `attempts` gains `finding`,
  the finding's id in that round's report.

- Stage 2 (minor): the final judgment asks a failed judge call once more
  (D-179), each failed item on its own, so a run with no review ships
  `not_judged` only after a second failure. `stage2/phases.py` goes over
  its 820-line ceiling for it (830; the user's OK, 2026-11-10).

- Review (minor, contract): a judgment counts for a case only while the
  finding's whole purview reads the same there (D-181): its items, each of
  their claims' wording, starting-credence text and report, every link,
  gate and part text at those claims, and the setting. A change anywhere
  in it sends the finding to the re-check, whose message now also lists
  the finding's items as they stand. More re-checks a round than D-178
  alone.

- Review (minor, run files): the round that ships is the one its ledger
  leaves least open (D-180): fewest unresolved critical, then major, then
  critical or major still unsettled; ties to the earlier round. It was
  the round whose own cold reading had the fewest confirmed findings. A
  round's row in `review.json` gains `open` (critical, major, unsettled).

- Review (minor): a failed judge call is asked once more (D-179): a
  confirmation (step 1's, the cold reading's, a re-check's), and each item
  a check's call failed on in the sweep, judged again on its own. Only a
  second failure ships as `not_judged`.

- Review (minor, contract): an edited finding is re-checked on the new
  text (D-178). After each round, every open finding whose text the edits
  changed, and that nothing judged since, goes to the confirmers on its
  own, in parallel, its message saying the text was edited (a new line in
  the confirmation's message). Judged gone, it is `fixed` in the ledger and
  leaves the issues file; judged real, it stays unresolved. The round's
  progress saves the verdicts.

- Issues file and ledger (run files; version 2 of `nl-wrapper/issues`, new
  `nl-wrapper/ledger` 1) (D-177). The review gathers every finding of every
  round and of stage 2's checks in a ledger, one record per defect
  (`review/ledger.json`, `ledger.md`), and writes the issues file from it.
  - An issue now has `id`, `kind`, `items`, `summary`, `details`, `impact`
    (was `severity`), `status` and, where needed, `note`. Gone from the
    file: `origin`, `judgments`, `why_open`, `review`, `not_shown`,
    `judgment_rule`, `counts.by_severity` (now `by_impact`).
  - Statuses: `unresolved`, `disputed`, `not_rechecked` (found on a text an
    edit changed since), `not_judged` (a failed judge call, now an issue
    in a stage-2-only file too). Issues are numbered by status, impact,
    then kind; the `.md` lists them the same way.
  - A confirmed finding an earlier round raised stays until its text
    changes; a later round's finding on an unchanged text counts for the
    shipped case; a finding its confirmers rejected is `disputed` when
    more than one judgment calls it a defect, else dismissed (ledger only).
  - `review.json` gains `ledger`. `review_issues.build`, `review_findings`,
    `merge` and `ruled` are gone; `issues.pipeline_findings` is new.
  - Version-1 issues files, and reviews saved before this, are not read.
  - `review.json`'s sweep no longer records each pass's `usage`: the cold
    reading runs beside the sweep, and its calls were counted as the
    sweep's (the count raced).
  - The end-of-run check `confirmed_flags_once` counts stage 2's findings
    themselves; the issues file no longer names a finding's check.

- Review (minor): every finding is confirmed, every round (D-176): minor
  findings and those that propose no edit too, in the round's readings and
  in the cold reading after its edits. One the confirmers do not find real
  is dismissed: never edited, and left out of the issues file (counted in
  `not_shown.unconfirmed_review_findings`). A minor finding in the file now
  carries its confirmation tally. The issues file's `unresolved` text drops
  its sentence on unconfirmed minor findings. MINOR: more confirmation
  calls a round; a saved review still loads.

- Review (patch): `review_ledger`, a draft ledger of findings (D-175): one
  record per defect over every round's readings, with its impact,
  agreement, fix and whether it was read on the shipped text. Nothing in
  a run uses it yet: no output changes.

- Review (minor, run files): the best round's case ships (D-174): the
  round whose cold read left the fewest confirmed critical or major
  findings, ties to the earlier round, with that round's edits, report and
  issues. `review.json` gains `shipped_round` and `later_rounds` (the rounds
  after it); `earlier_rounds` now holds the rounds before it. The summaries
  name the shipped round. MINOR: a review may ship an earlier round's case;
  no file stops working.

- Review (minor): no early stop (D-173). The review runs every one of its
  `stage3.rounds` rounds; it ended early before on a clean cold read, a
  round with no edit, or open findings an earlier round had settled
  (D-160, D-171, both superseded). `review.stop_reason` is gone, and a
  round record's findings no longer carry `deferred`. `stopped` now reads
  the round cap, unless a review call failed. MINOR: reviews run more
  rounds; no file stops working.

- Review (patch, fix): a report edit that names the report variable
  (`n6-ve`) acts on its claim's report instead of being refused as "has no
  report" (nested-1008 I7), and a link spelled with a hyphen (`n6-n4`, as
  connected-1080's cold read wrote them) matches its `n6->n4` everywhere
  items are compared (`norm_item`). Patch: what the review was meant to do.

- Review (patch, fix): the review's saved progress is keyed on the case
  without the pipeline's notes (`metadata.unresolved`), so a note that
  changes no longer orphans finished rounds. A review saved before this
  change does not resume once (its key differs). Patch: no run's output
  changes.

- Checkpoints (minor, run files): a resume judges nothing a finished
  check phase already judged, and the decoration checkpoint keeps the
  entity register (new field `register`; older checkpoints read the
  register again) (D-172). Before, resuming a finished run re-judged its
  residuals and could rewrite their notes in the document. Stage 3's
  rebuilt decoration now restores the register too: its sweep makes one
  register call fewer. MINOR: no file stops working; the review's calls
  change.

- Review (minor): the early stop is strict (D-171). An open critical or
  major finding counts as settled only by an earlier critical or major
  finding on the same items (half the smaller item set) that the round
  refused, failed or recorded for good; an edit the rewrite-once rule
  deferred settles nothing and is no dead end. A round record's findings
  carry `deferred`. MINOR: a review may run more rounds than before.

- Review (patch, fix): a setting edit (`add_setting_fact`, D-162) no
  longer crashes the round. It marked itself edited with a one-part key,
  and annotating the round's document unpacked every key as (kind, item).
  Seen on its first real use, nested-1008's round 2 (2026-11-10).

- Checkpoints (patch): a checkpoint written before D-166 (1.0.0's two
  judgment maps) no longer has its judgments read. It still resumes, and
  every item it judged is judged again. `checkpoint.judged_load` takes no
  `seen` argument. Patch: a fresh run, or a resume of a 1.1.0
  checkpoint, is unchanged.

## 1.1.0 (2026-11-10)

The work after the cleanup: new checks and repairs in stages 1 and 2, the
review's edits, and the issues files (the entries below). MINOR: the
same settings and graph give a different run (prompts, checks, repairs
and the review's rules changed), but every saved file, setting,
command and API of 1.0.0 still works. Older checkpoints, topic files and
saved review rounds load; no file's format stamp changed. Before the
release the live example check ran (165 pairs, 1 register fix).

- Tests (patch): the example register gives judges-15 (the whole-crop
  requisition, restatement's worked example 10) its dramatic band. The
  live example check built it at the default moderate band, where the
  restatement rule itself flags a link that all but rules its outcome out
  (NEAR_CERTAIN_BAND). No prompt changes.

- Review (patch, fix): a cold read after a round's edits that fails no
  longer crashes the round (D-169). It is tried twice; if both fail, the
  round records the verdict `failed` (a new value of `review.json`'s
  `cold_verdict`), the stop rule never reads it as a clean case, and the
  next round makes its own cold read. Patch: runs where the read answers
  are unchanged.

- Stage 1 (minor, contract): topics carry no tone (D-167). The `tone`
  field leaves the topic bank (`topics.json`), `Topic`, the oracle mock's
  topic and stage 1's saved state. The planner's system prompt loses its
  TONE line and the sentence saying what TONE is (D-112, retired). No text
  writer saw the tone already (D-77, D-80). Not major: a checkpoint, topic
  file or stage-1 state that still carries `tone` loads as before, the
  field ignored, and no run file's shape changes. `planner_system`,
  `ask_plan` and `select_branch_subtopics` take no tone argument.

- QC (minor, contract): a hypothesis-tie check in the claims phase
  (D-168). Each claim tested against the question in dispute is judged
  every pass, with its own causes held, on just the claim, its causes and
  the hypothesis. A confirmed tie is repaired in the normal rounds,
  rewriting the claim, never the hypothesis.
  - The end-of-phase isolation measure no longer asks those pairs, and
    D-164's end-of-phase repair of them is gone.
  - New check `hyp_tie_gate` (public kind `insinuation`, now marked
    repaired) and call kind `qc_hyp_tie`.
  - Mock graphs: 4–19 more calls, almost all in the first pass.

- Stage 2 (minor, run files): one judgment map (D-166). `Decoration.judged`
  holds each item's last judgment as (fingerprint, passed); `seen` is
  gone. A checkpoint's `judged` rows become [key, fingerprint, passed],
  and its `seen` goes. Older checkpoints and saved review rounds still
  load. A text that passed and then failed on the same inputs is now
  judged again, where before it stayed covered.

- Stage 1 (minor, contract): the planner gets ONE ASSUMPTION PER OUTCOME,
  and the entry audit a fourth question, OPPOSED ASSUMPTIONS (D-165). A
  confirmed flag goes to the replanner against the cause that must
  change. `EntryAudit.opposed` is a new required field. `audit_plan`
  hands its parsing to two helpers and leaves the function ceiling list.

- QC (minor): a confirmed claim-isolation link between a claim and the
  question in dispute is repaired in the claims phase's end-of-phase round
  (D-164), as two claims that cannot both hold already were. The claim is
  rewritten, never the hypothesis. Other isolation findings stay measured.

- Delete (patch): the list of retired checks (`catalogue.RETIRED`:
  `plan_fidelity_gate`, `observation_overlap`) goes, and nothing in the
  pipeline mentions plan fidelity. An older run's report carrying them is
  no longer read correctly. The replay fixtures had those entries stripped
  from their inputs: their issues files are unchanged, and their viewer
  lists lose the two kinds. `tools/plan_fidelity.py` stays, a standalone
  tool on finished runs.

- Review (minor, contract): the next round's editing read and merge get a
  refused edit's suggested change, as "The refusal suggested instead: …",
  cut at 300 characters (D-163). It comes after the refusal reason. To be
  rolled back if the token or time cost is too high.

- Review (minor, contract): minimal setting edits (D-162). A new
  restricted action, `add_setting_fact`, adds one sentence (at most 40
  words) to the case's World line. Every check whose judge reads the
  setting is then judged again: on the mock graphs, the mechanism check on
  every link and the credence check on every claim. If a text that passed
  before now fails, the edit is undone. At most one a round. Era findings
  may take it; insinuation stays record-only. Rubric B1 and B3 and the
  review's output block describe it.

- Run files (minor, contract): `summary.json` lists stage 2's failed
  writes and repairs (`generation_errors`: each `{"stage", "error"}`).
  The run log gets one warning line with their count by stage. Before,
  they reached only qc_report.json (§9). Internal errors stay in
  `internal_errors`.

- Delete (patch): two pieces of old-run compatibility (§9).
  - A decoration checkpoint without `seen` (written before 4abf5a3) no
    longer has its sign-offs stand in. Its items are judged again on
    resume. The same goes for a review round saved without `seen`.
  - `tools/plan_fidelity.py` no longer reads the `root_claim` topic key
    (before the August rename).

- Move (patch): the edit plan's blast radius comes from each claim gate's
  `Check.reads` row in `stage2/table.py`, beside its fingerprint.
  `stage2.ITEM_CLAIMS` in `fixes.py`, a second list of the same read sets,
  is gone (§9).

- Delete (patch): `Check.whole_fp` and `Check.final_fp` are gone. No check
  had a second fingerprint since D-139, so the final judgment and the
  rounds use `Check.fp`. The test that guarded the two staying equal goes
  with them (§9).

- Viewer (minor): the internal QC viewer uses the issues file's statuses
  (§7). A confirmed flag of a check that never repairs, which it showed as
  "measured", is "unresolved", with the issues file's "why open" row. Its
  "unresolved" legend is the file's wording. "unconfirmed" and "judge
  error" stay, worded as what the file leaves out. The outsider viewer's
  "disputed" badge gets its own colour.

- Review (minor): a link text an earlier round rewrote is not rewritten
  again for a problem the read after that edit still found (D-161). Its
  fallback, a claim edit, takes over. The round report's "persisting"
  test reads the cold read's "n5→n3" spelling of links, which before
  always counted as "fixed".

- Review (minor): the early stop matches a finding an earlier round left
  unedited on an item in common, whatever its category, with link
  spellings unified (D-160, [R10]). Before, a finding re-raised under
  another category never matched, so the rule never stopped a run early.

- Fix (minor, contract): `add_edge` into a claim with no causes of its own
  is refused at the pre-screen (D-158). Before, it passed legality and
  failed inside probability-flow when staged. Rubric B3 says so.

- Review (minor, contract): `add_edge` may link a gate claim to or from
  a claim of its own side branch (D-157). Links across a branch's
  boundary stay illegal. Rubric B3 says so.

- Fix (patch, issues file): a stage-2 flag that stage 3 raised after the
  review's edits says what the review did with it (D-156): "the review
  then judged it no defect", "the review agreed it is a defect and did not
  fix it", or, when only the last sweep found it, "no round was left to
  edit it". It adds "on a text the review rewrote" when the review edited
  the item. nested-1008 I6 read "Stage 2's repairs ran out" for a report
  the review itself had written. Findings-list ids are matched as any one
  letter and digits, so the mock runs' stances apply; the stubborn mock
  no longer needs its 7 grading calls (164 -> 157).

- Review (minor): a report the review writes or fits is judged by the
  observation check before the edit is kept (D-155). A flag gets one
  rewrite with the check's feedback, and a flag left fails the unit.
  nested-1008's n11 report restated its claim after the review's rewrite,
  and only the sweep, which never repairs, caught it.

- Review (minor, contract): `regen_credence` is a text edit, like a link
  text or a report's effect sentence (D-154). It takes no restricted slot,
  text edits have no per-round limit, and a finding of any severity may
  use it. It still goes through the permission check, and the
  hypothesis's own text stays off limits. Rubric: "Link-text rewrites"
  becomes "Text rewrites".

- QC (minor, contract): a new claims-phase check, gate strand (D-151).
  For each gated link whose gate has a strand of claims, it asks whether,
  with the gate known either way (holding or not), any strand claim still bears on the
  link by itself. A confirmed finding rewrites that strand claim. New kind
  `gate_strand`, call kind `qc_gate_strand`, schemas `GateStrandVerdict` /
  `StrandClaim`. Mock nested graphs: 4–5 more calls.

- QC (minor): stage 2 repairs gate-alone findings (D-152). The check is
  judged every claim pass instead of once at the end, and a confirmed
  finding rewrites the gate claim, keeping the change it makes. The kind
  `gate_alone` is now marked repaired.

- Review (minor): 7 restricted edits a round, up from 5 (D-153).

- Review (minor, contract): `regen_credence` is allowed for a minor
  `credence_text` finding (D-149, the shelved R6). It is the only
  restricted edit a minor finding may make that adds words. It is still
  within the round's 5 restricted slots and behind the permission check.

- Issues file (minor, contract): the review's minor findings are listed
  (D-150). Each one is `unresolved`, with severity minor and judgments "a
  minor finding, listed as the reviewer raised it (never confirmed)".
  `not_shown.minor_review_findings` is removed. A merged minor finding
  never lowers a severity or turns a dispute into an unresolved issue.
  The replay goldens grow from 13 to 31 issues (Port Eldin) and from 14 to
  29 (Junction 9).

- Review (minor, contract): the claim-edit ties judge is told which other
  claims the case's links reach from the edited claim, and through which
  claims (D-148). A claim reached by a chain, or another effect of one of
  its causes, is marked with its path, and bearing along that path is no
  tie. On the defs-gates runs, three granted rewrites (n16 twice, n7)
  failed for ties along drawn paths.

- Fix (minor, review): the review's findings list told every advisory
  entry "not confirmed by a second reading", including confirmed flags of
  checks that never repair (cause order, unstated premise, isolation, gate
  alone). On nested-1008, the confirmed cause-order flags P7 and P8 reached
  the reviewer that way. They are now tagged "confirmed, recorded for this
  review: stage 2 never repairs it" (ledger status `recorded`).

- QC (minor, contract): the definition check asks whether a part follows
  its whole (D-146). `DefinitionPart.follows` is a new field. A yes is the
  new misfit `follows_whole` ("a step taken because the whole holds"),
  repaired like the other misfits. This is the judge side of D-145.

- QC (minor, contract): a new claims-phase check, unstated premise
  (D-147). For each outcome, one call reads its causes' claims with each
  link's direction and the World line, and asks whether a cause can act
  on the outcome only through a fact neither claim states.
  - It is advisory only: recorded for the review, never repaired.
  - New kind `unstated_premise`, check `premise_gate`, call kind
    `qc_premise`, schemas `PremiseVerdict` / `PremiseLink`.
  - Rubric B1 says to judge it from the claims.
  - Mock runs: about 9 more calls a graph.

- Move (patch): `schemas.py` is now the `schemas/` package, with one
  module per stage: `planning`, `writing`, `judges`, `review`, plus
  `common`. Every name is still imported from `nl_wrapper.schemas`. It had
  reached the 800-line module limit. `issues.describe` hands its isolation
  and definition lines to two helpers and leaves the function-size ceiling
  list.

- Prompts (minor, contract): a definition part is never a step taken
  because its whole holds, meaning no act, decision or record that follows
  once the whole is so (D-145). Every part role in stage 1 (AND and OR)
  says so, and so does the claim writer's AND-part note. On connected-1080,
  n16's part n17 (a committee referral) read as what follows eligibility.

- Review (minor, contract): the confirmers judge a cause order from the
  claims, like the reviewer and stage 2's check (D-144). The claims-only
  rule moved from rubric B1 into A7's "order" bullet, so every Part A
  reader gets it: the confirmers, the cold reads, the permission check and
  the grader. Before, the confirmers judged by the link texts, which track
  the numbers, and rejected every cause-order fix.

- Issues file (minor, contract): no stage-2 issue the review ships is
  ungraded (D-143).
  - The editing review gives a severity with each stance on an automated
    finding (`findings_list[].severity`; a dismissed entry gets the
    severity it would have as a defect).
  - A stage-2 issue still without one gets one grading call after the
    last round (new call kind `review_grade`), saved for resume.
  - `counts.by_severity` no longer has an "ungraded" key. A stage-2-only
    file lists no severity.

- Prompts (minor, contract): every prompt that writes text stays away from
  times and dates (D-142). One rule, FEW TIMES AND DATES, goes to the
  planner, the claim and link writer, the link, gate, report,
  starting-credence and part writers, and the review's minimal-edit
  writer: no year, date, season, month, day, hour or length of time unless
  the fact needs one, and never a new one. It replaces the claim writer's
  "DATED EVENTS — a lean, not a ban" and the planner's "LEAN AWAY FROM
  TEMPORAL STRUCTURE". The cross-strand clause stays in both.
  - The judges were aligned with it. The review's claim rewrites no longer
    add a time. The rubric's report rule drops a time the case never set.
    The Prose rule counts a needless time as a minor finding.
  - The GOOD examples lost their incidental times; the register was
    updated and claims-43 dropped.

- Fix (patch, issues file): a finding that a round fixed and the last cold
  review raised again says so ("Fixed in round k, but the last cold review,
  after the last round's edits, finds it again.") instead of the bare
  "fixed". On connected-1080 I10 and I11 read "why open: fixed".

- Fix (minor, cause order): the cause-order check's fingerprint includes
  the strength band of every link into the outcome, which its judge reads
  (D-141). Before, a number edit left the verdict "current". On
  nested-1008 the review moved n11 → n10 past n9 → n10, the sweep kept
  stage 2's inversion, and the fixed issue shipped as unresolved.

- Review (minor): a rejected finding's fingerprint is what the finding
  reads (D-140):
  - its claims' texts, credence texts and reports;
  - the links between those claims, with their gate texts;
  - the text of the claims in their isolation held sets;
  - the part texts among them.

  D-130's first version also took in every other link at a named claim and
  the texts at those links' far ends. On connected-1080 an unrelated edit
  reset all five repeated rejections every round, so none was carried
  (about 20 confirm calls).

- Reverted (minor): the observation check judges against the whole case in
  the repair rounds again (D-139, reverting D-132's narrower in-round
  fingerprint). On the first two real runs with the narrowing
  (`runs/defs-gates/connected-1080` and `nested-1008`), the final judgment
  re-judged 17–18 reports (36–43 calls) and each run shipped one
  observation finding unrepaired. Both were a verdict flipping on texts
  that hadn't changed (n11 `bears_beyond`, n13 `restates_claim`). The rounds
  would have caught and repaired them. This was the revert condition the
  user set. `Check.whole_fp` remains, unused.

- Input (minor): parts of one definition joined by a causal path, directly
  or through other claims, are no longer an input problem. Stage 1 names
  the link and the definition check reads the path (D-135, D-137), so the
  run neither warns ("cannot be written as a separate fact") nor records
  them in `input_warnings`, and `tools/generate_cg.py` keeps such seeds.
  Still a problem: the hypothesis as a part, and a part that is itself a
  part of another part (`pf_core.definition_problems`, kind
  `nested_parts`, was `linked_parts`; D-138).

- Tests: two more mock golden runs, `connected-definitions` (definition
  parts linked directly and through a connector) and `nested-gates-deep`
  (gates three deep). The fingerprint drift test runs on the
  connected-definitions graph too. It catches a connector claim missing
  from the definition check's read set. Suite about 30 s.

- Definition check (minor; the judge's message): when two parts are
  linked through other claims (a connector), the judge is told the path's
  claims with their text: "Part n5 leads to part n17 in the case through
  n3 ("…")". Those claims join the definition's read set, so a change to
  them re-judges the whole. Stage 1's hypothesis-definition check now also
  re-judges when a shared or connector entry changes (D-137).
  `qc.part_geometry`'s linked pairs gain their middle claims.

- Stage 1 (minor; the planner's slot ROLEs):
  - A definition part that the case links to another part of its
    definition, directly or through other claims (a connector), is told
    "its link with X is the case's own (… acts on …): it is X's reason or
    consequence only by that link". Before, it was told "never X's reason
    or consequence", against the graph. For an OR definition, "tells
    exactly what the whole tells and no more" now adds "beyond the links
    the case draws to and from it" (D-135).
  - A gate nested in another gate's strand gets that strand's rule as well
    as the gate rule. A slot falling under several roles now gets all of
    them (D-136).
  - `examples/connected-definitions-20.causal-graph.json` (benchmark-1
    v2.2 `mediation-1080`) and `examples/nested-gates-deep-20.causal-graph.json`
    (v2.1 `anchor-recent-1008`) hold the two shapes.

- Review (minor): when a unit of two or more edits fails, each edit runs
  again on its own, so one edit's failure no longer undoes the others
  (D-134). An internal error is never split. On G4 5.5 round 1, a sound
  n13→n12 shift failed with the n13 rewrite it was merged with.

- Screen (minor): `prop_variety` leaves out a shared window made only of
  stop words and the hypothesis's and World text's own words ("for the
  Port Eldin"), which is the debate's furniture (D-133). All 5 hits on the
  recent runs were such windows, and one forced a pointless rewrite. A
  shared record or name the topic texts don't carry still fires.

- Default (minor): the review's editing read (`review`), its merge
  (`review_merge`) and the last round's cold review (`review_cold_last`)
  run at medium effort instead of high (D-123). On the 2026-11-09 3-round
  comparison, medium was not measurably worse and spent about 5 min less
  on these calls. `advanced.effort_by_kind` restores high for a run, e.g.
  `{review = "high", review_merge = "high", review_cold_last = "high"}`.
- Fix (minor, review): the text rewrite that keeps a number ("KEEP the
  number…") is tried only when the number edit's unit failed on the
  impact limit (`OverImpact`). Before, any failed number unit got it, and
  its rationale both claimed the hypothesis had moved too far and kept the
  reviewer's "raise it two steps" (G4 5.5 R1 F5).
- Fix (minor, review): an `align_links` unit fails when either rewritten
  account clashes with ANY account at the outcome, not only with its
  partner. On G4 5.5, an alignment at n9 left a new n10/n7 clash that the
  re-check didn't look at.
- Fix (minor, stages 2 and 3): a passage edit that replaces more than the
  allowed share of a claim goes straight to the whole rewrite. Before, it
  was retried once with "change only the words the findings name", and on
  G4 5.5 (`replace_fact` on n4) the squeezed retry spliced fragments of the
  old wording into the new and produced a garbled claim.
- Fix (issues files): a gate finding named by its gate (`g|s->t`) and one
  named by the link it gates (`s->t`) are one issue. On G4 5.5, stage 2's
  gate-alone flag on n4 | n2->n3 and the review's own finding on n2->n3
  shipped as two.
- Fix (minor, review): the `align_links` writer reads each finding's
  feedback once. A finding about both aligned links was in both links'
  notes, so the one call that writes them both showed it twice.
- Issues files: stage 2's findings of one check on one defect (the same
  claim pair judged from each side, as in G4 5.5's n16/n19 and Junction 9's
  n15/n16) are one issue. The one judged on the latest graph is kept: a
  fresh verdict over one the review's sweep carried over.
- Review (minor): when an edit's unit fails, or the permission check
  refuses it, its finding goes to the next edit the reviewer gave (its
  fallback, the gate-text rewrite before a gate deletion), and on through
  every candidate until one commits or none is left (D-124). Before, only
  number and structure edits had alternatives; on G4, n4's failed
  `replace_fact` never tried its gate-text fallback. A proposal-only
  fallback is recorded as a proposal.
- Review (minor): the round-limit slots that the permission check's
  refusals free go to the edits held over the limit, by the same priority.
  Those edits then go through the permission check too (D-125). On G4 5.5
  round 2, a sound n13→n12 shift was held out while refused edits kept
  their slots.
- Review (minor; new writer line `NEW_FACT_REPORT`): after a
  `replace_fact`, the gate claim's report is written anew for the new
  fact, from a source that bears on it. A report the evidence check still
  flags gets one rewrite with the check's own lines before the unit fails
  (D-126). Before, the report was only fitted, never given a new source,
  so on G4 (both models) it kept the replaced fact's evidence and read far
  too weak.
- Review (minor; permission prompt and schema): the permission check may
  name an `amendment`, the change that would make a refused edit
  acceptable. A refused edit with one is asked once more with the
  amendment in its rationale, and a second refusal stands (D-127).
  `review.json`'s saved verdicts gain the optional `amendment` field; the
  format stamp is unchanged, since the contract does not pin verdict
  entries.
- Review (minor; the permission check's input): a claim edit's
  description (`rewrite_claim`, `replace_fact`, `rewrite_definition`) names
  every text written again with it: link accounts, gate texts, part texts,
  starting-credence text, report (D-128). On G4 5.5, both judges refused a
  definition rewrite for texts they thought would stay stale.
- Review (minor; rubric B2): the reviewer's rationale suggests only what
  the checks after it pass (D-129). New words never reuse a place, office,
  date or record of an unlinked claim; a suggested link half never says
  whether the outcome came about; a suggested report source fits the
  report's step. These are the three faults behind G4 5.5's ties-check
  failures and refusals.
- Review (minor): a finding the confirmation step rejected is remembered
  by the claims it names (`review/rejected.py`, D-130). A later round's
  finding on the same claims, in any category, stays rejected with no
  confirmation call while nothing it reads has changed: its claims, their
  credence texts and reports, the links at them with their gate texts and
  far ends, the claims in their isolation held sets, and their
  definitions' part texts. Any change reconfirms it, and one later judged
  real is forgotten. On G4, the same rejected findings were re-confirmed
  every round.

- Tests: `tests/test_architecture.py` holds the package's import layers and
  its size limits (a module at most 800 lines, a function at most 80, with
  today's few over-limit units frozen at their size).
- Docs only: the README's checks table and code map are corrected (a stale
  second copy of the code map is gone), and its Docs section names the
  developer docs. Code comments that cited design notes now point at
  their new places (`docs/ARCHITECTURE.md`, `docs/history/`,
  `docs/stale/`). No behaviour changed.
- Code moved: the API path's structured-reply recovery
  (`repair_structured`, `schema_retry_line`) leaves `client.py` for its own
  module, `nl_wrapper/salvage.py`. `client.py` now fits the 800-line limit.
  No behaviour changed.
- Fix (API path): a structured reply that is one bare item, where the
  schema's only field is a list, is wrapped in that list instead of
  failing. On the G4 run a starting-credence call answered a bare
  `{node_id, blurb}` four times and the writer fell back to its default
  text. The harness has the same fix for claude-code runs.
- Review (minor: the next round reads it): a refused edit's reason now
  opens with why the permission check refused it ("permission refused (the
  edit creates a new problem): …") and keeps the end of the judge's own
  reason. Before, it was cut at 400 characters from the front, so a refusal
  that opened "The defect is real." read like an approval in `review.md`
  and in the round history.
- Tests: every per-row parametrization is one test per rule that checks
  every row and lists every failing one (1376 collected tests → 530, the
  same 530 test functions, and the same package lines covered).
- Tests pruned, 530 → 364: near-duplicates merged, implementation pins
  (private attributes, spies, literal tables, log lines by index) turned
  into behaviour checks or dropped where the goldens or the prompt
  contracts already hold them, and full runs shared through module-scoped
  fixtures. Every test that guards a ruling or a seen bug keeps its check.
  No package line lost coverage; the suite runs in about 26 s (was 33 s).
  The prompt-contract table gained the rules the deleted prompt-phrase
  tests held.
- **MINOR: the observation-overlap screen is gone** (user decision,
  2026-11-09). The zero-call screen `observation_overlap` (3 shared
  distinctive words and a 0.25 share; it sent reports to repair) repeated
  the observation check's restatement question, which judges every report
  in every text pass. An offline replay over the G2/G4 runs and older ones
  showed the judge passed all 22 first-pass screen hits. Over 380 judged
  reports the judge flagged 8 as restating, and the screen agreed on 1
  (about 10% precision). One rewrite the screen asked for created a
  restatement. Removed: the screen, its catalogue row, its repair route,
  its report key (`final.observation_overlap` and its pass and phase
  entries), its constants, its stop list (`wordlists/overlap_stop.txt`),
  the helpers only it used (`qc.content_words`, `qc.named_words`) and its
  tests. The observation check is unchanged. MINOR, not MAJOR: no file
  changes shape and no stamp moves. `qc_report.final` holds one key per
  check of the catalogue, and the catalogue has one check fewer. The issues
  files keep the kind `report_restates_claim`, which the observation check
  reports. An older run's report that carries the key still loads: the
  check is in `catalogue.RETIRED`, so the issues files skip it (as they do
  `plan_fidelity_gate`) and the QC viewer lists it under its key. The
  removed `qc` names are internal, not the public API.
- **MINOR: the observation check re-judges only changed reports in the
  repair rounds** (user decision, 2026-11-09). Until now a report was
  re-judged whenever any claim or any report of the case changed, so every
  text pass re-judged all of them (about 19) though only 4 or 5 had
  changed. On the G4 5.5 run that was 21, 21, 23 and 19 calls over 4
  passes, about 45 wasted calls a run. The extra judgments only flipped
  borderline `restates_claim` verdicts on unchanged reports, and never
  found a whole-case kind. In the rounds a report is now re-judged when
  its own source or observation, its claim, or a claim linked to it
  changes. A report that is re-judged is still judged against the whole
  case. Stage 2's final judgment, and stage 3's sweep, still hold every
  report to the whole case: a report judged before another report's
  rewrite is re-judged there once. The final judgment cannot repair, so a
  whole-case finding on an unchanged report (a shared source, a
  presupposition, a report reaching another claim) that the rounds used to
  repair now ships as a final-pass issue. MINOR: the same run makes fewer
  calls and can end differently; no file changes shape. **Revert
  condition (the user's):** go back to the whole-case fingerprint in the
  rounds if final-pass findings start turning up that aren't getting
  repaired. The revert is one line: the observation row's `fp` in
  `stage2/table.py` becomes its `whole_fp`.

## 1.0.0 (2026-11-07)

The first stable release: the end of the cleanup that started on
2026-11-05. It is MAJOR because nothing written for 0.1.0 is promised to
work. 0.1.0 was the pre-causal-graph line (argument graphs, Bayesian-network
lowering), and this is the first version that commits to the rules above.

**What 1.0.0 is**
- **Its input** is a probability-flow 1.x causal graph: claims, causal
  links with two odds factors, gates, AND/OR definitions, and one report per
  claim. The output is the decorated document, its QC report, the issues
  files and the viewers.
- **Three stages**, run by `nl-wrapper run.toml` (the README's user
  guide):
  - stage 1 plans the debate;
  - stage 2 writes and checks every text;
  - stage 3 is the whole-graph review.
- **The package layout:**
  - `stage1/`, `stage2/`, `qc/`, `review/`, `annotate/` and `reasons/`;
  - `viewer/` and `causal_graph/`;
  - one catalogue of checks.
- **Backends:**
  - `mock` (the library's default; offline);
  - `api`;
  - `claude-code`, through claude-code-harness.
- **Default models:** claude-opus-5-5, falling back to claude-sonnet-5-5.

**Formats at 1.0.0:** `qc_report.json` is `nl-wrapper/qc-report` v1, and
`review.json` is `nl-wrapper/review` v1. The issues files carry their own
stamp.

**The prompts at 1.0.0** come out of the cleanup's full review (G9):
- every prompt read for contradictions, terms and dead rules;
- 31 rulings applied (decisions D-88 to D-121);
- the five largest prompts trimmed;
- every example in a prompt registered in `tests/data/prompt_examples.json`.
  The GOOD examples pass every zero-call screen (`tests/test_prompt_examples.py`)
  and the live judges (`tools/judge_prompt_examples.py`).

**Behaviour new since the 0.x line**, among others:
- a judge's answer is never read as a pass when it was cut off;
- a judgment already made on an identical prompt is reused within a run;
- the end-of-run checks are recorded in `summary.json`;
- a programming error is recorded rather than shown as a judge error;
- writers see their previous text, and repair feedback names no numbers.

Runs from before 1.0.0 have no `nl_wrapper_version` in their
`summary.json`.
