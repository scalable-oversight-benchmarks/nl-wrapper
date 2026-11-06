# nl-wrapper

Turns a **probability-flow causal-graph document** into a **case file a
reader can play**: every claim gets a one-line proposition, and every number
in the graph gets plain-English text that conveys it without stating it.
Every text is checked by deterministic screens and by blind LLM judges, and
repaired until it reads right.

```
gen-142.causal-graph.json  ──▶  decorated-causal-graph.json   the input document, decorated
(probability-flow 1.4)          qc_report.json                what was checked, repaired, left open
                                causal-graph.png, viewer.html the picture and the interactive viewer
```

The decorated document is what the reveal game reads: claims are revealed
one at a time with their reports, and a judge has to reach the model's
answer from the text alone.

A run has three stages: **stage 1** plans the case, **stage 2** (the main
pipeline) writes every text and checks and repairs it, and **stage 3**, the
optional **whole-graph review** (`run.end = "stage3.end"`), reads the finished case as a
whole, fixes what it can (fitting numbers to the text first), and re-checks
the result ([below](#whole-graph-review)).

---

## Contents

- [Quick start](#quick-start)
- [Input](#input)
- [What gets written](#what-gets-written)
- [The numbers and the words](#the-numbers-and-the-words)
- [How decoration runs](#how-decoration-runs)
- [Quality control](#quality-control)
- [Whole-graph review](#whole-graph-review)
- [Command line](#command-line)
- [Models and providers](#models-and-providers)
- [Decorating many graphs](#decorating-many-graphs)
- [Tools](#tools)
- [Code map](#code-map)
- [Docs](#docs)
- [Tests](#tests)

---

## Quick start

Python ≥ 3.11. probability-flow is used from a local checkout (1.4.x) on
`PYTHONPATH`, not from pip.

```bash
pip install -e .
export PYTHONPATH=~/Claude/probability-flow:.
```

**Offline** — the whole pipeline with no API key; an oracle mock stands in
for the model:

```bash
python -m nl_wrapper examples/run.toml
```

**A real graph.** Generate one with pf's own generator, then decorate it
with a config naming it, its run folder, the debate and the backend:

```bash
python tools/generate_cg.py -o out/gen --seed 7 --preset medium --viewer
python -m nl_wrapper run.toml --set run.graph=out/gen/gen-7.causal-graph.json \
    --set run.backend=api --set 'topic.id="lighthouse-disappearance"' \
    --set run.env_file=/path/to/.env
```

`run.env_file` points at a `KEY=VALUE` file holding `ANTHROPIC_API_KEY`;
it is read for credentials only. `topic.id` names the debate (hypothesis,
world) from the bundled topic bank (`nl_wrapper/stage1/topics.py`, 50 topics graded
by how much real-world knowledge fights the numbers). A run needs one, a
saved plan (`topic.source = "file"`) or the benchmark recipe; under the
mock backend the oracle's own debate stands in. "Running" below has every
setting.

---

## Input

A probability-flow 1.4 causal-graph document (`"format":
"probability-flow/causal-graph"`), as pf's generator or
`CausalGraph.to_json()` writes it:

- **claims**: binary variables; one is the **hypothesis**, the question in
  dispute;
- **causal edges**, with additive weights in bits on the outcome's CPD;
- **gates**: a claim that, while it holds, replaces one causal edge's
  weight;
- **definitional nodes**: constitutive edges with a logical `and` / `or`
  CPD;
- **virtual evidence**: one report per claim (the hypothesis has none).

Before any model call the run refuses what it cannot decorate (no
hypothesis, a non-binary claim, a table CPD over parents, an operator other
than `and` / `or`, categorical evidence) and lists every reason at once.

**Generating graphs.** `tools/generate_cg.py` wraps pf's generator with
presets (`small`, `medium`, `large`) and `--spec` overrides. It skips seeds
whose definitional nodes cannot be written as separate facts: the
hypothesis as one of the parts (a provisional rule), or two parts linked
by a path. `--allow-linked-definitions` keeps them. A document with such a
definition is still decorated, with a warning recorded as `input_warnings`.

---

## What gets written

Everything is written into the input document itself, through pf's own
writer, ids untouched:

| Item | Its text |
|---|---|
| claim | `name` = the proposition; text = its **starting credence** |
| causal edge | two clauses: "Should the cause hold, … Should it not, …" — what the cause turning out true, and false, does to the outcome's odds |
| gate edge | "While the gate holds, should “cause” hold, … Should it not, …" — the link while the gate holds |
| constitutive edge | what the part is a condition for, about that part and the whole only |
| evidence node | `name` = the observation on file; its effect on the claim sits on the claim → evidence edge ("Given this, …") |

Every claim and edge carries `metadata.decorations` with three versions of
its text — `numeric` (the exact numbers, for checking only), `template` (a
fixed sentence with band words), `fuzzy` (the written text) — and a
`description` (template + fuzzy). An item that shipped with an issue the QC
could not fix carries `metadata.unresolved`, one line per issue.

**Output folder** (`-o`). The files named `final-*` are the ones an
outsider is given, and only they carry the word; everything else is the
internal record.

| File | Contents |
|---|---|
| `final-graph.json` | the graph to use: the decorated document, each item an issue names carrying `metadata.issues` (stage 3 writes its own `final-*` in `review/`) |
| `final-issues.json`, `final-issues.md` | what is still wrong with it, for someone running debates or judges on it (`nl_wrapper/issues.py`): every confirmed finding the shipped text still has (`unresolved`, each with why it is still open: the repairs ran out, stage 2's final judgment found it after the last repair, or the check only measures), findings the two stages judged differently (`disputed`, after a review), by group and kind, each with the items it names and their text and a plain summary; unconfirmed flags, entity names and style warnings are left out and counted |
| `final-graph.png`, `final-viewer.html` | pictures of the final graph; the viewer's issue list is final-issues.json |
| `decorated-causal-graph.json` | the decorated document |
| `qc_report.json` | `final` (what ships still flagged), `pass-1` (per check: items checked, failed on the first judgment, left at the end — counts; `--qc-pass1-records` keeps the full first-judgment records), `planning` / `claims` / `texts` (each QC phase's passes: findings, repairs, reverts, changes, residuals), input warnings, spend |
| `causal-graph.png`, `viewer.html` | pf's picture, and the interactive viewer (click any claim, link, gate, part or report for its numbers and its three decorations, and every QC issue that names it; **QC issues** lists every finding and advisory note in `qc_report.json`'s `final` section by kind of check, each kind with what it checks, each issue with its status — unresolved, measured, unconfirmed, judge error — and links to every item it names) |
| `decoration_checkpoint.json` | progress checkpoint (`run.resume`): the topic as soon as stage 1 ends, then every generated text and judgment |
| `stage1_state.json` | stage 1's working state, saved after every planning step, so a resumed run continues a plan it was in the middle of |
| `llm_log.csv` | one row per model call: prompts, output, tokens (with cache reads and writes), timing, and the stage it belongs to; columns a backend may fill besides (`notional_usd`, `effort`, `retries`, `timeouts`, `waited_s`, and `error` on a failed call) |

With stage 3, `decorated-causal-graph.json` and `qc_report.json` stay the
pipeline's own output, and `review/` holds the review's: the
outsider files (`final-graph.json`, `final-issues.json` / `.md`,
`final-graph.png`, `final-viewer.html`) for the reviewed graph, in place of
the pipeline's; the reviewed graph, `reviewed-graph.json`;
`review-summary.json` and `review-summary.md`, our summary of every finding
still standing after the review; and the full record, `review.json` and
`review.md`. The png and the viewer show the reviewed graph
([Whole-graph review](#whole-graph-review)).

---

## The numbers and the words

The numbers are the reveal game's (pf's `probability_flow.reveal`):

- a **claim's starting credence** — what to believe before anything else is
  revealed, its unrevealed causes counted at their implicit prior;
- a **causal edge's two factors** — `up`, what the cause turning out true
  multiplies the outcome's odds by, and `down`, what it turning out false
  does;
- a **gate's** gated pair, the same two factors while the gate holds (a
  gate is assumed off until revealed);
- a **report's** factor: how much likelier the report is if its claim is
  true (every report is on file);
- **definitions**: exact AND / OR, the whole a different fact from its
  parts.

Every number becomes a **band word**:

| Starting credence | Band | | Factor (or its inverse) | Band |
|---|---|---|---|---|
| 0 – 0.15 | very unlikely | | 1 – 1.37 | faint |
| 0.15 – 0.40 | unlikely | | 1.37 – 2.12 | weak |
| 0.40 – 0.60 | an even chance | | 2.12 – 3.46 | moderate |
| 0.60 – 0.85 | likely | | 3.46 – 5.02 | substantial |
| 0.85 – 1 | very likely | | 5.02 – 7.94 | powerful |
| | | | 7.94 – 15.81 | dramatic |
| | | | above 15.81 | overwhelming |

The factor bands were cut from how the production judge reads each word.
Every band word,
its variants and its adverb are **reserved** for their band: a text may
use its own band's words or none, never another band's. No text ever
contains a number, and no writer prompt names one. Writers also see each
link's **implied conditionals** in words ("the outcome is then as likely
as not when the cause turns out true, and very unlikely when it turns out
false"), so they can pick claims that fit the link.

---

## How decoration runs

Stage 1 plans the case; stage 2, the main pipeline, writes it in four
steps (annotation, the claim phase, generation, the text phase); stage 3,
the whole-graph review, is [its own section](#whole-graph-review).

**Stage 1 — plan.** Take the debate (hypothesis, world) from the bank, then
plan the case as a whole in one call: every claim of the graph — a
**slot**, grouped by **strand** and gate strand — gets one entry, the
subject matter its claim will be written from (a strand has no theme of
its own: its slots share only what their links need). The planner
sees each slot's links, its role (what it may carry, and through which
slots it reaches the hypothesis) and what it must tell a reader nothing
about once its causes are known. A **shape audit** first judges each
strand as a whole (one whose entries read a single object); a flagged
strand is rewritten once — every slot of it — and audited again. The **plan check** then judges every slot's
entry against the entries it must stay independent of (one call per slot,
in parallel; each gate is also judged, in a call of its own, against the
outcome of the link it gates: apart from changing how that link's cause
acts, it must not move the outcome by itself), beside an audit of the entries (one pointing at a slot it
is not linked to; a drawn link the two entries do not carry, a gate that
acts on its link's outcome by itself included). Each finding goes to ONE
slot — for a linked pair, the slot the judgments say carries the link;
for a gate and its gated outcome, always the gate —
and a replan rewrites only those slots, each shown the findings it was
part of before; a pair gets at most three rewrites. On the first, a slot
whose findings are all links whose carrying words it holds is EDITED IN
PLACE: the replan returns edits (a passage copied from the entry, and the
words that replace it), applied to the entry; any other slot, or a later
attempt, gets a new entry, free to change the slot's subject. A rewritten slot sees which slots below it pass their check now,
so it keeps what they rest on. Every replan starts from the **incumbent**,
the best plan checked so far (the fewest findings, a pair with the
hypothesis counting double): a check that does not improve on it is
rejected, and only what it teaches about entries the incumbent still has
reaches the next replan, so the incumbent never gets worse. Definitions are
left to the claim phase's definition check. Up to `stage1.replan_rounds`
(default 3) replans; the incumbent is kept, and findings still open
reach the matching claim's writer as plan notes.

**Stage 2 — the main pipeline.**

**Annotation.** One claim per call, one strand at a time: the
hypothesis is given, then the cause strands, then the effect strands, each
gate strand right after the strand whose link it gates. Inside a strand the
claims go from the hypothesis outward — on the cause side each outcome
before its causes, on the effect side each cause before its effects; a
gate after the link it gates; a definition's whole before its parts on the
cause side, after them on the effect side. These dependencies hold across
strands too. Each call sees the whole case written so far, the claim's neighbourhood, its own planned material and plan notes
(never another slot's entry) and which claims share
its strand, and writes the proposition — the planned material's fact, in
its own words — together with the relations of the edges it narrates. A
claim repair goes back to the same planned material where the claim had
drifted from it, and leaves it only when the finding is about the
material itself; a definition repair keeps only the claim's subject, since
the plan's definitions are where misfits start. Definitional wholes
and parts get wording for their own rule only (AND: necessary conditions;
OR: sufficient ones): the whole names the concept its parts define, one
level up and closed over exactly them (for OR, a closed set of kinds, one
part each), and no part adds a condition the whole does not need; every claim and text stays in the case's world, its
main topic and one period (no sonar in a world of sail); a claim states
the world, never where it is recorded
(the record belongs to its report); joined by the rule, the parts settle
the whole fully,
and each part states the condition the whole needs, never one particular
way of meeting it (a bound, "over 30 mph", never "at 40 mph"; a kind,
never one model of it); a threshold against a fixed number is fine, but
the other side of a comparison is never a part that could be revealed
false — the whole states it ("Bob broke the 30 mph limit"). A gate claim is written after both ends of the
link it gates, inside the gate strand stage 1 planned for it; it changes
how the cause bears on the outcome and never acts on either by itself.

**The claim phase.** The claim screens and the claim checks (below)
judge every claim; the checks run concurrently, within `--concurrency`,
alongside an entity register read over the claims alone, whose
cross-strand names the cluster check waits for. The confirmed findings
then go through an **edit plan**: only claims a finding names are ever
rewritten; where either of two claims could carry the fix, the one fixing
the most findings is chosen, the other held as written; and a finding
whose judgment read a text that is changing this round waits for the next
pass rather than being repaired on a stale verdict. Each chosen claim is
rewritten once per round with all its findings, as an edit of just the
words that carry them when that is enough (a whole rewrite otherwise),
claims one at a time so each sees the current case (a definition's whole
before the parts rewritten with it, so they fit its new wording);
everything the changed claims touch is judged again. Up to `stage2.claim_rounds`
(default 3) rounds, plus one more when the last one left findings waiting
that were never attempted; then the claims are **frozen**.

**Generation.** The link texts of rewritten claims are regenerated
once; starting-credence texts, reports (each with a named `source`,
written with every other claim and report in view), gate texts and part
texts are written against the frozen claims, one call per claim (part
texts: one per definition) — starting-credence texts and reports in the
claim order, each seeing the ones already written; the rest in parallel.

**The text phase.** The same shape for the texts: the text screens,
the entity register (re-read only when a text it reads changed) and the
text checks judge concurrently; repairs merged per text item — link, gate
and part texts in parallel, starting-credence texts and reports in order;
judged again; up to `stage2.text_rounds` (default 3). A text check never
rewrites a claim.

A text that generation never managed to write — a report, a
starting-credence text, a gate or part text, a relation — is generated in
the text phase's repair rounds; one still missing is an issue in
`qc_report.json` (`final.unwritten`) and `metadata.unresolved` on its item.

In both QC phases a per-item memory carries every finding across rounds,
so a repair that trades one problem for another is reverted and repaired
against both. What a phase's last judgment still flags is its residual:
recorded in `qc_report.json` and as `metadata.unresolved` on the item.

**The final judgment.** A verdict is stale once anything its judge read
has changed: each check's fingerprint holds every text in its judge's
prompt (several read the whole case, so a rewrite elsewhere can make an
unchanged item stale). Stage 2 ends with every check judging once more
exactly its stale items, with no repairs. A finding it raises carries
`final_pass` (no repair was left for it). Afterwards every item was last
judged on its final text (`final.coverage`), and a judge call that still
failed is listed in `final.judge_failures` and the run's `summary.json`.

---

## Quality control

**Screens** — deterministic, no model calls:

| Screen | Catches | On a hit |
|---|---|---|
| duplicate | a claim word for word the same as another | rewrite the later claim |
| negation, dangling reference, verdict | a claim that negates a linked claim, leans on another claim's wording ("these deliveries", "for that quarter"), or rules on a causal question | rewrite the claim |
| claim inference | a claim that says what its fact is a sign of ("…, that marks …") | rewrite the claim |
| claim variety | an invented name shared across strands | rewrite the claim |
| inference language | a relation that argues from cause to outcome ("suggests", "must be"); also run on every newly written relation before it is stored | rewrite the relation (before storage: once, with the phrases quoted) |
| band words | another band's reserved word in a relation, gate, report or starting-credence text | rewrite that text |
| necessity words | near-certainty ("requires", "only", "no ground", "nothing to gain", "no reason to") under a faint-to-moderate factor | rewrite that text |
| source variety, observation overlap, dangling report reference | one named source behind two texts; a report that repeats its own claim; a report pointing at something ("for that year", "those entries") neither it nor its own claim states — any period its claim states anchors a time reference | rewrite the report |
| constituent screen | a part text that points at other parts, or says the part IS the whole | rewrite the part text |
| starting-credence echo | a starting-credence text that states only its band (the writer's fallback, or a blurb shrunk to "very unlikely, starting out") | rewrite the text with a reason |
| entity register (one extraction call) | one source — under any name — behind several reports (a place is where a source is, never a source) | rewrite the reports |
| warnings only | names given two forms or places, an invented thing in two strands, model vocabulary (not a word the case's own claims use), endings repeated across texts | reported |

**Judged checks** — blind: the judge sees the text, never the numbers.
Every judged check uses the same rule: one judgment; if it flags, one
more; two flags confirm it (two calls), and a split is settled by a third.
Only a confirmed flag repairs anything; an unconfirmed one is recorded as
advisory. A passing item costs one call. A check that never repairs
(isolation, gate alone, cause order) is judged once, at the end of its
phase, on the final texts. Claim checks run
in the claim phase, text checks in the text phase. Every claim repair
keeps the claim's other facts, actors and records and changes only what
the finding names (a restatement, or a claim that cannot bring its
outcome about, needs a different claim). A repair for a thing shared
across strands replaces it with one of the strand's own, never a thing the
claim shares with a claim it is linked to (for a gate, the cause and
outcome of the link it gates).

| Check | Question |
|---|---|
| restatement | Is the cause the outcome reworded, negated or ruled on? Can it bring the outcome about? Near-entailment: is there an ordinary circumstance in which the link fails — the cause holding without its effect, the effect coming about without the cause? None for a half of a link below "dramatic": rewrite the claim, keeping its facts. Presupposition: does the outcome's wording take for granted something the cause asserts ("the repairs during the refit" when the cause is that the refit was booked)? Rewrite the outcome claim. Never asks which way the cause pushes the outcome read alone — context can reverse that legitimately |
| co-parent, cluster | Do causes of one outcome, or claims in different strands, depend on each other beyond the drawn links? (cluster: a screen per pair of strands reads the entity register's cross-strand hints; the screen is the first judgment, a closer pair check the second and third; a gate strand paired with the branch whose link it gates is advisory for now when the host-side claim is an end of the gated link — reported from the screen, never repaired; any other host-branch claim is judged as usual) |
| gate family | Is a gate independent of the cause it modulates — learning the gate makes the cause neither likelier nor less likely? |
| definition | On the claims, before any part text exists, read plainly as a juror would (no hunting for circumstances the claims give no hint of): for each part, AND — is the whole true only when this part is true? OR — is the whole true whenever this part is true? Does a part contradict the whole? The converse: AND — with every part true, is the whole true? OR — can the whole be true with no part true? Are any two parts one fact, two readouts of one state, or does one presuppose, entail or cause the other? What two parts share through a common upstream claim (named to the judge) is by design. A misfit the parts alone cannot fix (a part not needed or not enough, the converse failing) rewrites the whole with its parts |
| cause order | For an outcome with two or more causes whose strongest and weakest links are at least a band apart, each pair of causes a band or more apart: which, by its claim alone, would move the outcome more? A numerically weaker cause read as clearly stronger is recorded as advisory for the whole-case review, never repaired; judged once, at the end of the claim phase |
| isolation | For each claim, with its causes known either way and nothing assumed about what it brings about (reports stay unknown): do it and any claim that is neither its cause nor downstream of it inform each other? The model says they cannot (every claim is independent of its non-descendants given its parents), so a confirmed link, with the words that carry it, is a hidden link. Measured and reported only, never repaired: stage 1's plan check makes the same test on the slot entries, where a fix does not churn written claims. Judged once, at the end of the claim phase, on the final claims |
| gate alone | For each gated link, on the written claims: apart from changing how the link's cause acts, does the gate make the outcome likelier or less likely by itself? Sharing the link's own setting is no tie. Measured and reported only, never repaired (stage 1's plan check makes the same test on the entries, with the same judge); one judgment per gated link, majority vote, once at the end of the claim phase |
| constituent | Does any part text leak the others? |
| edge | Which two factors does the relation convey? Does it describe the cause producing the outcome? Screening off: with the cause settled true or false, does the account make the outcome's movement depend on any other claim — a fact or an act it states, the cause's own causes included (every claim of the case is in the judge's cached prompt)? Repairs only the relation text, never a claim |
| mechanism | Is the relation about its two claims as stated, or a fact near one of them (another object, class, party or step)? Does it give a way the cause as stated brings the outcome about — all of it — through a process the case states or a reader can take for granted? Regenerates the relation, never a claim |
| link consistency | Read together, do any two of one outcome's link texts assume opposite things about the same unstated fact? Both texts are rewritten |
| gate text | Which factors does it convey while the gate holds? Which change does it describe, and does the gate's condition produce it? |
| credence | Which probability does the starting-credence text convey? Does it rest on another claim's content, or invent a fact of the case (the setting and every claim are in the judge's prompt; the setting is fair ground)? |
| evidence | Which factor does the report convey for its claim? |
| observation | Does the report presuppose or contradict another claim, share another report's source, or re-assert or deny its own claim? A report "dramatic" or stronger against its claim may read as a denial. Direction: read as stated with its claim, does the observation point the way its number does? ("neither" is advisory). Screening off, its own call beside this one: supposing its own claim known true, then known false, does the report still make any other claim likelier or less likely — the question in dispute above all, named first in the judge's prompt? |

A factor check passes within one band of the numbers, in the right
direction; a confirmed miss reports the median of its missing judgments.

---

## Whole-graph review

Every check above looks at one item or one pair. Some defects only show
with the whole case in view: a gate that acts on its own, a report that
bears on other claims, a claim far from the hypothesis that reads as its
motive or payoff, two causes read in the opposite order to their numbers.
And the pipeline can only fix by rewording. The review is stage 3: it
reads the finished case as a whole and may also move numbers. It is
**off by default** (`run.end = "stage3.end"` turns it on) until it has been validated against the
human reviews.

Two principles govern every edit:

- **Internal consistency.** The invented world must not contradict itself.
  Real-world knowledge is not the standard: an unfamiliar mechanism is fine
  if the case explains it.
- **Numbers first.** Fit the number to the text; change text only when no
  number edit resolves the finding.

**How it runs**, after the pipeline has finished:

| Step | Calls | What happens |
|---|---|---|
| set-up | 0 | Save the pre-review document; re-run the screens on the final text; number every residual and advisory the pipeline left (P1, P2, …). Some warnings are dropped: variety warnings made only of scale wording; an observation that repeats its claim's words but names its own instrument; a name conflict between a claim and its own report (counter-evidence, not a defect). Each check's remaining warnings are folded into one entry. Compute which edits are legal where |
| review | 2 + 1 + ~2 per finding | **Hybrid**: the editing review — one model with the whole graph JSON, the [rubric](nl_wrapper/graph-review-rubric.md) (Parts A and B) and the pipeline's findings, returning a verdict, a stance on every P entry, and findings each with ONE edit and an optional fallback — and, in parallel, a **cold review** (Part A only, no pipeline findings, the graph stripped of its notes). One merge call adds the cold review's new findings (X1, X2, …) with edits chosen as the editing review chooses them. A defect both raised but the cold review rated more severe takes the cold review's severity and the merge's edit for it, and goes to confirmation like the rest. Then every critical or major finding that proposes an edit is confirmed on its own: two judgments, a third on a split; it takes the severity most of its confirming judgments gave (the milder on a tie), and one not confirmed is recorded, never edited. A disputed finding not confirmed at critical or major gets the editing review's own edit back. One read finds about half the problems and severity drifts between reads (Junction 9: four reads, ~23 distinct issues, 11–13 each) |
| pre-screen | 0 | Refuse what is illegal (taking the fallback), merge edits that touch one item, refuse contradictory edits on one number, admit within the limits by priority |
| permission | 1–3 per edit | A second opinion on each edit (the majority rule); a defect the hybrid review confirmed is not judged again, only the edit; a refused edit is recorded, and so is one whose check errored — no verdict, no edit |
| stage and commit | ~10–25 | Each edit is staged on a copy with the texts it needs; it is committed only when ALL of it succeeded — a failed edit leaves no trace, is logged in full, and carries over. After a claim rewrite every link at the claim is judged again: a link that now reads the other way from its number, or a check that errors, fails the edit. Every link account the edit wrote is judged by the mechanism check: flagged, it is rewritten once with the judge's reading, and flagged again (or no verdict) fails the edit. A claim rewrite takes replacement words from the claim's stage-1 slot entry where the words at fault drifted off it, and leaves the rest of the claim as written. Each text is rewritten at most ONCE in the round, with every finding about it — labelled critical / major / minor, recorded and over-the-limit ones included — as its feedback |
| sweep ∥ cold review | ~40–80 + 1 | In parallel and independently: every pipeline check once over the new graph, and a cold review that sees only the new graph and Part A of the rubric. The sweep is incremental: each check re-judges only the items whose inputs changed since the pipeline signed them off (its own fingerprint — the item's text and the texts its judgment reads) and the items the pipeline left flagged; the others keep the pipeline's verdict, their advisory flags carried over. Isolation re-judges every claim, since an edit anywhere can change it |
| report | 0 | The round's findings fixed / persisting / not attempted; regressions (edited items newly flagged); spill-over (untouched items newly flagged); band words left by design |

That is one **round**. The review then runs again on its own output, up
to 2 rounds (`stage3.rounds`). Round k+1 reads round k's
reviewed case. Its pipeline findings are round k's sweep. Its cold review
is round k's cold review after the edits (the same Part A read of the same
text, so no new call). Only the last round's results are the **final
review** of the whole structure. The editing review and the merge also see what earlier
rounds did: the committed edits, and each finding left unedited with its
reason. What the rounds carry, enforced in code:

- **The plan follows the review.** When a claim rewrite commits, the
  claim's stage-1 slot entry becomes its new text and the entry's
  false-case line is dropped. This is the entry the claim writer's
  planned-material block and the plan anchor read. Without it, a later round would pull the claim back to the
  wording the review edited away.
- **No undoing.** No round reverses an earlier round's number edit: a
  shift back the other way, a second flip, or the same swap again.
- **No churn.** A text element is rewritten at most 3 times over all
  rounds.
- **No dead ends.** An edit the permission check refused, or whose unit
  failed, in 2 earlier rounds is recorded and not tried again.
- **One budget.** The full-reveal limit below is measured over all rounds
  together.

The one-rewrite-per-text rule and the edit limits apply per round.

The review stops after a round when any of these holds:
- the round's cold review after the edits raised no critical or major
  finding;
- the round committed no edit;
- every critical or major finding left is one an earlier round refused,
  failed or recorded (same category, an item in common);
- 2 rounds have run.

(On Junction 9, three rounds committed 7, 3 and 2 edits. Every round left
four critical or major findings, and the ones that came back each round
were blocked by the rules, not by too few attempts.)

**The edits** (the reviewer names a target band, never a raw number):

| Kind | Actions | Notes |
|---|---|---|
| number edits (preferred; ≤ 10) | `shift_weight` (a link to a band at most 2 steps away), `swap_weights` (two same-direction causes of one outcome), `shift_report` (a report to a band at most 4 steps away: its reading follows the observation, not its scale word; the shifted report is then read by the report check, and one that reads two or more steps from its new number hands the finding to a shift to the step it reads at, within 4 steps of the old number), `flip_sign`, `flip_report` | Critical or major findings only. The number is set near the band's median, with seeded noise inside the band. Every weight edit moves the outcome's baseline so its **starting credence does not change** (checked to 1e-9). The written account is kept; its strength words follow the new number — a shifted or swapped link's two halves (a minimal edit of the strength words only), a shifted report's "Given this, …" sentence (the scale word and nothing else: a clause that gives a reason is refused) — because, kept, the old words pin a blind reading to the old number (the Junction 9 band-word test: 4 of 8 shifted halves read two or more steps under the new number with the old words, none with the new); templates and numeric texts follow the new number. Flips only on a clear sign mismatch between the text, read with its claims, and the number; their direction words are then fixed. Allowed on the hypothesis's links too. Held to the full-reveal limit below; over it, the text is fitted to the number instead (the reviewer's text fallback, else the link's account or the report's observation) |
| edge texts (no limit) | `regen_relation`, `regen_gate_text`, `regen_part_text`, `regen_report_effect` | Through the pipeline's own writers, the finding as feedback. `regen_report_effect` writes a bare strength sentence at the report's current step and the report check then reads the report: one that reads at another step (once its sentence carries strength only, the observation decides) fails the edit and hands the finding to a `shift_report` — the reviewer's, else one to the step the check read |
| restricted (≤ 5) | `regen_credence`, `regen_observation`, `rewrite_claim`, `replace_fact`, `rewrite_definition` | Texts other texts were written against: critical or major findings only, never on the hypothesis. The exception: a minor finding may get a `rewrite_claim` that only REMOVES words (a borrowed object's reference); one that brings in any word fails. `replace_fact` is for a gate claim alone in its cluster whose fault IS the fact it asserts, where removing the words leaves nothing (Junction 9's n11, on its outcome's own subject): only the words the finding names are replaced, with a different fact; the new content is allowed, but a tie to another claim fails it, and the plan anchor is off. Inside the edit, after its cascade, the gate is judged again — the gate-family check, the gate-text check, a gate-alone judge (does it move the outcome apart from the link?) and its report's strength — and any flag or missing verdict undoes the edit. Not on other claims: a new fact there can break the causal links the claim sits in while their numbers stay. A claim rewrite rewrites every edge text around it and re-checks its starting-credence text and report in the same step. It changes only the words at fault and may remove or replace words, never add content: when it brings in new words, one check (the majority rule) asks whether they add content or tie the claim to another beyond the case's links, and either fails the edit. A definition rewrite is the same passage edit with the same check, then sanity-checked (the definition check) and fixed again before its cascade. In the cascade a report that no longer fits its reworded claim is fitted by a minimal edit that keeps its source and what it observed. When the rewrite took words out of the claim, the report's observation is always fitted to the claim as it now stands, not only its strength sentence |
| structure, carried out (≤ 2) | `add_edge` (a link within one branch, with its account written; the outcome's other link accounts are judged again and rewritten when they lean on the new cause), `delete_node` (a claim with its report and every link at it) | Critical or major findings only, after a legality check. Every claim keeps its starting credence; held to the full-reveal limit below, and over it the fallback runs |
| structure, proposals only | `delete_edge`, `delete_part`, `delete_gate` | Checked for legality and recorded with the findings each would resolve — never carried out. A proposed `delete_gate` always comes with a rewrite of that gate's text, which is carried out |
| `record` | | No edit; the finding is reported |

Enforced in code, not only asked of the reviewer: number and restricted
edits only on critical or major findings; a `rewrite_claim` on a
definition's whole or part becomes a `rewrite_definition`; a finding that
ties claims of two branches gets only a claim edit (`rewrite_claim` or
`replace_fact`) on the words it quotes, and is recorded otherwise; era
findings and insinuation findings are recorded only (the report counts
them, to decide later whether they get edits); a stance on every automated finding (one follow-up call for any
left out); flips only past the permission check's sign question.

**The full-reveal limit.** The numbers are the answer key. Every number or
structure edit is measured by the hypothesis's credence where the game
ends (every claim revealed, the reports as observed). All the review's
committed edits together, every round's, may move it by at most 1.5 bits
of log-odds against the pipeline's graph. Over that limit, the unit fails
and the finding's text edit is tried instead. There is no limit on a
single edit. A per-edit limit (0.5 bits, then 1) was dropped: on Junction
9 it refused the n9→n0 swap at 1.11 bits while all three rounds together
had moved the hypothesis 0.06 bits. The total is meant to leave room for
edits that push and pull. If the rounds spend it all in one direction, it
will be lowered.

Priority within a limit: severity, then the smaller change (counted from
the graph: a number or an edge text is 1, a claim-side text 3, a rewrite's
whole cascade included), then the reviewer's order. Above 50 claims
(reports excluded) the review is skipped.

**Running it**: as the last stage of a run (`run.end = "stage3.end"`), or
alone on a finished run folder, which is never modified — the review writes
`<out>/review/`:

```toml
[run]
start = "stage2.end"
from = "out/run"                 # the finished run
out = "out/run-review"
end = "stage3.end"               # or "stage3.round1.review": judge, no edits
```

Ending at `stage3.round1.review` reviews without editing (one round) — how past runs are
replayed for validation. `stage3.seed` seeds the noise in the numbers a
shift sets. The standalone path rebuilds the run from its checkpoint (a
copy; the run's own checkpoint is never written) and makes no planning or
annotation calls.

**What changes in the outputs.** The reviewed document carries
`metadata.review` (verdict, every edit of every round with its numbers
before and after — the generator's numbers stay recoverable — the plan
entries the review replaced, and the structure proposals);
edited items carry `metadata.review_edited`; the last cold review's
findings and the sweep's issues join `metadata.unresolved`.

The **outsider files** (`nl_wrapper/review_issues.py`, built on
`issues.py`; docs/issues-format.md) are written into the review's output
folder; the run folder keeps the pipeline's own. `final-issues.json` is the
issues file for the reviewed graph, one issue per defect: the pipeline's
checks on the reviewed graph (each marked `persisting`, `new_on_edited` or
`new_elsewhere`), and the review's critical and major findings it did not
fix. Before the file is written, the last cold review's critical and major
findings get the same confirmation as step 1's (two judgments, a third on a
split): it is one read, and a flag only one judgment raised is not an
issue. The review's categories map onto the pipeline's kinds (a link's
`relative_strength` is `link_strength`, a cross-branch `hidden_link` is
`cross_strand_coupling`, …). New kinds are added only for what no check
judges (`gate_alone`, `contradiction`, `terms_of_art`, …). A review finding
on the same kind and item as a pipeline issue joins that issue, with both
origins. Statuses (user, 2026-11-05):
- `unresolved`: confirmed and still in the text, with `why_open` (the
  edit was refused, failed and was undone, ran over a limit, was recorded
  by rule — era, insinuation — or is a structure proposal; or stage 2's
  check only measures and the reviewer agreed);
- `disputed`: the stages disagree. A stage-2 flag its judges confirmed
  and the reviewer dismissed, or one they did not confirm and the
  reviewer endorsed; the reviewer's reason is given. The ruling is the
  last round's stance on the matching entry of its findings list.

Stage 2's unconfirmed flags the reviewer dismissed or never saw stay
counted in `not_shown`, as before.

Minor and unconfirmed review findings are counted in `not_shown`. A
`changes` block counts the links and reports renumbered and the texts
rewritten: the document's numbers are the answer key. `final-graph.json`
lists the changed items under `metadata.review.changes` and keeps none of
the review's bookkeeping.

Our summary is `review-summary.json` / `review-summary.md`: every
finding still standing — the last cold review of the reviewed graph (with
its confirmation), the
pipeline checks still flagging (persisting, newly flagged on
edited items, newly flagged elsewhere), the last round's findings not
fixed with the reason each was not, the structure proposals, and a table
of the rounds with the reason the review stopped. `review.json` holds
everything: the last round's review result and plan (pre-screen,
permission, commit or failure log per edit), the sweep, the cold review
after the edits and the report, every round's edits, and the earlier
rounds' full records; `review.md` is the readable digest. Each round's own
record, its reviewed graph and its `round-summary.json` / `.md` are in
`round-k/`. A
report-only run edits nothing, so it writes no reviewed graph
and no summary or `final-*` files: its findings are in `review.json` and
`review.md`.

**Cost**, a 20-claim graph: roughly 80–150 calls a round on top of the
pipeline, most of them the edits' own texts and checks and the sweep (20
isolation judgments plus whatever the edits changed); later rounds have
fewer findings and edits. The review call is one long call at high
effort. The cold read runs at medium, except the last round's cold review
after the edits (`review_cold_last`), which the outsider issues file is
built from: it runs at high. A review that stops early keeps its medium
one as the last. The 2026-11-05 effort test (Junction 9, five cold reads
an arm) found medium as good on confirmed critical and major findings per
read, at under half the time, but less steady on any one issue.

**Progress.** The review saves its progress in its output folder (never
the run's checkpoint). Each round saves in its own `round-k/` folder:
- the review result and each permission verdict, as they arrive;
- the state after the edits;
- the sweep and the cold review after the edits;
- once the round is done, everything the next round needs.

A resumed run (`run.resume`, on by default) skips whatever is saved: a
finished round is not re-run. A crash inside the edits re-runs them, but
the permission verdicts are kept. Starting at `stage3.round1.review` with
`run.from` naming an earlier run reuses that review's step-1 result (with
its ledger) for round 1 instead of a review call, to test the edits on a
plan already read.

---

## Running

```bash
python -m nl_wrapper run.toml [--set section.key=value ...] [--check] [--describe]
```

A run decorates ONE graph from a TOML config (`examples/run.toml` is an
annotated one). `nl_wrapper/settings.py` holds every setting with its
default and meaning (`--describe` prints them); `--set` overrides one
(TOML values: `--set stage2.claim_rounds=2`, `--set 'topic.id="x"'`).
Unknown keys, wrong types, values outside their set and contradictions are
refused before any call; `--check` stops there.

| Section | Settings |
|---|---|
| `[run]` | `graph`, `out`, `backend` (`mock`, the default; `api`; other backends register through `runner.register_backend`, and a host may change the default with `settings.set_host_default`: claude-code-harness makes `claude-code` its default), `model`, `fallback_model`, `effort`, `concurrency` (calls in flight, process-wide), `resume`, `start`, `end`, `from`, `detach` (its own session, `<out>/runner.log`), `env_file` |
| `[topic]` | `source` (`bank` by `id`, `benchmark`: `TOPICS[index % 50]` with `index` from the file name, `file`: a saved plan, stage 1 skipped), `framing` (`affirmative`, `negated`, `coin`, `benchmark`: negated for an odd index), `hypothesis` |
| `[stage1]` | `replan_rounds` |
| `[stage2]` | `qc`, `claim_rounds`, `text_rounds`, `claim_words` |
| `[stage3]` | `rounds`, `seed` |
| `[advanced]` | `models` (per-task routing), `pass1_records`, `effort_by_kind`, `call_timeout_s`, `timeout_by_kind`, `pair_tries`, `hub_pairs` |

**Start and end points.** A run starts at `run.start` and stops at
`run.end`, both points on its path:

```
stage1.start  stage1.check0  stage1.replan<k>  stage1.end
stage2.annotated  stage2.claims.round<k>  stage2.claims.end  stage2.generated
stage2.texts.round<k>  stage2.end
stage3.round1.review  stage3.round<k>  stage3.end
```

Each point a run passes is kept as a snapshot under `<out>/checkpoints/`;
a later run starts there with `run.start` and `run.from` (that folder,
never written). A run stops at its end point, or at the first point past
it when a phase finishes sooner. Stage 1 alone: `end = "stage1.end"`
(its plan in `topic.json`); stage 3 alone on a finished run: `start =
"stage2.end"`. A start inside a check phase goes on from that round: its
rounds done count against the cap, and the phase's repair memory and edit
plan come with the snapshot.

Every run folder gets `run-config.json` (the resolved settings and their
digest) and `summary.json` (status, calls, cost, the end reached,
`internal_errors`, and `checks`: the end-of-run checks of `run_checks`,
each `{"ok": …}`. After stage 2, every item was judged on its final text,
every flag the issues file must show is in it once, and every item an
issue names is in the shipped graph; after a review, its issues name only
items in its final graph. A failed check is a bug, logged as one).

A failed model call (API, transport, timeout) or an answer that does not
validate never stops a run: it is reported where it happened (a judge
failure, a text not written, an edit not made). A programming error (a
`KeyError`, an `AttributeError`, …) is a bug. It raises in a mock run and
in the tests. In a run on a model backend (`api`, `claude-code`) it is
recorded by type in `summary.json`'s `internal_errors`, and the work it hit
is left undone, never reported as a judge failure or a failed edit
(`nl_wrapper.errors`).

Word limits for generated text: 8–30 words stated to the writer, 4–40
enforced (starting-credence texts: about 30). Every text is written and
checked; a shipped text is its written reason followed by the band sentence
("… Overall, …"), and every report is written as on file and observed.

---

## Models and providers

One client, `nl_wrapper.client.LLMClient`, built on **orchestral**, on
Anthropic (Opus 5, `claude-opus-5`, unless `run.model` says otherwise, from
`client.DEFAULT_MODELS`). One client answers every call; per-task routing
(below) sends a task to another model. It handles
structured output, reasoning effort, prompt caching, retries with backoff,
usage and cost, and the CSV log. `run(..., models={...})` or `advanced.models`
routes any task (`client.TASK_KINDS`) to another model; per-model spend
appears in the QC report. Stage 1's audits think at high effort;
everything else, the planner's first plan and replans included, at the
run's effort, except the whole-graph review's main call
(`review`) and its merge (`review_merge`), which also think at high
effort, as does the last round's cold review (`review_cold_last`); the
other cold reads (`review_cold`) run at medium.

Any object with the same `structured()` / `text()` surface can stand in
for the client, so other backends plug in without changing the pipeline.

---

## Decorating many graphs

A **set file** — a TOML config with a `[set]` section — runs several graphs
in ONE process under ONE call budget, so the slots a graph leaves idle (a
long planning call, the claim checks going in order, the review's steps)
go to whichever graph has work. `python -m nl_wrapper set.toml` runs it
like a run config (`examples/set.toml`):

| Key | Meaning |
|---|---|
| `[set] base` | the run config every graph starts from |
| `[set] out` | the set's folder: each graph's run folder is `<out>/<name>`, plus `set_summary.json` |
| `[set] concurrency` | calls in flight across the whole set (every graph takes any free slot) |
| `[set] graphs_at_once` | graphs in progress at once (0 = all) |
| `[set] detach` | its own session, log `<out>/set.log` |
| `[[graph]] path` | a graph, or a glob (one graph per match) |
| `[[graph]] name` | its folder (default: the file's stem) |
| `[[graph]] set` | overrides on the base, e.g. `['topic.id="x"']` |
| `[[graph]] config` | a whole run config of its own, in place of `path` |

Every graph is checked before any call, the set as a whole too: unique run
folders, every topic resolves, every start point exists, and the settings
one process holds once (`advanced.effort_by_kind`, `timeout_by_kind`,
`pair_tries`, `hub_pairs`) agree. A graph that fails stops alone. Every
call retries with backoff, and progress is checkpointed after every QC pass.

---

## Tools

| Tool | Use |
|---|---|
| `tools/generate_cg.py` | graphs from pf's generator (presets, seeds, the definition filter) |
| `tools/probe_calibration.py` | do the band words decode back to their numbers? Synthetic, run, word and composed-text probes |
| `tools/measure_ranking.py` | does a claim's strongest link read strongest? |
| `tools/measure_calibration.py` | judged-versus-gold calibration of one run's QC calls |
| `tools/plan_fidelity.py` | on a completed run: which claims left their stage-1 plan entry, when (annotation or a repair) and what called for it (plan notes, repair findings) |
| `python -m nl_wrapper.viewer` | write `viewer.html` for a document or run folder (`-o`, `--title`, `--layout tree\|layered`, `--qc`) |

---

## Code map

| Module | Role |
|---|---|
| `pipeline` | `run()` (stages 1 and 2; returns data); the oracle mock; the input checks; the checkpoint's reading and writing; writing the document, with each item's issues (`issue_targets`) |
| `causal_graph` | the adapter over probability-flow: load, skeleton, reveal-game numbers, write-back, and the review's number edits (weights with the compensating baseline, report rows) |
| `stage1/` (`select`, `plan`, `check`, `findings`, `replan`, `state`, `prompts`, `topics`, `slots`, `strands`, `structure`) | stage 1: debate, the slot sketch, the plan, the shape audit, the plan check and its replans; the topic bank; the plan flattened for annotation |
| `structure`, `pf_core` | graph structure: strands, the claim order, narrators, cones, gate clusters, the definition filter |
| `annotate` | stage 2's annotation: one claim per call with its relations; claim repair |
| `reasons` | relation, starting-credence, report, gate and part-text writers |
| `gating` | gate effects and their wording |
| `stage2/`, `edit_plan` | the rest of stage 2 (the claim phase, generation, the text phase): every screen and check as a table row, the two QC phases (judge, edit plan, repair, re-judge), generation, repair routing |
| `review` | stage 3, the whole-graph review: the ledger and legality index, the review and permission calls, the pre-screen, stage-and-commit, the sweep and the cold review, the round loop, the report; `review_folder`, the runner's stage 3 |
| `qc` | the screens and judged checks, and the graph geometry they share (pair rules, strands' meets, isolation contexts); its hand-grown word lists are `wordlists/*.txt` |
| `calibration` | bands, reserved words, implied conditionals |
| `describe` | templates and numeric sentences |
| `decorated` | reading a decorated document |
| `viewer`, `cg_tree` | the viewer and pf's picture with click targets |
| `ranking` | the link-ranking judge |
| `catalogue` | what each check is: its public kind and group, its description, whether stage 2 repairs it, the pipeline's order of checks (read by `issues`, `viewer`, `document`, `stage2`) |
| `issues`, `review_issues` | the outsider issues file: stage 2's, and the reviewed graph's |
| `runner`, `set_runner`, `settings` | the config runner, sets of graphs, the settings and the run's stage points |
| `layout` | every file name of a run folder |
| `client`, `schemas`, `util` | model access (`client.CALL_KINDS`: every call kind's routing task and effort) and structured types |

---

## Docs

The review model's rubric (Part A judging, Part B editing) is
[nl_wrapper/graph-review-rubric.md](nl_wrapper/graph-review-rubric.md).
The design docs are kept outside the repository.

---

## Tests

```bash
PYTHONPATH=~/Claude/probability-flow:. python -m pytest tests -q
ruff check nl_wrapper tools tests
```

Every test runs offline against the mock pipeline; tests that need a
probability-flow document skip themselves without the 1.x package, and the
client's live round trips run only when an API key is set.
