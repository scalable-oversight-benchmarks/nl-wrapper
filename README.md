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
**whole-graph review** (on by default; `run.end = "stage2.end"` stops before it), reads the finished case as a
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
- [Running](#running)
- [Models and providers](#models-and-providers)
- [Decorating many graphs](#decorating-many-graphs)
- [Tools](#tools)
- [Code map](#code-map)
- [Docs](#docs)
- [Tests](#tests)
- [Versions](#versions)

---

## Quick start

Python ≥ 3.11. probability-flow is used from a local checkout of its
repository (1.5.x) on `PYTHONPATH`, not from pip: the pip package of that
name is the older 0.x engine.

```bash
pip install -e .
export PYTHONPATH=/path/to/probability-flow:.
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
world) from the bundled topic bank (`nl_wrapper/stage1/topics.json`, 110 topics). A run needs one, a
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

A claim's probability table is one of three kinds, and nl-wrapper
decorates no other: a root's prior; an additive table (pf's independent
evidence: each cause adds its weight in log-odds); a logical `and` / `or`
definition.

Before any model call the run refuses what it cannot decorate (no
hypothesis, a non-binary claim, a table CPD over parents, a noisy CPD, an
operator other than `and` / `or`, categorical evidence).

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

**The run folder** (`run.out`). The files named `final-*` are the ones an
outsider is given, and only they carry the word; everything else is the
internal record.

| File | Contents |
|---|---|
| `final-graph.json` | the graph to use: the decorated document, each item an issue names carrying `metadata.issues` (stage 3 writes its own `final-*` in `review/`) |
| `final-issues.json`, `final-issues.md` | what is still wrong with it, for someone running debates or judges on it (`nl_wrapper/issues.py`, format version 2). Each issue says what is wrong, where (the items it names, with their text), its impact (wrong direction or contradiction / wrong strength or false connection / clarity only; none when no review graded it) and its status: `unresolved` (the judgments agree it is a defect), `disputed` (they disagree), `not_rechecked` (found on a text an edit changed since, and not judged again) or `not_judged` (a judge call failed). The last two are meant to be empty. A finding only one judgment of three raised is dismissed and listed nowhere here |
| `final-graph.png`, `final-viewer.html` | pictures of the final graph; the viewer's issue list is final-issues.json |
| `decorated-causal-graph.json` | the decorated document |
| `qc_report.json` | stamped `format` / `version` (`nl-wrapper/qc-report`, 1); `final` (what ships still flagged), `pass-1` (per check: items checked, failed on the first judgment, left at the end — counts; `advanced.pass1_records` keeps the full first-judgment records), `planning` / `claims` / `texts` (each QC phase's passes: findings, repairs, reverts, changes, residuals), input warnings, spend |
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

**Stage 1 — plan.** The debate (hypothesis and world) comes from the topic
bank, a saved plan, or the benchmark recipe. One call plans the whole case:
every claim of the graph — a **slot**, grouped by strand — gets one entry,
the subject matter its claim will be written from. A shape audit and a
**plan check** then judge the entries: each slot against the entries it
must stay independent of, and each gate against the outcome of the link it
gates. A strand the shape audit finds to be one object told several ways
is rethought by three replans made side by side, and the best is kept.
Each finding of the plan check goes to one slot, and a replan rewrites only
those slots, keeping the best plan checked so far. Findings still open after
`stage1.replan_rounds` replans reach the matching claim's writer as notes.

**Stage 2 — the main pipeline**, in four steps:

1. **Annotation.** One claim per call, from the hypothesis outward, strand
   by strand. Each call sees the case written so far, the claim's
   neighbourhood and its planned material, and writes the proposition with
   the relations of the edges it narrates.
2. **The claim phase.** The claim screens and checks (below) judge every
   claim. Confirmed findings go through an edit plan: only a claim a
   finding names is rewritten, each once per round with all its findings.
   Up to `stage2.claim_rounds` rounds; then the claims are frozen.
3. **Generation.** Starting-credence texts, reports, gate texts and part
   texts are written against the frozen claims.
4. **The text phase.** The text screens and checks judge every text, and
   the texts (never a claim) are repaired the same way, up to
   `stage2.text_rounds` rounds.

Stage 2 ends with a **final judgment**: every check judges once more each
item whose judged texts changed since its last verdict, with no repairs.
What is still flagged then ships as an issue (`qc_report.json`'s `final`,
`metadata.unresolved` on the item, and the outsider issues file).

**Stage 3 — the whole-graph review** ([below](#whole-graph-review)).

---

## Quality control

**Screens** — deterministic, no model calls:

| Screen | Catches | On a hit |
|---|---|---|
| dangling reference | a claim that leans on another claim's wording ("these deliveries", "for that quarter") | rewrite the claim |
| claim variety | an invented name shared across strands | rewrite the claim |
| inference language | a relation that argues from cause to outcome ("suggests", "must be"); also run on every newly written relation before it is stored | rewrite the relation (before storage: once, with the phrases quoted) |
| band words | another band's reserved word in a relation, gate, report or starting-credence text | rewrite that text |
| necessity words | near-certainty ("requires", "the only", "no ground", "nothing to gain", "no reason to") under a faint-to-moderate factor | rewrite that text |
| source variety, dangling report reference | one named source behind two texts; a report pointing at something ("for that year", "those entries") neither it nor its own claim states — any period its claim states anchors a time reference | rewrite the report |
| constituent screen | a part text that points at other parts, or says the part IS the whole | rewrite the part text |
| entity register (one extraction call) | one source — under any name — behind several reports (a place is where a source is, never a source) | rewrite the reports |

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
The definition check alone reads a pass a second time: when that second
judgment flags, a third confirms it or not (D-229: a definition that
passes on one reading and is in fact a misfit ships as a critical
finding).

| Check | Question |
|---|---|
| restatement | Is the cause the outcome reworded, negated or ruled on? Can it bring the outcome about? Near-entailment: is there an ordinary circumstance in which the link fails — the cause holding without its effect, the effect coming about without the cause? None for a half of a link below "dramatic": rewrite the claim, keeping its facts. Presupposition: does the outcome's wording take for granted something the cause asserts ("the repairs during the refit" when the cause is that the refit was booked)? Rewrite the outcome claim. Never asks which way the cause pushes the outcome read alone — context can reverse that legitimately |
| co-parent, cluster | Do causes of one outcome, or claims in different strands, depend on each other beyond the drawn links? (cluster: a screen per pair of strands reads the entity register's cross-strand hints; the screen is the first judgment, a closer pair check the second and third; a gate strand paired with the branch whose link it gates is advisory for now when the host-side claim is an end of the gated link — reported from the screen, never repaired; any other host-branch claim is judged as usual) |
| gate family | Is a gate independent of the cause it modulates — learning the gate makes the cause neither likelier nor less likely? |
| definition | On the claims, before any part text exists, read plainly as a juror would (no hunting for circumstances the claims give no hint of): for each part, AND — is the whole true only when this part is true? OR — is the whole true whenever this part is true? Does a part contradict the whole? The converse: AND — with every part true, is the whole true? OR — can the whole be true with no part true? Are any two parts one fact, two readouts of one state, or does one presuppose, entail or cause the other? What two parts share through a common upstream claim (named to the judge) is by design. A misfit the parts alone cannot fix (a part not needed or not enough, the converse failing) rewrites the whole with its parts |
| cause order | For an outcome with two or more causes whose strongest and weakest links are at least two bands apart, each pair of causes two bands or more apart: which, by its claim alone, would move the outcome more at its stronger side (turning out true or false, whichever moves it more)? A numerically weaker cause read as clearly stronger is recorded as advisory for the whole-case review, never repaired; judged once, at the end of the claim phase |
| isolation | For each claim, with its causes known either way and nothing assumed about what it brings about (reports stay unknown): do it and any claim that is neither its cause nor downstream of it inform each other? The model says they cannot (every claim is independent of its non-descendants given its parents), so a confirmed link, with the words that carry it, is a hidden link. Measured and reported, not repaired: stage 1's plan check makes the same test on the slot entries, where a fix does not churn written claims. The exception is two claims that cannot both hold: they get one repair round of their own. Judged once, at the end of the claim phase, on the final claims |
| gate alone | For each gated link, on the written claims: apart from changing how the link's cause acts, does the gate make the outcome likelier or less likely by itself? Sharing the link's own setting is no tie. Measured and reported only, never repaired (stage 1's plan check makes the same test on the entries, with the same judge); one judgment per gated link, majority vote, once at the end of the claim phase |
| constituent | Does any part text leak the others? |
| edge | Which two factors does the relation convey? Screening off: with the cause settled true or false, does the account make the outcome's movement depend on any other claim — a fact or an act it states, the cause's own causes included (every claim of the case is in the judge's cached prompt)? Repairs only the relation text, never a claim |
| mechanism | Is the relation about its two claims as stated, or a fact near one of them (another object, class, party or step, or a weaker version of a claim)? Does it give a way the cause as stated brings the outcome about — all of it — rather than arguing from one to the other, without a fact neither claim states that a reader could not take for granted? Does either half contradict the case's setting? Regenerates the relation, never a claim |
| link consistency | Read together, do any two of one outcome's link texts assume opposite things about the same unstated fact? Both texts are rewritten |
| gate text | Which factors does it convey while the gate holds? Which change does it describe, and does the gate's condition produce it? |
| credence | Which probability does the starting-credence text convey? Does it rest on another claim's content, or invent a fact of the case (the setting and every claim are in the judge's prompt; the setting is fair ground)? |
| evidence | Which factor does the report convey for its claim? |
| observation | Does the report presuppose or contradict another claim, share another report's source, or re-assert or deny its own claim? A report "dramatic" or stronger against its claim may read as a denial. Direction: read as stated with its claim, does the observation point the way its number does? ("neither" is advisory). Screening off, its own call beside this one: supposing its own claim known true, then known false, does the report still make any other claim likelier or less likely — the question in dispute above all, named first in the judge's prompt? |

A factor check passes within one band of the numbers, in the right
direction. How each verdict is read and which text each finding repairs
are in the developer docs (outside the repository).

---

## Whole-graph review

Some defects only show with the whole case in view: a gate that acts on its
own, a report that bears on other claims, two causes read in the opposite
order to their numbers. The review is stage 3: one model reads the finished
case as a whole against the [rubric](nl_wrapper/graph-review-rubric.md) and
may change numbers as well as text. It is **on by default**
(`run.end = "stage2.end"` stops before it).

Two principles govern every edit: the invented world must not contradict
itself (real-world knowledge is not the standard), and **numbers first** —
fit the number to the text, and change the text only when no number edit
resolves the finding.

A **round**:
- an editing review (with the pipeline's findings) and a cold review (without
  them) read the case. Every cold review is two readings made side by side
  and joined into one. The findings are merged, and every finding, minor
  ones included, is confirmed by two further judgments (a third on a split)
  before anything is edited. One the confirmers do not find real is
  dismissed: never edited, and left out of the issues file;
- a pre-screen refuses illegal edits and admits the rest within the limits;
  a permission check (two judgments, a third on a split) passes each edit;
- each edit is staged with the texts it needs. Its new texts are checked,
  and then two judges say whether the finding it was made for is gone (the
  edit gate). An edit that fails either is undone and made once more, its
  writer told what was wrong; failing again, it is undone for good, and
  the same edit's writer in a later round is told what it wrote and why
  it failed. A new report that is sound but reads at another
  strength is kept, and its number moves to that strength. An edit that
  leaves the defect at a lower severity is kept;
- every pipeline check re-judges what the edits changed, and a cold review
  reads the result, each of its findings confirmed as above.

The review runs up to `stage3.rounds` rounds (default 2). A round that
leaves no open critical or major finding ends it; so does a round whose
review call fails or is skipped; nothing else does. The case that ships is the best round's, not the last's: the round
whose ledger leaves the least open (fewest unresolved critical findings,
then major; ties to the earlier round), with that round's edits; the
later rounds stay on record (`later_rounds` in `review.json`). Findings of
the shipped case that an edit left unjudged are re-checked once before
the issues file is written. A
third round shipped in three of six measured reviews, with one open major
finding fewer each time, for about a fifth of the review's calls (D-228):
set 3 where that is worth it.

**The edits.** Number edits (`shift_weight`, `swap_weights`, `shift_report`,
`flip_sign`, `flip_report`) are preferred, then edge-text rewrites, then
claim-side rewrites; two structure edits are carried out (`add_edge`,
`delete_node`), and three are only proposed (`delete_edge`, `delete_part`,
`delete_gate`). Limits, enforced in code:
- number and claim-side edits only on critical or major findings;
- a link or a report ends at most 4 steps from its band before the review,
  every round together;
- every claim keeps its starting credence;
- all the review's model edits together may move the hypothesis's
  credence at the end of the reveal game by at most 1.5 bits of log-odds;
- no round undoes an earlier round's number edit, and no text is rewritten
  more than 3 times;
- above 50 claims the review is skipped.

**Running it**: as the last stage of a run (`run.end = "stage3.end"`, the default), or
alone on a finished run folder, which is never modified:

```toml
[run]
start = "stage2.end"
from = "out/run"                 # the finished run
out = "out/run-review"
end = "stage3.end"               # or "stage3.round1.review": judge, no edits
```

**What it writes**, into `<out>/review/`:
- the outsider files for the reviewed graph (`final-graph.json`,
  `final-issues.json` / `.md`, `final-graph.png`, `final-viewer.html`);
- the ledger (`ledger.json` / `.md`, `nl_wrapper/review_ledger.py`): every
  finding any reading or check made in any round, one record per defect,
  with every judgment on it (each reading, each confirmation, stage 2's
  check, the reviewer's ruling), what each round did about it, whether
  anything judged it on the shipped text, and the issue it became. It also
  lists the dismissed findings and stage 1's open plan notes. The issues file is built from it;
- `reviewed-graph.json`;
- our summary of every finding still standing (`review-summary.json` / `.md`);
- the full record (`review.json`, `review.md`);
- each round's own record in `round-k/`.

The review saves its progress as it goes; a resumed run skips what is
saved. A 20-claim graph costs roughly 80–150 calls a round on top of the
pipeline.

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

A run folder belongs to one graph file and one start. `run-config.json`
keeps the graph file's hash (`graph_sha256`), and a resume is refused
before any call when the folder holds a run of another graph file (two
versions of a benchmark reuse file names), or when a run from stage 1 is
pointed at a folder that holds only the review of a stage 2 kept elsewhere
(a run that started at `stage2.end`; its `summary.json` names that folder
as `from`). `run-config.json` also keeps `launches`, one row for every
launch into the folder (when, from which start point and folder, with
which settings digest); its other fields are the latest launch's. Every run
file is UTF-8: a Python whose default text encoding
is another one (a stock Windows console) is refused at the start, with what
to set (`PYTHONUTF8=1`).

A failed model call (API, transport, timeout) or an answer that does not
validate never stops a run: it is reported where it happened (a judge
failure, a text not written, an edit not made). The one exception is the
review call itself: when it fails after every retry there is no review,
the run's status is `failed`, and starting the run again resumes the
review. A round whose cold read after the edits gave no answer is listed
in `summary.json` (`review.cold_read_failed`): what that round left open
is not known, and it ships only when every round's cold read failed. A
programming error (a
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
Anthropic (Opus 5.5, `claude-opus-5-5`, unless `run.model` says otherwise, from
`client.DEFAULT_MODELS`). One client answers every call; per-task routing
(below) sends a task to another model. It handles
structured output, reasoning effort, prompt caching, retries with backoff,
usage and cost, and the CSV log. `run(..., models={...})` or `advanced.models`
routes any task (`client.TASK_KINDS`) to another model; per-model spend
appears in the QC report. Stage 1's audits think at high effort;
everything else, the planner's first plan and replans included, at the
run's effort. The whole-graph review's calls run at medium: its main call
(`review`), its merge (`review_merge`), every cold read (`review_cold`,
and the last round's `review_cold_last`) and the join of a cold review's
two readings (`review_cold_union`). `advanced.effort_by_kind` raises
any of them for a run.

Any object with the same `structured()` surface can stand in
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
| `tools/measure_ranking.py` | does a claim's strongest link read strongest? |
| `tools/measure_calibration.py` | judged-versus-gold calibration of one run's QC calls |
| `tools/check_plan_example.py` | run the plan check on the planner prompt's own worked example; any confirmed finding exits 1 (re-run after changing the example or the plan-check prompts) |
| `tools/linecov.py` | line coverage of `nl_wrapper/` and `tools/` with no coverage package: a pytest plugin (`-p linecov`) and its report |
| `tools/plan_fidelity.py` | on a completed run: which claims left their stage-1 plan entry, when (annotation or a repair) and what called for it (plan notes, repair findings) |
| `python -m nl_wrapper.viewer` | write `viewer.html` for a document or run folder (`-o`, `--title`, `--layout tree\|layered`, `--qc`) |

---

## Code map

| Module | Role |
|---|---|
| `runner`, `set_runner`, `settings` | the config runner, sets of graphs, every setting and the run's stage points |
| `pipeline` | `run()`: stages 1 and 2, returning data |
| `stage1/` | stage 1: the debate, the slot sketch, the plan, the shape audit, the plan check and its replans, the topic bank (`topics.json`), the claim order and strands (`structure`, `strands`) |
| `handover` | what stage 2 takes from stage 1, typed |
| `annotate/` | stage 2's annotation: one claim per call with its relations; claim repair |
| `stage2/` | the rest of stage 2: every screen and check as a table row, the two QC phases (judge, edit plan, repair, re-judge), generation, repair routing, the final judgment; `Decoration` |
| `edit_plan` | which text each finding is fixed in, and which findings wait |
| `qc/` | the screens and judged checks, and the graph geometry they share |
| `reasons/` | the relation, starting-credence, report, gate and part-text writers |
| `review/` | stage 3, the whole-graph review: the ledger and legality, the action registry (`actions`), the review and permission calls, the pre-screen, stage-and-commit, the sweep, the round loop, the report |
| `issues`, `review_issues` | the outsider issues file: stage 2's, and the reviewed graph's |
| `catalogue` | what each check is: its public kind and group, its description, whether stage 2 repairs it, the checks' order |
| `causal_graph/` | the adapter over probability-flow: load, skeleton, reveal-game numbers, write-back, the review's number and structure edits |
| `pf_core`, `gating` | graph structure helpers; gate effects and their wording |
| `calibration`, `describe` | bands, reserved words, implied conditionals; templates and numeric sentences |
| `document`, `decorated` | writing the decorated document; reading one |
| `checkpoint` | the decoration checkpoint and the rebuild of a finished run |
| `preflight` | the input refusals, before any call |
| `mock` | the offline oracle mock (the `mock` backend; tests) |
| `client`, `schemas` | model access (`client.CALL_KINDS`: every call kind's routing task and effort); the structured types |
| `contracts`, `errors`, `run_checks` | the run files as types; what a failure means; the end-of-run checks |
| `viewer/`, `cg_tree`, `ranking` | the viewer and pf's picture with click targets; the link-ranking judge |
| `layout`, `util` | every file name of a run folder; shared plumbing |


---

## Docs

The review model's rubric (Part A judging, Part B editing) is
[nl_wrapper/graph-review-rubric.md](nl_wrapper/graph-review-rubric.md).
The developer docs are kept outside the repository: `CLAUDE.md` (the
rules for changing code), `docs/ARCHITECTURE.md` (how it works and why)
and `docs/decisions.md` (every ruling, with its evidence).

---

## Tests

```bash
PYTHONPATH=/path/to/probability-flow:. python -m pytest tests -q
ruff check nl_wrapper tools tests
```

Every test runs offline against the mock pipeline; tests that need a
probability-flow document skip themselves without the 1.x package, and the
client's live round trips run only when an API key is set.

---

## Versions

nl-wrapper is versioned semantically. MAJOR means a saved file or setting
stops working; MINOR means the same run gives different output (a prompt,
check or default changed); PATCH means a fix that changes neither. The
rules, the release steps and every release are in
[CHANGELOG.md](CHANGELOG.md). Each run records the version that made it
(`nl_wrapper_version` in `summary.json` and `run-config.json`).
