# Golden files

Pinned outputs for `tests/test_golden.py`: the safety net for refactoring.
A change that alters what the pipeline writes, what it sends to the model, or
the layout of its saved state fails here, with a diff.

## What is pinned

**`real/<case>/`**: outsider files rebuilt with no model calls from
recorded real runs. The inputs are gzipped (`*.json.gz`); the outputs are in
`expected/`.

| Case | From | Rebuilds |
|---|---|---|
| `stage2-port-eldin-ab05` | `runs/old/gen20-s437/ab-05-nov/new` (decorated document, `qc_report.final`) | `issues.write_final`: final-issues.json / .md, final-graph.json; the internal viewer's issue list (`viewer.issues`) |
| `stage2-port-eldin-04nov` | `runs/old/gen20-s437/opus-04-nov-port-eldin` (older format: `unjudged_final` items, gate errors) | the same |
| `stage2-port-eldin-score27`, `-score12`, `-score04`, `stage2-pier9-r10`, `stage2-meridian-r10`, `stage2-pier9-27oct`, `stage2-junction-16oct` | the s1score arms (05-nov) and four October gen-145 runs | the same, minus final-graph.json; between them a residual of every current check family the first two lack |
| `stage3-port-eldin` | `runs/old/gen20-s437/s1score-05-nov/review-ab05-new/review` plus the stage-2 state it started from | `review_issues.build` as `review.review` calls it, then `review_issues.final_files` |
| `stage3-junction9` | `runs/old/gen20-s145/opus-30-oct-junction9-r12topic/.../review-rounds-2` (its `round1` keys renamed to `step1`) | the same |

**`mock/<case>/`**: whole runs on the oracle mock through the config runner
(stages 1–3, `stage3.rounds = 2`, concurrency 1 except `fixture-stubborn`, at 4):

| Case | Graph | Notes |
|---|---|---|
| `fixture` | `examples/causal-graph-fixture.json` | affirmative framing |
| `fixture-stubborn` | the same | every restatement judgment flags and every edge estimate is far off, so stage 2 repairs, runs out and leaves residuals |
| `fixture-flaky` | the same | relations come with a near-certainty word and another band's word, and the first claim reads as a restatement (keyed on the text, so deterministic): both phases repair once and come clean, the band-word and necessity-word routes included |
| `showcase-negated` | `examples/showcase-20.causal-graph.json` | negated framing |
| `nested-gates` | `examples/nested-gates-20.causal-graph.json` | gates three deep |

For each mock case:
- **The output files, as normalized JSON or text:**
  - `summary.json` and `stage1_state.json`;
  - `qc_report.json` and the decorated document;
  - both stages' outsider files;
  - `review.json` and the reviewed graph;
  - the round summary.
- **`checkpoint-shapes.json`:** the key layout of the checkpoints. That layout is the resume contract.
- **`files-written.json`:** every file the run wrote.
- **`calls.json`:** every model call, sorted, as kind, context, effort, and hashes of its system prompt, user prompt and output.
- **`system-prompts.json`:** every call kind's distinct system prompts, in full, so a prompt change shows as a readable diff.

Every real stage-2 case also pins `metadata.unresolved`
(`pipeline.unresolved_items`, as `unresolved.json`).

**`catalogue/`**: every table that says what a check or a call kind is:
`issues.KINDS` and its kin, the viewer's copies, the stage-2 check rows,
and `client.TASK_KINDS` / `KIND_EFFORT`. Cleanup steps C2 and C3 unify
these, and the output must not move.

**`prompts/`**:
- `constants.json`: every long string constant in the package, keyed by
  name so a move doesn't change it;
- `rendered.json`: the prompt builders rendered on simple arguments and on
  the fixture. This covers prompts no mock run sends: the coupling check,
  the review's merge.

**Known bugs** are pinned as strict xfails (`test_the_sweep_never_repairs`,
`test_the_last_cold_read_is_logged_as_the_review`). Their fix commits turn
them green and remove the mark.

Normalization drops the clock (`wall_s`, `timestamp`, `duration_s`,
`waited_s`) and replaces the temporary paths (`<OUT>`, `<TMP>`, `<REPO>`).
Findings keep their order: a run's outputs do not depend on the order its
parallel judges finish (`util.pmap`), and `fixture-stubborn` runs at
concurrency 4 against goldens that hold at 1.

## Updating

```bash
NLW_UPDATE_GOLDEN=1 PYTHONPATH=<probability-flow> python -m pytest -q tests/test_golden.py
```

Only after a change that is MEANT to alter behaviour. Read the diff of
`tests/golden/` before committing it. During a refactor that is supposed to
change nothing, never update: a failure is the regression.

To add a real case, copy its inputs with the same layout: gzipped with
`mtime=0`, a review.json trimmed to the keys `rebuild_review_issues` reads.
Then add it to `STAGE2` / `STAGE3` and update.

Retired checks stripped (2026-11-10): the inputs' `plan_fidelity_gate`
and `observation_overlap` entries were removed when the pipeline dropped
its list of retired checks; the issues files they give are unchanged.
