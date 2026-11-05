"""Golden tests: the safety net for the cleanup (tests/golden/README.md).

Two kinds, both offline and model-free:

- REAL: the outsider files rebuilt from recorded real runs (stage 2's
  `final` section and decorated document; stage 3's review.json, reviewed
  graph and the stage-2 state it started from), compared with what the code
  wrote when the goldens were last updated.
- MOCK: whole runs (stages 1-3, two review rounds) on the oracle mock through
  the config runner, every output file normalized and compared, plus the
  calls made (kind, context, effort, and hashes of their prompts) and the
  distinct system prompt of every call kind.

A failure means behaviour changed. If the change is meant, rewrite the
goldens with NLW_UPDATE_GOLDEN=1 and read the diff before committing."""
import csv
import json
from pathlib import Path

import pytest
from _golden import check_json, check_text, load_input, sha, shape
from _support import needs_pf

from nl_wrapper import cg_viewer, issues, review_issues, runner
from nl_wrapper import settings as S

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


# ── real runs: stage 2 ──────────────────────────────────────────────────────
STAGE2 = ["stage2-port-eldin-ab05", "stage2-port-eldin-04nov"]


@needs_pf
@pytest.mark.parametrize("case", STAGE2)
def test_stage2_outsider_files_from_a_real_run(case, tmp_path):
    doc = json.dumps(load_input(f"real/{case}/document.json.gz"))
    qc = {"final": load_input(f"real/{case}/qc_final.json.gz")}
    written = issues.write_final(tmp_path, doc, qc, graph=case, log=lambda *_: None)
    assert written[:3] == [issues.FINAL_GRAPH, issues.FINAL_ISSUES, issues.FINAL_ISSUES_MD]
    exp = f"real/{case}/expected"
    check_json(f"{exp}/final-issues.json", json.loads((tmp_path / issues.FINAL_ISSUES).read_text()))
    check_text(f"{exp}/final-issues.md", (tmp_path / issues.FINAL_ISSUES_MD).read_text())
    check_json(f"{exp}/final-graph.json", json.loads((tmp_path / issues.FINAL_GRAPH).read_text()))
    # the internal QC viewer's issue list, from the same report
    check_json(f"{exp}/viewer-issues.json", cg_viewer.issues(qc, cg_viewer.prepare(doc)))


# ── real runs: stage 3 ──────────────────────────────────────────────────────
STAGE3 = ["stage3-port-eldin", "stage3-junction9"]


def _edited(edits):
    """The item labels the review's edits touched (`review._item_label` of
    `History.edited`), from the recorded edits."""
    out = set()
    for e in edits:
        for a in e.get("actions") or []:
            it = a.get("items") or []
            out |= ({f"{it[0]}->{it[1]}"} if len(it) == 2
                    else {f"report of {it[0]}", it[0]} if it else set())
    return out


def rebuild_review_issues(case):
    """`review_issues.build` as `review.review` calls it, on the recorded run."""
    r = load_input(f"real/{case}/review.json.gz")
    doc = json.dumps(load_input(f"real/{case}/reviewed_graph.json.gz"))
    pre = (json.dumps(load_input(f"real/{case}/pre_document.json.gz")),
           load_input(f"real/{case}/pre_qc_final.json.gz"))
    rounds = [*(r.get("earlier_rounds") or []), r]
    f = review_issues.build(
        doc, sweep_final=(r.get("sweep") or {}).get("final"), pre_review=pre,
        edited=_edited(r["edits"]), edits=r["edits"], last_round=r, rnd=len(rounds),
        cold=r["cold_review"]["findings"],
        cold_confirmation=r.get("last_cold_confirmation") or {},
        rounds=[{"round": k, "findings": rr["report"]["step1"]}
                for k, rr in enumerate(rounds, 1)],
        graph=case)
    return doc, r, f


@needs_pf
@pytest.mark.parametrize("case", STAGE3)
def test_stage3_outsider_files_from_a_real_run(case):
    doc, r, f = rebuild_review_issues(case)
    files = review_issues.final_files(doc, {"final_issues": f, "edits": r["edits"]})
    exp = f"real/{case}/expected"
    check_json(f"{exp}/final-issues.json", json.loads(files[issues.FINAL_ISSUES]))
    check_text(f"{exp}/final-issues.md", files[issues.FINAL_ISSUES_MD])
    check_json(f"{exp}/final-graph.json", json.loads(files[issues.FINAL_GRAPH]))


# ── mock runs, stages 1-3 ───────────────────────────────────────────────────
def _stubborn(_cfg, log_path, doc):
    """The oracle mock, except that every restatement judgment flags and
    every edge-strength estimate is far off: stage 2 repairs, runs out of
    rounds and leaves residuals; the review sees pipeline issues."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.pipeline import oracle_mock
    from nl_wrapper.schemas import FactorEstimate, RestatementVerdict
    base = oracle_mock(doc)

    def mock(kind, schema, system, user):
        if kind == "qc_restatement":
            return RestatementVerdict(restatement=True)
        if kind == "qc_factors":
            return FactorEstimate(up=1.2, down=0.9)
        return base(kind=kind, schema=schema, system=system, user=user)
    return LLMClient(mock=mock, log_path=log_path)


#: case: (graph, framing, backend, other settings); a backend other than
#: "mock" needs a bank topic and takes the claim-length bounds off
STUB = ['topic.id="lake-veir-dieoff"', "stage2.claim_words=[]"]
MOCK = {
    "fixture": ("causal-graph-fixture.json", "affirmative", "mock", []),
    "fixture-stubborn": ("causal-graph-fixture.json", "affirmative", "golden_stubborn", STUB),
    "showcase-negated": ("showcase-20.causal-graph.json", "negated", "mock", []),
    "nested-gates": ("nested-gates-20.causal-graph.json", "affirmative", "mock", []),
}

#: output files compared as normalized JSON / as text; checkpoints by shape
MOCK_JSON = ["summary.json", "stage1_state.json", "qc_report.json", "decorated-causal-graph.json",
             "final-issues.json", "final-graph.json",
             "review/review.json", "review/qc_report.json", "review/reviewed-graph.json",
             "review/final-issues.json", "review/final-graph.json", "review/review-summary.json",
             "review/round-1/round-summary.json"]
MOCK_TEXT = ["final-issues.md", "review/final-issues.md", "review/review.md",
             "review/review-summary.md"]
MOCK_SHAPE = ["decoration_checkpoint.json", "review/review_checkpoint.json",
              "checkpoints/stage1.end.json", "checkpoints/stage2.end.json"]


def _calls(out):
    """The calls a run made, order-free (the concurrent judges finish in any
    order): per call its kind, context, effort and hashes of its prompts and
    output; and each kind's distinct system prompts, in full."""
    csv.field_size_limit(10 ** 9)
    with open(out / "llm_log.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    calls = sorted([r["kind"], r["context"], r["effort"], sha(r["system"]), sha(r["user"]),
                    sha(r["output"])] for r in rows)
    prompts = {}
    for r in rows:
        prompts.setdefault(r["kind"], set()).add(r["system"])
    return calls, {k: sorted(v) for k, v in sorted(prompts.items())}


@needs_pf
@pytest.mark.parametrize("case", list(MOCK))
def test_a_mock_run_end_to_end(case, tmp_path, monkeypatch):
    graph, framing, backend, sets = MOCK[case]
    monkeypatch.setitem(runner.BACKENDS, "golden_stubborn", _stubborn)
    out = tmp_path / "out"
    cfg = tmp_path / "run.toml"
    # concurrency 1: with more, a check's findings (and so the review's
    # ledger numbers P1, P2, ...) come in the order the judges finished
    cfg.write_text(f'[run]\ngraph = "{EXAMPLES / graph}"\nout = "{out}"\n'
                   f'backend = "{backend}"\nconcurrency = 1\n')
    s = runner.execute(S.load(cfg, ["run.end=stage3.end", "stage3.rounds=2",
                                    f'topic.framing="{framing}"', *sets]),
                       log=lambda *_: None)
    assert s["status"] == "ok"
    subs = ((str(out), "<OUT>"), (str(tmp_path), "<TMP>"), (str(ROOT), "<REPO>"))
    exp = f"mock/{case}"
    missing = [f for f in MOCK_JSON + MOCK_TEXT + MOCK_SHAPE if not (out / f).exists()]
    assert not missing, f"the run no longer writes {missing}"
    for f in MOCK_JSON:
        check_json(f"{exp}/{f}", json.loads((out / f).read_text()), subs)
    for f in MOCK_TEXT:
        text = (out / f).read_text()
        for old, new in subs:
            text = text.replace(old, new)
        check_text(f"{exp}/{f}", text)
    check_json(f"{exp}/checkpoint-shapes.json",
               {f: shape(json.loads((out / f).read_text())) for f in MOCK_SHAPE})
    check_json(f"{exp}/files-written.json",
               sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
    calls, prompts = _calls(out)
    check_json(f"{exp}/calls.json", calls)
    check_json(f"{exp}/system-prompts.json", prompts, subs)
