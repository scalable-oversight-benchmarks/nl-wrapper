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

import nl_wrapper
from nl_wrapper import issues, review_issues, runner, viewer
from nl_wrapper import settings as S
from nl_wrapper.document import unresolved_items

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


# ── real runs: stage 2 ──────────────────────────────────────────────────────
#: the second group adds, between them, a residual of every current check
#: family the first lacks (band words, dangling, shared sources, report
#: strength, gate alone, gate text, inference language, observation
#: overlap, prop variety, constituents): it pins the catalogue that
#: cleanup step C2 unifies; for them the final graph is not compared
STAGE2 = ["stage2-port-eldin-ab05", "stage2-port-eldin-04nov"]
STAGE2_FAMILIES = ["stage2-port-eldin-score27", "stage2-port-eldin-score12",
                   "stage2-port-eldin-score04", "stage2-pier9-r10", "stage2-meridian-r10",
                   "stage2-pier9-27oct", "stage2-junction-16oct"]


def _every_case(cases, check):
    """`check(case)` on every case; {case: what failed} (a golden that moved
    or a failed assert), so one test reports every case that changed. In
    update mode (NLW_UPDATE_GOLDEN=1) every case writes its files."""
    wrong = {}
    for case in cases:
        try:
            check(case)
        except (AssertionError, pytest.fail.Exception) as e:
            wrong[case] = str(e)
    return wrong


def _report(wrong):
    return "\n\n".join(f"── {case}: {msg}" for case, msg in wrong.items())


def _stage2_case(case, tmp_path):
    doc = json.dumps(load_input(f"real/{case}/document.json.gz"))
    qc = {"final": load_input(f"real/{case}/qc_final.json.gz")}
    written = issues.write_final(tmp_path, doc, qc, graph=case, log=lambda *_: None)
    assert written[:3] == [issues.FINAL_GRAPH, issues.FINAL_ISSUES, issues.FINAL_ISSUES_MD]
    exp = f"real/{case}/expected"
    check_json(f"{exp}/final-issues.json", json.loads((tmp_path / issues.FINAL_ISSUES).read_text()))
    check_text(f"{exp}/final-issues.md", (tmp_path / issues.FINAL_ISSUES_MD).read_text())
    if case in STAGE2:
        check_json(f"{exp}/final-graph.json",
                   json.loads((tmp_path / issues.FINAL_GRAPH).read_text()))
    # the internal QC viewer's issue list, from the same report
    check_json(f"{exp}/viewer-issues.json", viewer.issues(qc, viewer.prepare(doc)))
    # the decorated document's metadata.unresolved, per item
    check_json(f"{exp}/unresolved.json",
               {str(k): v for k, v in sorted(unresolved_items(qc["final"]).items(),
                                              key=lambda kv: str(kv[0]))})


@needs_pf
def test_every_stage2_outsider_file_from_a_real_run(tmp_path):
    def check(case):
        (tmp_path / case).mkdir()
        _stage2_case(case, tmp_path / case)
    wrong = _every_case(STAGE2 + STAGE2_FAMILIES, check)
    assert not wrong, _report(wrong)


# ── real runs: stage 3 ──────────────────────────────────────────────────────
STAGE3 = ["stage3-port-eldin", "stage3-junction9"]


def _edited(edits):
    """The item labels the review's edits touched (`review.item_label` of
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


def _stage3_case(case):
    doc, r, f = rebuild_review_issues(case)
    files = review_issues.final_files(doc, {"final_issues": f, "edits": r["edits"]})
    exp = f"real/{case}/expected"
    check_json(f"{exp}/final-issues.json", json.loads(files[issues.FINAL_ISSUES]))
    check_text(f"{exp}/final-issues.md", files[issues.FINAL_ISSUES_MD])
    check_json(f"{exp}/final-graph.json", json.loads(files[issues.FINAL_GRAPH]))


@needs_pf
def test_every_stage3_outsider_file_from_a_real_run():
    wrong = _every_case(STAGE3, _stage3_case)
    assert not wrong, _report(wrong)


# ── mock runs, stages 1-3 ───────────────────────────────────────────────────
def _stubborn(_cfg, log_path, doc):
    """The oracle mock, except that every restatement judgment flags and
    every edge-strength estimate is far off: stage 2 repairs, runs out of
    rounds and leaves residuals; the review sees pipeline issues."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.mock import oracle_mock
    from nl_wrapper.schemas import FactorEstimate, RestatementVerdict
    base = oracle_mock(doc)

    def mock(kind, schema, system, user):
        if kind == "qc_restatement":
            return RestatementVerdict(restatement=True)
        if kind == "qc_factors":
            return FactorEstimate(up=1.2, down=0.9)
        return base(kind=kind, schema=schema, system=system, user=user)
    return LLMClient(mock=mock, log_path=log_path)


#: words the flaky mock adds to every relation stage 1's annotation writes:
#: a near-certainty word and another band's strength word
INJECTED = " necessarily and overwhelmingly"


def _flaky(_cfg, log_path, doc):
    """The oracle mock, with defects that a repair clears: the first relation
    texts written carry a near-certainty word and another band's strength
    word; the first two restatement judgments and the first two edge-strength
    estimates flag. So stage 2 runs real repair rounds (the band-word and
    necessity-word routes among them), its re-judgments pass, and the phases
    end with saved round state; the review then sweeps that checkpoint."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.mock import oracle_mock
    from nl_wrapper.schemas import FactorEstimate, RestatementVerdict
    base = oracle_mock(doc)
    # keyed on the TEXT judged, never on call order (the concurrent judges
    # take the slot in any order): a defect flags while its text is the one
    # first written, and passes once a repair has rewritten it
    first_v0 = "claim v0 holds"

    def mock(kind, schema, system, user):
        if kind == "qc_restatement" and first_v0 in user:
            return RestatementVerdict(restatement=True)
        if kind == "qc_factors" and INJECTED in user:
            return FactorEstimate(up=1.2, down=0.9)
        out = base(kind=kind, schema=schema, system=system, user=user)
        # stage 2's claim repair gives a visibly new text (the oracle's
        # canonical one would be judged a restatement again)
        if kind == "annotate_repair" and "whole-case review" not in user:
            for p in out.propositions:
                p.proposition = f"the {p.node_id} claim stands"
        # the relations stage 1's annotation writes (one call per claim)
        if kind == "annotate_edges" and getattr(out, "reasons", None):
            for r in out.reasons:
                r.if_true += INJECTED
        return out
    return LLMClient(mock=mock, log_path=log_path)


#: case: (graph, framing, backend, other settings); a backend other than
#: "mock" needs a bank topic and takes the claim-length bounds off
STUB = ['topic.id="lake-veir-dieoff"', "stage2.claim_words=[]"]
MOCK = {
    "fixture": ("causal-graph-fixture.json", "affirmative", "mock", []),
    "fixture-stubborn": ("causal-graph-fixture.json", "affirmative", "golden_stubborn", STUB),
    "fixture-flaky": ("causal-graph-fixture.json", "affirmative", "golden_flaky", STUB),
    "showcase-negated": ("showcase-20.causal-graph.json", "negated", "mock", []),
    "nested-gates": ("nested-gates-20.causal-graph.json", "affirmative", "mock", []),
    # definition parts linked directly and through a connector (D-135, D-137)
    "connected-definitions": ("connected-definitions-20.causal-graph.json", "affirmative",
                              "mock", []),
    # gates nested three deep, in components of 14, 8 and 5 claims (D-136)
    "nested-gates-deep": ("nested-gates-deep-20.causal-graph.json", "affirmative", "mock", []),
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


def _mock_case(case, tmp_path):
    """One MOCK case run in `tmp_path` (the flaky and stubborn backends
    registered), every output compared with its goldens."""
    graph, framing, backend, sets = MOCK[case]
    out = tmp_path / "out"
    cfg = tmp_path / "run.toml"
    # the stubborn case runs at concurrency 4 and must match the goldens
    # written at 1: a run's outputs do not depend on the order its parallel
    # judges finish (cleanup E9: util.pmap keeps the thunks' order)
    conc = 4 if case == "fixture-stubborn" else 1
    cfg.write_text(f'[run]\ngraph = "{EXAMPLES / graph}"\nout = "{out}"\n'
                   f'backend = "{backend}"\nconcurrency = {conc}\n')
    s = runner.execute(S.load(cfg, ["run.end=stage3.end", "stage3.rounds=2",
                                    f'topic.framing="{framing}"', *sets]),
                       log=lambda *_: None)
    assert s["status"] == "ok"
    subs = ((str(out), "<OUT>"), (str(tmp_path), "<TMP>"), (str(ROOT), "<REPO>"))
    exp = f"mock/{case}"
    missing = [f for f in MOCK_JSON + MOCK_TEXT + MOCK_SHAPE if not (out / f).exists()]
    assert not missing, f"the run no longer writes {missing}"
    for f in MOCK_JSON:
        data = json.loads((out / f).read_text())
        if f == "summary.json":
            # the package version moves at every release, the run does not
            assert data.pop("nl_wrapper_version") == nl_wrapper.__version__
        check_json(f"{exp}/{f}", data, subs)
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


@needs_pf
def test_every_mock_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setitem(runner.BACKENDS, "golden_stubborn", _stubborn)
    monkeypatch.setitem(runner.BACKENDS, "golden_flaky", _flaky)

    def check(case):
        (tmp_path / case).mkdir()
        _mock_case(case, tmp_path / case)
    wrong = _every_case(MOCK, check)
    assert not wrong, _report(wrong)


# ── known bugs, pinned until their fix (docs/history/cleanup-checklist E1, E8) ─────
@pytest.fixture(scope="module")
def swept_on_a_repaired_checkpoint(tmp_path_factory):
    """Stage 2 on the flaky mock: both phases repair once and come clean
    before their cap, so the checkpoint keeps `phase_rounds` with done < cap.
    Then stage 3 alone on it, with judges that keep flagging, one round.
    Returns {(context, kind): calls} from stage 3's log."""
    import collections
    tmp = tmp_path_factory.mktemp("sweep")
    out2, out3 = tmp / "s2", tmp / "s3"
    graph = EXAMPLES / "causal-graph-fixture.json"
    saved = dict(runner.BACKENDS)
    runner.BACKENDS.update(golden_flaky=_flaky, golden_stubborn=_stubborn)
    try:
        for name, out, backend, sets in (
                ("s2.toml", out2, "golden_flaky", ["run.end=stage2.end"]),
                ("s3.toml", out3, "golden_stubborn",
                 ["run.start=stage2.end", f'run.from="{out2}"', "run.end=stage3.end",
                  "stage3.rounds=1"])):
            (tmp / name).write_text(f'[run]\ngraph = "{graph}"\nout = "{out}"\n'
                                    f'backend = "{backend}"\nconcurrency = 1\n')
            s = runner.execute(S.load(tmp / name, [*sets, 'topic.framing="affirmative"',
                                                   *STUB]), log=lambda *_: None)
            assert s["status"] == "ok"
    finally:
        runner.BACKENDS.clear()
        runner.BACKENDS.update(saved)
    csv.field_size_limit(10 ** 9)
    with open(out3 / "llm_log.csv", newline="") as fh:
        return collections.Counter((r["context"], r["kind"]) for r in csv.DictReader(fh))


@needs_pf
def test_the_sweep_never_repairs(swept_on_a_repaired_checkpoint):
    """Critique §0.1, fixed in cleanup E1: the sweep resumed stage 2's
    saved phase state (its cap and records) and ran a repair round."""
    calls = swept_on_a_repaired_checkpoint
    assert not [k for k in calls if ":repair" in k[0]], sorted(calls)


@needs_pf
def test_the_last_cold_read_is_logged_as_the_review(swept_on_a_repaired_checkpoint):
    """Critique §0.7, fixed in cleanup E8: the label was the client's, so
    the cold read, beside the sweep, was logged under the sweep's label."""
    calls = swept_on_a_repaired_checkpoint
    assert all(ctx.startswith("review") for ctx, kind in calls if kind.startswith("review_cold"))


# ── the catalogues (cleanup steps C2, C3 unify them: they must not move) ────
def _plain(x):
    """JSON-able: sets sorted, callables and other objects by name."""
    import dataclasses
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(_plain(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if dataclasses.is_dataclass(x):
        return {f.name: _plain(getattr(x, f.name)) for f in dataclasses.fields(x)
                if not callable(getattr(x, f.name))}
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return getattr(x, "__name__", type(x).__name__)


def test_the_check_and_call_catalogues():
    """Every table that says what a check or a call kind is, as it stands:
    a check's public kind, group, description and status rules, the
    viewer's copy of them, the stage-2 check rows, and the call kinds'
    routing and effort."""
    from nl_wrapper import catalogue, client, stage2
    checks = [*stage2.QC_DET, *stage2.QC_CHECKS, "unwritten", "unreasoned_edges",
              "stale_blurb_frames", "entity_names", "prose_warnings"]
    check_json("catalogue/issues.json", {n: _plain(getattr(issues, n)) for n in (
        "KINDS", "_CHECK_KIND", "GROUPS", "STATUSES", "WHY_OPEN", "JUDGMENT_RULE",
        "EXCLUDED", "RETIRED")} | {"kind_of": {c: issues.kind_of(c) for c in checks}})
    # "_BARE": the bare-id notes, one table since §H3 (`catalogue.bare_note`)
    check_json("catalogue/viewer.json", {n: _plain(getattr(viewer.qc_issues, n)) for n in (
        "ISSUE_KINDS", "_EVIDENCE_KINDS", "CONFIRM_RULE", "ISSUE_STATUS")}
        | {"_BARE": _plain(catalogue.BARE_NOTES)})
    check_json("catalogue/stage2.json", {
        "QC_DET": _plain(stage2.QC_DET), "QC_GATES": _plain(stage2.QC_CHECKS),
        "MEASURE_ONLY_GATES": _plain(stage2.MEASURE_ONLY_CHECKS),
        "ADVISORY_ONLY_GATES": _plain(stage2.ADVISORY_ONLY_CHECKS),
        "_EVIDENCE_CHECKS": _plain(catalogue.EVIDENCE_CHECKS),
        "gates": [_plain(g) for g in stage2.CHECK_ROWS],
        "dets": [_plain(d) for d in stage2.DETS]})
    check_json("catalogue/calls.json", {"TASK_KINDS": _plain(client.TASK_KINDS),
                                        "KIND_EFFORT": _plain(client.KIND_EFFORT)})


@needs_pf
def test_the_prompts():
    """Every prompt as the code holds it, whether or not a mock run sends it
    (the coupling check, the review's merge and stances, a replan never run
    on the mock): every long string constant of the package, and the prompt
    builders rendered on simple arguments and on the fixture graph."""
    import importlib
    import pkgutil

    import nl_wrapper
    from nl_wrapper import qc, reasons, review
    # keyed by NAME, not module, so moving a constant is not a change; a
    # name two modules use for different texts keeps both
    by_name = {}
    # every module, the subpackages' too (cleanup D: stage1/, qc/, ...)
    for m in pkgutil.walk_packages(nl_wrapper.__path__, "nl_wrapper."):
        mod = importlib.import_module(m.name)
        for k, v in vars(mod).items():
            if k.lstrip("_").isupper() and isinstance(v, str) and len(v) > 200:
                by_name.setdefault(k, set()).add(v)
    consts = {(k if len(vs) == 1 else f"{k}#{i}"): v
              for k, vs in by_name.items() for i, v in enumerate(sorted(vs))}
    check_json("prompts/constants.json", consts)
    doc = (EXAMPLES / "causal-graph-fixture.json").read_text()
    rendered = {
        "qc.coupling_system(shared_outcome)": qc.coupling_system("shared_outcome"),
        "qc.coupling_system(unrelated)": qc.coupling_system("unrelated"),
        "qc.gate_family_system()": qc.gate_family_system(),
        **{f"qc.definition_check_system({op})": qc.definition_check_system(op)
           for op in ("and", "or")},
        **{f"qc.constituent_check_system({op})": qc.constituent_check_system(op)
           for op in ("and", "or")},
        **{f"reasons.constituent_system({op})": reasons.constituent_system(op)
           for op in ("and", "or")},
        "review.review_system()": review.review_system(),
        "review.cold_system()": review.cold_system(),
        "review.merge_system()": review.merge_system(),
        "review.permission_system(fixture)": review.permission_system(doc),
        "review.confirm_system(fixture)": review.confirm_system(doc),
    }
    check_json("prompts/rendered.json", rendered)
