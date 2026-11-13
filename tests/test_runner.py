"""The config runner (nl_wrapper.runner) and its settings (nl_wrapper.settings):
loading and validation, the start and end points, snapshots, stage 3, and the
command line. Offline: the oracle mock backend."""
import json
from pathlib import Path

import pytest
from _support import needs_pf

from nl_wrapper import runner
from nl_wrapper import settings as S

FIXTURE = Path(__file__).resolve().parent.parent / "examples" / "causal-graph-fixture.json"


def _config(tmp_path, name="run.toml", **sections):
    """A TOML config in tmp_path: the mock backend on the fixture, plus
    `sections` {"run": {...}, ...} (strings quoted, others as TOML)."""
    sec = {"run": {"graph": str(FIXTURE), "out": str(tmp_path / "out"), "backend": "mock",
                   "concurrency": 4}}
    for k, v in sections.items():
        sec.setdefault(k, {}).update(v)
    lines = []
    for k, kv in sec.items():
        lines.append(f"[{k}]")
        lines += [f"{key} = {json.dumps(val)}" for key, val in kv.items()]
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n")
    return p


# ── settings ───────────────────────────────────────────────────────────────
def test_defaults_file_overrides_and_relative_paths(tmp_path):
    """A setting comes from the defaults, the file, then --set; a relative
    path is read against the config's own folder."""
    cfg = S.load(_config(tmp_path, stage2={"claim_rounds": 2}),
                 ["run.end=stage3.end", "stage3.rounds=1", 'topic.framing="negated"'])
    assert cfg.run.backend == "mock" and cfg.run.effort == "medium"
    assert cfg.stage2.claim_rounds == 2 and cfg.stage2.text_rounds == 3
    assert cfg.run.end == "stage3.end" and cfg.stage3.rounds == 1
    assert cfg.topic.framing == "negated"
    assert cfg.to_dict()["run"]["from"] == "" and len(cfg.digest()) == 16
    (tmp_path / "g.json").write_text(FIXTURE.read_text())
    p = tmp_path / "run.toml"
    p.write_text('[run]\ngraph = "g.json"\nout = "out"\nbackend = "mock"\n')
    cfg = S.load(p)
    assert cfg.run.graph == str(tmp_path / "g.json") and cfg.run.out == str(tmp_path / "out")


BAD_SETTINGS = [
    (["run.colour=1"], "run.colour: no such setting"),
    (["stage9.x=1"], "[stage9]: no such section"),
    (["run.concurrency=\"many\""], "run.concurrency: expected int"),
    (["run.backend=\"groq\""], "'groq' is not one of"),
    (["run.start=stage2.end", "run.end=stage2.annotated"], "comes after run.end"),
    (["run.end=stage2.claims.round9"], "past the settings' rounds"),
    (["run.end=stage3.round2.review"], "only round 1's review"),
    (["run.end=stage4.end"], "is no point"),
    (["run.backend=\"api\""], "topic.id: a bank topic id is required"),
    (["topic.framing=\"benchmark\""], "needs topic.source = benchmark"),
    (["stage2.claim_words=[30, 8]"], "stage2.claim_words"),
    (["advanced.models={a = \"anthropic/x\"}"], "per-task routing needs backend = api"),
]


def test_validation_lists_every_problem_before_any_call(tmp_path):
    path = _config(tmp_path)
    wrong = {}
    for sets, message in BAD_SETTINGS:
        try:
            S.load(path, sets)
        except S.ConfigError as e:
            if message not in str(e):
                wrong[" ".join(sets)] = f"message lacks {message!r}: {e}"
        else:
            wrong[" ".join(sets)] = "no ConfigError"
    assert not wrong, wrong


def test_points_are_ordered_on_the_run_path():
    order = ["stage1.start", "stage1.check0", "stage1.replan1", "stage1.replan2",
             "stage1.end", "stage2.annotated", "stage2.claims.round1",
             "stage2.claims.round2", "stage2.claims.end", "stage2.generated",
             "stage2.texts.round1", "stage2.end", "stage3.round1.review",
             "stage3.round1", "stage3.round2", "stage3.end"]
    ranks = [S.point_rank(p) for p in order]
    assert None not in ranks and ranks == sorted(ranks)
    assert S.point_round("stage2.texts.round2") == ("texts", 2)
    assert S.point_round("stage3.round1.review") == ("review", 1)
    assert S.point_round("stage2.end") is None and S.point_rank("stage2.claims") is None


# ── the runner ─────────────────────────────────────────────────────────────
def _run(path, sets=(), log=None):
    return runner.execute(S.load(path, list(sets)), log=log or (lambda *_: None))


def _kinds(out):
    import csv
    csv.field_size_limit(10 ** 9)
    with open(Path(out) / "llm_log.csv", newline="") as f:
        return [r["kind"] for r in csv.DictReader(f)]


@needs_pf
def test_a_run_writes_its_files_and_stage3_runs_alone_on_it(tmp_path):
    """A run writes its files and a snapshot at every point. It ends with
    the review by default (D-218, the user, 2026-11-13); `run.end =
    "stage2.end"` stops before it, and stage 3 then runs alone from that
    finished run into a new folder."""
    s0 = _run(_config(tmp_path, "run0.toml"), [f'run.out="{tmp_path / "out0"}"'])
    assert s0["status"] == "ok" and s0["end"] == "stage3.end"
    assert (tmp_path / "out0" / "review" / "review.json").exists()
    s = _run(_config(tmp_path, run={"end": "stage2.end"}))
    out = tmp_path / "out"
    assert s["status"] == "ok" and s["end"] == "stage2.end" and s["calls"] > 0
    # stage 2's failed writes and repairs are listed, not only in
    # qc_report.json (§9): the mock run has none
    assert s["generation_errors"] == []
    for f in ("decorated-causal-graph.json", "qc_report.json", "run-config.json",
              "summary.json", "llm_log.csv", "final-issues.json"):
        assert (out / f).exists(), f
    snaps = {p.name for p in (out / "checkpoints").iterdir()}
    for p in ("stage1.check0.stage1_state.json", "stage1.end.json",
              "stage2.annotated.json", "stage2.claims.end.json",
              "stage2.generated.json", "stage2.end.json"):
        assert p in snaps, p
    cfg = json.loads((out / "run-config.json").read_text())
    assert cfg["settings"]["run"]["backend"] == "mock" and cfg["digest"]
    assert not (out / "review").exists()
    # stage 3 alone, from the finished run, into a new folder
    s2 = _run(_config(tmp_path, "run2.toml"),
              [f'run.out="{tmp_path / "out3"}"', "run.start=stage2.end",
               f'run.from="{out}"', "run.end=stage3.round1.review"])
    assert s2["status"] == "ok" and (tmp_path / "out3" / "review" / "review.json").exists()
    assert s2["review"]["folder"] == str(tmp_path / "out3" / "review")
    assert not (tmp_path / "out3" / "decorated-causal-graph.json").exists()
    kinds = _kinds(tmp_path / "out3")
    assert "annotate_edges" not in kinds and any(k.startswith("review") for k in kinds)


@needs_pf
def test_a_run_stops_at_its_end_point_and_another_starts_there(tmp_path):
    """A run stops at its end point, or at the next point when it never
    passes it; a new run folder starts from the stopped run's snapshot,
    which must exist and be of the same graph."""
    s = _run(_config(tmp_path), ["run.end=stage2.annotated"])
    out = tmp_path / "out"
    assert s["status"] == "stopped" and s["stopped_at"] == "stage2.annotated"
    assert not (out / "decorated-causal-graph.json").exists()
    # a new run folder starts from it: no stage 1, no claim written again
    s2 = _run(_config(tmp_path, "run2.toml"),
              [f'run.out="{tmp_path / "out2"}"', "run.start=stage2.annotated",
               f'run.from="{out}"'])
    assert s2["status"] == "ok"
    kinds = _kinds(tmp_path / "out2")
    assert "annotate_edges" not in kinds and "branches" not in kinds
    assert (tmp_path / "out2" / "decorated-causal-graph.json").exists()
    assert not (out / "decorated-causal-graph.json").exists()     # the source untouched
    # no snapshot to start from; a snapshot of another graph
    cfg = S.load(_config(tmp_path, "run3.toml"), ["run.start=stage2.generated",
                                                  f'run.from="{tmp_path / "nowhere"}"'])
    with pytest.raises(S.ConfigError, match="no snapshot"):
        runner.execute(cfg, log=lambda *_: None)
    other = tmp_path / "other.json"
    doc = json.loads(FIXTURE.read_text())
    doc["variables"] = doc["variables"][:-1] + [{**doc["variables"][-1]}]
    other.write_text(json.dumps(doc))
    prev = json.loads((out / "run-config.json").read_text())
    prev["settings"]["run"]["graph"] = str(other)
    prev["graph_sha256"] = runner.graph_hash(other.read_text())
    (out / "run-config.json").write_text(json.dumps(prev))
    cfg = S.load(_config(tmp_path, "run4.toml"),
                 [f'run.out="{tmp_path / "out4"}"', "run.start=stage2.annotated",
                  f'run.from="{out}"'])
    with pytest.raises(S.ConfigError, match="decorated another graph"):
        runner.execute(cfg, log=lambda *_: None)
    # the mock's claims come clean at pass 1, so the claim phase has no
    # round 2: the run stops at the next point instead of running on
    s = _run(_config(tmp_path, "run5.toml"), [f'run.out="{tmp_path / "out5"}"',
                                              "run.end=stage2.claims.round2"])
    assert s["status"] == "stopped" and s["stopped_at"] == "stage2.claims.end"


@needs_pf
def test_stage1_end_writes_the_plan_and_a_stage1_start_resumes_it(tmp_path):
    s = _run(_config(tmp_path), ["run.end=stage1.end"])
    out = tmp_path / "out"
    assert s["status"] == "stopped" and (out / "topic.json").exists()
    s2 = _run(_config(tmp_path, "run2.toml"),
              [f'run.out="{tmp_path / "out2"}"', "run.start=stage1.check0",
               f'run.from="{out}"'])
    assert s2["status"] == "ok" and "branches" not in _kinds(tmp_path / "out2")


@needs_pf
def test_a_review_that_gave_no_result_fails_the_run(tmp_path, monkeypatch):
    """A review whose review call failed after every retry is not a
    finished run: the status is `failed` and the summary says why (it read
    `ok`, with a review of no rounds: the Triton run of 2026-11-13).
    Starting the run again makes the review."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.mock import oracle_mock

    def no_review(_cfg, log_path, doc):
        base = oracle_mock(doc)

        def mock(kind, schema, system, user):
            if kind == "review":
                raise RuntimeError("the transport is down")
            return base(kind=kind, schema=schema, system=system, user=user)
        return LLMClient(mock=mock, log_path=log_path)
    monkeypatch.setitem(runner.BACKENDS, "no-review", no_review)
    path = _config(tmp_path, topic={"id": "lake-veir-dieoff"})
    with pytest.raises(runner.ReviewFailed, match="the review call failed"):
        _run(path, ['run.backend="no-review"', "stage2.claim_words=[]"])
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["status"] == "failed" and "the review call failed" in s["error"]
    assert s["review"]["error"] and s["review"]["rounds"] is None
    again = _run(path)                    # stages 1 and 2 resume; the review runs
    assert again["status"] == "ok" and again["review"]["rounds"]
    assert again["review"]["cold_read_failed"] == [] and "error" not in again["review"]


@needs_pf
def test_a_run_folder_is_resumed_by_its_own_graph_and_its_own_start_only(tmp_path):
    """Before any call: a folder that holds a run of another graph FILE is
    refused (two versions of a benchmark reuse file names, and a resume
    would put the old run's texts on the new graph's numbers), and so is a
    run from stage 1 into a folder that holds only the review of a stage 2
    kept elsewhere (it would plan and write the case again under that
    review). Both from the Triton run of 2026-11-13."""
    path = _config(tmp_path, run={"end": "stage2.end"})
    _run(path)
    out = tmp_path / "out"
    assert json.loads((out / "run-config.json").read_text())["graph_sha256"]
    # the same file name and claims, other numbers: another graph file
    other = tmp_path / "v2" / FIXTURE.name
    other.parent.mkdir()
    doc = json.loads(FIXTURE.read_text())
    doc.setdefault("metadata", {})["seed"] = "another version"
    other.write_text(json.dumps(doc))
    with pytest.raises(S.ConfigError, match="holds a run of another graph file"):
        _run(path, [f'run.graph="{other}"'])
    assert runner.check_folder(S.load(path, [f'run.graph="{other}"', "run.resume=false"]),
                               other.read_text()) == []
    # the review alone, into a folder of its own: it names where it started
    sets = [f'run.out="{tmp_path / "rev"}"', "run.end=stage3.end"]
    s = _run(path, [*sets, "run.start=stage2.end", f'run.from="{out}"'])
    assert s["status"] == "ok" and s["from"] == str(out)
    with pytest.raises(S.ConfigError, match="holds the review of a stage 2 kept elsewhere"):
        _run(path, sets)
    again = _run(path, [*sets, "run.start=stage2.end", f'run.from="{out}"'])
    assert again["status"] == "ok" and again["calls"] == 0
    # run-config.json keeps every launch into the folder, where each started
    launches = json.loads((tmp_path / "rev" / "run-config.json").read_text())["launches"]
    assert [(x["start"], x["from"]) for x in launches] == [("stage2.end", str(out))] * 2
    assert all(x["started"] and x["digest"] for x in launches)


def test_a_python_that_is_not_in_utf8_cannot_start_a_run(tmp_path, capsys, monkeypatch):
    """Every run file is UTF-8 and the log lines hold arrows and dashes: a
    Python whose default text encoding is another one (a stock Windows
    console: cp1252) is refused before anything is read, with what to set
    (the Triton run of 2026-11-13 crashed on its first log line)."""
    import locale
    assert runner.utf8_or_error() is None
    monkeypatch.setattr(locale, "getpreferredencoding", lambda *_: "cp1252")
    assert runner.main([str(tmp_path / "absent.toml")]) == 2
    err = capsys.readouterr().err
    assert "cp1252" in err and "PYTHONUTF8=1" in err


@needs_pf
def test_the_command_line(tmp_path, capsys, monkeypatch):
    path = _config(tmp_path)
    assert runner.main([str(path), "--check"]) == 0
    assert "config ok" in capsys.readouterr().out
    assert runner.main([str(path), "--set", "run.colour=1"]) == 2
    assert "no such setting" in capsys.readouterr().err
    assert runner.main(["--describe"]) == 0
    text = capsys.readouterr().out
    for k in ("[run]", "from = ", "start = ", "[stage3]", "pair_tries = ", "[advanced]"):
        assert k in text, k
    launched = []

    class _P:
        pid = 1

    monkeypatch.setattr(runner.subprocess, "Popen",
                        lambda cmd, **kw: launched.append(cmd) or _P())
    assert runner.main([str(path), "--set", "run.detach=true"]) == 0
    (cmd,) = launched
    assert cmd[-2:] == ["--set", "run.detach=false"] and str(path) in cmd
    assert (tmp_path / "out" / "runner.log").exists()
    # the installed `nl-wrapper` command names a function that exists (it
    # pointed at the retired pipeline.main until cleanup E7), and the
    # example config checks out
    import importlib
    import tomllib
    root = Path(__file__).resolve().parent.parent
    target = tomllib.loads((root / "pyproject.toml").read_text())["project"]["scripts"][
        "nl-wrapper"]
    module, _, attr = target.partition(":")
    assert callable(getattr(importlib.import_module(module), attr))
    assert runner.main([str(root / "examples" / "run.toml"), "--check"]) == 0
    assert "config ok" in capsys.readouterr().out


@needs_pf
def test_a_start_inside_a_check_phase_counts_on_from_its_round(tmp_path, monkeypatch):
    """A link the restatement check never clears keeps the claim phase
    repairing. A run started at claim round 1's snapshot with
    claim_rounds = 2 makes ONE more repair round (rounds done count
    against the cap) — the same rounds as the run straight through — and
    the phase's record keeps round 1. The phase's repair memory survives
    the checkpoint's JSON."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.mock import oracle_mock
    from nl_wrapper.schemas import RestatementVerdict

    def stubborn(_cfg, log_path, doc):
        base = oracle_mock(doc)

        def mock(kind, schema, system, user):
            if kind == "qc_restatement":
                return RestatementVerdict(restatement=True)
            return base(kind=kind, schema=schema, system=system, user=user)
        return LLMClient(mock=mock, log_path=log_path)
    monkeypatch.setitem(runner.BACKENDS, "stubborn", stubborn)
    sets = ['run.backend="stubborn"', 'topic.id="lake-veir-dieoff"', "stage2.claim_words=[]",
            "stage2.claim_rounds=2"]
    # straight through; its snapshot at claim round 1 is the start point
    _run(_config(tmp_path, "run3.toml"), [*sets, f'run.out="{tmp_path / "out3"}"'])
    ck = json.loads((tmp_path / "out3" / "checkpoints" / "stage2.claims.round1.json")
                    .read_text())
    assert ck["phase_rounds"]["claims"]["done"] == 1
    s2 = _run(_config(tmp_path, "run2.toml"),
              [*sets, f'run.out="{tmp_path / "out2"}"', "run.start=stage2.claims.round1",
               f'run.from="{tmp_path / "out3"}"'])
    assert s2["status"] == "ok"
    # the same rounds as the run straight through (the extra round for a
    # deferred finding included), not two more on top of round 1

    def rounds(out):
        q = json.loads((tmp_path / out / "qc_report.json").read_text())
        c = q["claims"]
        return c["repair_rounds"], [(r["pass"], "repaired" in r) for r in c["rounds"]]
    assert rounds("out2") == rounds("out3")
    assert rounds("out2")[1][0] == (1, True)            # round 1's record kept
    # the phase's repair memory, through the checkpoint's JSON
    from nl_wrapper.stage2 import Ratchet
    r = Ratchet()
    r.observe(("prop", "n1"), "restatement", "- the line", "old text")
    r.observe(("reason", ("a", "b")), "magnitude", "- reads faint", "a text")
    r.observe(("reason", ("a", "b")), "direction", "- reads reversed", "a new text")
    again = Ratchet()
    again.load(json.loads(json.dumps(r.dump())))
    assert again.dump() == r.dump()
    for key in (("prop", "n1"), ("reason", ("a", "b"))):
        assert again.baseline(key) == r.baseline(key) and again.kinds(key) == r.kinds(key)
    assert again.baseline(("reason", ("a", "b"))) == "a text"


def test_the_wheel_ships_every_subpackage_and_data_file():
    """pyproject's package list finds every package directory of
    nl_wrapper (cleanup D split it into subpackages), and its package data
    names files that exist."""
    import tomllib

    from setuptools import find_packages
    root = Path(__file__).resolve().parent.parent
    cfg = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]
    found = set(find_packages(str(root), include=cfg["packages"]["find"]["include"]))
    dirs = {".".join(p.parent.relative_to(root).parts)
            for p in (root / "nl_wrapper").rglob("__init__.py")}
    assert dirs <= found
    for pattern in cfg["package-data"]["nl_wrapper"]:
        assert list((root / "nl_wrapper").glob(pattern)), pattern


def test_the_library_defaults_to_the_mock_and_a_host_can_change_that(tmp_path, monkeypatch):
    """Ruling Q18 (cleanup E21): `python -m nl_wrapper` runs anywhere; the
    harness makes claude-code its default (`set_host_default`), and a config
    that names a backend still wins."""
    monkeypatch.setattr(S, "HOST_DEFAULTS", {})
    assert S.default_config().run.backend == "mock"
    S.set_host_default("run.backend", "claude-code")
    assert S.default_config().run.backend == "claude-code"
    assert 'backend = "claude-code"' in S.describe()
    cfg = tmp_path / "run.toml"
    cfg.write_text(f'[run]\ngraph = "{FIXTURE}"\nout = "{tmp_path / "out"}"\n'
                   'backend = "mock"\n[topic]\nid = "lake-veir-dieoff"\n')
    assert S.load(cfg).run.backend == "mock"                # the config wins
    assert S.load(cfg, ['run.backend="claude-code"']).run.backend == "claude-code"
    with pytest.raises(S.ConfigError, match="no such setting"):
        S.set_host_default("run.colour", 1)
    with pytest.raises(S.ConfigError):
        S.set_host_default("run.concurrency", "many")


def test_the_reports_carry_a_format_and_version_and_readers_check_them():
    """Cleanup E25: qc_report.json and review.json are stamped like the
    issues file; a reader refuses another format or a newer version, and
    reads an unstamped (older) file as version 1."""
    from nl_wrapper import contracts as K
    q = K.stamped({"final": {}}, K.QC_REPORT_FORMAT, K.QC_REPORT_VERSION)
    assert list(q)[:2] == ["format", "version"]
    assert K.check_stamp(q, K.QC_REPORT_FORMAT, K.QC_REPORT_VERSION, "q") is q
    assert K.check_stamp({"final": {}}, K.QC_REPORT_FORMAT, 1, "old")
    with pytest.raises(ValueError, match="not 'nl-wrapper/qc-report'"):
        K.check_stamp({"format": K.REVIEW_FORMAT}, K.QC_REPORT_FORMAT, 1, "x")
    with pytest.raises(ValueError, match="reads up to 1"):
        K.check_stamp({**q, "version": 2}, K.QC_REPORT_FORMAT, 1, "x")


# ── end-of-run checks (cleanup E27) ────────────────────────────────────────
def test_each_end_of_run_check_names_what_broke_it():
    from nl_wrapper import run_checks as RC
    golden = Path(__file__).resolve().parent / "golden" / "mock" / "fixture-stubborn"
    doc = (golden / "decorated-causal-graph.json").read_text()
    qc = json.loads((golden / "qc_report.json").read_text())
    issues = json.loads((golden / "final-issues.json").read_text())
    assert not RC.failed(RC.stage2_checks(doc, qc, issues))
    # an item judged on an old text, a flag the file lost, an issue naming a
    # claim the graph does not have
    final = json.loads(json.dumps(qc["final"]))
    final["coverage"]["edge_gate"]["unjudged_final"] = ["v0->v5"]
    assert RC.unjudged_final(final) == {"ok": False, "left": {"edge_gate": ["v0->v5"]}}
    from nl_wrapper.issues import pipeline_findings
    found = pipeline_findings(doc, qc)
    judged = next(n for n, x in enumerate(found["issues"])
                  if x["origin"]["check"] in RC.JUDGED_CHECKS)
    first = found["issues"][judged]["origin"]["check"]
    lost = {"issues": found["issues"][:judged] + found["issues"][judged + 1:]}
    bad = RC.confirmed_flags_once(qc["final"], lost)
    assert not bad["ok"] and first in bad["mismatch"]
    ghost = {**issues, "issues": [{**issues["issues"][0], "items": [
        {"type": "claim", "id": "no-such-claim"}]}]}
    assert RC.issue_items_exist(doc, ghost)["missing"] == ["I1: claim no-such-claim"]


# ── the topic recipes (cleanup F4; §H6: the file branch had no test) ──────
def test_the_benchmark_recipe_picks_the_topic_and_framing_by_index(tmp_path):
    from nl_wrapper.stage1 import topics
    graph = tmp_path / "graph_07.json"
    graph.write_text(FIXTURE.read_text())
    cfg = S.load(_config(tmp_path, run={"graph": str(graph)},
                         topic={"source": "benchmark", "framing": "benchmark"}))
    assert runner.graph_index(cfg) == 7
    seed, given, negate = runner.resolve_topic(cfg)
    assert seed == topics.TOPICS[7] and given is None
    assert negate is True                          # an odd index: negated
    cfg.topic.index = 52                           # topic.index beats the name
    seed, _g, negate = runner.resolve_topic(cfg)
    assert seed == topics.TOPICS[2] and negate is False      # 52 % 50, whatever the bank holds
    assert len(topics.TOPICS) > topics.BENCHMARK_TOPICS == 50
    cfg.topic.framing = "affirmative"              # an explicit framing wins
    assert runner.resolve_topic(cfg)[2] is False
    # a benchmark graph without an index is a config error
    graph = tmp_path / "unnumbered.json"
    graph.write_text(FIXTURE.read_text())
    cfg = S.load(_config(tmp_path, run={"graph": str(graph)}, topic={"source": "benchmark"}))
    assert runner.graph_index(cfg) is None
    with pytest.raises(S.ConfigError, match="needs an index"):
        runner.resolve_topic(cfg)


def test_a_saved_topic_file_is_the_given_topic(tmp_path):
    """topic.source = "file": a topic.json, or a checkpoint holding one."""
    from nl_wrapper.schemas import BranchHint, SlotEntry, Topic
    topic = Topic(hypothesis="the toll was cut", world="a river town",
                  branch_hints=[BranchHint(branch_id="a", slots=[
                      SlotEntry(node_id="a", entry="the weir stood open")])])
    tj = tmp_path / "topic.json"
    tj.write_text(topic.model_dump_json())
    cfg = S.load(_config(tmp_path, topic={"source": "file", "file": str(tj),
                                          "framing": "negated"}))
    seed, given, negate = runner.resolve_topic(cfg)
    assert seed is None and given == topic and negate is True
    ck = tmp_path / "ck.json"
    ck.write_text(json.dumps({"version": 2, "topic": topic.model_dump()}))
    cfg.topic.file = str(ck)
    assert runner.resolve_topic(cfg)[1] == topic
    # a file written before the tone was retired (D-167) still loads
    ck.write_text(json.dumps({"version": 2, "topic": {**topic.model_dump(), "tone": "plain"}}))
    assert runner.resolve_topic(cfg)[1] == topic


def test_the_api_backend_builds_its_client_without_calling(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-placeholder")   # never sent
    cfg = S.load(_config(tmp_path, run={"backend": "api", "model": "claude-test-model",
                                        "effort": "high"},
                         topic={"id": "lake-veir-dieoff"}))
    client = runner.BACKENDS["api"](cfg, str(tmp_path / "log.csv"), FIXTURE.read_text())
    assert client.model == "claude-test-model" and client.effort == "high"
    assert client.log_path == str(tmp_path / "log.csv")


def test_no_test_reaches_a_private_nl_wrapper_name():
    """Cleanup F2: tests use public names (or behaviour), so a module's
    privates can change without touching a test."""
    import ast
    bad = []
    for f in sorted(Path(__file__).parent.glob("*.py")):
        tree = ast.parse(f.read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("nl_wrapper"):
                for a in node.names:
                    if a.name.startswith("_") and not a.name.startswith("__"):
                        bad.append(f"{f.name}:{node.lineno} {node.module}.{a.name}")
                    mods.add(a.asname or a.name)
            elif isinstance(node, ast.Import):
                mods |= {(a.asname or a.name).split(".")[0] for a in node.names
                         if a.name.startswith("nl_wrapper")}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") \
                    and not node.attr.startswith("__"):
                base = node.value
                while isinstance(base, ast.Attribute):
                    base = base.value
                if isinstance(base, ast.Name) and base.id in mods:
                    bad.append(f"{f.name}:{node.lineno} {ast.unparse(node)}")
    assert not bad, bad
