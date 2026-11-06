"""What a failure inside a run means (nl_wrapper.errors, ruling Q1, cleanup
E14): a programming error raises in tests and mock runs; in a real run it is
recorded by type in summary.json and never reported as a judge error."""
import json
from pathlib import Path

import pytest
from _support import needs_pf

from nl_wrapper import errors, qc, runner
from nl_wrapper import settings as S
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import oracle_mock
from nl_wrapper.stage2.common import split_judge_errors

FIXTURE = Path(__file__).resolve().parent.parent / "examples" / "causal-graph-fixture.json"


def _bug():
    return {}["no such key"]


def test_a_programming_error_raises_in_a_strict_run():
    with pytest.raises(KeyError):
        qc.run_guarded({"check": "edge_gate"}, _bug)


def test_an_ordinary_failure_is_a_judge_error_in_any_run():
    def down():
        raise RuntimeError("the API is down")
    r = qc.run_guarded({"check": "edge_gate"}, down)
    assert r["kind"] == "gate_error" and "the API is down" in r["note"]


def test_a_programming_error_in_a_real_run_is_recorded_not_a_judge_error():
    with errors.collecting(strict=False) as sink:
        r = qc.run_guarded({"check": "edge_gate", "source": "a", "target": "b"}, _bug)
    assert r["kind"] == errors.INTERNAL_ERROR and errors.no_verdict(r)
    assert [(x["where"], x["type"]) for x in sink] == [("edge_gate judgment", "KeyError")]
    fails, errs = split_judge_errors([r, {"kind": "gate_error"}, {"kind": "magnitude"}])
    assert fails == [{"kind": "magnitude"}] and errs == [{"kind": "gate_error"}]
    assert errors.by_type(sink) == {"KeyError": 1}


@needs_pf
def test_a_real_run_records_its_internal_errors_in_the_summary(tmp_path, monkeypatch):
    """A backend that answers with a model (here a stand-in) keeps going
    past a bug in one check: summary.json lists it by type, and the check's
    items are neither judge failures nor passed."""
    def buggy(_cfg, log_path, doc):
        base = oracle_mock(doc)

        def mock(kind, schema, system, user):
            if kind == "qc_credence":
                raise AttributeError("a renamed field")
            return base(kind=kind, schema=schema, system=system, user=user)
        return LLMClient(mock=mock, log_path=log_path)
    monkeypatch.setitem(runner.BACKENDS, "buggy", buggy)
    monkeypatch.setattr(runner, "MODEL_BACKENDS", ("buggy",))
    cfg = tmp_path / "run.toml"
    cfg.write_text(f'[run]\ngraph = "{FIXTURE}"\nout = "{tmp_path / "out"}"\n'
                   'backend = "buggy"\nconcurrency = 2\n[topic]\nid = "lake-veir-dieoff"\n'
                   '[stage2]\nclaim_words = []\n')
    s = runner.execute(S.load(cfg), log=lambda *_: None)
    assert s["status"] == "ok"
    assert s["internal_errors"] and {x["type"] for x in s["internal_errors"]} == {
        "AttributeError"}
    assert "credence_gate" not in (s.get("judge_failures") or {})
    q = json.loads((tmp_path / "out" / "qc_report.json").read_text())
    assert not q["final"]["credence_gate"]["gate_errors"]


@needs_pf
def test_a_run_on_any_other_backend_is_strict(tmp_path, monkeypatch):
    def buggy(_cfg, log_path, doc):
        base = oracle_mock(doc)

        def mock(kind, schema, system, user):
            if kind == "qc_credence":
                raise AttributeError("a renamed field")
            return base(kind=kind, schema=schema, system=system, user=user)
        return LLMClient(mock=mock, log_path=log_path)
    monkeypatch.setitem(runner.BACKENDS, "buggy", buggy)
    cfg = tmp_path / "run.toml"
    cfg.write_text(f'[run]\ngraph = "{FIXTURE}"\nout = "{tmp_path / "out"}"\n'
                   'backend = "buggy"\nconcurrency = 2\n[topic]\nid = "lake-veir-dieoff"\n'
                   '[stage2]\nclaim_words = []\n')
    with pytest.raises(AttributeError):
        runner.execute(S.load(cfg), log=lambda *_: None)
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert s["status"] == "failed" and "AttributeError" in s["error"]
