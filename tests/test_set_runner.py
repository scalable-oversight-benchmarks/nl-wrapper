"""Several graphs in one process under one call budget (nl_wrapper.set_runner):
the set file, its checks before any call, one budget across graphs, a
graph that fails alone, the command line. Offline (the oracle mock)."""
import json
import threading
import time
from pathlib import Path

from _support import needs_pf

from nl_wrapper import runner, set_runner, util
from nl_wrapper import settings as S

EX = Path(__file__).resolve().parent.parent / "examples"
FIXTURE = EX / "causal-graph-fixture.json"
SHOWCASE = EX / "showcase-20.causal-graph.json"


def _files(tmp_path, set_lines, graphs, base_extra=""):
    (tmp_path / "base.toml").write_text(
        f'[run]\nbackend = "mock"\nconcurrency = 4\n{base_extra}\n')
    lines = ["[set]", 'base = "base.toml"', f'out = "{tmp_path / "set"}"', *set_lines]
    for g in graphs:
        lines.append("[[graph]]")
        lines += [f"{k} = {json.dumps(v)}" for k, v in g.items()]
    p = tmp_path / "set.toml"
    p.write_text("\n".join(lines) + "\n")
    return p


GRAPHS = [{"path": str(FIXTURE)},
          {"path": str(FIXTURE), "name": "fixture-again", "set": ['topic.framing="negated"']},
          {"path": str(SHOWCASE)}]


BAD_SETS = [
    ([], [{"path": str(FIXTURE)}, {"path": str(FIXTURE)}], "share the run folder"),
    ([], [{"path": str(FIXTURE), "config": "x.toml"}], "either path"),
    ([], [{"path": "nothing-*.json"}], "no graph matches"),
    (["colour = 1"], [{"path": str(FIXTURE)}], "set.colour: no such setting"),
    ([], [{"path": str(FIXTURE), "set": ["run.colour=1"]}], "run.colour: no such setting"),
    ([], [{"path": str(FIXTURE)},
          {"path": str(SHOWCASE), "set": ['advanced.effort_by_kind={review = "low"}']}],
     "one process holds one value"),
    (["concurrency = 0"], [{"path": str(FIXTURE)}], "set.concurrency"),
]


def test_the_set_is_checked_whole_before_any_call(tmp_path):
    wrong = {}
    for set_lines, graphs, message in BAD_SETS:
        try:
            set_runner.load_set(_files(tmp_path, set_lines, graphs))
        except S.ConfigError as e:
            if message not in str(e):
                wrong[message] = f"message was: {e}"
        else:
            wrong[message] = "no ConfigError"
    assert not wrong, wrong


def test_each_graph_gets_its_folder_and_the_set_budget(tmp_path):
    sc = set_runner.load_set(_files(tmp_path, ["concurrency = 6"], GRAPHS),
                             ["stage2.claim_rounds=1"])
    assert [n for n, _c in sc.runs] == ["causal-graph-fixture", "fixture-again",
                                        "showcase-20.causal-graph"]
    for name, cfg in sc.runs:
        assert cfg.run.out == str(tmp_path / "set" / name)
        assert cfg.run.concurrency == 6 and cfg.stage2.claim_rounds == 1
    assert dict(sc.runs)["fixture-again"].topic.framing == "negated"


@needs_pf
def test_a_set_runs_every_graph_and_writes_the_set_summary(tmp_path):
    sc = set_runner.load_set(_files(tmp_path, ["graphs_at_once = 2"], GRAPHS))
    s = set_runner.execute_set(sc, log=lambda *_: None)
    assert s["ok"] == 3 and s["failed"] == 0 and s["graphs_at_once"] == 2
    for name, _cfg in sc.runs:
        d = tmp_path / "set" / name
        assert (d / "decorated-causal-graph.json").exists() and (d / "runner.log").exists()
    assert json.loads((tmp_path / "set" / "set_summary.json").read_text())["calls"] > 0


def _slow_backend(peak):
    """A mock backend whose calls each take a slot of the call budget, as a
    real client's do, so the test sees how many are in flight at once."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.mock import oracle_mock
    lock = threading.Lock()

    def factory(_cfg, log_path, doc):
        base = oracle_mock(doc)

        def mock(**kw):
            with util.call_slot():
                with lock:
                    peak["now"] += 1
                    peak["max"] = max(peak["max"], peak["now"])
                    peak["graphs"].add(log_path)
                time.sleep(0.002)
                with lock:
                    peak["now"] -= 1
            return base(**kw)
        return LLMClient(mock=mock, log_path=log_path)
    return factory


@needs_pf
def test_the_graphs_share_one_call_budget(tmp_path, monkeypatch):
    peak = {"now": 0, "max": 0, "graphs": set()}
    monkeypatch.setitem(runner.BACKENDS, "slow", _slow_backend(peak))
    sc = set_runner.load_set(_files(tmp_path, ["concurrency = 2"], GRAPHS),
                             ['run.backend="slow"', 'topic.id="lake-veir-dieoff"',
                              "stage2.claim_words=[]"])  # the mock's claims are short
    try:
        s = set_runner.execute_set(sc, log=lambda *_: None)
    finally:
        util.set_call_budget(None)
    assert s["ok"] == 3 and len(peak["graphs"]) == 3
    assert peak["max"] <= 2                      # never more than the set's budget


@needs_pf
def test_a_graph_that_fails_stops_alone(tmp_path, monkeypatch):
    from nl_wrapper.client import LLMClient

    def boom(_cfg, log_path, _doc):
        def mock(**kw):
            raise RuntimeError("the backend fell over")
        return LLMClient(mock=mock, log_path=log_path)
    monkeypatch.setitem(runner.BACKENDS, "boom", boom)
    graphs = [GRAPHS[0],
              {**GRAPHS[2], "set": ['run.backend="boom"', 'topic.id="lake-veir-dieoff"']}]
    sc = set_runner.load_set(_files(tmp_path, [], graphs))
    s = set_runner.execute_set(sc, log=lambda *_: None)
    rows = {r["name"]: r for r in s["graphs"]}
    assert rows["causal-graph-fixture"]["status"] == "ok"
    assert rows["showcase-20.causal-graph"]["status"] == "failed"
    assert "fell over" in rows["showcase-20.causal-graph"]["error"]
    assert s["failed"] == 1


@needs_pf
def test_the_command_line_runs_a_set_file(tmp_path, capsys, monkeypatch):
    path = _files(tmp_path, [], GRAPHS[:1])
    assert runner.main([str(path), "--check"]) == 0
    assert "set ok: 1 graph(s)" in capsys.readouterr().out
    assert runner.main([str(path)]) == 0
    assert (tmp_path / "set" / "set_summary.json").exists()
    launched = []

    class _P:
        pid = 1

    monkeypatch.setattr(runner.subprocess, "Popen",
                        lambda cmd, **kw: launched.append(cmd) or _P())
    path = _files(tmp_path, ["detach = true"], GRAPHS[:1])
    assert runner.main([str(path)]) == 0
    assert launched[0][-1] == "--detach-child" and (tmp_path / "set" / "set.log").exists()
