"""tools/rollup.py — one table over a set's run folders: what finished,
what each graph shipped, how far its review moved the hypothesis. Offline
(the oracle mock)."""
import importlib.util
import json
from pathlib import Path

from _support import needs_pf

from nl_wrapper import set_runner

_SPEC = importlib.util.spec_from_file_location(
    "rollup_tool", Path(__file__).resolve().parents[1] / "tools" / "rollup.py")
T = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(T)

EX = Path(__file__).resolve().parent.parent / "examples"


def _set(tmp_path):
    (tmp_path / "base.toml").write_text(
        '[run]\nbackend = "mock"\nconcurrency = 4\nend = "stage3.end"\n')
    (tmp_path / "set.toml").write_text(
        f'[set]\nbase = "base.toml"\nout = "{tmp_path / "set"}"\n'
        f'[[graph]]\npath = "{EX / "causal-graph-fixture.json"}"\n'
        f'[[graph]]\npath = "{EX / "causal-graph-fixture.json"}"\nname = "again"\n'
        "set = ['topic.framing=\"negated\"']\n")
    sc = set_runner.load_set(tmp_path / "set.toml")
    set_runner.execute_set(sc, log=lambda *_: None)
    return tmp_path / "set"


@needs_pf
def test_the_rollup_reads_a_sets_folder_whole_and_names_what_needs_a_look(tmp_path, capsys):
    out = _set(tmp_path)
    runs = T.find_runs([out])
    assert sorted(r.name for r in runs) == ["again", "causal-graph-fixture"]
    rows = [T.read(r) for r in runs]
    for row in rows:
        assert row["status"] == "ok" and row["reviewed"] and row["rounds"] >= 1
        assert row["issues"] == row["critical"] + row["major"] + row["minor"]
        assert not row["internal_errors"] and not row["failed_checks"]
        # the review keeps every starting credence, the hypothesis's included
        assert 0 < row["A_built"] < 1 and 0 < row["A_shipped"] < 1 and not row["start_moved"]
        assert row["bits"] >= 0 and len(row["per_round"]) == row["rounds"]
        # the bar: no critical issue ever passes; then at most N major
        clean = dict(row, critical=0)
        assert T.passes(row, 99) is (row["critical"] == 0)
        assert T.passes(clean, 99) and T.passes(clean, row["major"])
        assert row["major"] == 0 or not T.passes(clean, row["major"] - 1)
        assert (f"{row['critical']} critical issue(s)" in T.flags(row)) is (row["critical"] > 0)
    # a graph that stopped part-way is listed, and named as worth a look
    half = out / "half"
    half.mkdir()
    (half / T.CONFIG).write_text(json.dumps(
        {"settings": {"run": {"graph": str(EX / "causal-graph-fixture.json")}, "topic": {}}}))
    row = T.read(half)
    assert row["status"] == T.NOT_FINISHED and row["issues"] is None
    assert T.flags(row) == [T.NOT_FINISHED] and not T.passes(row, 99)
    # a run whose summary records an internal error or a failed check
    s = json.loads((runs[0] / "summary.json").read_text())
    s["internal_errors"] = [{"type": "KeyError"}]
    s["checks"] = {"every_item_judged": {"ok": False}}
    # ... or a review round whose cold read after the edits gave no answer
    s["review"]["cold_read_failed"] = [1]
    (runs[0] / "summary.json").write_text(json.dumps(s))
    bad = T.read(runs[0])
    assert "1 internal error(s)" in T.flags(bad) and not T.passes(bad, 99)
    assert "failed check: every_item_judged" in T.flags(bad)
    assert "no cold read after the edits in round(s) 1" in T.flags(bad)
    # the calls are the whole log's when the launcher counted it (summary.json
    # counts the last launch only: 799 for a graph of 2,002 calls, 2026-11-13)
    assert bad["calls"] == s["calls"]
    (runs[0] / "usage.json").write_text(json.dumps({"total": {"calls": s["calls"] + 1203}}))
    assert T.read(runs[0])["calls"] == s["calls"] + 1203
    # the command line: every graph in the table, the look-list at the end
    assert T.main([str(out), "--max-major", "99", "--json", str(tmp_path / "r.json")]) == 0
    text = capsys.readouterr().out
    assert "finished ok: 2 of 3" in text and "WORTH A LOOK:" in text
    assert "half: not finished" in text and "1 internal error(s)" in text
    assert len(json.loads((tmp_path / "r.json").read_text())) == 3
    assert T.main([str(tmp_path / "nothing")]) == 1
