"""tools/judge_prompt_examples.py, offline (cleanup G9.B.3): the dry run
plans every GOOD whole-text example of the register (or names why it
cannot), and a mock run judges every planned case end to end with the
production check functions. The mock's number judges read no gold, so its
flags mean nothing; what is tested is that every case builds and runs."""
import json
import sys
from pathlib import Path

from _support import needs_pf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import judge_prompt_examples as J  # noqa: E402


def test_the_dry_run_plans_every_good_example_or_says_why_not():
    rows = J.load_rows()
    planner = J.Planner(rows)
    eligible = {r["id"] for r in rows if J.eligible(r)}
    assert eligible == set(planner.planned) | set(planner.skipped)
    assert not set(planner.planned) & set(planner.skipped)
    assert all(r["label"] == "good" for r in rows if r["id"] in planner.planned)
    assert len(planner.planned) >= 60          # 73 of 82 at G9 (2026-11-07)
    said = []
    _per, total = J.print_plan(planner, said.append)
    assert total["lo"] <= total["point"] <= total["hi"]
    assert any("TOTAL" in line for line in said)


@needs_pf
def test_a_mock_run_judges_every_planned_case_without_an_error(tmp_path):
    out = tmp_path / "verdicts"
    said = []
    assert J.main(["--run", "--backend", "mock", "--out", str(out)], said.append) == 0
    res = json.loads(out.with_name("verdicts.json").read_text())
    assert res["pairs"] and not [p for p in res["pairs"] if p["verdict"] == "error"]
    assert all(c["error"] is None for c in res["cases"])
    assert out.with_name("verdicts.md").exists()
