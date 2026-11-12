"""tools/plan_fidelity.py — plan fidelity on completed runs (moved out of the
pipeline 2026-11-05). Offline: stub clients only."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from nl_wrapper.client import LLMClient

_SPEC = importlib.util.spec_from_file_location(
    "plan_fidelity_tool", Path(__file__).resolve().parents[1] / "tools" / "plan_fidelity.py")
T = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(T)

GONE = T.PlanFidelityVerdict(verdict="departed", note="another body",
                             changed=["the institution: the tally clerks' society -> "
                                      "the Marrowgate weighers"])


def test_check_flags_a_departure_by_majority():
    seen = []
    verdicts = iter([GONE, GONE])

    def stub(kind, schema, system, user):
        seen.append((kind, user))
        return next(verdicts)
    f = T.check(LLMClient(mock=stub), "n11", "the tally clerks' society's rule",
                "the Marrowgate weighers' rule", "no such rule")
    assert f["confirmed"] and f["changed"][0].startswith("the institution:")
    assert seen[0][0] == T.KIND and "(if it fails:" in seen[0][1]
    # a kept fact is no finding, on one judgment
    seen.clear()
    verdicts = iter([T.PlanFidelityVerdict(verdict="adjusted")])
    assert T.check(LLMClient(mock=stub), "n2", "£20,000", "£20,000 or more") is None
    assert len(seen) == 1
    # a split the third judgment does not confirm
    verdicts = iter([GONE, T.PlanFidelityVerdict(), T.PlanFidelityVerdict()])
    assert not T.check(LLMClient(mock=stub), "n2", "a", "b")["confirmed"]


def test_the_pipeline_no_longer_runs_it():
    from nl_wrapper import settings, stage2
    assert "plan_fidelity" not in {g.name for g in stage2.CHECK_ROWS}
    assert "plan_fidelity" not in stage2.MEASURE_ONLY_CHECKS
    assert not hasattr(settings.Stage2(), "plan_fidelity")


def _run_dir(tmp_path):
    """A finished run: its plan and final claims, the claims as annotated,
    and a call log holding one claim-phase repair of n2."""
    from nl_wrapper.schemas import BranchHint, SlotEntry, Topic
    topic = Topic(hypothesis="h", world="w", branch_hints=[BranchHint(
        branch_id="n1", slots=[SlotEntry(node_id="n1", entry="the weir stood open"),
                               SlotEntry(node_id="n2", entry="the tally clerks kept the rule"),
                               SlotEntry(node_id="n3", entry="the ferry ran late")])],
        slot_notes={"n3": ["n3 / n1: the entries share the river's level"]})
    claims = {"n1": "The weir stood open.", "n2": "The Marrowgate weighers kept the rule.",
              "n3": "The ferry ran an hour late."}
    (tmp_path / "decoration_checkpoint.json").write_text(json.dumps(
        {"topic": topic.model_dump(), "claims": claims}))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "stage2.annotated.json").write_text(json.dumps(
        {"claims": {**claims, "n2": "The tally clerks kept the rule."}}))
    with open(tmp_path / "llm_log.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "context", "user"])
        w.writeheader()
        w.writerow({"kind": "annotate_repair", "context": "claims:repair-2", "user": (
            "TARGETED REPAIR — the proposition for n2 currently reads:\n"
            "  \"The tally clerks kept the rule.\"\nA quality check flagged it:\n"
            "- n2 reads as coupled with n1 through the clerks\n\nmore text")})
    return tmp_path


def test_run_says_when_and_why_a_claim_departed(tmp_path, monkeypatch):
    rd = _run_dir(tmp_path)

    def stub(kind, schema, system, user):
        # departed: the final n2 (the weighers) and the final n3; n2 as
        # annotated keeps its fact, so n2 left it in a repair
        gone = "Marrowgate" in user or "an hour late" in user
        return GONE if gone else T.PlanFidelityVerdict()
    monkeypatch.setattr(T, "make_client", lambda args, log_path: LLMClient(mock=stub))
    out = T.run(T.parse_args([str(rd)]))
    rows = {r["node"]: r for r in out["rows"]}
    assert out["judged"] == 3 and out["departed"] == 2
    assert rows["n1"]["verdict"] == "kept"
    assert rows["n2"]["when"] == "repair" and rows["n2"]["warrant"] == "repair findings"
    assert rows["n2"]["repairs"][0]["round"] == "2"
    assert "coupled with n1" in rows["n2"]["repairs"][0]["findings"][0]
    assert rows["n3"]["when"] == "annotation" and rows["n3"]["warrant"] == "plan notes"
    assert json.loads((rd / "plan_fidelity.json").read_text())["departed"] == 2


def test_a_folder_with_no_stage_2_checkpoint_is_refused_in_plain_words(tmp_path):
    """A review-only run folder holds no decoration checkpoint: the tool
    says so and how to point it at one, never a traceback."""
    with pytest.raises(SystemExit) as e:
        T.run(T.parse_args([str(tmp_path)]))
    assert "no decoration checkpoint" in str(e.value) and "--checkpoint" in str(e.value)
