"""The issues file for outsiders (nl_wrapper.issues; docs/issues-format.md):
built from the QC report's final section and the decorated document, with
public kinds, the three statuses, items quoted from the document, plain
summaries; the outsider files (final-graph.json with metadata.issues,
final-issues.json / .md, final-viewer.html built from the file alone)."""
import json

import pytest
from _support import needs_pf

from nl_wrapper import cg_viewer, issues, pipeline
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock


@pytest.fixture(scope="module")
def decorated():
    from _cg_fixture import build, ids
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None, seed_topic=MOCK_TOPIC)
    return ids(g), res["document"]


def _final(i):
    A, B, C, H = i["A"], i["B"], i["C"], i["H"]
    return {"final": {
        "duplicate": [],
        "cluster_gate": {"remaining": [{
            "check": "cluster_gate", "nodes": [A, C], "carrier": "One shared yard",
            "note": "B's grant takes in A's yard", "votes": {"coupled": 2, "uncoupled": 0},
            "confirmed": True}], "advisory": [], "gate_errors": []},
        "isolation_gate": {"remaining": [], "gate_errors": [], "advisory": [
            {"check": "isolation_gate", "node": A, "held": [], "confirmed": True,
             "advisory": True, "measure_only": True,
             "links": [{"other": C, "inference": "one implies the other", "carrier": "w",
                        "carrier_in": A}]},
            {"check": "isolation_gate", "node": C, "held": [], "advisory": True,
             "links": [{"other": A, "inference": "x"}]}]},
        "plan_fidelity_gate": {"remaining": [], "gate_errors": [], "advisory": [
            {"check": "plan_fidelity_gate", "node": A, "measure_only": True,
             "advisory": True, "confirmed": True}]},
        "edge_gate": {"remaining": [{
            "check": "edge_gate", "source": B, "target": H, "kind": "magnitude",
            "note": "judge landed 2 bands from gold (powerful vs moderate); "
                    "CONFIRMED (2 of 3 judgments)"}], "advisory": [], "gate_errors": []},
        "restatement_gate": {"remaining": [{
            "check": "restatement_gate", "source": B, "target": H, "kind": "presupposes",
            "presupposed": "'the yard'", "tally": "2 of 2 judgments", "final_pass": True,
            "note": "the outcome's wording takes for granted what the cause asserts"}],
            "advisory": [], "gate_errors": []},
        "credence_gate": {"remaining": [], "advisory": [], "gate_errors": [
            {"check": "credence_gate", "node": A, "note": "judge call failed"}]},
        "coverage": {"restatement_gate": {"items": 3, "unjudged_final": []},
                     "credence_gate": {"items": 3, "unjudged_final": []}},
        "judge_failures": {"credence_gate": [{"item": A, "error": "judge call failed"}]},
        "final_pass": {"checks": {"restatement_gate": {"rejudged": 1, "failures": 1,
                                                       "advisory": 0, "gate_errors": 0}}},
        "warnings": {"entity_names": [{"kind": "name_conflict"}]},
        "issues": 3}}


@needs_pf
def test_the_issues_file_speaks_to_outsiders(decorated):
    i, text = decorated
    A, B, C, H = i["A"], i["B"], i["C"], i["H"]
    f = issues.pipeline_issues(text, _final(i), graph="g")
    assert f["format"] == "nl-wrapper/issues" and f["produced_by"] == "pipeline"
    # a measure-only check's confirmed finding is unresolved, with why
    # (user, 2026-11-05: no "known")
    assert f["counts"]["unresolved"] == 4 and f["counts"]["disputed"] == 0
    assert "known" not in f["counts"]
    # no "unchecked" (user, 2026-11-05): a failed judge call is the run
    # report's (`judge_failures`), not an issue
    assert set(f["counts"]) >= {"unresolved", "disputed"} and "unchecked" not in f["counts"]
    assert f["not_shown"]["unconfirmed_flags"] == 1
    assert "plan fidelity" not in f["not_shown"]["kinds"]      # retired: skipped, not hidden
    by = {x["kind"]: x for x in f["issues"]}
    assert set(by) == {"link_strength", "cross_strand_coupling", "claims_inform_each_other",
                       "restatement"}
    assert "plan_fidelity" not in json.dumps(f["kinds"])
    # numbered by group, then kind: text and numbers come first
    assert [x["id"] for x in f["issues"]] == [f"I{n}" for n in range(1, 5)]
    assert f["issues"][0]["kind"] == "link_strength"
    edge = by["link_strength"]
    assert edge["summary"] == ("The link account reads as powerful; "
                               "the number behind it is moderate.")
    assert edge["items"][0]["type"] == "link" and edge["items"][0]["id"] == f"{B}->{H}"
    assert edge["items"][0]["text"]                 # the account as it stands
    cl = by["cross_strand_coupling"]
    assert {x["id"] for x in cl["items"]} == {A, C} and cl["judgments"] == "2 of 2"
    assert cl["summary"].startswith(f"{A} and {C} share an unstated fact: One shared yard")
    assert f"{C}'s grant takes in {A}'s yard" in cl["details"][-1]["text"]
    iso = by["claims_inform_each_other"]
    assert iso["status"] == "unresolved" and "never repairs" in iso["why_open"]
    assert by["link_strength"]["why_open"] == issues.WHY_OPEN["repairs"]
    # found by stage 2's final judgment: no repair was left
    assert by["restatement"]["why_open"] == issues.WHY_OPEN["final_pass"]
    assert by["restatement"]["summary"] == f"{H}'s wording takes for granted what {B} asserts."
    for x in f["issues"]:                            # no internal names reach an outsider
        for word in ("gold", "CONFIRMED", "_gate", "advisory", "carrier_in"):
            assert word not in x["summary"], (word, x["summary"])
    assert f["kinds"]["starting_credence"]["found"] == 0
    assert issues.identity(cl) == ("cross_strand_coupling", tuple(sorted((A, C))))
    md = issues.render_md(f)
    assert md.startswith("# Issues: g") and "4 unresolved · 0 disputed" in md
    assert "Why still open: Stage 2 measures this check" in md
    assert "## Text and numbers" in md and "- **I1**" in md


@needs_pf
def test_the_outsider_files(decorated, tmp_path):
    """final-graph.json carries metadata.issues where it carried the
    internal metadata.unresolved; final-viewer.html's issue list comes from
    final-issues.json alone."""
    i, text = decorated
    A, B, H = i["A"], i["B"], i["H"]
    doc = json.loads(text)
    doc["variables"][0].setdefault("metadata", {})["unresolved"] = ["cluster_gate: x"]
    written = issues.write_final(tmp_path, json.dumps(doc), _final(i), graph="g",
                                 log=lambda *_: None)
    assert written[:3] == ["final-graph.json", "final-issues.json", "final-issues.md"]
    g = json.loads((tmp_path / "final-graph.json").read_text())
    assert not any("unresolved" in (x.get("metadata") or {}) for x in g["variables"] + g["edges"])
    V = {v["id"]: v for v in g["variables"]}
    assert {x["kind"] for x in V[A]["metadata"]["issues"]} >= {"cross_strand_coupling"}
    E = {(e["source"], e["target"]): e for e in g["edges"]}
    assert {x["kind"] for x in E[(B, H)]["metadata"]["issues"]} == {"link_strength", "restatement"}
    f = json.loads((tmp_path / "final-issues.json").read_text())
    assert f["document"] == "final-graph.json"
    if "final-viewer.html" in written:
        page = (tmp_path / "final-viewer.html").read_text()
        data = json.loads(page.split("const DATA = ", 1)[1].split(";</script>", 1)[0])
        assert data["issues"]["title"] == "Issues"
        assert data["issues"]["counts"] == {"unresolved": 4, "disputed": 0}
        refs = [r[0] for k in data["issues"]["kinds"] for c in k["items"] for r in c["refs"]]
        assert any(r.startswith("edge:") for r in refs) and f"node:{A}" in refs
        assert "Issues: 4 unresolved" in page


@needs_pf
def test_the_review_merges_under_one_identity(decorated):
    """One defect, one issue: the identity is the kind and the items it
    involves, whatever order they come in."""
    a = {"kind": "link_strength", "items": [{"id": "x"}, {"id": "y"}]}
    b = {"kind": "link_strength", "items": [{"id": "y"}, {"id": "x"}]}
    assert issues.identity(a) == issues.identity(b)
    f = issues.file_dict([{"kind": "link_strength", "status": "unresolved", "severity": "major",
                           "items": [{"id": "x"}], "summary": "s"},
                          {"kind": "link_strength", "status": "unresolved", "severity": None,
                           "items": [{"id": "z"}], "summary": "s"}],
                         document="d", produced_by="review", graph="g", hypothesis={},
                         changes={"links_renumbered": 1, "note": "n"})
    assert [x["severity"] for x in f["issues"]] == ["major", None]   # graded first
    assert f["counts"]["by_severity"] == {"major": 1, "ungraded": 1}
    assert "Changes: links renumbered 1. n" in issues.render_md(f)
    assert cg_viewer.issues_from_file(f, {"edges": {}})["counts"]["unresolved"] == 2


def test_the_catalogue_names_every_check_stage2_runs():
    """nl_wrapper.catalogue holds what each check is; stage 2's rows say
    which checks run. They must agree: every screen and judged check has a
    catalogue row, in the pipeline's order, and every public kind a row
    names is defined."""
    from nl_wrapper import catalogue, decoration
    assert catalogue.ORDER == [*decoration.QC_DET, "unreasoned_edges", *decoration.QC_GATES]
    assert {d.name for d in decoration.DETS} <= set(catalogue.CHECKS)
    assert {g.report_key for g in decoration.GATES} == {
        c for c in catalogue.CHECKS if c.endswith("_gate")}
    assert {g.name for g in decoration.GATES} >= (catalogue.MEASURE_ONLY_GATES
                                                 | catalogue.ADVISORY_ONLY_GATES)
    assert all(x.kind in catalogue.KINDS for x in catalogue.CHECKS.values() if x.kind)
    assert {issues.kind_of("observation_gate", {"kind": k}) for k in ("bears_beyond", "restates")} \
        <= set(catalogue.KINDS)
