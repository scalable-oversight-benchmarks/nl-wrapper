"""The review's outsider issues file (nl_wrapper.review_issues;
docs/issues-format.md, docs/stale/issues-tasks-2026-11-04.md): review categories
mapped onto the pipeline's kinds, statuses from why a finding was not
fixed, confirmation before anything is shown, one issue per defect, the
`changes` block."""
import json

import pytest
from _support import needs_pf

from nl_wrapper import issues, pipeline, review_issues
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


@needs_pf
def test_review_categories_map_onto_the_pipeline_kinds(decorated):
    i, text = decorated
    A, B, C, D, G, H = (i[k] for k in "ABCDGH")
    r = review_issues.Reader(text)
    ev_a = r.items.ev_of[A]

    def kind(cat, items, why=""):
        return review_issues.kind_for(cat, r.item_list(items, cat), r, why)
    assert kind("relative_strength", [f"{A}->{H}"]) == "link_strength"
    assert kind("relative_strength", [f"{A}->{H}", f"{B}->{H}"]) == "cause_order"
    assert kind("relative_strength", [ev_a]) == "report_strength"
    # a claim alone: its starting-credence text read off its number (G9 REV-09)
    assert kind("relative_strength", [A]) == "starting_credence"
    assert kind("missing_text", [A]) == "missing_text"
    assert kind("report_restates", [A]) == "report_restates_claim"
    assert kind("sign", [f"{B}->{H}"]) == "link_strength"
    assert kind("report_direction", [A]) == "report_strength"
    assert kind("hidden_link", [C, D]) == "claims_inform_each_other"     # both under B
    assert kind("shared_detail", [A, C]) == "cross_strand_coupling"      # A's and B's branches
    assert kind("credence_text", [A]) == "starting_credence"
    assert kind("readability", [A]) == "terms_of_art"
    assert kind("claim_meaning", [A], "It reads as a verdict on the case.") == "verdict_claim"
    assert kind("claim_meaning", [A], "It names two facts at once.") == "claim_meaning"
    assert kind("gate_alone", [G, f"{G}->{H}"]) == "gate_alone"
    assert kind("something_new", [A]) == "other"
    # every kind the review can give is defined for the file
    for k in {*review_issues.CATEGORY_KIND.values(), "claim_meaning", "cause_order"}:
        assert k in issues.KINDS, k
    # a report named by its evidence id is the report with its claim
    its = r.item_list([ev_a], "report_scope")
    assert [x["type"] for x in its] == ["report", "claim"] and its[1]["id"] == A


def _finding(fid, sev, cat, items, why="It misleads.", **kw):
    return {"id": fid, "severity": sev, "category": cat, "items": items, "quote": "q",
            "why_it_misleads": why, "summary": kw.pop("summary", ""), **kw}


def _record(fid, sev, cat, items, outcome, reason=""):
    return {"id": fid, "severity": sev, "category": cat, "items": items, "action": None,
            "status": outcome, "outcome": outcome, "reason": reason}


def _confirmed(sev, real=True):
    return {"real": real, "severity": sev if real else None, "severity_before": sev,
            "verdicts": [{"real": real}, {"real": real}]}


@needs_pf
def test_statuses_come_from_why_a_finding_was_not_fixed(decorated):
    i, text = decorated
    A, B, C, G, H = (i[k] for k in "ABCGH")
    r = review_issues.Reader(text)
    findings = [_finding("F1", "major", "gate_alone", [G, f"{G}->{H}"]),
                _finding("F2", "major", "era", [A]),
                _finding("F3", "critical", "hidden_link", [A, C]),
                _finding("F4", "minor", "prose", [B]),
                _finding("F5", "major", "mechanism", [f"{B}->{H}"]),
                _finding("F6", "major", "sign", [f"{A}->{H}"])]
    report = [_record("F1", "major", "gate_alone", [G, f"{G}->{H}"], "carry_over",
                      "unit failed: UnitFailed: the replaced gate fails the gate_text check"),
              _record("F2", "major", "era", [A], "record"),
              _record("F3", "critical", "hidden_link", [A, C], "proposal"),
              _record("F4", "minor", "prose", [B], "record"),
              _record("F5", "major", "mechanism", [f"{B}->{H}"], "refused",
                      "permission refused: the edit would not fix it"),
              _record("F6", "major", "sign", [f"{A}->{H}"], "fixed")]
    last = {"step1": {"findings": findings, "hybrid": {"confirmation": {
                "F1": _confirmed("major"), "F2": _confirmed("major"),
                "F3": _confirmed("critical"), "F5": _confirmed("major", real=False)}}},
            "report": {"step1": report}}
    cold = [_finding("C1", "major", "gate_alone", [G], summary="The gate pushes alone."),
            _finding("C2", "major", "underdescribed", [B]),
            _finding("C3", "major", "contradiction", [A, B]),
            _finding("C4", "minor", "prose", [H])]
    cold_conf = {"C1": _confirmed("critical"), "C2": _confirmed("major"),
                 "C3": _confirmed("major", real=False)}
    rounds = [{"round": 1, "findings": [_record("F9", "minor", "underdescribed", [B],
                                                "record")]},
              {"round": 2, "findings": report}]
    out, n_unconf = review_issues.review_findings(
        r, last_round=last, rnd=2, cold=cold, cold_confirmation=cold_conf, rounds=rounds)
    by = {x["kind"]: x for x in out if x["severity"] != "minor"}
    assert set(by) == {"gate_alone", "era", "cross_strand_coupling", "underdescribed"}
    # an edit tried and undone: unresolved, with the reason in plain words;
    # the cold review raised it again: ONE issue, both origins, its severity
    ga = by["gate_alone"]
    assert ga["status"] == "unresolved" and ga["severity"] == "critical"
    assert [o["ref"] for o in ga["origin"]] == ["round 2 F1", "cold review after round 2 C1"]
    assert ga["review"]["history"] == "not_fixed"
    assert ga["review"]["reason"].startswith("The edit was made, then undone: ")
    assert "UnitFailed" not in json.dumps(ga)
    # recorded by rule, and a structure proposal: unresolved for now (user,
    # 2026-11-05), each saying why
    assert by["era"]["status"] == "unresolved"
    assert by["era"]["why_open"] == review_issues.RECORDED_BY_RULE
    assert by["cross_strand_coupling"]["status"] == "unresolved"
    assert "structure" in by["cross_strand_coupling"]["review"]["reason"]
    assert all(x["why_open"] for x in out)
    # first raised by the last cold review — unless an earlier round raised it
    un = by["underdescribed"]
    assert un["status"] == "unresolved" and un["review"]["history"] == "not_fixed"
    assert un["review"]["round"] == 1 and "Recorded as minor in round 1" in un["review"]["reason"]
    # a reviewer's one-sentence summary, else the first sentence of its reason
    assert un["summary"] == "It misleads."
    # minor findings are listed as the reviewer raised them (user,
    # 2026-11-10); unconfirmed critical/major ones are counted, never shown
    minor = sorted((x["origin"]["ref"], x["why_open"], x["judgments"])
                   for x in out if x["severity"] == "minor")
    assert minor == [
        ("cold review after round 2 C4",
         "Found by the last cold review, after the last round's edits: no round was left "
         "to edit it.", review_issues.MINOR_AS_RAISED),
        ("round 2 F4", "Recorded as minor in round 2: no edit was made for it.",
         review_issues.MINOR_AS_RAISED)]
    assert n_unconf == 2                  # F5 (not real), C3 (not real)
    for x in out:
        assert x["details"][0]["label"] == "Why it misleads"
        assert x["judgments"].startswith("confirmed") or x["severity"] == "minor"


@needs_pf
def test_a_finding_fixed_then_raised_again_says_so(decorated):
    """A round fixed it; the last cold review, after the last round's
    edits, raises it again: its reason says both, never the bare "fixed"."""
    i, text = decorated
    A = i["A"]
    r = review_issues.Reader(text)
    rounds = [{"round": 1, "findings": [_record("F2", "major", "era", [A], "fixed")]},
              {"round": 2, "findings": []}]
    last = {"step1": {"findings": []}, "report": {"step1": []}}
    out, _u = review_issues.review_findings(
        r, last_round=last, rnd=2, cold=[_finding("C1", "major", "era", [A])],
        cold_confirmation={"C1": _confirmed("major")}, rounds=rounds)
    (x,) = out
    assert x["review"] == {"history": "not_fixed", "round": 1, "reason": x["why_open"]}
    assert x["why_open"].startswith("Fixed in round 1, but the last cold review")


def test_a_minor_finding_as_raised_neither_lowers_nor_settles():
    """User, 2026-11-10: minor review findings are listed, never confirmed.
    Merged into a stage-2 issue, one never lowers its severity or turns a
    dispute into an unresolved issue; it grades one that had none."""
    def stage2(status, sev):
        return {"kind": "link_strength", "status": status, "severity": sev,
                "items": [{"type": "link", "id": "a->b"}], "summary": "s", "details": [],
                "origin": {"stage": "pipeline", "check": "edge_gate"}, "review": {}}
    minor = {"kind": "link_strength", "status": "unresolved", "severity": "minor",
             "items": [{"type": "link", "id": "a->b"}], "summary": "r", "details": [],
             "origin": {"stage": "review", "check": "relative_strength", "ref": "round 1 F2"},
             "review": {"history": "not_fixed", "round": 1},
             "judgments": review_issues.MINOR_AS_RAISED, "why_open": "Recorded."}
    (x,) = review_issues.merge([stage2("disputed", "major")], [minor])
    assert (x["status"], x["severity"]) == ("disputed", "major")
    (y,) = review_issues.merge([stage2("unresolved", None)], [minor])
    assert y["severity"] == "minor"


@needs_pf
def test_one_issue_per_defect_across_the_pipeline_and_the_review(decorated):
    i, text = decorated
    A, B, H = (i[k] for k in "ABH")
    r = review_issues.Reader(text)
    link = r.item_list([f"{B}->{H}"], "sign")
    pipe = [{"kind": "link_strength", "status": "unresolved", "severity": None,
             "items": link, "summary": "The link account reads as powerful.",
             "details": [], "judgments": "2 of 3",
             "origin": {"stage": "pipeline", "check": "edge_gate"}},
            {"kind": "claims_inform_each_other", "status": "known", "severity": None,
             "items": r.item_list([A, B], "hidden_link"), "summary": "s", "details": [],
             "origin": {"stage": "pipeline", "check": "isolation_gate"}}]
    rev = [{"kind": "link_strength", "status": "unresolved", "severity": "major",
            "items": r.item_list([f"{B}->{H}"], "relative_strength"),
            "summary": "B's link reads far stronger than its number.",
            "details": [{"label": "Why it misleads", "text": "w"}],
            "judgments": "confirmed 2 of 2",
            "origin": {"stage": "review", "check": "relative_strength", "ref": "round 1 F2"},
            "review": {"history": "not_fixed", "round": 1, "reason": "r"}}]
    out = review_issues.merge(pipe, rev)
    assert len(out) == 2
    m = out[0]
    assert [o["stage"] for o in m["origin"]] == ["pipeline", "review"]
    assert m["judgments"] == "pipeline 2 of 3; review confirmed 2 of 2"
    assert m["severity"] == "major" and m["summary"].startswith("B's link")
    assert m["details"][0] == {"label": "Automated check",
                               "text": "The link account reads as powerful."}
    assert out[1]["status"] == "known" and "review" not in out[1]
    # Port Eldin, 2026-11-05: n10->n9 came out as two issues, the check's
    # missing mechanism and the round's "underdescribed". On the same link
    # they are one defect; on a claim alone, or another link, they stay apart.

    def issue(kind, *items):
        return {"kind": kind, "items": [
            {"type": "link" if "->" in i else "claim", "id": i} for i in items]}
    mech = issue("missing_mechanism", "n10->n9", "n10", "n9")
    assert review_issues.same_defect(mech, issue("underdescribed", "n10->n9", "n10", "n9"))
    assert review_issues.same_defect(issue("underdescribed", "n10->n9"), mech)
    assert not review_issues.same_defect(mech, issue("underdescribed", "n9"))  # a claim gap
    assert not review_issues.same_defect(mech, issue("underdescribed", "n0->n3", "n0", "n3"))
    assert not review_issues.same_defect(mech, issue("link_strength", "n10->n9", "n10", "n9"))
    # G4 5.5: stage 2's gate-alone flag names the gate (n4 | n2->n3), the
    # review's names the gated link; one defect, so one issue
    gate = {"kind": "gate_alone", "items": [
        {"type": "gate", "id": "n4|n2->n3", "gate": "n4", "source": "n2", "target": "n3"},
        {"type": "claim", "id": "n4"}, {"type": "claim", "id": "n2"}]}
    assert review_issues.same_defect(gate, issue("gate_alone", "n2->n3", "n4", "n3"))
    assert not review_issues.same_defect(gate, issue("gate_alone", "n5->n3", "n5", "n3"))


def test_changes_list_what_the_review_renumbered_and_rewrote():
    edits = [{"actions": [{"type": "shift_weight", "items": ["a", "h"]}],
              "numbers": [{"action": "shift_weight", "items": ["a", "h"],
                           "weights": {"a": [2.0, 0.5]}, "gates": {}}],
              "texts": {"relations": {"a|h": {}}}},
             {"actions": [{"type": "swap_weights", "items": ["h", "a", "b"]}],
              "numbers": [{"action": "swap_weights", "items": ["h", "a", "b"],
                           "weights": {"a": [1, 1], "b": [1, 1]}}],
              "texts": {"relations": {"a|h": {}, "b|h": {}}}},
             {"actions": [{"type": "shift_report", "items": ["c"]}],
              "numbers": [{"action": "shift_report", "items": ["c"], "rows": []}],
              "texts": {"reports": {"c": {}}, "gate_texts": {"g|a|h": {}},
                        "propositions": {"c": {}}}},
             {"actions": [{"type": "add_edge", "items": ["c", "h"]}], "numbers": [],
              "texts": {}}]
    counts, listed = review_issues.changes(edits, {"c": "c-ve"})
    assert counts == {"links_renumbered": 2, "reports_renumbered": 1, "gates_renumbered": 0,
                      "links_added": 1, "claims_removed": 0, "texts_rewritten": 5}
    assert listed["links_renumbered"] == ["a->h", "b->h"]
    assert listed["reports_renumbered"] == ["c-ve"]
    assert listed["texts_rewritten"] == {"claims": ["c"], "gates": ["g|a->h"],
                                         "links": ["a->h", "b->h"], "reports": ["c-ve"]}


@needs_pf
def test_the_reviewed_file_and_graph(decorated):
    """build(): the pipeline's issues on the reviewed graph with their
    history, the review's findings, `changes`, and a final graph that keeps
    no review bookkeeping."""
    i, text = decorated
    A, B, H = (i[k] for k in "ABH")
    after = {"edge_gate": {"remaining": [{
        "check": "edge_gate", "source": B, "target": H, "kind": "magnitude",
        "note": "judge landed 2 bands from gold (powerful vs moderate); "
                "CONFIRMED (2 of 3 judgments)"}], "advisory": [], "gate_errors": []},
        "verdict": [A]}
    before = {"verdict": [A], "edge_gate": {"remaining": [], "advisory": [],
                                           "gate_errors": []}}
    j = json.loads(text)
    j.setdefault("metadata", {})["review"] = {"plan_entries": {"x": 1}, "edits": []}
    j["variables"][0].setdefault("metadata", {})["review_edited"] = True
    reviewed = json.dumps(j)
    edits = [{"actions": [], "numbers": [], "texts": {"relations": {f"{B}|{H}": {}}}}]
    graded = []

    def grade(todo):                      # the review's grading call (D-143)
        graded.extend(x["kind"] for x in todo)
        for x in todo:
            x["severity"] = "minor"
    f = review_issues.build(
        reviewed, sweep_final=after, pre_review=(text, before), edited={f"{B}->{H}"},
        edits=edits, last_round={"step1": {"findings": []}, "report": {"step1": []}},
        rnd=1, cold=[], cold_confirmation={}, rounds=[], grade=grade)
    # no stance gave them a severity: each stage-2 issue is graded once
    assert sorted(graded) == ["link_strength", "verdict_claim"]
    assert all(x["severity"] == "minor" for x in f["issues"])
    assert f["counts"]["by_severity"] == {"minor": 2}
    assert f["produced_by"] == "review" and f["document"] == "final-graph.json"
    hist = {x["kind"]: x["review"]["history"] for x in f["issues"]}
    assert hist == {"verdict_claim": "persisting", "link_strength": "new_on_edited"}
    assert f["changes"]["texts_rewritten"] == 1 and "answer key" in f["changes"]["note"]
    assert "Changes: texts rewritten 1." in issues.render_md(f)
    files = review_issues.final_files(reviewed, {"final_issues": f, "edits": edits})
    assert set(files) == {"final-graph.json", "final-issues.json", "final-issues.md"}
    g = json.loads(files["final-graph.json"])
    assert g["metadata"]["review"] == {"changes": {"texts_rewritten": {"links": [f"{B}->{H}"]}}}
    assert not any("review_edited" in (v.get("metadata") or {}) for v in g["variables"])
    assert review_issues.final_files(reviewed, {}) == {}


@needs_pf
def test_a_flag_on_a_text_the_review_rewrote_says_so(decorated):
    """D-156 (nested-1008 I6): a stage-2 flag the sweep raised on a text
    the review rewrote, which the last round then judged no defect, says
    so, never "Stage 2's repairs ran out"."""
    i, text = decorated
    B, H = i["B"], i["H"]
    after = {"edge_gate": {"remaining": [{
        "check": "edge_gate", "source": B, "target": H, "kind": "magnitude",
        "note": "judge landed 2 bands from gold (powerful vs moderate); "
                "CONFIRMED (2 of 3 judgments)"}], "advisory": [], "gate_errors": []}}
    before = {"edge_gate": {"remaining": [], "advisory": [], "gate_errors": []}}
    last = {"step1": {"findings": [],
                      "ledger": [{"ref": "P1", "check": "edge_gate", "items": [f"{B}->{H}"],
                                  "note": "reads moderate"}],
                      "findings_list": [{"ref": "P1", "stance": "dismiss", "severity": "minor",
                                         "reason": "it reads at its number"}]},
            "report": {"step1": []}}
    f = review_issues.build(
        text, sweep_final=after, pre_review=(text, before), edited={f"{B}->{H}"},
        edits=[], last_round=last, rnd=2, cold=[], cold_confirmation={}, rounds=[])
    (x,) = [y for y in f["issues"] if y["kind"] == "link_strength"]
    assert x["status"] == "disputed"
    assert x["why_open"] == ("Flagged when stage 3 ran the checks again after the review's "
                             "edits on a text the review rewrote; the review then judged it "
                             "no defect.")


def test_the_reviews_stance_rules_on_stage_twos_flags():
    """User, 2026-11-05: a confirmed stage-2 flag the reviewer dismissed is
    disputed, one it endorsed stays unresolved; an unconfirmed flag it
    endorsed is disputed, one it dismissed (or never saw) is not listed."""
    def iso(status, a, b):
        return {"kind": "claims_inform_each_other", "status": status, "severity": None,
                "items": [{"type": "claim", "id": a}, {"type": "claim", "id": b}],
                "summary": "s", "details": [], "origin": {"stage": "pipeline",
                                                         "check": "isolation_gate"}}
    cause = {"kind": "cause_order", "status": "unresolved", "severity": None,
             "items": [{"type": "claim", "id": "n0"},
                       {"type": "link", "id": "n6->n0", "source": "n6", "target": "n0"},
                       {"type": "link", "id": "n14->n0", "source": "n14", "target": "n0"}],
             "summary": "s", "details": [], "origin": {"stage": "pipeline",
                                                      "check": "cause_order_gate"}}
    last = {"step1": {
        "ledger": [{"ref": "P1", "check": "isolation_gate", "items": ["n9", "n7"], "note": ""},
                   {"ref": "P2", "check": "isolation_gate", "items": ["n2", "n4"], "note": ""},
                   {"ref": "P3", "check": "isolation_gate", "items": ["n3", "n5"], "note": ""},
                   {"ref": "P4", "check": "cause_order_gate", "items": [],
                    "note": "advisory (for the whole-case review): n6 (faint) read as moving "
                            "n0 more than n14 (weak): a reason"}],
        "findings_list": [{"ref": "P1", "stance": "dismiss", "severity": "Minor",
                           "reason": "the chain carries it"},
                          {"ref": "P2", "stance": "endorse", "severity": "major",
                           "reason": "a real tie"},
                          {"ref": "P3", "stance": "endorse", "reason": "real after all"},
                          {"ref": "P4", "stance": "dismiss", "reason": "texts track numbers"}]}}
    st = review_issues.stance_rows(last, 2)
    d = review_issues.ruled(iso("unresolved", "n9", "n7"), st)
    assert d["status"] == "disputed" and d["details"][-1]["text"] == "the chain carries it"
    assert "the review dismissed it" in d["judgments"]
    e = review_issues.ruled(iso("unresolved", "n2", "n4"), st)
    assert e["status"] == "unresolved" and e["details"][-1]["label"] == "The review agreed"
    # the reviewer grades stage 2's flags, a dismissed one too (D-143)
    assert (e["severity"], d["severity"]) == ("major", "minor")
    u = review_issues.ruled(iso("unconfirmed", "n3", "n5"), st)
    assert u["status"] == "disputed" and u["_promoted"] == 1
    assert review_issues.ruled(iso("unconfirmed", "n9", "n7"), st) is None   # dismissed
    assert review_issues.ruled(iso("unconfirmed", "n1", "n8"), st) is None   # never seen
    assert review_issues.ruled(iso("unresolved", "n1", "n8"), st)["status"] == "unresolved"
    c = review_issues.ruled(cause, st)                  # matched through the entry's note
    assert c["status"] == "disputed" and c["review"]["stance_ref"] == "round 2 P4"


def test_stage_twos_duplicates_of_one_defect_ship_as_one_issue():
    """G4 5.5: n16/n19 judged by the isolation check with each claim under
    test came out as two issues. One per defect: the one judged on the
    latest graph (a fresh verdict over one the sweep carried over)."""
    def iso(*ids, carried=False, summary="s"):
        x = {"kind": "claims_inform_each_other", "status": "unresolved", "summary": summary,
             "items": [{"type": "claim", "id": i} for i in ids],
             "origin": {"stage": "pipeline", "check": "isolation_gate"}}
        if carried:
            x["_carried_over"] = True
        return x
    out = review_issues.one_per_defect([iso("n16", "n19", "n17", carried=True, summary="old"),
                                        iso("n19", "n16", summary="new"),
                                        iso("n1", "n9"), iso("n9", "n7")])
    assert [x["summary"] for x in out] == ["new", "s", "s"]
    assert not any("_carried_over" in x for x in out)
    # two pairs sharing one claim are two defects
    assert [[i["id"] for i in x["items"]] for x in out[1:]] == [["n1", "n9"], ["n9", "n7"]]
