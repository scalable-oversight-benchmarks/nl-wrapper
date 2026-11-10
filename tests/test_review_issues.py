"""The pieces the review's outsider files are built from
(nl_wrapper.review_issues; docs/issues-format.md): review categories mapped
onto the pipeline's kinds, stage 2's duplicates of one defect, the `changes`
block. The findings themselves: tests/test_review_ledger.py."""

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
