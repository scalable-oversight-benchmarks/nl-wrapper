"""The stage 1 -> stage 2 hand-over (`nl_wrapper.handover`, cleanup D0)."""
from nl_wrapper.handover import Stage1Result
from nl_wrapper.schemas import Topic


def _topic(**kw):
    return Topic(hypothesis="h holds", world="w", tone="neutral",
                 branch_hints=[{"branch_id": "b1", "slots": [
                     {"node_id": "b1", "entry": "the ferry ran late",
                      "if_false": "the ferry ran on time"}]}],
                 **kw)


def test_a_topic_saved_with_gate_hints_still_loads():
    t = _topic(gate_hints=[{"edge": "b1->h", "slots": [
        {"node_id": "g1", "entry": "the gate holds"}]}])
    assert [g.edge for g in t.gate_strands] == ["b1->h"]
    assert "gate_hints" not in t.model_dump()


def test_the_plan_is_read_through_the_result():
    s1 = Stage1Result(topic=_topic(slot_notes={"b1": ["a note"]}),
                      negate_hypothesis=False, hyp_id="h")
    assert s1.entries == {"b1": "the ferry ran late"}
    assert s1.if_false == {"b1": "the ferry ran on time"}
    assert s1.notes("b1") == ["a note"] and s1.notes("x") == []


def test_a_plan_change_makes_a_new_result_and_leaves_the_old_topic():
    s1 = Stage1Result(topic=_topic(), negate_hypothesis=True, hyp_id="h")
    s2 = s1.with_entries({"b1": "the ferry sank"})
    assert s2.entries == {"b1": "the ferry sank"} and s2.if_false == {"b1": ""}
    assert s1.entries == {"b1": "the ferry ran late"}
    assert s2.negate_hypothesis is True and s2.hyp_id == "h"
