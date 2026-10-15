"""Confirm-before-repair for factor-magnitude flags: a magnitude miss on
the edge gate triggers one independent re-judgment; unconfirmed flags
become advisory (reported, never repaired, never issue-counted), confirmed
flags repair as before, and a direction flip on the confirm escalates.
Offline."""
from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import FactorEstimate

EDGE = {"id": "e1", "source": "node-1", "target": "hypothesis",
        "lr": 81.0, "up": 9.0, "down": 1 / 9}
GRAPH = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4,
             "desc": ""}],
         "edges": [EDGE]}


def _judge(seq):
    """A client whose qc_factors judgments follow `seq` ((up, down) pairs)."""
    calls = []

    def stub(kind, schema, system, user):
        assert kind == "qc_factors"
        calls.append(user)
        up, down = seq[len(calls) - 1]
        return FactorEstimate(up=up, down=down)
    return LLMClient(mock=stub), calls


TEXT = "Should the cause hold, r. Should it not, r2."


def test_unconfirmed_magnitude_is_advisory():
    # flag (far too weak), the second passes, the third decides: passes
    c, calls = _judge([(1.2, 0.9), (8.0, 0.12), (7.5, 0.13)])
    f = qc.check_factors(c, EDGE, "X prop", "Y prop", TEXT, EDGE["up"], EDGE["down"])
    assert len(calls) == 3
    assert f["kind"] == "magnitude" and f["advisory"] is True
    assert f["confirm_up"] == 8.0 and "NOT confirmed" in f["note"]


def test_confirmed_magnitude_is_a_failure():
    c, calls = _judge([(1.2, 0.9), (1.1, 0.95)])      # flag, confirm agrees
    f = qc.check_factors(c, EDGE, "X", "Y", TEXT, EDGE["up"], EDGE["down"])
    assert len(calls) == 2
    assert f["kind"] == "magnitude" and f.get("confirmed") is True
    assert not f.get("advisory")


def test_confirm_direction_flip_escalates():
    c, calls = _judge([(1.2, 0.9), (0.2, 5.0)])       # confirm reads it as inhibiting
    f = qc.check_factors(c, EDGE, "X", "Y", TEXT, EDGE["up"], EDGE["down"])
    # the most severe failure any flagging judgment found
    assert f["kind"] == "direction" and f["confirmed"] and "2 of 2" in f["note"]


def test_passing_judgment_needs_no_confirm_call():
    c, calls = _judge([(8.0, 0.12)])
    assert qc.check_factors(c, EDGE, "X", "Y", TEXT, EDGE["up"], EDGE["down"]) is None
    assert len(calls) == 1                   # confirm only on a flag


def test_pipeline_advisory_no_repair_no_healing():
    """An unconfirmed magnitude flag must not regenerate the reason and
    must not trigger a repair round — it lands in qc_report.edge_gate.advisory
    only."""
    base = pipeline.oracle_mock(GRAPH)
    calls, gen_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "edge_reasons":
            gen_calls.append(user)
        if kind == "qc_factors":
            calls.append(user)
            if len(calls) == 1:              # first judgment: wildly off
                return FactorEstimate(up=1.2, down=0.9)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, qc_rounds=2,
                       log=lambda *a, **k: None)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert eg["failures"] == [] and eg["remaining"] == []
    assert len(eg["advisory"]) == 1
    assert eg["advisory"][0]["advisory"] is True
    assert len(gen_calls) == 0               # seeds kept — no regen
    assert res["qc"]["qc_rounds"]["run"]["texts"] == 0
    assert res["qc"]["final"]["issues"] == 0
