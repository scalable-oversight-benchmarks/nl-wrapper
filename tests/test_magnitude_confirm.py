"""Confirm-before-repair for LR-magnitude flags (T-J2/T-J3): a magnitude
miss triggers one independent re-judgment; unconfirmed flags become
advisory (reported, never repaired, never issue-counted), confirmed flags
repair as before, and a direction flip on the confirm escalates. Offline."""
from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import LREstimate

EDGE = {"id": "e1", "source": "node-1", "target": "hypothesis",
        "etype": "defeas", "lr": 3.0, "label": ""}
GRAPH = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0}],
         "edges": [EDGE]}


def _judge(seq):
    """A client whose qc_lr judgments follow `seq` (list of lr values)."""
    calls = []

    def stub(kind, schema, system, user):
        assert kind == "qc_lr"
        calls.append(user)
        return LREstimate(lr=seq[len(calls) - 1])
    return LLMClient(mock=stub), calls


def test_unconfirmed_magnitude_is_advisory():
    c, calls = _judge([1000.0, 3.5])         # flag, then confirm passes
    f = qc.check_edge(c, EDGE, "X prop", "Y prop", "reason. That said, r2.")
    assert len(calls) == 2
    assert f["kind"] == "magnitude" and f["advisory"] is True
    assert f["confirm_lr"] == 3.5 and "NOT confirmed" in f["note"]


def test_confirmed_magnitude_is_a_failure():
    c, calls = _judge([1000.0, 400.0])       # flag, confirm agrees
    f = qc.check_edge(c, EDGE, "X", "Y", "r. That said, r2.")
    assert len(calls) == 2
    assert f["kind"] == "magnitude" and f.get("confirmed") is True
    assert not f.get("advisory")


def test_confirm_direction_flip_escalates():
    c, calls = _judge([1000.0, 0.2])         # confirm reads it as an attack
    f = qc.check_edge(c, EDGE, "X", "Y", "r. That said, r2.")
    assert f["kind"] == "direction" and "confirming judgment" in f["note"]


def test_passing_judgment_needs_no_confirm_call():
    c, calls = _judge([3.5])
    assert qc.check_edge(c, EDGE, "X", "Y", "r. That said, r2.") is None
    assert len(calls) == 1                   # confirm only on a flag


def test_pipeline_advisory_no_repair_no_healing():
    """An unconfirmed magnitude flag must not regenerate the reason, must
    not seed rechecks, and must not trigger healing rounds — it lands in
    qc_report.edge_gate.advisory only."""
    base = pipeline.oracle_mock(GRAPH)
    lr_calls, gen_calls = [], []

    def stub(kind, schema, system, user):
        if kind == "edge_reasons":
            gen_calls.append(user)
        if kind == "qc_lr":
            lr_calls.append(user)
            if len(lr_calls) == 1:           # first judgment: wildly off
                return LREstimate(lr=1000.0)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, annotate_mode="waves", qc_rounds=2,
                       log=lambda *a, **k: None)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert eg["failures"] == [] and eg["remaining"] == []
    assert len(eg["advisory"]) == 1
    assert eg["advisory"][0]["advisory"] is True
    assert len(gen_calls) == 1               # generation only — no regen
    assert len(lr_calls) == 2                # judgment + confirm, no recheck
    assert "healing_rounds" not in res["qc"]
    assert res["qc"]["final"]["blurb_variety"] == []
