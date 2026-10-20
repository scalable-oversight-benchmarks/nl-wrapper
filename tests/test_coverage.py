"""Verification coverage (T-J4): every gated item's FINAL text must carry a
successful judgment. A gate-errored judgment marks nothing, so verification
re-judges it; if it keeps erroring, the coverage report says so instead of
shipping silence. Offline."""
from nl_wrapper import pipeline
from nl_wrapper.client import LLMClient

GRAPH = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4,
             "desc": ""}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "lr": 3.0}]}


def _run(stub):
    return pipeline.run(LLMClient(mock=stub), GRAPH,
                        log=lambda *a, **k: None)


def test_errored_judgment_is_recovered_by_verification():
    """The text phase's first judgment of the edge errors -> no failure,
    nothing in `remaining`; an errored judgment is no verdict, so the next
    pass re-judges it and the final report shows full coverage."""
    base = pipeline.oracle_mock(GRAPH)
    lr_calls = []

    def stub(kind, schema, system, user):
        if kind == "qc_factors":
            lr_calls.append(user)
            if len(lr_calls) == 1:
                raise ValueError("simulated judge failure")
        return base(kind=kind, schema=schema, system=system, user=user)

    res = _run(stub)
    eg = res["qc"]["pass-1"]["edge_gate"]
    assert len(eg["gate_errors"]) == 1 and eg["failures"] == []
    er = res["qc"]["final"]["edge_gate"]
    assert er["remaining"] == [] and er["gate_errors"] == []
    assert len(lr_calls) == 2                 # errored + coverage re-judge
    cov = res["qc"]["final"]["coverage"]
    assert cov["edge_gate"] == {"items": 1, "unjudged_final": []}
    assert all(c["unjudged_final"] == [] for c in cov.values())


def test_persistent_error_reported_as_coverage_gap():
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        if kind == "qc_factors":
            raise ValueError("simulated persistent judge failure")
        return base(kind=kind, schema=schema, system=system, user=user)

    res = _run(stub)
    cov = res["qc"]["final"]["coverage"]
    assert cov["edge_gate"]["unjudged_final"] == ["node-1->hypothesis"]
    # gate errors are advisory: nothing counted as an issue, no crash
    assert res["qc"]["final"]["edge_gate"]["remaining"] == []


def test_clean_run_reports_full_coverage():
    res = _run(pipeline.oracle_mock(GRAPH))
    cov = res["qc"]["final"]["coverage"]
    assert set(cov) == {"edge_gate", "restatement_gate", "coparent_gate",
                        "gate_family_gate", "cluster_gate",
                        "credence_gate",
                        # document-only families: empty on a bare skeleton
                        "evidence_gate", "observation_gate", "gate_text_gate",
                        "constituent_gate", "definition_gate", "cause_order_gate",
                        "link_consistency_gate"}
    assert cov["evidence_gate"]["items"] == 0
    assert cov["gate_text_gate"]["items"] == 0
    assert cov["constituent_gate"]["items"] == 0
    assert cov["credence_gate"]["items"] > 0           # every blurb judged
    assert all(c["unjudged_final"] == [] for c in cov.values())
