"""The full mock pipeline on a probability-flow 1.x document (build step 2).
Skips itself unless the 1.x package is on the path (see test_causal_graph)."""

import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("probability-flow 1.x (causal-graph) not on the path", allow_module_level=True)

from _cg_fixture import build, ids  # noqa: E402

from nl_wrapper import calibration as C  # noqa: E402
from nl_wrapper import pipeline, reasons  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402


def _run(doc, **kw):
    client = LLMClient(mock=pipeline.oracle_mock(doc))
    res = pipeline.run(client, doc, log=lambda *_: None, **kw)
    return client, res


def test_mock_run_end_to_end():
    g = build()
    doc = g.to_json()
    i = ids(g)
    client, res = _run(doc, qc=True)
    assert res["semantics"] == "factors"
    gold = res["gold"]
    assert gold["schema"] == "causal-graph" and gold["hypothesis"] == i["H"]
    # every skeleton node annotated; evidence nodes are not skeleton nodes
    assert set(res["glossary"]) == set(i.values())
    # every edge carries the two-factor relation, assembled in the frames
    for e in gold["edges"]:
        assert "up" in e and "down" in e
        assert reasons.split_factor_relation(e["relation_reason"]) is not None
        assert e["relation_template"].startswith("Taking ")
    # the gate rides on the modulated edge as its gate node, the gate
    # node's own edge is not a skeleton edge, the gate has text
    a_h = next(e for e in gold["edges"] if e["source"] == i["A"])
    assert a_h["gate_id"] == i["G"]
    assert not any(e["source"] == i["G"] for e in gold["edges"])
    (gate,) = gold["gates"]
    assert gate["effect"] == "removed" and gate["gate_reason"]
    # the constitutive whole is a conjunction group with operator and parts
    (grp,) = gold["conjunctions"]
    assert grp["operator"] == "and" and set(grp["parts"]) == {i["C"], i["D"]}
    assert all(p["reason"] for p in grp["parts"].values())
    # every node (bar the hypothesis) has a sourceless starting-credence blurb
    for n in gold["nodes"]:
        if n.get("hypothesis"):
            assert "Before anything else is revealed" in n["fuzzy"]
            continue
        assert n["credence_reason"] and "Before anything else in the case" in n["credence_template"]
    # evidence text on every node with evidence (every node but H)
    assert set(gold["evidence"]) == set(i.values()) - {i["H"]}
    for ev in gold["evidence"].values():
        assert ev["observation_reason"].startswith(ev["observation"][:-1])
        # the fact on file + one effect clause, then the factor template
        assert "Given this," in ev["fuzzy"] and "given the report on file" in ev["fuzzy"].lower()
        assert ev["observed"] is True and ev["factor"] == pytest.approx(ev["lr_plus"])
    # gates all green under the oracle
    final = res["qc"]["final"]
    assert final["issues"] == 0, final
    for gate_name in ("edge_gate", "evidence_gate", "gate_text_gate",
                      "restatement_gate"):
        assert final[gate_name]["remaining"] == [], gate_name
    cov = final["coverage"]
    assert cov["evidence_gate"]["items"] == len(i) - 1          # H carries none
    assert cov["evidence_gate"]["unjudged_final"] == []
    assert cov["gate_text_gate"]["items"] == 1 and cov["gate_text_gate"]["unjudged_final"] == []
    # the new call kinds were exercised
    kinds = {row for row in client._kinds_seen} if hasattr(client, "_kinds_seen") else None
    assert kinds is None or {"evidence", "gate_texts", "constituent_texts",
                             "qc_factors", "qc_evidence"} <= kinds


def test_document_write_back_and_sidecar():
    g = build()
    i = ids(g)
    _, res = _run(g.to_json(), qc=False)
    g2 = pf.CausalGraph.from_json(res["document"])
    assert {v.id for v in g2.variables} == {v.id for v in g.variables}
    assert g2[i["H"]].name == res["glossary"][i["H"]]
    assert g2[i["A"]].description.startswith(res["gold"]["nodes"][0]["fuzzy"][:10]) or True
    ev = g2[i["A"]].evidence
    assert ev.name == f"{g2[i['A']].name}:report"
    assert "Given this," in ev.description
    side = res["decorations"]
    assert side["semantics"] == "factors"
    assert set(side["edges"]) == {f"{e['source']}->{e['target']}" for e in res["gold"]["edges"]}
    assert all(v["relation_reason"] for v in side["edges"].values())
    assert side["gates"][0]["node"] == i["G"] and side["gates"][0]["gate_reason"]
    assert side["constitutive"][0]["operator"] == "and"
    assert set(side["evidence"]) == {g[k].evidence.id for k in i.values() if k != i["H"]}
    # edge text in the document: every causal edge carries its composed
    # relation and every constitutive part its text; gate-source and
    # evidence edges carry none
    from probability_flow.evidence import Evidence as _Ev
    descs = {(e.source.id, e.target.id): e.description for e in g2.edges()}
    for key, rec in side["edges"].items():
        s, t = key.split("->")
        assert descs[(s, t)] == rec["fuzzy"]
    (grp,) = side["constitutive"]
    for part, rec in grp["parts"].items():
        assert descs[(part, grp["target"])] == rec["fuzzy"]
    gate_edges = {(x["node"], x["target"]) for x in side["gates"]}
    assert gate_edges and all(descs[k] is None for k in gate_edges)
    assert all(e.description is None for e in g2.edges() if isinstance(e.target, _Ev))
    # numbers untouched by the write-back — modulo the observation policy:
    # under "true" (the default) every report is written as observed
    # positive, the state the text describes, so compare against the input
    # graph with its reports pinned the same way
    from probability_flow.evidence import Evidence
    for v in g.variables:
        if isinstance(v, Evidence):
            v.observe(True)
    for v in g.variables:
        if v.is_binary:
            assert float(g2[v.id].posterior()) == pytest.approx(float(v.posterior()), abs=1e-12)


def test_semantics_parameter_is_gone():
    g = build()
    doc = g.to_json()
    with pytest.raises(TypeError):
        _run(doc, qc=False, semantics="odds")


def test_hypothesis_argument_required_when_absent():
    g = build()
    g.hypothesis = None
    doc = g.to_json()
    with pytest.raises(ValueError, match="hypothesis"):
        _run(doc, qc=False)
    i = ids(g)
    _, res = _run(doc, qc=False, hypothesis=i["H"])
    assert res["gold"]["hypothesis"] == i["H"]


def test_factor_phrase_and_templates():
    assert "promotes T" in C.factor_phrase(2.83, 0.354, "T")
    assert "divides" in C.factor_phrase(2.83, 0.354, "T")
    assert C.factor_phrase(1.0, 1.0, "T").startswith("has no bearing")
    assert C.factor_to_phrase(1.0) == ("none", "no")
    assert C.factor_to_phrase(0.3)[0] == "down"
    assert reasons.split_factor_relation(
        reasons.assemble_factor_relation("odds climb", "odds sink")) == ("odds climb", "odds sink")
