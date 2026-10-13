"""The full mock pipeline on a probability-flow 1.x document (build step 2).
Skips itself unless the 1.x package is on the path (see test_causal_graph)."""

import json
from pathlib import Path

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
    import json as _json

    from probability_flow.evidence import Evidence

    from nl_wrapper import describe
    g = build()
    i = ids(g)
    _, res = _run(g.to_json(), qc=False)
    doc = _json.loads(res["document"])
    g2 = pf.CausalGraph.from_json(res["document"])
    gold = res["gold"]
    assert {v.id for v in g2.variables} == {v.id for v in g.variables}
    assert "decorations" not in res                      # the sidecar is retired
    assert res["semantics"] == "factors"
    assert all(e["relation_reason"] for e in gold["edges"])
    assert gold["gates"][0]["node"] == i["G"] and gold["gates"][0]["gate_reason"]
    (grp,) = [c for c in gold["conjunctions"] if c.get("operator")]
    assert grp["operator"] == "and"
    assert {ev["id"] for ev in gold["evidence"].values()} == {
        g[k].evidence.id for k in i.values() if k != i["H"]}

    # claims: name = proposition; decorations; description = template + fuzzy;
    # the template never restates the proposition; the blurb carries no frame
    for v in doc["variables"]:
        if "evidence_for" in v:
            continue
        dec = v["metadata"]["decorations"]
        assert set(dec) == {"numeric", "template", "fuzzy"}
        assert v["name"] == res["glossary"][v["id"]]
        assert v["description"] == f"{dec['template']} {dec['fuzzy']}".strip()
        assert describe.quote(v["name"]) not in dec["template"]
        assert not dec["fuzzy"].startswith("“")
        assert "probability of" in dec["numeric"]

    # evidence nodes: named by their observation; nothing else decorated
    for v in doc["variables"]:
        if "evidence_for" not in v:
            continue
        assert v["name"] == gold["evidence"][v["evidence_for"]]["observation"]
        assert "description" not in v and "label" not in v
        assert "decorations" not in (v.get("metadata") or {})

    # every edge decorated; description = template + fuzzy
    edges = {(e["source"], e["target"]): e for e in doc["edges"]}
    for e in doc["edges"]:
        dec = e["metadata"]["decorations"]
        assert e["description"] == f"{dec['template']} {dec['fuzzy']}".strip(), e
    for e in gold["edges"]:                                   # causal
        dec = edges[(e["source"], e["target"])]["metadata"]["decorations"]
        assert dec["fuzzy"].startswith("Should the cause hold, ")
        assert "multiplied by" in dec["numeric"]
    for part, rec in grp["parts"].items():                    # constitutive
        part_dec = edges[(part, grp["target"])]["metadata"]["decorations"]
        assert part_dec["template"] == rec["template"]
    for gt in gold["gates"]:                                  # gate: names its cause
        dec = edges[(gt["node"], gt["target"])]["metadata"]["decorations"]
        assert dec["fuzzy"].startswith("While the gate holds, should “")
        assert dec["fuzzy"].startswith(
            f"While the gate holds, should {describe.quote(res['glossary'][gt['source']])} hold, ")
    for cid, ev in gold["evidence"].items():                  # evidence: LR+ and its bearing
        dec = edges[(cid, ev["id"])]["metadata"]["decorations"]
        assert dec["fuzzy"].startswith("Given this, ")
        assert ev["observation"].rstrip(".") not in dec["fuzzy"]
        assert "multiplied by" in dec["numeric"]

    # numbers untouched by the write-back — modulo the observation policy:
    # under "true" (the default) every report is written as observed
    # positive, the state the text describes, so compare against the input
    # graph with its reports pinned the same way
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


# ── refusing undecoratable documents before any model call ─────────────────

PF_EXAMPLES = Path("/Users/chatrik/Claude/probability-flow/examples")


def _no_calls(kind, schema, system, user):
    raise AssertionError(f"a model call ({kind}) before the refusal")


def test_decoratable_fixture_passes_preflight():
    assert pipeline.preflight(build().to_json()) == []


@pytest.mark.parametrize("name", ["twelve-angry-men", "speeding-camera"])
def test_hand_authored_table_cpds_are_refused_up_front(name, tmp_path):
    """pf's hand-authored examples carry table CPDs over parents (no odds
    factors to word): run refuses them with every problem listed and no
    model call; the adapter's skeleton raises a clear error, not an
    AttributeError."""
    path = PF_EXAMPLES / f"{name}.json"
    if not path.exists():
        pytest.skip("probability-flow examples not present")
    doc = path.read_text()
    problems = pipeline.preflight(doc)
    assert problems and all("table CPD over its parents" in p or "operator" in p
                            for p in problems)
    with pytest.raises(ValueError, match="cannot decorate this document") as ei:
        pipeline.run(LLMClient(mock=_no_calls), doc, log=lambda *_: None)
    assert len(str(ei.value).splitlines()) == len(problems) + 2
    from nl_wrapper import causal_graph
    with pytest.raises(ValueError, match="has no odds factors"):
        causal_graph.skeleton(causal_graph.load(doc))
    # a set run lists every bad input before starting anything
    good = tmp_path / "good.json"
    good.write_text(build().to_json())
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    bad = pipeline.preflight_files([good, path, broken], documents_only=True)
    assert set(bad) == {path, broken}
    assert bad[broken][0].startswith("unreadable")
    report = pipeline.preflight_report(bad)
    assert report.startswith("2 input(s) cannot be decorated — nothing was started")


def test_preflight_names_every_problem_at_once():
    g = build()
    g.hypothesis = None
    doc = json.loads(g.to_json())
    for c in doc["cpds"]:                               # a counted definition
        if c["cpd"].get("type") == "logical":
            c["cpd"]["operator"] = "at_least"
            c["cpd"]["k"] = 1
    problems = pipeline.preflight(json.dumps(doc))
    assert any("no hypothesis" in p for p in problems), problems
    assert any("'at_least' operator" in p for p in problems), problems
    assert pipeline.preflight({"nodes": []}, documents_only=True) == [
        "not a probability-flow causal-graph document"]
