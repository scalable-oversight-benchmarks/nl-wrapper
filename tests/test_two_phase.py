"""The two QC phases (user plan, 2026-10-16): claims are judged, repaired
merged per claim and re-judged before any generated text exists; the
texts phase never rewrites a claim; the checks of a pass judge
concurrently within the run's concurrency; the entity register is read only
when a text it reads changed. Offline."""
import json
import threading
import time
from pathlib import Path

from nl_wrapper import decoration, pipeline
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import NodeProp

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())
NOLOG = {"log": lambda *a, **k: None}


def test_duplicate_screen_flags_the_later_claim():
    gl = {"h": "H", "a": "The mill burned.", "b": "the  mill BURNED.", "c": "x"}
    (f,) = decoration.duplicate_claims(gl, ["h", "a", "b", "c"], skip={"h"})
    assert (f["node"], f["same_as"]) == ("b", "a")
    assert decoration.duplicate_claims(gl, ["h", "b", "a"], skip={"h"})[0]["node"] == "a"


def test_one_claim_flagged_twice_gets_one_merged_rewrite():
    """A claim two checks flag in one pass is rewritten ONCE, the rewrite
    carrying both findings."""
    base = pipeline.oracle_mock(GRAPH)
    bad = ("These complaints show the fire was not caused by the night watch, "
           "records say.")
    repairs = []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind in ("annotate_edges", "annotate_edges_uc") and \
                "proposition for node-1 ONLY" in user:
            out = out.model_copy(update={"propositions": [
                NodeProp(node_id="node-1", proposition=bad)]})
        if kind == "annotate_repair" and "node-1" in user.rsplit("TARGETED REPAIR", 1)[-1]:
            repairs.append(user)
        return out

    res = pipeline.run(LLMClient(mock=stub), GRAPH, **NOLOG)
    assert len(repairs) == 1
    assert "cannot resolve" in repairs[0] and "rules on a causal question" in repairs[0]
    first = res["qc"]["claims"]["rounds"][0]
    assert first["findings"] == {"dangling": 1, "verdict": 1}
    assert first["items"] == 1                      # one item, both findings


def test_checks_of_a_pass_judge_concurrently_within_the_bound():
    base = pipeline.oracle_mock(GRAPH)
    lock = threading.Lock()
    state = {"now": 0, "max": 0, "kinds_live": set(), "overlap": False}

    def stub(kind, schema, system, user):
        judged = kind.startswith("qc_")
        if judged:
            with lock:
                state["now"] += 1
                state["max"] = max(state["max"], state["now"])
                if state["kinds_live"] - {kind}:
                    state["overlap"] = True
                state["kinds_live"].add(kind)
            # hold the call (up to 0.1 s) until a call of another check is in
            # flight: a pass that runs its checks concurrently overlaps them
            # every time, a serial one never does
            for _ in range(10):
                with lock:
                    if state["kinds_live"] - {kind}:
                        state["overlap"] = True
                        break
                time.sleep(0.01)
        try:
            return base(kind=kind, schema=schema, system=system, user=user)
        finally:
            if judged:
                with lock:
                    state["now"] -= 1
                    state["kinds_live"].discard(kind)

    pipeline.run(LLMClient(mock=stub), GRAPH, concurrency=2, **NOLOG)
    assert state["max"] <= 2                        # the run's bound holds
    assert state["overlap"]                         # two checks ran at once


def test_the_text_phase_never_rewrites_a_claim(monkeypatch):
    """Even a text-phase finding that routes to a claim is dropped (and
    recorded), never repaired."""
    rogue = decoration._Det(
        "rogue", "rogue", "claims",
        check=lambda d, gl: [{"node": "node-1"}],
        count=lambda d, gl: 1,
        route=lambda d, f: [(("prop", "node-1"), "rogue", "- rewrite it")])
    monkeypatch.setattr(decoration, "TEXT_DETS", (rogue,))
    base = pipeline.oracle_mock(GRAPH)
    contexts = []
    holder = {}

    def stub(kind, schema, system, user):
        if kind == "annotate_repair":
            contexts.append(holder["c"]._context)
        return base(kind=kind, schema=schema, system=system, user=user)

    client = LLMClient(mock=stub)
    holder["c"] = client
    res = pipeline.run(client, GRAPH, qc_rounds=1, **NOLOG)
    assert not any(c.startswith("texts") for c in contexts)
    assert res["qc"]["texts"]["rounds"][0]["claim_items_dropped"] == ["prop:node-1"]


def test_the_register_is_read_over_the_claims_then_with_the_texts():
    """A clean document: one read over the claims alone (its cross-strand
    hints reach the cluster gate), one with every report and source; no
    re-read while nothing it reads changes."""
    import pytest
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build
    doc = build().to_json()
    base = pipeline.oracle_mock(doc)
    reads = []

    def stub(kind, schema, system, user):
        if kind == "entity_register":
            reads.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, **NOLOG)
    assert len(reads) == 2
    assert "/evidence]" not in reads[0] and "/evidence]" in reads[1]
    assert res["qc"]["final"]["issues"] == 0


def test_the_cluster_gate_waits_for_the_claims_register_and_gets_its_hint():
    import pytest
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build

    from nl_wrapper.schemas import Entity, EntityMention, EntityRegister
    doc = build().to_json()
    base = pipeline.oracle_mock(doc)
    order, screens = [], []
    claims = None

    def stub(kind, schema, system, user):
        nonlocal claims
        order.append(kind)
        if kind == "entity_register" and "/evidence]" not in user:
            # an invented thing in every claim: it spans strands
            claims = [line.split("]")[0][1:] for line in user.splitlines()
                      if line.startswith("[")]
            return EntityRegister(entities=[Entity(
                name="the Vell ledger",
                mentions=[EntityMention(item=c) for c in claims])])
        if kind == "qc_cluster":
            screens.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    pipeline.run(LLMClient(mock=stub), doc, **NOLOG)
    if not screens:
        pytest.skip("the fixture has no strand pairs to screen")
    assert order.index("entity_register") < order.index("qc_cluster")
    assert any("'the Vell ledger'" in s for s in screens)


def _report_dropping(doc, drop, times):
    """An oracle whose evidence writer leaves `drop`'s report out of its
    first `times` replies that ask for it (the writer's validation then
    fails, as s145's n1 report did on 2026-10-19)."""
    base = pipeline.oracle_mock(doc)
    asked = []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "evidence" and f"[{drop}]" not in user and drop in user:
            asked.append(user)
            if times is None or len(asked) <= times:
                out = out.model_copy(update={"evidence": [
                    e for e in out.evidence if e.node_id != drop]})
        return out
    return stub, asked


def test_a_report_never_written_is_generated_in_the_text_phase():
    import pytest
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids
    g = build()
    doc, a = g.to_json(), ids(g)["A"]
    stub, asked = _report_dropping(doc, a, times=2)   # both generation tries
    res = pipeline.run(LLMClient(mock=stub), doc, **NOLOG)
    assert len(asked) == 3                     # generation x2, then the repair wave
    assert res["qc"]["final"]["unwritten"] == {}
    assert res["qc"]["texts"]["rounds"][0]["repaired"]["unwritten_generated"] == 1


def test_a_report_still_missing_is_an_issue_on_its_item():
    import pytest
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids
    g = build()
    doc, a = g.to_json(), ids(g)["A"]
    stub, _asked = _report_dropping(doc, a, times=None)
    res = pipeline.run(LLMClient(mock=stub), doc, qc_rounds=1, **NOLOG)
    final = res["qc"]["final"]
    assert final["unwritten"] == {"evidence": [a]} and final["issues"] >= 1
    assert ("evidence", a) in pipeline.unresolved_items(final)


def test_the_document_carries_the_setting():
    import pytest
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build
    doc = build().to_json()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, **NOLOG)
    out = json.loads(res["document"])
    world = res["topic"].world if hasattr(res["topic"], "world") else res["topic"]["world"]
    assert out["metadata"]["setting"] == world
    hyp = next(v for v in out["variables"] if v["id"] == out["hypothesis"])
    assert "The setting: " in hyp["description"]
