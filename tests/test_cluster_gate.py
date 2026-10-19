"""The cluster gate: strand-pair screens (anchor-free — the general
latent-coupling case) with escalation to the best-of-N coupling
judgment. Offline; judges stubbed."""
import json
import threading
from pathlib import Path

from nl_wrapper import pipeline, qc, strands
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import CoupledPair, CouplingVerdict, StrandScreen, Topic

EDGES = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "a2", "target": "a1", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3,
          "gate_id": "u1"},
         {"source": "b2", "target": "b1", "lr": 2.0},
         {"source": "u2", "target": "u1", "lr": 2.0}]
G = {"nodes": [{"id": n, "hypothesis": True if n == "hypothesis" else "ordinary"}
               for n in ("hypothesis", "a1", "a2", "b1", "b2", "u1", "u2")],
     "edges": EDGES}
GL = {"hypothesis": "the hypothesis", "a1": "claim a1", "a2": "claim a2",
      "b1": "claim b1", "b2": "claim b2", "u1": "claim u1",
      "u2": "claim u2"}
TOPIC = Topic(hypothesis="rc", world="w", tone="t",
              branch_hints=[{"branch_id": "a1", "domain": "dA"},
                            {"branch_id": "b1", "domain": "dB"}],
              gate_hints=[{"edge": "b1->hypothesis",
                               "gate_domain": "dU"}],
              subtopic_overlaps=[{"a": "a1", "b": "b1",
                                  "note": "planner suspected overlap"}])


def test_cluster_pairs_enumeration():
    pairs = strands.cluster_pairs(G, TOPIC, GL, "hypothesis")
    keys = {tuple(p["key"]) for p in pairs}
    # branch x branch, uc x other branch, AND uc x its host branch (the
    # Ardmore class — gate-family gate only judges the head family)
    assert ("a1", "b1") in keys
    assert ("a1", "b1->hypothesis/gate") in keys
    assert ("b1", "b1->hypothesis/gate") in keys
    hostp = next(p for p in pairs
                 if tuple(p["key"]) == ("b1", "b1->hypothesis/gate"))
    assert hostp["meet"] == GL["hypothesis"]         # attacked target is hypothesis here
    assert "legitimately engages" in hostp["hint"]
    assert hostp["host_pair"] and not next(
        p for p in pairs if tuple(p["key"]) == ("a1", "b1"))["host_pair"]
    # residual hint rides on the matching pair
    hinted = next(p for p in pairs if tuple(p["key"]) == ("a1", "b1"))
    assert hinted["hint"] == "planner suspected overlap"
    assert hinted["meet"] == GL["hypothesis"]
    assert set(hinted["a"]) == {"a1", "a2"} and set(hinted["b"]) == {"b1", "b2"}


def test_screen_filters_invalid_ids():
    def stub(kind, schema, system, user):
        assert kind == "qc_cluster"
        assert "planner suspected" in user     # hint reaches the prompt
        return StrandScreen(reasoning="", coupled=[
            CoupledPair(a="a2", b="b2", carrier="one ledger"),
            CoupledPair(a="b2", b="a2", carrier="wrong sides"),
            CoupledPair(a="a2", b="zz", carrier="unknown id"),
            CoupledPair(a="a2", b="b1", carrier="  ")])
    got = qc.check_strand_pair(
        LLMClient(mock=stub), ("a1", "b1"), {"a1": "x", "a2": "y"},
        {"b1": "z", "b2": "w"}, "meet", hint="planner suspected overlap")
    assert got == [("a2", "b2", "one ledger")]


def _pairs():
    return strands.cluster_pairs(G, TOPIC, GL, "hypothesis")


def test_run_cluster_gate_screen_then_escalate():
    calls = {"screen": 0, "full": 0}
    lock = threading.Lock()

    class _C:
        def structured(self, *, kind, schema, system, user):
            with lock:
                if kind == "qc_cluster":
                    calls["screen"] += 1
                    if "claim a2" in user and "claim b2" in user:
                        return StrandScreen(reasoning="", coupled=[
                            CoupledPair(a="a2", b="b2",
                                        carrier="one ledger")])
                    return StrandScreen(reasoning="", coupled=[])
                assert kind == "qc_coupling"
                calls["full"] += 1
            return CouplingVerdict(coupled=True, carrier="one ledger",
                                   note="ledger vouches twice")

    ks, fails = qc.run_cluster_gate(_C(), _pairs(), GL, workers=2)
    assert len(ks) == len(_pairs())            # every strand pair screened
    assert calls["full"] == 1                  # one confirmation of the flag
    assert len(fails) == 1
    f = fails[0]
    assert f["check"] == "cluster_gate"
    assert f["nodes"] == ["a2", "b2"] and f["strands"] == ["a1", "b1"]
    assert f["screen_carrier"] == "one ledger"


def test_gate_strand_x_host_branch_flag_on_the_gated_link_is_advisory():
    """A flag on a gate strand x its own host branch is advisory for now
    when its host-side claim is an end of the gated link (b1 -> hypothesis):
    recorded from the screen alone, never confirmed or repaired. A flag on
    another host-branch claim (b2) is confirmed like any other."""
    calls = []

    class _C:
        def structured(self, *, kind, schema, system, user):
            calls.append(kind)
            if kind == "qc_coupling":
                return CouplingVerdict(coupled=True, carrier="one installation")
            if "claim u1" in user and "claim b2" in user:
                return StrandScreen(reasoning="", coupled=[
                    CoupledPair(a=a, b="u1", carrier="one installation")])
            return StrandScreen(reasoning="", coupled=[])
    (host,) = [p for p in _pairs() if p["host_pair"]]
    assert host["gated"] == ["b1", "hypothesis"] and host["host_side"] == "a"
    a = "b1"
    _ks, (f,) = qc.run_cluster_gate(_C(), [host], GL, workers=1)
    assert f["advisory"] and f["host_pair"] and f["nodes"] == ["b1", "u1"]
    assert f["strands"] == ["b1", "b1->hypothesis/gate"]
    assert calls == ["qc_cluster"]             # no confirmation calls
    a = "b2"
    _ks, (f,) = qc.run_cluster_gate(_C(), [host], GL, workers=1)
    assert f["confirmed"] and not f.get("host_pair")
    assert calls.count("qc_coupling") == 1


def test_run_cluster_gate_clean_screens_skip_escalation():
    class _C:
        def structured(self, *, kind, schema, system, user):
            assert kind == "qc_cluster"        # never reaches qc_coupling
            return StrandScreen(reasoning="", coupled=[])
    ks, fails = qc.run_cluster_gate(_C(), _pairs(), GL, workers=2)
    assert len(ks) == len(_pairs()) and fails == []


def test_pipeline_cluster_gate_runs_and_repairs():
    graph = json.loads((Path(__file__).resolve().parent.parent /
                        "examples" / "example-graph.json").read_text())
    base = pipeline.oracle_mock(graph)
    state = {"n": 0}
    fb = []
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        if kind == "qc_cluster" and "node-2" in user and "node-7" in user:
            with lock:
                state["n"] += 1
                first = state["n"] <= 1
            if first:                          # flag once, clean after
                return StrandScreen(reasoning="", coupled=[
                    CoupledPair(a="node-2", b="node-7",
                                carrier="one archive")])
            return StrandScreen(reasoning="", coupled=[])
        if kind == "qc_coupling" and "node-2" in user and "node-7" in user:
            return CouplingVerdict(coupled=True, carrier="one archive",
                                   note="same archive vouches twice")
        if kind == "annotate_repair":
            fb.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph,
                       log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["cluster_gate"]
    assert rep["failures"] and rep["failures"][0]["nodes"] == ["node-2",
                                                              "node-7"]
    assert rep["remaining"] == []
    # the LATER member was repaired with the strand-anchored feedback
    assert any("one archive" in u for u in fb)
    assert res["qc"]["final"]["cluster_gate"]["remaining"] == []
    cov = res["qc"]["final"]["coverage"]["cluster_gate"]
    assert cov["unjudged_final"] == []
