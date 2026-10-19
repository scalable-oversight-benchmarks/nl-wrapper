"""Checks from the seed-145 review (2026-10-19): a link's mechanism must not
run through another claim (edge gate, reliance); an outcome must not take
its cause for granted (restatement gate, presupposition); an outcome's
causes must read in the order of their links' strengths (cause-order
gate); a starting-credence text must give a reason, not only its band
(echo screen). Offline; judges stubbed."""
from types import SimpleNamespace

from nl_wrapper import qc
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import (
    _route_cause_order,
    _route_edge,
    _route_restatement,
)
from nl_wrapper.schemas import (
    CauseOrderVerdict,
    CausePair,
    FactorEstimate,
    RestatementVerdict,
)

GL = {"x": "The yard opened the sea-water line", "y": "She sailed with the line open",
      "h": "A handwheel within reach of the plates", "z": "The ship was lost"}
EDGE = {"source": "x", "target": "y", "up": 3.0, "down": 0.33}
_D = SimpleNamespace(owner={k: "c1" for k in GL}, glossary=GL, emap={("x", "y"): EDGE},
                     must_read=lambda e: "it must read moderate",
                     terr=lambda n: "")


def _client(*verdicts, seen=None):
    seq = iter(verdicts)

    def stub(kind, schema, system, user):
        if seen is not None:
            seen.append((kind, system, user))
        return next(seq)
    return LLMClient(mock=stub)


def test_edge_reliance_on_another_claim_is_confirmed_and_routed():
    seen = []
    est = FactorEstimate(up=3.0, down=0.33, relies_on="h", relied_words="one handwheel")
    f = qc.check_factors(_client(est, est, seen=seen), EDGE, GL["x"], GL["y"],
                         "rel", 3.0, 0.33, case_claims=GL)
    assert f["kind"] == "relies_on" and f["confirmed"] and f["relies_on"] == ["h"]
    # the whole case rides in the cached system prompt, never the message
    assert "THE CASE'S CLAIMS" in seen[0][1] and GL["h"] in seen[0][1]
    assert GL["h"] not in seen[0][2]
    ((item, kind, line),) = _route_edge(_D, f)
    assert item == ("reason", ("x", "y")) and kind == "relies_on:h"
    assert "'one handwheel'" in line and GL["h"] in line
    # X and Y themselves, and unknown ids, are never "another claim"
    for rid in ("x", "y", "nope"):
        est = FactorEstimate(up=3.0, down=0.33, relies_on=rid)
        assert qc.check_factors(_client(est), EDGE, GL["x"], GL["y"], "rel",
                                3.0, 0.33, case_claims=GL) is None


def test_presupposed_cause_rewrites_the_outcome_claim():
    v = RestatementVerdict(restatement=False, presupposes_cause=True,
                           presupposed="sailed from the yard")
    f = qc.check_restatement(_client(v, v), EDGE, GL["x"], GL["y"])
    assert f["kind"] == "presupposes" and f["confirmed"]
    ((item, kind, line),) = _route_restatement(_D, f)
    assert item == ("prop", "y") and kind == "presupposes:x"
    assert "'sailed from the yard'" in line
    # flagged once, then cleared: advisory, never repaired
    clean = RestatementVerdict(restatement=False)
    f = qc.check_restatement(_client(v, clean, clean), EDGE, GL["x"], GL["y"])
    assert f["advisory"]


def test_cause_order_flags_an_inverted_pair_on_the_weaker_claim():
    graph = {"edges": [{"source": "x", "target": "z", "up": 1.3, "down": 0.77},
                       {"source": "h", "target": "z", "up": 3.3, "down": 0.3},
                       {"source": "y", "target": "z", "up": 1.6, "down": 0.6}]}
    pairs = qc.cause_order_pairs(graph)
    # every pair of the outcome's causes a band or more apart; ids sorted,
    # the stronger named
    assert pairs == {"z": [("h", "x", "h"), ("h", "y", "h"), ("x", "y", "y")]}
    inverted = CauseOrderVerdict(pairs=[
        CausePair(first="h", second="x", stronger="second", why="x nearly sinks her"),
        CausePair(first="h", second="y", stronger="comparable"),
        CausePair(first="x", second="y", stronger="comparable")])
    _keys, fails = qc.run_cause_order_gate(_client(inverted, inverted), graph, GL, 1)
    (f,) = fails
    assert f["confirmed"]
    assert [(r["weaker"], r["stronger"]) for r in f["inversions"]] == [("x", "h")]
    ((item, kind, line),) = _route_cause_order(_D, f)
    assert item == ("prop", "x") and kind == "cause_order:h"
    assert "lesser push" in line
    fine = CauseOrderVerdict(pairs=[CausePair(first="h", second="x", stronger="first")])
    assert qc.run_cause_order_gate(_client(fine), graph, GL, 1)[1] == []


def test_echo_screen_catches_a_band_only_starting_credence_text():
    cores = {"a": "Going in, this is very unlikely to be true, but is possible.",
             "b": "very unlikely, starting out.",
             "c": "Deep moorings are costly and placed for long programmes; this "
                  "is very unlikely from the outset."}
    assert [f["node"] for f in qc.blurb_echoes(cores)] == ["a", "b"]
