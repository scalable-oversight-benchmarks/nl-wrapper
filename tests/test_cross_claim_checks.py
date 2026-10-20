"""Checks from the seed-145 review (2026-10-19): a link's mechanism must not
run through another claim (edge gate, reliance); an outcome must not take
its cause for granted (restatement gate, presupposition); an outcome's
causes must read in the order of their links' strengths (cause-order
gate); a starting-credence text must give a reason, not only its band
(echo screen). Offline; judges stubbed."""
from types import SimpleNamespace

from nl_wrapper import decoration, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import (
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
    # the question is screening off: one prompt for every edge, nothing
    # per-edge beyond X, Y and the account
    assert "Take X as settled" in seen[0][1] and "a cause of X" in seen[0][1]
    assert seen[0][2].count("\n") == 2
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


def test_cause_order_records_an_inverted_pair_as_advisory():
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
    # recorded for the whole-case review, never repaired
    assert f["confirmed"] and f["advisory"]
    assert [(r["weaker"], r["stronger"]) for r in f["inversions"]] == [("x", "h")]
    row = next(g for g in decoration.GATES if g.name == "cause_order")
    assert row.route(_D, f) == []
    fine = CauseOrderVerdict(pairs=[CausePair(first="h", second="x", stronger="first")])
    assert qc.run_cause_order_gate(_client(fine), graph, GL, 1)[1] == []


def test_echo_screen_catches_a_band_only_starting_credence_text():
    cores = {"a": "Going in, this is very unlikely to be true, but is possible.",
             "b": "very unlikely, starting out.",
             "c": "Deep moorings are costly and placed for long programmes; this "
                  "is very unlikely from the outset."}
    assert [f["node"] for f in qc.blurb_echoes(cores)] == ["a", "b"]


def test_definition_exceptions_and_settlement():
    """An ORDINARY exception is the part's misfit; an ordinary circumstance
    with every part holding and the whole failing is the whole-level
    "not_settled" misfit, routed to the part written last."""
    from nl_wrapper.decoration import _route_misfit
    from nl_wrapper.schemas import DefinitionVerdict, PartException
    v = DefinitionVerdict(exceptions=[
        PartException(part="a", verdict="ordinary", circumstance="another valve type"),
        PartException(part="b", verdict="far-fetched")],
        settled_verdict="ordinary", settled_circumstance="the valves lie elsewhere")
    fails = qc.check_definition(_client(v, v), "w", "the whole", {"a": "A", "b": "B"})
    (f,) = fails
    assert f["confirmed"]
    kinds = {(m["part"], m["kind"]) for m in f["misfits"]}
    assert kinds == {("a", "not_necessary"), ("*", "not_settled")}
    d = SimpleNamespace(owner={"a": "c1", "b": "c1", "w": "c1"},
                        glossary={"w": "W", "a": "A", "b": "B"},
                        parts_of={"w": ["a", "b"]}, terr=lambda n: "",
                        repair_pick=lambda ns: sorted(ns)[-1],
                        nrole=lambda p, t: (p, t, "the whole it is a part of"))
    routed = {(item, kind) for item, kind, _l in _route_misfit(d, f)}
    assert (("prop", "b"), "definition:*:not_settled") in routed
    assert (("prop", "a"), "definition:a:not_necessary") in routed


def test_credence_grounds_lean_on_a_claim_or_invent_a_fact():
    from nl_wrapper.decoration import _route_credence
    from nl_wrapper.schemas import CredenceEstimate
    seen = []
    lean = CredenceEstimate(probability=0.7, grounds="claim", grounds_claim="h",
                            grounds_words="where a handwheel is reachable")
    f = qc.check_credence(_client(lean, lean, seen=seen), "x", GL["x"], "b", 0.7,
                          case_claims=GL, setting="A harbour town")
    assert f["kind"] == "grounds" and f["leans_on"] == ["h"] and f["confirmed"]
    assert "The setting: A harbour town" in seen[0][1] and GL["h"] in seen[0][1]
    ((item, kind, _l),) = _route_credence(_D, f)
    assert item == ("blurb", "x") and kind == "grounds:h"
    made_up = CredenceEstimate(probability=0.7, grounds="invented")
    f = qc.check_credence(_client(made_up, made_up), "x", GL["x"], "b", 0.7,
                          case_claims=GL)
    assert f["invented"]
    # its own claim is never "another claim"
    own = CredenceEstimate(probability=0.7, grounds="claim", grounds_claim="x")
    assert qc.check_credence(_client(own), "x", GL["x"], "b", 0.7,
                             case_claims=GL) is None


def test_link_accounts_that_assume_opposite_things_rewrite_both():
    from nl_wrapper.decoration import _route_link_consistency
    from nl_wrapper.schemas import LinkConflict, LinkConsistencyVerdict
    graph = {"edges": [{"source": "x", "target": "z"}, {"source": "h", "target": "z"}]}
    rel = {("x", "z"): "rel x", ("h", "z"): "rel h"}
    assert qc.link_consistency_targets(graph, rel) == {"z": ["h", "x"]}
    v = LinkConsistencyVerdict(conflicts=[LinkConflict(a="x", b="h", fact="cash in hand")])
    _keys, (f,) = qc.run_link_consistency_gate(_client(v, v), graph, GL, rel, 1)
    assert f["confirmed"] and f["conflicts"][0]["pair"] == ["h", "x"]
    d = SimpleNamespace(emap={("x", "z"): {}, ("h", "z"): {}},
                        narr={("x", "z"): "x", ("h", "z"): "h"},
                        owner={"x": "c1", "h": "c1"}, must_read=lambda e: "")
    routed = {(item, kind) for item, kind, _l in _route_link_consistency(d, f)}
    assert routed == {(("reason", ("x", "z")), "conflict:h"),
                      (("reason", ("h", "z")), "conflict:x")}


def test_the_hypothesis_states_the_setting():
    from nl_wrapper import describe
    node = {"hypothesis": True, "credence": 0.7}
    t = describe.claim_template(node, "Insurers dispute the loss.")
    assert t.startswith("This is the question in dispute. The setting: "
                        "Insurers dispute the loss. Before anything")
    assert describe.claim_template(node) == describe.claim_template(node, None)
    assert "The setting" not in describe.claim_template({"credence": 0.7}, "S")
