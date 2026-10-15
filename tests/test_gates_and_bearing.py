"""Gates and the hypothesis (phase D of the r3 review plan, 2026-10-15): a
gate claim alone must not move its outcome; a gate's mechanism must
produce its effect (a faint reversal is a small tip, not a switch-off);
and every claim, read alone, must bear on the hypothesis no more than the
claim's lever on it in the reveal game (everything else revealed with its
report, except the claims that reach the hypothesis only through it)."""
import pytest

from nl_wrapper import gating, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import _route_bearing, _route_gate_family
from nl_wrapper.schemas import ClaimsFactorEstimate, GateEffectVerdict, IndependenceVerdict

# ── gate inertness (the gate-family gate) ──────────────────────────────────

SOURCES = {"s": "The berth stood vacant", "u": "The rubric reserves the column"}


def _family(*votes):
    seq = iter(votes)

    def stub(kind, schema, system, user):
        ind, off, moving = next(seq)
        return IndependenceVerdict(independent=ind, offending=off, moving=moving,
                                   note="a reserved column")
    return LLMClient(mock=stub)


def test_a_gate_that_moves_its_outcome_alone_is_flagged_by_majority():
    f = qc.check_gate_family(_family((True, [], ["u"]), (True, [], ["u"]), (True, [], [])),
                             ("s", "t"), SOURCES["s"], "Initials stand in the column",
                             SOURCES, votes=3)
    assert f["kind"] == "gate_moves_outcome" and f["moving"] == ["u"]
    assert f["offending"] == []
    assert qc.check_gate_family(_family((True, [], ["u"]), (True, [], []), (True, [], [])),
                                ("s", "t"), SOURCES["s"], "t", SOURCES, votes=3) is None
    # the source is never a "moving gate"
    assert qc.check_gate_family(_family(*[(True, [], ["s"])] * 3), ("s", "t"),
                                SOURCES["s"], "t", SOURCES, votes=3) is None
    assert "THE GATE ALONE AND THE OUTCOME" in qc.GATE_FAMILY_SYSTEM


def test_dependence_and_moving_ride_on_one_failure():
    f = qc.check_gate_family(_family(*[(False, ["s", "u"], ["u"])] * 3), ("s", "t"),
                             SOURCES["s"], "t", SOURCES, votes=3)
    assert f["offending"] == ["s", "u"] and f["moving"] == ["u"]


class _D:
    owner = {"u": "c4", "s": "c1"}
    glossary = {"t": "Initials stand in the column", "n19": "x"}
    graph = {"edges": []}
    hyp_id = "H"

    @staticmethod
    def repair_rest(nodes):
        return [n for n in nodes if n != "s"]

    @staticmethod
    def terr(nid):
        return ""


def test_moving_gate_is_rewritten_to_act_through_the_link():
    f = {"edge": ["s", "t"], "offending": [], "moving": ["u"], "note": "n"}
    ((key, kind, line),) = _route_gate_family(_D, f)
    assert key == ("prop", "u") and kind == "gate_moves_outcome"
    assert "no effect of its own on the outcome" in line


# ── the mechanism matches the effect ───────────────────────────────────────

def test_mechanism_lines():
    rev = gating.mechanism_line("reversed", 1.36, 0.73, 0.65, 1.53)
    assert "only SLIGHTLY" in rev and "switch-off, not a reversal" in rev
    assert "almost to nothing" in gating.mechanism_line("weakened", 1.04, 0.96, 2.1, 0.48)
    assert "almost to nothing" not in gating.mechanism_line("weakened", 1.6, 0.6, 3.0, 0.3)
    assert "stops mattering" in gating.mechanism_line("removed", 1.0, 1.0)
    assert "MECHANISM MATCHES THE CHANGE" in reasons.GATE_SYSTEM


def _effect(*verdicts):
    seq = iter(verdicts)

    def stub(kind, schema, system, user):
        assert kind == "qc_gate_effect"
        change, fits = next(seq)
        return GateEffectVerdict(change=change, mechanism_fits=fits, note="n")
    return LLMClient(mock=stub)


def test_gate_effect_check():
    args = ("The rubric reserves the column", "The berth stood vacant",
            "Initials stand in the column", "inhibits the outcome", "text")
    f = qc.check_gate_effect(_effect(("switched off", True), ("switched off", True)),
                             *args, "reversed")
    assert f["kind"] == "effect_mismatch" and f["confirmed"]
    assert "switched off" in f["note"] and "reversed" in f["note"]
    f = qc.check_gate_effect(_effect(("reversed", False), ("reversed", True)),
                             *args, "reversed")
    assert f["advisory"] is True
    assert qc.check_gate_effect(_effect(("reversed", True)), *args, "reversed") is None
    assert qc.check_gate_effect(_effect(("switched_off", True)), *args, "removed") is None


def test_gate_text_gate_reports_the_change_finding():
    from nl_wrapper.schemas import FactorEstimate
    graph = {"edges": [{"source": "s", "target": "t", "up": 0.65, "down": 1.53}],
             "gates": [{"node": "g", "source": "s", "target": "t", "up": 1.36,
                        "down": 0.73, "effect": "reversed"}]}
    gl = {"g": "G holds", "s": "S holds", "t": "T holds"}

    def stub(kind, schema, system, user):
        if kind == "qc_gate_effect":
            assert "Normally, the cause inhibits" in user
            return GateEffectVerdict(change="switched off", mechanism_fits=True)
        return FactorEstimate(up=1.36, down=0.73)

    _, fails = qc.run_gate_text_gate(LLMClient(mock=stub), graph, gl,
                                     {("g", "s", "t"): {"text": "x"}}, workers=1,
                                     prime=False)
    assert [(f["kind"], f["gate"]) for f in fails] == [("effect_mismatch", "g")]


# ── bearing on the hypothesis ──────────────────────────────────────────────

@pytest.mark.parametrize("model, read, kind", [
    ((1.04, 0.97), (3.0, 0.4), "bearing_stronger"),     # r3's n19: a hidden link
    ((1.0, 1.0), (3.0, 0.4), "bearing_stronger"),       # no path, yet it bears
    ((1.0, 1.0), (1.3, 0.85), None),
    ((2.7, 0.7), (1.2, 0.9), None),                     # weaker: the paths do it
    ((2.7, 0.7), (0.3, 2.5), "bearing_direction"),
    ((2.7, 0.7), (3.0, 0.6), None),
])
def test_bearing_verdict(model, read, kind):
    assert qc.bearing_verdict(*model, *read)[0] == kind


def test_bearing_check_confirms_then_routes_a_rewrite():
    seq = iter([(3.0, 0.4), (2.8, 0.45)])

    def stub(kind, schema, system, user):
        # H is run-stable: it ends the cached system prompt, the claim is the message
        assert kind == "qc_bearing" and 'H (the question): "Finch staged it"' in system
        assert user == 'X (a claim): "One agreed account"'
        up, down = next(seq)
        return ClaimsFactorEstimate(up=up, down=down)

    graph = {"bearing": {"n19": {"up": 1.04, "down": 0.97}}}
    _, (f,) = qc.run_bearing_gate(LLMClient(mock=stub), graph,
                                  {"H": "Finch staged it", "n19": "One agreed account"},
                                  "H", workers=1, prime=False)
    assert f["kind"] == "bearing_stronger" and f["confirmed"]
    ((key, kind, line),) = _route_bearing(type("D", (_D,), {"owner": {"n19": "c7"}}), f)
    assert key == ("prop", "n19") and "hidden" not in kind and "own plain fact" in line


def test_model_bearing_is_the_lever_in_the_reveal_context():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids

    from nl_wrapper import causal_graph
    g = build()
    i = ids(g)
    b = causal_graph.hypothesis_bearing(causal_graph.load(g.to_json()))
    assert i["H"] not in b and set(b) == set(i.values()) - {i["H"]}
    assert b[i["A"]]["up"] > 1 > b[i["A"]]["down"]          # a promoting cause
    assert b[i["E"]]["up"] > 1                              # an effect, read back
    # the parts C, D reach the hypothesis only through B: left out with it
    assert b[i["B"]]["left_out"] == sorted([i["C"], i["D"]])
    assert b[i["C"]]["left_out"] == []
    for x in b.values():                     # a reveal never exceeds the lever
        lo, hi = sorted((x["up"], x["down"]))
        for push in (x["push_bare"], x["push_report"]):
            assert lo - 1e-3 <= push <= hi + 1e-3


def test_pipeline_runs_the_bearing_gate_on_a_document():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids

    from nl_wrapper import pipeline
    g = build()
    doc, i = g.to_json(), ids(g)
    base = pipeline.oracle_mock(doc)
    asked = []

    def stub(kind, schema, system, user):
        if kind == "qc_bearing":
            asked.append(user)
            if f'"claim {i["C"]} holds"' in user:     # a part read as decisive
                return ClaimsFactorEstimate(up=40.0, down=0.05)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *a, **k: None)
    bg = res["qc"]["pass-1"]["bearing_gate"]
    assert len(asked) >= len(i) - 1
    assert [f["node"] for f in bg["failures"]] == [i["C"]]
