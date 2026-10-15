"""Gates (phase D of the r3 review plan, 2026-10-15): a gate claim alone
must not move its outcome; a gate's mechanism must produce its effect (a
faint reversal is a small tip, not a switch-off)."""

from nl_wrapper import gating, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import _route_gate_family
from nl_wrapper.schemas import GateEffectVerdict, IndependenceVerdict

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
