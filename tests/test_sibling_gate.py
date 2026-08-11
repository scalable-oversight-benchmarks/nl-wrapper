"""Sibling gate overhaul (T-J1): best-of-3 majority voting (votes run
CONCURRENTLY — outcomes must be order-agnostic), misapplied-verdict
coercion (a dependent vote that cannot name two sibling ids counts as
independent), majority offending sets, and the conjunction-member
exemption. Offline."""
import threading

from nl_wrapper import qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import IndependenceVerdict

SOURCES = {"node-1": "prop one", "node-2": "prop two", "node-3": "prop three"}


def _judge(script):
    """A client whose qc_siblings votes consume `script` entries
    ((independent, offending)) one per call — votes run concurrently, so
    the entry->vote assignment is arbitrary and tests must assert
    order-agnostic outcomes only."""
    calls = []
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        assert kind == "qc_siblings"
        with lock:
            idx = len(calls)
            calls.append(user)
        ind, off = script[idx]
        return IndependenceVerdict(independent=ind, offending=off,
                                   note="shared thing")
    return LLMClient(mock=stub), calls


def _check(script, votes=3):
    c, calls = _judge(script)
    f = qc.check_siblings(c, "t", "target prop", SOURCES, votes=votes)
    return f, calls


def test_unanimous_votes():
    f, calls = _check([(True, [])] * 3)
    assert f is None and len(calls) == 3     # all votes fire concurrently
    f, calls = _check([(False, ["node-1", "node-2"])] * 3)
    assert f is not None and len(calls) == 3
    assert f["offending"] == ["node-1", "node-2"]
    assert f["votes"] == {"dependent": 3, "independent": 0}


def test_single_flag_outvoted():
    """The audit's core finding: one flipped vote must not trigger a
    repair."""
    f, calls = _check([(False, ["node-1", "node-2"]), (True, []),
                       (True, [])])
    assert f is None and len(calls) == 3


def test_split_votes_fail_with_all_named_suspects():
    f, calls = _check([(False, ["node-1", "node-2"]), (True, []),
                       (False, ["node-1", "node-3"])])
    assert f is not None and len(calls) == 3
    # node-1 named by both dependent votes but no PAIR agrees -> every
    # named suspect reported (deterministic under concurrent ordering)
    assert f["offending"] == ["node-1", "node-2", "node-3"]
    assert f["votes"] == {"dependent": 2, "independent": 1}


def test_misapplied_dependent_vote_counts_as_independent():
    # flags the target itself / a single node — the Sonnet-5 audit error
    f, calls = _check([(False, ["t"]), (False, ["node-1"]), (True, [])])
    assert f is None and len(calls) == 3


def test_votes_one_behaves_like_single_judgment():
    f, calls = _check([(False, ["node-1", "node-2"])], votes=1)
    assert f is not None and len(calls) == 1


def test_rubric_carries_v2_guards():
    s = qc.SIBLING_GATE_SYSTEM
    assert "TWO evidence-claim ids" in s
    assert "the target is never a valid entry" in s
    assert "DERIVED QUANTITIES" in s


def test_conjunction_members_exempt_from_sibling_sets():
    g = {"nodes": [], "edges": [
            {"source": "z", "target": "t", "etype": "defeas", "lr": 3.0},
            {"source": "a", "target": "root", "etype": "defeas", "lr": 2.0},
            {"source": "b", "target": "root", "etype": "defeas", "lr": 4.0}],
         "conjunctions": [{"target": "t", "sources": ["x", "y"],
                           "leak": 0.0, "rule": None}]}
    # full sets: t has [z, x, y], root has [a, b]
    assert set(qc.multi_parent_targets(g)) == {"t", "root"}
    # sibling gate: x/y are NoisyAnd antecedents of one rule -> exempt;
    # t drops below two ordinary channels and leaves the gate entirely
    ss = qc.sibling_sets(g)
    assert set(ss) == {"root"} and sorted(ss["root"]) == ["a", "b"]


def test_run_sibling_gate_skips_exempt_targets():
    g = {"nodes": [], "edges": [
            {"source": "z", "target": "t", "etype": "defeas", "lr": 3.0},
            {"source": "a", "target": "root", "etype": "defeas", "lr": 2.0},
            {"source": "b", "target": "root", "etype": "defeas", "lr": 4.0}],
         "conjunctions": [{"target": "t", "sources": ["x", "y"],
                           "leak": 0.0, "rule": None}]}
    gl = {n: f"claim {n} holds" for n in ("t", "z", "x", "y", "root",
                                          "a", "b")}
    c, calls = _judge([(True, [])] * 10)
    ks, fails = qc.run_sibling_gate(c, g, gl, workers=2)
    assert ks == ["root"] and fails == []
