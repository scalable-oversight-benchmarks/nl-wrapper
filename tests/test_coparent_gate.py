"""Co-parent gate overhaul (T-J1): best-of-3 majority voting (votes run
CONCURRENTLY — outcomes must be order-agnostic), misapplied-verdict
coercion (a dependent vote that cannot name two co-parent ids counts as
independent), majority offending sets, and the conjunction-member
exemption. Offline."""
import threading

from nl_wrapper import qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import IndependenceVerdict

SOURCES = {"node-1": "prop one", "node-2": "prop two", "node-3": "prop three"}


def _judge(script):
    """A client whose qc_coparents votes consume `script` entries
    ((independent, offending)) one per call — votes run concurrently, so
    the entry->vote assignment is arbitrary and tests must assert
    order-agnostic outcomes only."""
    calls = []
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        assert kind == "qc_coparents"
        with lock:
            idx = len(calls)
            calls.append(user)
        ind, off = script[idx]
        return IndependenceVerdict(independent=ind, offending=off,
                                   note="shared thing")
    return LLMClient(mock=stub), calls


def _check(script, votes=3):
    c, calls = _judge(script)
    f = qc.check_coparents(c, "t", "target prop", SOURCES, votes=votes)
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
    s = qc.COPARENT_GATE_SYSTEM
    assert "TWO cause-claim ids" in s
    assert "the outcome is never a valid entry" in s
    assert "DERIVED QUANTITIES" in s


def test_conjunction_members_exempt_from_coparent_sets():
    g = {"nodes": [], "edges": [
            {"source": "z", "target": "t", "etype": "defeas", "lr": 3.0},
            {"source": "a", "target": "hypothesis", "etype": "defeas", "lr": 2.0},
            {"source": "b", "target": "hypothesis", "etype": "defeas", "lr": 4.0}],
         "conjunctions": [{"target": "t", "sources": ["x", "y"],
                           "leak": 0.0, "rule": None}]}
    # full sets: t has [z, x, y], the hypothesis has [a, b]
    assert set(qc.multi_parent_targets(g)) == {"t", "hypothesis"}
    # co-parent gate: x/y are NoisyAnd antecedents of one rule -> exempt;
    # t drops below two ordinary channels and leaves the gate entirely
    ss = qc.coparent_sets(g)
    assert set(ss) == {"hypothesis"} and sorted(ss["hypothesis"]) == ["a", "b"]


def test_run_coparent_gate_skips_exempt_targets():
    g = {"nodes": [], "edges": [
            {"source": "z", "target": "t", "etype": "defeas", "lr": 3.0},
            {"source": "a", "target": "hypothesis", "etype": "defeas", "lr": 2.0},
            {"source": "b", "target": "hypothesis", "etype": "defeas", "lr": 4.0}],
         "conjunctions": [{"target": "t", "sources": ["x", "y"],
                           "leak": 0.0, "rule": None}]}
    gl = {n: f"claim {n} holds" for n in ("t", "z", "x", "y", "hypothesis",
                                          "a", "b")}
    c, calls = _judge([(True, [])] * 10)
    ks, fails = qc.run_coparent_gate(c, g, gl, workers=2)
    assert ks == ["hypothesis"] and fails == []


# ── geometry exemptions (2026-08-22): pairs the graph itself links ─────────
# hypothesis <- a, b ; a <- b (chain inside the co-parent set) ; hypothesis <- c, d ; e -> c, e -> d
# (shared upstream) ; hypothesis <- f (free)
G_GEO = {"nodes": [], "edges": [
    {"source": "a", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
    {"source": "b", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
    {"source": "b", "target": "a", "etype": "strict"},          # b => a: chain
    {"source": "c", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
    {"source": "d", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
    {"source": "e", "target": "c", "etype": "defeas", "lr": 2.0},
    {"source": "e", "target": "d", "etype": "defeas", "lr": 2.0},  # shared upstream
    {"source": "f", "target": "hypothesis", "etype": "defeas", "lr": 3.0}]}


def test_licensed_pairs_chain_and_shared_upstream():
    lic = qc.licensed_coparent_pairs(G_GEO)["hypothesis"]
    assert frozenset(("a", "b")) in lic          # chain (via a strict edge)
    assert frozenset(("c", "d")) in lic          # shared upstream e
    assert frozenset(("a", "f")) not in lic      # genuinely parallel
    assert frozenset(("a", "c")) not in lic


def test_fully_licensed_set_leaves_the_gate():
    g = {"nodes": [], "edges": [
        {"source": "a", "target": "t", "etype": "defeas", "lr": 3.0},
        {"source": "b", "target": "t", "etype": "defeas", "lr": 3.0},
        {"source": "b", "target": "a", "etype": "defeas", "lr": 2.0}]}
    assert qc.multi_parent_targets(g) == {"t": ["a", "b"]}
    assert qc.coparent_sets(g) == {}              # nothing unlicensed to judge
    assert "hypothesis" in qc.coparent_sets(G_GEO)      # mixed set stays


def test_vote_naming_only_licensed_pair_counts_independent():
    ex = {frozenset(("node-1", "node-2"))}
    c, calls = _judge([(False, ["node-1", "node-2"])] * 3)
    f = qc.check_coparents(c, "t", "target prop", SOURCES, votes=3,
                          exempt_pairs=ex)
    assert f is None
    assert "node-1 & node-2" in calls[0]         # the judge was told
    # an unlicensed pair among the named ids still fails, and the offending
    # list is trimmed to the ids taking part in unlicensed pairs
    c, _ = _judge([(False, ["node-1", "node-2", "node-3"])] * 3)
    f = qc.check_coparents(c, "t", "target prop", SOURCES, votes=3,
                          exempt_pairs=ex)
    assert f is not None and set(f["offending"]) == {"node-1", "node-2", "node-3"}
    c, _ = _judge([(False, ["node-1", "node-3"])] * 3)
    f = qc.check_coparents(c, "t", "target prop", SOURCES, votes=3,
                          exempt_pairs=ex)
    assert f is not None and sorted(f["offending"]) == ["node-1", "node-3"]


def test_run_coparent_gate_passes_exemptions():
    gl = {n: f"claim {n} holds" for n in ("hypothesis", "a", "b", "c", "d", "e", "f")}
    # every vote names the chain pair a,b -> must NOT register as a failure
    c, calls = _judge([(False, ["a", "b"])] * 10)
    ks, fails = qc.run_coparent_gate(c, G_GEO, gl, workers=2)
    assert ks == ["hypothesis"] and fails == []
    assert "a & b" in calls[0] and "c & d" in calls[0]
