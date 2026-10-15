"""Co-parent gate: judged once, a flag confirmed by a second judgment
(2026-10-16; best-of-3 majority before), misapplied-verdict coercion (a
dependent vote that cannot name two co-parent ids counts as independent),
the agreed offending set, and the conjunction-member exemption. Offline."""
from nl_wrapper import qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import IndependenceVerdict

SOURCES = {"node-1": "prop one", "node-2": "prop two", "node-3": "prop three"}


def _judge(script):
    """A client whose qc_coparents judgments consume `script` entries
    ((independent, offending)) in order."""
    calls = []

    def stub(kind, schema, system, user):
        assert kind == "qc_coparents"
        idx = len(calls)
        calls.append(user)
        ind, off = script[idx]
        return IndependenceVerdict(independent=ind, offending=off,
                                   note="shared thing")
    return LLMClient(mock=stub), calls


def _check(script, **kw):
    c, calls = _judge(script)
    return qc.check_coparents(c, "t", "target prop", SOURCES, **kw), calls


def test_a_pass_costs_one_judgment():
    f, calls = _check([(True, [])])
    assert f is None and len(calls) == 1


def test_a_flag_is_confirmed_by_a_second_judgment():
    f, calls = _check([(False, ["node-1", "node-2"])] * 2)
    assert len(calls) == 2 and f["confirmed"] and not f.get("advisory")
    assert f["offending"] == ["node-1", "node-2"]
    assert f["votes"] == {"dependent": 2, "independent": 0}


def test_an_unconfirmed_flag_is_advisory():
    """The audit's core finding: one flipped vote must not trigger a
    repair."""
    f, calls = _check([(False, ["node-1", "node-2"]), (True, []), (True, [])])
    assert len(calls) == 3 and f["advisory"] is True     # a split: a third decides
    assert "NOT confirmed" in f["note"]
    assert f["votes"] == {"dependent": 1, "independent": 2}
    f, calls = _check([(False, ["node-1", "node-2"]), (True, []),
                       (False, ["node-2", "node-1"])])
    assert len(calls) == 3 and f["confirmed"] and f["offending"] == ["node-1", "node-2"]


def test_disagreeing_pairs_report_every_named_suspect():
    f, _ = _check([(False, ["node-1", "node-2"]), (False, ["node-1", "node-3"])])
    assert f["confirmed"] and f["offending"] == ["node-1", "node-2", "node-3"]


def test_misapplied_dependent_vote_counts_as_independent():
    # flags the target itself / a single node — the Sonnet-5 audit error
    f, calls = _check([(False, ["t"])])
    assert f is None and len(calls) == 1


def test_rubric_carries_v2_guards():
    s = qc.COPARENT_GATE_SYSTEM
    assert "TWO cause-claim ids" in s
    assert "the outcome is never a valid entry" in s
    assert "DERIVED QUANTITIES" in s


def test_conjunction_members_exempt_from_coparent_sets():
    g = {"nodes": [], "edges": [
            {"source": "z", "target": "t", "lr": 3.0},
            {"source": "a", "target": "hypothesis", "lr": 2.0},
            {"source": "b", "target": "hypothesis", "lr": 4.0}],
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
            {"source": "z", "target": "t", "lr": 3.0},
            {"source": "a", "target": "hypothesis", "lr": 2.0},
            {"source": "b", "target": "hypothesis", "lr": 4.0}],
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
    {"source": "a", "target": "hypothesis", "lr": 3.0},
    {"source": "b", "target": "hypothesis", "lr": 3.0},
    {"source": "b", "target": "a"},          # b => a: chain
    {"source": "c", "target": "hypothesis", "lr": 3.0},
    {"source": "d", "target": "hypothesis", "lr": 3.0},
    {"source": "e", "target": "c", "lr": 2.0},
    {"source": "e", "target": "d", "lr": 2.0},  # shared upstream
    {"source": "f", "target": "hypothesis", "lr": 3.0}]}


def test_licensed_pairs_chain_and_shared_upstream():
    lic = qc.licensed_coparent_pairs(G_GEO)["hypothesis"]
    assert frozenset(("a", "b")) in lic          # chain (via a strict edge)
    assert frozenset(("c", "d")) in lic          # shared upstream e
    assert frozenset(("a", "f")) not in lic      # genuinely parallel
    assert frozenset(("a", "c")) not in lic


def test_fully_licensed_set_leaves_the_gate():
    g = {"nodes": [], "edges": [
        {"source": "a", "target": "t", "lr": 3.0},
        {"source": "b", "target": "t", "lr": 3.0},
        {"source": "b", "target": "a", "lr": 2.0}]}
    assert qc.multi_parent_targets(g) == {"t": ["a", "b"]}
    assert qc.coparent_sets(g) == {}              # nothing unlicensed to judge
    assert "hypothesis" in qc.coparent_sets(G_GEO)      # mixed set stays


def test_vote_naming_only_licensed_pair_counts_independent():
    ex = {frozenset(("node-1", "node-2"))}
    c, calls = _judge([(False, ["node-1", "node-2"])] * 2)
    f = qc.check_coparents(c, "t", "target prop", SOURCES, exempt_pairs=ex)
    assert f is None
    assert "node-1 & node-2" in calls[0]         # the judge was told
    # an unlicensed pair among the named ids still fails, and the offending
    # list is trimmed to the ids taking part in unlicensed pairs
    c, _ = _judge([(False, ["node-1", "node-2", "node-3"])] * 2)
    f = qc.check_coparents(c, "t", "target prop", SOURCES, exempt_pairs=ex)
    assert f is not None and set(f["offending"]) == {"node-1", "node-2", "node-3"}
    c, _ = _judge([(False, ["node-1", "node-3"])] * 2)
    f = qc.check_coparents(c, "t", "target prop", SOURCES, exempt_pairs=ex)
    assert f is not None and sorted(f["offending"]) == ["node-1", "node-3"]


def test_run_coparent_gate_passes_exemptions():
    gl = {n: f"claim {n} holds" for n in ("hypothesis", "a", "b", "c", "d", "e", "f")}
    # every vote names the chain pair a,b -> must NOT register as a failure
    c, calls = _judge([(False, ["a", "b"])] * 10)
    ks, fails = qc.run_coparent_gate(c, G_GEO, gl, workers=2)
    assert ks == ["hypothesis"] and fails == []
    assert "a & b" in calls[0] and "c & d" in calls[0]
