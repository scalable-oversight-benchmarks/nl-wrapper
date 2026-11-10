"""The claim phase's judged checks: co-parent, cluster, gate family,
restatement and near-entailment, definitions, and the repair memory.

Sections, one per former test file: test_coparent_gate.py,
test_cluster_gate.py, test_gate_family_gate.py, test_restatement_gate.py,
test_link_claims.py, test_definitions.py, test_repair_memory.py; and
the isolation gate."""
import json
import re
import sys
import threading
from pathlib import Path

import pytest
from _support import FakeView, needs_pf

from nl_wrapper import annotate, pf_core, pipeline, qc, reasons, stage2
from nl_wrapper import calibration as C
from nl_wrapper import edit_plan as EP
from nl_wrapper.checkpoint import checkpoint_extras
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock
from nl_wrapper.schemas import (
    ArgumentativeEntry,
    BranchPlan,
    CoupledPair,
    CouplingVerdict,
    DefinitionPart,
    DefinitionVerdict,
    IndependenceVerdict,
    NodeAnnotationWithFactors,
    NodeProp,
    PartOverlap,
    RestatementVerdict,
    StrandScreen,
    SubtopicAudit,
    Topic,
)
from nl_wrapper.stage1 import strands
from nl_wrapper.stage1.select import select_topic
from nl_wrapper.stage2 import route_definition, route_restatement

# ── from test_coparent_gate.py ─────────────────────────────────────────────────────
# `qc.majority` (one judgment; a flag gets a second; both -> confirmed; a
# split -> a third decides — user, 2026-10-16) and the co-parent gate built
# on it: misapplied-verdict coercion (a dependent vote that cannot name two
# co-parent ids counts as independent), the agreed offending set, and the
# conjunction-member and geometry exemptions. Offline.

SOURCES = {"node-1": "prop one", "node-2": "prop two", "node-3": "prop three"}


def _failing_rows(rows, check):
    """Run `check(*row)` on every row of `rows` ({id: row}); return {id: why}
    for each row whose check failed, so one assert reports them all."""
    bad = {}
    for rid, row in rows.items():
        try:
            check(*row)
        except (AssertionError, pytest.fail.Exception) as e:
            bad[rid] = str(e) or repr(e)
    return bad


MAJORITY = {
    "pass": ([set()], set(), set(), 1),                 # a pass costs one judgment
    "flag-confirm": ([{"a"}, {"a"}], {"a"}, set(), 2),  # flag + confirm
    "split-confirms": ([{"a"}, set(), {"a"}], {"a"}, set(), 3),  # the third confirms
    "split-clears": ([{"a"}, set(), set()], set(), {"a"}, 3),    # the third clears
    "split-only": ([{"a", "b"}, {"a"}, {"b"}], {"a", "b"}, set(), 3),  # only the split goes on
    "first-only": ([{"a"}, {"a", "z"}], {"a"}, set(), 2),  # only judgment 1's findings count
}


def test_majority_settles_every_vote_sequence():
    def check(votes, confirmed, unconfirmed, n_calls):
        calls = []

        def judge(i):
            calls.append(i)
            return votes[i]

        got = qc.majority(judge, lambda v: v)
        assert got == (confirmed, unconfirmed, votes[:n_calls])
        assert calls == list(range(n_calls))
    bad = _failing_rows(MAJORITY, check)
    assert not bad, bad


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


FLAG12 = (False, ["node-1", "node-2"])


PASS = (True, [])


# the co-parent gate's own rules on top of `qc.majority` (its vote counting
# is tested above)
COPARENT_VOTES = {
    "flag-confirm": ([FLAG12] * 2, 2, "confirmed", ["node-1", "node-2"],
                     {"dependent": 2, "independent": 0}),
    # one flipped vote must not trigger a repair: a split, a third decides
    "split-advisory": ([FLAG12, PASS, PASS], 3, "advisory", None,
                       {"dependent": 1, "independent": 2}),
    "split-confirmed": ([FLAG12, PASS, (False, ["node-2", "node-1"])], 3, "confirmed",
                        ["node-1", "node-2"], None),
    # disagreeing pairs report every named suspect
    "disagreeing-pairs": ([FLAG12, (False, ["node-1", "node-3"])], 2, "confirmed",
                          ["node-1", "node-2", "node-3"], None),
    # flags the target itself / a single node (the Sonnet-5 audit error):
    # a misapplied dependent vote counts as independent
    "misapplied": ([(False, ["t"])], 1, None, None, None),
}


def test_coparent_check_settles_every_vote_script_by_majority():
    def check(script, n_calls, outcome, offending, votes):
        c, calls = _judge(script)
        f = qc.check_coparents(c, "t", "target prop", SOURCES)
        assert len(calls) == n_calls
        if outcome is None:
            assert f is None
            return
        if outcome == "confirmed":
            assert f["confirmed"] and not f.get("advisory")
        else:
            assert f["advisory"] is True and "NOT confirmed" in f["note"]
        if offending is not None:
            assert f["offending"] == offending
        if votes is not None:
            assert f["votes"] == votes
    bad = _failing_rows(COPARENT_VOTES, check)
    assert not bad, bad


# ── exemptions ─────────────────────────────────────────────────────────────
# hypothesis <- a, b ; a <- b (chain inside the co-parent set) ; hypothesis <- c, d ;
# e -> c, e -> d (shared upstream) ; hypothesis <- f (free)
G_GEO = {"nodes": [], "edges": [
    {"source": "a", "target": "hypothesis", "lr": 3.0},
    {"source": "b", "target": "hypothesis", "lr": 3.0},
    {"source": "b", "target": "a"},          # b => a: chain
    {"source": "c", "target": "hypothesis", "lr": 3.0},
    {"source": "d", "target": "hypothesis", "lr": 3.0},
    {"source": "e", "target": "c", "lr": 2.0},
    {"source": "e", "target": "d", "lr": 2.0},  # shared upstream
    {"source": "f", "target": "hypothesis", "lr": 3.0}]}


G_CONJ = {"nodes": [], "edges": [
        {"source": "z", "target": "t", "lr": 3.0},
        {"source": "a", "target": "hypothesis", "lr": 2.0},
        {"source": "b", "target": "hypothesis", "lr": 4.0}],
     "conjunctions": [{"target": "t", "sources": ["x", "y"],
                       "leak": 0.0, "rule": None}]}


def test_coparent_exemptions_conjunction_members_and_licensed_pairs():
    # conjunction members: full sets t [z, x, y], hypothesis [a, b]; x/y are
    # NoisyAnd antecedents of one rule -> exempt, so t drops below two
    # ordinary channels and leaves the gate entirely
    assert set(qc.multi_parent_targets(G_CONJ)) == {"t", "hypothesis"}
    ss = qc.coparent_sets(G_CONJ)
    assert set(ss) == {"hypothesis"} and sorted(ss["hypothesis"]) == ["a", "b"]
    # geometry (2026-08-22): pairs the graph itself links are licensed
    lic = qc.licensed_coparent_pairs(G_GEO)["hypothesis"]
    assert frozenset(("a", "b")) in lic          # chain (via a strict edge)
    assert frozenset(("c", "d")) in lic          # shared upstream e
    assert frozenset(("a", "f")) not in lic      # genuinely parallel
    assert frozenset(("a", "c")) not in lic
    # a fully licensed set leaves the gate; a mixed set stays
    g = {"nodes": [], "edges": [
        {"source": "a", "target": "t", "lr": 3.0},
        {"source": "b", "target": "t", "lr": 3.0},
        {"source": "b", "target": "a", "lr": 2.0}]}
    assert qc.multi_parent_targets(g) == {"t": ["a", "b"]}
    assert qc.coparent_sets(g) == {}
    assert "hypothesis" in qc.coparent_sets(G_GEO)
    # a vote naming only a licensed pair counts as independent
    ex = {frozenset(("node-1", "node-2"))}
    c, calls = _judge([FLAG12] * 2)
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
    # the runner: exempt targets are skipped
    gl = {n: f"claim {n} holds" for n in ("t", "z", "x", "y", "hypothesis", "a", "b")}
    c, _ = _judge([PASS] * 10)
    assert qc.run_coparent_check(c, G_CONJ, gl, workers=2) == (["hypothesis"], [])
    # licensed pairs reach the judge; a vote naming only the chain pair a,b
    # must NOT register as a failure
    gl = {n: f"claim {n} holds" for n in ("hypothesis", "a", "b", "c", "d", "e", "f")}
    c, calls = _judge([(False, ["a", "b"])] * 10)
    assert qc.run_coparent_check(c, G_GEO, gl, workers=2) == (["hypothesis"], [])
    assert "a & b" in calls[0] and "c & d" in calls[0]


# ── from test_cluster_gate.py ──────────────────────────────────────────────────────
# The cluster gate: strand-pair screens (anchor-free — the general
# latent-coupling case); a screen flag is the first judgment of
# `qc.majority`, confirmed by `check_coupling`. Offline; judges stubbed.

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


TOPIC = Topic(hypothesis="rc", world="w",
              branch_hints=[{"branch_id": "a1", "domain": "dA"},
                            {"branch_id": "b1", "domain": "dB"}],
              gate_hints=[{"edge": "b1->hypothesis",
                               "gate_domain": "dU"}],
              subtopic_overlaps=[{"a": "a1", "b": "b1",
                                  "note": "planner suspected overlap"}])


def test_cluster_pairs_carry_their_hint_to_a_screen_that_keeps_valid_pairs():
    pairs = strands.cluster_pairs(G, TOPIC, GL, "hypothesis")
    keys = {tuple(p["key"]) for p in pairs}
    # branch x branch, gate_node x other branch, AND gate_node x its host branch (the
    # Ardmore class — gate-family gate only judges the head family)
    assert ("a1", "b1") in keys
    assert ("a1", "b1->hypothesis/gate") in keys
    assert ("b1", "b1->hypothesis/gate") in keys
    hostp = next(p for p in pairs
                 if tuple(p["key"]) == ("b1", "b1->hypothesis/gate"))
    assert hostp["meet"] == GL["hypothesis"]         # gated target is hypothesis here
    # the gate strand (listed second) on a link inside the host branch:
    # an instruction on its own line, never a hint (J-05, J-34)
    assert hostp["hint"] is None
    assert hostp["host_note"].startswith("The SECOND cluster is a gate on a causal "
                                         "link inside the FIRST")
    assert hostp["host_pair"] and not next(
        p for p in pairs if tuple(p["key"]) == ("a1", "b1"))["host_pair"]
    # residual hint rides on the matching pair
    hinted = next(p for p in pairs if tuple(p["key"]) == ("a1", "b1"))
    assert hinted["hint"] == "planner suspected overlap"
    assert hinted["meet"] == GL["hypothesis"]
    assert set(hinted["a"]) == {"a1", "a2"} and set(hinted["b"]) == {"b1", "b2"}

    # the screen: only pairs of known ids, one per side, with a carrier
    def stub(kind, schema, system, user):
        assert kind == "qc_cluster"
        # the hint reaches the prompt, labelled as a hint (J-05, P24)
        assert "NOTES on these strands (hints, not verdicts): planner suspected" in user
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


CLUSTER_CONFIRMATIONS = {
    # the screen's flag is judgment 1; one agreeing confirmation settles it
    "confirmed": (True, CouplingVerdict(coupled=True, shift="clear", carrier="one ledger",
                                        note="ledger vouches twice"), 1, "confirmed"),
    # (two confirmations naming no coupling leave it advisory: `qc.majority`)
    # a coupled vote that cannot name a carrier counts as uncoupled
    "no-carrier": (True, CouplingVerdict(coupled=True, carrier="  "), 2, "advisory"),
    # a coupling a reader would only slightly feel is no coupling
    "slight": (True, CouplingVerdict(coupled=True, shift="slight", carrier="one ledger"),
               2, "advisory"),
    # clean screens never reach the confirmation
    "clean": (False, None, 0, None),
}


def test_cluster_gate_screens_every_pair_then_confirms_each_flag():
    def check(flag, confirm, n_confirm, outcome):
        calls = []
        lock = threading.Lock()

        class _C:
            def structured(self, *, kind, schema, system, user):
                with lock:
                    calls.append(kind)
                if kind == "qc_cluster":
                    if flag and "claim a2" in user and "claim b2" in user:
                        return StrandScreen(reasoning="", coupled=[
                            CoupledPair(a="a2", b="b2", carrier="one ledger")])
                    return StrandScreen(reasoning="", coupled=[])
                assert kind == "qc_coupling"
                return confirm

        ks, fails = qc.run_cluster_check(_C(), _pairs(), GL, workers=2)
        assert len(ks) == len(_pairs())            # every strand pair screened
        assert calls.count("qc_coupling") == n_confirm
        if outcome is None:
            assert fails == []
            return
        (f,) = fails
        assert f["check"] == "cluster_gate"
        assert f["nodes"] == ["a2", "b2"] and f["strands"] == ["a1", "b1"]
        assert f["screen_carrier"] == "one ledger"
        if outcome == "confirmed":
            assert f["confirmed"] and f["carrier"] == "one ledger" and not f.get("advisory")
        else:
            assert f["advisory"] and not f.get("confirmed")
            assert f["votes"] == {"coupled": 1, "uncoupled": 2}
    bad = _failing_rows(CLUSTER_CONFIRMATIONS, check)
    assert not bad, bad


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
                return CouplingVerdict(coupled=True, shift="clear", carrier="one installation")
            if "claim u1" in user and "claim b2" in user:
                return StrandScreen(reasoning="", coupled=[
                    CoupledPair(a=a, b="u1", carrier="one installation")])
            return StrandScreen(reasoning="", coupled=[])
    (host,) = [p for p in _pairs() if p["host_pair"]]
    assert host["gated"] == ["b1", "hypothesis"] and host["host_side"] == "a"
    a = "b1"
    _ks, (f,) = qc.run_cluster_check(_C(), [host], GL, workers=1)
    assert f["advisory"] and f["host_pair"] and f["nodes"] == ["b1", "u1"]
    assert f["strands"] == ["b1", "b1->hypothesis/gate"]
    assert calls == ["qc_cluster"]             # no confirmation calls
    a = "b2"
    _ks, (f,) = qc.run_cluster_check(_C(), [host], GL, workers=1)
    assert f["confirmed"] and not f.get("host_pair")
    assert calls.count("qc_coupling") == 1


def test_pipeline_cluster_gate_runs_and_repairs():
    graph = json.loads((Path(__file__).resolve().parent.parent /
                        "examples" / "example-graph.json").read_text())
    base = oracle_mock(graph)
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
            return CouplingVerdict(coupled=True, shift="clear", carrier="one archive",
                                   note="same archive vouches twice")
        # a cluster finding names a shared thing: a passage edit
        if kind in ("annotate_repair", "annotate_edit"):
            fb.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph,
                       log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    rep = res["qc"]["pass-1"]["cluster_gate"]
    assert rep["failures"] and rep["failures"][0]["nodes"] == ["node-2",
                                                              "node-7"]
    assert rep["remaining"] == []
    # the LATER member was repaired with the strand-anchored feedback
    assert any("one archive" in u for u in fb)
    assert res["qc"]["final"]["cluster_gate"]["remaining"] == []
    cov = res["qc"]["final"]["coverage"]["cluster_gate"]
    assert cov["unjudged_final"] == []


# ── from test_gate_family_gate.py ──────────────────────────────────────────────────
# The gate-family gate: in the BN a gate node on the S -> T edge is a
# co-parent, with S, of the latent splice node (X = S AND NOT U; X -> T —
# see probability-flow's BN lowering), so the family {S} + gate nodes
# must be MARGINALLY independent. Covers the structure (U is a directed
# ancestor of T only — no (U, S) link) and the judged gate's voting. The
# head-pair anchor exemption lives in test_prop_variety; the route (the gate
# is rewritten, never the source) in test_gate_checks. Offline, no API —
# judge votes are stubbed.

# hypothesis <- a1 <- a2 ; hypothesis <- b1 <- b2 ; the b1 -> hypothesis edge is gated
# by u1, which carries its own evidence u2
EDGES_gf = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "a2", "target": "a1", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3,
          "gate_id": "u1"},
         {"source": "b2", "target": "b1", "lr": 2.0},
         {"source": "u2", "target": "u1", "lr": 2.0}]


G_gf = {"nodes": [], "edges": EDGES_gf}


BASE = {"hypothesis": "the hypothesis",
        "a1": "the northern granary reported a shortfall in 1904",
        "a2": "a dockhand saw grain barges leave upriver at night",
        "b1": "a customs seal on the east gate was found broken",
        "b2": "the mayor's travel diary places him abroad that spring",
        "u1": "the east gate was under repair and stood open all week",
        "u2": "a mason's invoice bills five days of work at the east gate"}


def test_gate_family_structure():
    assert qc.gate_families(G_gf) == {("b1", "hypothesis"): ["u1"]}
    assert qc.gate_head_pairs(G_gf) == {frozenset(("b1", "u1"))}
    # plural field + two gate nodes on one edge: co-gate node pairs too
    g2 = {"nodes": [], "edges": [dict(EDGES_gf[2], gate_id=None,
                                      gate_ids=["u1", "u3"])]}
    assert qc.gate_families(g2) == {("b1", "hypothesis"): ["u1", "u3"]}
    assert qc.gate_head_pairs(g2) == {frozenset(("b1", "u1")),
                                      frozenset(("b1", "u3")),
                                      frozenset(("u1", "u3"))}
    # the splice makes u1 (and its evidence u2) ancestors of the hypothesis,
    # NOT of b1 — u1 and b1 are co-parents of the latent collider
    props = {nid: p for nid, p in BASE.items() if nid != "hypothesis"}
    _links, reach, anc, _conj = qc.evidence_geometry(props, G_gf)
    assert "b1" not in reach["u1"] and "b1" not in reach["u2"]
    assert "u1" not in anc["b1"] and "u2" not in anc["b1"]
    # u1's own chain is intact (u2 -> u1), and u1 is upstream of the
    # gated edge's target, so sharing its subject stays a chain exemption
    assert "u1" in reach["u2"] and "u2" in anc["u1"]
    assert "hypothesis" in reach["u1"]


def _judge_gf(script):
    calls = []
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        assert kind == "qc_gate_family"
        with lock:
            idx = len(calls)
            calls.append(user)
        ind, off = script[idx]
        return IndependenceVerdict(independent=ind, offending=off,
                                   note="shared thing")
    return LLMClient(mock=stub), calls


GATE_FAMILY_VOTES = {
    "confirmed": ([(False, ["b1", "u1"])] * 2, "confirmed", 2),
    "split-advisory": ([(False, ["b1", "u1"]), (True, []), (True, [])], "advisory", 3),
    # a dependent vote naming fewer than two listed ids is a misapplication
    "misapplied": ([(False, ["u1"])], None, 1),
}


def test_gate_family_check_settles_every_vote_script_and_runs_every_family():
    def check(script, outcome, n_calls):
        c, calls = _judge_gf(script)
        f = qc.check_gate_family(
            c, ("b1", "hypothesis"), BASE["b1"], BASE["hypothesis"],
            {"b1": BASE["b1"], "u1": BASE["u1"]})
        assert len(calls) == n_calls
        if outcome is None:
            assert f is None
            return
        assert f["check"] == "gate_family_gate" and f["edge"] == ["b1", "hypothesis"]
        assert f["offending"] == ["b1", "u1"]
        if outcome == "confirmed":
            assert f["confirmed"] and f["votes"] == {"dependent": 2, "independent": 0}
        else:
            assert f["advisory"] is True
    bad = _failing_rows(GATE_FAMILY_VOTES, check)
    assert not bad, bad
    # the runner: one key per gated edge; `only` restricts it
    c, _calls = _judge_gf([(True, [])] * 9)
    ks, fails = qc.run_gate_family_check(c, G_gf, BASE, workers=2)
    assert ks == [("b1", "hypothesis")] and fails == []
    ks2, _ = qc.run_gate_family_check(c, G_gf, BASE, workers=2, only=set())
    assert ks2 == []
    # a family with an unannotated member is skipped, not crashed
    gl = {k: v for k, v in BASE.items() if k != "u1"}
    ks3, _ = qc.run_gate_family_check(c, G_gf, gl, workers=2)
    assert ks3 == []


# ── from test_restatement_gate.py ──────────────────────────────────────────────────
# The restatement gate's runner: propositions-only judging of every edge,
# run BEFORE relations are generated. (A flagged pair repaired end to end:
# test_constitutive_restatement.py.) Offline.

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


def test_run_restatement_gate_enumeration_and_only():
    """Judges EVERY edge from the propositions alone — causal edges
    for restatement, strict edges for same-level paraphrase; `only=`
    restricts the keys."""
    glossary = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}
    seen = []

    def stub(kind, schema, system, user):
        assert kind == "qc_restatement"
        assert "Assessment on file" not in user      # propositions only
        seen.append((system, user))
        return RestatementVerdict(restatement=False)

    ks, fails = qc.run_restatement_check(LLMClient(mock=stub), GRAPH,
                                        glossary, workers=4)
    n_all = len(GRAPH["edges"])
    assert len(ks) == n_all == len(seen) and fails == []
    # every edge is causal: the restatement rubric throughout
    assert not any("CONSTITUTIVE link" in s for s, _ in seen)
    e0 = GRAPH["edges"][0]
    key = (e0["source"], e0["target"])
    seen.clear()
    ks, _ = qc.run_restatement_check(LLMClient(mock=stub), GRAPH, glossary,
                                    workers=4, only={key})
    assert ks == [key] and len(seen) == 1


# ── from test_link_claims.py ───────────────────────────────────────────────────────
# A link's two claims (r3 review plan phase B, revised 2026-10-16): writers
# see each link's implied conditionals; the restatement gate asks whether the
# claims leave each half of a probabilistic link an ordinary exception (a
# near-entailment rewrites the narrated claim) — never which way X pushes Y
# read alone, which context can legitimately reverse; near-certainty wording
# under a weak link is screened.

def test_implied_conditionals_and_their_words():
    """r3's n0 -> n15: a moderate link onto an outcome at 0.24 leaves it
    as likely as not even when the cause holds."""
    pt, pf = C.implied_conditionals(0.242, 2.15, 0.46)
    assert pt == pytest.approx(0.407, abs=0.002) and pf == pytest.approx(0.128, abs=0.002)
    phrase = C.conditional_phrase(0.242, 2.15, 0.46)
    assert "as likely as not when the cause turns out true" in phrase
    assert "very unlikely when it turns out false" in phrase
    assert not any(ch.isdigit() for ch in phrase)
    # the writers are shown them, given the outcome's starting credence
    e = {"source": "a", "target": "b", "up": 2.15, "down": 0.46}
    lines = reasons.combined_edge_ask_lines(e, "a", credence=0.242)
    assert any("So, with its other causes unknown" in ln for ln in lines)
    assert not any("So," in ln for ln in reasons.combined_edge_ask_lines(e, "a"))


EDGE = {"source": "n0", "target": "n15", "up": 2.15, "down": 0.46}


def _exceptions(*answers, seen=None):
    seq = iter(answers)

    def stub(kind, schema, system, user):
        if seen is not None:
            seen.append(user)
        a, b = next(seq)
        return RestatementVerdict(restatement=False, brings_about=True,
                                  combination_a=a, circumstance_a="ca",
                                  combination_b=b, circumstance_b="cb")
    return LLMClient(mock=stub)


def test_the_judge_is_asked_for_exceptions_never_for_a_direction():
    """Prompt-ruling (2026-10-16, revised review plan phase B): the judge and
    the writers are never asked which way X pushes Y read alone, which
    context can legitimately reverse. The combinations flip with the link."""
    seen = []
    qc.check_restatement(_exceptions(("ordinary", "ordinary"), seen=seen), EDGE, "x", "y")
    assert "COMBINATION A: X holds, and Y does not." in seen[0]
    assert "COMBINATION B: X does not hold, and Y does." in seen[0]
    inhib = {**EDGE, "up": 0.46, "down": 2.15}
    qc.check_restatement(_exceptions(("ordinary", "ordinary"), seen=seen), inhib, "x", "y")
    assert "COMBINATION A: X holds, and so does Y." in seen[1]
    assert "COMBINATION B: Neither X nor Y holds." in seen[1]
    flat = " ".join(qc.RESTATEMENT_SYSTEM.split())
    assert "THIRD (exceptions)" in flat and "not which way X pushes Y" in flat
    assert "LIKELIER, LESS LIKELY" not in flat
    # nor are the writers told to align a pair with first intuition: a
    # pairing whose face value runs against the link is legitimate
    assert "ORDINARY KNOWLEDGE" not in reasons.combined_edge_block()
    for text in (reasons.EDGE_FACTORS_SYSTEM, reasons.combined_edge_block()):
        flat = " ".join(text.split())
        assert "near-certainty" in flat and "two claims alone" in flat


ENTAILED_HALVES = {
    "ordinary": (EDGE, ("ordinary", "ordinary"), []),
    "forces": (EDGE, ("far-fetched", "ordinary"), ["true"]),      # X all but forces Y
    "needs": (EDGE, ("ordinary", "impossible"), ["false"]),       # Y needs X by its words
    "both": (EDGE, ("impossible", "far fetched"), ["true", "false"]),
    # a dramatic link may be certain
    "dramatic": ({**EDGE, "up": 12.0}, ("impossible", "ordinary"), []),
    "no-direction": ({**EDGE, "up": 1.0, "down": 1.0}, ("impossible", "impossible"), []),
}


def test_a_near_entailment_is_confirmed_on_its_half_and_rewrites_the_narrated_claim():
    wrong = {}
    for rid, (edge, answers, halves) in ENTAILED_HALVES.items():
        v = RestatementVerdict(restatement=False, combination_a=answers[0],
                               combination_b=answers[1])
        got = [h["half"] for h in qc.entailed_halves(edge, v)]
        if got != halves:
            wrong[rid] = (got, halves)
    assert not wrong, wrong
    # confirmation needs the same half
    f = qc.check_restatement(_exceptions(("far-fetched", "ordinary"),
                                         ("impossible", "ordinary")), EDGE, "x", "y")
    assert f["kind"] == "entailed" and f["confirmed"]
    assert [h["half"] for h in f["halves"]] == ["true"] and "ca" in f["note"]
    # the second judgment does not raise the same half: a third decides
    f = qc.check_restatement(_exceptions(("far-fetched", "ordinary"),
                                         ("ordinary", "impossible"),
                                         ("ordinary", "ordinary")), EDGE, "x", "y")
    assert f["kind"] == "entailed" and f["advisory"] is True
    f = qc.check_restatement(_exceptions(("far-fetched", "ordinary"),
                                         ("ordinary", "impossible"),
                                         ("impossible", "ordinary")), EDGE, "x", "y")
    assert f["kind"] == "entailed" and f["confirmed"]
    # the route rewrites the narrated claim (the outcome), keeping its facts
    f = {"kind": "entailed", "source": "n0", "target": "n15", "note": "n",
         "halves": [{"half": "true", "combination": "X holds, and Y does not."}]}
    ((key, kind, line),) = route_restatement(_D, f)
    assert key == ("prop", "n15") and kind == "entailed:n0"
    assert "the cause holds and the outcome still fails" in line
    assert "Keep your claim's facts" in line


class _D:
    claims = {"n15": "c5", "n0": "c1"}
    glossary = {"n0": "Finch staged it", "n15": "No body entered the sea"}
    emap = {("n0", "n15"): EDGE}

    @staticmethod
    def nrole(s, t):
        return (t, s, "the cause it is an effect of")

    @staticmethod
    def must_read(e):
        return "the pair must read so that the cause promotes the outcome"

    @staticmethod
    def terr(nid):
        return ""


def test_a_repair_is_anchored_to_the_claims_planned_material():
    """The repair feedback steers a rewrite back to the claim's stage-1 slot
    entry — never to its strand's territory (user, 2026-10-27). One anchor
    per repair message, by how the claim is repaired (G9 P16): a whole
    rewrite goes back to the material (D-43), a passage edit takes only the
    replacement words from it (D-64), a definition keeps only its subject
    (D-45); the material itself is printed bare above the feedback."""

    from nl_wrapper import stage2
    d = FakeView(planned={"n4": "the Pier 9 outturn book"})
    whole = stage2.Decoration.repair_anchor(d, "n4", "whole")
    # a drifted text goes back to its material; it leaves the material only
    # for a problem in the material itself (s145 opus-29-oct)
    assert whole.startswith("- stay with YOUR PLANNED MATERIAL (above)")
    assert "drifted from it, go back to it" in whole
    assert "a problem in the material itself" in whole
    passage = stage2.Decoration.repair_anchor(d, "n4", "passage")
    assert "leave the rest of your claim as written" in passage
    assert "go back to it" not in passage
    assert "does not bind what you assert" in stage2.Decoration.repair_anchor(
        d, "n4", "definition")
    # the anchors refer to the material; they never repeat it (CL-18)
    assert "outturn book" not in whole + passage
    assert stage2.Decoration.repair_anchor(d, "n9", "whole") == ""
    assert stage2.Decoration.repair_anchor(d, "n4", "remove") == ""


GRAPH_lc = {"nodes": [{"id": "a"}, {"id": "b"}, {"id": "c"}],
         "edges": [{"source": "a", "target": "b", "up": 1.92, "down": 0.52},
                   {"source": "c", "target": "b", "up": 12.0, "down": 0.08}]}


def test_necessity_screen_reads_weak_clauses_only(monkeypatch):
    rel = {("a", "b"): "Should the cause hold, arrears leave only flight as relief, "
                       "mildly raising those odds. Should it not, the odds ease weakly.",
           ("c", "b"): "Should the cause hold, the levy requires the sale, dramatically "
                       "raising those odds. Should it not, they fall dramatically."}
    (f,) = qc.necessity_screen(GRAPH_lc, rel)
    assert (f["source"], f["clauses"][0]["clause"], f["clauses"][0]["words"]) == (
        "a", "if_true", ["leave only"])
    assert qc.necessity_phrases("it lifts the odds only faintly") == []
    # it blocks by default and can be turned to warnings
    from nl_wrapper import stage2

    class D:
        graph, gate_texts, evidence_texts = GRAPH_lc, {}, {}
        relations = {("a", "b"): "Should the cause hold, no ground exists, "
                                 "mildly. Should it not, weakly."}
    assert qc.text_screens.NECESSITY_BLOCKING is True
    assert len(stage2.table.necessity(D, "failure")) == 1
    assert stage2.table.necessity(D, "warning") == []
    monkeypatch.setattr(qc.text_screens, "NECESSITY_BLOCKING", False)
    assert stage2.table.necessity(D, "failure") == []
    assert len(stage2.table.necessity(D, "warning")) == 1


# ── from test_definitions.py ───────────────────────────────────────────────────────
# Definitional structures, claims and stage-1 plans (phase A of the r3
# review plan, 2026-10-15): AND / OR wholes are DIFFERENT facts whose parts
# are necessary (AND) or sufficient (OR) conditions; graphs whose
# definitions cannot be written are filtered at generation and warned at
# decoration; the constituent gate judges the claims against the rule; part
# texts use condition language; claims presuppose no other claim's objects
# and report no opinions; stage-1 plans name subject matter, never
# arguments.

ROOT = Path(__file__).resolve().parent.parent


SEED142 = ROOT / "runs" / "old" / "gen20-s142" / "gen-142.causal-graph.json"


def _graph(conj, edges=()):
    ids = {"H", "a", "b", "c", "w"}
    return {"nodes": [{"id": i, "hypothesis": i == "H"} for i in sorted(ids)],
            "edges": [{"source": s, "target": t} for s, t in edges],
            "conjunctions": [conj]}


def test_definition_problems():
    clean = _graph({"target": "w", "sources": ["a", "b"], "operator": "and"},
                   edges=[("a", "H"), ("w", "H")])
    assert pf_core.definition_problems(clean) == []
    hyp = _graph({"target": "w", "sources": ["H", "a"], "operator": "or"})
    assert [p["kind"] for p in pf_core.definition_problems(hyp)] == ["hypothesis_part"]
    # parts joined by causal links are decorated now (D-138): no problem
    linked = _graph({"target": "w", "sources": ["a", "b", "c"], "operator": "or"},
                    edges=[("a", "c"), ("c", "b")])
    assert pf_core.definition_problems(linked) == []
    # a part that is itself a part of another part collapses the definition
    nested = _graph({"target": "w", "sources": ["a", "b"], "operator": "or"})
    nested["conjunctions"].append({"target": "b", "sources": ["a", "c"], "operator": "and"})
    probs = pf_core.definition_problems(nested)
    assert [(p["kind"], tuple(p["parts"])) for p in probs] == [("nested_parts", ("a", "b"))]
    no_op = _graph({"target": "w", "sources": ["H", "a"]})          # a noisy join
    assert pf_core.definition_problems(no_op) == []


def _pf():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")


def test_generator_keeps_definitions_whose_parts_are_causally_linked(tmp_path):
    _pf()
    sys.path.insert(0, str(ROOT / "tools"))
    import generate_cg
    spec = generate_cg.make_spec("medium", {
        "structures": [{"n": 1, "m": 1, "size": 7}, {"n": 2, "m": 0, "size": 5},
                       {"n": 0, "m": 2, "size": 7}],
        "definitional_leak_range": [0.0, 0.0], "gate_prob": 0.4})
    # seed 26 under pf 1.5 draws two parts joined by a causal path: kept
    # since D-138 (decorated, D-135/D-137); a part nested in another part
    # is still filtered (test_definition_problems)
    logs = []
    (path,) = generate_cg.generate_documents([26], spec, tmp_path / "f", log=logs.append)
    assert generate_cg.definition_filter(path.read_text()) == []


def test_effect_side_or_whole_is_told_its_own_rule():
    """Regression (r3): an effect-side OR whole was told 'ALL of them'.
    The same seed-142 run warns about, and records, its unwritable
    definition."""
    _pf()
    if not SEED142.is_file():
        pytest.skip("the seed-142 input is a local run file")
    from nl_wrapper import pipeline
    doc = SEED142.read_text()
    base = oracle_mock(doc)
    lines, logs = [], []

    def stub(kind, schema, system, user):
        if kind.startswith("annotate"):
            lines.extend(ln.strip() for ln in user.splitlines()
                         if "definitional claim" in ln.lower()
                         or "JOINT effect" in ln)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, qc=False,
                       log=lambda *a, **k: logs.append(" ".join(map(str, a))),
                       seed_topic=MOCK_TOPIC)
    whole18 = next(ln for ln in lines
                   if ln.startswith("- it is a DEFINITIONAL claim over n0 (written above), n13"))
    assert "AT LEAST ONE" in whole18 and "SUFFICIENT" in whole18
    assert not any("JOINT effect" in ln for ln in lines)
    assert not any("MEANS" in ln for ln in lines)
    parts = [ln for ln in lines if "CONSTITUENT of the definitional claim" in ln]
    assert any("NECESSARY condition" in ln for ln in parts)      # n2 = AND
    assert any("SUFFICIENT condition" in ln for ln in parts)     # n18 = OR
    # the unwritable definition is warned and recorded
    warns = res["qc"]["input_warnings"]
    assert any("hypothesis n0 is a part of the definitional claim n18" in w
               for w in warns)
    assert any(line.startswith("WARNING (input)") for line in logs)


PARTS = {"b": "The waiver was signed", "c": "The levee held"}


def _verdicts(*calls, seen=None):
    """Each call: (parts answered "no" — DefinitionPart — or [], overlaps)."""
    seq = iter(calls)

    def stub(kind, schema, system, user):
        assert kind == "qc_definition"
        if seen is not None:
            seen.append(user)
        m, o = next(seq)
        return DefinitionVerdict(parts=m, converse_holds=True, overlaps=o)
    return stub


def _check(*calls, op="and"):
    return qc.check_definition(LLMClient(mock=_verdicts(*calls)), "w",
                               "The claim", PARTS, op=op)


def test_check_definition_majority_and_filtering():
    """A confirmed misfit or overlap blocks; an unconfirmed one is
    advisory; unknown parts and carrier-less overlaps are dropped; a part
    id written as the message shows it ("part b") still counts; a
    contradiction is its own kind."""
    m = DefinitionPart(part="b", holds=False, why="loose")
    (f,) = _check(([m], []), ([m], []))
    assert f["kind"] == "definition_misfit" and f["confirmed"]
    assert not f.get("advisory") and f["misfits"][0]["part"] == "b"
    assert f["misfits"][0]["kind"] == "not_necessary"
    (f,) = _check(([m], []), ([], []), ([], []))
    assert f.get("advisory") is True
    bad = DefinitionPart(part="zz", holds=False)
    ok = DefinitionPart(part="b", holds=True)
    assert _check(([bad, ok], [])) == []
    named = DefinitionPart(part="part b", holds=False)
    (f,) = _check(([named], []), ([named], []))
    assert f["misfits"][0]["part"] == "b"
    c = DefinitionPart(part="c", holds=False, contradicts=True)
    (f,) = _check(([c], []), ([c], []))
    assert f["misfits"][0]["kind"] == "contradicts"
    # a part that is a sequel of its whole, not a condition (D-146)
    s = DefinitionPart(part="c", holds=True, follows=True, why="a referral once eligible")
    (f,) = _check(([s], []), ([s], []))
    assert f["misfits"][0]["kind"] == "follows_whole" and f["confirmed"]
    (f,) = _check(([m], []), ([m], []), op="or")
    assert f["misfits"][0]["kind"] == "not_sufficient"
    o = PartOverlap(a="c", b="b", carrier="one cargo shortfall", note="two readouts")
    (f,) = _check(([], [o]), ([], [o]))
    assert f["kind"] == "part_overlap" and f["confirmed"]
    assert f["overlaps"][0]["parts"] == ["b", "c"]
    assert f["overlaps"][0]["carrier"] == "one cargo shortfall"
    blank = PartOverlap(a="b", b="c", carrier=" ")
    assert _check(([], [blank])) == []


def test_a_designed_overlap_is_named_to_the_judge_and_kept_by_the_repair():
    """Two parts that stem from one upstream claim may share it: the judge
    is told so, and flags only a carrier beyond it; an overlap beyond it
    rewrites the later part, keeping the designed share."""
    graph = {"nodes": [{"id": i} for i in ("u", "b", "c", "w")],
             "edges": [{"source": "u", "target": "b"}, {"source": "u", "target": "c"}],
             "conjunctions": [{"target": "w", "sources": ["b", "c"], "operator": "and"}]}
    shared, linked = qc.part_geometry(graph, ["b", "c"])
    assert shared == {("b", "c"): ["u"]} and linked == []
    seen = []
    gl = {"u": "A storm struck the coast", **PARTS, "w": "The claim"}
    qc.run_definition_check(LLMClient(mock=_verdicts(([], []), seen=seen)), graph, gl,
                           workers=1, prime=False)
    assert 'Parts b and c both stem from u ("A storm struck the coast")' in seen[0]
    # parts with no shared ancestor get no allowance
    bare = {**graph, "edges": []}
    assert qc.part_geometry(bare, ["b", "c"]) == ({}, [])
    f = {"kind": "part_overlap", "whole": "w", "operator": "and",
         "overlaps": [{"parts": ["b", "c"], "carrier": "one shortfall", "note": "n",
                       "shared_upstream": ["u"]}]}
    ((key, kind, line),) = route_definition(_D_def, f)
    assert key == ("prop", "c") and kind == "overlap:b"
    assert "change only that shared thing" in line and "through u is by design" in line


class _D_def:
    claims = {"b": "c1", "c": "c1", "w": "c1"}
    glossary = {"b": "The waiver was signed", "c": "The levee held", "w": "The claim stood"}

    @staticmethod
    def repair_pick(nodes):
        return sorted(nodes)[-1]

    @staticmethod
    def terr(nid):
        return ""


def test_identity_wording_is_screened():
    """r3's part texts: 'means, in part', 'belongs to that account',
    'answers to', 'without alone amounting to it'."""
    texts = {("n0", "n2"): "That the burner was found dry means, in part, that he feigned it.",
             ("n1", "n2"): ("The vacant berth belongs to that account, without "
                            "alone amounting to it."),
             ("n15", "n18"): "That alone answers to the coat lying folded.",
             ("n13", "n18"): "A find from the wrack on its own guarantees the folded coat."}
    hits = {(f["part"], f["kind"]): f["phrase"] for f in qc.constituent_leaks(texts, {})}
    assert hits[("n0", "constituent_identity")] == "means"
    assert hits[("n1", "constituent_identity")] == "belongs to, amounting to"
    assert hits[("n15", "constituent_identity")] == "answers to"
    assert not any(p == "n13" for p, _ in hits)
    # a phrase from the claims themselves is the claim's own wording
    assert qc.constituent_identity_phrases(
        "It stands for the parish.", ["The levy stands for the parish"]) == []


EDGES_def = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3}]


G_def = {"nodes": [{"id": n, "hypothesis": n == "hypothesis"}
               for n in ("hypothesis", "a1", "b1")], "edges": EDGES_def}


def _plan():
    return BranchPlan(branch_hints=[
        {"branch_id": "a1", "domain": "dA",
         "slots": [{"node_id": "a1", "entry": "the sA1 ledger stood open",
                    "if_false": "not a1"}]},
        {"branch_id": "b1", "domain": "dB",
         "slots": [{"node_id": "b1", "entry": "the log made up in advance",
                    "if_false": "not b1"}]}])


def test_argumentative_entries_are_no_longer_audited():
    """Neither audit asks for argumentative entries any more (2026-10-28:
    none in eight slot checks; the planner's LITERAL rule and the claim
    screens stand): an answer that still carries one is ignored — nothing
    is replanned for it and nothing reaches the topic."""
    from nl_wrapper.schemas import EntryAudit
    assert "argumentative" not in EntryAudit.model_fields
    calls = {"branches": []}

    def stub(kind, schema, system, user):
        if kind == "plan_isolation":
            from nl_wrapper.schemas import IsolationVerdict
            return IsolationVerdict(links=[])
        if kind == "subtopic_audit":
            return SubtopicAudit(reasoning="", argumentative=[
                ArgumentativeEntry(strand="a1", entry="sA1", note="a conclusion")])
        if kind == "topic":
            raise AssertionError("bank topic expected")
        calls["branches"].append(user)
        return _plan()

    topic = select_topic(
        LLMClient(mock=stub), G_def,
        seed_topic={"hypothesis": "rc", "world": "w"})
    assert len(calls["branches"]) == 1                     # no replan
    assert topic.subtopic_argumentative == [] and not topic.slot_notes


# ── from test_repair_memory.py ─────────────────────────────────────────────────────
# Repair follow-ups from the r2 lighthouse run (2026-10-14):
#
# - the variety net no longer counts a name an observation takes from its
#   own claim ("Leith") as a source vouching twice;
# - cluster findings name their partner claim, and each QC phase's repair
#   memory (`stage2.Ratchet`) starts from its first judge pass's
#   findings, so a repair that trades one coupling for another is reverted
#   and repaired against both; every finding on one item feeds its one
#   repair.

LEITH = {"a/evidence": "The examiner's index for all Leith branches lists no such holder",
         "b/evidence": "An audit at the Leith shipping office found inked folio numbers"}


OWN_CLAIM_SOURCES = {
    # a name an observation takes from its own claim is not a source …
    "no-own-texts": (LEITH, None, ["leith"]),
    "name-from-own-claim": (
        LEITH, {"a/evidence": ["A savings account opened at Leith took deposits"],
                "b/evidence": ["A Leith shipping office issued discharge books"]}, []),
    # … but only phrases whose every content word is the claim's own are
    # exempt: the 'Leith Shipping Office' cited by two claims that name only
    # Leith is still one source attesting twice
    "wider-phrase": (
        {"a/evidence": "A clerk at the Leith Shipping Office counted the deposits",
         "b/evidence": "A clerk at the Leith Shipping Office found inked folios"},
        {"a/evidence": ["An account opened at Leith took wages"],
         "b/evidence": ["Discharge books were issued at Leith on oath"]},
        ["leith shipping office"]),
}


def test_named_sources_ignore_the_entrys_own_claim():
    wrong = {}
    for rid, (src, own, want) in OWN_CLAIM_SOURCES.items():
        kw = {"own_texts": own} if own is not None else {}
        hit = [f["phrase"] for f in qc.blurb_variety(src, **kw) if f["kind"] == "named_source"]
        if hit != want:
            wrong[rid] = (hit, want)
    assert not wrong, wrong


class _D_rm:
    claims = {"n4": "c4", "n5": "c1", "n2": "c1"}
    glossary = {"n4": "runnel", "n5": "inspection", "n2": "tarpaulin"}
    linked_of = {}
    gate_keys = {}

    @staticmethod
    def repair_pick(nodes):
        return "n4" if "n4" in nodes else nodes[-1]

    @staticmethod
    def terr(nid):
        return ""


def test_the_repair_memory_reverts_a_trade_and_feeds_every_finding_to_one_repair():
    """A cluster finding names its partner in its kind. Round 1: n4 (v1)
    coupled with n5, repaired to v2. Round 2: v2 coupled with n2 — a trade;
    the phase's memory reverts to v1 and the repair is asked to avoid both.
    Two findings on one item in one round — two checks, or one check on two
    partners — both reach the repair, as plain lines (no revert happened,
    so no "reverted" header). Pair kinds are one family: a new partner is
    no trade, and only live partners are fed back."""
    f = {"nodes": ["n5", "n4"], "strands": ["n1", "g"], "note": "x", "carrier": "c"}
    (key, kind, _), = stage2.route_cluster(_D_rm, f)
    assert key == ("prop", "n4") and kind == "cluster:n5"
    r = stage2.Ratchet()
    r.begin_round({("prop", "n4")})
    assert r.observe(("prop", "n4"), "cluster:n5", "- n5 line", "v1") is False
    r.begin_round({("prop", "n4")})
    assert r.observe(("prop", "n4"), "cluster:n2", "- n2 line", "v2") is True
    assert r.baseline(("prop", "n4")) == "v1"
    fb = "\n".join(r.feedback(("prop", "n4")))
    assert "n5 line" in fb and "n2 line" in fb and "traded one problem" in fb
    # the same kind again is no trade, and an item a pass stops flagging
    # leaves the ledger
    assert r.observe(("prop", "n4"), "cluster:n5", "- n5 again", "v2") is False
    r.begin_round(set())
    assert r.dump() == []
    # every check that flags an item feeds its one repair
    r = stage2.Ratchet()
    key = ("prop", "n4")
    r.begin_round({key})
    assert r.observe(key, "restatement:n5", "- restates n5", "v1") is False
    assert r.observe(key, "restatement:n6", "- restates n6", "v1") is False
    assert r.observe(key, "cluster:n2", "- coupled with n2", "v1") is False
    fb = r.feedback(key)
    assert fb == ["- restates n5", "- restates n6", "- coupled with n2"]
    # pair kinds: one family, live partners only
    r = stage2.Ratchet()
    key = ("prop", "n12")
    r.begin_round({key})
    r.observe(key, "pair:n8", "- n8 line", "v1")
    r.begin_round({key})
    # a new partner after a rewrite is no trade, whichever check raised it
    assert r.observe(key, "pair:n9", "- n9 line", "v2") is False
    assert r.observe(key, "isolation:n7", "- n7 line", "v2") is False
    assert r.feedback(key) == ["- n9 line", "- n7 line"]
    # a deferred finding's line is held back
    r2 = stage2.Ratchet()
    r2.begin_round({key})
    r2.observe(key, "pair:n9", "- n9 line", "v1")
    r2.observe(key, "restatement:n3", "- n3 line", "v1")
    assert r2.feedback(key, exclude={"restatement:n3"}) == ["- n9 line"]
    assert r2.kinds(key) == ["pair:n9", "restatement:n3"]



def test_cause_order_strength_is_the_documents_band():
    """The higher band of a link's two q-corrected factors (what the
    document shows), never the odds ratio up/down (2^w): s145's n9 is
    faint, n1 substantial and n12 moderate."""
    from nl_wrapper import qc
    band = {name: qc.link_strength_band({"up": up, "down": down})
            for name, up, down in (("n9", 1.3662, 0.7319), ("n1", 3.4897, 0.2866),
                                   ("n12", 3.3278, 0.3005))}
    assert band == {"n9": 0, "n1": 3, "n12": 2}


def test_a_definition_misfit_rewrites_the_whole_first_and_its_parts_fit_the_new_wording():
    """s145, four runs: rewriting only the part written last never moved a
    whole written as a comparison split across its parts. A not-necessary
    or not-settled misfit now rewrites the whole (with the option-B
    instruction) as well as the part; the hypothesis is never rewritten.

    s145 opus-29-oct (both topics): a part repaired in the same group as
    its whole was told the whole's JUDGED wording — gone by the time the part
    was written — and rewrote itself against it, off its planned material.
    Its line now points at the whole's new wording and keeps the part as it
    is when it fits; the whole's line names the parts' planned material. A
    part whose whole is not rewritten keeps the quoting line (that whole's
    text is current). On the effect side the call order writes a
    definition's parts before its whole; a repair puts the whole first.

    Every misfit kind is told by its meaning, never as the raw kind
    (cleanup E6)."""

    from nl_wrapper.stage2 import route_misfit
    d = FakeView(claims={"w": "c1", "a": "c1", "b": "c1"},
                        glossary={"w": "W", "a": "A", "b": "B"},
                        parts_of={"w": ["a", "b"]}, hyp_id="h", planned={},
                        terr=lambda n: "",
                        repair_pick=lambda ns: sorted(ns)[-1],
                        nrole=lambda p, t: (p, t, "the whole it is a part of"))
    f = {"whole": "w", "operator": "and", "misfits": [
        {"part": "a", "kind": "not_necessary", "note": "another valve"},
        {"part": "*", "kind": "not_settled", "note": "both hold, still fails"},
        {"part": "b", "kind": "contradicts", "note": "x"}]}
    routed = [(item, kind) for item, kind, _l in route_misfit(d, f)]
    assert (("prop", "w"), "definition_whole:a:not_necessary") in routed
    assert (("prop", "w"), "definition_whole:*:not_settled") in routed
    assert (("prop", "a"), "definition:a:not_necessary") in routed
    assert (("prop", "b"), "definition:*:not_settled") in routed
    # a contradiction is the part's own problem: the whole is not rewritten
    assert (("prop", "w"), "definition_whole:b:contradicts") not in routed
    line = next(ln for item, _k, ln in route_misfit(d, f) if item == ("prop", "w"))
    assert "could be revealed false" in line
    # a whole that is the hypothesis is never rewritten
    d.hyp_id = "w"
    assert all(item != ("prop", "w") for item, _k, _l in route_misfit(d, f))

    # a part rewritten with its whole fits the new wording
    d = FakeView(claims={"w": "c1", "a": "c1", "b": "c1"},
                        glossary={"w": "OLD WHOLE", "a": "A", "b": "B"},
                        parts_of={"w": ["a", "b"]}, hyp_id="h",
                        planned={"a": "the deed's £20,000", "b": "a balance under £2,000"},
                        terr=lambda n: "",
                        repair_pick=lambda ns: sorted(ns)[-1],
                        nrole=lambda p, t: (t, p, "the part that helps define it"))
    f = {"whole": "w", "operator": "and", "misfits": [
        {"part": "a", "kind": "not_necessary", "note": "another deed"},
        {"part": "*", "kind": "not_settled", "note": "a £40,000 balance"},
        {"part": "b", "kind": "contradicts", "note": "x"}]}
    lines = {(item, kind): ln for item, kind, ln in route_misfit(d, f)}
    for key in ((("prop", "a"), "definition:a:not_necessary"),
                (("prop", "b"), "definition:*:not_settled")):
        ln = lines[key]
        assert "OLD WHOLE" not in ln
        assert "NEW wording in THE CASE SO FAR" in ln
        assert "If your text already fits it, keep it" in ln
    assert "a £40,000 balance" in lines[(("prop", "b"), "definition:*:not_settled")]
    whole = lines[(("prop", "w"), "definition_whole:a:not_necessary")]
    assert "rewritten after it" in whole
    # 2026-11-04: a definition repair no longer holds whole or parts to their
    # planned material (the plan wrote the misfit); it keeps only the subject
    # and shows the forms that settle (a concept one level up; for OR, a
    # closed set of kinds)
    assert "the deed's £20,000" not in whole and "planned material" not in whole
    assert "one level up" in whole and "never a wider umbrella" in whole
    part = lines[(("prop", "a"), "definition:a:not_necessary")]
    # the route line carries no anchor: the repair round adds the
    # definition's one anchor (P16, `Decoration.repair_anchor`)
    assert "the deed's £20,000" not in part and "planned material" not in part
    assert "adding no further condition" in part
    or_lines = {k: ln for _i, k, ln in route_misfit(d, {**f, "operator": "or"})}
    assert "CLOSED set of kinds" in or_lines["definition_whole:a:not_necessary"]
    assert "its own one kind" in or_lines["definition:a:not_necessary"]
    # a contradiction is no whole-level misfit: the member nrole picks (here
    # the whole) gets the quoting line, naming the part — still current,
    # as the whole is rewritten first
    assert "its part b (“B”)" in lines[(("prop", "w"), "definition:b:contradicts")]
    # the hypothesis as the whole: nothing is rewritten with it, so the part
    # lines quote its (current) wording
    d.hyp_id = "w"
    lines = {(item, kind): ln for item, kind, ln in route_misfit(d, f)}
    assert "OLD WHOLE" in lines[(("prop", "b"), "definition:*:not_settled")]
    # every kind the definition check emits is told by its meaning
    d.hyp_id = "h"
    meaning = {"not_necessary": "could be true without it",
               "not_sufficient": "on its own guarantee the whole",
               "contradicts": "cannot both be true", "not_settled": "still open"}
    told = [ln for op, kinds in (("and", ("not_necessary", "contradicts", "not_settled")),
                                 ("or", ("not_sufficient",)))
            for _i, _k, ln in route_misfit(d, {"whole": "w", "operator": op, "misfits": [
                {"part": "*" if k == "not_settled" else "a", "kind": k, "note": "x"}
                for k in kinds]})]
    assert not [ln for ln in told if re.search(r"\bnot_\w+|\bcontradicts\b", ln)], told
    assert all(any(m in ln for ln in told) for m in meaning.values()), told
    # the whole is repaired before its parts; unflagged nodes are not repaired
    graph = {"nodes": [{"id": n} for n in ("h", "w", "a", "b", "z")],
             "edges": [{"source": "h", "target": "a"}, {"source": "h", "target": "b"},
                       {"source": "a", "target": "w"}, {"source": "b", "target": "w"}],
             "conjunctions": [{"target": "w", "sources": ["a", "b"], "operator": "and"}]}
    order = ["h", "a", "b", "w", "z"]
    assert annotate.repair_order(graph, {"a", "w"}, order)[0] == "w"
    assert set(annotate.repair_order(graph, {"a", "w"}, order)) == {"a", "w"}
    # no whole flagged with its part: the claim order stands
    assert annotate.repair_order(graph, {"a", "b"}, order) == ["a", "b"]


# ── the isolation gate ─────────────────────────────────────────────────────────────
# The local Markov property over the claims: every claim is independent of
# its non-descendants given its parents (reports stay unknown). One judged
# call per claim, its parents HELD (known either way), its descendants
# UNKNOWN, every other claim a target; a confirmed link is a finding,
# rewriting the claim whose text carries it. Offline (pf only for the
# numerical guard).

# H -> a -> b <- c; x -> H gated by g; w = and(p1, p2) -> H
G_iso = {"nodes": [{"id": "H", "hypothesis": True},
                   *({"id": n} for n in ("a", "b", "c", "x", "g", "w", "p1", "p2"))],
         "edges": [{"source": "H", "target": "a"}, {"source": "a", "target": "b"},
                   {"source": "c", "target": "b"},
                   {"source": "x", "target": "H", "gate_id": "g"},
                   {"source": "w", "target": "H"}],
         "conjunctions": [{"target": "w", "sources": ["p1", "p2"],
                           "operator": "and"}]}
GL_iso = {n["id"]: f"claim text of {n['id']}" for n in G_iso["nodes"]}


def test_isolation_context_holds_the_parents_and_leaves_the_descendants_unknown():
    ctx = qc.isolation_contexts(G_iso)
    # the hypothesis: its parents (the gate and the definition included)
    # are held, so they are never its targets
    assert ctx["H"] == (["g", "w", "x"], ["a", "b"], ["c", "p1", "p2"])
    # a gate's targets include the cause of the edge it gates: the two are
    # co-parents of H, independent until H or below is known
    assert ctx["g"] == ([], ["H", "a", "b"], ["c", "p1", "p2", "w", "x"])
    assert ctx["a"] == (["H"], ["b"], ["c", "g", "p1", "p2", "w", "x"])
    # a collider's co-parent is held, not a target
    assert ctx["b"] == (["a", "c"], [], ["H", "g", "p1", "p2", "w", "x"])
    # a part of a definition: the whole and everything below it unknown
    assert ctx["p1"] == ([], ["H", "a", "b", "w"], ["c", "g", "p2", "x"])


@needs_pf
def test_isolation_context_is_exact_under_pf():
    """The numerical guard on the bundled showcase document, every report
    unobserved: for several claims A, P(T | A, parents) = P(T | parents)
    for every target T and every setting of A and its parents (settings pf
    rejects as probability zero skipped) — and knowing a descendant of A
    as well breaks it for at least one case."""
    import itertools

    from nl_wrapper import causal_graph
    loaded = causal_graph.load(str(Path(__file__).resolve().parent.parent
                                   / "examples" / "showcase-20.causal-graph.json"))
    g = loaded.graph
    ctx = qc.isolation_contexts(causal_graph.skeleton(loaded))
    unseen = {v: None for v in g.variables if v.is_observed}

    def p(q, obs):
        return g[q].posterior({**unseen, **{g[k]: s for k, s in obs.items()}}).p(True)

    def gaps(a, held, targets, extra=()):
        """|P(t | a, held, extra) - P(t | held, extra)| over every setting."""
        out, ids = [], [a, *held, *extra]
        for t in targets:
            for bits in itertools.product((True, False), repeat=len(ids)):
                obs = dict(zip(ids, bits))
                try:
                    with_a = p(t, obs)
                    without = p(t, {k: s for k, s in obs.items() if k != a})
                except ValueError:          # a probability-zero setting
                    continue
                out.append(abs(with_a - without))
        return out

    n = 0
    # every target of six claims; the hypothesis (six parents held, its gate
    # and definition among them: 2^7 settings a target) on two targets only
    for a, upto in (("A1", None), ("B", None), ("C2", None), ("E2", None),
                    ("G1", None), ("K", None), ("H", 2)):
        held, _below, targets = ctx[a]
        got = gaps(a, held, targets[:upto])
        assert got and max(got) < 1e-9, a
        n += len(got)
    assert n > 500
    # A1 -> A2 -> H <- C2: with H known the collider opens
    held, below, targets = ctx["A1"]
    assert "H" in below and "C2" in targets
    assert max(gaps("A1", held, ["C2"], extra=["H"])) > 1e-4


def _iso_client(script, seen=None):
    """A client whose qc_isolation judgments consume `script` (lists of
    IsolationLink) in order; `seen` collects (system, user)."""
    from nl_wrapper.schemas import IsolationVerdict
    calls = []

    def stub(kind, schema, system, user):
        assert kind == "qc_isolation"
        if seen is not None:
            seen.append((system, user))
        links = script[len(calls)]
        calls.append(1)
        return IsolationVerdict(links=links)
    return LLMClient(mock=stub), calls


def _iso_link(other, carrier="worth several wages", where="a"):
    from nl_wrapper.schemas import IsolationLink
    return IsolationLink(other=other, inference="reads as a payoff",
                         carrier=carrier, carrier_in=where)


def test_check_isolation_confirmed_advisory_invalid_links_and_vote_counts():
    held, unknown, targets = qc.isolation_contexts(G_iso)["a"]
    # an `other` outside the targets (b is downstream of a) and a link with
    # no carrier never count
    noise = [_iso_link("b"), _iso_link("x", carrier=" ")]
    seen = []
    c, calls = _iso_client([[_iso_link("c"), *noise], [_iso_link("c"), *noise]], seen)
    out = qc.check_isolation(c, "a", GL_iso, held, unknown, targets, hyp_id="H")
    assert len(calls) == 2 and len(out) == 1
    f = out[0]
    assert f["confirmed"] and not f.get("advisory")
    assert f["node"] == "a" and f["held"] == ["H"] and f["unknown"] == ["b"]
    assert [x["other"] for x in f["links"]] == ["c"]
    assert f["links"][0]["carrier"] == "worth several wages"
    # the system prompt holds every claim of the case; the message is small:
    # the claim under test in full, everything else by id
    system, user = seen[0]
    assert all(t in system for t in GL_iso.values())
    assert "H (the question in dispute)" in system
    assert "INFORM EACH OTHER" in system
    assert GL_iso["a"] in user and "H" in user
    assert all(GL_iso[n] not in user for n in GL_iso if n != "a")
    assert all(sy == system for sy, _u in seen)
    # one flag, then two passes: advisory, never a finding
    c, calls = _iso_client([[_iso_link("c")], [], []])
    out = qc.check_isolation(c, "a", GL_iso, held, unknown, targets)
    assert len(calls) == 3 and len(out) == 1 and out[0]["advisory"]
    # nothing valid: a pass in one call
    c, calls = _iso_client([noise])
    assert qc.check_isolation(c, "a", GL_iso, held, unknown, targets) == []
    assert len(calls) == 1
    # a claim with no parents gets no "held" line
    held, unknown, targets = qc.isolation_contexts(G_iso)["g"]
    assert "Held" not in qc.isolation_user("g", GL_iso["g"], held, unknown, targets)
    # each link counts where each judgment put the carrier
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
    answers = iter(["a", "c"])                    # 1st: in a; 2nd: in c

    class _C:
        def structured(self, kind, schema, system, user):
            return IsolationVerdict(links=[IsolationLink(
                other="c", inference="i", carrier="w", carrier_in=next(answers))])

    out = qc.check_isolation(_C(), "a", {"a": "A w", "c": "C w"}, [], [], ["c"],
                             system="s")
    assert out[0]["links"][0]["votes"] == {"a": 1, "c": 1}
    # `excludes` (cannot both hold) stands on a link when most judgments
    # taken say so — one judgment's word is not enough, as for the link itself
    gl = {"a": "The mill stood idle the whole week.", "b": "The mill ground flour that week.",
          "H": "h"}
    # each judgment: None raises no link, else the link with its `excludes`
    for answers, want in (([True, True], True),          # 2 of 2
                          ([True, False], False),        # 1 of 2: the link stands, not this
                          ([True, None, True], True)):   # a split link: 2 of 3
        it = iter(answers)

        def stub(kind, schema, system, user):
            ex = next(it)
            return IsolationVerdict(links=[] if ex is None else [IsolationLink(
                other="b", inference="one rules out the other", carrier="stood idle",
                carrier_in="a", excludes=ex)])
        out = qc.check_isolation(LLMClient(mock=stub), "a", gl, [], [], ["b"],
                                 system="s", hyp_id="H")
        assert out and out[0]["links"][0]["excludes"] is want, (answers, out)


def test_run_isolation_gate_covers_every_claim_with_targets():
    c, calls = _iso_client([[]] * 20)
    keys, fails = qc.run_isolation_check(c, G_iso, GL_iso, 2)
    assert set(keys) == set(qc.isolation_contexts(G_iso)) == set(GL_iso)
    assert fails == [] and len(calls) == len(keys)
    keys, _f = qc.run_isolation_check(c, G_iso, GL_iso, 2, only={"a"})
    assert keys == ["a"]


def test_isolation_route_rewrites_the_carrier_never_held_or_hypothesis():

    from nl_wrapper.stage2 import KEEP, route_isolation
    d = FakeView(claims={n: "c1" for n in GL_iso if n != "H"},
                        glossary=GL_iso, hyp_id="H", terr=lambda n: "")

    def routed(node, held, links):
        f = {"node": node, "held": held, "links": links}
        return [(item, kind) for item, kind, _l in route_isolation(d, f)]

    def link(other, where):
        return {"other": other, "inference": "a payoff", "carrier": "wages",
                "carrier_in": where}

    # the carrier in the claim under test: rewrite it, the partner named
    assert routed("a", ["H"], [link("c", "a")]) == [(("prop", "a"), "isolation:c")]
    # the carrier in the other claim: rewrite that one
    assert routed("a", ["H"], [link("c", "c")]) == [(("prop", "c"), "isolation:a")]
    # a carrier said to sit in a held claim falls back to the claim under
    # test; a held claim is never rewritten
    assert routed("a", ["H"], [link("c", "H")]) == [(("prop", "a"), "isolation:c")]
    assert routed("b", ["a", "c"], [link("c", "c")]) == []
    # the hypothesis is never rewritten: its carrier rewrites the other claim
    assert routed("H", ["g", "w", "x"], [link("c", "H")]) == [(("prop", "c"), "isolation:H")]
    assert routed("p1", [], [link("H", "H")]) == [(("prop", "p1"), "isolation:H")]
    line = route_isolation(d, {"node": "a", "held": ["H"],
                                "links": [link("c", "a")]})[0][2]
    assert "with whether H holds already known (either way)" in line
    assert "“wages”" in line and "a payoff" in line and KEEP in line


def test_isolation_rejudges_a_claim_when_any_claim_changes():
    """The isolation judge lists the whole case, descendants included
    ("assume nothing about these"), so its fingerprint is every claim (user,
    2026-11-05; it was the ancestors and the linked partners): a rewrite of
    an ancestor, a descendant or an unrelated claim re-judges it."""

    from nl_wrapper import stage2
    row = next(g for g in stage2.CHECK_ROWS if g.name == "isolation")
    d = FakeView(conflict_hints={}, iso_ctx={})
    gl = {"g": "G", "p": "P", "a": "A", "c": "C", "x": "X"}
    before = row.fp(d, "a", gl)
    for n in ("g", "c", "x"):                   # ancestor, descendant, unrelated
        assert row.fp(d, "a", {**gl, n: f"{gl[n]} rewritten"}) != before
    assert row.fp(d, "a", dict(gl)) == before


def test_a_shared_invention_on_a_link_stays():
    """s145 opus-29-oct, Pier 9: told to replace a shared institution with
    "a new one", the gate on the tally society's rule swapped the tally
    society for the Marrowgate weighers, and bound nothing on its link. The
    line now keeps whatever the claim shares with a claim it is linked to —
    for a gate, the ends of the link it gates."""

    from nl_wrapper import stage2
    d = FakeView(linked_of={"n11": ["n10", "n8"]},
                        gate_keys=[("n11", "n10", "n8")])
    line = stage2.shared_invention(d, "n11")
    assert line.startswith(stage2.SHARED_INVENTION)
    assert "linked to (n10, n8 — for a gate, the cause and outcome" in line
    assert "belongs to the link and stays" in line
    d.gate_keys = []
    assert "for a gate" not in stage2.shared_invention(d, "n11")
    assert stage2.shared_invention(d, "n9") == stage2.SHARED_INVENTION


# ── the edit plan (2026-10-27) ─────────────────────────────────────────────
# Pier 9 (opus-27-oct): one chunk's pooled feedback reached every flagged
# claim, so claims acted on their neighbours' findings (n4 rewrote itself for
# n3's and n6's isolation flags, which held n4 fixed); a pair judged from
# both of its claims' calls had both claims rewritten (n9/n12, n13/n18).
# Each finding is now fixed in ONE place, only claims a finding blames are
# changed, and a text is changed or held but never both in one round.



def _P(n):
    return ("prop", n)


def _opt(n, kind="pair:x"):
    return [(_P(n), kind, f"- line for {n}")]


def _planner(blast=None, depth=None):
    blast, depth = blast or {}, depth or {}
    return EP.EditPlanner(lambda k: (blast.get(k[1], 0), 0, 0),
                          lambda k: depth.get(k[1], 0))


def _n4_and_n3():
    """Pier 9 round 1: n4 is rewritten (restatement); n3's isolation
    finding was judged with n4 held."""
    n4 = EP.Fix("restatement:n4", [_opt("n4", "not_produced:n0")],
                frozenset({_P("n0"), _P("n4")}))
    n3 = EP.Fix("pair:n0|n3", [_opt("n3")],
                frozenset({_P("n3"), _P("n0"), _P("n1"), _P("n4")}))
    return n4, n3


# each row: (fixes, planner's blast and depth, eligible claims, what the plan
# must show: "accepted" exactly, "accepted_has" for some findings, "items",
# "accepted_values", "deferred", "ineligible")
EDIT_PLANS = {
    # n13's call put the carrier in n18, n18's call in n13: one finding, a
    # split — the claim fewer verdicts read (n18) changes, n13 does not
    "pair-judged-from-both-sides": (
        [EP.Fix("pair:n13|n18", [_opt("n18"), _opt("n13")],
                frozenset({_P("n13"), _P("n18"), _P("n0")}), {frozenset({_P("n18")}): 1}),
         EP.Fix("pair:n13|n18", [_opt("n13"), _opt("n18")],
                frozenset({_P("n13"), _P("n18"), _P("n15")}), {frozenset({_P("n13")}): 2})],
        {"blast": {"n13": 9, "n18": 3}}, None,
        {"accepted": {"pair:n13|n18": frozenset({_P("n18")})}, "items": [_P("n18")]}),
    # every judgment put the carrier in n12: only n12 may change, however
    # cheap n9 is
    "unanimous-carrier": (
        [EP.Fix("pair:n12|n9", [_opt("n9"), _opt("n12")],
                frozenset({_P("n9"), _P("n12")}), {frozenset({_P("n12")}): 3})],
        {"blast": {"n12": 9, "n9": 0}}, None,
        {"accepted_has": {"pair:n12|n9": frozenset({_P("n12")})}}),
    # a claim two findings could each be fixed in takes both
    "fewest-changed-claims": (
        [EP.Fix("pair:a|b", [_opt("a", "pair:b"), _opt("b", "pair:a")],
                frozenset({_P("a"), _P("b")})),
         EP.Fix("pair:b|c", [_opt("c", "pair:b"), _opt("b", "pair:c")],
                frozenset({_P("b"), _P("c")}))],
        {}, None, {"accepted_values": {frozenset({_P("b")})}}),
    # the preferred claim is held by an accepted fix: the other claim of the
    # pair is changed instead of waiting
    "alternative-before-deferring": (
        [EP.Fix("restatement:p", [_opt("p", "restatement:q")], frozenset({_P("p"), _P("q")})),
         EP.Fix("pair:a|q", [_opt("q"), _opt("a")], frozenset({_P("a"), _P("q")}))],
        {"depth": {"p": 0, "q": 1, "a": 2}}, None,
        {"accepted_has": {"pair:a|q": frozenset({_P("a")})}, "deferred": []}),
    # only claims the round's findings blame are eligible: an alternative on
    # a clean claim is dropped ...
    "clean-alternative-dropped": (
        [EP.Fix("pair:a|b", [_opt("clean"), _opt("a")], frozenset({_P("a")}))],
        {}, {_P("a"), _P("b")}, {"accepted_has": {"pair:a|b": frozenset({_P("a")})}}),
    # ... and a finding left with none is reported, never repaired elsewhere
    "nothing-eligible": (
        [EP.Fix("x", [_opt("clean")], frozenset())], {}, {_P("a")},
        {"items": [], "ineligible": ["x"]}),
}


def test_edit_plan_fixes_each_finding_in_one_blamed_place():
    """Pier 9 (opus-27-oct): each finding is fixed in ONE place, and only
    claims a finding blames are changed."""
    def check(fixes, planner, eligible, want):
        kw = {} if eligible is None else {"eligible": eligible}
        plan = _planner(**planner).plan(fixes, **kw)
        got = {"accepted": plan.accepted,
               "accepted_has": {fid: plan.accepted.get(fid) for fid in
                                want.get("accepted_has", ())},
               "accepted_values": set(plan.accepted.values()),
               "items": [k for k, _kind, _l in plan.items],
               "deferred": plan.deferred, "ineligible": plan.ineligible}
        assert {k: got[k] for k in want} == want
    bad = _failing_rows(EDIT_PLANS, check)
    assert not bad, bad


def test_edit_plan_defers_a_finding_whose_held_text_changes_then_lets_it_go_first():
    """Pier 9 round 1: n4 is rewritten (restatement), so n3's isolation
    finding — judged with n4 held — waits a round; a deferral costs no
    attempt. n4 is flagged every round: without aging n3's finding would
    wait forever. Deferred once, it goes first, and n4 waits instead."""
    n4, n3 = _n4_and_n3()
    pl = _planner(depth={"n4": 1, "n3": 4})
    plan = pl.plan([n4, n3])
    assert list(plan.accepted) == ["restatement:n4"]
    assert plan.deferred == ["pair:n0|n3"]
    pl.record(plan)
    assert pl.attempts["pair:n0|n3"] == 0
    assert pl.unattempted([n3]) == {"pair:n0|n3"}
    pl = _planner(depth={"n4": 1, "n3": 4})
    assert pl.plan([n4, n3]).deferred == ["pair:n0|n3"]
    plan = pl.plan([n4, n3])
    assert list(plan.accepted) == ["pair:n0|n3"]
    assert plan.deferred == ["restatement:n4"]


def test_edit_plan_merges_one_pair_across_checks_into_one_line():
    """The cluster gate and the isolation gate flag the same pair: ONE
    finding (it counts once in the cover), the first check's line with an
    "also flagged by" note."""
    iso = EP.Fix("pair:a|b", [_opt("a", "pair:b")], frozenset({_P("a"), _P("b")}),
                 source="isolation", note="carried by 'wages'")
    clu = EP.Fix("pair:a|b", [_opt("a", "pair:b")], frozenset({_P("a"), _P("b")}),
                 source="cluster", note="coupled through 'one archive'")
    (m,) = EP.merge([iso, clu])
    assert m.sources == ("isolation", "cluster")
    ((_k, _kind, line),) = m.options[0]
    # the second check's gist, never its name (G9 MSG-22)
    assert line == ("- line for a A second check found the same ("
                    "coupled through 'one archive').")


def test_an_isolation_finding_blames_its_pairs_never_a_held_claim():
    """The claims a finding implicates leave out what its judgment held.
    One fix per linked pair, keyed by the pair; alternatives carrier
    first, never a held claim or the hypothesis; one pair kind."""
    from nl_wrapper.stage2 import implicated
    d = FakeView(glossary={n: n for n in ("a", "b", "c", "w", "p", "q")},
                 parts_of={"w": ("p", "q")})
    assert implicated(d, {"node": "a", "held": ["b"],
                          "links": [{"other": "c"}]}) == {"a", "c"}
    assert implicated(d, {"whole": "w", "misfits": []}) == {"w", "p", "q"}

    from nl_wrapper.stage2.fixes import fixes_isolation
    d = FakeView(claims={n: "c" for n in ("a", "b", "c")}, hyp_id="H",
                        glossary={"a": "the ledger was kept in the shed",
                                  "b": "B", "c": "C", "H": "H"},
                        terr=lambda n: "")
    f = {"node": "a", "held": ["b"], "links": [
        {"other": "c", "inference": "i", "carrier": "kept in the shed",
         "carrier_in": "a", "votes": {"a": 2, "c": 1}},
        {"other": "H", "inference": "i", "carrier": "ledger", "carrier_in": "H"}]}
    fx = {x.fid: x for x in fixes_isolation(d, f)}
    assert set(fx) == {"pair:a|c", "pair:H|a"}
    ac = fx["pair:a|c"]
    assert [EP.targets(o) for o in ac.options] == [frozenset({_P("a")}),
                                                   frozenset({_P("c")})]
    assert [o[0][1] for o in ac.options] == ["pair:c", "pair:a"]
    assert ac.votes == {frozenset({_P("a")}): 2, frozenset({_P("c")}): 1}
    assert ac.context == frozenset({_P("a"), _P("b"), _P("c")})
    assert [EP.targets(o) for o in fx["pair:H|a"].options] == [
        frozenset({_P("a")})]


PASSAGE_EDITS = {
    "one-edit": ([("money-lender Hessel", "bailiff of the lessor")],
                 "A broker acting for the bailiff of the lessor entered the goods"),
    "two-edits": ([("Hessel", "x"), ("goods", "furniture")],
                  "A broker acting for the money-lender x entered the furniture"),
    "absent": ([("Hesel", "x")], "not in the current text"),
    "ambiguous": ([("e", "x")], "more than once"),
    "too-long": ([("A broker acting for the money-lender Hessel", "Someone")],
                 "characters"),
    "overlapping": ([("acting for", "x"), ("for the", "y")], "overlap"),
    "empty": ([], "no edits"),
}


def test_passage_edits_change_only_the_quoted_words():
    # each row: the edited text, or (when the edit is refused) words of the error
    cur = "A broker acting for the money-lender Hessel entered the goods"
    wrong = {}
    for rid, (edits, want) in PASSAGE_EDITS.items():
        new, err = annotate.apply_passage_edits(cur, edits)
        if not ((new == want) if new is not None else (want in err)):
            wrong[rid] = (new, err, want)
    assert not wrong, wrong


def _example_graph():
    return json.loads((Path(__file__).resolve().parent.parent /
                       "examples" / "example-graph.json").read_text())


def test_a_passage_edit_over_the_share_goes_straight_to_the_whole_rewrite():
    """G4 5.5 R2 (replace_fact on n4): after a too-large passage edit, the
    retry squeezed under the share by splicing fragments of the old wording
    into the new. An edit over the share now ends the passage attempts at
    once, and the whole rewrite takes the change."""
    from nl_wrapper.schemas import PassageEdit, PassageEdits, Topic
    graph = _example_graph()
    topic = Topic(hypothesis=MOCK_TOPIC["hypothesis"], world=MOCK_TOPIC.get("world", ""),
                  branch_hints=[])
    nid = graph["nodes"][1]["id"]
    calls = []

    def stub(kind, schema, system, user):
        calls.append(kind)
        if kind == "annotate_edit":
            return PassageEdits(edits=[PassageEdit(old=f"claim {nid} holds",
                                                   new="an entirely new fact stands")])
        return NodeAnnotationWithFactors(propositions=[NodeProp(
            node_id=nid, proposition=f"claim {nid} holds, rewritten whole")], reasons=[])

    case = {n["id"]: f"claim {n['id']} holds" for n in graph["nodes"]}
    fallbacks = []
    new = annotate.reannotate(LLMClient(mock=stub), graph, nid, topic,
                              graph.get("hypothesis") or "hypothesis",
                              "- replace the fact", case, {}, mode="passage",
                              fallbacks=fallbacks)
    assert calls == ["annotate_edit", "annotate_repair"]
    assert new.endswith("rewritten whole") and fallbacks == [nid]


def test_pipeline_defers_a_finding_whose_held_claim_changes_then_gives_it_the_extra_round(
        monkeypatch, tmp_path):
    """node-10's isolation finding is fixed in round 1; node-9's — judged
    with node-10 held — waits. At the claim cap (1 round) it is still
    flagged and never attempted, so the phase grants ONE extra round for
    it. Each passage edit sees only its own claim's lines, and no claim a
    finding does not blame changes. (The claim-level isolation gate is
    measure-only by default; here it drives repairs.)

    The checkpoint keeps the fingerprints each check signed off, so a
    resume does not re-judge what was judged, and the planner's
    `passage_tried` (the findings whose claims already had a passage edit),
    so a resumed phase escalates as the uninterrupted one would (cleanup
    E6)."""
    monkeypatch.setattr(stage2.table, "MEASURE_ONLY_CHECKS", set())
    graph = _example_graph()
    base = oracle_mock(graph)
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
    edits = {}

    def stub(kind, schema, system, user):
        if kind == "qc_isolation":
            head = user.split("\n", 1)[0]
            for a, o in (("node-10", "node-13"), ("node-9", "node-1")):
                if f"under test, {a}:" in head and "revised" not in head:
                    return IsolationVerdict(links=[IsolationLink(
                        other=o, inference="reads as one fact",
                        carrier="holds", carrier_in=a)])
            return IsolationVerdict(links=[])
        if kind == "annotate_edit":
            nid = re.search(r"proposition for (\S+) currently", user).group(1)
            edits[nid] = user.split("A quality check flagged words in it:", 1)[1]
        return base(kind=kind, schema=schema, system=system, user=user)

    ck_path = tmp_path / "ck.json"
    res = pipeline.run(LLMClient(mock=stub), graph, qc_rounds=(2, 1, 1),
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC,
                       checkpoint_path=str(ck_path))
    ph = res["qc"]["claims"]
    r1 = ph["rounds"][0]["plan"]
    assert r1["targets"] == ["prop:node-10"] and r1["passage"] == ["node-10"]
    assert r1["deferred"] == ["pair:node-1|node-9"]
    assert ph["rounds"][1]["extra_round"] == ["pair:node-1|node-9"]
    assert ph["rounds"][1]["plan"]["targets"] == ["prop:node-9"]
    end = ph["plan"]
    assert end["deferred_unattempted"] == [] and end["extra_round"]
    assert end["claims_changed"] == ["node-10", "node-9"]
    assert end["passage_edits"] == 2 and end["rewrite_fallback"] == 0
    assert res["qc"]["final"]["isolation_gate"]["remaining"] == []
    # per-claim feedback: neither edit saw the other's finding
    assert "your claim node-10" in edits["node-10"]
    assert "your claim node-9" not in edits["node-10"]
    assert "your claim node-9" in edits["node-9"]
    assert "your claim node-10" not in edits["node-9"]
    # every claim no finding blamed kept its annotated text
    for nid, text in res["glossary"].items():
        if nid not in ("node-10", "node-9", "hypothesis"):
            assert text == f"claim {nid} holds", (nid, text)
    # the checkpoint round-trips the judgments and the planner's passage edits
    extras = checkpoint_extras(json.loads(ck_path.read_text()))
    planner = extras["phase_rounds"]["claims"]["planner"]
    assert planner["passage_tried"] == ["pair:node-10|node-13", "pair:node-1|node-9"]
    (signed, _), passed = extras["judged"]["isolation"]["node-9"]
    assert ("node-9", res["glossary"]["node-9"]) in signed and passed


FACT = "the ferry serves the mill"


def _premise_run(flagged, tied=False):
    """A mock run whose unstated-premise judge flags `flagged` ({outcome:
    [causes]}) until a claim of the link states `FACT`, whose claim repair
    states it when asked, and whose isolation judge (`tied`) finds the
    stated fact tying the repaired claim to a claim it has no link to.
    Returns (the run's result, {claim: its repair's message})."""
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict, PremiseLink, PremiseVerdict
    graph = _example_graph()
    base, asked = oracle_mock(graph), {}
    targets = {a: [t for t in ts if t != "hypothesis"]
               for a, (_h, _u, ts) in qc.isolation_contexts(graph).items()}

    def stub(kind, schema, system, user):
        if kind == "qc_premise":
            t = re.match(r"Y \(the outcome\) — (\S+):", user).group(1)
            return PremiseVerdict(links=[
                PremiseLink(cause=c, needs_fact=True, fact=FACT + ".", why="w")
                for c in flagged.get(t, ()) if FACT not in user])
        if kind == "annotate_repair" and "a fact neither states" in user:
            nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
            asked[nid] = user
            return NodeAnnotationWithFactors(propositions=[NodeProp(
                node_id=nid, proposition=f"claim {nid} holds, where {FACT}")], reasons=[])
        if kind == "qc_isolation" and tied:
            head = user.split("\n", 1)[0]
            a = re.match(r"The claim under test, (\S+):", head).group(1)
            if FACT in head and targets.get(a):
                return IsolationVerdict(links=[IsolationLink(
                    other=targets[a][0], inference="both turn on the ferry",
                    carrier=FACT, carrier_in=a)])
        return base(kind=kind, schema=schema, system=system, user=user)
    res = pipeline.run(LLMClient(mock=stub), graph, qc_rounds=(2, 1, 1),
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    return res, asked


def test_an_unstated_premise_is_repaired_by_a_claim_stating_the_fact():
    """D-200: a link whose two claims need a fact neither states is a
    finding of the claim phase; one of the two claims (never both) is
    rewritten to state it, told the fact and to say nothing of whether the
    other holds, and the next judgment passes the link."""
    res, asked = _premise_run({"node-10": ["node-11"]})
    (nid,) = asked
    other = "node-10" if nid == "node-11" else "node-11"
    assert nid in ("node-10", "node-11")
    assert f"a fact neither states: {FACT}. State that fact in your claim" in asked[nid]
    assert f"never in words that say whether claim {other} holds" in asked[nid]
    ph = res["qc"]["claims"]
    assert ph["rounds"][0]["findings"] == {"premise_gate": 1}
    assert ph["rounds"][0]["plan"]["targets"] == [f"prop:{nid}"]
    assert ph["rounds"][0]["plan"]["passage"] == []          # the claim is rewritten
    assert res["glossary"][nid] == f"claim {nid} holds, where {FACT}"
    final = res["qc"]["final"]["premise_gate"]
    assert final["remaining"] == [] and final["advisory"] == []
    assert not any(r.get("premise_undone") for r in ph["rounds"])
    # the anchor: the fact is added to the claim as it stands
    assert stage2.premise_repair.anchor_how({}, nid, {f"premise:{other}"}) == "premise"
    assert stage2.premise_repair.anchor_how({}, nid, {f"premise:{other}", "verdict"}) == "whole"
    assert stage2.premise_repair.anchor_how({nid: "passage"}, nid, {"isolation:x"}) == "passage"
    assert "add it to your claim as it stands" in annotate.material_anchor(
        {nid: "an entry"}, nid, "premise")


def test_a_premise_repair_that_ties_its_claim_to_another_is_undone():
    """D-200's guard: stage 2 only measures isolation, so a claim made to
    state a missing fact could trade the finding for a tie no repair sees.
    When the isolation check's carrier is made of words the rewrite brought
    in, the claim goes back to what it was BEFORE the phase's last pass,
    which judges the claims as they then stand: the unstated premise is
    recorded (`undone`), not repaired a second time, and nothing is left
    for the final judgment to find stale."""
    res, asked = _premise_run({"node-10": ["node-11"]}, tied=True)
    (nid,) = asked                                  # one repair, never a second
    ph = res["qc"]["claims"]
    (rnd,) = [r for r in ph["rounds"] if r.get("premise_undone")]
    (undone,) = rnd["premise_undone"]
    assert undone["claim"] == nid and undone["carrier"] == FACT and undone["tied_to"]
    assert rnd is not ph["rounds"][-1]              # a pass followed the undo
    assert res["glossary"][nid] == f"claim {nid} holds"
    final = res["qc"]["final"]["premise_gate"]
    (left,) = final["advisory"]
    assert left["target"] == "node-10" and left["undone"] and left["confirmed"]
    assert final["remaining"] == []
    # the tie went with the words that carried it
    iso = res["qc"]["final"]["isolation_gate"]
    assert not [f for f in iso["advisory"] + iso["remaining"] if f.get("node") == nid]
    # the phase judged its own final claims: the last judgment had no claim
    # check to do again
    again = res["qc"]["final"]["final_pass"]["checks"]
    assert not {"premise", "isolation", "restatement", "hyp_tie"} & set(again), again


def test_the_premise_guard_notes_only_rewrites_made_for_that_finding_alone():
    """D-200: a claim rewritten for an unstated premise AND another finding
    is not noted, since undoing it would undo the other repair; a link
    whose other claim changed after the rewrite is written again, not put
    back as it was."""
    from types import SimpleNamespace
    P = stage2.premise_repair
    texts = {"a": "claim a", "b": "claim b", "c": "claim c"}
    wrote = []
    d = SimpleNamespace(glossary=dict(texts), premise_rewrites={}, premise_undone=set())
    d.glossary_now = lambda: dict(d.glossary)

    def restore(key, text):
        if key[0] == "prop":
            d.glossary[key[1]] = text
        wrote.append((key, text))
    d.restore_text = restore
    d.group_items = lambda items, groups: ({"reason": dict(items)}, {"reason": dict(items)})
    d.regen_texts = lambda fb, only, **kw: wrote.append(("regen", sorted(fb["reason"])))
    before = {"propositions": dict(texts),
              "reasons": {("a", "b"): "a to b, old", ("c", "a"): "c to a, old"}}
    d.glossary.update(a="claim a, where the ferry serves the mill", c="claim c, changed")
    P.note(d, {"a": ["premise:b"], "c": ["premise:a", "verdict"]}, before)
    assert set(d.premise_rewrites) == {"a"}                 # c was changed for more
    iso = {"advisory": [{"node": "a", "confirmed": True, "advisory": True, "links": [
        {"other": "z", "carrier": "the ferry serves the mill", "carrier_in": "a"}]}]}
    assert P.undo_ties(d, iso, 0) == [] and d.glossary["a"] != "claim a"   # no repairs: no undo
    P.note(d, {"a": ["premise:b"]}, before)
    (u,) = P.undo_ties(d, iso, 3)
    assert u == {"claim": "a", "tied_to": "z", "carrier": "the ferry serves the mill"}
    assert d.glossary["a"] == "claim a" and d.premise_undone == {frozenset(("a", "b"))}
    assert ((("reason", ("a", "b")), "a to b, old")) in wrote      # b unchanged: put back
    assert ("regen", [("reason", ("c", "a"))]) in wrote            # c changed: written again
    # a carrier made of words the claim already had is not the rewrite's
    P.note(d, {"b": ["premise:a"]}, {"propositions": {"b": "claim b"}, "reasons": {}})
    assert d.premise_rewrites == {}                         # unchanged: nothing to note


def test_a_cause_that_needs_the_fact_on_several_outcomes_is_left_for_the_review():
    """D-200: one cause flagged on two outcomes needs shared ground no one
    claim can carry: both links are recorded, confirmed and `shared`, and
    no claim is rewritten for them."""
    res, asked = _premise_run({"node-6": ["node-8"], "node-7": ["node-8"]})
    assert asked == {}
    adv = res["qc"]["final"]["premise_gate"]["advisory"]
    assert sorted(f["target"] for f in adv) == ["node-6", "node-7"]
    assert all(f["shared"] and f["confirmed"] for f in adv)
    assert res["qc"]["final"]["premise_gate"]["remaining"] == []
    assert not any(r.get("plan", {}).get("targets") for r in res["qc"]["claims"]["rounds"])


def test_failed_passage_edit_falls_back_and_an_unclearing_one_escalates(monkeypatch):
    """node-10's passage edits fail validation both tries: the same round
    rewrites it whole (counted as a fallback). node-16's edit goes through
    but the finding stays: next round it is rewritten whole (escalated)."""
    monkeypatch.setattr(stage2.table, "MEASURE_ONLY_CHECKS", set())
    graph = _example_graph()
    base = oracle_mock(graph)
    from nl_wrapper.schemas import (
        IsolationLink,
        IsolationVerdict,
        PassageEdit,
        PassageEdits,
    )
    calls = []

    def stub(kind, schema, system, user):
        if kind == "qc_isolation":
            head = user.split("\n", 1)[0]
            if "under test, node-10:" in head and "rewritten" not in head:
                return IsolationVerdict(links=[IsolationLink(
                    other="node-13", inference="i", carrier="holds",
                    carrier_in="node-10")])
            if ("under test, node-18:" in head
                    and "claim node-16 holds, rewritten" not in system):
                return IsolationVerdict(links=[IsolationLink(
                    other="node-16", inference="i", carrier="holds",
                    carrier_in="node-16")])
            return IsolationVerdict(links=[])
        if kind == "annotate_edit":
            nid = re.search(r"proposition for (\S+) currently", user).group(1)
            calls.append(("edit", nid))
            if nid == "node-10":                   # never a valid passage
                return PassageEdits(edits=[PassageEdit(old="absent", new="x")])
        if kind == "annotate_repair":
            nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
            calls.append(("rewrite", nid))
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id=nid,
                                       proposition=f"claim {nid} holds, rewritten")],
                reasons=[])
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph, qc_rounds=(2, 2, 1),
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    r1, r2 = (r["plan"] for r in res["qc"]["claims"]["rounds"][:2])
    assert r1["rewrite_fallback"] == ["node-10"]
    assert ("edit", "node-10") in calls and ("rewrite", "node-10") in calls
    assert r1["passage"] == ["node-16"]
    assert r2["rewrite_escalated"] == ["node-16"] and r2["passage"] == []
    assert res["qc"]["final"]["isolation_gate"]["remaining"] == []


def test_claim_level_isolation_is_measured_never_repaired():
    """The isolation check moved to the stage-1 plan entries: at claim
    level a confirmed finding is an advisory flag marked measure_only —
    reported, never repaired, never an issue, and not re-judged until its
    texts change."""
    graph = _example_graph()
    base = oracle_mock(graph)
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
    calls = {"iso": 0, "repairs": 0}

    def stub(kind, schema, system, user):
        if kind == "qc_isolation":
            calls["iso"] += 1
            if "under test, node-10:" in user.split("\n", 1)[0]:
                return IsolationVerdict(links=[IsolationLink(
                    other="node-13", inference="i", carrier="holds",
                    carrier_in="node-10")])
            return IsolationVerdict(links=[])
        if kind in ("annotate_edit", "annotate_repair"):
            calls["repairs"] += 1
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph, log=lambda *a, **k: None,
                       seed_topic=MOCK_TOPIC)
    gate = res["qc"]["final"]["isolation_gate"]
    assert gate["remaining"] == [] and calls["repairs"] == 0
    (adv,) = gate["advisory"]
    assert adv["measure_only"] and adv["node"] == "node-10"
    assert res["qc"]["final"]["issues"] == 0
    # one call per claim, plus the flag's confirming judgment
    assert calls["iso"] == len(qc.isolation_contexts(graph)) + 1


def test_gates_that_never_repair_judge_once_at_the_end_of_their_phase():
    """Measure-only and advisory-only gates (isolation, cause order; gate
    alone repairs since D-152) are judged once per phase, on the final claims, however
    many passes the phase takes: the Pier 9 full run (opus-29-oct) spent 94
    isolation calls re-judging claims whose verdicts were then replaced."""
    from collections import Counter

    from nl_wrapper.client import call_context
    from nl_wrapper.schemas import RestatementVerdict
    graph = _example_graph()
    base = oracle_mock(graph)
    seen, held, flags = Counter(), {}, []

    def stub(kind, schema, system, user):
        seen[(kind, call_context())] += 1
        # one item's first restatement judgment and its confirmation flag: a
        # confirmed finding, so the claim phase repairs and judges again.
        # Keyed on that item's prompt: the judges run concurrently, and two
        # different items' first judgments split, so nothing was confirmed
        # (it failed 3 runs in 6 under load, G9)
        if kind == "qc_restatement" and len(flags) < 2 and \
                held.setdefault("first", user) == user:
            flags.append(1)
            return RestatementVerdict(restatement=True, note="reworded")
        return base(kind=kind, schema=schema, system=system, user=user)
    res = pipeline.run(LLMClient(mock=stub), graph, qc_rounds=(1, 1, 1),
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    contexts = {c for (_k, c) in seen if c.startswith("claims:")}
    assert "claims:2" in contexts, contexts                # repaired, judged again
    assert {c for (k, c) in seen if k == "qc_restatement"} >= {"claims:1", "claims:2"}
    for kind in ("qc_isolation", "qc_cause_order"):
        where = {c for (k, c) in seen if k == kind}
        assert where == {"claims:end"}, (kind, where)
    assert "claims:1" in {c for (k, c) in seen if k == "qc_gate_alone"}
    end = res["qc"]["claims"]["rounds"][-1]["end_of_phase"]
    assert "isolation" in end["checks"]
    assert "isolation_gate" in res["qc"]["final"]


def test_two_claims_that_cannot_both_hold_get_one_repair_round(monkeypatch):
    """The isolation gate measures and never repairs — except two claims
    that CANNOT BOTH HOLD (s437 review, C2: a proxy poll with no station on
    the day beside boxes carted from the polling-day hall): after the claim
    phase's end-of-phase judgment they get one repair round, one more pass
    re-judges what changed, and what still excludes ships unresolved."""
    from nl_wrapper import pipeline, stage2
    from nl_wrapper import qc as qc_checks
    from nl_wrapper.client import LLMClient
    graph = _example_graph()
    calls, picked = [], {}

    def fake(client, g, gl, workers, only=None, prime=True, contexts=None, hints=None):
        keys = [a for a, (_h, _u, t) in contexts.items()
                if a in gl and t and (only is None or a in only)]
        calls.append(sorted(keys))
        if len(calls) == 1:
            a = next(a for a in keys if a != "H" and contexts[a][2])
            picked.update(a=a, b=contexts[a][2][0])
            return keys, [{"check": "isolation_gate", "node": a, "held": [],
                           "confirmed": True,
                           "links": [{"other": picked["b"], "inference": "one rules out the other",
                                      "carrier": "w", "carrier_in": a, "excludes": True}]}]
        return keys, []
    monkeypatch.setattr(qc_checks, "run_isolation_check", fake)
    res = pipeline.run(LLMClient(mock=oracle_mock(graph)), graph,
                       qc_rounds=(1, 1, 1), log=lambda *a, **k: None,
                       seed_topic=MOCK_TOPIC)
    rounds = res["qc"]["claims"]["rounds"]
    ex = [r for r in rounds if r.get("exclusion_round")]
    assert len(ex) == 1 and ex[0]["plan"]["targets"], ex
    assert len(calls) == 2 and picked["a"] in calls[1]       # re-judged after the repair
    assert res["qc"]["final"]["isolation_gate"]["remaining"] == []
    # measure-only otherwise: a confirmed link that does not exclude is an advisory
    f = {"check": "isolation_gate", "node": "a", "confirmed": True,
         "links": [{"other": "b", "excludes": False}, {"other": "c", "excludes": True}]}
    iso = stage2.CHECK_BY_KEY["isolation_gate"]
    adv, = [x for x in stage2.measure_only(iso, f) if x.get("advisory")]
    exc, = [x for x in stage2.measure_only(iso, f) if x.get("kind") == "exclusion"]
    assert [x["other"] for x in adv["links"]] == ["b"] and adv["measure_only"]
    assert [x["other"] for x in exc["links"]] == ["c"] and "cannot both hold" in exc["note"]
    # a claim tied to the question in dispute is the hypothesis-tie
    # check's, judged every pass (D-168): the end of phase no longer repairs it
    g = {"check": "isolation_gate", "node": "a", "confirmed": True,
         "links": [{"other": "H", "excludes": False}]}
    (only,) = stage2.measure_only(iso, g, "H")
    assert only.get("advisory") and only.get("measure_only")


def test_a_claims_tie_to_the_hypothesis_is_judged_and_repaired_every_pass():
    """D-168: each claim the isolation contexts test against the question in
    dispute is judged against it every claims pass, reading only the claim,
    its causes and the hypothesis; a confirmed tie is repaired in the
    normal rounds, the claim rewritten, never the hypothesis, and the claim
    judged again; the end-of-phase isolation measure no longer asks it."""
    from nl_wrapper import causal_graph as cg
    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient, call_context
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
    doc = (Path(__file__).resolve().parent.parent / "examples"
           / "showcase-20.causal-graph.json").read_text()
    graph = json.loads(doc)
    sk = cg.skeleton(cg.load(doc))
    hyp, pairs = qc.hypothesis_of(sk), qc.hyp_tie_pairs(sk)
    assert pairs, "the showcase has claims tested against the hypothesis"
    base = oracle_mock(graph)
    asked, repaired, iso_users = [], [], []
    target = sorted(pairs)[0]

    def stub(kind, schema, system, user):
        if kind == "qc_hyp_tie":
            node = re.search(r"under test, (\S+):", user).group(1)
            asked.append((node, call_context(), system))
            # one claim, both votes of its first judgment (the judges run
            # in parallel: counted per claim)
            if node == target and sum(n == target for n, _c, _s in asked) <= 2:
                return IsolationVerdict(links=[IsolationLink(
                    other=hyp, inference="reads as the deed", carrier="the deed",
                    carrier_in=hyp)])
        if kind in ("annotate_repair", "annotate_edit"):
            repaired.append(user)
        if kind == "qc_isolation":
            iso_users.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)
    res = pipeline.run(LLMClient(mock=stub), graph, qc_rounds=(1, 1, 1),
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    first = target
    assert first != hyp and {c for _n, c, _s in asked} >= {"claims:1", "claims:2"}
    # the judge reads the claim, its causes and the hypothesis, no other claim
    others = set(res["glossary"]) - {first, hyp, *pairs[first]}
    system = next(sy for n, _c, sy in asked if n == first)
    assert not any(f"  - {o}:" in system for o in others)
    assert any(f"your claim {first}" in u for u in repaired)
    assert not any(f"your claim {hyp}" in u for u in repaired)
    assert sum(n == first for n, _c, _s in asked) >= 3      # judged again after the repair
    assert res["qc"]["final"]["hyp_tie_gate"]["remaining"] == []
    assert not any(f"to check: {hyp}" in u or f", {hyp}" in u.split("to check:")[-1]
                   for u in iso_users if "to check:" in u and f"under test, {hyp}" not in u)


def test_one_condition_along_a_chain_is_one_flag():
    """Confirmed cross-strand flags sharing a partner, on one strand pair,
    whose other claims lie on one chain are one defect: the flag on the
    upstream claim stands and names the others; unrelated flags stay."""
    from types import SimpleNamespace
    geo = SimpleNamespace(anc={"c": {"a"}, "x": set()})

    def flag(a, b, strands=("S1", "S2")):
        return {"check": "cluster_gate", "nodes": [a, b], "strands": list(strands),
                "confirmed": True, "carrier": "one season", "note": "n"}
    flags = [flag("c", "p"), flag("a", "p"), flag("x", "p"), flag("c", "q", ("S1", "S3"))]
    out = qc.merge_chain_flags(flags, geo)
    assert [f["nodes"] for f in out] == [["a", "p"], ["x", "p"], ["c", "q"]]
    assert out[0]["also_nodes"] == ["c"] and "between c and p" in out[0]["note"]
    assert qc.merge_chain_flags(flags, None) == flags


def test_a_gate_strand_claim_must_reach_the_link_only_through_its_gate():
    """D-151 (nested-1008 I3): with the gate holding, a claim of its strand
    that still bears on the gated link by itself is a finding; the route
    rewrites that claim, never the gate."""
    from _support import gated_link, scripted_client

    from nl_wrapper.schemas import GateStrandVerdict, StrandClaim
    graph = gated_link()
    graph["nodes"].append({"id": "m", "credence": 0.5, "hypothesis": False})
    graph["edges"].append({"source": "m", "target": "g", "up": 2.0, "down": 0.5})
    assert qc.gate_strand_claims(graph, "g") == ["m"]
    gl = {"H": "h", "g": "the gate holds", "s": "the cause", "t": "the outcome",
          "m": "the auditors set levies by apprentices"}
    adds = GateStrandVerdict(claims=[StrandClaim(claim="m", adds=True, words="by apprentices",
                                                 why="it bears on s -> t itself")])
    seen = []
    _keys, fails = qc.run_gate_strand_check(scripted_client(adds, adds, seen=seen),
                                            graph, gl, 1)
    (f,) = fails
    assert f["confirmed"] and f["key"] == ["g", "s", "t"]
    assert f["links"][0]["carrier_in"] == "m" and "G's strand" in seen[0][2]
    view = FakeView(graph=graph, glossary=gl, claims=dict(gl))
    (item,) = stage2.route_gate_strand(view, f)
    assert item[0] == ("prop", "m") and "only through g" in item[2]
    fine = GateStrandVerdict(claims=[StrandClaim(claim="m")])
    assert qc.run_gate_strand_check(scripted_client(fine), graph, gl, 1)[1] == []


def test_the_gate_alone_check_repairs_the_gate():
    """Stage 2's gate-alone check (repaired since D-152): judged on every
    gated link's written claims in each claim pass; a confirmed flag
    rewrites the gate claim, told the change it must keep, and the
    rewritten gate is judged again."""
    import re

    from nl_wrapper import causal_graph, issues, pipeline
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import GateAloneJudgment
    doc = (Path(__file__).resolve().parent.parent / "examples"
           / "showcase-20.causal-graph.json").read_text()
    base = oracle_mock(doc)
    asked, kinds = [], []

    repairs = []

    def stub(kind, schema, system, user):
        kinds.append(kind)
        if kind == "annotate_repair":
            repairs.append(user)
        if kind == "qc_gate_alone":
            gate = re.search(r"G \(the gate\): “(.*?)”", user).group(1)
            asked.append(gate)
            alone = gate == asked[0]                 # the first gate, every vote
            return GateAloneJudgment(acts_alone=alone, words=gate[:20] if alone else "",
                                     reason="it moves the outcome by itself" if alone else "no")
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, qc_rounds=1, log=lambda *a, **k: None,
                       seed_topic=MOCK_TOPIC)
    q = res["qc"]
    n_links = sum(len(v) for v in qc.gated_outcomes(
        causal_graph.skeleton(causal_graph.load(doc))).values())
    assert q["pass-1"]["gate_alone_gate"]["checked"] == n_links >= 2
    # the flagged gate is rewritten, told the change it must keep, and
    # judged again; the mock writes the same text, so the repairs run out
    assert any("but makes" in u and "by itself" in u and "only changes how" in u
               for u in repairs)
    assert asked.count(asked[0]) > 2
    (left,) = q["final"]["gate_alone_gate"]["remaining"]
    assert not left.get("measure_only")
    found = issues.pipeline_issues(res["document"], q)["issues"]
    (gi,) = [i for i in found if i["kind"] == "gate_alone"]
    assert gi["status"] == "unresolved" and gi["note"] == "Stage 2's repairs ran out."


# ── one tie-break order for stage 2 repairs (cleanup E11, ruling Q12) ──────
class _Ties(stage2.phases.Phases):
    """Three claims bound to nothing: every pick is decided by the order."""
    hyp_id = "H"
    claims = {"a": "", "b": "", "c": "", "H": ""}
    cidx = {"H": 0, "a": 1, "b": 2, "c": 3}
    linked_of, relations, gate_texts, constituent_texts = {}, {}, {}, {}
    _blast = {}


def test_the_blast_radius_then_the_claim_order_decide_which_member_is_rewritten():
    # a tie rewrites the later member, and a set keeps the earliest
    d = _Ties()
    assert d.repair_pick(["a", "b"]) == "b"
    assert d.repair_pick(["c", "a", "b"]) == "c"
    assert d.repair_keep(["c", "a", "b"]) == "a"
    assert d.repair_rest(["c", "a", "b"]) == ["c", "b"]
    # the hypothesis is never rewritten, and a set holding it keeps it
    assert d.repair_rest(["a", "H"]) == ["a"]
    # the blast radius leads the order
    d = _Ties()
    d._blast = {"b": 2}
    assert d.repair_pick(["a", "b"]) == "a"
    assert d.repair_rest(["a", "b", "c"]) == ["a", "c"]


# ── the judged-check scaffold (cleanup E22) ────────────────────────────────
def test_run_jobs_guards_each_item_and_flattens_its_rows():
    jobs = {"a": ({"check": "x", "node": "a"}, lambda: None),
            "b": ({"check": "x", "node": "b"}, lambda: {"node": "b", "kind": "k"}),
            "c": ({"check": "x", "node": "c"}, lambda: [{"node": "c1"}, {"node": "c2"}]),
            "d": ({"check": "x", "node": "d"}, lambda: (_ for _ in ()).throw(
                RuntimeError("the API is down")))}
    keys, rows = qc.run_jobs(jobs, 2)
    assert keys == ["a", "b", "c", "d"]
    assert [r["node"] for r in rows] == ["b", "c1", "c2", "d"]
    assert rows[-1]["kind"] == "gate_error"
    # an unconfirmed flag has the one advisory wording
    row = {"check": "x"}
    assert qc.finalize(row, True, "n") == {"check": "x", "confirmed": True, "note": "n"}
    assert qc.advisory(row, "n") == {"check": "x", "advisory": True,
                                     "note": "NOT confirmed — advisory only: n"}
    assert qc.split_by_confirmed([1, 2, 3], lambda x: x == 2) == [(True, [2]), (False, [1, 3])]
    assert qc.split_by_confirmed([1], lambda x: True) == [(True, [1])]


def test_a_connectors_claims_are_named_to_the_definition_judge_and_read():
    """D-137 (benchmark-1 v2.2 mediation-1080): parts n5 and n17 of n16 are
    linked through n3, a claim of neither definition. The judge is told the
    path runs through n3, with n3's text, so it can tell what the parts share
    through it; and n3 is in the definition's read set, so a change to n3
    re-judges the whole. A direct link (n11 -> n4 in n10) names no claim."""
    from nl_wrapper import causal_graph as cg
    from nl_wrapper.stage2.table import definition_reads
    path = (Path(__file__).resolve().parent.parent / "examples"
            / "connected-definitions-20.causal-graph.json")
    graph = cg.skeleton(cg.load(path.read_text()))
    _shared, linked = qc.part_geometry(graph, ["n1", "n5", "n17"])
    assert ("n5", "n17", ("n3",)) in linked
    _shared, linked = qc.part_geometry(graph, ["n2", "n4", "n11"])
    assert ("n11", "n4", ()) in linked
    assert "n3" in definition_reads(graph)["n16"]
    gl = {n["id"]: f"claim {n['id']} holds" for n in graph["nodes"]}
    seen = []
    qc.run_definition_check(LLMClient(mock=_verdicts(([], []), seen=seen)), graph, gl,
                            workers=1, prime=False, only={"n16", "n10"})
    msg16 = next(u for u in seen if 'The whole: "claim n16 holds"' in u)
    assert 'Part n5 leads to part n17 in the case through n3 ("claim n3 holds")' in msg16
    msg10 = next(u for u in seen if 'The whole: "claim n10 holds"' in u)
    assert "Part n11 leads to part n4 in the case (a causal path)" in msg10
