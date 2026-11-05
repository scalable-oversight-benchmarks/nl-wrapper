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
from _support import needs_pf

from nl_wrapper import annotate, decoration, pf_core, pipeline, qc, reasons, strands, topic_select
from nl_wrapper import calibration as C
from nl_wrapper import edit_plan as EP
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import _route_definition, _route_restatement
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

# ── from test_coparent_gate.py ─────────────────────────────────────────────────────
# `qc.majority` (one judgment; a flag gets a second; both -> confirmed; a
# split -> a third decides — user, 2026-10-16) and the co-parent gate built
# on it: misapplied-verdict coercion (a dependent vote that cannot name two
# co-parent ids counts as independent), the agreed offending set, and the
# conjunction-member and geometry exemptions. Offline.

SOURCES = {"node-1": "prop one", "node-2": "prop two", "node-3": "prop three"}


@pytest.mark.parametrize("votes, confirmed, unconfirmed, n_calls", [
    ([set()], set(), set(), 1),                         # a pass costs one judgment
    ([{"a"}, {"a"}], {"a"}, set(), 2),                  # flag + confirm
    ([{"a"}, set(), {"a"}], {"a"}, set(), 3),           # split: the third confirms
    ([{"a"}, set(), set()], set(), {"a"}, 3),           # split: the third clears
    ([{"a", "b"}, {"a"}, {"b"}], {"a", "b"}, set(), 3),  # only the split goes on
    ([{"a"}, {"a", "z"}], {"a"}, set(), 2),             # only judgment 1's findings count
])
def test_majority(votes, confirmed, unconfirmed, n_calls):
    calls = []

    def judge(i):
        calls.append(i)
        return votes[i]

    got = qc.majority(judge, lambda v: v)
    assert got == (confirmed, unconfirmed, votes[:n_calls])
    assert calls == list(range(n_calls))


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


@pytest.mark.parametrize("script, n_calls, outcome, offending, votes", [
    ([PASS], 1, None, None, None),
    ([FLAG12] * 2, 2, "confirmed", ["node-1", "node-2"],
     {"dependent": 2, "independent": 0}),
    # one flipped vote must not trigger a repair: a split, a third decides
    ([FLAG12, PASS, PASS], 3, "advisory", None, {"dependent": 1, "independent": 2}),
    ([FLAG12, PASS, (False, ["node-2", "node-1"])], 3, "confirmed",
     ["node-1", "node-2"], None),
    # disagreeing pairs report every named suspect
    ([FLAG12, (False, ["node-1", "node-3"])], 2, "confirmed",
     ["node-1", "node-2", "node-3"], None),
    # flags the target itself / a single node (the Sonnet-5 audit error):
    # a misapplied dependent vote counts as independent
    ([(False, ["t"])], 1, None, None, None),
])
def test_coparent_majority(script, n_calls, outcome, offending, votes):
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


def test_coparent_sets_exemptions():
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


def test_vote_naming_only_licensed_pair_counts_independent():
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


def test_run_coparent_gate_exemptions():
    # exempt targets are skipped
    gl = {n: f"claim {n} holds" for n in ("t", "z", "x", "y", "hypothesis", "a", "b")}
    c, _ = _judge([PASS] * 10)
    assert qc.run_coparent_gate(c, G_CONJ, gl, workers=2) == (["hypothesis"], [])
    # licensed pairs reach the judge; a vote naming only the chain pair a,b
    # must NOT register as a failure
    gl = {n: f"claim {n} holds" for n in ("hypothesis", "a", "b", "c", "d", "e", "f")}
    c, calls = _judge([(False, ["a", "b"])] * 10)
    assert qc.run_coparent_gate(c, G_GEO, gl, workers=2) == (["hypothesis"], [])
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


@pytest.mark.parametrize("flag, confirm, n_confirm, outcome", [
    # the screen's flag is judgment 1; one agreeing confirmation settles it
    (True, CouplingVerdict(coupled=True, shift="clear", carrier="one ledger",
                           note="ledger vouches twice"), 1, "confirmed"),
    # two confirmations naming no coupling: unconfirmed -> advisory
    (True, CouplingVerdict(coupled=False), 2, "advisory"),
    # a coupled vote that cannot name a carrier counts as uncoupled
    (True, CouplingVerdict(coupled=True, carrier="  "), 2, "advisory"),
    # a coupling a reader would only slightly feel is no coupling
    (True, CouplingVerdict(coupled=True, shift="slight", carrier="one ledger"),
     2, "advisory"),
    # clean screens never reach the confirmation
    (False, None, 0, None),
])
def test_run_cluster_gate_screen_then_confirm(flag, confirm, n_confirm, outcome):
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

    ks, fails = qc.run_cluster_gate(_C(), _pairs(), GL, workers=2)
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
    _ks, (f,) = qc.run_cluster_gate(_C(), [host], GL, workers=1)
    assert f["advisory"] and f["host_pair"] and f["nodes"] == ["b1", "u1"]
    assert f["strands"] == ["b1", "b1->hypothesis/gate"]
    assert calls == ["qc_cluster"]             # no confirmation calls
    a = "b2"
    _ks, (f,) = qc.run_cluster_gate(_C(), [host], GL, workers=1)
    assert f["confirmed"] and not f.get("host_pair")
    assert calls.count("qc_coupling") == 1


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
            return CouplingVerdict(coupled=True, shift="clear", carrier="one archive",
                                   note="same archive vouches twice")
        # a cluster finding names a shared thing: a passage edit
        if kind in ("annotate_repair", "annotate_edit"):
            fb.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph,
                       log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=pipeline.MOCK_TOPIC)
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
    _links, reach, anc, _conj = qc._evidence_geometry(props, G_gf)
    assert "b1" not in reach["u1"] and "b1" not in reach["u2"]
    assert "u1" not in anc["b1"] and "u2" not in anc["b1"]
    # u1's own chain is intact (u2 -> u1), and u1 is upstream of the
    # attacked edge's target, so sharing its subject stays a chain exemption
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


@pytest.mark.parametrize("script, outcome, n_calls", [
    ([(False, ["b1", "u1"])] * 2, "confirmed", 2),
    ([(False, ["b1", "u1"]), (True, []), (True, [])], "advisory", 3),
    ([(True, [])], None, 1),
    # a dependent vote naming fewer than two listed ids is a misapplication
    ([(False, ["u1"])], None, 1),
], ids=["confirmed", "split-advisory", "independent", "misapplied"])
def test_gate_family_votes(script, outcome, n_calls):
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


def test_run_gate_family_gate_keys_and_only():
    c, _calls = _judge_gf([(True, [])] * 9)
    ks, fails = qc.run_gate_family_gate(c, G_gf, BASE, workers=2)
    assert ks == [("b1", "hypothesis")] and fails == []
    ks2, _ = qc.run_gate_family_gate(c, G_gf, BASE, workers=2, only=set())
    assert ks2 == []
    # a family with an unannotated member is skipped, not crashed
    gl = {k: v for k, v in BASE.items() if k != "u1"}
    ks3, _ = qc.run_gate_family_gate(c, G_gf, gl, workers=2)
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

    ks, fails = qc.run_restatement_gate(LLMClient(mock=stub), GRAPH,
                                        glossary, workers=4)
    n_all = len(GRAPH["edges"])
    assert len(ks) == n_all == len(seen) and fails == []
    # every edge is causal: the restatement rubric throughout
    assert not any("CONSTITUTIVE link" in s for s, _ in seen)
    e0 = GRAPH["edges"][0]
    key = (e0["source"], e0["target"])
    seen.clear()
    ks, _ = qc.run_restatement_gate(LLMClient(mock=stub), GRAPH, glossary,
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


@pytest.mark.parametrize("edge, answers, halves", [
    (EDGE, ("ordinary", "ordinary"), []),
    (EDGE, ("far-fetched", "ordinary"), ["true"]),          # X all but forces Y
    (EDGE, ("ordinary", "impossible"), ["false"]),          # Y needs X by its words
    (EDGE, ("impossible", "far fetched"), ["true", "false"]),
    ({**EDGE, "up": 12.0}, ("impossible", "ordinary"), []),  # a dramatic link may be certain
    ({**EDGE, "up": 1.0, "down": 1.0}, ("impossible", "impossible"), []),  # no direction
])
def test_entailed_halves(edge, answers, halves):
    v = RestatementVerdict(restatement=False, combination_a=answers[0],
                           combination_b=answers[1])
    assert [h["half"] for h in qc.entailed_halves(edge, v)] == halves


def test_entailment_needs_confirmation_on_the_same_half():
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
    entry — never to its strand's territory (user, 2026-10-27)."""
    from types import SimpleNamespace

    from nl_wrapper import decoration
    d = SimpleNamespace(planned={"n4": "the Pier 9 outturn book"})
    line = decoration.Decoration.terr(d, "n4")
    assert line.startswith(
        " Stay with this claim's planned material: 'the Pier 9 outturn book'")
    # a drifted text goes back to its material; it leaves the material only
    # for a problem in the material itself (s145 opus-29-oct)
    assert "drifted from it, go back to it" in line
    assert "a problem in the material itself" in line
    assert decoration.Decoration.terr(d, "n9") == ""


def test_entailment_rewrites_the_narrated_claim_keeping_its_facts():
    f = {"kind": "entailed", "source": "n0", "target": "n15", "note": "n",
         "halves": [{"half": "true", "combination": "X holds, and Y does not."}]}
    ((key, kind, line),) = _route_restatement(_D, f)
    assert key == ("prop", "n15") and kind == "entailed:n0"
    assert "the cause holds and the outcome still fails" in line
    assert "Keep your claim's facts" in line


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
    from nl_wrapper import decoration

    class D:
        graph, gate_texts, evidence_texts = GRAPH_lc, {}, {}
        relations = {("a", "b"): "Should the cause hold, no ground exists, "
                                 "mildly. Should it not, weakly."}
    assert qc.NECESSITY_BLOCKING is True
    assert len(decoration._necessity(D, "failure")) == 1
    assert decoration._necessity(D, "warning") == []
    monkeypatch.setattr(qc, "NECESSITY_BLOCKING", False)
    assert decoration._necessity(D, "failure") == []
    assert len(decoration._necessity(D, "warning")) == 1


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


SEED142 = ROOT / "runs" / "gen20-s142" / "gen-142.causal-graph.json"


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
    linked = _graph({"target": "w", "sources": ["a", "b", "c"], "operator": "or"},
                    edges=[("a", "c"), ("c", "b")])
    probs = pf_core.definition_problems(linked)
    assert {tuple(p["parts"]) for p in probs} == {("a", "c"), ("c", "b"), ("a", "b")}
    no_op = _graph({"target": "w", "sources": ["H", "a"]})          # a noisy join
    assert pf_core.definition_problems(no_op) == []


def _pf():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")


def test_generator_skips_unwritable_definitions(tmp_path):
    _pf()
    sys.path.insert(0, str(ROOT / "tools"))
    import generate_cg
    spec = generate_cg.make_spec("medium", {
        "structures": [{"n": 1, "m": 1, "size": 7}, {"n": 2, "m": 0, "size": 5},
                       {"n": 0, "m": 2, "size": 7}],
        "definitional_leak_range": [0.0, 0.0], "gate_prob": 0.4})
    # seed 26 under pf 1.5 draws two linked parts (pf now keeps the
    # hypothesis out of every definition itself; seed 142 drew that before)
    logs = []
    assert generate_cg.generate_documents([26], spec, tmp_path / "f",
                                          log=logs.append) == []
    assert "definitions:" in logs[0] and "are linked" in logs[0]
    (path,) = generate_cg.generate_documents([26], spec, tmp_path / "k",
                                             log=logs.append,
                                             filter_definitions=False)
    assert generate_cg.definition_filter(path.read_text())


def test_effect_side_or_whole_is_told_its_own_rule():
    """Regression (r3): an effect-side OR whole was told 'ALL of them'.
    The same seed-142 run warns about, and records, its unwritable
    definition."""
    _pf()
    if not SEED142.is_file():
        pytest.skip("the seed-142 input is a local run file")
    from nl_wrapper import pipeline
    doc = SEED142.read_text()
    base = pipeline.oracle_mock(doc)
    lines, logs = [], []

    def stub(kind, schema, system, user):
        if kind.startswith("annotate"):
            lines.extend(ln.strip() for ln in user.splitlines()
                         if "definitional claim" in ln.lower()
                         or "JOINT effect" in ln)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, qc=False,
                       log=lambda *a, **k: logs.append(" ".join(map(str, a))),
                       seed_topic=pipeline.MOCK_TOPIC)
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


def test_r3_phase_a_prompt_rulings():
    """Ruling (r3 review plan, phase A, 2026-10-15): AND parts are
    NECESSARY and OR parts SUFFICIENT conditions, in condition language,
    each prompt carrying only its own operator; the constituent texts'
    gate judges leaks only; claims never presuppose another claim's
    objects and never report opinions."""
    assert "NECESSARY condition" in annotate._part_role("and")
    assert "SUFFICIENT condition" in annotate._part_role("or")
    for op, own, other in (("and", "NECESSARY", "SUFFICIENT"),
                           ("or", "SUFFICIENT", "NECESSARY")):
        w = reasons.constituent_system(op)
        assert own in w and other not in w and "CONDITION LANGUAGE" in w
        g = qc.definition_gate_system(op)
        assert own in g and other not in g
        assert ("ONLY WHEN this part is true" in g) == (op == "and")
        assert ("WHENEVER this part is true" in g) == (op == "or")
        assert "CONVERSE" in g and "most ordinary circumstance" not in g
        c = qc.constituent_gate_system(op)       # the texts' gate: leaks only
        assert "ATOMIC" in c and "not_necessary" not in c and "OVERLAPS" not in c
    assert "LEAK" in reasons.constituent_system("and", 0.01)
    assert "LEAK" not in reasons.constituent_system("and", 0.0)
    rules = annotate.SYSTEM_RULES
    assert "Never PRESUPPOSE an object or event that another claim introduces" in rules
    assert "ANY combination of the case's claims" in rules
    assert "BELIEVE, SAY, AGREE, SUSPECT" in rules


PARTS = {"b": "The waiver was signed", "c": "The levee held"}


def _verdicts(*calls, seen=None):
    """Each call: (parts answered "no" — DefinitionPart — or [], overlaps)."""
    seq = iter(calls)

    def stub(kind, schema, system, user):
        assert kind == "qc_definition"
        if seen is not None:
            seen.append(user)
        m, o = next(seq)
        return DefinitionVerdict(parts=m, overlaps=o)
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
    (f,) = _check(([m], []), ([m], []), op="or")
    assert f["misfits"][0]["kind"] == "not_sufficient"
    o = PartOverlap(a="c", b="b", carrier="one cargo shortfall", note="two readouts")
    (f,) = _check(([], [o]), ([], [o]))
    assert f["kind"] == "part_overlap" and f["confirmed"]
    assert f["overlaps"][0]["parts"] == ["b", "c"]
    assert f["overlaps"][0]["carrier"] == "one cargo shortfall"
    blank = PartOverlap(a="b", b="c", carrier=" ")
    assert _check(([], [blank])) == []


def test_designed_overlap_is_named_to_the_judge():
    """Two parts that stem from one upstream claim may share it: the judge
    is told so, and flags only a carrier beyond it."""
    graph = {"nodes": [{"id": i} for i in ("u", "b", "c", "w")],
             "edges": [{"source": "u", "target": "b"}, {"source": "u", "target": "c"}],
             "conjunctions": [{"target": "w", "sources": ["b", "c"], "operator": "and"}]}
    shared, linked = qc.part_geometry(graph, ["b", "c"])
    assert shared == {("b", "c"): ["u"]} and linked == []
    seen = []
    gl = {"u": "A storm struck the coast", **PARTS, "w": "The claim"}
    qc.run_definition_gate(LLMClient(mock=_verdicts(([], []), seen=seen)), graph, gl,
                           workers=1, prime=False)
    assert 'Parts b and c both stem from u ("A storm struck the coast")' in seen[0]
    # parts with no shared ancestor get no allowance
    bare = {**graph, "edges": []}
    assert qc.part_geometry(bare, ["b", "c"]) == ({}, [])


class _D_def:
    claims = {"b": "c1", "c": "c1", "w": "c1"}
    glossary = {"b": "The waiver was signed", "c": "The levee held", "w": "The claim stood"}

    @staticmethod
    def repair_pick(nodes):
        return sorted(nodes)[-1]

    @staticmethod
    def terr(nid):
        return ""


def test_overlap_rewrites_the_later_part_keeping_the_designed_share():
    f = {"kind": "part_overlap", "whole": "w", "operator": "and",
         "overlaps": [{"parts": ["b", "c"], "carrier": "one shortfall", "note": "n",
                       "shared_upstream": ["u"]}]}
    ((key, kind, line),) = _route_definition(_D_def, f)
    assert key == ("prop", "c") and kind == "overlap:b"
    assert "change only that shared thing" in line and "through u is by design" in line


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
         "slots": [{"node_id": "a1", "entry": "sA1", "if_false": "not a1"}]},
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
    assert "ARGUMENTATIVE" not in topic_select.ENTRY_AUDIT_SYSTEM
    calls = {"branches": []}

    def stub(kind, schema, system, user):
        if kind == "plan_isolation":
            from nl_wrapper.schemas import IsolationVerdict
            return IsolationVerdict()
        if kind == "subtopic_audit":
            return SubtopicAudit(reasoning="", argumentative=[
                ArgumentativeEntry(strand="a1", entry="sA1", note="a conclusion")])
        if kind == "topic":
            raise AssertionError("bank topic expected")
        calls["branches"].append(user)
        return _plan()

    topic = topic_select.select_topic(
        LLMClient(mock=stub), G_def,
        seed_topic={"hypothesis": "rc", "world": "w", "tone": "t"})
    assert len(calls["branches"]) == 1                     # no replan
    assert topic.subtopic_argumentative == [] and not topic.slot_notes


# ── from test_repair_memory.py ─────────────────────────────────────────────────────
# Repair follow-ups from the r2 lighthouse run (2026-10-14):
#
# - the variety net no longer counts a name an observation takes from its
#   own claim ("Leith") as a source vouching twice;
# - cluster findings name their partner claim, and each QC phase's repair
#   memory (`decoration.Ratchet`) starts from its first judge pass's
#   findings, so a repair that trades one coupling for another is reverted
#   and repaired against both; every finding on one item feeds its one
#   repair.

@pytest.mark.parametrize("src, own, want", [
    # a name an observation takes from its own claim is not a source …
    ({"a/evidence": "The examiner's index for all Leith branches lists no such holder",
      "b/evidence": "An audit at the Leith shipping office found inked folio numbers"},
     None, ["leith"]),
    ({"a/evidence": "The examiner's index for all Leith branches lists no such holder",
      "b/evidence": "An audit at the Leith shipping office found inked folio numbers"},
     {"a/evidence": ["A savings account opened at Leith took deposits"],
      "b/evidence": ["A Leith shipping office issued discharge books"]}, []),
    # … but only phrases whose every content word is the claim's own are
    # exempt: the 'Leith Shipping Office' cited by two claims that name only
    # Leith is still one source attesting twice
    ({"a/evidence": "A clerk at the Leith Shipping Office counted the deposits",
      "b/evidence": "A clerk at the Leith Shipping Office found inked folios"},
     {"a/evidence": ["An account opened at Leith took wages"],
      "b/evidence": ["Discharge books were issued at Leith on oath"]},
     ["leith shipping office"]),
])
def test_named_sources_ignore_the_entrys_own_claim(src, own, want):
    kw = {"own_texts": own} if own is not None else {}
    hit = [f for f in qc.blurb_variety(src, **kw) if f["kind"] == "named_source"]
    assert [f["phrase"] for f in hit] == want


class _D_rm:
    claims = {"n4": "c4", "n5": "c1", "n2": "c1"}
    glossary = {"n4": "runnel", "n5": "inspection", "n2": "tarpaulin"}

    @staticmethod
    def repair_pick(nodes):
        return "n4" if "n4" in nodes else nodes[-1]

    @staticmethod
    def terr(nid):
        return ""


def test_cluster_kinds_name_the_partner():
    f = {"nodes": ["n5", "n4"], "strands": ["n1", "g"], "note": "x", "carrier": "c"}
    (key, kind, _), = decoration._route_cluster(_D_rm, f)
    assert key == ("prop", "n4") and kind == "cluster:n5"


def test_ratchet_reverts_a_trade_back_and_carries_both_notes():
    """Round 1: n4 (v1) coupled with n5, repaired to v2. Round 2: v2 coupled
    with n2 — a trade; the phase's memory reverts to v1 and the repair is
    asked to avoid both."""
    r = decoration.Ratchet()
    r.begin_round({("prop", "n4")})
    assert r.observe(("prop", "n4"), "cluster:n5", "- n5 line", "v1") is False
    r.begin_round({("prop", "n4")})
    assert r.observe(("prop", "n4"), "cluster:n2", "- n2 line", "v2") is True
    assert r.baseline(("prop", "n4")) == "v1"
    fb = "\n".join(r.feedback(("prop", "n4")))
    assert "n5 line" in fb and "n2 line" in fb and "MULTIPLE" in fb
    # the same kind again is no trade, and an item a pass stops flagging
    # leaves the ledger
    assert r.observe(("prop", "n4"), "cluster:n5", "- n5 again", "v2") is False
    r.begin_round(set())
    assert r._items == {}


def test_every_check_that_flags_an_item_feeds_its_one_repair():
    """Two findings on one item in one round — two checks, or one check on
    two partners — both reach the repair, as plain lines (no revert
    happened, so no "reverted" header)."""
    r = decoration.Ratchet()
    key = ("prop", "n4")
    r.begin_round({key})
    assert r.observe(key, "restatement:n5", "- restates n5", "v1") is False
    assert r.observe(key, "restatement:n6", "- restates n6", "v1") is False
    assert r.observe(key, "cluster:n2", "- coupled with n2", "v1") is False
    fb = r.feedback(key)
    assert fb == ["- restates n5", "- restates n6", "- coupled with n2"]



def test_cause_order_strength_is_the_documents_band():
    """The higher band of a link's two q-corrected factors (what the
    document shows), never the odds ratio up/down (2^w): s145's n9 is
    faint, n1 substantial and n12 moderate."""
    from nl_wrapper import qc
    band = {name: qc.link_strength_band({"up": up, "down": down})
            for name, up, down in (("n9", 1.3662, 0.7319), ("n1", 3.4897, 0.2866),
                                   ("n12", 3.3278, 0.3005))}
    assert band == {"n9": 0, "n1": 3, "n12": 2}


def test_a_misfit_the_parts_cannot_fix_rewrites_the_whole_too():
    """s145, four runs: rewriting only the part written last never moved a
    whole written as a comparison split across its parts. A not-necessary
    or not-settled misfit now rewrites the whole (with the option-B
    instruction) as well as the part; the hypothesis is never rewritten."""
    from types import SimpleNamespace

    from nl_wrapper.decoration import _route_misfit
    d = SimpleNamespace(claims={"w": "c1", "a": "c1", "b": "c1"},
                        glossary={"w": "W", "a": "A", "b": "B"},
                        parts_of={"w": ["a", "b"]}, hyp_id="h",
                        terr=lambda n: "",
                        repair_pick=lambda ns: sorted(ns)[-1],
                        nrole=lambda p, t: (p, t, "the whole it is a part of"))
    f = {"whole": "w", "operator": "and", "misfits": [
        {"part": "a", "kind": "not_necessary", "note": "another valve"},
        {"part": "*", "kind": "not_settled", "note": "both hold, still fails"},
        {"part": "b", "kind": "contradicts", "note": "x"}]}
    routed = [(item, kind) for item, kind, _l in _route_misfit(d, f)]
    assert (("prop", "w"), "definition_whole:a:not_necessary") in routed
    assert (("prop", "w"), "definition_whole:*:not_settled") in routed
    assert (("prop", "a"), "definition:a:not_necessary") in routed
    assert (("prop", "b"), "definition:*:not_settled") in routed
    # a contradiction is the part's own problem: the whole is not rewritten
    assert (("prop", "w"), "definition_whole:b:contradicts") not in routed
    line = next(ln for item, _k, ln in _route_misfit(d, f) if item == ("prop", "w"))
    assert "could be revealed false" in line
    # a whole that is the hypothesis is never rewritten
    d.hyp_id = "w"
    assert all(item != ("prop", "w") for item, _k, _l in _route_misfit(d, f))


def test_a_part_rewritten_with_its_whole_fits_the_new_wording():
    """s145 opus-29-oct (both topics): a part repaired in the same group as
    its whole was told the whole's JUDGED wording — gone by the time the part
    was written — and rewrote itself against it, off its planned material.
    Its line now points at the whole's new wording and keeps the part as it
    is when it fits; the whole's line names the parts' planned material. A
    part whose whole is not rewritten keeps the quoting line (that whole's
    text is current)."""
    from types import SimpleNamespace

    from nl_wrapper.decoration import _route_misfit
    d = SimpleNamespace(claims={"w": "c1", "a": "c1", "b": "c1"},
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
    lines = {(item, kind): ln for item, kind, ln in _route_misfit(d, f)}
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
    assert "the deed's £20,000" in part and "does not bind what you assert" in part
    assert "keep its subject" in part and "adding no further condition" in part
    or_lines = {k: ln for _i, k, ln in _route_misfit(d, {**f, "operator": "or"})}
    assert "CLOSED set of kinds" in or_lines["definition_whole:a:not_necessary"]
    assert "its own one kind" in or_lines["definition:a:not_necessary"]
    # a contradiction is no whole-level misfit: the member nrole picks (here
    # the whole) gets the quoting line, naming the part — still current,
    # as the whole is rewritten first
    assert "its part b ('B')" in lines[(("prop", "w"), "definition:b:contradicts")]
    # the hypothesis as the whole: nothing is rewritten with it, so the part
    # lines quote its (current) wording
    d.hyp_id = "w"
    lines = {(item, kind): ln for item, kind, ln in _route_misfit(d, f)}
    assert "OLD WHOLE" in lines[(("prop", "b"), "definition:*:not_settled")]


def test_a_whole_is_repaired_before_its_parts():
    """On the effect side the call order writes a definition's parts before
    its whole; a repair puts the whole first, so a part rewritten with it
    sees its new wording. Unflagged nodes are not repaired."""
    from nl_wrapper import annotate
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
    for a in ("H", "A1", "B", "C2", "E2", "G1", "K"):
        held, _below, targets = ctx[a]
        got = gaps(a, held, targets)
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


def test_check_isolation_confirmed_advisory_and_invalid_links():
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


def test_run_isolation_gate_covers_every_claim_with_targets():
    c, calls = _iso_client([[]] * 20)
    keys, fails = qc.run_isolation_gate(c, G_iso, GL_iso, 2)
    assert set(keys) == set(qc.isolation_contexts(G_iso)) == set(GL_iso)
    assert fails == [] and len(calls) == len(keys)
    keys, _f = qc.run_isolation_gate(c, G_iso, GL_iso, 2, only={"a"})
    assert keys == ["a"]
    row = next(g for g in decoration.GATES if g.name == "isolation")
    assert row.report_key == "isolation_gate" and row.advisory
    assert "isolation_gate" in decoration.QC_GATES


def test_isolation_route_rewrites_the_carrier_never_held_or_hypothesis():
    from types import SimpleNamespace

    from nl_wrapper.decoration import KEEP, _route_isolation
    d = SimpleNamespace(claims={n: "c1" for n in GL_iso if n != "H"},
                        glossary=GL_iso, hyp_id="H", terr=lambda n: "")

    def routed(node, held, links):
        f = {"node": node, "held": held, "links": links}
        return [(item, kind) for item, kind, _l in _route_isolation(d, f)]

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
    line = _route_isolation(d, {"node": "a", "held": ["H"],
                                "links": [link("c", "a")]})[0][2]
    assert "with whether H holds already known (either way)" in line
    assert "'wages'" in line and "a payoff" in line and KEEP in line


def test_annotation_rule_say_nothing_beyond_your_causes():
    assert "SAY NOTHING BEYOND YOUR CAUSES" in annotate.combined_system_prompt()


def test_isolation_rejudges_a_claim_when_any_ancestor_changes():
    """The ancestor rule: a pair with one claim an ancestor of the other is
    judged only in the descendant's call, so the descendant is re-judged
    when ANY ancestor's text changes — a grandparent included — and not
    when an unrelated claim changes."""
    from types import SimpleNamespace

    from nl_wrapper import decoration, qc
    graph = {"nodes": [{"id": n} for n in ("g", "p", "a", "x")],
             "edges": [{"source": "g", "target": "p"},
                       {"source": "p", "target": "a"}]}
    anc = qc.isolation_ancestors(graph)
    assert anc["a"] == ["g", "p"] and anc["x"] == []
    row = next(g for g in decoration.GATES if g.name == "isolation")
    d = SimpleNamespace(iso_anc=anc)
    gl = {"g": "G", "p": "P", "a": "A", "x": "X"}
    before = row.fp(d, "a", gl)
    assert row.fp(d, "a", {**gl, "g": "G rewritten"}) != before   # grandparent
    assert row.fp(d, "a", {**gl, "x": "X rewritten"}) == before   # unrelated


def test_isolation_rejudges_a_claim_when_a_linked_partner_changes():
    """s145 opus-29-oct, Pier 9: n15's advisory quoted an n13 three rewrites
    old — the two are neither upstream of the other, so each is judged from
    both sides, and n15's finding survived n13's rewrite. The partners a
    claim's latest judgment linked it to are part of its fingerprint; a
    gate error leaves the recorded partners as they were."""
    from types import SimpleNamespace

    from nl_wrapper import decoration, qc
    graph = {"nodes": [{"id": n} for n in ("a", "b", "x")], "edges": []}
    d = SimpleNamespace(iso_anc=qc.isolation_ancestors(graph), iso_partners={},
                        iso_ctx={}, graph=graph, workers=1)
    row = next(g for g in decoration.GATES if g.name == "isolation")
    gl = {"a": "A", "b": "B", "x": "X"}
    calls = iter([(["a", "x"], [{"node": "a", "links": [{"other": "b"}]}]),
                  (["a"], [{"node": "a", "kind": "gate_error"}])])
    orig = qc.run_isolation_gate
    qc.run_isolation_gate = lambda *a, **k: next(calls)
    try:
        decoration._run_isolation(d, None, gl, None, False)
        assert d.iso_partners == {"a": ["b"], "x": []}
        before = row.fp(d, "a", gl)
        assert row.fp(d, "a", {**gl, "b": "B rewritten"}) != before   # partner
        assert row.fp(d, "x", {**gl, "b": "B rewritten"}) == row.fp(d, "x", gl)
        decoration._run_isolation(d, None, gl, None, False)
        assert d.iso_partners["a"] == ["b"]                            # kept
    finally:
        qc.run_isolation_gate = orig


def test_a_shared_invention_on_a_link_stays():
    """s145 opus-29-oct, Pier 9: told to replace a shared institution with
    "a new one", the gate on the tally society's rule swapped the tally
    society for the Marrowgate weighers, and bound nothing on its link. The
    line now keeps whatever the claim shares with a claim it is linked to —
    for a gate, the ends of the link it gates."""
    from types import SimpleNamespace

    from nl_wrapper import decoration
    d = SimpleNamespace(linked_of={"n11": ["n10", "n8"]},
                        gate_keys=[("n11", "n10", "n8")])
    line = decoration.shared_invention(d, "n11")
    assert line.startswith(decoration.SHARED_INVENTION)
    assert "linked to (n10, n8 — for a gate, the cause and outcome" in line
    assert "belongs to the link and stays" in line
    d.gate_keys = []
    assert "for a gate" not in decoration.shared_invention(d, "n11")
    assert decoration.shared_invention(d, "n9") == decoration.SHARED_INVENTION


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


def test_edit_plan_fixes_a_pair_judged_from_both_sides_once():
    """n13's call put the carrier in n18, n18's call in n13: one finding,
    a split — the claim fewer verdicts read (n18) changes, n13 does not."""
    side_a = EP.Fix("pair:n13|n18", [_opt("n18"), _opt("n13")],
                    frozenset({_P("n13"), _P("n18"), _P("n0")}),
                    {frozenset({_P("n18")}): 1})
    side_b = EP.Fix("pair:n13|n18", [_opt("n13"), _opt("n18")],
                    frozenset({_P("n13"), _P("n18"), _P("n15")}),
                    {frozenset({_P("n13")}): 2})
    plan = _planner(blast={"n13": 9, "n18": 3}).plan([side_a, side_b])
    assert plan.accepted == {"pair:n13|n18": frozenset({_P("n18")})}
    assert [k for k, _kind, _l in plan.items] == [_P("n18")]


def test_edit_plan_follows_a_unanimous_carrier():
    """Every judgment put the carrier in n12: only n12 may change, however
    cheap n9 is."""
    fx = EP.Fix("pair:n12|n9", [_opt("n9"), _opt("n12")],
                frozenset({_P("n9"), _P("n12")}), {frozenset({_P("n12")}): 3})
    plan = _planner(blast={"n12": 9, "n9": 0}).plan([fx])
    assert plan.accepted["pair:n12|n9"] == frozenset({_P("n12")})


def test_edit_plan_covers_with_the_fewest_changed_claims():
    """A claim two findings could each be fixed in takes both."""
    f1 = EP.Fix("pair:a|b", [_opt("a", "pair:b"), _opt("b", "pair:a")],
                frozenset({_P("a"), _P("b")}))
    f2 = EP.Fix("pair:b|c", [_opt("c", "pair:b"), _opt("b", "pair:c")],
                frozenset({_P("b"), _P("c")}))
    plan = _planner().plan([f1, f2])
    assert set(plan.accepted.values()) == {frozenset({_P("b")})}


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
    assert line == ("- line for a Also flagged by the cluster check: "
                    "coupled through 'one archive'.")


def test_edit_plan_never_changes_a_text_another_finding_holds():
    """Pier 9 round 1: n4 is rewritten (restatement), so n3's isolation
    finding — judged with n4 held — waits a round; a deferral costs no
    attempt."""
    n4 = EP.Fix("restatement:n4", [_opt("n4", "not_produced:n0")],
                frozenset({_P("n0"), _P("n4")}))
    n3 = EP.Fix("pair:n0|n3", [_opt("n3")],
                frozenset({_P("n3"), _P("n0"), _P("n1"), _P("n4")}))
    pl = _planner(depth={"n4": 1, "n3": 4})
    plan = pl.plan([n4, n3])
    assert list(plan.accepted) == ["restatement:n4"]
    assert plan.deferred == ["pair:n0|n3"]
    pl.record(plan)
    assert pl.attempts["pair:n0|n3"] == 0
    assert pl.unattempted([n3]) == {"pair:n0|n3"}


def test_edit_plan_lets_a_deferred_finding_go_first_next_round():
    """n4 is flagged every round: without aging n3's finding would wait
    forever. Deferred once, it goes first, and n4 waits instead."""
    n4 = EP.Fix("restatement:n4", [_opt("n4", "not_produced:n0")],
                frozenset({_P("n0"), _P("n4")}))
    n3 = EP.Fix("pair:n0|n3", [_opt("n3")],
                frozenset({_P("n3"), _P("n0"), _P("n1"), _P("n4")}))
    pl = _planner(depth={"n4": 1, "n3": 4})
    assert pl.plan([n4, n3]).deferred == ["pair:n0|n3"]
    plan = pl.plan([n4, n3])
    assert list(plan.accepted) == ["pair:n0|n3"]
    assert plan.deferred == ["restatement:n4"]


def test_edit_plan_takes_an_alternative_before_deferring():
    """The preferred claim is held by an accepted fix: the other claim of
    the pair is changed instead of waiting."""
    up = EP.Fix("restatement:p", [_opt("p", "restatement:q")],
                frozenset({_P("p"), _P("q")}))
    pair = EP.Fix("pair:a|q", [_opt("q"), _opt("a")],
                  frozenset({_P("a"), _P("q")}))
    plan = _planner(depth={"p": 0, "q": 1, "a": 2}).plan([up, pair])
    assert plan.accepted["pair:a|q"] == frozenset({_P("a")})
    assert not plan.deferred


def test_edit_plan_never_changes_a_claim_no_finding_blames():
    """Only claims the round's findings blame are eligible: an alternative
    on a clean claim is dropped, and a finding left with none is reported,
    never repaired elsewhere."""
    fx = EP.Fix("pair:a|b", [_opt("clean"), _opt("a")], frozenset({_P("a")}))
    plan = _planner().plan([fx], eligible={_P("a"), _P("b")})
    assert plan.accepted["pair:a|b"] == frozenset({_P("a")})
    only_clean = EP.Fix("x", [_opt("clean")], frozenset())
    plan = _planner().plan([only_clean], eligible={_P("a")})
    assert not plan.items and plan.ineligible == ["x"]


def test_implicated_claims_leave_out_what_a_judgment_held():
    from types import SimpleNamespace

    from nl_wrapper.decoration import implicated
    d = SimpleNamespace(glossary={n: n for n in ("a", "b", "c", "w", "p", "q")},
                        parts_of={"w": ("p", "q")})
    assert implicated(d, {"node": "a", "held": ["b"],
                          "links": [{"other": "c"}]}) == {"a", "c"}
    assert implicated(d, {"whole": "w", "misfits": []}) == {"w", "p", "q"}


def test_fixes_from_an_isolation_finding():
    """One fix per linked pair, keyed by the pair; alternatives carrier
    first, never a held claim or the hypothesis; one pair kind."""
    from types import SimpleNamespace

    from nl_wrapper.decoration import _fixes_isolation
    d = SimpleNamespace(claims={n: "c" for n in ("a", "b", "c")}, hyp_id="H",
                        glossary={"a": "the ledger was kept in the shed",
                                  "b": "B", "c": "C", "H": "H"},
                        terr=lambda n: "")
    f = {"node": "a", "held": ["b"], "links": [
        {"other": "c", "inference": "i", "carrier": "kept in the shed",
         "carrier_in": "a", "votes": {"a": 2, "c": 1}},
        {"other": "H", "inference": "i", "carrier": "ledger", "carrier_in": "H"}]}
    fx = {x.fid: x for x in _fixes_isolation(d, f)}
    assert set(fx) == {"pair:a|c", "pair:H|a"}
    ac = fx["pair:a|c"]
    assert [EP.targets(o) for o in ac.options] == [frozenset({_P("a")}),
                                                   frozenset({_P("c")})]
    assert [o[0][1] for o in ac.options] == ["pair:c", "pair:a"]
    assert ac.votes == {frozenset({_P("a")}): 2, frozenset({_P("c")}): 1}
    assert ac.context == frozenset({_P("a"), _P("b"), _P("c")})
    assert [EP.targets(o) for o in fx["pair:H|a"].options] == [
        frozenset({_P("a")})]


def test_isolation_verdict_counts_where_each_judgment_put_the_carrier():
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
    answers = iter([("a", "c"), ("c", "c")])     # 1st: in a; 2nd: in c

    class _C:
        def structured(self, kind, schema, system, user):
            where, _ = next(answers)
            return IsolationVerdict(links=[IsolationLink(
                other="c", inference="i", carrier="w", carrier_in=where)])

    out = qc.check_isolation(_C(), "a", {"a": "A w", "c": "C w"}, [], [], ["c"],
                             system="s")
    assert out[0]["links"][0]["votes"] == {"a": 1, "c": 1}


def test_ratchet_pairs_are_one_family_and_feed_back_only_live_partners():
    r = decoration.Ratchet()
    key = ("prop", "n12")
    r.begin_round({key})
    r.observe(key, "pair:n8", "- n8 line", "v1")
    r.begin_round({key})
    # a new partner after a rewrite is no trade, whichever check raised it
    assert r.observe(key, "pair:n9", "- n9 line", "v2") is False
    assert r.observe(key, "isolation:n7", "- n7 line", "v2") is False
    assert r.feedback(key) == ["- n9 line", "- n7 line"]
    # a deferred finding's line is held back
    r2 = decoration.Ratchet()
    r2.begin_round({key})
    r2.observe(key, "pair:n9", "- n9 line", "v1")
    r2.observe(key, "restatement:n3", "- n3 line", "v1")
    assert r2.feedback(key, exclude={"restatement:n3"}) == ["- n9 line"]
    assert r2.kinds(key) == ["pair:n9", "restatement:n3"]


@pytest.mark.parametrize("edits, want", [
    ([("money-lender Hessel", "bailiff of the lessor")],
     "A broker acting for the bailiff of the lessor entered the goods"),
    ([("Hessel", "x"), ("goods", "furniture")],
     "A broker acting for the money-lender x entered the furniture"),
    ([("Hesel", "x")], "not in the current text"),
    ([("e", "x")], "more than once"),
    ([("A broker acting for the money-lender Hessel", "Someone")],
     "characters"),
    ([("acting for", "x"), ("for the", "y")], "overlap"),
    ([], "no edits"),
])
def test_passage_edits_change_only_the_quoted_words(edits, want):
    cur = "A broker acting for the money-lender Hessel entered the goods"
    new, err = annotate.apply_passage_edits(cur, edits)
    assert (new == want) if new is not None else (want in err), (new, err)


def _example_graph():
    return json.loads((Path(__file__).resolve().parent.parent /
                       "examples" / "example-graph.json").read_text())


def test_pipeline_defers_a_finding_whose_held_claim_changes_then_gives_it_the_extra_round(
        monkeypatch):
    """node-10's isolation finding is fixed in round 1; node-9's — judged
    with node-10 held — waits. At the claim cap (1 round) it is still
    flagged and never attempted, so the phase grants ONE extra round for
    it. Each passage edit sees only its own claim's lines, and no claim a
    finding does not blame changes. (The claim-level isolation gate is
    measure-only by default; here it drives repairs.)"""
    monkeypatch.setattr(decoration, "MEASURE_ONLY_GATES", set())
    graph = _example_graph()
    base = pipeline.oracle_mock(graph)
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
            return IsolationVerdict()
        if kind == "annotate_edit":
            nid = re.search(r"proposition for (\S+) currently", user).group(1)
            edits[nid] = user.split("A quality check flagged words in it:", 1)[1]
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph, qc_rounds=(2, 1, 1),
                       log=lambda *a, **k: None, seed_topic=pipeline.MOCK_TOPIC)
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
    assert "your proposition for node-10" in edits["node-10"]
    assert "your proposition for node-9" not in edits["node-10"]
    assert "your proposition for node-9" in edits["node-9"]
    assert "your proposition for node-10" not in edits["node-9"]
    # every claim no finding blamed kept its annotated text
    for nid, text in res["glossary"].items():
        if nid not in ("node-10", "node-9", "hypothesis"):
            assert text == f"claim {nid} holds", (nid, text)


def test_failed_passage_edit_falls_back_and_an_unclearing_one_escalates(monkeypatch):
    """node-10's passage edits fail validation both tries: the same round
    rewrites it whole (counted as a fallback). node-16's edit goes through
    but the finding stays: next round it is rewritten whole (escalated)."""
    monkeypatch.setattr(decoration, "MEASURE_ONLY_GATES", set())
    graph = _example_graph()
    base = pipeline.oracle_mock(graph)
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
            return IsolationVerdict()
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
                       log=lambda *a, **k: None, seed_topic=pipeline.MOCK_TOPIC)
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
    base = pipeline.oracle_mock(graph)
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
    calls = {"iso": 0, "repairs": 0}

    def stub(kind, schema, system, user):
        if kind == "qc_isolation":
            calls["iso"] += 1
            if "under test, node-10:" in user.split("\n", 1)[0]:
                return IsolationVerdict(links=[IsolationLink(
                    other="node-13", inference="i", carrier="holds",
                    carrier_in="node-10")])
            return IsolationVerdict()
        if kind in ("annotate_edit", "annotate_repair"):
            calls["repairs"] += 1
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph, log=lambda *a, **k: None,
                       seed_topic=pipeline.MOCK_TOPIC)
    gate = res["qc"]["final"]["isolation_gate"]
    assert gate["remaining"] == [] and calls["repairs"] == 0
    (adv,) = gate["advisory"]
    assert adv["measure_only"] and adv["node"] == "node-10"
    assert res["qc"]["final"]["issues"] == 0
    # one call per claim, plus the flag's confirming judgment
    assert calls["iso"] == len(qc.isolation_contexts(graph)) + 1


# ── plan fidelity, measure only (2026-10-29) ────────────────────────────────
# s145 opus-29-oct traced most review findings to claims that had left their
# planned material; one judgment per claim measures that drift.

def test_plan_fidelity_flags_a_claim_that_left_its_planned_fact():
    from nl_wrapper import decoration, qc
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import PlanFidelityVerdict
    seen = []
    gone = PlanFidelityVerdict(verdict="departed", note="another body",
                               changed=["the institution: the tally clerks' "
                                        "society -> the Marrowgate weighers"])
    verdicts = iter([gone, gone])

    def stub(kind, schema, system, user):
        seen.append((kind, user))
        return next(verdicts)
    f = qc.check_plan_fidelity(LLMClient(mock=stub), "n11",
                               "the tally clerks' society's rule",
                               "the Marrowgate weighers' rule", "no such rule")
    assert f["confirmed"] and f["kind"] == "departed"
    assert f["changed"][0].startswith("the institution:")
    assert seen[0][0] == "qc_plan_fidelity" and "(if it fails:" in seen[0][1]
    # a kept fact (same or adjusted) is no finding; one judgment
    seen.clear()
    verdicts = iter([PlanFidelityVerdict(verdict="adjusted")])
    assert qc.check_plan_fidelity(LLMClient(mock=stub), "n2", "£20,000",
                                  "£20,000 or more") is None
    assert len(seen) == 1
    # unconfirmed: advisory
    verdicts = iter([gone, PlanFidelityVerdict(), PlanFidelityVerdict()])
    f = qc.check_plan_fidelity(LLMClient(mock=stub), "n2", "a", "b")
    assert f["advisory"] and "NOT confirmed" in f["note"]
    # measured, never repaired; judged again when the claim or entry changes
    row = next(g for g in decoration.GATES if g.name == "plan_fidelity")
    assert "plan_fidelity" in decoration.MEASURE_ONLY_GATES
    assert row.route(None, f) == []
    from types import SimpleNamespace
    d = SimpleNamespace(planned={"n2": "a"})
    assert row.fp(d, "n2", {"n2": "b"}) != row.fp(d, "n2", {"n2": "b2"})


def test_isolation_partners_survive_a_checkpoint():
    """The partners a claim's latest isolation judgment linked it to are part
    of its fingerprint; they are checkpointed beside the fingerprints, so a
    resume does not re-judge every claim that had a finding."""
    import json

    from nl_wrapper import pipeline
    from nl_wrapper.schemas import Topic
    topic = Topic(hypothesis="h", world="w", tone="t", branch_hints=[])
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ck.json"
        pipeline._write_checkpoint(path, "claims:1", topic, False, {}, {}, {},
                                   extras={"iso_partners": {"n15": ["n13"]},
                                           "judged": {"isolation": {"n15": ("A", ())}}})
        ck = json.loads(path.read_text())
    extras = pipeline._checkpoint_extras(ck)
    assert extras["iso_partners"] == {"n15": ["n13"]}
    assert extras["judged"]["isolation"]["n15"] == ("A", ())
    assert pipeline._checkpoint_extras({})["iso_partners"] == {}


def test_plan_fidelity_is_on_by_default_and_can_be_turned_off():
    """One call per planned claim, judged once at the end of the claim
    phase: on by default (user, 2026-10-29); off, it covers nothing
    (coverage never reports it unjudged)."""
    import inspect
    from types import SimpleNamespace

    from nl_wrapper import decoration, pipeline
    row = next(g for g in decoration.GATES if g.name == "plan_fidelity")
    off = SimpleNamespace(planned={"n2": "a"}, plan_fidelity=False)
    assert not row.enabled(off) and row.universe(off, {"n2": "b"}) == set()
    on = SimpleNamespace(planned={"n2": "a"}, plan_fidelity=True)
    assert row.enabled(on) and row.universe(on, {"n2": "b"}) == {"n2"}
    assert inspect.signature(decoration.Decoration).parameters["plan_fidelity"].default is True
    assert inspect.signature(pipeline.run).parameters["plan_fidelity"].default is True


def test_gates_that_never_repair_judge_once_at_the_end_of_their_phase():
    """Measure-only and advisory-only gates (isolation, plan fidelity,
    cause order) are judged once per phase, on the final claims, however
    many passes the phase takes: the Pier 9 full run (opus-29-oct) spent 94
    isolation calls re-judging claims whose verdicts were then replaced."""
    from collections import Counter

    from nl_wrapper import decoration, pipeline
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import RestatementVerdict
    assert all(decoration.end_of_phase(n) for n in ("isolation", "plan_fidelity", "cause_order"))
    assert not decoration.end_of_phase("cluster")
    graph = _example_graph()
    base = pipeline.oracle_mock(graph)
    seen, held, flags = Counter(), {}, []

    def stub(kind, schema, system, user):
        seen[(kind, held["client"]._context)] += 1
        # the first restatement judgment and its confirmation flag: a
        # confirmed finding, so the claim phase repairs and judges again
        if kind == "qc_restatement" and len(flags) < 2:
            flags.append(1)
            return RestatementVerdict(restatement=True, note="reworded")
        return base(kind=kind, schema=schema, system=system, user=user)
    held["client"] = LLMClient(mock=stub)
    res = pipeline.run(held["client"], graph, qc_rounds=(1, 1, 1), log=lambda *a, **k: None,
                       seed_topic=pipeline.MOCK_TOPIC)
    contexts = {c for (_k, c) in seen if c.startswith("claims:")}
    assert "claims:2" in contexts, contexts                # repaired, judged again
    for kind in ("qc_isolation", "qc_plan_fidelity"):
        where = {c for (k, c) in seen if k == kind}
        assert where == {"claims:end"}, (kind, where)
    end = res["qc"]["claims"]["rounds"][-1]["end_of_phase"]
    assert {"isolation", "plan_fidelity"} <= set(end["checks"])
    assert "isolation_gate" in res["qc"]["final"]


def test_two_claims_that_cannot_both_hold_get_one_repair_round(monkeypatch):
    """The isolation gate measures and never repairs — except two claims
    that CANNOT BOTH HOLD (s437 review, C2: a proxy poll with no station on
    the day beside boxes carted from the polling-day hall): after the claim
    phase's end-of-phase judgment they get one repair round, one more pass
    re-judges what changed, and what still excludes ships unresolved."""
    from nl_wrapper import decoration, pipeline
    from nl_wrapper import qc as qc_checks
    from nl_wrapper.client import LLMClient
    graph = _example_graph()
    calls, picked = [], {}
    real = qc_checks.run_isolation_gate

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
    monkeypatch.setattr(qc_checks, "run_isolation_gate", fake)
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(graph)), graph,
                       qc_rounds=(1, 1, 1), log=lambda *a, **k: None,
                       seed_topic=pipeline.MOCK_TOPIC)
    rounds = res["qc"]["claims"]["rounds"]
    ex = [r for r in rounds if r.get("exclusion_round")]
    assert len(ex) == 1 and ex[0]["plan"]["targets"], ex
    assert len(calls) == 2 and picked["a"] in calls[1]       # re-judged after the repair
    assert res["qc"]["final"]["isolation_gate"]["remaining"] == []
    # measure-only otherwise: a confirmed link that does not exclude is an advisory
    f = {"check": "isolation_gate", "node": "a", "confirmed": True,
         "links": [{"other": "b", "excludes": False}, {"other": "c", "excludes": True}]}
    adv, = [x for x in decoration._measure_only(f) if x.get("advisory")]
    exc, = [x for x in decoration._measure_only(f) if x.get("kind") == "exclusion"]
    assert [x["other"] for x in adv["links"]] == ["b"] and adv["measure_only"]
    assert [x["other"] for x in exc["links"]] == ["c"] and "cannot both hold" in exc["note"]
    assert real is not fake


def test_cannot_both_hold_needs_most_of_the_judgments():
    """`excludes` stands on a link when most judgments taken say so — one
    judgment's word is not enough, as for the link itself."""
    from nl_wrapper import qc as qc_checks
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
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
        out = qc_checks.check_isolation(LLMClient(mock=stub), "a", gl, [], [], ["b"],
                                        system="s", hyp_id="H")
        assert out and out[0]["links"][0]["excludes"] is want, (answers, out)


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


def test_the_coupling_judge_asks_for_words_in_both_claims_and_a_clear_shift():
    """A shared condition must be stated or implied in both claims (never one
    the judge supplies), shared wording is no carrier, and only a clear
    shift counts — in the confirming judgment and in the screen."""
    for prompt in (qc.COUPLING_GATE_SYSTEM, qc.coupling_system("unrelated"),
                   qc.STRAND_SCREEN_SYSTEM):
        assert "state or plainly imply" in prompt and "in the words of EACH claim" in prompt \
            or "name the words in EACH claim" in prompt
        assert "UNSTATED" not in prompt and "LATENT" not in prompt
        assert "scope word or unit" in prompt
    assert 'shift = "clear"' in qc.COUPLING_GATE_SYSTEM
    assert "CLEARLY move" in qc.STRAND_SCREEN_SYSTEM


def test_the_gate_alone_check_measures_written_gates_and_never_repairs():
    """Stage 2's gate-alone check: judged once, at the end of the claim
    phase, on every gated link's written claims; a flag is a measure-only
    advisory on the gate (no repair call), an issue of kind gate_alone in
    the outsider file."""
    import re

    from nl_wrapper import causal_graph, issues, pipeline
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import GateAloneJudgment
    doc = (Path(__file__).resolve().parent.parent / "examples"
           / "showcase-20.causal-graph.json").read_text()
    base = pipeline.oracle_mock(doc)
    asked, kinds = [], []

    def stub(kind, schema, system, user):
        kinds.append(kind)
        if kind == "qc_gate_alone":
            gate = re.search(r"G \(the gate\): “(.*?)”", user).group(1)
            asked.append(gate)
            alone = gate == asked[0]                 # the first gate, every vote
            return GateAloneJudgment(acts_alone=alone, words=gate[:20] if alone else "",
                                     reason="it moves the outcome by itself" if alone else "no")
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, qc_rounds=1, log=lambda *a, **k: None,
                       seed_topic=pipeline.MOCK_TOPIC)
    q = res["qc"]
    n_links = sum(len(v) for v in qc.gated_outcomes(
        causal_graph.skeleton(causal_graph.load(doc))).values())
    assert q["pass-1"]["gate_alone_gate"]["checked"] == n_links >= 2
    adv = q["final"]["gate_alone_gate"]["advisory"]
    assert len(adv) == 1 and adv[0]["measure_only"] and adv[0]["gate"]
    assert not q["final"]["gate_alone_gate"]["remaining"]
    assert "annotate_repair" not in kinds and "annotate_edit" not in kinds
    found = issues.pipeline_issues(res["document"], q)["issues"]
    (gi,) = [i for i in found if i["kind"] == "gate_alone"]
    assert gi["status"] == "known"
