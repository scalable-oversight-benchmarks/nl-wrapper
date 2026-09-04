"""The undercut gate: in the BN an undercutter on the S -> T edge is a
co-parent, with S, of the latent splice node (X = S AND NOT U; X -> T —
see probability-flow's aspic lowering), so the family {S} + undercutters
must be MARGINALLY independent. Covers the geometry fix (U is a directed
ancestor of T only — no (U, S) link), the head-pair anchor exemptions,
and the judged gate. Offline, no API — judge votes are stubbed."""
import threading

from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import IndependenceVerdict

# hypothesis <- a1 <- a2 ; hypothesis <- b1 <- b2 ; the b1 -> hypothesis edge is undercut
# by u1, which carries its own evidence u2
EDGES = [{"source": "a1", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
         {"source": "a2", "target": "a1", "etype": "defeas", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "etype": "defeas", "lr": 0.3,
          "undercutter_id": "u1"},
         {"source": "b2", "target": "b1", "etype": "defeas", "lr": 2.0},
         {"source": "u2", "target": "u1", "etype": "defeas", "lr": 2.0}]
G = {"nodes": [], "edges": EDGES}

BASE = {"hypothesis": "the hypothesis",
        "a1": "the northern granary reported a shortfall in 1904",
        "a2": "a dockhand saw grain barges leave upriver at night",
        "b1": "a customs seal on the east gate was found broken",
        "b2": "the mayor's travel diary places him abroad that spring",
        "u1": "the east gate was under repair and stood open all week",
        "u2": "a mason's invoice bills five days of work at the east gate"}


def _gl(**over):
    gl = dict(BASE)
    gl.update(over)
    return gl


# ── structure helpers ──────────────────────────────────────────────────────

def test_undercut_families_and_head_pairs():
    assert qc.undercut_families(G) == {("b1", "hypothesis"): ["u1"]}
    assert qc.undercut_head_pairs(G) == {frozenset(("b1", "u1"))}
    # plural field + two undercutters on one edge: co-undercutter pairs too
    g2 = {"nodes": [], "edges": [dict(EDGES[2], undercutter_id=None,
                                      undercutter_ids=["u1", "u3"])]}
    assert qc.undercut_families(g2) == {("b1", "hypothesis"): ["u1", "u3"]}
    assert qc.undercut_head_pairs(g2) == {frozenset(("b1", "u1")),
                                          frozenset(("b1", "u3")),
                                          frozenset(("u1", "u3"))}


def test_geometry_undercutter_upstream_of_target_only():
    # the splice makes u1 (and its evidence u2) ancestors of hypothesis, NOT of
    # b1 — u1 and b1 are co-parents of the latent collider
    props = {nid: p for nid, p in BASE.items() if nid != "hypothesis"}
    _links, reach, anc, _conj = qc._evidence_geometry(props, G)
    assert "b1" not in reach["u1"] and "b1" not in reach["u2"]
    assert "u1" not in anc["b1"] and "u2" not in anc["b1"]
    # and u1's own chain is intact: u2 -> u1, both upstream of the target
    assert "u1" in reach["u2"] and "u2" in anc["u1"]


# ── anchor nets: head pairs exempt, subtree pairs checked ──────────────────

def test_head_pair_exempt_from_anchor_nets():
    # the head must engage the attacked inference's machinery: sharing the
    # source's anchor is sanctioned — no variety flag, no coupling pair
    gl = _gl(b1="the Ostrel Assay reported tin in the north seam",
             u1="the Ostrel Assay was run on a contaminated sample")
    assert qc.prop_variety(gl, G, "hypothesis") == []
    cands = {(c["a"], c["b"]) for c in qc.coupling_candidates(gl, G, "hypothesis")}
    assert ("b1", "u1") not in cands


def test_uc_evidence_vs_source_evidence_is_candidate():
    # u2 (undercutter evidence) and b2 (source evidence) are BN-independent
    # — the old (uc, source) link wrongly chain-exempted them; now a shared
    # anchor makes the pair a coupling candidate meeting at hypothesis
    gl = _gl(b2="the Karvel Ledger lists a forty-mark payment for March",
             u2="an audit of the Karvel Ledger found three missing pages")
    got = {(c["a"], c["b"]): c for c in
           qc.coupling_candidates(gl, G, "hypothesis")}
    assert ("b2", "u2") in got
    assert got[("b2", "u2")]["meet"] == "hypothesis"


def test_uc_target_pair_stays_chain_exempt():
    # u1 -> (splice) -> hypothesis: the undercutter IS upstream of the attacked
    # edge's target, so sharing its subject stays a chain exemption
    props = {nid: p for nid, p in BASE.items() if nid != "hypothesis"}
    _links, reach, _anc, _conj = qc._evidence_geometry(props, G)
    assert "hypothesis" in reach["u1"]


# ── judged gate: voting (mirrors the co-parent gate's machinery) ─────────────

def _judge(script):
    calls = []
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        assert kind == "qc_undercut"
        with lock:
            idx = len(calls)
            calls.append(user)
        ind, off = script[idx]
        return IndependenceVerdict(independent=ind, offending=off,
                                   note="shared thing")
    return LLMClient(mock=stub), calls


def _check(script, votes=3):
    c, calls = _judge(script)
    f = qc.check_undercut_family(
        c, ("b1", "hypothesis"), BASE["b1"], BASE["hypothesis"],
        {"b1": BASE["b1"], "u1": BASE["u1"]}, votes=votes)
    return f, calls


def test_unanimous_dependent_flags():
    f, calls = _check([(False, ["b1", "u1"])] * 3)
    assert f and f["check"] == "undercut_gate"
    assert f["edge"] == ["b1", "hypothesis"]
    assert f["offending"] == ["b1", "u1"]
    assert f["votes"] == {"dependent": 3, "independent": 0}
    # the prompt frames the meet as the inference, not a third claim
    assert "put forward as a cause acting on" in calls[0]
    assert "(undercutter)" in calls[0]


def test_minority_dependent_passes():
    f, _ = _check([(False, ["b1", "u1"]), (True, []), (True, [])])
    assert f is None


def test_misapplied_vote_counts_independent():
    # a dependent vote naming fewer than two listed ids is a misapplication
    f, _ = _check([(False, ["u1"]), (False, ["hypothesis", "x"]),
                   (True, [])])
    assert f is None


def test_run_undercut_gate_keys_and_only():
    c, calls = _judge([(True, [])] * 9)
    ks, fails = qc.run_undercut_gate(c, G, BASE, workers=2)
    assert ks == [("b1", "hypothesis")] and fails == []
    ks2, _ = qc.run_undercut_gate(c, G, BASE, workers=2, only=set())
    assert ks2 == []
    # a family with an unannotated member is skipped, not crashed
    gl = {k: v for k, v in BASE.items() if k != "u1"}
    ks3, _ = qc.run_undercut_gate(c, G, gl, workers=2)
    assert ks3 == []


def test_rubric_scope():
    s = qc.UNDERCUT_GATE_SYSTEM
    assert "SANCTIONED OVERLAP" in s          # machinery sharing licensed
    assert "UNSETTLED" in s                   # marginal, not conditioned
    assert "NAME the carrier" in s            # no vague verdicts
    # the predicts-the-finding probe (27-aug audit: seed840 n22->hypothesis miss)
    assert "the undercutter ALONE" in s
    assert "shuttered and emptied" in s


# ── pipeline: gate flags -> the UNDERCUTTER is repaired, never the source ──

def test_pipeline_repairs_undercutter_and_reports():
    import json
    from pathlib import Path
    graph = json.loads((Path(__file__).resolve().parent.parent /
                        "examples" / "example-graph.json").read_text())
    base = pipeline.oracle_mock(graph)
    state = {"n": 0}
    fb_calls = []
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        if kind == "qc_undercut" and "node-5" in user:
            # the node-1 -> hypothesis family: first 3 votes dependent, every
            # later judgment (in-gate recheck, verification) independent
            with lock:
                state["n"] += 1
                n = state["n"]
            if n <= 3:
                return IndependenceVerdict(
                    independent=False, offending=["node-1", "node-5"],
                    note="both rest on the harbor ledger")
        if kind == "annotate_repair":
            fb_calls.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph,
                       log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["undercut_gate"]
    assert rep["checked"] == 2                 # two undercut edges
    assert len(rep["failures"]) == 1
    assert rep["failures"][0]["edge"] == ["node-1", "hypothesis"]
    assert rep["remaining"] == []
    # the repair targeted the UNDERCUTTER node-5; node-1 keeps its text
    uc_fb = [u for u in fb_calls
             if "corrected proposition for node-5 ONLY" in u]
    assert uc_fb and all("corrected proposition for node-1 ONLY" not in u
                         for u in fb_calls)
    assert res["qc"]["final"]["undercut_gate"]["remaining"] == []
    cov = res["qc"]["final"]["coverage"]["undercut_gate"]
    assert cov["items"] == 2 and cov["unjudged_final"] == []
