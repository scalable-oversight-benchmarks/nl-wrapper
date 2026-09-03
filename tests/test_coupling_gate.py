"""The cross-strand coupling gate: `coupling_candidates` (the deterministic
anchor pre-filter with the upstream-connectivity exemptions) and
`check_coupling` (the best-of-N judged pass). Offline, no API — judge votes
are stubbed."""
from nl_wrapper import qc
from nl_wrapper.schemas import CouplingVerdict

# hypothesis <- a1 <- a2 ; hypothesis <- b1 <- b2 : two strands meeting at hypothesis
EDGES = [{"source": "a1", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
         {"source": "a2", "target": "a1", "etype": "defeas", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "etype": "defeas", "lr": 0.3},
         {"source": "b2", "target": "b1", "etype": "defeas", "lr": 2.0}]
G = {"nodes": [], "edges": EDGES}

BASE = {"hypothesis": "the hypothesis",
        "a1": "the northern granary reported a shortfall in 1904",
        "a2": "a dockhand saw grain barges leave upriver at night",
        "b1": "a customs seal on the east gate was found broken",
        "b2": "the mayor's travel diary places him abroad that spring"}


def _gl(**over):
    gl = dict(BASE)
    gl.update(over)
    return gl


def _pairs(gl, g=G):
    return {(c["a"], c["b"]): c for c in
            qc.coupling_candidates(gl, g, "hypothesis")}


def test_cross_strand_shared_entity_is_candidate():
    got = _pairs(_gl(a2="the Karvel Ledger lists a forty-mark payment",
                     b2="an audit of the Karvel Ledger found missing pages"))
    assert set(got) == {("a2", "b2")}
    assert got[("a2", "b2")]["meet"] == "hypothesis"
    assert "karvel ledger" in got[("a2", "b2")]["signal"]


def test_chain_and_shared_upstream_exempt():
    # chain: a2 -> a1 share an entity — never a candidate
    assert _pairs(_gl(a2="the Karvel Ledger lists a payment",
                      a1="the Karvel Ledger was seized in April")) == {}
    # shared upstream: d1 feeds both a2 and b2 — exempt
    edges = EDGES + [
        {"source": "d1", "target": "a2", "etype": "defeas", "lr": 2.0},
        {"source": "d1", "target": "b2", "etype": "defeas", "lr": 2.0}]
    gl = _gl(a2="the Karvel Ledger lists a forty-mark payment",
             b2="an audit of the Karvel Ledger found missing pages",
             d1="a clerk resigned from the counting house that winter")
    assert _pairs(gl, {"nodes": [], "edges": edges}) == {}


def test_both_dated_pair_is_candidate_without_shared_anchors():
    # a2 and b2 pin their events to the calendar; no shared entity,
    # window, or vocabulary — the dated-pair signal alone qualifies them
    got = _pairs(_gl(a2="a dockhand unloaded grain barges upriver in "
                        "March 1904",
                     b2="the mayor's travel diary places him in Ostend "
                        "through October"))
    assert ("a2", "b2") in got
    assert got[("a2", "b2")]["signal"].startswith("dated events")
    # one dated side alone is not a signal
    got = _pairs(_gl(a2="a dockhand unloaded grain barges upriver in "
                        "March 1904"))
    assert ("a2", "b2") not in got
    # geometry still rules: a dated chain pair (a2 -> a1) never qualifies
    got = _pairs(_gl(a1="the granary reported a shortfall in June 1904",
                     a2="a dockhand unloaded grain barges in March 1904"))
    assert ("a1", "a2") not in got and ("a2", "a1") not in got


def test_direct_coparents_exempt():
    # a1 and b1 are both the hypothesis's sources: the co-parent gate's jurisdiction
    got = _pairs(_gl(a1="the Karvel Ledger reported a shortfall in 1904",
                     b1="a Karvel Ledger page on the east gate was torn"))
    assert ("a1", "b1") not in got


def test_token_overlap_triggers_without_entity():
    got = _pairs(_gl(
        a2="hybrid males reached adulthood with shrunken testes intact",
        b2="necropsied hybrid males carried shrunken testes each season"))
    assert ("a2", "b2") in got
    assert "shared" in got[("a2", "b2")]["signal"]


def test_meet_is_nearest_join_not_hypothesis():
    # c1 and c2 both hang under a1 via separate mid nodes -> meet at a1
    edges = EDGES + [
        {"source": "m1", "target": "a1", "etype": "defeas", "lr": 2.0},
        {"source": "c1", "target": "m1", "etype": "defeas", "lr": 2.0},
        {"source": "c2", "target": "a2", "etype": "defeas", "lr": 2.0}]
    gl = _gl(m1="a harbormaster logged the tide tables that month",
             c1="the Karvel Ledger lists a forty-mark payment",
             c2="an audit of the Karvel Ledger found missing pages")
    got = _pairs(gl, {"nodes": [], "edges": edges})
    assert got[("c1", "c2")]["meet"] == "a1"


class _StubClient:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.calls = 0

    def structured(self, **_kw):
        v = self.verdicts[self.calls % len(self.verdicts)]
        self.calls += 1
        return v


def test_dated_pairs_run_screen_then_full_votes():
    from nl_wrapper.schemas import TemporalScreen
    gl = _gl(a2="a dockhand unloaded grain barges upriver in March 1904",
             b2="the mayor's travel diary places him in Ostend through "
                "October")
    calls = {"screen": [], "full": 0}

    class _C:
        def structured(self, *, kind, schema, system, user):
            if kind == "qc_dated":
                calls["screen"].append(user)
                # only a2's own screen flags its partner: one end
                # flagging suffices to escalate the pair
                flag = "dockhand" in user.split("\n")[0]
                return TemporalScreen(reasoning="",
                                      coupled=["b2"] if flag else [])
            assert kind == "qc_coupling"
            calls["full"] += 1
            return CouplingVerdict(coupled=True, carrier="the harvest",
                                   note="the March landing supplied the "
                                        "October voyage")

    ks, fails = qc.run_coupling_gate(_C(), G, gl, workers=2)
    assert ("a2", "b2") in ks
    # a1 ("1904"), a2, b2 are all dated -> one screen call per node
    assert len(calls["screen"]) == 3
    assert calls["full"] == 3                 # best-of-3 on the one pair
    assert [f["nodes"] for f in fails] == [["a2", "b2"]]
    assert fails[0]["carrier"] == "the harvest"


def test_dated_screen_clear_skips_full_votes():
    from nl_wrapper.schemas import TemporalScreen
    gl = _gl(a2="a dockhand unloaded grain barges upriver in March 1904",
             b2="the mayor's travel diary places him in Ostend through "
                "October")

    class _C:
        def structured(self, *, kind, schema, system, user):
            assert kind == "qc_dated"         # never reaches qc_coupling
            return TemporalScreen(reasoning="", coupled=[])

    ks, fails = qc.run_coupling_gate(_C(), G, gl, workers=2)
    # the pair still counts as CHECKED (its screens ran) with no failure
    assert ("a2", "b2") in ks and fails == []


def test_check_coupling_majority_flags():
    c = _StubClient([CouplingVerdict(coupled=True, carrier="one ledger",
                                     note="same ledger vouches twice")])
    f = qc.check_coupling(c, "a2", "prop a", "b2", "prop b", "meet prop")
    assert f and f["nodes"] == ["a2", "b2"]
    assert f["carrier"] == "one ledger"
    assert f["votes"] == {"coupled": 3, "uncoupled": 0}


def test_check_coupling_minority_and_carrierless_pass():
    # 1 coupled vote of 3 -> pass
    c = _StubClient([CouplingVerdict(coupled=True, carrier="x"),
                     CouplingVerdict(coupled=False),
                     CouplingVerdict(coupled=False)])
    assert qc.check_coupling(c, "a", "p", "b", "q", "m") is None
    # coupled votes that cannot name a carrier are discarded -> pass
    c = _StubClient([CouplingVerdict(coupled=True, carrier="  ")])
    assert qc.check_coupling(c, "a", "p", "b", "q", "m") is None
