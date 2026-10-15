"""The pairwise coupling judge (`check_coupling`, best-of-N) — the cluster
gate's confirmer. Offline, no API — judge votes are stubbed."""
from nl_wrapper import qc
from nl_wrapper.schemas import CouplingVerdict


class _StubClient:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.calls = 0

    def structured(self, **_kw):
        v = self.verdicts[self.calls % len(self.verdicts)]
        self.calls += 1
        return v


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
