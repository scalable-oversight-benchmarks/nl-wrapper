"""ONE band of factor tolerance for every factor gate (qc.FACTOR_BIN_TOL,
ruling 2026-10-13: two bands let a report of LR+ 2.55 whose text read
like 8-9 pass). For each of the edge gate (entries, the implied-odds-ratio
backup, the magnitude confirm), the gate-text gate and the evidence gate on
a report on file: a judgment one band from gold passes, two bands fails.
The unknown-outcome evidence path keeps its own `tol` on the two row
probabilities. Offline.

The factor bands (calibration.FACTOR_BINS, re-cut 2026-10-14), by index:
0 faint <1.37, 1 weak <2.12, 2 moderate <3.46, 3 substantial <5.02,
4 powerful <7.94, 5 dramatic <15.81, 6 overwhelming."""
from nl_wrapper import qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import (
    EvidenceEstimate,
    EvidenceFactorEstimate,
    FactorEstimate,
)

FIRM_UP, FIRM_DOWN = 6.3, 1 / 6.3        # both entries "powerful" (band 4)
#: a two-band miss both ways whose implied ratio 6.25 ("powerful") is two
#: bands from gold's 39.7 ("overwhelming") too, so the backup cannot rescue it
MISS_UP, MISS_DOWN = 2.5, 0.4
EDGE = {"source": "s", "target": "t"}
TEXT = "Should the cause hold, r. Should it not, r2."


def _seq(kind, seq):
    """A client whose `kind` judgments follow `seq` (one schema per call)."""
    calls = []

    want = kind

    def stub(kind, schema, system, user):
        if kind == "qc_gate_effect":        # the gate-text gate's change
            from nl_wrapper.schemas import GateEffectVerdict  # question: a pass
            return GateEffectVerdict(change="", mechanism_fits=True)
        assert kind == want
        calls.append(user)
        return seq[min(len(calls), len(seq)) - 1]
    return LLMClient(mock=stub), calls


def test_tolerance_is_one_band():
    assert qc.FACTOR_BIN_TOL == 1


def test_factor_verdict_one_band_passes_two_bands_fails():
    assert qc._factor_verdict(4.0, FIRM_UP) == (None, None)        # substantial
    assert qc._factor_verdict(10.0, FIRM_UP) == (None, None)       # dramatic
    kind, note = qc._factor_verdict(3.0, FIRM_UP)                  # moderate
    assert kind == "magnitude" and "2 bands" in note
    kind, _ = qc._factor_verdict(25.0, FIRM_UP)                    # overwhelming
    assert kind == "magnitude"
    # the reviewed miss: gold LR+ 2.55 ("moderate") read as 8.5 ("dramatic")
    assert qc._factor_verdict(8.5, 2.55)[0] == "magnitude"
    assert qc._factor_verdict(4.0, 2.55) == (None, None)


# ── edge gate ────────────────────────────────────────────────────────────

def test_edge_gate_one_band_miss_passes():
    c, calls = _seq("qc_factors", [FactorEstimate(up=4.0, down=0.25)])
    assert qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN) is None
    assert len(calls) == 1                     # no confirm on a pass


def test_edge_gate_two_band_miss_fails_confirmed():
    c, calls = _seq("qc_factors", [FactorEstimate(up=MISS_UP, down=MISS_DOWN)])
    f = qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN)
    assert len(calls) == 2                     # flag + independent confirm
    assert f["kind"] == "magnitude" and f.get("confirmed") is True


def test_edge_gate_odds_ratio_backup_is_one_band():
    # both entries two bands off (overwhelming / moderate vs powerful /
    # powerful) but the implied odds ratio 25/0.3 = 83 lands gold's 39.7
    # band ("overwhelming"): pass
    c, _ = _seq("qc_factors", [FactorEstimate(up=25.0, down=0.3)])
    assert qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN) is None
    # entries two bands off and the ratio 2.5/0.4 = 6.25 ("powerful") two
    # bands below gold's 39.7: the backup does not rescue it
    c, _ = _seq("qc_factors", [FactorEstimate(up=MISS_UP, down=MISS_DOWN)])
    f = qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN)
    assert f["kind"] == "magnitude" and f.get("confirmed") is True


def test_edge_gate_confirm_judged_at_one_band():
    # first judgment two bands off; the confirm one band off -> advisory
    c, _ = _seq("qc_factors", [FactorEstimate(up=MISS_UP, down=MISS_DOWN),
                               FactorEstimate(up=4.0, down=0.25)])
    f = qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN)
    assert f["kind"] == "magnitude" and f["advisory"] is True


# ── gate-text gate ───────────────────────────────────────────────────────

GATE_GRAPH = {"edges": [{"source": "s", "target": "t", "up": 2.0, "down": 0.5}],
              "gates": [{"node": "g", "source": "s", "target": "t",
                         "up": FIRM_UP, "down": FIRM_DOWN}]}
GATE_GL = {"g": "G holds", "s": "S holds", "t": "T holds"}
GATE_TEXTS = {("g", "s", "t"): {"text": TEXT}}


def _gate_text(seq):
    c, calls = _seq("qc_factors", seq)
    keys, fails = qc.run_gate_text_gate(c, GATE_GRAPH, GATE_GL, GATE_TEXTS,
                                        workers=1, prime=False)
    assert keys == [("g", "s", "t")]
    assert all("Established gate" in u for u in calls)
    return fails


def test_gate_text_gate_one_band_miss_passes():
    assert _gate_text([FactorEstimate(up=10.0, down=1 / 10)]) == []


def test_gate_text_gate_two_band_miss_fails():
    # "moderate" both ways vs gold "powerful"; the implied ratio 6.25
    # ("powerful") is two bands from gold's 39.7 ("overwhelming") too
    fails = _gate_text([FactorEstimate(up=MISS_UP, down=MISS_DOWN)])
    assert len(fails) == 1
    assert fails[0]["check"] == "gate_text_gate" and fails[0]["gate"] == "g"
    assert fails[0]["kind"] == "magnitude" and fails[0].get("confirmed")


# ── evidence gate (a report on file) ─────────────────────────────────────

def _evidence(factor_seq, gold=3.0):
    c, calls = _seq("qc_evidence",
                    [EvidenceFactorEstimate(factor=f) for f in factor_seq])
    f = qc.check_evidence(c, "n", "claim n holds", "obs. Given this, effect.",
                          0.9, 0.3, observed=True, factor=gold)
    return f, calls


def test_evidence_gate_one_band_miss_passes():
    f, calls = _evidence([4.5])        # gold 3.0 "moderate", read "substantial"
    assert f is None and len(calls) == 1


def test_evidence_gate_two_band_miss_fails():
    f, calls = _evidence([8.5])        # read "dramatic": the reviewed v31 miss
    assert len(calls) == 2             # the miss, then its confirmation
    assert f["kind"] == "magnitude" and f["graded_factor"] == 8.5 and f["confirmed"]


def test_unknown_outcome_evidence_keeps_row_tolerance():
    # observed=None: the two row probabilities within tol=0.2, untouched
    c, _ = _seq("qc_evidence", [EvidenceEstimate(p_if=0.75, p_if_not=0.45)])
    assert qc.check_evidence(c, "n", "claim", "text", 0.9, 0.3,
                             observed=None, factor=None) is None
    c, _ = _seq("qc_evidence", [EvidenceEstimate(p_if=0.6, p_if_not=0.3)])
    f = qc.check_evidence(c, "n", "claim", "text", 0.9, 0.3,
                          observed=None, factor=None)
    assert f is not None and f["graded_p_if"] == 0.6
