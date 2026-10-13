"""ONE band of factor tolerance for every factor gate (qc.FACTOR_BIN_TOL,
ruling 2026-10-13: two bands let a "noticeable" report whose text read
"firm" pass). For each of the edge gate (entries, the implied-odds-ratio
backup, the magnitude confirm), the gate-text gate and the evidence gate on
a report on file: a judgment one band from gold passes, two bands fails.
The unknown-outcome evidence path keeps its own `tol` on the two row
probabilities. Offline.

The provisional factor bands (calibration.FACTOR_BINS), by index:
0 faint <1.61, 1 weak <2.45, 2 noticeable <3.87, 3 moderate <6.32,
4 firm <9.80, 5 strong <18.97, 6 compelling."""
from nl_wrapper import qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import (
    EvidenceEstimate,
    EvidenceFactorEstimate,
    FactorEstimate,
)

FIRM_UP, FIRM_DOWN = 9.0, 1 / 9          # both entries "firm" (band 4)
EDGE = {"source": "s", "target": "t"}
TEXT = "Should the cause hold, r. Should it not, r2."


def _seq(kind, seq):
    """A client whose `kind` judgments follow `seq` (one schema per call)."""
    calls = []

    want = kind

    def stub(kind, schema, system, user):
        assert kind == want
        calls.append(user)
        return seq[min(len(calls), len(seq)) - 1]
    return LLMClient(mock=stub), calls


def test_tolerance_is_one_band():
    assert qc.FACTOR_BIN_TOL == 1


def test_factor_verdict_one_band_passes_two_bands_fails():
    assert qc._factor_verdict(5.0, FIRM_UP) == (None, None)        # moderate
    assert qc._factor_verdict(12.0, FIRM_UP) == (None, None)       # strong
    kind, note = qc._factor_verdict(3.0, FIRM_UP)                  # noticeable
    assert kind == "magnitude" and "2 bands" in note
    kind, _ = qc._factor_verdict(30.0, FIRM_UP)                    # compelling
    assert kind == "magnitude"
    # the reviewed miss: gold LR+ 2.55 ("noticeable") read as "firm"
    assert qc._factor_verdict(8.5, 2.55)[0] == "magnitude"
    assert qc._factor_verdict(5.0, 2.55) == (None, None)


# ── edge gate ────────────────────────────────────────────────────────────

def test_edge_gate_one_band_miss_passes():
    c, calls = _seq("qc_factors", [FactorEstimate(up=5.0, down=0.2)])
    assert qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN) is None
    assert len(calls) == 1                     # no confirm on a pass


def test_edge_gate_two_band_miss_fails_confirmed():
    c, calls = _seq("qc_factors", [FactorEstimate(up=3.0, down=1 / 3)])
    f = qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN)
    assert len(calls) == 2                     # flag + independent confirm
    assert f["kind"] == "magnitude" and f.get("confirmed") is True


def test_edge_gate_odds_ratio_backup_is_one_band():
    # both entries two bands off (compelling / noticeable vs firm / firm)
    # but the implied odds ratio 20/0.3 = 67 lands gold's 81 band: pass
    c, _ = _seq("qc_factors", [FactorEstimate(up=20.0, down=0.3)])
    assert qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN) is None
    # entries two bands off and the ratio 3/0.4 = 7.5 ("firm") two bands
    # below gold's 81 ("compelling"): the backup does not rescue it
    c, _ = _seq("qc_factors", [FactorEstimate(up=3.0, down=0.4)])
    f = qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN)
    assert f["kind"] == "magnitude" and f.get("confirmed") is True


def test_edge_gate_confirm_judged_at_one_band():
    # first judgment two bands off; the confirm one band off -> advisory
    c, _ = _seq("qc_factors", [FactorEstimate(up=3.0, down=1 / 3),
                               FactorEstimate(up=5.0, down=0.2)])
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
    assert _gate_text([FactorEstimate(up=12.0, down=1 / 12)]) == []


def test_gate_text_gate_two_band_miss_fails():
    # "noticeable" both ways vs gold "firm"; the implied ratio 9 ("firm")
    # is two bands from gold's 81 ("compelling") too
    fails = _gate_text([FactorEstimate(up=3.0, down=1 / 3)])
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
    f, calls = _evidence([5.0])        # gold 3.0 "noticeable", read "moderate"
    assert f is None and len(calls) == 1


def test_evidence_gate_two_band_miss_fails():
    f, calls = _evidence([8.5])        # read "firm": the reviewed v31 miss
    assert len(calls) == qc.EVIDENCE_VOTES
    assert f["kind"] == "magnitude" and f["graded_factor"] == 8.5


def test_unknown_outcome_evidence_keeps_row_tolerance():
    # observed=None: the two row probabilities within tol=0.2, untouched
    c, _ = _seq("qc_evidence", [EvidenceEstimate(p_if=0.75, p_if_not=0.45)])
    assert qc.check_evidence(c, "n", "claim", "text", 0.9, 0.3,
                             observed=None, factor=None) is None
    c, _ = _seq("qc_evidence", [EvidenceEstimate(p_if=0.6, p_if_not=0.3)])
    f = qc.check_evidence(c, "n", "claim", "text", 0.9, 0.3,
                          observed=None, factor=None)
    assert f is not None and f["graded_p_if"] == 0.6
