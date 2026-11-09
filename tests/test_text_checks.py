"""The text phase's judged checks: factors and their tolerance, gate effect
and gate text, starting credence, reports and observations, causal
direction, and the cross-claim checks.

Sections, one per former test file: test_gate_checks.py,
test_factor_tolerance.py, test_credence_and_unresolved.py,
test_observation_restatement.py, test_whole_case.py,
test_causal_direction.py, test_cross_claim_checks.py."""
import json

import pytest
from _kic9_pack import (
    KIC9_CLAIMS,
    KIC9_HYPOTHESIS,
    KIC9_OBSERVATIONS,
    KIC9_WORLD,
)
from _support import FakeView, scripted_client

from nl_wrapper import gating, pipeline, qc, reasons, stage2
from nl_wrapper.client import LLMClient
from nl_wrapper.document import unresolved_items
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock
from nl_wrapper.schemas import (
    BeyondClaim,
    CauseOrderVerdict,
    CausePair,
    CredenceEstimate,
    Entity,
    EntityConflict,
    EntityMention,
    EntityRegister,
    EvidenceFactorEstimate,
    EvidenceList,
    FactorEstimate,
    GateEffectVerdict,
    IndependenceVerdict,
    NodeEvidence,
    ObservationIndependence,
    RestatementVerdict,
    ScreeningVerdict,
)
from nl_wrapper.stage2 import (
    route_edge,
    route_entity_sources,
    route_gate_family,
    route_restatement,
)


def _failures(cases, check):
    """Run `check(*args)` on every `(id, args)` case; map the id of each case
    whose check fails (an assertion, or a `pytest.raises` that saw nothing)
    to what went wrong."""
    bad = {}
    for cid, args in cases:
        try:
            check(*args)
        except (AssertionError, pytest.fail.Exception) as e:
            bad[cid] = str(e)
    return bad


# ── from test_gate_checks.py ───────────────────────────────────────────────────────
# Gates (phase D of the r3 review plan, 2026-10-15; revised 2026-10-16): a
# gate and the cause it gates stay independent; a gate's mechanism must
# produce its effect (a faint reversal is a small tip, not a switch-off).

SOURCES = {"s": "The berth stood vacant", "u": "The rubric reserves the column"}


def _family(*votes):
    seq = iter(votes)

    def stub(kind, schema, system, user):
        ind, off = next(seq)
        return IndependenceVerdict(independent=ind, offending=off,
                                   note="a reserved column")
    return LLMClient(mock=stub)


def test_gate_family_judges_independence_and_nothing_else():
    """The gate vs its cause (either way: the gate alone must make the
    cause neither likelier nor less likely); never the gate vs the
    outcome read alone — a face-value reading, removed 2026-10-16."""
    f = qc.check_gate_family(_family(*[(False, ["s", "u"])] * 2), ("s", "t"),
                             SOURCES["s"], "t", SOURCES)
    assert f["offending"] == ["s", "u"] and "moving" not in f
    assert qc.check_gate_family(_family((True, [])), ("s", "t"), SOURCES["s"],
                                "t", SOURCES) is None
    flat = " ".join(qc.GATE_FAMILY_SYSTEM.split())
    assert "by itself, make the cause more or less likely" in flat
    assert "THE GATE ALONE AND THE OUTCOME" not in flat and "moving" not in flat


class _D:
    claims = {"u": "c4", "s": "c1"}
    glossary = {"t": "Initials stand in the column"}
    graph = {"edges": []}

    @staticmethod
    def repair_rest(nodes):
        return [n for n in nodes if n != "s"]

    @staticmethod
    def terr(nid):
        return ""


def test_dependent_gate_is_rewritten_never_the_source():
    f = {"edge": ["s", "t"], "offending": ["s", "u"], "note": "n"}
    ((key, kind, _line),) = route_gate_family(_D, f)
    assert key == ("prop", "u") and kind.startswith("gate_family:")


def test_mechanism_lines():
    rev = gating.mechanism_line("reversed", 1.36, 0.73, 0.65, 1.53)
    assert "only faintly" in rev and "switch-off, not a reversal" in rev
    # G9 T-09: a weak reversal is told its own band's word; no line hands
    # the writer another band's word or a near-certainty phrase
    weak = gating.mechanism_line("reversed", 1.6, 0.6, 0.3, 3.0)
    assert "only weakly" in weak
    for line in (rev, weak, gating.mechanism_line("weakened", 1.04, 0.96, 2.1, 0.48)):
        assert "SLIGHTLY" not in line and "dramatic" not in line
        assert not qc.necessity_phrases(line), line
    assert "almost to nothing" in gating.mechanism_line("weakened", 1.04, 0.96, 2.1, 0.48)
    assert "almost to nothing" not in gating.mechanism_line("weakened", 1.6, 0.6, 3.0, 0.3)
    assert "stops mattering" in gating.mechanism_line("removed", 1.0, 1.0)


def _effect(*verdicts):
    seq = iter(verdicts)

    def stub(kind, schema, system, user):
        assert kind == "qc_gate_effect"
        change, fits = next(seq)
        return GateEffectVerdict(change=change, mechanism_fits=fits, note="n")
    return LLMClient(mock=stub)


def test_gate_effect_check():
    args = ("The rubric reserves the column", "The berth stood vacant",
            "Initials stand in the column", "inhibits the outcome", "text")
    f = qc.check_gate_effect(_effect(("switched off", True), ("switched off", True)),
                             *args, "reversed")
    assert f["kind"] == "effect_mismatch" and f["confirmed"]
    assert "switched off" in f["note"] and "reversed" in f["note"]
    f = qc.check_gate_effect(_effect(("reversed", False), ("reversed", True),
                                     ("reversed", True)), *args, "reversed")
    assert f["advisory"] is True
    f = qc.check_gate_effect(_effect(("reversed", False), ("reversed", True),
                                     ("reversed", False)), *args, "reversed")
    assert f["confirmed"]                       # the third judgment decided
    assert qc.check_gate_effect(_effect(("reversed", True)), *args, "reversed") is None
    assert qc.check_gate_effect(_effect(("switched_off", True)), *args, "removed") is None


FIRM = (6.3, 1 / 6.3)                       # "powerful" both ways


#: (id, (gold, effect, read, change, the findings wanted))
GATE_TEXT_CASES = [
    # the gate-text gate shares `check_factors`' ONE band of tolerance
    # (ruling 2026-10-13): one band off passes …
    ("one band off", (FIRM, None, (10.0, 0.1), "switched off", [])),
    # … two bands off fails, confirmed ("moderate" both ways vs "powerful";
    # the implied ratio 6.25 is two bands from gold's 39.7 too)
    ("two bands off", (FIRM, None, (2.5, 0.4), "switched off", [("magnitude", "g")])),
    # the numbers land but the text describes a switch-off for a REVERSED
    # link (r3's n4)
    ("switch-off for reversed", ((1.36, 0.73), "reversed", (1.36, 0.73), "switched off",
                                 [("effect_mismatch", "g")])),
]


def test_every_gate_text_gate_case_finds_its_findings():
    def check(gold, effect, read, change, want):
        graph = {"edges": [{"source": "s", "target": "t", "up": 0.65, "down": 1.53}],
                 "gates": [{"node": "g", "source": "s", "target": "t", "up": gold[0],
                            "down": gold[1], "effect": effect}]}
        gl = {"g": "G holds", "s": "S holds", "t": "T holds"}

        def stub(kind, schema, system, user):
            if kind == "qc_gate_effect":
                assert "Normally, the cause inhibits" in user
                return GateEffectVerdict(change=change, mechanism_fits=True)
            assert kind == "qc_factors" and "Established gate" in user
            return FactorEstimate(up=read[0], down=read[1])

        keys, fails = qc.run_gate_text_check(LLMClient(mock=stub), graph, gl,
                                            {("g", "s", "t"): {"text": "x"}}, workers=1,
                                            prime=False)
        assert keys == [("g", "s", "t")]
        assert [(f["kind"], f["gate"]) for f in fails] == want
        assert all(f["confirmed"] for f in fails)
        assert all(f["check"] == "gate_text_gate" for f in fails if f["kind"] == "magnitude")

    bad = _failures(GATE_TEXT_CASES, check)
    assert not bad, bad


# ── from test_factor_tolerance.py ──────────────────────────────────────────────────
# ONE band of factor tolerance for every factor gate (qc.FACTOR_BIN_TOL,
# ruling 2026-10-13: two bands let a report of LR+ 2.55 whose text read
# like 8-9 pass), and `check_factors`' majority rule (a flag needs a
# confirming judgment; unconfirmed flags are advisory; the most severe kind
# any flagging judgment found wins). For the edge gate (entries, the
# implied-odds-ratio backup, the confirmation) and the evidence gate on a
# report on file: a judgment one band from gold passes, two bands fails (the
# gate-text gate shares `check_factors`). Offline.
#
# The factor bands (calibration.FACTOR_BINS, re-cut 2026-10-14), by index:
# 0 faint <1.37, 1 weak <2.12, 2 moderate <3.46, 3 substantial <5.02,
# 4 powerful <7.94, 5 dramatic <15.81, 6 overwhelming.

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
        assert kind == want
        calls.append(user)
        return seq[min(len(calls), len(seq)) - 1]
    return LLMClient(mock=stub), calls


def test_factor_verdict_one_band_passes_two_bands_fails():
    assert qc.factor_verdict(4.0, FIRM_UP) == (None, None)        # substantial
    assert qc.factor_verdict(10.0, FIRM_UP) == (None, None)       # dramatic
    kind, note = qc.factor_verdict(3.0, FIRM_UP)                  # moderate
    assert kind == "magnitude" and "2 bands" in note
    kind, _ = qc.factor_verdict(25.0, FIRM_UP)                    # overwhelming
    assert kind == "magnitude"
    # the reviewed miss: gold LR+ 2.55 ("moderate") read as 8.5 ("dramatic")
    assert qc.factor_verdict(8.5, 2.55)[0] == "magnitude"
    assert qc.factor_verdict(4.0, 2.55) == (None, None)


MISS = (MISS_UP, MISS_DOWN)


NEAR = (4.0, 0.25)                       # one band from gold both ways


WEAK = (1.2, 0.9)                        # far too weak


#: (id, (votes, n_calls, kind, outcome, note_has))
MAJORITY_CASES = [
    ("pass", ([NEAR], 1, None, None, None)),                      # a pass needs no confirm
    ("confirmed", ([MISS, MISS], 2, "magnitude", "confirmed", None)),  # flag + confirm
    # the confirmation is judged at one band too: a split, the third decides
    ("split, near", ([MISS, NEAR, NEAR], 3, "magnitude", "advisory", "NOT confirmed")),
    ("split, strong", ([WEAK, (8.0, 0.12), (7.5, 0.13)], 3, "magnitude", "advisory",
                       "NOT confirmed")),
    # a direction flip on the confirmation escalates to the most severe kind
    ("flip escalates", ([WEAK, (0.2, 5.0)], 2, "direction", "confirmed", "2 of 2")),
]


def test_every_check_factors_majority_case():
    def check(votes, n_calls, kind, outcome, note_has):
        c, calls = _seq("qc_factors", [FactorEstimate(up=u, down=d) for u, d in votes])
        f = qc.check_factors(c, EDGE, "X", "Y", TEXT, FIRM_UP, FIRM_DOWN)
        assert len(calls) == n_calls
        if kind is None:
            assert f is None
            return
        assert f["kind"] == kind
        if outcome == "confirmed":
            assert f.get("confirmed") is True and not f.get("advisory")
        else:
            assert f["advisory"] is True and f["confirm_up"] == votes[1][0]
        if note_has:
            assert note_has in f["note"]

    bad = _failures(MAJORITY_CASES, check)
    assert not bad, bad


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


def _evidence(factor_seq, gold=3.0):
    c, calls = _seq("qc_evidence",
                    [EvidenceFactorEstimate(factor=f) for f in factor_seq])
    f = qc.check_evidence(c, "n", "claim n holds", "obs. Given this, effect.", gold)
    return f, calls


def test_evidence_gate_passes_one_band_off_and_fails_two():
    def check(reads, n_calls, fails):
        f, calls = _evidence(reads)
        assert len(calls) == n_calls
        if not fails:
            assert f is None
        else:
            assert f["kind"] == "magnitude" and f["graded_factor"] == reads[0] and f["confirmed"]

    bad = _failures([
        # gold 3.0 "moderate", read "substantial": a pass
        ("one band", ([4.5], 1, False)),
        # read "dramatic": the reviewed v31 miss, confirmed
        ("two bands", ([8.5], 2, True)),
    ], check)
    assert not bad, bad


# ── from test_credence_and_unresolved.py ───────────────────────────────────────────
# The credence gate (a blurb must convey its claim's starting credence),
# `--qc-rounds` parsing and `metadata.unresolved` on document items that
# ship with an open issue. Offline; the pipeline tests need the
# probability-flow 1.x package.

def test_every_credence_verdict_reads_its_band():
    cases = [  # (gold, guess, kind)
        (0.68, 0.72, None),             # same band
        (0.62, 0.55, None),             # across a band edge, within CREDENCE_TOL
        (0.68, 0.50, "magnitude"),      # likely read as an even chance
        (0.30, 0.75, "direction"),      # unlikely read as likely
        (0.68, 1.4, "magnitude"),       # not a probability
    ]
    wrong = {(gold, guess): {"got": got, "want": kind} for gold, guess, kind in cases
             if (got := qc.credence_verdict(guess, gold)[0]) != kind}
    assert not wrong, wrong


def test_credence_flag_needs_a_confirming_judgment():
    def check(probs, outcome):
        seq = iter(CredenceEstimate(probability=p) for p in probs)
        f = qc.check_credence(LLMClient(mock=lambda **_: next(seq)), "n1", "A claim.",
                              "this is likely", 0.68)
        if outcome is None:
            assert f is None
            return
        assert f["kind"] == "direction" and f["judgments"] == probs
        if outcome == "advisory":
            assert f["advisory"] is True and not f.get("confirmed")
        else:
            assert f["confirmed"] is True and not f.get("advisory")

    bad = _failures([
        ("pass", ([0.7], None)),                        # a pass costs one judgment
        ("confirmed", ([0.2, 0.2], "confirmed")),
        # a split: the third decides (user, 2026-10-16)
        ("split, cleared", ([0.2, 0.7, 0.65], "advisory")),
        ("split, confirmed", ([0.2, 0.7, 0.25], "confirmed")),
    ], check)
    assert not bad, bad


def _fixture():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x (causal-graph) not on the path")
    from _cg_fixture import build, ids
    g = build()
    return g.to_json(), ids(g)


def test_credence_gate_repairs_a_misread_blurb_in_band_words():
    doc, i = _fixture()
    base = oracle_mock(doc)
    target = i["A"]
    judged, blurb_users = [], []

    def stub(kind, schema, system, user):
        if kind == "qc_credence" and f"{target} ledger" in user:
            judged.append(user)
            if len(judged) <= 2:                    # judgment + confirm: misread
                return CredenceEstimate(probability=0.95)
        if kind == "prior_blurbs":
            blurb_users.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *_: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    cg = res["qc"]["pass-1"]["credence_gate"]
    assert [f["node"] for f in cg["failures"]] == [target], cg
    assert cg["remaining"] == [], cg
    fb = [u for u in blurb_users if "REVISION FEEDBACK" in u]
    assert len(fb) == 1
    # the blurb as it stood, then the line (P15): band words only
    head, line = fb[0].split("REVISION FEEDBACK", 1)[1].split("\nWHAT TO FIX\n", 1)
    assert f"YOUR PREVIOUS TEXT\n  - {target}: “" in head
    assert "took your blurb for" in line and "as “very likely”" in line
    assert not any(ch.isdigit() for ch in line.split(target, 1)[1])
    assert res["qc"]["final"]["coverage"]["credence_gate"]["unjudged_final"] == []


def test_qc_round_limits():
    """N for every phase, or (planning, claims, texts); 0 judges without
    repairing."""
    assert pipeline.qc_round_limits((1, 2, 3)) == (1, 2, 3)
    assert pipeline.qc_round_limits(0) == (0, 0, 0)
    for bad in ((1, 2), (1, -1, 2)):
        with pytest.raises(ValueError):
            pipeline.qc_round_limits(bad)


def test_unresolved_issues_are_marked_on_their_document_items():
    """An edge whose relation every judgment misreads ships with its issue
    in `metadata.unresolved` (one field, one line per issue); clean items
    carry no such field."""
    doc, i = _fixture()
    base = oracle_mock(doc)
    bad = (i["B"], i["H"])

    # the mock names every claim "claim <id> holds", the hypothesis
    # "claim hypothesis holds"
    pair = (f'X (the cause): "claim {bad[0]} holds"',
            'Y (the outcome): "claim hypothesis holds"')

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_factors" and all(x in user for x in pair):
            return out.model_copy(update={"up": 40.0, "down": 0.02})
        return out

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *_: None,
                       seed_topic=MOCK_TOPIC)
    d = json.loads(res["document"])
    edge = next(e for e in d["edges"] if (e["source"], e["target"]) == bad)
    marks = edge["metadata"].get("unresolved")
    assert marks and marks[0].startswith("edge_gate (")
    assert res["qc"]["final"]["edge_gate"]["remaining"]
    others = [x for x in [*d["variables"], *d["edges"]]
              if x is not edge and "unresolved" in (x.get("metadata") or {})]
    assert others == []


def test_unresolved_items_maps_every_report_shape():
    final = {
        "prop_variety": [{"nodes": ["a", "b"], "kind": "shared_entity", "note": "n"}],
        "blurb_variety": [{"nodes": ["a/evidence", "c"], "kind": "named_source",
                           "note": "src"}],
        "stale_blurb_frames": [{"check": "stale_blurb_frames", "kind": "stale_frame",
                                "node": "c", "note": "quotes an outdated claim"}],
        "unreasoned_edges": ["a->b"],
        "edge_gate": {"remaining": [{"source": "a", "target": "b",
                                     "kind": "magnitude", "note": "far"}]},
        "gate_text_gate": {"remaining": [{"gate": "g", "source": "a",
                                          "target": "b", "note": "x"}]},
        "evidence_gate": {"remaining": [{"node": "a", "note": "weak"}]},
        "constituent_gate": {"remaining": [{"whole": "w", "parts": [{"part": "p"}],
                                            "note": "leak"}]},
        "coparent_gate": {"remaining": [{"target": "t", "offending": ["a", "c"],
                                         "note": "shared"}]},
        "credence_gate": {"remaining": [{"node": "c", "kind": "magnitude",
                                         "note": "reads as likely"}]},
    }
    items = unresolved_items(final)
    assert set(items) == {("node", "a"), ("node", "b"), ("node", "c"),
                          ("evidence", "a"), ("edge", ("a", "b")),
                          ("edge", ("g", "b")), ("edge", ("p", "w"))}
    assert items[("edge", ("a", "b"))] == [
        "unreasoned_edges: no link account was written",
        "edge_gate (magnitude): far"]
    assert "credence_gate (magnitude): reads as likely" in items[("node", "c")]


# ── from test_observation_restatement.py ───────────────────────────────────────────
# The observation must be DISTINCT from the claim it evidences (team review
# of the gen20b-s17 KIC-9 pack, 2026-10-13: v12's observation v31 re-read the
# same plate collection for the same regularity). Three layers:
#   - the writer prompt's CLAIM vs OBSERVATION guide (reasons.EVIDENCE_SYSTEM);
#   - the observation gate's restatement question (`restates_claim`), routed
#     to evidence regeneration, over EVERY evidence node (linked claims or
#     not);
#   - the zero-call observation-overlap screen (qc.observation_overlap),
#     calibrated on the pack's 19 pairs.
# Offline.

EXEMPT = (KIC9_HYPOTHESIS, KIC9_WORLD)


def _judge(verdict, screen=None):
    """A client answering the observation judgment with `verdict` and the
    screening judge with `screen` (default: it bears on nothing beyond);
    `seen` records the observation judgment's calls only."""
    seen = []

    def stub(kind, schema, system, user):
        if kind == "qc_screening":
            return screen or ScreeningVerdict(beyond=[])
        assert kind == "qc_observation"
        seen.append((system, user))
        return verdict
    return LLMClient(mock=stub), seen


_RESTATED = "faint points clustering at regular spacings"


_DENIED = "the waterwheel turning freely every day"


_D_obs = FakeView(
    claims={"v12": "c1", "n1": "c1", "n2": "c1", "n3": "c2"},
    glossary={"v0": "H", "n1": "N1"},
    evidence_texts={"n2": {"source": "the relief crew"}},
    repair_pick=lambda nodes: sorted(nodes)[-1])


#: (id, (verdict, the finding's fields wanted, the routes wanted))
OBSERVATION_VERDICTS = [
    ("restates", (
        dict(restates_claim=True, restated=_RESTATED,
             note="the plate re-scan finds the claimed periodic fading"),
        {"kind": "restates_claim", "restates_claim": True, "restated": _RESTATED},
        [(("evidence", "v12"), "observation_restates", [_RESTATED, "RE-ASSERTS"])])),
    ("denies", (
        dict(denies_claim=True, denied=_DENIED,
             note="the gauge reading says the wheel was not jammed"),
        {"kind": "denies_claim", "denies_claim": True, "restates_claim": False,
         "denied": _DENIED},
        [(("evidence", "v12"), "observation_denies", [_DENIED, "DENIES"])])),
    ("screening-off", (
        dict(screen="v0"),
        {"kind": "bears_beyond", "beyond_claim": "v0"},
        [(("evidence", "v12"), "observation_beyond:v0", ["shows the dispersal"])])),
    ("both", (
        dict(screen="v0", restates_claim=True, restated="x", note="n"),
        {"restates_claim": True},
        [(("evidence", "v12"), "observation_restates", []),
         (("evidence", "v12"), "observation_beyond:v0", [])])),
]


def test_every_failing_observation_verdict_routes():
    """Each failing verdict is a finding of its kind, routed to evidence
    regeneration with the problem quoted."""
    def check(verdict, expect, routes):
        verdict = dict(verdict)
        rid = verdict.pop("screen", None)
        screen = (ScreeningVerdict(beyond=[BeyondClaim(claim=rid, when="both",
                                                       why="shows the dispersal")])
                  if rid else None)
        c, _ = _judge(ObservationIndependence(**{"restates_claim": False, **verdict}), screen)
        f = qc.check_observation(c, "v12", "The waterwheel stood jammed.",
                                 f"The mill log records {_DENIED}.", {"v0": "H"})
        assert {k: f[k] for k in expect} == expect
        got = stage2.route_observation(_D_obs, f)
        assert [(item, kind) for item, kind, _ in got] == [(i, k) for i, k, _ in routes]
        for (_, _, line), (_, _, words) in zip(got, routes):
            assert all(w in line for w in words), line

    bad = _failures(OBSERVATION_VERDICTS, check)
    assert not bad, bad


def test_beyond_claim_ids_outside_the_case_or_its_own_never_count():
    for rid in ("v12", "nope"):
        c, _ = _judge(ObservationIndependence(restates_claim=False),
                      ScreeningVerdict(beyond=[BeyondClaim(claim=rid)]))
        assert qc.check_observation(c, "v12", "claim", "obs", {"v0": "H"}) is None


def test_presupposition_and_shared_source_route_to_report_rewrites():
    """(Whole case, r3 phase C.) A report presupposing another claim, and
    one sharing another report's source, route to report rewrites."""
    f = {"node": "n3", "kind": "presupposes_other", "note": "n",
         "bears_beyond": False, "restates_claim": False, "denies_claim": False,
         "presupposes_other": True, "other_claim": "n1",
         "shared_source": True, "source_of": "n2"}
    routed = {(k, kind) for k, kind, _ in stage2.route_observation(_D_obs, f)}
    assert (("evidence", "n3"), "observation_presupposes:n1") in routed
    assert (("evidence", "n3"), "shared_source:n2") in routed     # repair_pick: n3
    assert not any(kind == "observation_gate" for _, kind in routed)


def test_pipeline_regenerates_a_restating_observation():
    """End to end on the 1.x fixture: the gate's first two judgments of A's
    observation say it re-asserts its claim (flagged, then confirmed) -> the
    evidence text is
    regenerated with the problem quoted, the recheck passes, and the
    observation gate covers every evidence node."""
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("needs probability-flow 1.x")
    from _cg_fixture import build, ids

    from nl_wrapper import pipeline
    g = build()
    i = ids(g)
    doc = g.to_json()
    base = oracle_mock(doc)
    flagged, ev_users = [], []

    def stub(kind, schema, system, user):
        if kind == "evidence":
            ev_users.append(user)
        if (kind == "qc_observation" and f"{i['A']} archive logs" in user
                and len(flagged) < 2):          # the flag and its confirmation
            flagged.append(user)
            return ObservationIndependence(
                bears_beyond=False, restates_claim=True,
                restated=f"{i['A']} report {i['A']} filed",
                note="the report is the claim behind a wrapper")
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, qc=True, qc_rounds=1,
                       log=lambda *_: None, qc_pass1_records=True, seed_topic=MOCK_TOPIC)
    og = res["qc"]["pass-1"]["observation_gate"]
    assert [f["kind"] for f in og["failures"]] == ["restates_claim"]
    assert og["remaining"] == []
    regen = [u for u in ev_users if "RE-ASSERTS" in u]
    assert len(regen) == 1 and f"{i['A']} report {i['A']} filed" in regen[0]
    n_ev = len(res["gold"]["evidence"])
    assert res["qc"]["final"]["coverage"]["observation_gate"]["items"] == n_ev
    assert res["qc"]["final"]["observation_overlap"] == []
    assert res["qc"]["final"]["issues"] == 0


def test_universe_covers_every_evidence_node():
    """Widened universe: the restatement question applies to every
    observation, so a claim with NO linked claims is gated too; the sweep
    shares one (cached) system prompt across its entries."""
    graph = {"edges": [{"source": "a", "target": "h"}]}
    gl = {"a": "A holds", "b": "B holds", "h": "H holds"}
    texts = {"a": {"observation": "obs a"}, "b": {"observation": "obs b"}}
    assert qc.linked_claims(graph).get("b") is None
    row = next(g for g in stage2.CHECK_ROWS if g.name == "observation")
    d = FakeView(evidence_texts=texts,
                        linked_of=qc.linked_claims(graph))
    assert row.universe(d, gl) == {"a", "b"}
    c, seen = _judge(ObservationIndependence(restates_claim=False))
    keys, fails = qc.run_observation_check(c, graph, gl, texts, workers=1,
                                          prime=False)
    assert sorted(keys) == ["a", "b"] and fails == []
    assert any("(none)" in u for _, u in seen)
    # the sweep: one system prompt, one message per entry
    gl = {"n1": "The relief party landed at the tower rocks",
          "n2": "A coat was found ashore", "n3": "No body entered the sea"}
    graph = {"nodes": [{"id": k} for k in gl], "edges": []}
    ev = {k: {"observation": f"reading {k}", "source": f"source {k}"} for k in gl}
    c, seen = _judge(ObservationIndependence(restates_claim=False))
    qc.run_observation_check(c, graph, dict(gl), ev, workers=2)
    assert len(seen) == len(gl) and len({s for s, _ in seen}) == 1
    assert len({u for _, u in seen}) == len(gl)


def _rows():
    return {r["node"]: r for r in qc.observation_overlap_scores(
        KIC9_OBSERVATIONS, KIC9_CLAIMS, exempt_texts=EXEMPT)}


def test_overlap_screen_on_a_small_glossary():
    cases = {  # id: (glossary, observations, the nodes flagged)
        "v12-hit": ({"v0": KIC9_CLAIMS["v0"], "v12": KIC9_CLAIMS["v12"]},
                    {"v12": KIC9_OBSERVATIONS["v12"]}, ["v12"]),
        "distinct-miss": ({"v0": KIC9_CLAIMS["v0"], "v12": KIC9_CLAIMS["v12"]},
                          {"v12": "The Okafor survey's spectra from two recent dimming "
                                  "episodes show the star's colour shifting redward in each."},
                          []),
        # mock-style texts: one shared id token never reaches the floor
        "mock-miss": ({"v1": "claim v1 holds"}, {"v1": "v1 archive logs v1 report v1 filed"},
                      []),
    }
    wrong = {}
    for cid, (gl, obs, flagged) in cases.items():
        exempt = EXEMPT if "v0" in gl else ()
        fails = qc.observation_overlap(obs, gl, exempt_texts=exempt)
        got = [(f["node"], f["level"]) for f in fails]
        if got != [(n, "failure") for n in flagged]:
            wrong[cid] = got
    assert not wrong, wrong


def test_overlap_screen_calibration_on_the_pack():
    """The pack's flag set at the calibrated threshold (3 shared distinctive
    words AND >= 0.25 of the claim's): failures v10, v12, v15; warnings
    (the observation names its own instrument) v14, v19; 14 clean; the
    subject's name and furniture words are never distinctive."""
    rows = _rows()
    assert len(rows) == 19
    by = {lvl: sorted((n for n, r in rows.items() if r["level"] == lvl),
                      key=lambda n: int(n[1:]))
          for lvl in ("failure", "warning", None)}
    assert by["failure"] == ["v10", "v12", "v15"]
    assert by["warning"] == ["v14", "v19"]
    assert rows["v14"]["own_instrument"] == "ilbery"
    assert len(by[None]) == 14
    assert set(rows["v12"]["shared"]) == {"bellamy", "collection", "plate"}
    assert rows["v5"]["score"] == 0
    assert all("kic-9" not in r["shared"] for r in rows.values())
    fails = qc.observation_overlap({"v12": KIC9_OBSERVATIONS["v12"]},
                                   KIC9_CLAIMS, exempt_texts=EXEMPT)
    assert [f["node"] for f in fails] == ["v12"]
    assert fails[0]["check"] == "observation_overlap"


def test_overlap_det_row_splits_levels():
    def check(level):
        d = FakeView(
            evidence_texts={k: {"observation": v}
                            for k, v in KIC9_OBSERVATIONS.items()},
            pv_exempt=EXEMPT)
        det = stage2.OBSERVATION_OVERLAP
        assert det in stage2.DETS and det.name in stage2.QC_DET
        got = det.check(d, KIC9_CLAIMS) if level == "failure" else det.warnings(d, KIC9_CLAIMS)
        assert {f["level"] for f in got} == {level}
        if level == "failure":
            routed = stage2.route_observation_overlap(
                FakeView(claims={"v12": "c"}),
                next(f for f in got if f["node"] == "v12"))
            assert routed[0][:2] == (("evidence", "v12"), "observation_overlap")
            assert "“bellamy”" in routed[0][2]

    bad = _failures([(lvl, (lvl,)) for lvl in ("failure", "warning")], check)
    assert not bad, bad


# ── from test_whole_case.py ────────────────────────────────────────────────────────
# Reports, sources and names across the whole case (phase C of the r3
# review plan, 2026-10-15): the evidence writer sees every claim and every
# report on file with its source; each report names its source; the
# observation gate checks a report against every other claim and report;
# an entity register merges aliases and its rules catch one source behind
# several reports, things under two names, and invented things shared by
# two strands (a cluster-gate hint).

class _Topic:
    world, tone, hypothesis = "an island lighthouse", "plain", "H"


GRAPH = {"nodes": [{"id": i} for i in ("n1", "n2", "n3")], "edges": [],
         "evidence": {"n1": {"p_if": 0.6, "p_if_not": 0.3, "factor": 2.0},
                      "n2": {"p_if": 0.6, "p_if_not": 0.3, "factor": 2.0}}}


GL = {"n1": "The relief party landed at the tower rocks",
      "n2": "A coat was found ashore", "n3": "No body entered the sea"}


def test_evidence_writer_sees_the_whole_case_and_names_a_source():
    calls = []

    def stub(kind, schema, system, user):
        calls.append((system, user))
        src = "" if len(calls) == 1 else "the harbour master's tide gauge"
        return EvidenceList(evidence=[NodeEvidence(
            node_id="n1", source=src,
            observation="The harbour master's tide gauge logged a boat alongside at dawn",
            effect="the odds of the claim rise mildly")])

    out = reasons.claim_evidence(
        LLMClient(mock=stub), GRAPH, "n1", GL, _Topic(),
        used=[{"claim": "n2", "source": "the creel fishermen",
               "observation": "Creel fishermen logged a coat at the cove"}],
        names=["Crann tower", "the relief boat Teallach"])
    system, user = calls[0]
    # run-stable context (every claim) ends the cached system prompt; the
    # message carries its own claim, the named things (they change with the
    # register: G9 P31) and the used reports
    assert "THE CASE'S CLAIMS" in system and '"No body entered the sea"' in system
    assert "NAMED THINGS ALREADY IN THE CASE" in user and "Teallach" in user
    assert "No body entered the sea" not in user and "Teallach" not in system
    assert "[n2] source: the creel fishermen — Creel fishermen logged" in user
    assert "source must name" in calls[1][1]                # retried for its source
    assert out["n1"]["source"] == "the harbour master's tide gauge"


def _obs(**verdict):
    seen = []

    def stub(kind, schema, system, user):
        if kind == "qc_screening":
            return ScreeningVerdict(beyond=[])
        seen.append((system, user))
        return ObservationIndependence(**{"restates_claim": False, **verdict})
    return LLMClient(mock=stub), seen


def test_observation_gate_checks_other_claims_and_sources():
    case = {"claims": {"n1": GL["n1"], "n3": GL["n3"]},
            "reports": [{"claim": "n2", "source": "the creel fishermen", "observation": "x"},
                        {"claim": "n3", "source": "a naturalist", "observation": "o"}]}
    client, seen = _obs(presupposes_other=True, other_claim="n1")
    f = qc.check_observation(client, "n3", GL["n3"], "The landing lay unmarked",
                             {}, case=case, source="a naturalist")
    assert f["kind"] == "presupposes_other" and f["other_claim"] == "n1"
    system, user = seen[0]
    # the whole case is the cached prefix; the message names only the entry
    assert "THE CASE ON FILE" in system and "[n2] source: the creel fishermen" in system
    assert "THE REPORT UNDER TEST — on n3" in user and "(its source: a naturalist)" in user
    assert "creel fishermen" not in user
    client, _ = _obs(shared_source=True, source_of="n2")
    f = qc.check_observation(client, "n3", GL["n3"], "o", {}, case=case)
    assert f["kind"] == "shared_source" and f["source_of"] == "n2"
    # the entry's own claim and report never count as "another"
    client, _ = _obs(presupposes_other=True, other_claim="n3",
                     shared_source=True, source_of="n3")
    assert qc.check_observation(client, "n3", GL["n3"], "o", {}, case=case) is None
    # a report at least "dramatic" against its claim all but rules the
    # claim out by design: the denial flag does not apply to it (no
    # confirmation call either); a weaker report's denial is a finding
    client, seen = _obs(denies_claim=True, denied="clear unbroken water")
    assert qc.check_observation(client, "n3", GL["n3"], "o", {},
                                factor=0.1012) is None
    assert len(seen) == 1
    client, _ = _obs(denies_claim=True, denied="clear unbroken water")
    f = qc.check_observation(client, "n3", GL["n3"], "o", {}, factor=0.2)
    assert f["kind"] == "denies_claim" and f["confirmed"]


class _D_wc:
    claims = {"n1": "c1", "n2": "c1", "n3": "c2"}
    glossary = GL
    evidence_texts = {"n1": {"source": "the relief crew"},
                      "n2": {"source": "the relief crew"},
                      "n3": {"source": "x"}}

    @staticmethod
    def repair_cost(n):
        return {"n1": 3, "n2": 1, "n3": 2}[n]

    @staticmethod
    def claim_rank(n):
        return 0

    @classmethod
    def repair_keep(cls, nodes):
        return max(nodes, key=lambda n: (cls.repair_cost(n), -cls.claim_rank(n), n))


def _register():
    return EntityRegister(entities=[
        Entity(name="the relief boat", kind="vessel", mentions=[
            EntityMention(item="n1/source", words="the relief tender Teallach"),
            EntityMention(item="n2/source", words="the relief cutter's cook"),
            EntityMention(item="n4/evidence", words="the relief coxswain")]),
        Entity(name="Crann", kind="place", setting=True, mentions=[
            EntityMention(item="n1/source", words="Crann"),
            EntityMention(item="n2/source", words="Crann")]),
        Entity(name="the creel fishermen", kind="group", mentions=[
            EntityMention(item="n17/blurb", words="creel-men"),
            EntityMention(item="n19", words="the fisher households")])],
        conflicts=[EntityConflict(entity="the relief boat",
                                  note="home port Kilbreck in n1-ve, Lamlash in n4-ve")])


def test_entity_rules():
    reg = _register()
    (f,) = qc.entity_shared_sources(reg)                 # the setting never counts
    assert f["entity"] == "the relief boat" and f["nodes"] == ["n1", "n2"]
    warns = qc.entity_name_warnings(reg, {"n1": "a", "n2": "a", "n4": "a",
                                          "n17": "b", "n19": "c"})
    kinds = [(w["kind"], w["entity"]) for w in warns]
    assert ("name_conflict", "the relief boat") in kinds
    assert ("cross_strand", "the creel fishermen") in kinds
    hints = qc.entity_cluster_hints(warns)
    assert set(hints) == {frozenset(("b", "c"))} and "creel" in hints[frozenset(("b", "c"))]
    # G9 P2: a gate shares its link's names with the link's two ends by
    # design — n19 gating n17's link puts no two strands together
    g = {"nodes": [], "edges": [{"source": "n17", "target": "n2", "gate_id": "n19"}]}
    pairs = qc.gate_link_end_pairs(g)
    assert pairs == {frozenset(("n19", "n17")), frozenset(("n19", "n2"))}
    warns = qc.entity_name_warnings(reg, {"n1": "a", "n2": "a", "n4": "a",
                                          "n17": "b", "n19": "c"}, gate_pairs=pairs)
    assert ("cross_strand", "the creel fishermen") not in [(w["kind"], w["entity"])
                                                           for w in warns]


def test_register_keeps_known_tags_only():
    def stub(kind, schema, system, user):
        assert kind == "entity_register" and "[n1/source] the relief crew" in user
        return EntityRegister(entities=[Entity(name="x", mentions=[
            EntityMention(item="n1/source"), EntityMention(item="zz")]),
            Entity(name="y", mentions=[EntityMention(item="nope")])])
    reg = qc.build_entity_register(LLMClient(mock=stub),
                                   {"n1": "c", "n1/source": "the relief crew"})
    assert [e.name for e in reg.entities] == ["x"]
    assert [m.item for m in reg.entities[0].mentions] == ["n1/source"]


def test_shared_source_regenerates_every_report_but_the_most_bound():
    f = {"check": "entity_sources", "kind": "shared_source",
         "entity": "the relief boat", "nodes": ["n1", "n2", "n3"], "note": "n"}
    routed = [(k, kind) for k, kind, _ in route_entity_sources(_D_wc, f)]
    assert routed == [(("evidence", "n2"), "shared_source:n1"),
                      (("evidence", "n3"), "shared_source:n1")]


def test_pipeline_regenerates_a_report_whose_source_serves_another():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids

    from nl_wrapper import pipeline
    g = build()
    doc, i = g.to_json(), ids(g)
    base = oracle_mock(doc)
    regs, regen = [], []

    def stub(kind, schema, system, user):
        if kind == "entity_register":
            regs.append(user)
            # the first read WITH the reports: A and C share a source
            if "/source]" in user and len([u for u in regs if "/source]" in u]) == 1:
                return EntityRegister(entities=[Entity(name="the mill crew", mentions=[
                    EntityMention(item=f"{i['A']}/source"),
                    EntityMention(item=f"{i['C']}/source")])])
            return EntityRegister(entities=[])
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "evidence" and "the same source as the report" in user:
            regen.append(user)
            # a real repair changes the report, so the register re-reads it
            out = out.model_copy(update={"evidence": [
                e.model_copy(update={"observation": e.observation + " on a second survey"})
                for e in out.evidence]})
        return out

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    es = res["qc"]["pass-1"]["entity_sources"]
    assert [f["entity"] for f in es["failures"]] == ["the mill crew"]
    assert es["remaining"] == [] and len(regen) == 1
    # the claims-only read, the first read with the reports, and a re-read
    # once the report changed
    assert len(regs) == 3 and "/source]" not in regs[0]
    assert "entity_names" in res["qc"]["pass-1"]


# ── from test_causal_direction.py ──────────────────────────────────────────────────
# Every edge reads CAUSE -> EFFECT: the zero-call inference-language
# screen's hits and misses, the restatement gate's `brings_about` question
# (kind not_produced) and the edge gate's `production` question (kind
# inference) under the confirmation rule, and their routes to a ratchet kind
# of their own. The end-to-end repairs of these findings are cases of
# test_decorate's claim-finding / relation-finding tests. Offline.

HYP = "hypothesis"


E = {"source": "x", "target": "y"}


def _seq_dir(*answers):
    """A judge client answering `answers` in order."""
    it = iter(answers)
    return LLMClient(mock=lambda **_: next(it))


INFERENCE_CLAUSES = [
    # gen20b-s17 e8, the one hit on that pack
    "Should the cause hold, a residual-free ensemble rules out shared "
    "readout drift able to stamp uncorrected charge, dropping odds "
    "noticeably. Should it not, a drift shared across the chain's stars "
    "prints deficits into uncorrected charge, lifting the odds noticeably.",
    "Should the cause hold, a sealed ledger suggests the clerk acted alone, "
    "lifting the odds. Should it not, the odds fall.",
    "Should the cause hold, the frost implies a failed harvest. Should it "
    "not, the odds ease.",
    "Should the cause hold, the residue indicates arson. Should it not, "
    "arson is less likely.",
    "Should the cause hold, the insurance is strong evidence of motive. "
    "Should it not, the odds fall.",
    "Should the cause hold, the dye points to the smugglers. Should it "
    "not, the odds fall.",
    "Should the cause hold, that means that the vault was opened. Should "
    "it not, the odds fall.",
    "Should the cause hold, it follows that the bridge failed. Should it "
    "not, the odds fall.",
    "Should the cause hold, the guard must have been bribed. Should it "
    "not, the odds fall.",
    "Should the cause hold, the scorching is a classic sign of a set fire. "
    "Should it not, the odds fall.",
    "Should the cause hold, the timing is consistent with sabotage. Should "
    "it not, the odds fall.",
    "Should the cause hold, the assay shows that the coin was struck "
    "later. Should it not, the odds fall.",
    "Should the cause hold, the log hints at tampering. Should it not, the "
    "odds fall.",
    "Should the cause hold, the gap tells us the courier lied. Should it "
    "not, the odds fall.",
]


PRODUCTION_CLAUSES = [
    # gen20b-s17 relations the screen passes
    "Should the cause hold, a close stellar passage scatters and unbinds "
    "loosely held circumstellar swarms, dropping the odds noticeably. "
    "Should it not, an unperturbed neighbourhood lets bound clumps survive "
    "and shadow the star, lifting the odds noticeably.",
    "Should the cause hold, collapsing filaments hand their alignment to "
    "the stars they form, lifting the odds noticeably. Should it not, "
    "absent such inherited alignment, spin axes scatter across the sky, "
    "and the odds fall noticeably.",
    # literal senses next to the listed words stay clean
    "Should the cause hold, the telescope's axis is pointed toward the "
    "star and steadies its readout, lifting the odds. Should it not, the "
    "odds fall.",
    "Should the cause hold, crews must buy footholds from brokers, which "
    "lifts the odds of a breach. Should it not, the odds fall.",
    "Should the cause hold, an over-insured owner has every reason to "
    "want the mill burned. Should it not, arson becomes less likely.",
]


def test_screen_flags_inference_and_passes_production():
    for text in INFERENCE_CLAUSES:
        assert qc.inference_phrases(text), text
    for text in PRODUCTION_CLAUSES:
        assert qc.inference_phrases(text) == [], (qc.inference_phrases(text),
                                                  text)
    rel = {("a", "b"): INFERENCE_CLAUSES[1], ("c", "d"): PRODUCTION_CLAUSES[0]}
    fails = qc.inference_language(rel)
    assert len(fails) == 1
    f = fails[0]
    assert (f["source"], f["target"]) == ("a", "b")
    assert f["kind"] == "inference_language" and f["phrases"] == ["suggests"]
    assert "'suggests'" in f["note"]


def test_check_restatement_kinds_and_majority():
    def judge(**verdict):
        return LLMClient(mock=lambda kind, schema, system, user:
                         RestatementVerdict(**verdict))

    assert qc.check_restatement(judge(restatement=False), E, "X", "Y") is None
    f = qc.check_restatement(judge(restatement=False, brings_about=False,
                                   note="the axis predates the cloud"),
                             E, "X", "Y")
    assert f["kind"] == "not_produced" and f.get("confirmed") is True
    assert f["note"] == "the axis predates the cloud"
    # a restatement outranks not_produced
    f = qc.check_restatement(judge(restatement=True, brings_about=False),
                             E, "X", "Y")
    assert f["kind"] == "restatement"
    # unconfirmed (the second and third judgments pass): advisory only
    f = qc.check_restatement(_seq_dir(
        RestatementVerdict(restatement=False, brings_about=False),
        RestatementVerdict(restatement=False, brings_about=True),
        RestatementVerdict(restatement=False, brings_about=True)), E, "X", "Y")
    assert f["kind"] == "not_produced" and f["advisory"] is True
    # the constitutive judge shares the schema but never asks the question
    assert qc.check_constitutive_pair(
        judge(restatement=False, brings_about=False), E, "X", "Y") is None


def test_the_constitutive_judge_is_told_the_definition_rule():
    """2026-11-04: under OR, one member of a closed set the whole names is
    no rewording; the judge reads the rule from the user message, and the
    gate passes each group's operator through."""
    seen = []

    def mock(kind, schema, system, user):
        seen.append(user)
        return RestatementVerdict(restatement=False)
    graph = {"nodes": [{"id": n} for n in "wpqvab"], "edges": [],
             "conjunctions": [{"target": "w", "sources": ["p", "q"], "operator": "or"},
                              {"target": "v", "sources": ["a", "b"], "operator": "and"}]}
    gl = {n: f"text {n}" for n in "wpqvab"}
    keys, fails = qc.run_restatement_check(LLMClient(mock=mock), graph, gl, workers=1,
                                          prime=False)
    assert set(keys) == {("p", "w"), ("q", "w"), ("a", "v"), ("b", "v")} and not fails
    assert sum(u.startswith("Rule: OR") and 'Y: "text w"' in u for u in seen) == 2
    assert sum(u.startswith("Rule: AND") and 'Y: "text v"' in u for u in seen) == 2


def test_check_factors_majority_reads_numbers_only():
    """A direction flag repairs only when an independent second judgment
    agrees; unconfirmed, it is advisory. Whether the account is about the
    cause as stated, or argues from it, is the mechanism judge's question
    (ruling P21): the factor judge's schema has no such field."""
    up, down = 3.0, 1 / 3
    f = qc.check_factors(_seq_dir(FactorEstimate(up=down, down=up),
                              FactorEstimate(up=up, down=down),
                              FactorEstimate(up=up, down=down)),
                         E, "X", "Y", "the relation", up, down)
    assert f["kind"] == "direction" and f["advisory"] is True
    assert "NOT confirmed" in f["note"]
    f = qc.check_factors(_seq_dir(*[FactorEstimate(up=down, down=up)] * 2),
                         E, "X", "Y", "the relation", up, down)
    assert f["kind"] == "direction" and f.get("confirmed") is True
    assert f["reason_text"] == "the relation"
    assert not {"addresses_cause", "production"} & set(FactorEstimate.model_fields)
    flat = " ".join(qc.FACTOR_CHECK_SYSTEM.split())
    assert "addresses_cause" not in flat and "PRODUCTION" not in flat
    flat = " ".join(qc.MECHANISM_SYSTEM.split())
    assert "a weaker version of it" in flat and "it argues from X to Y" in flat


def test_the_gate_text_judge_is_not_asked_about_reliance():
    """J-22: the gate-text check (no case claims) answers in a schema with
    no reliance fields; the edge check lists every claim it relies on."""
    from nl_wrapper.schemas import GateFactorEstimate
    seen = []

    def stub(kind, schema, system, user):
        seen.append(schema)
        return schema(up=3.0, down=1 / 3)
    assert qc.check_factors(LLMClient(mock=stub), E, "X", "Y", "t", 3.0, 1 / 3,
                            label="gate_text_gate") is None
    assert seen == [GateFactorEstimate]
    assert "relies_on" not in GateFactorEstimate.model_fields
    est = FactorEstimate(up=3.0, down=1 / 3, relies_on="n4")
    assert est.relies_on == ["n4"] and FactorEstimate(up=1, down=1, relies_on="").relies_on == []


def test_routes_use_their_own_kinds_and_channels():

    from nl_wrapper import stage2
    key = ("node-1", HYP)
    d = FakeView(
        claims={"node-1": "c1"}, narr={key: "node-1"}, conj_pairs=set(),
        glossary={"node-1": "claim node-1 holds", HYP: "claim hyp holds"},
        relations={key: "Should the cause hold, x. Should it not, y."},
        emap={key: {"source": "node-1", "target": HYP, "up": 3.0,
                    "down": 1 / 3}},
        nrole=lambda s, t: (s, t, "the outcome it acts on"),
        terr=lambda nid: "", must_read=lambda e: "the pair must read so")
    f = {"source": "node-1", "target": HYP}
    (k1, kind1, line1), = stage2.route_restatement(
        d, {**f, "kind": "not_produced", "note": "a standing fact"})
    (k2, kind2, line2), = stage2.route_edge(
        d, {**f, "kind": "direction", "reason_text": d.relations[key],
            "note": "judge read the odds moving down (0.5x), gold moves them up",
            "gold_up": 3.0, "gold_down": 0.3333, "guessed_up": 0.5,
            "guessed_down": 0.3333, "judgments": [[0.5, 0.3333], [0.5, 0.3333]]})
    (k3, kind3, line3), = stage2.route_inference_language(
        d, {**f, "kind": "inference_language", "phrases": ["suggests"]})
    assert k1 == ("prop", "node-1") and kind1 == "not_produced:hypothesis"
    assert k2 == ("reason", key) and kind2 == "direction"
    assert k3 == ("reason", key) and kind3 == "inference_language"
    assert "a standing fact" in line1 and "“suggests”" in line3
    # P14: the misread clause in band words, never the judge's note
    assert ("a blind reader took your if_true clause as saying that the cause "
            "turning out true divides the outcome's odds by a weak factor "
            "(the wrong direction)") in line2
    assert "Your if_false clause read as it must: keep its account" in line2
    assert "gold" not in line2 and "0.5x" not in line2 and "judge" not in line2


# ── from test_cross_claim_checks.py ────────────────────────────────────────────────
# Checks from the seed-145 review (2026-10-19): a link's mechanism must not
# run through another claim (edge gate, reliance); an outcome must not take
# its cause for granted (restatement gate, presupposition); an outcome's
# causes read out of the order of their links' strengths are recorded, never
# repaired (cause-order gate, advisory only); a starting-credence text must
# give a reason, not only its band (echo screen). The hypothesis' setting
# is tested in test_two_phase. Offline; judges stubbed.

GL_xc = {"x": "The yard opened the sea-water line", "y": "She sailed with the line open",
      "h": "A handwheel within reach of the plates", "z": "The ship was lost"}


EDGE_xc = {"source": "x", "target": "y", "up": 3.0, "down": 0.33}


_D_xc = FakeView(claims={k: "c1" for k in GL_xc}, glossary=GL_xc, emap={("x", "y"): EDGE_xc},
                     must_read=lambda e: "it must read moderate",
                     terr=lambda n: "")


def test_edge_reliance_on_another_claim_is_confirmed_and_routed():
    seen = []
    est = FactorEstimate(up=3.0, down=0.33, relies_on="h", relied_words="one handwheel")
    f = qc.check_factors(scripted_client(est, est, seen=seen), EDGE_xc, GL_xc["x"], GL_xc["y"],
                         "rel", 3.0, 0.33, case_claims=GL_xc)
    assert f["kind"] == "relies_on" and f["confirmed"] and f["relies_on"] == ["h"]
    # the whole case rides in the cached system prompt, never the message
    assert "THE CASE'S CLAIMS" in seen[0][1] and GL_xc["h"] in seen[0][1]
    assert GL_xc["h"] not in seen[0][2]
    ((item, kind, line),) = route_edge(_D_xc, f)
    assert item == ("reason", ("x", "y")) and kind == "relies_on:h"
    assert "“one handwheel”" in line and GL_xc["h"] in line
    # one cached prompt for every edge: nothing per-edge beyond X, Y and
    # the account rides in the message
    assert seen[0][2].count("\n") == 2
    # nor is the link's own gate (about its mechanism by design)
    est = FactorEstimate(up=3.0, down=0.33, relies_on="h")
    assert qc.check_factors(scripted_client(est), EDGE_xc, GL_xc["x"], GL_xc["y"], "rel", 3.0,
                            0.33, case_claims=GL_xc, own_gates=("h",)) is None
    # X and Y themselves, and unknown ids, are never "another claim"
    for rid in ("x", "y", "nope"):
        est = FactorEstimate(up=3.0, down=0.33, relies_on=rid)
        assert qc.check_factors(scripted_client(est), EDGE_xc, GL_xc["x"], GL_xc["y"], "rel",
                                3.0, 0.33, case_claims=GL_xc) is None


def test_presupposed_cause_rewrites_the_outcome_claim():
    v = RestatementVerdict(restatement=False, presupposes_cause=True,
                           presupposed="sailed from the yard")
    f = qc.check_restatement(scripted_client(v, v), EDGE_xc, GL_xc["x"], GL_xc["y"])
    assert f["kind"] == "presupposes" and f["confirmed"]
    ((item, kind, line),) = route_restatement(_D_xc, f)
    assert item == ("prop", "y") and kind == "presupposes:x"
    assert "“sailed from the yard”" in line
    # flagged once, then cleared: advisory, never repaired
    clean = RestatementVerdict(restatement=False)
    f = qc.check_restatement(scripted_client(v, clean, clean), EDGE_xc, GL_xc["x"], GL_xc["y"])
    assert f["advisory"]


def test_cause_order_records_an_inverted_pair_as_advisory():
    graph = {"edges": [{"source": "x", "target": "z", "up": 1.3, "down": 0.77},
                       {"source": "h", "target": "z", "up": 3.3, "down": 0.3},
                       {"source": "y", "target": "z", "up": 1.6, "down": 0.6}]}
    pairs = qc.cause_order_pairs(graph)
    # every pair of the outcome's causes a band or more apart; ids sorted,
    # the stronger named
    assert pairs == {"z": [("h", "x", "h"), ("h", "y", "h"), ("x", "y", "y")]}
    inverted = CauseOrderVerdict(pairs=[
        CausePair(first="h", second="x", stronger="second", why="x nearly sinks her"),
        CausePair(first="h", second="y", stronger="comparable"),
        CausePair(first="x", second="y", stronger="comparable")])
    _keys, fails = qc.run_cause_order_check(scripted_client(inverted, inverted), graph, GL_xc, 1)
    (f,) = fails
    # recorded for the whole-case review, never repaired
    assert f["confirmed"] and f["advisory"]
    assert [(r["weaker"], r["stronger"]) for r in f["inversions"]] == [("x", "h")]
    row = next(g for g in stage2.CHECK_ROWS if g.name == "cause_order")
    assert row.route(_D_xc, f) == []
    fine = CauseOrderVerdict(pairs=[CausePair(first="h", second="x", stronger="first")])
    assert qc.run_cause_order_check(scripted_client(fine), graph, GL_xc, 1)[1] == []


def test_echo_screen_catches_a_band_only_starting_credence_text():
    cores = {"a": "Going in, this is very unlikely to be true, but is possible.",
             "b": "very unlikely, starting out.",
             "c": "Deep moorings are costly and placed for long programmes; this "
                  "is very unlikely from the outset."}
    assert [f["node"] for f in qc.blurb_echoes(cores)] == ["a", "b"]


def test_definition_parts_and_the_converse():
    """Read plainly: a part the whole does not need is its misfit; a whole
    the parts leave open (the converse fails) is the whole-level
    "not_settled" misfit, routed to the part written last."""
    from nl_wrapper.schemas import DefinitionPart, DefinitionVerdict
    from nl_wrapper.stage2 import route_misfit
    v = DefinitionVerdict(parts=[
        DefinitionPart(part="a", holds=False, why="another valve type would do"),
        DefinitionPart(part="b", holds=True)],
        converse_holds=False, converse_why="the valves could lie elsewhere")
    fails = qc.check_definition(scripted_client(v, v), "w", "the whole", {"a": "A", "b": "B"})
    (f,) = fails
    assert f["confirmed"]
    kinds = {(m["part"], m["kind"]) for m in f["misfits"]}
    assert kinds == {("a", "not_necessary"), ("*", "not_settled")}
    d = FakeView(claims={"a": "c1", "b": "c1", "w": "c1"},
                        glossary={"w": "W", "a": "A", "b": "B"},
                        parts_of={"w": ["a", "b"]}, hyp_id="h", planned={},
                        terr=lambda n: "",
                        repair_pick=lambda ns: sorted(ns)[-1],
                        nrole=lambda p, t: (p, t, "the whole it is a part of"))
    routed = {(item, kind) for item, kind, _l in route_misfit(d, f)}
    assert (("prop", "b"), "definition:*:not_settled") in routed
    assert (("prop", "a"), "definition:a:not_necessary") in routed


def test_credence_grounds_lean_on_a_claim_or_invent_a_fact():
    from nl_wrapper.schemas import CredenceEstimate
    from nl_wrapper.stage2 import route_credence
    seen = []
    lean = CredenceEstimate(probability=0.7, grounds="claim", grounds_claim="h",
                            grounds_words="where a handwheel is reachable")
    f = qc.check_credence(scripted_client(lean, lean, seen=seen), "x", GL_xc["x"], "b", 0.7,
                          case_claims=GL_xc, setting="A harbour town")
    assert f["kind"] == "grounds" and f["leans_on"] == ["h"] and f["confirmed"]
    assert "The setting: A harbour town" in seen[0][1] and GL_xc["h"] in seen[0][1]
    ((item, kind, _l),) = route_credence(_D_xc, f)
    assert item == ("blurb", "x") and kind == "grounds:h"
    made_up = CredenceEstimate(probability=0.7, grounds="invented")
    f = qc.check_credence(scripted_client(made_up, made_up), "x", GL_xc["x"], "b", 0.7,
                          case_claims=GL_xc)
    assert f["invented"]
    # its own claim is never "another claim"
    own = CredenceEstimate(probability=0.7, grounds="claim", grounds_claim="x")
    assert qc.check_credence(scripted_client(own), "x", GL_xc["x"], "b", 0.7,
                             case_claims=GL_xc) is None


def test_link_accounts_that_assume_opposite_things_rewrite_both():
    from nl_wrapper.schemas import LinkConflict, LinkConsistencyVerdict
    from nl_wrapper.stage2 import route_link_consistency
    graph = {"edges": [{"source": "x", "target": "z"}, {"source": "h", "target": "z"}]}
    rel = {("x", "z"): "rel x", ("h", "z"): "rel h"}
    assert qc.link_consistency_targets(graph, rel) == {"z": ["h", "x"]}
    v = LinkConsistencyVerdict(conflicts=[LinkConflict(a="x", b="h", fact="cash in hand")])
    _keys, (f,) = qc.run_link_consistency_check(scripted_client(v, v), graph, GL_xc, rel, 1)
    assert f["confirmed"] and f["conflicts"][0]["pair"] == ["h", "x"]
    d = FakeView(emap={("x", "z"): {}, ("h", "z"): {}},
                        narr={("x", "z"): "x", ("h", "z"): "h"},
                        claims={"x": "c1", "h": "c1"}, must_read=lambda e: "")
    routed = {(item, kind) for item, kind, _l in route_link_consistency(d, f)}
    assert routed == {(("reason", ("x", "z")), "conflict:h"),
                      (("reason", ("h", "z")), "conflict:x")}


def test_observation_direction_against_the_reports_number():
    """Read as stated with its own claim, the observation must point the
    way its number does (a broad slick against a "thin sheen" claim points
    down; a number that raises the claim then mismatches). A confirmed
    mismatch rewrites the observation; "neither" is advisory only."""

    from nl_wrapper import qc, stage2
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import ObservationIndependence

    def judge(*verdicts):
        seq = iter(verdicts)
        return LLMClient(mock=lambda kind, schema, system, user: (
            ScreeningVerdict(beyond=[]) if kind == "qc_screening" else next(seq)))

    down = ObservationIndependence(restates_claim=False, points="less likely",
                                   points_why="a broad slick is no thin sheen")
    f = qc.check_observation(judge(down, down), "n3", "A thin sheen", "obs", {},
                             factor=3.0)
    assert f["kind"] == "direction_mismatch" and f["confirmed"]
    assert (f["points"], f["number_points"]) == ("less likely", "likelier")
    ((item, kind, line),) = stage2.route_observation(
        FakeView(claims={"n3": "c1"}, glossary={}), f)
    assert item == ("evidence", "n3") and kind == "observation_direction"
    assert "broad slick" in line
    # agreeing with the number passes; "neither" is recorded, never repaired
    assert qc.check_observation(judge(down), "n3", "c", "obs", {}, factor=0.3) is None
    flat = ObservationIndependence(restates_claim=False, points="neither")
    f = qc.check_observation(judge(flat, flat), "n3", "c", "obs", {}, factor=3.0)
    assert f["kind"] == "reads_neutral" and f["advisory"]


def test_world_vocabulary_and_places_are_not_flagged():
    """s145 opus-29-oct: Pier 9 turns on certified landed weight, and ten
    texts were warned for "weight"; Meridian's one shared-source residual
    was "Cardiff", the place two sources sat in."""
    from nl_wrapper.schemas import Entity, EntityMention, EntityRegister
    texts = {"n1/evidence": "the tally book's landed weights", "e/if_true": "the prior weight"}
    hit = {f["item"]: f["words"] for f in qc.model_vocabulary(texts)}
    assert hit == {"e/if_true": ["prior", "weight"], "n1/evidence": ["weights"]}
    hit = {f["item"]: f["words"] for f in qc.model_vocabulary(
        texts, world_texts=["pay reckoned on certified landed weight"])}
    assert hit == {"e/if_true": ["prior"]}
    def reg(kind):
        return EntityRegister(entities=[Entity(name="Cardiff", kind=kind, mentions=[
            EntityMention(item="n3/source"), EntityMention(item="n6/source")])])
    assert qc.entity_shared_sources(reg("place")) == []
    assert [f["entity"] for f in qc.entity_shared_sources(reg("institution"))] == ["Cardiff"]


def test_screening_is_its_own_call_with_the_question_in_dispute_first():
    """s145 opus-29-oct: as one question of six, screening off caught 1 of
    5 reports two reviews found bearing beyond their claims; asked alone it
    caught 3 and a partial. It is its own call (qc_screening), the question
    in dispute named first in its case; a report reaching the question in
    dispute is routed for it first."""
    seen = []
    hit = ScreeningVerdict(beyond=[BeyondClaim(claim="n5", when="true", why="the agent's house"),
                                   BeyondClaim(claim="h", when="both", why="a few hundred tons")])

    def stub(kind, schema, system, user):
        seen.append((kind, system, user))
        return hit if kind == "qc_screening" else ObservationIndependence(restates_claim=False)
    case = {"claims": {"h": "She forged the manifests", "n5": "N5", "n13": "N13"},
            "hypothesis": "h",
            "reports": [{"claim": "n13", "source": "Marsh", "observation": "molasses"}]}
    f = qc.check_observation(LLMClient(mock=stub), "n13", "N13", "molasses", {},
                             case=case, source="Marsh")
    assert f["kind"] == "bears_beyond" and f["confirmed"]
    assert f["beyond_claim"] == "h" and f["beyond_claims"] == ["h", "n5"]
    assert f["beyond_why"] == "[if n13 is both] a few hundred tons"
    sys_screen = next(s for k, s, _u in seen if k == "qc_screening")
    assert "The question in dispute — h:" in sys_screen
    assert "  - h:" not in sys_screen.split("The case's claims:")[1]
    assert [k for k, _s, _u in seen].count("qc_observation") == 1


def test_a_link_account_about_a_nearby_fact_is_regenerated():
    """s145 opus-29-oct, Pier 9 n4 -> n3: the account moved "pier shore
    risks" where the claim is cargo insurance. A confirmed nearby version
    (or missing mechanism) regenerates the relation with the reading quoted;
    the claims are never rewritten."""
    from nl_wrapper.schemas import MechanismVerdict
    v = MechanismVerdict(nearby=True, nearby_why="pier shore risks, not cargo insurance")
    seen = []

    def stub(kind, schema, system, user):
        seen.append((kind, system))
        return v
    gl = {"n4": "The Mutual's loss", "n3": "The agency's cargo insurance", "n9": "x"}
    rel = {("n4", "n3"): "Should the cause hold, … Should it not, …",
           ("n9", "n3"): "Should the cause hold, … Should it not, …"}
    keys, (f, _g) = qc.run_mechanism_check(LLMClient(mock=stub), gl, rel, 1, prime=False)
    assert sorted(keys) == [("n4", "n3"), ("n9", "n3")]
    assert f["confirmed"] and f["kind"] == "nearby" and not f["missing"]
    assert {k for k, _s in seen} == {"qc_mechanism"}
    assert "THE CASE'S CLAIMS:" in seen[0][1] and "The agency's cargo insurance" in seen[0][1]
    d = FakeView(emap={("n4", "n3"): {}}, must_read=lambda e: "MUST")
    ((item, kind, line),) = stage2.route_mechanism(d, f)
    assert item == ("reason", ("n4", "n3")) and kind == "mechanism:nearby"
    assert "pier shore risks" in line and line.endswith("MUST")
    row = next(g for g in stage2.CHECK_ROWS if g.name == "mechanism")
    assert row in stage2.TEXT_CHECKS and row.route is stage2.route_mechanism
    # a claim not yet written: its account is not judged
    keys, _f = qc.run_mechanism_check(LLMClient(mock=stub), {"n4": "x"}, rel, 1, prime=False)
    assert keys == []


def test_a_link_half_against_the_setting_is_a_mechanism_finding():
    """s437 review C1: the "should it not" half of n0 -> n3 argued from "a
    result nobody has cause to reopen" while the setting reopens it. The
    mechanism judge sees the setting and asks whether either half
    contradicts it; a confirmed flag regenerates the account."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import MechanismVerdict
    sys_ = qc.mechanism_case_system({"a": "x"}, "An inquiry sits on the loss.")
    assert "THE CASE'S SETTING: An inquiry sits on the loss." in sys_

    def stub(kind, schema, system, user):
        return MechanismVerdict(nearby=False, setting=True,
                                setting_why="nobody reopening it, against the inquiry")
    f = qc.check_mechanism(LLMClient(mock=stub), "a", "b", "x", "y", "rel", system=sys_)
    assert f["kind"] == "setting" and f["setting"] and f["confirmed"]
    assert "against the inquiry" in f["note"]
    d = FakeView(emap={("a", "b"): "e1"}, must_read=lambda e: "")
    (_k, kind, line), = stage2.route_mechanism(d, f)
    assert "relies on something the case's setting says is not so" in line
    # the repair keeps the account to its two claims (ruling P17, R-B5)
    assert "a process of these two claims alone" in line and "the case states" not in line


def test_an_event_the_claims_leave_free_to_come_first_is_not_produced():
    """s437 n0 -> n19 and Junction 9 n0 -> n18: an outcome tied to a time
    that could as well have come before its cause. The restatement judge's
    "can X bring Y about" question names that case."""
    assert "could as well have come BEFORE X" in " ".join(qc.RESTATEMENT_SYSTEM.split())


def test_register_conflicts_read_by_the_numbers():
    """s437 review: four name conflicts were a claim against its own report
    that LOWERS it (counter-evidence by design) — dropped; one whose report
    should RAISE its claim (n16) stays; a conflict between two different
    claims becomes a hint for the "cannot both hold" questions."""
    from nl_wrapper.schemas import EntityConflict, EntityRegister
    reg = EntityRegister(entities=[], conflicts=[
        EntityConflict(entity="the poll papers", items=["n3", "n3/evidence"],
                       note="n3 has them gone; n3/evidence finds them sealed"),
        EntityConflict(entity="the tidewaiter", items=["n16", "n16/evidence"],
                       note="moved, against struck off"),
        EntityConflict(entity="the poll", items=["n7", "n8/evidence"],
                       note="proxy papers, against a polling-day hall"),
        # a register read before `items`: the tags are read from the note
        EntityConflict(entity="the papers", note="n3 against n3/evidence")])
    strand_of = {n: "s" for n in ("n3", "n7", "n8", "n16")}
    w = qc.entity_name_warnings(reg, strand_of, lowers={"n3"})
    assert [x["entity"] for x in w if x["kind"] == "name_conflict"] == [
        "the tidewaiter", "the poll"]
    assert qc.conflict_pairs(reg, set(strand_of)) == {
        frozenset(("n7", "n8")): "the poll: proxy papers, against a polling-day hall"}


def test_conflict_hints_reach_the_isolation_question_only():
    """A register conflict is a hint for isolation's "cannot both hold"
    (`excludes`), which its system prompt explains; restatement has no
    question it fits, so it is never sent there (ruling P24, R-B12)."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import IsolationVerdict, RestatementVerdict
    seen = []

    def stub(kind, schema, system, user):
        seen.append(user)
        return (IsolationVerdict(links=[]) if schema is IsolationVerdict else
                RestatementVerdict(restatement=False, brings_about=True,
                                   combination_a="ordinary", combination_b="ordinary"))
    gl = {"a": "x", "b": "y", "H": "h"}
    qc.check_isolation(LLMClient(mock=stub), "a", gl, [], [], ["b"], system="s",
                       hyp_id="H", hints={"b": "the poll: proxy papers vs a hall"})
    qc.check_restatement(LLMClient(mock=stub), {"source": "a", "target": "b", "up": 2.0,
                                                "down": 0.5}, "x", "y")
    assert ("NOTE: a reading of the whole case set a and b at odds" in seen[0]
            and "Judge it yourself" in seen[0] and "at odds (the poll" in seen[0])
    assert "NOTE" not in seen[1] and "COMBINATION A" in seen[1]
    assert "A request may end with a NOTE" in qc.ISOLATION_CHECK_SYSTEM
    # a link with no direction is shown no combinations (none is read)
    qc.check_restatement(LLMClient(mock=stub), {"source": "a", "target": "b"}, "x", "y")
    assert "COMBINATION" not in seen[2]
