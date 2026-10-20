"""The observation must be DISTINCT from the claim it evidences (team review
of the gen20b-s17 KIC-9 pack, 2026-10-13: v12's observation v31 re-read the
same plate collection for the same regularity). Three layers:
  - the writer prompt's CLAIM vs OBSERVATION guide (reasons.EVIDENCE_SYSTEM);
  - the observation gate's restatement question (`restates_claim`), routed
    to evidence regeneration, over EVERY evidence node (linked claims or
    not);
  - the zero-call observation-overlap screen (qc.observation_overlap),
    calibrated on the pack's 19 pairs.
Offline."""
from types import SimpleNamespace

import pytest
from _kic9_pack import (
    KIC9_CLAIMS,
    KIC9_HYPOTHESIS,
    KIC9_OBSERVATIONS,
    KIC9_WORLD,
)

from nl_wrapper import decoration, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import ObservationIndependence

EXEMPT = (KIC9_HYPOTHESIS, KIC9_WORLD)


def test_writer_prompt_carries_the_claim_vs_observation_guide():
    s = reasons.EVIDENCE_SYSTEM
    assert "STATE OF THE WORLD" in s and "INSTRUMENT'S READING" in s
    assert "never re-asserts the claim's content" in s
    assert "GOOD:" in s and "BAD:" in s


# ── the observation gate's restatement question ─────────────────────────

def _judge(verdict):
    seen = []

    def stub(kind, schema, system, user):
        assert kind == "qc_observation"
        seen.append((system, user))
        return verdict
    return LLMClient(mock=stub), seen


def test_restates_claim_defaults_to_pass():
    assert ObservationIndependence(bears_beyond=False).restates_claim is False
    c, seen = _judge(ObservationIndependence(bears_beyond=False))
    assert qc.check_observation(c, "v12", KIC9_CLAIMS["v12"],
                                KIC9_OBSERVATIONS["v12"], {}) is None
    system, user = seen[0]
    assert "RE-ASSERT its own claim" in system
    assert "(none)" in user                  # no linked claims, still judged


def test_restates_claim_is_a_failure_kind_and_routes_to_evidence_regen():
    said = "faint points clustering at regular spacings"
    c, _ = _judge(ObservationIndependence(
        bears_beyond=False, restates_claim=True, restated=said,
        note="the plate re-scan finds the claimed periodic fading"))
    f = qc.check_observation(c, "v12", KIC9_CLAIMS["v12"],
                             KIC9_OBSERVATIONS["v12"],
                             {"v0": KIC9_CLAIMS["v0"]})
    assert f["kind"] == "restates_claim" and f["restates_claim"] is True
    assert f["bears_beyond"] is False and f["restated"] == said
    d = SimpleNamespace(owner={"v12": "c1"})
    routed = decoration._route_observation(d, f)
    assert len(routed) == 1
    key, kind, line = routed[0]
    assert key == ("evidence", "v12") and kind == "observation_restates"
    assert said in line and "RE-ASSERTS" in line


def test_denies_claim_is_a_failure_kind_and_routes_to_evidence_regen():
    """An observation that DENIES its claim (the claim's negation behind an
    instrument wrapper) fails too: a verdict, not a reading. It defaults
    to pass, and the gate's prompt asks the question."""
    assert ObservationIndependence(bears_beyond=False).denies_claim is False
    assert "DENY its own claim" in qc.OBSERVATION_GATE_SYSTEM
    # negative evidence (a report that lowers the claim's odds, LR+ < 1) is
    # legitimate and is not a denial, however strong
    assert "Evidence AGAINST a claim is legitimate" in qc.OBSERVATION_GATE_SYSTEM
    assert "however strongly" in qc.OBSERVATION_GATE_SYSTEM
    assert "denies_claim (true or false)" in qc.OBSERVATION_GATE_SYSTEM
    said = "the waterwheel turning freely every day"
    c, _ = _judge(ObservationIndependence(
        bears_beyond=False, denies_claim=True, denied=said,
        note="the gauge reading says the wheel was not jammed"))
    f = qc.check_observation(c, "v12", "The waterwheel stood jammed.",
                             f"The mill log records {said}.", {})
    assert f["kind"] == "denies_claim" and f["denies_claim"] is True
    assert f["restates_claim"] is False and f["denied"] == said
    routed = decoration._route_observation(SimpleNamespace(owner={"v12": "c1"}), f)
    assert [k for _, k, _ in routed] == ["observation_denies"]
    assert said in routed[0][2] and "DENIES" in routed[0][2]
    # the writer is told an observation never says the claim is false
    assert "is true or that it is false" in reasons.EVIDENCE_SYSTEM


def test_both_verdicts_route_both_repairs():
    c, _ = _judge(ObservationIndependence(
        bears_beyond=True, beyond_claim="v0", restates_claim=True,
        restated="x", note="n"))
    f = qc.check_observation(c, "v12", "claim", "obs", {"v0": "H"})
    kinds = [k for _, k, _ in decoration._route_observation(
        SimpleNamespace(owner={"v12": "c1"}, glossary={"v0": "H"}), f)]
    assert kinds == ["observation_restates", "observation_beyond:v0"]


def test_screening_off_failure_names_the_other_claim():
    """With its own claim known, a report that still bears on another
    claim (the hypothesis included) fails; ids outside the case and the
    report's own claim never count."""
    assert "SCREENING OFF" in qc.OBSERVATION_GATE_SYSTEM
    c, _ = _judge(ObservationIndependence(bears_beyond=True, beyond_claim="v0",
                                          beyond_why="shows the dispersal"))
    f = qc.check_observation(c, "v12", "claim", "obs", {"v0": "H"})
    assert f["kind"] == "bears_beyond" and f["beyond_claim"] == "v0"
    (item, kind, line), = decoration._route_observation(
        SimpleNamespace(owner={"v12": "c1"}, glossary={"v0": "H"}), f)
    assert kind == "observation_beyond:v0" and "shows the dispersal" in line
    for rid in ("v12", "nope"):
        c, _ = _judge(ObservationIndependence(bears_beyond=True, beyond_claim=rid))
        assert qc.check_observation(c, "v12", "claim", "obs", {"v0": "H"}) is None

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
    base = pipeline.oracle_mock(doc)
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
                       log=lambda *_: None)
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
    observation, so a claim with NO linked claims is gated too."""
    graph = {"edges": [{"source": "a", "target": "h"}]}
    gl = {"a": "A holds", "b": "B holds", "h": "H holds"}
    texts = {"a": {"observation": "obs a"}, "b": {"observation": "obs b"}}
    assert qc.linked_claims(graph).get("b") is None
    row = next(g for g in decoration.GATES if g.name == "observation")
    d = SimpleNamespace(evidence_texts=texts,
                        linked_of=qc.linked_claims(graph))
    assert row.universe(d, gl) == {"a", "b"}
    c, seen = _judge(ObservationIndependence(bears_beyond=False))
    keys, fails = qc.run_observation_gate(c, graph, gl, texts, workers=1,
                                          prime=False)
    assert sorted(keys) == ["a", "b"] and fails == []
    assert any("(none)" in u for _, u in seen)


# ── the deterministic overlap screen ────────────────────────────────────

def _rows():
    return {r["node"]: r for r in qc.observation_overlap_scores(
        KIC9_OBSERVATIONS, KIC9_CLAIMS, exempt_texts=EXEMPT)}


def test_overlap_screen_flags_v12_v31():
    rows = _rows()
    assert rows["v12"]["level"] == "failure"
    assert set(rows["v12"]["shared"]) == {"bellamy", "collection", "plate"}
    fails = qc.observation_overlap({"v12": KIC9_OBSERVATIONS["v12"]},
                                   KIC9_CLAIMS, exempt_texts=EXEMPT)
    assert [f["node"] for f in fails] == ["v12"]
    assert fails[0]["check"] == "observation_overlap"


def test_overlap_screen_flags_v12_without_the_rest_of_the_pack():
    gl = {"v0": KIC9_CLAIMS["v0"], "v12": KIC9_CLAIMS["v12"]}
    fails = qc.observation_overlap({"v12": KIC9_OBSERVATIONS["v12"]}, gl,
                                   exempt_texts=EXEMPT)
    assert [(f["node"], f["level"]) for f in fails] == [("v12", "failure")]


def test_overlap_screen_passes_a_clearly_distinct_pair():
    gl = {"v0": KIC9_CLAIMS["v0"], "v12": KIC9_CLAIMS["v12"]}
    obs = {"v12": "The Okafor survey's spectra from two recent dimming "
                  "episodes show the star's colour shifting redward in each."}
    assert qc.observation_overlap(obs, gl, exempt_texts=EXEMPT) == []
    assert _rows()["v5"]["level"] is None and _rows()["v5"]["score"] == 0


def test_overlap_screen_calibration_on_the_pack():
    """The pack's flag set at the calibrated threshold (3 shared distinctive
    words AND >= 0.25 of the claim's): failures v10, v12, v15; warnings
    (the observation names its own instrument) v14, v19; 14 clean."""
    rows = _rows()
    assert len(rows) == 19
    by = {lvl: sorted((n for n, r in rows.items() if r["level"] == lvl),
                      key=lambda n: int(n[1:]))
          for lvl in ("failure", "warning", None)}
    assert by["failure"] == ["v10", "v12", "v15"]
    assert by["warning"] == ["v14", "v19"]
    assert rows["v14"]["own_instrument"] == "ilbery"
    assert len(by[None]) == 14


def test_furniture_and_subject_name_are_not_distinctive():
    rows = _rows()
    assert all("kic-9" not in r["shared"] for r in rows.values())
    # mock-style texts: one shared id token never reaches the floor
    gl = {"v1": "claim v1 holds"}
    assert qc.observation_overlap({"v1": "v1 archive logs v1 report v1 filed"},
                                  gl) == []


@pytest.mark.parametrize("level", ["failure", "warning"])
def test_overlap_det_row_splits_levels(level):
    d = SimpleNamespace(
        evidence_texts={k: {"observation": v}
                        for k, v in KIC9_OBSERVATIONS.items()},
        pv_exempt=EXEMPT)
    det = decoration.OBSERVATION_OVERLAP
    assert det in decoration.DETS and det.name in decoration.QC_DET
    got = det.check(d, KIC9_CLAIMS) if level == "failure" else det.warnings(d, KIC9_CLAIMS)
    assert {f["level"] for f in got} == {level}
    if level == "failure":
        routed = decoration._route_observation_overlap(
            SimpleNamespace(owner={"v12": "c"}),
            next(f for f in got if f["node"] == "v12"))
        assert routed[0][:2] == (("evidence", "v12"), "observation_overlap")
        assert "'bellamy'" in routed[0][2]
