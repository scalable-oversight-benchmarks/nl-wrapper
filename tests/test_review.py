"""The whole-graph review (stage 4, docs/graph-review-spec.md): the number
arithmetic, the pre-screen's rules, stage-then-commit, and the review end to
end on the oracle mock."""
import hashlib
import json
import math
import random
from pathlib import Path

import pytest
from _support import needs_pf

from nl_wrapper import calibration as C
from nl_wrapper import review as R
from nl_wrapper.schemas import ReviewAction, ReviewFinding, ReviewResult

SHOWCASE = Path(__file__).resolve().parent.parent / "examples" / "showcase-20.causal-graph.json"


# ── numbers ─────────────────────────────────────────────────────────────────

def test_band_factor_stays_in_band_and_near_the_median():
    for i, (lo, hi, _n, _w, rep) in enumerate(C.FACTOR_BINS):
        for s in range(300):
            f = R.band_factor(i, random.Random(s))
            assert lo < f < hi, (i, f)
            if not math.isinf(hi):
                dist = min(math.log(rep / lo), math.log(hi / rep))
                assert abs(math.log(f / rep)) <= dist / 2 + 1e-12


def test_item_noise_is_reproducible_and_item_specific():
    a = R.band_factor(2, R.item_rng(7, "w:A->B"))
    assert a == R.band_factor(2, R.item_rng(7, "w:A->B"))
    assert a != R.band_factor(2, R.item_rng(8, "w:A->B"))


@pytest.mark.parametrize("q", [0.5, 0.3, 0.8])
def test_weight_for_factor_lands_the_stronger_half(q):
    w = R.weight_for_factor(4.0, q, -1)
    up, down = 2 ** ((1 - q) * w), 2 ** (-q * w)
    assert max(up, 1 / up, down, 1 / down) == pytest.approx(4.0)
    assert w < 0


@needs_pf
def test_weight_edits_keep_the_starting_credence_and_scale_the_gate():
    from nl_wrapper import causal_graph as cg
    g = cg.graph_from_document(SHOWCASE.read_text())
    before = cg.starting_credence(g, g["H"])
    w = cg.edge_weight(g, "C2", "H")
    wg = next(gt.weight_when_gated for gt in g._cpd(g["H"]).gates if gt.modulates.id == "C2")
    rec = cg.set_edge_weights(g, "H", {"C2": -w})          # a flip: the gate flips too
    assert cg.starting_credence(g, g["H"]) == pytest.approx(before, abs=1e-9)
    assert rec["gates"]["G2"] == pytest.approx((wg, -wg))
    cg.check_document(g)
    with pytest.raises(ValueError):
        cg.set_edge_weights(g, "H", {"G1": 1.0})            # a gate source's own link
    with pytest.raises(ValueError):
        cg.set_edge_weights(g, "H", {"A2": 0.0})            # only a deletion zeroes a weight


@needs_pf
def test_report_rows_round_trip():
    from nl_wrapper import causal_graph as cg
    g = cg.graph_from_document(SHOWCASE.read_text())
    p1, p0 = cg.report_rows(g, "A0")
    cg.set_report_rows(g, "A0", p0, p1)
    assert cg.report_rows(g, "A0") == pytest.approx((p0, p1))


# ── the run fixtures (oracle mock) ──────────────────────────────────────────

def _client(doc):
    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient
    return LLMClient(mock=pipeline.oracle_mock(json.loads(doc)))


@pytest.fixture(scope="module")
def plain_run(tmp_path_factory):
    """A finished, un-reviewed mock run folder of the showcase graph."""
    from nl_wrapper import pipeline
    pytest.importorskip("probability_flow")
    folder = tmp_path_factory.mktemp("plain")
    doc = SHOWCASE.read_text()
    res = pipeline.run(_client(doc), json.loads(doc), negate_hypothesis=False,
                       checkpoint_path=str(folder / "decoration_checkpoint.json"),
                       log=lambda *_: None)
    (folder / pipeline.DOCUMENT_FILE).write_text(res["document"])
    (folder / "qc_report.json").write_text(json.dumps(res["qc"], default=str))
    return folder


def _state(folder, tmp_path):
    from nl_wrapper import causal_graph as cg
    from nl_wrapper import pipeline
    doc = (folder / pipeline.DOCUMENT_FILE).read_text()
    d, doc, _qc = R.load_folder(folder, _client(doc), scratch=tmp_path, log=lambda *_: None)
    st = R.ReviewState(d=d, doc=doc, log=lambda *_: None)
    st.q = {n: i.q for n, i in cg.load(doc).nodes.items()}
    return st


def _finding(i, sev, action, fallback=None):
    return ReviewFinding(id=f"F{i}", severity=sev, items=list(action.items),
                         action=action, fallback=fallback or ReviewAction())


# ── the pre-screen ──────────────────────────────────────────────────────────

@needs_pf
def test_prescreen_refuses_illegal_and_contradictory_edits(plain_run, tmp_path):
    st = _state(plain_run, tmp_path)
    up = R.BAND_NAMES[min(R.link_band(st.d.emap[("A1", "A2")]) + 1, 6)]
    down = R.BAND_NAMES[max(R.link_band(st.d.emap[("A1", "A2")]) - 1, 0)]
    res = ReviewResult(verdict="not_ready", findings=[
        # opposite shifts on one link: both refused
        _finding(1, "major", ReviewAction(type="shift_weight", items=["A1", "A2"], to_band=up)),
        _finding(2, "major", ReviewAction(type="shift_weight", items=["A1", "A2"], to_band=down)),
        # D inhibits H while A2 promotes it: no swap; the fallback is taken
        _finding(3, "major", ReviewAction(type="swap_weights", items=["H", "D", "A2"]),
                 ReviewAction(type="record")),
        # no restricted edit on the hypothesis
        _finding(4, "critical", ReviewAction(type="rewrite_claim", items=["H"])),
        # structure: proposals, with their legality
        _finding(5, "major", ReviewAction(type="add_edge", items=["A0", "B1"], to_band="weak",
                                          direction="promotes")),
        _finding(6, "major", ReviewAction(type="delete_part", items=["B1"])),
        _finding(7, "major", ReviewAction(type="delete_gate", items=["G1"])),
    ])
    units, planned = R.prescreen(st, res)
    by = {p.finding.id: p for p in planned}
    assert by["F1"].status == by["F2"].status == "refused"
    assert by["F3"].action.type == "record" and "opposite directions" in by["F3"].reason
    assert by["F4"].status == "record" and "hypothesis" in by["F4"].reason
    assert by["F5"].status == "proposal" and "cluster" in by["F5"].reason
    assert by["F6"].status == "proposal" and "fewer than two" in by["F6"].reason
    assert by["F7"].status == "proposal" and by["F7"].reason == "legal proposal"
    assert units == []


@needs_pf
def test_prescreen_admits_by_severity_then_size_within_the_limit(plain_run, tmp_path):
    st = _state(plain_run, tmp_path)
    links = [k for k, e in st.d.emap.items() if R.link_band(e) is not None][:12]
    findings = []
    for i, (s, t) in enumerate(links):
        cur = R.link_band(st.d.emap[(s, t)])
        target = R.BAND_NAMES[cur + 1 if cur < 6 else cur - 1]
        findings.append(_finding(i, "minor" if i == 0 else "major",
                                 ReviewAction(type="shift_weight", items=[s, t], to_band=target)))
    units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=findings))
    admitted = [p for u in units for p in u]
    assert len(admitted) == R.LIMITS["number"] == 10
    dropped = [p for p in planned if p.status == "not_applied"]
    assert len(dropped) == len(links) - 10
    assert any(p.finding.severity == "minor" for p in dropped)     # the minor one goes first


@needs_pf
def test_merged_edits_on_one_link_form_one_unit(plain_run, tmp_path):
    st = _state(plain_run, tmp_path)
    cur = R.link_band(st.d.emap[("A1", "A2")])
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="shift_weight", items=["A1", "A2"],
                                          to_band=R.BAND_NAMES[cur + 1])),
        _finding(2, "major", ReviewAction(type="regen_relation", items=["A1", "A2"])),
    ])
    units, _planned = R.prescreen(st, res)
    assert len(units) == 1 and {p.finding.id for p in units[0]} == {"F1", "F2"}


# ── stage-then-commit ──────────────────────────────────────────────────────

@needs_pf
def test_a_failed_unit_commits_nothing(plain_run, tmp_path, monkeypatch):
    st = _state(plain_run, tmp_path)
    d = st.d
    doc0, rel0 = st.doc, dict(d.relations)
    up0 = d.emap[("A1", "A2")]["up"]
    cur = R.link_band(d.emap[("A1", "A2")])
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="shift_weight", items=["A1", "A2"],
                                          to_band=R.BAND_NAMES[cur + 1])),
        _finding(2, "major", ReviewAction(type="regen_relation", items=["A1", "A2"])),
    ])
    units, _ = R.prescreen(st, res)

    def boom(*_a, **_k):
        raise RuntimeError("writer down")
    monkeypatch.setattr(d, "write_relations", boom)
    assert R.execute_unit(st, units[0]) is False
    assert st.doc == doc0 and d.relations == rel0
    assert d.emap[("A1", "A2")]["up"] == up0                    # numbers restored too
    assert all(p.status == "carry_over" and p.failure_log for p in units[0])
    assert "writer down" in units[0][0].failure_log[0]


# ── end to end ─────────────────────────────────────────────────────────────

def _credences(doc):
    from nl_wrapper import causal_graph as cg
    return {n: round(i.starting_credence, 9) for n, i in cg.load(doc).nodes.items()}


@needs_pf
def test_review_folder_end_to_end(plain_run, tmp_path):
    from nl_wrapper import pipeline
    ck = plain_run / "decoration_checkpoint.json"
    ck_hash = hashlib.sha256(ck.read_bytes()).hexdigest()
    doc = (plain_run / pipeline.DOCUMENT_FILE).read_text()
    out = tmp_path / "review"
    res = R.review_folder(plain_run, _client(doc), out=out, log=lambda *_: None)
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == ck_hash   # the run's own checkpoint
    for f in ("decorated-causal-graph.json", "decorated-causal-graph.pre-review.json",
              "review.json", "review.md", "qc_report.json"):
        assert (out / f).exists(), f
    new = json.loads(res["document"])
    edits = new["metadata"]["review"]["edits"]
    assert {e["action"] for e in edits} >= {"flip_sign", "shift_weight", "swap_weights",
                                            "shift_report", "flip_report"}
    # R2: no edit moved any claim's starting credence
    assert _credences(res["document"]) == _credences(res["pre_review_document"])
    plan = {p["id"]: p for p in res["review"]["round1"]["plan"]}
    assert any(p["status"] == "proposal" for p in res["review"]["round1"]["plan"])
    assert all(p["status"] in ("committed", "proposal", "record") for p in plan.values())
    rep = res["qc_report"]["final_report"]
    assert rep["regressions"] == {} and rep["spill_over"] == {}
    # the final review read the case cold
    assert "review" not in json.loads(R.strip_for_final(res["document"])).get("metadata", {})


@needs_pf
def test_report_only_changes_nothing(plain_run, tmp_path):
    from nl_wrapper import pipeline
    doc = (plain_run / pipeline.DOCUMENT_FILE).read_text()
    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient
    calls, base = [], pipeline.oracle_mock(json.loads(doc))

    def counting(kind, **kw):
        calls.append(kind)
        return base(kind, **kw)
    client = LLMClient(mock=counting)
    res = R.review_folder(plain_run, client, out=tmp_path / "ro",
                          report_only=True, log=lambda *_: None)
    assert res["document"] == doc                      # untouched
    assert res["review"]["report_only"] and res["review"]["round1"]["plan"]
    assert calls == ["review"]                         # step 1 alone: one call


@needs_pf
def test_pipeline_run_with_review():
    from nl_wrapper import pipeline
    doc = SHOWCASE.read_text()
    res = pipeline.run(_client(doc), json.loads(doc), negate_hypothesis=False,
                       review=True, log=lambda *_: None)
    assert res["review"]["round1"]["findings"]
    assert res["document"] != res["document_pre_review"]
    assert "final_report" in res["qc"] and "final_report" not in res["qc_pre_review"]


def test_rubric_parts():
    a, ab = R.rubric("A"), R.rubric("AB")
    assert "# Part A" in a and "# Part B" not in a and "regen_relation" not in a
    assert "# Part B" in ab and ab.startswith(a[:200])


def test_every_review_kind_is_routable():
    from nl_wrapper.client import TASK_KINDS
    kinds = {k for ks in TASK_KINDS.values() for k in ks}
    assert {"review", "review_permission", "review_edit"} <= kinds
