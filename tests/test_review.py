"""The whole-graph review (stage 3, the graph-review spec): the number
arithmetic, the pre-screen's rules, stage-then-commit, and the review end to
end on the oracle mock."""
import copy
import hashlib
import json
import math
import random
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from _support import needs_pf

from nl_wrapper import calibration as C
from nl_wrapper import issues
from nl_wrapper import review as R
from nl_wrapper.checkpoint import rebuild_decoration
from nl_wrapper.errors import InputError
from nl_wrapper.layout import DOCUMENT_FILE
from nl_wrapper.mock import MOCK_TOPIC, mock_factor_clause, oracle_mock
from nl_wrapper.schemas import ReviewAction, ReviewFinding, ReviewResult

SHOWCASE = Path(__file__).resolve().parent.parent / "examples" / "showcase-20.causal-graph.json"


# ── numbers ─────────────────────────────────────────────────────────────────

def test_band_factor_stays_in_band_near_the_median_and_is_seeded_per_item():
    for i, (lo, hi, _n, _w, rep) in enumerate(C.FACTOR_BINS):
        for s in range(300):
            f = R.band_factor(i, random.Random(s))
            assert lo < f < hi, (i, f)
            if not math.isinf(hi):
                dist = min(math.log(rep / lo), math.log(hi / rep))
                assert abs(math.log(f / rep)) <= dist / 2 + 1e-12
    # the noise is reproducible and item-specific
    a = R.band_factor(2, R.item_rng(7, "w:A->B"))
    assert a == R.band_factor(2, R.item_rng(7, "w:A->B"))
    assert a != R.band_factor(2, R.item_rng(8, "w:A->B"))


def _patch(monkeypatch, name, value):
    """Patch review's `name` wherever the package holds it: a function moved
    into a module of nl_wrapper/review is looked up in the module that calls
    it, so every module that imported it is patched (cleanup D6)."""
    import importlib
    import pkgutil
    for m in pkgutil.iter_modules(R.__path__):
        mod = importlib.import_module(f"nl_wrapper.review.{m.name}")
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, value)
    if hasattr(R, name):
        monkeypatch.setattr(R, name, value)


def test_weight_for_factor_lands_the_stronger_half_at_every_credence():
    def check(q):
        w = R.weight_for_factor(4.0, q, -1)
        up, down = 2 ** ((1 - q) * w), 2 ** (-q * w)
        assert max(up, 1 / up, down, 1 / down) == pytest.approx(4.0)
        assert w < 0
    failed = _failing_rows([(q, q) for q in (0.5, 0.3, 0.8)], check)
    assert not failed, failed


@needs_pf
def test_the_graph_edits_the_review_makes_keep_every_starting_credence():
    """What the review asks of causal_graph: a weight edit keeps the
    starting credence and flips a gate with its link; a link added or a claim
    removed moves no starting credence (R2, asserted in the adapters); a
    report's rows round-trip."""
    from nl_wrapper import causal_graph as cg

    def fresh():
        return cg.graph_from_document(SHOWCASE.read_text())
    g = fresh()
    c0 = cg.edits.credences(g)
    before = cg.starting_credence(g, g["H"])
    w = cg.edge_weight(g, "C2", "H")
    rec = cg.set_edge_weights(g, "H", {"C2": -w})          # a flip: the gate flips too
    assert cg.starting_credence(g, g["H"]) == pytest.approx(before, abs=1e-9)
    wg_before, wg_after = rec["gates"]["G2"]
    assert wg_before and wg_after == pytest.approx(-wg_before)
    cg.check_document(g)
    with pytest.raises(ValueError):
        cg.set_edge_weights(g, "H", {"G1": 1.0})            # a gate source's own link
    with pytest.raises(ValueError):
        cg.set_edge_weights(g, "H", {"A2": 0.0})            # only a deletion zeroes a weight
    g = fresh()
    cg.add_link(g, "A0", "A2", 1.5)
    cg.check_document(g)
    assert cg.edge_weight(g, "A0", "A2") == pytest.approx(1.5)
    assert cg.edits.credences(g) == pytest.approx(c0)
    g = fresh()
    cg.remove_claim(g, "K")
    cg.check_document(g)
    assert cg.edits.credences(g) == pytest.approx({n: c for n, c in c0.items() if n != "K"})
    p1, p0 = cg.report_rows(g, "A0")
    cg.set_report_rows(g, "A0", p0, p1)
    assert cg.report_rows(g, "A0") == pytest.approx((p0, p1))


# ── the run fixtures (oracle mock) ──────────────────────────────────────────

def _client(doc):
    from nl_wrapper.client import LLMClient
    return LLMClient(mock=oracle_mock(json.loads(doc)))


def _finished_run(doc, folder):
    """A finished, un-reviewed mock run folder of graph `doc` (stages 1-2):
    what stage 3 reads, as the runner leaves it."""
    from nl_wrapper import pipeline
    res = pipeline.run(_client(doc), json.loads(doc), negate_hypothesis=False,
                       checkpoint_path=str(folder / "decoration_checkpoint.json"),
                       log=lambda *_: None, seed_topic=MOCK_TOPIC)
    (folder / DOCUMENT_FILE).write_text(res["document"])
    (folder / "qc_report.json").write_text(json.dumps(res["qc"], default=str))
    return folder


@pytest.fixture(scope="module")
def plain_run(tmp_path_factory):
    """A finished, un-reviewed mock run folder of the showcase graph."""
    pytest.importorskip("probability_flow")
    return _finished_run(SHOWCASE.read_text(), tmp_path_factory.mktemp("plain"))


def _state(folder, tmp_path):
    from nl_wrapper import causal_graph as cg
    doc = (folder / DOCUMENT_FILE).read_text()
    d, doc, _qc = rebuild_decoration(folder, _client(doc), scratch=tmp_path, log=lambda *_: None)
    st = R.ReviewState(d=d, doc=doc, log=lambda *_: None)
    st.q = {n: i.q for n, i in cg.load(doc).nodes.items()}
    return st


def _finding(i, sev, action, fallback=None, items=None):
    return ReviewFinding(id=f"F{i}", severity=sev, items=items or list(action.items),
                         action=action, fallback=fallback or ReviewAction())


def _link_finding(i, sev, k):
    """A finding ON the link `k`, for a rewrite of the link's text."""
    return _finding(i, sev, ReviewAction(type="regen_relation", items=list(k)),
                    items=[f"{k[0]}->{k[1]}"])


def _failing_rows(rows, check):
    """Runs `check(row)` on every (id, row) and returns {id: why} for each
    row that failed (a skip is not caught), so one assert lists them all."""
    failed = {}
    for rid, row in rows:
        try:
            check(row)
        except Exception as e:                    # recorded per row, asserted once
            failed[rid] = f"{type(e).__name__}: {e}"
    return failed


def _row_state(folder, tmp_path, rid):
    """A fresh review state for one row, on a scratch folder of its own."""
    scratch = tmp_path / re.sub(r"\W+", "_", str(rid))
    scratch.mkdir()
    return _state(folder, scratch)


@needs_pf
def test_a_snapshot_restores_the_same_state_every_time(plain_run, tmp_path):
    """A review unit's two attempts restore ONE snapshot twice. The restore
    copies from it: a text written after the first restore is undone by the
    second (it handed the snapshot's own tables to the live state, so a
    failed second attempt's link, credence, report, gate and part texts
    stayed in the case; found 2026-11-11)."""
    st = _state(plain_run, tmp_path)
    d = st.d
    snap = d.snapshot()
    was = {f: copy.deepcopy(getattr(d, f)) for f in (
        "relations", "blurbs", "evidence_texts", "gate_texts", "constituent_texts")}
    for attempt in (1, 2):
        d.relations[next(iter(d.relations))] = f"attempt {attempt}"
        d.blurbs[next(iter(d.blurbs))] = f"attempt {attempt}"
        next(iter(d.evidence_texts.values()))["text"] = f"attempt {attempt}"
        if d.gate_texts:
            d.gate_texts[next(iter(d.gate_texts))] = f"attempt {attempt}"
        if d.constituent_texts:
            d.constituent_texts[next(iter(d.constituent_texts))] = f"attempt {attempt}"
        R.restore(st, snap)
        assert {f: getattr(d, f) for f in was} == was, attempt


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
        # structure: an illegal carried-out edit is recorded with its reason;
        # delete_part and delete_gate stay proposals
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
    assert by["F5"].status == "record" and "cluster" in by["F5"].reason
    assert by["F6"].status == "proposal" and "fewer than two" in by["F6"].reason
    f7 = [p for p in planned if p.finding.id == "F7"]
    assert f7[0].status == "proposal" and f7[0].reason == "legal proposal"
    assert f7[1].action.type == "regen_gate_text"       # always tried first
    assert [[p.finding.id for p in u] for u in units] == [["F7"]]
    # user, 2026-10-26: whatever the reviewer's fallback, a delete_gate
    # proposal comes with an executed rewrite of that gate's text
    g, _s, t = next(iter(st.d.gate_keys))
    _units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="delete_gate", items=[g])),     # no fallback
        _finding(2, "major", ReviewAction(type="delete_gate", items=[g]),
                 ReviewAction(type="record")),                                 # record fallback
    ]))
    for fid in ("F1", "F2"):
        mine = [p for p in planned if p.finding.id == fid]
        assert [p.status for p in mine] == ["proposal", "pending"], fid
        assert mine[1].action.type == "regen_gate_text" and mine[1].action.items == [g, t]
    # a gate sits on one link: named with that link's CAUSE, the gate-text
    # rewrite is the same edit, not a refusal that ends as a recording
    units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="regen_gate_text", items=[g, _s]))]))
    assert [p.status for p in planned] == ["pending"] and len(units) == 1
    assert R.gate_key(st.d, g, _s) == R.gate_key(st.d, g, t) == (g, _s, t)
    other = next(n for n in st.d.glossary if n not in (g, _s, t))
    assert R.gate_key(st.d, g, other) is None


@needs_pf
def test_prescreen_admits_by_severity_then_size_within_the_limit(plain_run, tmp_path):
    st = _state(plain_run, tmp_path)
    links = [k for k, e in st.d.emap.items() if R.link_band(e) is not None][:12]
    findings = []
    last = len(links) - 1
    for i, (s, t) in enumerate(links):
        cur = R.link_band(st.d.emap[(s, t)])
        target = R.BAND_NAMES[cur + 1 if cur < 6 else cur - 1]
        sev = "minor" if i == 0 else "critical" if i == last else "major"
        findings.append(_finding(i, sev, ReviewAction(type="shift_weight", items=[s, t],
                                                      to_band=target)))
    units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=findings))
    admitted = [p for u in units for p in u]
    assert len(admitted) == R.LIMITS["number"] == 10
    assert admitted[0].finding.id == f"F{last}"                    # the critical one first
    # a minor finding's one-step shift stands in the same line, last (D-224)
    assert planned[0].finding.severity == "minor" and planned[0].status == "not_applied"
    dropped = [p for p in planned if p.status == "not_applied"]
    assert len(dropped) == len(links) - 10
    # the slots refused edits hold go to the edits over the limit (user,
    # 2026-11-09; G4 5.5 R2), by the same priority, until none is left
    assert R.refill(st, planned) == []                   # nothing refused yet
    for p in admitted[:1]:
        p.status, p.reason = "refused", "permission refused (the edit does not fix it): x"
    more = R.refill(st, planned)
    first = next(p for p in dropped if p.finding.severity == "major")   # before the minor
    assert [p.finding.id for u in more for p in u] == [first.finding.id]
    assert first.status == "pending" and R.refill(st, planned) == []


# ── stage-then-commit ──────────────────────────────────────────────────────

@needs_pf
def test_edits_on_one_link_form_one_unit_and_a_failed_unit_commits_nothing(
        plain_run, tmp_path, monkeypatch):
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
    assert len(units) == 1 and {p.finding.id for p in units[0]} == {"F1", "F2"}

    def boom(*_a, **_k):
        raise RuntimeError("writer down")
    monkeypatch.setattr(d, "write_relations", boom)
    assert R.execute_unit(st, units[0]) is False
    assert st.doc == doc0 and d.relations == rel0
    assert d.emap[("A1", "A2")]["up"] == up0                    # numbers restored too
    assert all(p.status == "carry_over" and p.failure_log for p in units[0])
    assert "writer down" in units[0][0].failure_log[0]


# ── end to end ─────────────────────────────────────────────────────────────

def credences(doc):
    from nl_wrapper import causal_graph as cg
    return {n: round(i.starting_credence, 9) for n, i in cg.load(doc).nodes.items()}


def _recording_client(doc):
    """The oracle mock, recording the kind of every call."""
    from nl_wrapper.client import LLMClient
    base, calls = oracle_mock(json.loads(doc)), []

    def counting(kind, **kw):
        calls.append(kind)
        return base(kind, **kw)
    return LLMClient(mock=counting), calls


def _review_once(folder, tmp_path_factory, **kw):
    ck = folder / "decoration_checkpoint.json"
    ck_hash = hashlib.sha256(ck.read_bytes()).hexdigest()
    doc = (folder / DOCUMENT_FILE).read_text()
    client, calls = _recording_client(doc)
    out = tmp_path_factory.mktemp("review") / "review"
    res = R.review_folder(folder, client, out=out, log=lambda *_: None, **kw)
    return SimpleNamespace(res=res, out=out, calls=calls, doc=doc, ck_hash=ck_hash)


@pytest.fixture(scope="module")
def full_review(plain_run, tmp_path_factory):
    """One default review of the plain run (ROUNDS rounds), with the kind of
    every call it made. Tests read it and never write into its folder."""
    return _review_once(plain_run, tmp_path_factory)


@pytest.fixture(scope="module")
def report_only_review(plain_run, tmp_path_factory):
    """One report-only review of the plain run, read-only like `full_review`."""
    return _review_once(plain_run, tmp_path_factory, report_only=True)


@needs_pf
def test_review_folder_end_to_end(plain_run, full_review):
    from nl_wrapper import client as Cl
    ck = plain_run / "decoration_checkpoint.json"
    res, out = full_review.res, full_review.out
    assert hashlib.sha256(ck.read_bytes()).hexdigest() == full_review.ck_hash   # the run's own
    for f in ("reviewed-graph.json", "review-summary.json", "review-summary.md",
              "review.json", "review.md", "qc_report.json",
              "final-graph.json", "final-issues.json", "final-issues.md",
              "ledger.json", "ledger.md", "final-viewer.html"):
        assert (out / f).exists(), f
    # "final" names only the outsider files (user, 2026-11-04)
    assert not list(out.glob("final-review*"))
    assert (out / "reviewed-graph.json").read_text() == res["document"]
    fr = json.loads((out / "review-summary.json").read_text())
    assert fr["verdict"] and fr["edits_committed"] == len(res["review"]["edits"])
    assert {r["id"] for r in fr["step1_not_fixed"]} == {
        r["id"] for r in res["qc_report"]["final_report"]["step1"] if r["outcome"] != "fixed"}
    assert "# Review summary" in (out / "review-summary.md").read_text()
    fi = json.loads((out / "final-issues.json").read_text())
    assert fi["produced_by"] == "review" and fi["document"] == "final-graph.json"
    assert fi["changes"]["texts_rewritten"] > 0 and fi["changes"]["links_renumbered"] > 0
    # the short outsider file and the ledger behind it (D-177): an issue
    # says what, where, impact and status; its history is the ledger's
    assert fi["version"] == 2 and fi["ledger"] == "ledger.json" and "not_shown" not in fi
    assert all(set(x) <= {"id", "kind", "status", "impact", "items", "summary", "details",
                          "note"} for x in fi["issues"])
    led = json.loads((out / "ledger.json").read_text())
    assert led["format"] == "nl-wrapper/ledger"
    assert led["shipped_round"] == res["review"]["shipped_round"]
    by_issue = {r["issue"]: r for r in led["records"] if r.get("issue")}
    assert set(by_issue) == {x["id"] for x in fi["issues"]}
    assert all(r["judgments"] and r["fix"] in ("not_attempted", "blocked", "failed", "edited")
               for r in led["records"])
    assert {r["status"] for r in led["records"]} <= {*fi["statuses"], "dismissed", "fixed"}
    assert "# Findings ledger" in (out / "ledger.md").read_text()
    fg = json.loads((out / "final-graph.json").read_text())
    assert set(fg["metadata"]["review"]) == {"changes"}      # no internal record
    assert not any("unresolved" in (v.get("metadata") or {}) or "review_edited"
                   in (v.get("metadata") or {}) for v in fg["variables"])
    new = json.loads(res["document"])
    edits = new["metadata"]["review"]["edits"]
    done = {a["type"] for e in edits for a in e["actions"]}
    assert done >= {"flip_sign", "shift_weight", "swap_weights", "shift_report",
                    "flip_report", "rewrite_claim", "regen_relation"}
    assert all(e["findings"] and "texts" in e for e in edits)       # full records
    # R2: no edit moved any claim's starting credence
    assert credences(res["document"]) == credences(res["pre_review_document"])
    # round 1's plan (every round runs, D-173: round 2 meets round 1's edits)
    first = (res["review"]["earlier_rounds"] or [res["review"]])[0]
    plan = {p["id"]: p for p in first["step1"]["plan"]}
    assert any(p["status"] == "proposal" for p in first["step1"]["plan"])
    assert all(p["status"] in ("committed", "proposal", "record") for p in plan.values())
    # round 1's edits regress nothing (the scripted mock reviewer raises the
    # same findings every round, so round 2 shifts A1->A2 a second time)
    rep = first["report"]
    assert rep["regressions"] == {} and rep["spill_over"] == {}
    # the final review read the case cold
    assert "review" not in json.loads(R.strip_for_cold(res["document"])).get("metadata", {})
    # every cold read runs at medium (D-123); the last round's cold review
    # after the edits (review_cold_last), which the outsider issues file is
    # built from, keeps its own kind so a run can raise it alone; step 1's
    # own cold read in round 1, and every earlier round's after-edits read
    assert Cl.effort_for(R.COLD_KIND) == Cl.effort_for(R.COLD_KIND_LAST) == "medium"
    calls, ran = full_review.calls, len(res["review"]["rounds"])
    # every cold review is two readings (D-196)
    two = R.COLD_READINGS
    assert calls.count(R.COLD_KIND_LAST) == (two if ran == R.ROUNDS else 0)
    assert calls.count(R.COLD_KIND) == two * (1 + (ran - 1) + (1 if ran < R.ROUNDS else 0))


def _cold_state(readings, union):
    """A bare review state whose cold readings answer `readings` (None: the
    call fails; side by side, so in either order) and whose join answers
    `union(first lines, second lines)` (None: the join fails)."""
    import threading

    from nl_wrapper.schemas import ColdReviewFinding as F
    from nl_wrapper.schemas import ColdReviewResult
    todo, asked, lock = list(readings), [], threading.Lock()

    def structured(kind, schema, system, user):
        with lock:
            asked.append((kind, user))
            got = None if kind == "review_cold_union" else todo.pop(0)
        if kind == "review_cold_union":
            if union is None:
                raise RuntimeError("timed out")
            first, second = user.split("THE SECOND LIST:")
            return union(first.splitlines(), second.splitlines())
        if got is None:
            raise RuntimeError("timed out")
        return ColdReviewResult(verdict="not_ready", findings=[
            F(id=f"F{i}", severity=sev, items=[item], why_it_misleads=why)
            for i, (sev, item, why) in enumerate(got, 1)])

    def try_(what, fn, default=None):
        try:
            return fn()
        except RuntimeError:
            return default
    st = SimpleNamespace(d=SimpleNamespace(try_=try_), cold_readings=[],
                         client=SimpleNamespace(structured=structured), say=lambda *_: None)
    return st, asked


def test_a_cold_review_is_two_readings_joined_into_one():
    """D-196: the cold review is read twice, side by side, and joined: a
    finding of the second reading that repeats one of the first is dropped
    (the graver severity kept), every other is added under a new id. One
    reading failing leaves the other; the join failing adds everything."""
    from nl_wrapper.schemas import ColdRepeat, ColdUnion
    one = [("minor", "n1", "the route"), ("major", "n2", "the firm")]
    two = [("major", "n1", "the same route"), ("major", "n3", "the ledger")]

    def union(first, second):
        """The two findings on the route are one; an answer that names a
        finding neither list has is ignored."""
        fid = lambda lines: next(ln.split()[1] for ln in lines if "route" in ln)  # noqa: E731
        return ColdUnion(repeats=[ColdRepeat(second_id=fid(second), same_as=fid(first)),
                                  ColdRepeat(second_id="S9", same_as="F1"),
                                  ColdRepeat(second_id="S1", same_as="F7")])
    st, asked = _cold_state([one, two], union)
    got = R.cold_readings(st, "{}")
    assert sorted((f.id, f.severity, f.items[0]) for f in got.findings)[0][0] == "F1"
    assert sorted((f.severity, f.items[0]) for f in got.findings) == [
        ("major", "n1"), ("major", "n2"), ("major", "n3")]
    assert sorted(f.id for f in got.findings) == ["F1", "F2", "F3"]
    assert st.cold_readings == [{"kind": R.COLD_KIND, "readings": [2, 2], "joined": True,
                                 "repeats": 1, "union": 3}]
    kinds = [k for k, _u in asked]
    assert kinds.count(R.COLD_KIND) == 2 and kinds[-1] == "review_cold_union"
    # the join reads both lists, the second under ids of its own
    assert "THE FIRST LIST:\n- F1 (" in asked[-1][1] and "\n- S2 (" in asked[-1][1]
    # one reading failed: the other is the review, and nothing is joined
    st, asked = _cold_state([None, two], None)
    assert [f.items for f in R.cold_readings(st, "{}").findings] == [["n1"], ["n3"]]
    assert [k for k, _u in asked].count("review_cold_union") == 0
    # the join failed: every finding of both readings
    st, asked = _cold_state([one, two], None)
    assert len(R.cold_readings(st, "{}").findings) == 4
    assert st.cold_readings[0]["joined"] is False
    # both failed: no review
    st, asked = _cold_state([None, None], None)
    assert R.cold_readings(st, "{}") is None


@needs_pf
def test_report_only_changes_nothing_and_writes_no_reviewed_graph(report_only_review):
    res, calls = report_only_review.res, report_only_review.calls
    assert res["document"] == report_only_review.doc                      # untouched
    assert res["review"]["report_only"] and res["review"]["step1"]["plan"]
    # step 1 alone, hybrid: the editing review and the independent read, and
    # one confirmation per critical or major finding that proposes an edit
    # (the mock's independent read finds nothing, so nothing to merge); the
    # independent read is the cold read at medium (2026-11-05)
    assert sorted(set(calls)) == ["review", "review_cold", "review_confirm"]
    assert calls.count("review") == 1 and calls.count("review_cold") == R.COLD_READINGS
    # the cold read answered (a kind the mock did not know failed it quietly)
    assert res["review"]["step1"]["hybrid"]["cold"] is not None
    conf = res["review"]["step1"]["hybrid"]["confirmation"]
    assert calls.count("review_confirm") == 2 * len(conf) and all(
        c["real"] for c in conf.values())
    for review in ({"report_only": True}, {"skipped": "60 claims > 50"}):
        files = R.output_files("{}", review, {}, "# md")
        assert set(files) == {"review.json", "review.md"}
    # a report-only review reads Part A of the rubric; editing adds Part B
    a, ab = R.rubric("A"), R.rubric("AB")
    assert "# Part A" in a and "# Part B" not in a and "regen_relation" not in a
    assert "# Part B" in ab and ab.startswith(a[:200])


# ── the 2026-10-26 review's bugs ────────────────────────────────────────────

def _cur(st, s_, t):
    return R.link_band(st.d.emap[(s_, t)])


@needs_pf
def test_the_permission_check_fails_closed_and_reads_what_each_edit_rewrites(
        plain_run, tmp_path, monkeypatch):
    st = _state(plain_run, tmp_path)
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "critical", ReviewAction(type="flip_sign", items=["A0", "A1"]))])
    units, _ = R.prescreen(st, res)
    real = st.d.client.structured

    def boom(**kw):
        if kw["kind"] == "review_permission":
            raise RuntimeError("judge down")
        return real(**kw)
    monkeypatch.setattr(st.d.client, "structured", boom)
    left = R.permission(st, "sys", units)
    assert left == [[]] and units[0][0].status == "refused"
    assert "no verdict" in units[0][0].reason
    # a verdict has no permissive defaults
    from pydantic import ValidationError

    from nl_wrapper.schemas import PermissionVerdict
    with pytest.raises(ValidationError):
        PermissionVerdict(reason="silent")
    # the judge reads that a report shift and a swap rewrite their texts
    d = R.describe_action(ReviewAction(type="shift_report", items=["n14"], to_band="substantial"))
    assert "rewritten for the new number" in d and "text stays" not in d
    d = R.describe_action(ReviewAction(type="swap_weights", items=["y", "a", "b"]))
    assert "strength words are then rewritten" in d


def test_a_refused_edit_leads_with_its_grounds_and_keeps_the_judges_last_words():
    """G4: the reason was cut at 400 characters from the front, so a refusal
    that opened "The defect is real." read like an approval."""
    from nl_wrapper.review.permission import refusal_grounds, refusal_reason, warnings
    from nl_wrapper.schemas import PermissionVerdict
    long = ("The defect is real. " + "Context. " * 60
            + "The problem is that the edit says two things.")
    grant = PermissionVerdict(defect_real=True, edit_fixes_it=True, creates_problem=False,
                              sign_mismatch_clear=True, reason="fine")
    refuse = PermissionVerdict(defect_real=True, edit_fixes_it=True, creates_problem=True,
                               sign_mismatch_clear=False, reason=long)
    assert refusal_grounds(grant, False, True) == [] and warnings(grant) == []
    # D-187: what a judge expects to go wrong with the edit warns, never refuses
    assert refusal_grounds(refuse, False, True) == ["the sign mismatch is not clear"]
    assert refusal_grounds(refuse, False, False) == []
    assert warnings(refuse) == ["it may create a new problem"]
    assert warnings(refuse.model_copy(update={"edit_fixes_it": False})) == [
        "it may not fix the problem", "it may create a new problem"]
    why = refusal_reason([grant, refuse], known=False, flip=True)
    assert why.startswith("permission refused (the sign mismatch is not clear): … ")
    assert why.endswith("says two things.") and "The defect is real" not in why
    unreal = refuse.model_copy(update={"defect_real": False, "creates_problem": False})
    assert refusal_grounds(unreal, True, False) == []        # confirmed before the check


@needs_pf
def test_claim_rewrites_on_definitions_and_minor_restricted_edits(plain_run, tmp_path):
    st = _state(plain_run, tmp_path)
    whole, parts = next(iter(st.d.parts_of.items()))
    leaf = next(n["id"] for n in st.d.graph["nodes"]
                if n["id"] not in st.d.parts_of and R.whole_of(st.d, n["id"]) is None
                and n["id"] != st.d.hyp_id)
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "critical", ReviewAction(type="rewrite_claim", items=[whole])),
        _finding(2, "major", ReviewAction(type="rewrite_claim", items=[parts[0]])),
        _finding(3, "minor", ReviewAction(type="regen_credence", items=[leaf])),
        # a minor finding's claim edit is admitted like any other (D-203)
        _finding(4, "minor", ReviewAction(type="rewrite_claim", items=[leaf])),
        # so is a definition member's, as a rewrite_definition
        _finding(5, "minor", ReviewAction(type="rewrite_claim", items=[parts[1]])),
        # and a report rewrite
        _finding(7, "minor", ReviewAction(type="regen_observation", items=[leaf])),
        # a starting-credence text is a text edit, open to a minor finding
        # and taking no restricted slot (D-149, D-154)
        ReviewFinding(id="F6", severity="minor", category="credence_text", items=[leaf],
                      action=ReviewAction(type="regen_credence", items=[leaf])),
    ])
    _units, planned = R.prescreen(st, res)
    by = {p.finding.id: p for p in planned}
    assert by["F1"].action.type == by["F2"].action.type == "rewrite_definition"
    assert by["F3"].status == "pending" and by["F6"].status == "pending"
    assert R.action_kind(by["F6"].action) == "edge_text"
    assert by["F4"].status == "pending"
    assert by["F5"].status == "pending" and by["F5"].action.type == "rewrite_definition"
    assert by["F7"].status == "pending" and by["F7"].action.type == "regen_observation"
    assert set(R.MINOR_RESTRICTED) == {"rewrite_claim", "rewrite_definition",
                                       "regen_observation"}
    # insinuation and era findings are advisory: recorded only
    findings = [ReviewFinding(id=f"E{i}", severity="major", category=cat, items=[leaf],
                              action=ReviewAction(type="rewrite_claim", items=[leaf]))
                for i, cat in enumerate(("insinuation", "era"))]
    _units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=findings))
    assert [p.status for p in planned] == ["record", "record"]
    assert all("advisory" in p.reason for p in planned)
    assert "era" in planned[1].reason


@needs_pf
def test_an_errored_or_failing_recheck_fails_a_claim_unit(plain_run, tmp_path):
    """A definition check with no verdict fails its unit, and so does a claim
    rewrite that turns a link around; nothing is kept either way."""
    st = _state(plain_run, tmp_path)
    whole = next(iter(st.d.parts_of))
    units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "critical", ReviewAction(type="rewrite_definition", items=[whole]))]))
    real = R.recheck_item
    st.recheck = (lambda st_, g, k: ([], [], True) if g == "definition"
                  else real(st_, g, k))
    doc0 = st.doc
    assert R.execute_unit(st, units[0]) is False
    assert "no verdict" in units[0][0].reason and st.doc == doc0

    st = _row_state(plain_run, tmp_path, "turned")
    units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="rewrite_claim", items=["K"]))]))
    gl0 = dict(st.d.glossary)

    def turned(st_, g, k):
        if g == "edge":
            return (["-"], [{"kind": "direction", "note": "reads the other way"}], False)
        return real(st_, g, k)
    st.recheck = turned
    assert R.execute_unit(st, units[0]) is False
    assert "other way" in units[0][0].reason and st.d.glossary == gl0


@needs_pf
def test_a_claim_or_definition_rewrite_is_a_passage_edit_first(plain_run, tmp_path,
                                                               monkeypatch):
    """2026-10-27: a claim rewrite reaches every claim it is held against
    for isolation, so only the words the finding names change; a passage
    edit that fails both tries falls back to a whole rewrite."""
    def run(edit_fails):
        st = _state(plain_run, tmp_path)
        before = st.d.glossary["K"]
        res = ReviewResult(verdict="not_ready", findings=[
            _finding(1, "major", ReviewAction(type="rewrite_claim", items=["K"]))])
        units, _ = R.prescreen(st, res)
        st.recheck = lambda st_, g, k: ([], [], False)
        if edit_fails:
            import nl_wrapper.annotate as A
            monkeypatch.setattr(A.repair, "edit_node", lambda *a, **k: (_ for _ in ()).throw(
                ValueError("passage edit failed")))
        assert R.execute_unit(st, units[0])
        return st, before
    st, before = run(edit_fails=False)
    assert st.edits[-1]["claim_edits"] == {"K": "passage"}
    assert st.d.glossary["K"].startswith(before.rsplit(" ", 1)[0])
    st, _ = run(edit_fails=True)
    assert st.edits[-1]["claim_edits"] == {"K": "whole"}
    # Junction 9 (2026-11-02): n1 was rewritten whole and folded its parts'
    # content into it; a definition rewrite is a passage edit, held to the
    # new-words check like a claim's
    monkeypatch.undo()
    st = _row_state(plain_run, tmp_path, "definition")
    whole = next(iter(st.d.parts_of))
    st.recheck = lambda st_, g, k: ([], [], False)
    units, _ = _run(st, _finding(1, "critical", ReviewAction(type="rewrite_claim",
                                                             items=[whole])))
    assert units[0][0].action.type == "rewrite_definition"
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert st.edits[-1]["claim_edits"] == {whole: "passage"}
    assert set(st.edits[-1]["claim_checks"]) == {whole}


@needs_pf
def test_a_gate_follows_a_shifted_link_and_trades_its_clauses_on_a_flip(plain_run,
                                                                        tmp_path):
    st = _state(plain_run, tmp_path)
    g, s_, t = next(k for k in st.d.gate_keys if R.link_band(st.d.emap[(k[1], k[2])]) < 6)
    res = ReviewResult(verdict="not_ready", findings=[_finding(
        1, "major", ReviewAction(type="shift_weight", items=[s_, t],
                                 to_band=R.BAND_NAMES[_cur(st, s_, t) + 1]))])
    units, _ = R.prescreen(st, res)
    assert R.execute_unit(st, units[0])
    assert ("edge", (g, t)) in st.fitted and ("edge", (s_, t)) in st.fitted
    # `fix_gate_direction`: the link a gate controls was reversed, so the
    # gate's text keeps its account and swaps which way the odds move
    st = _row_state(plain_run, tmp_path, "flipped")
    key = next(k for k in sorted(st.d.gate_texts) if k in st.d.gate_keys)
    old = dict(st.d.gate_texts[key])
    new = R.fix_gate_direction(st, key, note="keep the sluice")
    assert new is st.d.gate_texts[key]
    # the oracle's edit: the clauses trade places (`mock.mock_review_edit`)
    assert new["if_true"] == old["if_false"].replace("absent", "holding")
    assert new["if_false"] == old["if_true"].replace("holding", "absent")
    assert ("edge", (key[0], key[2])) in st.edited
    assert R.fix_gate_direction(st, ("no", "such", "gate")) is None


def test_the_ledger_folds_one_checks_warnings_into_one_entry():
    """Every warning of one check is one entry. (Until D-219 the variety
    screens' scale-wording warnings were dropped here first; no run
    records those warnings now.)"""
    def w(check, note, items):
        return {"ref": "?", "check": check, "status": "warning", "items": items,
                "note": note, "record_only": False}
    entries = [
        w("necessity_words", "a faint link says 'requires'", ["n1", "n3"]),
        w("necessity_words", "a weak link says 'only'", ["n15"]),
        w("necessity_words", "a weak link says 'must'", ["n18"]),
        {"ref": "?", "check": "edge_gate", "status": "residual", "items": ["a->b"],
         "note": "off", "record_only": False},
    ]
    out = R.ledger.tidy_ledger(entries)
    assert [p["ref"] for p in out] == ["P1", "P2"]
    bv = next(p for p in out if p["check"] == "necessity_words")
    assert bv["note"].startswith("3 warnings") and set(bv["items"]) == {"n1", "n3", "n15", "n18"}
    # a fold with no items says none
    folded = R.ledger.tidy_ledger([
        {"ref": "P1", "check": "necessity_words", "status": "warning", "items": [],
         "note": "a", "record_only": False},
        {"ref": "P2", "check": "necessity_words", "status": "warning", "items": [],
         "note": "b", "record_only": False}])
    assert "(items:" not in folded[0]["note"]


def test_the_ledger_reads_in_the_rubrics_words():
    """G9 REV-15: the reviewer names steps, never numbers; the stage-2
    checks' notes reach it with no multiplier, "gold", "bands" or
    "blurbs", and screen hits are tagged as such."""
    plist = [{"ref": "P1", "check": "evidence_gate", "status": "residual",
              "items": ["report of n8"], "record_only": False,
              "note": "evidence text graded at 5x (2 of 3 judgments off) — judge landed 2 "
                      "bands from gold (substantial vs dramatic)"},
             {"ref": "P2", "check": "cause_order_gate", "status": "advisory",
              "items": ["n6->n0"], "record_only": False,
              "note": "NOT confirmed — advisory only: 8 of 20 blurbs end 'going in'"},
             {"ref": "P3", "check": "dangling", "status": "residual", "items": ["n2"],
              "record_only": False, "note": "a dangling reference"},
             {"ref": "P4", "check": "cause_order_gate", "status": "recorded",
              "items": ["n6->n0", "n14->n0"], "record_only": False,
              "note": "advisory (for the whole-case review): n6 reads stronger"}]
    text = R.ledger.findings_list_text(plist)
    # a confirmed cause-order flag is never told as unconfirmed (nested-1008)
    assert ("P4 [n6->n0, n14->n0] n6 reads stronger (confirmed, recorded for this "
            "review: stage 2 never repairs it)") in text
    for word in ("5x", "gold", "bands", "blurbs", "NOT confirmed —"):
        assert word not in text, word
    assert "read 2 steps from its number" in text and "starting-credence texts" in text
    assert "P3 [n2] a dangling reference (found by a word screen, left unfixed)" in text


@needs_pf
def test_missing_stances_get_one_follow_up(
        plain_run, tmp_path):
    from nl_wrapper.schemas import FindingStance
    st = _state(plain_run, tmp_path)
    plist = [{"ref": "P1", "check": "x", "status": "residual", "items": [], "note": "n",
              "record_only": False},
             {"ref": "P2", "check": "x", "status": "residual", "items": [], "note": "n",
              "record_only": False}]
    res = ReviewResult(verdict="not_ready",
                       findings_list=[FindingStance(ref="P1", stance="dismiss")])
    left = R.rounds.complete_stances(st, res, st.doc, plist, R.legality(st.d))
    assert left == [] and {s.ref for s in res.findings_list} == {"P1", "P2"}


# ── one rewrite per element per round, informed by every finding ────────────

@needs_pf
def test_a_flip_a_rewrite_and_a_minor_note_on_one_link_rewrite_it_once(plain_run, tmp_path,
                                                                       monkeypatch):
    """One rewrite per element per round, informed by every finding: the
    flip's, the rewrite's reason, and a minor recorded finding's."""
    st = _state(plain_run, tmp_path)
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "critical", ReviewAction(type="flip_sign", items=["A0", "A1"])),
        _finding(2, "major", ReviewAction(type="regen_relation", items=["A0", "A1"],
                                          rationale="name the mill")),
        ReviewFinding(id="F3", severity="minor", category="prose", items=["A0->A1"],
                      why_it_misleads="'since' where 'though' is meant",
                      action=ReviewAction(type="record")),
    ])
    units, planned = R.prescreen(st, res)
    assert len(units) == 1
    R.build_notes(st, planned)
    calls = []
    real = st.d.write_relations

    def spy(cid, keys, feedback=None, **kw):
        calls.append((set(keys), feedback))
        return real(cid, keys, feedback=feedback, **kw)
    monkeypatch.setattr(st.d, "write_relations", spy)
    _patch(monkeypatch, "fix_relation_direction",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no fix")))
    assert R.execute_unit(st, units[0])
    assert len(calls) == 1 and calls[0][0] == {("A0", "A1")}
    fb = calls[0][1]
    # the reviewer's reason and what to change, never the severity (P14)
    assert "name the mill" in fb and "though" in fb
    assert not any(tag in fb for tag in ("[CRITICAL]", "[MAJOR]", "[MINOR]"))


@needs_pf
def test_a_flip_and_its_gate_rewrite_share_one_unit_and_one_write(plain_run, tmp_path,
                                                                   monkeypatch):
    st = _state(plain_run, tmp_path)
    g, s_, t = next(iter(st.d.gate_keys))
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "critical", ReviewAction(type="flip_sign", items=[s_, t])),
        _finding(2, "major", ReviewAction(type="regen_gate_text", items=[g, t])),
    ])
    units, planned = R.prescreen(st, res)
    assert len(units) == 1
    R.build_notes(st, planned)
    gate_writes = []
    real = R.regen_gate
    _patch(monkeypatch, "regen_gate", lambda st_, key, note: (gate_writes.append(note),
                                                                   real(st_, key, note))[1])
    _patch(monkeypatch, "fix_gate_direction",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("second write")))
    assert R.execute_unit(st, units[0])
    assert len(gate_writes) == 1 and "a review of the whole case found" in gate_writes[0]
    assert "[CRITICAL]" not in gate_writes[0]


# ── structure edits, carried out (2026-10-27) ───────────────────────────────

def _legal(st, t, cands):
    for items in cands:
        a = ReviewAction(type=t, items=list(items), to_band="moderate", direction="promotes")
        if R.check_proposal(st, a) is None:
            return a
    raise AssertionError(f"no legal {t} on the showcase")


def _mock_new_links(st):
    """The oracle mock knows the original document's links; a link the
    review adds is written from its live numbers."""
    import re

    from nl_wrapper.schemas import EdgeFactorList, EdgeFactors
    real = st.d.client._mock

    def mock(kind, schema, system, user):
        pairs = list(zip(re.findall(r"source (\S+)", user), re.findall(r"target (\S+)", user)))
        if kind == "edge_reasons":
            e = st.d.emap
            return EdgeFactorList(reasons=[EdgeFactors(
                source=a, target=b,
                if_true=mock_factor_clause(e[(a, b)]["up"], True),
                if_false=mock_factor_clause(e[(a, b)]["down"], False))
                for a, b in pairs])
        return real(kind=kind, schema=schema, system=system, user=user)
    st.d.client._mock = mock


def _run(st, finding):
    units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[finding]))
    R.build_notes(st, planned)
    return units, planned


@needs_pf
def test_a_report_edit_may_name_the_report_and_a_link_may_take_a_hyphen(
        plain_run, tmp_path):
    """2026-11-10 runs: nested-1008's reviewer named a report by its variable
    ("n6-ve") and the edit was refused as "has no report"; connected-1080's
    cold read spelled links "n6-n4", which matched no "n6->n4"."""
    st = _state(plain_run, tmp_path)
    var = next(v for v in json.loads(st.doc)["variables"] if v.get("evidence_for"))
    f = ReviewFinding(id="F1", severity="major", category="report_scope", items=[var["id"]],
                      action=ReviewAction(type="regen_observation", items=[var["id"]]))
    _units, planned = _run(st, f)
    assert planned[0].status == "pending", planned[0].reason
    assert list(planned[0].action.items) == [var["evidence_for"]]
    assert [issues.norm_item(x) for x in ("n6-n4", "n6 → n4", "g|n6-n4", "n16-ve", "K")] == [
        "n6->n4", "n6->n4", "g|n6->n4", "n16-ve", "K"]


@needs_pf
def test_a_legal_add_edge_is_carried_out_and_rewrites_a_co_cause_leaning_on_it(
        plain_run, tmp_path, monkeypatch):
    """The link is added with no starting credence moved; a co-cause account
    that leans on the new cause is rewritten, the others are left alone."""
    from nl_wrapper import causal_graph as cg
    st = _state(plain_run, tmp_path)
    nodes = [n["id"] for n in st.d.graph["nodes"]]
    has_cause = {t for _s, t in st.d.relations}
    a = _legal(st, "add_edge", [(x, y) for x in nodes for y in nodes
                                if x != y and y in has_cause])
    x, y = a.items
    zs = sorted(z for z, t in st.d.relations if t == y)
    c0 = cg.edits.credences(cg.graph_from_document(st.doc))
    _mock_new_links(st)

    def fake(st_, g, k):
        if g == "edge" and k == (zs[0], y):
            return (["-"], [{"kind": "relies_on", "relies_on": [x]}], False)
        return ([], [], False)
    st.recheck = fake
    written = []
    real = R.regen_relations

    def spy(st_, keys, note):
        written.append((list(keys), note))
        return real(st_, keys, note)
    _patch(monkeypatch, "regen_relations", spy)
    units, planned = _run(st, _finding(1, "major", a))
    assert planned[0].status == "pending" and len(units) == 1
    assert R.execute_unit(st, units[0]), units[0][0].reason
    k = (x, y)
    assert k in st.d.emap and st.d.relations.get(k)
    g = cg.graph_from_document(R.document_text(st))
    assert cg.edits.credences(g) == pytest.approx(c0)
    assert x in {p.id for p in g[y].parents}
    rec = st.edits[-1]
    assert rec["structure"][0]["action"] == "add_edge"
    assert rec["impact"]["shift_bits"] <= R.MODEL_MAX_TOTAL_BITS
    keys = [kk for ks, _n in written for kk in ks]
    assert (x, y) in keys and (zs[0], y) in keys
    assert any(f"{x} is now a cause of {y}" in n for _ks, n in written)
    # a co-cause account that does not lean on the new cause is left alone
    st = _row_state(plain_run, tmp_path, "not-leaning")
    _mock_new_links(st)
    st.recheck = lambda st_, g, k: ([], [], False)
    written.clear()
    units, _ = _run(st, _finding(1, "major", a))
    assert R.execute_unit(st, units[0]), units[0][0].reason
    keys = [kk for ks, _n in written for kk in ks]
    assert (x, y) in keys and all((z, y) not in keys for z in zs)
    # 2026-10-27 pier9 replay: the review wrote "promoting"
    for w, want in (("promotes", "promotes"), ("promoting", "promotes"),
                    ("Inhibiting", "inhibits"), ("lowers", "inhibits"), ("sideways", "")):
        assert R.action_direction(ReviewAction(type="add_edge", direction=w)) == want, w


@needs_pf
def test_a_legal_structure_edit_wins_over_a_claim_rewrite_which_stays_the_alternative(
        plain_run, tmp_path, monkeypatch):
    """Ruling Q37 (cleanup E20): an executed structure edit is tried before a
    claim rewrite, which stays the runtime alternative. A legal link wins
    over a claim rewrite; over the impact limit its unit fails, nothing is
    kept, and the rewrite runs as the alternative. A `delete_node` fallback
    wins over a rewrite_claim or a replace_fact likewise."""
    def check(rewrite):
        st = _row_state(plain_run, tmp_path, rewrite)
        nodes = [n["id"] for n in st.d.graph["nodes"]]
        b = _legal(st, "delete_node", [(x,) for x in nodes])
        other = next(n for n in nodes if n not in (b.items[0], st.d.hyp_id))
        f = _finding(1, "major", ReviewAction(type=rewrite, items=[other]), fallback=b)
        _units, planned = _run(st, f)
        assert planned[0].action.type == "delete_node" and planned[0].fallback_used
        assert [a.type for a, _fb in planned[0].alts] == [rewrite]
    failed = _failing_rows([(r, r) for r in ("rewrite_claim", "replace_fact")], check)
    assert not failed, failed
    st = _state(plain_run, tmp_path)
    nodes = [n["id"] for n in st.d.graph["nodes"]]
    a = _legal(st, "add_edge", [(x, y) for x in nodes for y in nodes if x != y])
    rw = ReviewAction(type="rewrite_claim", items=[a.items[1]])
    f = _finding(1, "major", rw, fallback=a)
    units, planned = _run(st, f)
    assert planned[0].action.type == "add_edge"
    assert [b.type for b, _fb in planned[0].alts] == ["rewrite_claim"]
    _patch(monkeypatch, "MODEL_MAX_TOTAL_BITS", -1.0)
    graph0, doc0, emap0 = st.d.graph, st.doc, set(st.d.emap)
    assert R.execute_unit(st, units[0]) is False
    assert "full-reveal" in planned[0].reason
    assert st.d.graph is graph0 and st.doc == doc0 and set(st.d.emap) == emap0
    st.recheck = lambda st_, g, k: ([], [], False)
    alts = R.alternative_units(st, planned)
    assert [u[0].action.type for u in alts] == ["rewrite_claim"]
    assert R.execute_unit(st, alts[0])


@needs_pf
def test_delete_node_is_carried_out_and_delete_edge_is_a_proposal(plain_run, tmp_path):
    from nl_wrapper import causal_graph as cg
    st = _state(plain_run, tmp_path)
    c0 = cg.edits.credences(cg.graph_from_document(st.doc))
    a = _legal(st, "delete_edge", list(st.d.emap))
    _units, planned = _run(st, _finding(1, "major", a))
    assert planned[0].status == "proposal"
    nodes = [n["id"] for n in st.d.graph["nodes"]]
    b = _legal(st, "delete_node", [(x,) for x in nodes])
    x = b.items[0]
    units, _ = _run(st, _finding(2, "critical", b))
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert x not in st.d.glossary and x not in st.d.claims
    assert not any(x in kk for kk in st.d.relations) and x not in st.d.evidence_texts
    g = cg.graph_from_document(R.document_text(st))
    c1 = cg.edits.credences(g)
    assert c1 == pytest.approx({n: c for n, c in c0.items() if n != x})


# ── the review's 2026-10-28 rulings ─────────────────────────────────────────

@needs_pf
def test_a_number_edit_over_the_impact_limit_fits_the_text_instead(plain_run, tmp_path,
                                                                   monkeypatch):
    """Every model edit is held to the full-reveal limit, not only structure
    edits; a refused flip hands its finding to the link's account."""
    st = _state(plain_run, tmp_path)
    k = next(iter(st.d.relations))
    w0 = dict(st.d.emap[k])
    units, planned = _run(st, _finding(1, "critical", ReviewAction(
        type="flip_sign", items=list(k), rationale="Raise it two steps")))
    assert [b.type for b, _fb in planned[0].alts] == ["regen_relation"]
    # a unit that fails for any other reason never fits the text to the old
    # number (G4 5.5 R1 F5: a merged claim rewrite failed, and the text
    # alternative claimed the number had moved the hypothesis too far)
    other = [replace(planned[0], status="carry_over",
                     reason="unit failed: UnitFailed: writer errors: x")]
    assert R.alternative_units(st, other) == []
    _patch(monkeypatch, "MODEL_MAX_TOTAL_BITS", -1.0)
    assert R.execute_unit(st, units[0]) is False
    assert "full-reveal" in planned[0].reason and st.d.emap[k] == w0
    alts = R.alternative_units(st, planned)
    assert [u[0].action.type for u in alts] == ["regen_relation"]
    why = alts[0][0].action.rationale
    assert "KEEP the number" in why and "Raise it" not in why
    assert R.execute_unit(st, alts[0]) and st.d.emap[k] == w0


def _informing(others):
    """An isolation verdict: the claim under test informs each of `others`."""
    from nl_wrapper.schemas import IsolationLink, IsolationVerdict
    return IsolationVerdict(links=[
        IsolationLink(other=o, inference="both turn on the ferry", carrier="the ferry")
        for o in others])


def _claim_edit_verdict(st, verdict, informs=()):
    """Mocks for a claim rewrite: the claim-edit judge answers `verdict`, and
    the isolation check finds the claim informing `informs` (the hypothesis
    among them is the hypothesis-tie check's to find)."""
    real = st.d.client._mock
    seen = []

    def mock(kind, schema, system, user):
        if kind == "review_claim_edit":
            seen.append(user)
            return verdict
        if kind == "qc_isolation":
            return _informing([o for o in informs if o != st.d.hyp_id])
        if kind == "qc_hyp_tie":
            return _informing([o for o in informs if o == st.d.hyp_id])
        return real(kind=kind, schema=schema, system=system, user=user)
    st.d.client._mock = mock
    return seen


#: (the claim-edit verdict, what the isolation check now finds K informing,
#: what it found when the round began, the failure)
CLAIM_EDIT_VERDICTS = [
    (dict(kind="substitutive"), [], [], None),
    # new content is allowed (user, 2026-11-05): held to the isolation check
    # and the strength checks instead of refused
    (dict(kind="additive", new_content="a second ferry"), [], [], None),
    # a claim the rewrite newly informs fails it (D-193) ...
    (dict(kind="substitutive"), ["D"], [], "now informs D"),
    (dict(kind="additive", new_content="a second ferry"), ["D"], [], "now informs D"),
    # ... one the round began with does not, whichever claim it was found on
    (dict(kind="additive", new_content="a second ferry"), ["D"], [("K", "D")], None),
    (dict(kind="substitutive"), ["D"], [("D", "K")], None),
    # the question in dispute is asked by the hypothesis-tie check: a new
    # tie to it fails the rewrite as the ties judgment did, an old one not
    (dict(kind="substitutive"), ["H"], [], "now informs H"),
    (dict(kind="substitutive"), ["H"], [("K", "H")], None),
]


@needs_pf
def test_a_reworded_claims_report_is_judged_against_the_new_wording(plain_run, tmp_path):
    """D-205: a unit that rewords a claim has that claim's REPORT put to
    the confirmers, as a finding of the edit's own: does the observation
    still show what the claim dropped, or not show what it gained. Judged
    like a problem the permission check feared (D-187): not there, the
    edit is kept; critical or major, or made for a minor finding, the edit
    is made once more and then undone; a major traded for a minor, kept and
    recorded on the report and its claim. (The gate rubric's test: a birth
    rule narrowed to "residence does not count" kept a report that still
    showed 'not born within the walls', flagged as a major one reading
    later.)"""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import ConfirmVerdict
    x = "K"

    def run(found, finding="major"):
        st = _row_state(plain_run, tmp_path, f"report-{found}-{finding}")
        base, calls = oracle_mock(json.loads(st.doc)), []

        def mock(kind, schema, system, user):
            calls.append((kind, user))
            if kind == "review_confirm" and R.GATE_REPORT_NOTE in user and found:
                return ConfirmVerdict(real=True, severity=found,
                                      reason="the report still shows the old rule")
            return base(kind=kind, schema=schema, system=system, user=user)
        st.d.client = LLMClient(mock=mock)
        before = st.d.glossary[x]
        after = " ".join(before.rstrip(".").split()[:-1]) + "."
        st.d.reannotate = lambda nid, feedback, *a, **kw: (
            after if nid == x else st.d.annotations[nid])
        st.recheck = lambda st_, g, k: ([], [], False)
        units, planned = _run(st, _finding(1, finding, ReviewAction(type="rewrite_claim",
                                                                    items=[x])))
        ok = R.execute_unit(st, units[0])
        asked = [u for kind, u in calls if kind == "review_confirm" and R.GATE_REPORT_NOTE in u]
        # the finding names the claim's report and the claim, and quotes both wordings
        assert asked and all(re.search(rf"THE FINDING:\n- F1= \(other\) \[\S+, {x}\]", u)
                             and f'It read: "{before}". It now reads: "{after}".' in u
                             and "does not show" in u for u in asked)
        return ok, planned[0], st, asked
    ok, p, st, asked = run(found=None)
    assert ok and len(asked) == 2
    assert {g["finding"] for g in st.gate_checks} == {"F1", "F1="}
    for found, finding in (("major", "major"), ("minor", "minor")):
        ok, p, st, asked = run(found, finding)
        assert ok is False and len(asked) == 4, (found, finding)        # two attempts
        assert "the edit created a new problem: the report still shows the old rule" in p.reason
        assert not st.edits
    ok, p, st, asked = run("minor", "major")
    made = next(g for g in st.gate_checks if g["finding"] == "F1=")
    assert ok and made["kept"] and made["of"] == "F1"
    assert len(made["items"]) == 2 and made["items"][1] == x and made["items"][0] != x
    res = {"next_document": R.document_text(st), "review": {
        "gate_checks": st.gate_checks,
        "step1": {"findings": [p.finding.model_dump()]}}}
    kept = next(v for v in R.gate_verdicts(res) if v.get("made_for") == "F1")
    assert kept["finding"]["items"] == made["items"]
    # a second attempt fits the report with what the judges said, even
    # where the claim lost no word and the first attempt left the
    # observation alone
    st = _row_state(plain_run, tmp_path, "report-gained")
    base, fitted = oracle_mock(json.loads(st.doc)), []

    def mock(kind, schema, system, user):
        if "The claim was just reworded." in user:            # the report's fitter
            fitted.append(user)
        if kind == "review_confirm" and R.GATE_REPORT_NOTE in user and not fitted:
            return ConfirmVerdict(real=True, severity="major",
                                  reason="the report does not show the hour")
        return base(kind=kind, schema=schema, system=system, user=user)
    st.d.client = LLMClient(mock=mock)
    gained = st.d.glossary[x].rstrip(".") + " at dawn"
    st.d.reannotate = lambda nid, feedback, *a, **kw: gained if nid == x else st.d.annotations[nid]
    st.recheck = lambda st_, g, k: ([], [], False)
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim", items=[x])))
    assert R.execute_unit(st, units[0]) is True
    assert len(fitted) == 1 and "the report does not show the hour" in fitted[0]
    assert "the same record shows that too" in fitted[0]
    # a text edit rewords no claim: nothing is asked
    st = _row_state(plain_run, tmp_path, "report-none")
    k = next(iter(st.d.relations))
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="regen_relation", items=list(k))))
    assert R.report_questions(st, units[0], {}) == {}


@needs_pf
def test_a_reworded_claim_that_takes_words_from_another_claims_report_is_judged(
        plain_run, tmp_path):
    """D-213 (the user, 2026-11-13): the check on a claim edit's new words
    holds them against the other CLAIMS, so a `replace_fact` took its new
    fact's person from another claim's REPORT and passed (the audit's A31).
    A zero-call screen finds such words; when it does, the edit gate puts
    one more finding to the confirmers ("<finding>~", on that report and
    the claim), judged like the report question of D-205."""
    from nl_wrapper import review_ledger
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import ConfirmVerdict
    t0 = {"the setting": '"A parish quarrels over its bells."',
          "claim a": '"The bells were recast."', "claim b": '"The grant was cut."',
          "report ra (of a)": '"The founder kept a daybook. Given this, it is likely." [n]',
          "report rb (of b)": '"The head gardener saw the letters. Given this, it is so." [n]'}

    def reworded(text):
        return dict(t0, **{"claim a": f'"{text}"'})
    assert R.borrowed_words(
        t0, reworded("The bells were recast on the word of the head gardener."), "a"
    ) == {"b": ["gardener", "head"]}
    # a plural counts as its singular; the report's number in words is not read
    assert R.borrowed_words(t0, reworded("The bells were recast after a letter."), "a") == {
        "b": ["letter"]}
    assert R.borrowed_words(t0, reworded("The bells were likely recast."), "a") == {}
    # words the setting, a claim or its own report used are not borrowed
    assert R.borrowed_words(
        t0, reworded("The parish bells were recast, the grant cut, by the daybook."), "a") == {}
    assert R.borrowed_words(t0, t0, "a") == {}
    x = "K"

    def run(found):
        st = _row_state(plain_run, tmp_path, f"borrowed-{found}")
        # another claim's report names someone no other text does
        ev = st.d.evidence_texts["A0"]
        for key in ("observation", "text"):
            if ev.get(key):
                ev[key] = ev[key].replace("archive", "gardener")
        texts = review_ledger.Version(R.document_text(st)).texts()
        before, word = st.d.glossary[x], "gardener"
        after = f'{before.rstrip(".")} of the {word}.'
        assert R.borrowed_words(texts, dict(texts, **{f"claim {x}": f'"{after}"'}), x) == {
            "A0": [word]}
        base, asked = oracle_mock(json.loads(st.doc)), []

        def mock(kind, schema, system, user):
            if kind == "review_confirm" and "only another claim's report used" in user:
                asked.append(user)
                if found:
                    return ConfirmVerdict(real=True, severity=found,
                                          reason="the report now shows this claim too")
            return base(kind=kind, schema=schema, system=system, user=user)
        st.d.client = LLMClient(mock=mock)
        st.d.reannotate = lambda nid, feedback, *a, **kw: (
            after if nid == x else st.d.annotations[nid])
        st.recheck = lambda st_, g, k: ([], [], False)
        units, planned = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim",
                                                                    items=[x])))
        ok = R.execute_unit(st, units[0])
        assert asked and all(R.GATE_REPORT_NOTE in u and word in u and after in u
                             and re.search(rf"THE FINDING:\n- F1~ \(other\) \[.*{x}\]", u)
                             for u in asked)
        return ok, planned[0], st
    ok, p, st = run(None)
    assert ok and "F1~" in {g["finding"] for g in st.gate_checks}
    ok, p, st = run("major")
    assert ok is False and not st.edits
    assert "the edit created a new problem: the report now shows this claim too" in p.reason
    ok, p, st = run("minor")
    made = next(g for g in st.gate_checks if g["finding"] == "F1~")
    assert ok and made["kept"] and made["of"] == "F1" and made["items"][-1] == x


@needs_pf
def test_a_finding_over_several_texts_takes_a_rewrite_for_each_as_one_unit(plain_run, tmp_path):
    """D-211 (the user, 2026-11-12): a finding took ONE action, so one that
    named several texts had one mended and the edit undone because the
    others still carried the fault (12 units in three reviews). Its further
    rewrites (`also`) are text or report rewrites, each held to its own
    legality; they stay in one unit with the chosen edit, through a split
    of a failed unit too, and the edit gate judges the finding once."""
    from nl_wrapper.client import LLMClient
    st = _row_state(plain_run, tmp_path, "also")
    base, calls = oracle_mock(json.loads(st.doc)), []

    def mock(kind, schema, system, user):
        calls.append((kind, user))
        return base(kind=kind, schema=schema, system=system, user=user)
    st.d.client = LLMClient(mock=mock)
    st.recheck = lambda st_, g, k: ([], [], False)
    k1, k2, k3 = sorted(st.d.relations)[:3]
    claim = next(n for n in sorted(st.d.blurbs) if n != st.d.hyp_id and n not in (*k1, *k2))

    def finding(i, action, also=()):
        return ReviewFinding(id=f"F{i}", severity="minor", category="underdescribed",
                             items=[f"{a}->{b}" for a, b in (k1, k2)], why_it_misleads="w",
                             action=action, also=list(also))
    f1 = finding(1, ReviewAction(type="regen_relation", items=list(k1)), also=[
        ReviewAction(type="regen_relation", items=list(k2)),
        ReviewAction(type="regen_relation", items=list(k1)),              # its text again
        ReviewAction(type="shift_weight", items=list(k3), to_band="weak"),   # not a rewrite
        ReviewAction(type="regen_credence", items=[claim])])
    units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[f1]))
    assert len(units) == 1
    assert [(p.action.type, tuple(p.action.items), p.also) for p in units[0]] == [
        ("regen_relation", k1, False), ("regen_relation", k2, True),
        ("regen_credence", (claim,), True)]
    assert "this finding's edits already rewrite its text" in planned[0].reason
    assert "shift_weight is not a text or report rewrite" in planned[0].reason
    # a failed unit that is one finding's rewrites is never split; with
    # another finding's edit in it, that edit leaves and the rewrites stay together
    for p in units[0]:
        p.status, p.reason = "carry_over", "unit failed: x"
    assert R.split_failed(units) == []
    f2 = finding(2, ReviewAction(type="regen_relation", items=list(k2)))
    units2, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[f1, f2]))
    assert len(units2) == 1 and len(units2[0]) == 4
    for p in units2[0]:
        p.status, p.reason = "carry_over", "unit failed: x"
    assert sorted(sorted(p.finding.id for p in u) for u in R.split_failed(units2)) == [
        ["F1", "F1", "F1"], ["F2"]]
    # carried out as one edit: both accounts and the starting text are
    # written, and the edit gate puts the finding to its judges once
    units, _ = _run(st, f1)
    written, write = [], st.d.write_relations

    def spy(cid, ks, feedback=None, previous=None, **kw):
        written.extend(tuple(k) for k in ks)
        return write(cid, ks, feedback=feedback, previous=previous, **kw)
    st.d.write_relations = spy
    assert R.execute_unit(st, units[0]) is True
    assert st.edits[-1]["findings"] == ["F1"]
    assert sorted(written) == sorted([k1, k2])
    gate = [u for kind, u in calls if kind == "review_confirm" and R.GATE_NOTE in u]
    assert len(gate) == 2 and all("- F1 (underdescribed)" in u for u in gate)


@needs_pf
def test_the_reviewers_own_text_rewrites_ask_for_the_smallest_change(plain_run, tmp_path):
    """D-208 (the user, after the findings audit: the fixes that would have
    done were deletions of a few words): a text the reviewer asks to have
    rewritten goes to its writer with the text as it stands AND the
    instruction to keep the rest word for word. A new link's account, and a
    strength or direction fix, carry their own instructions."""
    st = _row_state(plain_run, tmp_path, "smallest")
    st.recheck = lambda st_, g, k: ([], [], False)
    seen, write = [], st.d.write_relations

    def spy(cid, ks, feedback=None, previous=None, **kw):
        seen.append((feedback, previous))
        return write(cid, ks, feedback=feedback, previous=previous, **kw)
    st.d.write_relations = spy
    k = next(iter(st.d.relations))
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="regen_relation", items=list(k),
                                                          rationale="Drop the last clause.")))
    assert R.execute_unit(st, units[0]) and seen
    feedback, previous = seen[0]
    assert previous and all(previous.values())
    assert feedback.startswith(R.SMALLEST) and "Drop the last clause." in feedback
    assert "keep your previous text word for word" in R.SMALLEST


@needs_pf
def test_a_reworded_claims_link_texts_are_fitted_not_written_anew(plain_run, tmp_path):
    """D-202: after a claim rewrite the links at the claim are FITTED: their
    writer is shown each text as it stands and told to change only what the
    claim's new wording requires, with the words the claim lost. (Before:
    written from scratch; in a 5-round review a gate text that needed two
    words changed came back with a new mechanism, flagged in four later
    readings.)"""
    st = _row_state(plain_run, tmp_path, "fit")
    x = "K"
    words = st.d.glossary[x].rstrip(".").split()
    after = " ".join(words[:-1]) + "."
    st.d.reannotate = lambda nid, feedback, *a, **kw: (
        after if nid == x else st.d.annotations[nid])
    st.recheck = lambda st_, g, k: ([], [], False)
    seen, write = [], st.d.write_relations

    def spy(cid, ks, feedback=None, previous=None, **kw):
        seen.append((feedback, previous))
        return write(cid, ks, feedback=feedback, previous=previous, **kw)
    st.d.write_relations = spy
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim", items=[x])))
    assert R.execute_unit(st, units[0]) and seen
    for feedback, previous in seen:
        assert previous and all(previous.values())
        assert f"the claim {x} was reworded (it no longer says: " in feedback
        assert "Keep your previous text word for word" in feedback


@needs_pf
def test_a_claim_rewrites_new_words_are_checked_whatever_the_findings_severity(
        plain_run, tmp_path):
    """A claim rewrite may add words, held to the claim-edit check under
    every verdict and failed only by a claim it NEWLY informs; a minor
    finding's is the same passage edit (D-203: it used to only remove
    words)."""
    from nl_wrapper.schemas import ClaimEditCheck
    assert R.new_words("The ferry crossed at dawn", "The ferry crossed") == []
    assert R.new_words("the boat left the mill", "the boats left the granary") == ["granary"]
    assert R.new_words("Ada signed it", "Ada had signed it") == []

    def check(case):
        i, (verdict, informs, before, fails) = case
        st = _row_state(plain_run, tmp_path, i)
        gl0 = dict(st.d.glossary)
        seen = _claim_edit_verdict(st, ClaimEditCheck(**verdict), informs)
        st.pre_final = {("hyp_tie_gate" if "H" in (a, b) else "isolation_gate"): {
            "advisory": [{"node": a, "links": [{"other": b}]}]} for a, b in before}
        rechecked = []

        def recheck(st_, g, k):
            rechecked.append(g)
            return [], [], False
        st.recheck = recheck
        units, _ = _run(st, _finding(1, "major",
                                     ReviewAction(type="rewrite_claim", items=["K"])))
        ok = R.execute_unit(st, units[0])
        assert seen and "NEW WORDS" in seen[0]
        if fails is None:
            chk = st.edits[-1]["claim_checks"]["K"]
            assert ok and chk["kind"] == verdict["kind"]
            if verdict["kind"] == "additive":
                assert chk["new_content"] == "a second ferry"
            assert chk.get("informs", []) == informs
            # the links at K and its report are held to their numbers (an
            # additive rewrite, and a substitutive one since ruling Q35)
            assert "evidence" in rechecked or "K" not in st.d.evidence_texts
        else:
            assert not ok and fails in units[0][0].reason and st.d.glossary == gl0
    failed = _failing_rows([(f"{i}-{row[0]}", (i, row))
                            for i, row in enumerate(CLAIM_EDIT_VERDICTS)], check)

    def check_minor(new_words):
        with pytest.MonkeyPatch.context() as monkeypatch:
            st = _row_state(plain_run, tmp_path, f"minor-new_words-{new_words}")
            x = "K"
            words = st.d.glossary[x].rstrip(".").split()
            after = " ".join(words[:-1] + (["obsidian"] if new_words else [])) + "."
            seen = []

            def edit(nid, feedback, *a, **kw):
                seen.append(feedback)
                return after if nid == x else st.d.annotations[nid]
            monkeypatch.setattr(st.d, "reannotate", edit)
            st.recheck = lambda st_, g, k: ([], [], False)
            units, _ = _run(st, _finding(1, "minor",
                                         ReviewAction(type="rewrite_claim", items=[x])))
            ok = R.execute_unit(st, units[0])
            assert "change only the words at fault" in seen[0]
            assert "only removes words" not in (units[0][0].reason or "")
            if not new_words:
                assert ok and st.d.glossary[x] == after
                assert st.edits[-1]["claim_checks"][x]["kind"] == "subtractive"
    failed |= _failing_rows([(f"minor, new_words={n}", n) for n in (False, True)],
                            check_minor)
    assert not failed, failed


@needs_pf
def test_a_claim_rewrite_with_new_words_is_undone_when_a_link_or_report_moves(
        plain_run, tmp_path):
    """The strength re-check after an additive rewrite, and after a
    substitutive one (ruling Q35, cleanup E19)."""
    from nl_wrapper.schemas import ClaimEditCheck

    def check(case):
        kind, flagged, why = case
        st = _row_state(plain_run, tmp_path, f"{kind}-{flagged}")
        x = next(n for n in st.d.glossary if n in st.d.evidence_texts
                 and any(k in st.d.relations for k in R.links_at(st.d, n))
                 and n != st.d.hyp_id and not any(n in k for k in st.d.gate_keys)
                 and n not in st.d.parts_of and R.whole_of(st.d, n) is None)
        gl0, rel0 = dict(st.d.glossary), dict(st.d.relations)
        _claim_edit_verdict(st, ClaimEditCheck(kind=kind, new_content="a second ferry"))

        def recheck(st_, g, k):
            if g == flagged == "edge":
                return ["- strength"], [{"kind": "magnitude", "note": "reads strong"}], False
            if g == flagged == "evidence":
                return ["- strength"], [{"kind": "magnitude", "graded_factor": 9,
                                         "gold_factor": 2}], False
            return [], [], False
        st.recheck = recheck
        units, _ = _run(st, _finding(1, "major",
                                     ReviewAction(type="rewrite_claim", items=[x])))
        assert not R.execute_unit(st, units[0]) and why in units[0][0].reason
        assert st.d.glossary == gl0 and st.d.relations == rel0
    cases = [(kind, flagged, why) for kind in ("additive", "substitutive")
             for flagged, why in (("edge", "no longer reads at its number (magnitude)"),
                                  ("evidence", "its report reads at 9x"))]
    failed = _failing_rows([(f"{k}-{f}", (k, f, w)) for k, f, w in cases], check)
    assert not failed, failed


def _two_causes(st):
    """An outcome with two causes whose accounts are written."""
    by_t = {}
    for (s, t) in st.d.relations:
        by_t.setdefault(t, []).append(s)
    y, xs = next((t, sorted(ss)) for t, ss in sorted(by_t.items()) if len(ss) >= 2)
    return y, xs[0], xs[1]


@needs_pf
def test_align_links_is_legal_on_two_written_causes_and_rewrites_both_on_one_fact(
        plain_run, tmp_path):
    """Legal only on two written causes of one outcome with a shared fact;
    both accounts are rewritten on the fact, and undone if they still clash."""
    st = _row_state(plain_run, tmp_path, "legal")
    y, a, b = _two_causes(st)
    fact = "the district had no money for new sets that year"
    ok = ReviewAction(type="align_links", items=[y, a, b], shared_fact=fact)
    assert R.check_action(st, ok) is None
    assert "shared fact" in R.check_action(st, ok.model_copy(update={"shared_fact": " "}))
    assert "not two causes" in R.check_action(
        st, ok.model_copy(update={"items": [y, a, a]}))
    assert "takes 3 item(s)" in R.check_action(
        st, ok.model_copy(update={"items": [y, a]}))
    assert a in R.legality(st.d)["links"][(b, y)]["align_with"]
    assert R.action_size(st, ok) == 2 * R.W_EDGE
    # the rewrite cap covers both accounts before any call (cleanup E3)
    st.history.rewrites[("link", b, y)] = R.REWRITE_CAP
    assert f"link text of {b}/{y} was already rewritten" in R.check_action(st, ok)
    def check(clash):
        with pytest.MonkeyPatch.context() as monkeypatch:
            st = _row_state(plain_run, tmp_path, f"clash-{clash}")
            y, a, b = _two_causes(st)
            fact = "the district had no money for new sets that year"
            rel0 = dict(st.d.relations)
            notes = []
            real = R.regen_relations

            def spy(st_, keys, note):
                notes.append((sorted(keys), note))
                return real(st_, keys, note)
            _patch(monkeypatch, "regen_relations", spy)

            # "pair": the aligned pair still clashes; "new": a rewritten account
            # now clashes with another account at the outcome (G4 5.5 n10/n7)
            pair = {"pair": sorted([a, b]), "new": sorted([a, "z9"])}.get(clash)

            def recheck(st_, g, k):
                if g == "link_consistency" and pair:
                    return ["- clash"], [{"target": y, "conflicts": [
                        {"pair": pair, "fact": "money for new sets"}]}], False
                return [], [], False
            st.recheck = recheck
            units, _ = _run(st, _finding(1, "major", ReviewAction(
                type="align_links", items=[y, a, b], shared_fact=fact)))
            ok = R.execute_unit(st, units[0])
            written = {k for ks, _n in notes for k in ks}
            assert written == {(a, y), (b, y)}
            assert all(fact in n for _k, n in notes)
            # the finding is about both links: its feedback is shown once
            assert all(n.count("a review of the whole case found") == 1 for _k, n in notes)
            if pair:
                word = "still" if clash == "pair" else "now"
                assert not ok and f"{word} assume opposite things" in units[0][0].reason
                assert st.d.relations == rel0
            else:
                assert ok, units[0][0].reason
    failed = _failing_rows([(f"clash={c}", c) for c in (None, "pair", "new")], check)
    assert not failed, failed


@needs_pf
def test_a_written_link_account_is_held_to_the_mechanism_check(plain_run, tmp_path):
    """2026-10-30: flagged once -> rewritten with the judge's reading;
    flagged again -> the unit fails and nothing is kept."""
    def check(case):
        flags, ok = case
        with pytest.MonkeyPatch.context() as monkeypatch:
            st = _row_state(plain_run, tmp_path, f"flags-{flags}")
            k = next(iter(st.d.relations))
            rel0 = dict(st.d.relations)
            calls = []

            def fake(st_, g, key):
                if g == "mechanism":
                    calls.append(key)
                    if len(calls) <= flags:
                        return (["- no way the cause brings it about"],
                                [{"note": "nearby fact"}], False)
                return ([], [], False)
            st.recheck = fake
            notes = []
            real = R.regen_relations

            def spy(st_, keys, note):
                notes.append(note)
                return real(st_, keys, note)
            _patch(monkeypatch, "regen_relations", spy)
            units, _ = _run(st, _finding(1, "major", ReviewAction(type="regen_relation",
                                                                  items=list(k))))
            assert R.execute_unit(st, units[0]) is ok
            assert calls == [k, k] and len(notes) == 2
            assert "no way the cause brings it about" in notes[1]
            if not ok:
                assert "no mechanism" in units[0][0].reason and st.d.relations == rel0
    failed = _failing_rows([(f"flagged {f}x", (f, ok)) for f, ok in ((1, True), (2, False))],
                           check)
    assert not failed, failed


@needs_pf
def test_a_review_claim_edit_has_one_anchor_by_its_mode(plain_run, tmp_path, monkeypatch):
    """G9 P16 / CL-05 / CL-24: a review claim edit carries ONE planned-material
    anchor, by its mode — the review's (D-64) for a passage edit, none for a
    removal (nothing replaces the words), and for a `replace_fact` neither
    anchor nor material (the fact at fault came from the plan); each rule
    ends with a full stop, and the pipeline's KEEP is not added."""
    from nl_wrapper import stage2
    st = _state(plain_run, tmp_path)
    x = "K"
    st.d.planned = {**(st.d.planned or {}), x: "the material planned for K"}
    seen = []
    real = st.d.reannotate

    def spy(nid, feedback, *a, **kw):
        seen.append(feedback)
        return real(nid, feedback, *a, **kw)
    monkeypatch.setattr(st.d, "reannotate", spy)
    st.recheck = lambda st_, g, k: ([], [], False)
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim", items=[x])))
    assert R.execute_unit(st, units[0])
    # the anchor refers to the material printed bare above it (G9 P16)
    assert "the material planned for K" not in seen[0]
    assert "leave the rest of your claim as written" in seen[0]
    assert "go back to it" not in seen[0]
    # each mode's anchor, on a stand-in decoration
    calls = []

    def reannotate(x, fb, gl, rel, mode=None, fallbacks=None, material=True):
        calls.append((fb, mode, material))
        return f"new text {len(calls)}"
    d = SimpleNamespace(glossary={"K": "old"}, planned={"K": "m"}, relations={},
                        glossary_now=lambda: dict(d.glossary), reannotate=reannotate)
    d.repair_anchor = lambda x, how: stage2.Decoration.repair_anchor(d, x, how)
    d.set_text = lambda k, v: d.glossary.__setitem__(k[1], v)
    st = SimpleNamespace(d=d, edited=set(), claim_modes={}, say=lambda m: None)
    for mode in ("passage", "replace"):
        R.rewrite_claim_text(st, "K", "- note\n" + R.CLAIM_RULES[mode], mode=mode)
    (p, pm, pmat), (x, xm, xmat) = calls
    assert "leave the rest of your claim as written" in p and pmat
    assert "PLANNED MATERIAL" not in x and xmat is False
    assert pm == xm == "passage"
    assert sorted(R.CLAIM_RULES) == ["passage", "replace"]
    assert all(rule.endswith(".") for rule in R.CLAIM_RULES.values())
    assert "Change only what this finding names" not in p + x


@needs_pf
def test_a_shifted_or_flipped_reports_sentence_is_rewritten_bare(plain_run, tmp_path,
                                                                 monkeypatch):
    """Junction 9 F6 (2026-10-30): the clause carries strength only; kept,
    it read the old step with an invented fact talking it down. G9 REV-02
    (D-63): the kept reasons of a flipped report were written for the other
    way, so its sentence is rewritten bare and the report is judged again,
    as a shifted one is."""
    st = _state(plain_run, tmp_path)
    x = next(n for n in st.d.evidence_texts
             if R.report_band(causal_graph_lr(st, n))[1] < 6)
    cur = R.report_band(causal_graph_lr(st, x))[1]
    seen = []
    real = R.rewrite_effect

    def spy(st_, n, instruction, **kw):
        seen.append((n, instruction, kw))
        return real(st_, n, instruction, **kw)
    _patch(monkeypatch, "rewrite_effect", spy)
    units, _ = _run(st, _finding(1, "major", ReviewAction(
        type="shift_report", items=[x], to_band=R.BAND_NAMES[cur + 1])))
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert seen and seen[0][0] == x and "STRENGTH changed" in seen[0][1]
    assert seen[0][2] == {"bare": True}
    # a flipped report
    monkeypatch.undo()
    st = _row_state(plain_run, tmp_path, "flipped")
    seen, checked = [], []
    real = R.rewrite_effect

    def spy(st_, n, instruction, **kw):
        seen.append((instruction, kw))
        return real(st_, n, instruction, **kw)
    _patch(monkeypatch, "rewrite_effect", spy)
    _patch(monkeypatch, "report_reads_at_its_number", lambda st_, n: checked.append(n))
    for x in st.d.evidence_texts:        # a report whose flip the impact limit allows
        units, _planned = _run(st, _finding(1, "critical", ReviewAction(type="flip_report",
                                                                        items=[x])))
        if R.execute_unit(st, units[0]):
            break
    else:
        pytest.skip("no report of this graph may flip within the impact limit")
    instruction, kw = seen[0]
    assert kw == {"bare": True} and "OTHER WAY" in instruction
    assert R.BARE_CURRENT in instruction and checked == [x]


@needs_pf
def test_a_reports_strength_sentence_reads_in_its_band_and_gives_no_reason(plain_run, tmp_path):
    """G2 run (2026-11-06): a report shifted to a dramatic number was
    committed saying its odds "fall slightly": a minimal edit in another
    band's words is asked again, and a rewrite in the wrong band is retried.
    The band-word test: told only "strength, no facts", the writer added
    reasons ("since … would almost certainly have left such marks") and
    both reports read a step strong."""
    weak, dramatic = C.FACTOR_BINS[1][4], 1 / C.FACTOR_BINS[5][4]
    again = R.off_band_words([("effect", "the claim's odds fall slightly", dramatic)])
    assert again and "'slightly'" in again and '"dramatic"' in again
    assert R.off_band_words([("effect", "the claim's odds rise slightly", weak)])
    assert R.off_band_words([("if_true", "the odds rise mildly", weak),
                             ("if_false", "they fall", 1 / weak)]) is None
    for clause, bad in (("the claim's odds rise substantially", False),
                        ("the claim's odds drop sharply, since such marks survive", True),
                        ("the odds fall a good deal, as the marks would show", True),
                        ("the claim's odds rise substantially for twelve-hour shifts", True)):
        assert bool(R.writers.REASONING_RE.search(clause)) is bad, clause
    st = _state(plain_run, tmp_path)
    x = next(iter(st.d.evidence_texts))
    fac = causal_graph_lr(st, x)
    wrong = "faintly" if C.factor_band(fac) != 0 else "overwhelmingly"
    real, users = st.client.structured, []

    def structured(*, kind, schema, system, user):
        users.append(user)
        out = real(kind=kind, schema=schema, system=system, user=user)
        if len(users) == 1:
            out.effect = f"the claim's odds move {wrong}"
        return out
    st.client.structured = structured
    R.rewrite_effect(st, x, R.BARE_STRENGTH, bare=True)
    assert len(users) == 2 and "wrong strength words" in users[1]
    assert not R.off_band_words([("effect", st.d.evidence_texts[x]["effect"], fac)])


def causal_graph_lr(st, x):
    from nl_wrapper import causal_graph as cg
    p1, p0 = cg.report_rows(cg.graph_from_document(st.doc), x)
    return p1 / p0


def _counting(client):
    kinds = []
    real = client._mock

    def mock(kind, schema, system, user):
        kinds.append(kind)
        return real(kind=kind, schema=schema, system=system, user=user)
    client._mock = mock
    return kinds


@needs_pf
def test_a_review_resumes_from_its_saved_progress_and_ends_where_an_uninterrupted_one_does(
        plain_run, tmp_path, monkeypatch, full_review):
    """2026-10-30: a crash in the sweep costs neither the review call, the
    permission checks nor the edits. The saved state
    (`round-k/review_state.pkl`, `review_progress.json`) round-trips: a
    review that crashes in its sweep and resumes writes the same reviewed
    graph, edits and outsider issues as one that never stopped (cleanup A5:
    it guards moving the review's classes, and any change of the saved
    format)."""
    doc = (plain_run / DOCUMENT_FILE).read_text()
    out = tmp_path / "review"
    real_sweep = R.sweep

    def crash(st):
        raise RuntimeError("the sweep crashed")
    _patch(monkeypatch, "sweep", crash)
    with pytest.raises(RuntimeError):
        R.review_folder(plain_run, _client(doc), out=out, log=lambda *_: None)
    r1 = out / "round-1"
    assert (r1 / "review_progress.json").exists() and (r1 / "review_state.pkl").exists()
    _patch(monkeypatch, "sweep", real_sweep)
    client = _client(doc)
    kinds = _counting(client)
    res = R.review_folder(plain_run, client, out=out, log=lambda *_: None, resume=True)
    # round 1's review finished beside the crashed sweep and was saved: its
    # review call is not made again (round 2, D-173, makes its own)
    assert kinds.count("review") == len(res["review"]["rounds"]) - 1
    assert any(k.startswith("qc_") for k in kinds)
    assert res["review"]["edits"] and res["review"]["step1"]["findings"]
    whole = full_review.res
    assert res["document"] == whole["document"]
    assert res["review"]["edits"] == whole["review"]["edits"]
    assert res["review"]["final_issues"] == whole["review"]["final_issues"]
    for f in ("reviewed-graph.json", "final-issues.json", "final-graph.json"):
        assert (out / f).read_text() == (full_review.out / f).read_text(), f
    # every stage saved: a second resume makes no call at all
    client = _client(doc)
    kinds = _counting(client)
    res2 = R.review_folder(plain_run, client, out=out, log=lambda *_: None, resume=True)
    assert kinds == [] and res2["document"] == res["document"]


@needs_pf
def test_a_review_refuses_to_resume_someone_elses_progress(plain_run, tmp_path, full_review,
                                                           report_only_review):
    import shutil
    doc = (plain_run / DOCUMENT_FILE).read_text()
    for name, done, kw in (("step 1", report_only_review, {"report_only": True}),
                           ("a round", full_review, {})):
        out = tmp_path / name
        shutil.copytree(done.out, out)
        with pytest.raises(InputError, match="saved for a different input"):
            R.review_folder(plain_run, _client(doc), out=out, log=lambda *_: None,
                            resume=True, seed=7, **kw)


@needs_pf
def test_plan_from_reuses_an_earlier_reviews_step1(plain_run, tmp_path, report_only_review):
    doc = (plain_run / DOCUMENT_FILE).read_text()
    first = report_only_review.res
    client = _client(doc)
    kinds = _counting(client)
    res = R.review_folder(plain_run, client, out=tmp_path / "ed", log=lambda *_: None,
                          plan_from=report_only_review.out / "review.json")
    # no step-1 read in round 1 (later rounds read their own case); each
    # round's cold review after its edits only
    assert kinds.count("review") == len(res["review"]["rounds"]) - 1
    assert (kinds.count(R.COLD_KIND) + kinds.count(R.COLD_KIND_LAST)
            == R.COLD_READINGS * len(res["review"]["rounds"]))
    assert [f["id"] for f in res["review"]["step1"]["findings"]] == \
        [f["id"] for f in first["review"]["step1"]["findings"]]
    assert res["review"]["step1"]["ledger"] == first["review"]["step1"]["ledger"]


@needs_pf
def test_the_sweep_rejudges_only_what_changed_and_lists_its_judge_failures(plain_run,
                                                                           tmp_path):
    """2026-10-30: an item the pipeline signed off keeps its verdict unless
    its inputs changed; isolation re-judges every claim. Ruling H7: the
    sweep re-judges what changed since each item's LAST judgment, passed or
    failed, as the final judgment does; a flag the pipeline left on an
    unchanged link is carried over, not judged again. A judge call the
    sweep could not complete is listed in stage 2's shape
    (`judge_failures`) for the review's report, log and the runner's
    summary; it is never an issue (user, 2026-11-05: no "unchecked")."""
    st = _state(plain_run, tmp_path)
    assert any(st.d.judged.values())             # the pipeline's sign-offs are loaded
    n_claims = len(st.d.iso_ctx)
    k = next(iter(st.d.relations))
    # an advisory the pipeline left on an untouched link is carried over
    other = next(kk for kk in st.d.relations if kk != k)
    st.pre_final = {"edge_gate": {"remaining": [], "advisory": [
        {"source": other[0], "target": other[1], "note": "old advisory", "advisory": True}]}}
    st.d.relations[k] = st.d.relations[k] + " "     # the link's text changed
    out = R.sweep(st)
    counts = out["final"]["sweep"]
    iso = counts["isolation_gate"]
    assert iso["rejudged"] == n_claims and iso["kept"] == 0
    assert counts["edge_gate"]["rejudged"] == 1          # only the rewritten link
    assert counts["edge_gate"]["kept"] == len(st.d.relations) - 1
    carried = [f for f in out["final"]["edge_gate"]["advisory"] if f.get("carried_over")]
    assert [(f["source"], f["target"]) for f in carried] == [other]
    assert counts["credence_gate"]["rejudged"] == 0      # no claim or starting text changed
    # a flagged, unchanged link: carried over
    st = _row_state(plain_run, tmp_path, "flagged")
    from nl_wrapper.stage2 import CHECK_BY_KEY
    g = CHECK_BY_KEY["edge_gate"]
    k = next(kk for kk in sorted(st.d.relations) if kk in st.d.judged[g.name])
    st.pre_final = {}
    issues0 = R.sweep(st)["final"]["issues"]
    fp, _ok = st.d.judged[g.name][k]
    st.d.judged[g.name][k] = (fp, False)            # flagged on these texts (D-166)
    judged0 = {n: dict(v) for n, v in st.d.judged.items()}
    st.pre_final = {"edge_gate": {"advisory": [], "remaining": [
        {"source": k[0], "target": k[1], "kind": "magnitude", "note": "old flag"}]}}
    out = R.sweep(st)
    assert out["final"]["sweep"]["edge_gate"]["rejudged"] == 0
    (f,) = out["final"]["edge_gate"]["remaining"]
    assert f["carried_over"] and f["note"] == "old flag"
    assert out["final"]["issues"] == issues0 + 1    # a carried finding counts
    assert st.d.judged == judged0                   # nothing re-judged: kept as it was
    # D-192: a flag is carried only while its item's inputs stand. An item
    # that changed and that the check did not judge again (it no longer asks
    # about it: two causes a number edit left level) loses its old flag
    from nl_wrapper.stage2 import item_key
    st = _row_state(plain_run, tmp_path, "stale-flag")
    k = next(kk for kk in sorted(st.d.relations) if kk in st.d.judged[g.name])
    st.pre_final = {"edge_gate": {"advisory": [], "remaining": [
        {"source": k[0], "target": k[1], "kind": "magnitude", "note": "old flag"}]}}
    st.d.relations[k] = st.d.relations[k] + " "     # its text changed
    real = st.d.rejudge

    def declines(**kw):
        out_, unwritten, live, universe, rejudged = real(**kw)
        return out_, unwritten, live, universe, {
            rk: {x for x in v if x != item_key(k)} for rk, v in rejudged.items()}
    st.d.rejudge = declines
    out = R.sweep(st)
    assert not [f for f in (out["final"].get("edge_gate") or {}).get("remaining") or []
                if f.get("carried_over")]
    # judge failures
    final = {"edge_gate": {"remaining": [], "gate_errors": [
                 {"check": "edge_gate", "source": "a", "target": "b",
                  "note": "judge call failed"}]},
             "credence_gate": {"remaining": [], "gate_errors": []}}
    assert R.sweep_judge_failures(final) == {
        "edge_gate": [{"item": "a->b", "error": "judge call failed"}]}
    assert R.sweep_judge_failures({}) == {}


@needs_pf
def test_a_failed_judge_call_of_the_sweep_is_asked_once_more(plain_run, tmp_path):
    """D-179: an item whose judge call failed in the sweep is judged again
    on its own; answered, it is no longer a judge failure (and a finding
    the second try confirms is the check's finding); failing twice, it
    stays one."""
    st = _row_state(plain_run, tmp_path, "retry")
    k = next(iter(sorted(st.d.relations)))
    st.d.relations[k] = st.d.relations[k] + " "            # stale: the sweep judges it
    from nl_wrapper.stage2 import CHECK_BY_KEY
    g = CHECK_BY_KEY["edge_gate"]
    real_run, calls = g.run, []

    def run(first_fails, found):
        def fake(d, slots, gl, only, final):
            keys = sorted(only) if only else [k]
            calls.append(tuple(keys))
            if len(calls) <= first_fails:
                return keys, [{"check": "edge_gate", "source": x[0], "target": x[1],
                               "kind": "gate_error", "note": "judge call failed"}
                              for x in keys]
            return keys, [{"check": "edge_gate", "source": k[0], "target": k[1],
                           "kind": "magnitude", "note": "reads too strong"}] * found
        return fake
    for first_fails, found, left, remaining in ((1, 0, 0, 0), (1, 1, 0, 1), (2, 0, 1, 0)):
        calls.clear()
        st.d.judged[g.name].pop(k, None)
        st.d.relations[k] = st.d.relations[k] + " "
        object.__setattr__(g, "run", run(first_fails, found))
        try:
            out = R.sweep(st)["final"]
        finally:
            object.__setattr__(g, "run", real_run)
        assert len(calls) == 2 and calls[1] == (k,)        # the one item, once more
        assert len(out["edge_gate"]["gate_errors"]) == left
        assert len(out["judge_failures"].get("edge_gate", [])) == left
        assert len([f for f in out["edge_gate"]["remaining"]
                    if not f.get("carried_over")]) == remaining


@needs_pf
def test_a_recorded_checks_confirmed_flag_survives_the_retry(plain_run, tmp_path):
    """The recorded checks (cause order, the unstated premise) mark every
    flag advisory, the confirmed ones too. The one-item judgment the
    sweep's retry uses left out anything advisory, so a flag the second try
    CONFIRMED was dropped and the item read as judged clean (found
    2026-11-11). A confirmed flag is a finding; an unconfirmed one is not."""
    from nl_wrapper import qc
    from nl_wrapper.schemas import PremiseLink, PremiseVerdict
    st = _state(plain_run, tmp_path)
    t, causes = next(iter(qc.premise_links(st.d.graph).items()))
    real, votes = st.d.client._mock, []
    flag = PremiseVerdict(links=[PremiseLink(cause=causes[0][0], needs_fact=True,
                                             fact="the ferry serves the mill", why="w")])
    clean = PremiseVerdict(links=[PremiseLink(cause=c) for c, _w in causes])

    def mock(kind, schema, system, user):
        if kind == "qc_premise":
            return votes.pop(0)
        return real(kind=kind, schema=schema, system=system, user=user)
    st.d.client._mock = mock
    votes[:] = [flag, flag]
    _lines, found, err = R.recheck_item(st, "premise", t)
    assert not err and [f["target"] for f in found] == [t] and found[0]["confirmed"]
    votes[:] = [flag, clean, clean]                         # one judgment of three
    assert R.recheck_item(st, "premise", t) == ([], [], False)


# ── the Junction 9 editing test's fixes (2026-11-02) ────────────────────────

@needs_pf
def test_a_reworded_claims_report_is_fitted_to_the_words_it_lost_not_replaced(
        plain_run, tmp_path, monkeypatch):
    """The cascade keeps the report's source: a minimal edit, never the
    report writer (n1's census became an unrelated coaling return)."""
    st = _state(plain_run, tmp_path)
    x = "K" if "K" in st.d.evidence_texts else next(iter(st.d.evidence_texts))

    flags = []

    def fake(st_, g, k):
        # the claim's report is flagged before the cascade; the fitted one is
        # judged again (D-155) and, in the first run, passes
        if g == "observation" and k == x and (not flags or flags[-1] == "always"):
            flags.append("flag" if not flags else "always")
            return (["- the observation no longer fits the reworded claim"], [{}], False)
        if g == "observation" and k == x:
            flags.append("pass")
        return ([], [], False)
    st.recheck = fake
    _patch(monkeypatch, "regen_observation", lambda *a, **k: pytest.fail("report rewritten"))
    fitted = []
    real = R.fit_report_to_claim

    def spy(st_, n, instruction):
        fitted.append(n)
        return real(st_, n, instruction)
    _patch(monkeypatch, "fit_report_to_claim", spy)
    obs0 = st.d.evidence_texts[x]["observation"]
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim", items=[x])))
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert fitted == [x] and st.d.evidence_texts[x]["observation"] == obs0   # the mock keeps it
    assert flags == ["flag", "pass"]
    # a fitted report the check still flags gets one more fit, then fails the unit
    st = _row_state(plain_run, tmp_path, "still-flagged")
    flags[:] = ["always"]
    fitted.clear()
    st.recheck = fake
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim", items=[x])))
    assert not R.execute_unit(st, units[0])
    assert fitted == [x, x] and "fails the observation check" in units[0][0].reason
    # Junction 9 n7 (2026-11-02): the claim lost its buffers; its report kept
    # "refitted under the later fittings programme"
    st = _row_state(plain_run, tmp_path, "lost")
    x = next(n for n in st.d.evidence_texts if n in st.d.claims and n != st.d.hyp_id)
    st.recheck = lambda st_, g, k: ([], [], False)
    seen = []

    def spy_words(st_, x_, instruction):
        seen.append(instruction)
        return real(st_, x_, instruction)
    _patch(monkeypatch, "fit_report_to_claim", spy_words)
    before = st.d.glossary[x] + " fitted with long-travel buffers"
    st.d.evidence_texts[x] = dict(st.d.evidence_texts[x])
    R.claim_cascade(st, x, {}, before=before)
    # the words as written, never stripped of their "s" (G9 MSG-36)
    assert seen and "no longer says: buffers, fitted, long-travel" in seen[0]
    seen.clear()
    st.written.clear()
    R.claim_cascade(st, x, {}, before=st.d.glossary[x])    # nothing lost: effect only
    assert not seen


@needs_pf
def test_a_swap_and_a_shift_rewrite_their_links_strength_words(plain_run, tmp_path,
                                                               monkeypatch):
    st = _state(plain_run, tmp_path)
    def up(a, t):
        return st.d.emap[(a, t)]["up"] > 1
    causes = {}
    for a, t in sorted(st.d.emap):
        causes.setdefault(t, []).append(a)
    y, x1, x2 = next((t, a, b) for t, ps in causes.items()
                     for a in ps for b in ps if a < b and up(a, t) == up(b, t))
    fixed = []
    real = R.fix_relation_strength

    def spy(st_, s, t, note=None):
        fixed.append((s, t))
        return real(st_, s, t, note)
    _patch(monkeypatch, "fix_relation_strength", spy)
    st.recheck = lambda st_, g, k: ([], [], False)
    units, planned = _run(st, _finding(1, "major", ReviewAction(type="swap_weights",
                                                                items=[y, x1, x2])))
    if planned[0].status != "pending":
        pytest.skip(f"no legal swap on the showcase: {planned[0].reason}")
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert sorted(fixed) == sorted([(x1, y), (x2, y)])
    fixed.clear()
    cur = R.link_band(st.d.emap[(x1, y)])
    units, _ = _run(st, _finding(2, "major", ReviewAction(
        type="shift_weight", items=[x1, y], to_band=R.BAND_NAMES[cur - 1 if cur > 0 else 1])))
    st.written.clear()
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert fixed == [(x1, y)]          # a shift's band words follow too (2026-11-02)


@needs_pf
def test_two_swaps_that_share_a_link_are_one_unit_carried_out_in_turn(plain_run, tmp_path):
    """The user, 2026-11-13: three causes of one outcome, each read in
    another's place, need two swaps that share a link, and a finding takes
    one. The rubric asks for one finding for each swap: they are one unit
    (they touch the same link), and the second swap acts on the strengths
    the first left."""
    st = _state(plain_run, tmp_path)
    causes = {}
    for a, t in sorted(st.d.emap):
        causes.setdefault((t, st.d.emap[(a, t)]["up"] > 1), []).append(a)
    (y, _up), (a, b, c) = next(((k, ps[:3]) for k, ps in causes.items() if len(ps) >= 3),
                               ((None, None), (None, None, None)))
    if y is None:
        pytest.skip("no outcome with three causes of one direction on the showcase")
    w0 = {x: st.d.emap[(x, y)]["up"] for x in (a, b, c)}
    st.recheck = lambda st_, g, k: ([], [], False)
    units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="swap_weights", items=[y, a, b])),
        _finding(2, "major", ReviewAction(type="swap_weights", items=[y, b, c]))]))
    R.build_notes(st, planned)
    assert [p.status for p in planned] == ["pending", "pending"] and len(units) == 1
    assert R.execute_unit(st, units[0]), units[0][0].reason
    w1 = {x: st.d.emap[(x, y)]["up"] for x in (a, b, c)}
    assert len(set(w0.values())) == 3
    assert w1 == pytest.approx({a: w0[b], b: w0[c], c: w0[a]})


@needs_pf
def test_a_report_shifts_four_steps_a_link_two_and_each_four_over_every_round(plain_run,
                                                                             tmp_path):
    """2026-11-02: a report's reading follows its observation, not its scale
    word (Junction 9 n14 read dramatic on a weak number), so a report may
    shift 4 steps and a link 2. Ruling Q17 (cleanup E18): the link at most 4
    steps from its band before the review, every round together; reports
    had no total over the rounds (4 steps per edit, so 8 over two rounds),
    now the same 4-step total as links."""
    st = _state(plain_run, tmp_path)
    top = len(R.BAND_NAMES) - 1
    x, cur = next((n, b) for n in st.d.evidence_texts
                  for b in [R.report_band(causal_graph_lr(st, n))[1]] if b <= top - 4)
    for steps, ok in ((4, True), (5, False)):
        if cur + steps > top:
            continue
        why = R.check_action(st, ReviewAction(type="shift_report", items=[x],
                                              to_band=R.BAND_NAMES[cur + steps]))
        assert (why is None) is ok, why
    k, lb = next((kk, R.link_band(e)) for kk, e in st.d.emap.items()
                 if R.link_band(e) is not None and R.link_band(e) <= top - 3)
    why = R.check_action(st, ReviewAction(type="shift_weight", items=list(k),
                                          to_band=R.BAND_NAMES[lb + 3]))
    assert why and "more than 2 steps" in why
    assert "shift_report at most 4 steps" in R.legality_text(R.legality(st.d))
    # a link: at most 4 steps over every round
    st = _row_state(plain_run, tmp_path, "link")
    k = next(k for k in sorted(st.d.emap) if R.link_band(st.d.emap[k]) is not None
             and 1 <= R.link_band(st.d.emap[k]) <= len(R.BAND_NAMES) - 2)
    b = R.link_band(st.d.emap[k])
    up = len(R.BAND_NAMES) - 1 - b >= b          # the side with room
    step = 1 if up else -1
    a = ReviewAction(type="shift_weight", items=list(k), to_band=R.BAND_NAMES[b + step])
    assert R.check_action(st, a) is None
    assert st.history.bands0[("w", *k)] == b
    # as if earlier rounds had moved it 4 steps already: one more is refused
    st.history.bands0[("w", *k)] = b - 4 * step
    reason = R.check_action(st, a)
    assert reason and "at most 4 over every round" in reason
    # 3 steps already: one more is legal
    st.history.bands0[("w", *k)] = b - 3 * step
    assert R.check_action(st, a) is None
    # back toward where it started stays legal (the undo rule is separate)
    st.history.bands0[("w", *k)] = b + 2 * step
    assert R.check_action(st, a) is None
    # a report: the same total
    st = _row_state(plain_run, tmp_path, "report")
    top = len(R.BAND_NAMES) - 1
    x, b = next((n, R.report_band(causal_graph_lr(st, n))[1])
                for n in sorted(st.d.evidence_texts)
                if 1 <= R.report_band(causal_graph_lr(st, n))[1] <= top - 1)
    step = 1 if top - b >= b else -1
    a = ReviewAction(type="shift_report", items=[x], to_band=R.BAND_NAMES[b + step])
    assert R.check_action(st, a) is None
    assert st.history.bands0[("r", x)] == b
    st.history.bands0[("r", x)] = b - 4 * step
    reason = R.check_action(st, a)
    assert reason and f"the report of {x} would end 5 steps" in reason


@needs_pf
def test_a_report_that_reads_off_its_number_hands_off_to_a_shift_to_the_step_it_reads(
        plain_run, tmp_path, monkeypatch):
    """The fresh Junction 9 review: n14's discount dropped, the writer wrote
    "rise strongly" on a weak number. The sentence is now bare at the
    current step; a report that then reads elsewhere needs its number moved.
    The hybrid Junction 9 test: n14 shifted weak -> substantial read
    dramatic (10x) once its sentence was bare. The shift is held to the
    report check; a miss hands the finding to a shift to the step read,
    within four steps of the old number."""
    st = _state(plain_run, tmp_path)
    x = next(n for n in st.d.evidence_texts
             if R.report_band(causal_graph_lr(st, n))[1] <= len(R.BAND_NAMES) - 3)
    lr = causal_graph_lr(st, x)
    _dr, cur = R.report_band(lr)
    read = R.band_factor(cur + 2, R.item_rng(0, "t")) * (1 if lr >= 1 else -1)
    read = read if lr >= 1 else 1 / -read
    seen = []
    real = R.rewrite_effect

    def spy(st_, n, instruction, **kw):
        seen.append(kw)
        return real(st_, n, instruction, **kw)
    _patch(monkeypatch, "rewrite_effect", spy)

    def fake(st_, g, k):
        if g == "evidence" and k == x:
            return (["-"], [{"kind": "magnitude", "graded_factor": read, "gold_factor": lr}],
                    False)
        return ([], [], False)
    st.recheck = fake
    units, planned = _run(st, _finding(1, "major", ReviewAction(type="regen_report_effect",
                                                                items=[x])))
    assert R.execute_unit(st, units[0]) is False and "must move" in planned[0].reason
    assert seen[0] == {"bare": True}
    alts = R.alternative_units(st, planned)
    a = alts[0][0].action
    assert a.type == "shift_report" and a.to_band == R.BAND_NAMES[cur + 2]
    st.recheck = lambda st_, g, k: ([], [], False)
    assert R.execute_unit(st, alts[0]), alts[0][0].reason
    # a NEW report that reads off its number (D-195; nested-1008 n12): the
    # report passed its own check, so it is kept, with no second attempt,
    # and the shift that takes the finding over writes under it
    st3 = _row_state(plain_run, tmp_path, "new-report")
    st3.recheck = fake
    old = st3.d.evidence_texts[x]["observation"]
    real_obs = R.regen_observation

    wrote = []

    def new_report(st_, n, note, **kw):
        real_obs(st_, n, note, **kw)
        wrote.append(n)
        st_.d.evidence_texts[n]["observation"] = "The harbour log shows the ferry tied up."
    _patch(monkeypatch, "regen_observation", new_report)
    units, planned = _run(st3, _finding(1, "major", ReviewAction(type="regen_observation",
                                                                 items=[x])))
    assert R.execute_unit(st3, units[0]) is False and "must move" in planned[0].reason
    assert st3.d.evidence_texts[x]["observation"] == old            # undone
    assert st3.kept_reports[x]["observation"].startswith("The harbour log")
    assert wrote == [x]                                             # one attempt
    alts = R.alternative_units(st3, planned)
    a = alts[0][0].action
    assert a.type == "shift_report" and a.to_band == R.BAND_NAMES[cur + 2]
    st3.recheck = lambda st_, g, k: ([], [], False)
    assert R.execute_unit(st3, alts[0]), alts[0][0].reason
    assert st3.d.evidence_texts[x]["observation"].startswith("The harbour log")
    assert R.report_band(causal_graph_lr(st3, x))[1] == cur + 2
    assert "reports" in st3.edits[-1]["texts"]
    # a minor finding never gets a number edit this way
    st2 = _row_state(plain_run, tmp_path, "minor")
    st2.report_readings[x] = read
    p = R.Planned(finding=_finding(2, "minor", ReviewAction(type="regen_report_effect",
                                                            items=[x])),
                  index=0, action=ReviewAction(type="regen_report_effect", items=[x]),
                  status="carry_over")
    assert R.alternative_units(st2, [p]) == []
    # a shift that reads past its new step goes to the step it reads
    st = _row_state(plain_run, tmp_path, "past")
    top = len(R.BAND_NAMES) - 1
    x, cur = next((n, b) for n in st.d.evidence_texts
                  for b in [R.report_band(causal_graph_lr(st, n))[1]] if b <= top - 4)
    lr = causal_graph_lr(st, x)
    up = lr >= 1
    target = R.BAND_NAMES[cur + 1]
    read = R.band_factor(cur + 4, R.item_rng(0, "t"))
    read = read if up else 1 / read

    def fake(st_, g, k):
        if g == "evidence" and k == x:
            return (["-"], [{"kind": "magnitude", "graded_factor": read, "gold_factor": lr}],
                    False)
        return ([], [], False)
    st.recheck = fake
    units, planned = _run(st, _finding(1, "major", ReviewAction(type="shift_report",
                                                                items=[x], to_band=target)))
    assert R.execute_unit(st, units[0]) is False and "must move" in planned[0].reason
    assert R.report_band(causal_graph_lr(st, x))[1] == cur          # rolled back
    alts = R.alternative_units(st, planned)
    a = alts[0][0].action
    assert a.type == "shift_report" and a.to_band == R.BAND_NAMES[cur + 4]
    st.recheck = lambda st_, g, k: ([], [], False)
    assert R.execute_unit(st, alts[0]), alts[0][0].reason
    assert R.report_band(causal_graph_lr(st, x))[1] == cur + 4


@needs_pf
def test_the_hybrid_merges_the_independent_read_and_confirms_before_planning(
        plain_run, tmp_path):
    """2026-11-02: two reads, one merge, then each critical or major finding
    with an edit judged on its own; an unconfirmed one is recorded, and a
    confirmed one takes its judges' severity."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import (
        ColdReviewFinding,
        ColdReviewResult,
        ConfirmVerdict,
        MergeLink,
        MergeResult,
    )
    doc = (plain_run / DOCUMENT_FILE).read_text()
    base = oracle_mock(json.loads(doc))
    cold = ColdReviewResult(verdict="not_ready", findings=[
        ColdReviewFinding(id="F1", severity="major", category="mechanism", items=["A0->A1"],
                           why_it_misleads="a clue, not a cause"),
        ColdReviewFinding(id="F2", severity="major", category="prose", items=["K"],
                           why_it_misleads="a twin of an editing finding")])
    added = ReviewFinding(id="F1", severity="major", category="mechanism", items=["A0->A1"],
                          why_it_misleads="a clue, not a cause",
                          action=ReviewAction(type="regen_relation", items=["A0", "A1"]))
    calls = []

    def mock(kind, schema, system, user):
        calls.append(kind)
        if kind in (R.COLD_KIND, R.COLD_KIND_LAST) and schema is ColdReviewResult:
            return cold
        if kind == "review_merge":
            first = re.search(r"^- (F\d+) ", user.split("EDITING REVIEW'S FINDINGS:")[1],
                              flags=re.M).group(1)
            return MergeResult(duplicates=[MergeLink(cold_id="F2", same_as=first)],
                               added=[added])
        if kind == "review_confirm":
            if "a clue, not a cause" in user:     # the added finding: confirmed, but minor
                return ConfirmVerdict(real=True, severity="minor")
            if "FINDING:\n- F1 " in user:          # the editing review's F1: not real
                return ConfirmVerdict(real=False)
        return base(kind=kind, schema=schema, system=system, user=user)
    client = LLMClient(mock=mock)
    res = R.review_folder(plain_run, client, out=tmp_path / "h", report_only=True,
                          log=lambda *_: None)
    r1 = res["review"]["step1"]
    ids = [f["id"] for f in r1["findings"]]
    assert "X1" in ids                            # the clash with F1 renamed
    assert calls.count("review_merge") == 1
    conf = r1["hybrid"]["confirmation"]
    assert conf["F1"]["real"] is False and len(conf["F1"]["verdicts"]) == 2
    f1 = next(f for f in r1["findings"] if f["id"] == "F1")
    assert f1["action"]["type"] == "record" and "not confirmed" in f1["action"]["rationale"]
    x1 = next(f for f in r1["findings"] if f["id"] == "X1")
    assert x1["severity"] == "minor" and conf["X1"]["severity_before"] == "major"
    # cleanup E26: a colliding id took X{n} without checking that X{n} was
    # free; it takes the next free one
    from nl_wrapper.review.hybrid import free_id
    assert free_id({"F1"}) == "X1"
    assert free_id({"F1", "X1", "X2"}) == "X3"


# ── rounds (user, 2026-11-02) ───────────────────────────────────────────────

def _shift(st, i, k, up=True):
    cur = R.link_band(st.d.emap[k])
    to = cur + 1 if (up and cur < 6) or cur == 0 else cur - 1
    return _finding(i, "major", ReviewAction(type="shift_weight", items=list(k),
                                             to_band=R.BAND_NAMES[to]))


@needs_pf
def test_a_later_round_never_undoes_an_earlier_edit_nor_retries_a_dead_end(plain_run,
                                                                          tmp_path):
    st = _state(plain_run, tmp_path)
    k = next(k for k in st.d.emap if R.link_band(st.d.emap[k]) not in (None, 0, 6))
    b0 = R.link_band(st.d.emap[k])
    units, _ = _run(st, _shift(st, 1, k, up=True))
    assert R.execute_unit(st, units[0])
    assert st.history.moves[("w", *k)] == [(1, "shift_weight", 1, ())]
    st.history.round = 2
    back = _finding(2, "major", ReviewAction(type="shift_weight", items=list(k),
                                             to_band=R.BAND_NAMES[b0]))
    units, planned = _run(st, back)
    assert not units and "would undo" in planned[0].reason
    further = _finding(3, "major", ReviewAction(type="shift_weight", items=list(k),
                                                to_band=R.BAND_NAMES[min(b0 + 2, 6)]))
    assert _run(st, further)[0]                   # the same way again is allowed
    flip = ReviewAction(type="flip_sign", items=list(k))
    st.history.moves[("w", *k)].append((1, "flip_sign", 0, ()))
    assert "second flip" in R.check_action(st, flip)
    # an edit refused or failed in two earlier rounds is recorded
    k = next(iter(st.d.relations))
    a = ReviewAction(type="regen_relation", items=list(k))
    st.history.dead_ends[R.edit_sig(a)] = [(1, "permission refused: x")]
    assert R.check_action(st, a) is None
    st.history.dead_ends[R.edit_sig(a)].append((2, "unit failed: y"))
    assert "refused or failed in 2 earlier rounds" in R.check_action(st, a)
    # a link an earlier round rewrote, its finding still there in part, may
    # be rewritten again (D-186: D-161's bar is gone; since the edit gate a
    # rewrite that fails is undone, so "persisting" is a partial fix)
    k2 = next(x for x in st.d.relations if x != k)
    b = ReviewAction(type="regen_relation", items=list(k2))
    st.history.rounds.append({"round": 1, "findings": [
        {"id": "F3", "severity": "major", "category": "mechanism",
         "items": [f"{k2[0]}→{k2[1]}"], "action": "regen_relation",
         "outcome": "persisting", "reason": "", "why": ""}]})
    assert R.check_action(st, b) is None


@needs_pf
def test_a_setting_edit_adds_one_sentence_and_every_check_reading_it_runs_again(
        plain_run, tmp_path):
    """D-162: add_setting_fact appends one sentence to the World line; every
    item whose judge reads the setting is judged again, and one that passed
    before and fails now undoes the edit, the World line included. An era
    finding takes it; any other edit of an era finding is recorded."""
    st = _state(plain_run, tmp_path)
    world0 = st.d.topic.world
    fact = "The city's charter is granted by the king and its walls by his duke."
    ok = ReviewAction(type="add_setting_fact", shared_fact=fact)
    assert R.check_action(st, ok) is None
    for bad, why in ((ReviewAction(type="add_setting_fact"), "needs the sentence"),
                     (ReviewAction(type="add_setting_fact", shared_fact="n3 holds."), "by its id"),
                     (ReviewAction(type="add_setting_fact", shared_fact="w " * 41), "over 40")):
        assert why in R.check_action(st, bad)
    era = ReviewFinding(id="F1", severity="major", category="era", items=[], action=ok)
    units, planned = _run(st, era)
    assert planned[0].status == "pending"
    other = ReviewFinding(id="F2", severity="major", category="era", items=["K"],
                          action=ReviewAction(type="rewrite_claim", items=["K"]))
    assert _run(st, other)[1][0].status == "record"
    judged = []

    def recheck(st_, g, k):
        judged.append((g, k))
        return [], [], False
    st.recheck = recheck
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert st.d.topic.world == f"{world0} {fact}"
    assert judged and any(g == "mechanism" for g, _k in judged)    # reads the setting
    assert '"setting"' in R.document_text(st) and fact in R.document_text(st)
    # the round's document is annotated with the edit among its edited items
    # (a one-part key crashed nested-1008's round 2, 2026-11-10)
    from nl_wrapper.schemas import ColdReviewResult
    report = {"proposals": []}
    doc = R.annotate_document(R.document_text(st), st, report,
                              ColdReviewResult(verdict="ready", findings=[]))
    assert fact in doc
    # an item that passed on the old setting and fails on the new: undone
    st = _row_state(plain_run, tmp_path, "setting-undone")
    units, _ = _run(st, era)
    k0 = next(k for k in st.d.relations
              if st.d.judged["mechanism"].get(k) is not None)
    st.recheck = lambda st_, g, k: ((["- it now clashes with the setting"], [{"kind": "x"}],
                                     False) if (g, k) == ("mechanism", k0) else ([], [], False))
    assert not R.execute_unit(st, units[0])
    assert "after the setting edit" in units[0][0].reason and st.d.topic.world == world0


@needs_pf
def test_a_text_is_rewritten_once_a_round_and_three_times_across_rounds(plain_run,
                                                                       tmp_path):
    st = _state(plain_run, tmp_path)
    k = next(iter(st.d.relations))
    st.history.rewrites[("link", *k)] = R.REWRITE_CAP
    units, planned = _run(st, _finding(1, "major", ReviewAction(type="regen_relation",
                                                                items=list(k))))
    assert not units and "already rewritten 3 times" in planned[0].reason
    with pytest.raises(R.UnitFailed, match="earlier rounds"):
        R.write_once(st, ("link", *k))           # a cascade reaching it fails its unit
    # and once per round
    st = _row_state(plain_run, tmp_path, "round")
    st.written.add(("link", "A0", "A1"))          # rewritten by an earlier unit
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="regen_relation", items=["A0", "A1"]))])
    units, _ = R.prescreen(st, res)
    assert R.execute_unit(st, units[0]) is False
    assert "already rewritten this round" in units[0][0].reason


@needs_pf
def test_the_plan_follows_a_committed_claim_rewrite(plain_run, tmp_path, monkeypatch):
    from nl_wrapper import annotate
    from nl_wrapper.stage1 import slots
    st = _state(plain_run, tmp_path)
    plan0 = slots.entries_of(st.d.topic)
    x = next(n for n in plan0 if n in st.d.glossary and n != st.d.hyp_id
             and n in st.d.claims)
    st.recheck = lambda st_, g, k: ([], [], False)
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim", items=[x])))
    assert R.execute_unit(st, units[0])
    new = st.d.glossary[x]
    assert new != plan0[x]
    assert slots.entries_of(st.d.topic)[x] == new == st.d.planned[x]
    assert slots.if_false_of(st.d.topic)[x] == ""
    assert repr(new) in "\n".join(annotate.planned_material_lines(st.d.topic, x))
    assert st.history.plan_edits[x] == {"round": 1, "before": plan0[x], "after": new}
    assert st.edits[-1]["plan_entries"][x]["after"] == new


def _rounds_client(doc, final_finding=True):
    """The oracle mock, with a final review that always leaves one major
    finding (so the rounds go on) and a record of every prompt."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import ColdReviewFinding, ColdReviewResult
    base = oracle_mock(json.loads(doc))
    calls = []

    def mock(kind, schema, system, user):
        calls.append((kind, getattr(schema, "__name__", ""), user))
        if kind in (R.COLD_KIND, R.COLD_KIND_LAST) and schema is ColdReviewResult and final_finding:
            return ColdReviewResult(verdict="not_ready", findings=[ColdReviewFinding(
                id="F1", severity="major", category="claim_meaning", items=["K"],
                why_it_misleads="still reads as a verdict")])
        return base(kind=kind, schema=schema, system=system, user=user)
    return LLMClient(mock=mock), calls


@needs_pf
def test_rounds_run_on_their_own_output_until_the_cap_and_resume_finished(plain_run,
                                                                         tmp_path):
    doc = (plain_run / DOCUMENT_FILE).read_text()
    client, calls = _rounds_client(doc)
    out = tmp_path / "rv"
    res = R.review_folder(plain_run, client, out=out, log=lambda *_: None, rounds=3)
    rv = res["review"]
    assert [r["round"] for r in rv["rounds"]] == [1, 2, 3]
    assert rv["stopped"] == "the round cap (3)"
    # every round's cold read leaves the same confirmed finding: a tie, so
    # round 1's case ships (D-174) and rounds 2-3 are on record after it
    assert rv["shipped_round"] == 1 and len(rv["later_rounds"]) == 2
    every = [*rv["earlier_rounds"], rv, *rv["later_rounds"]]
    for k in (1, 2, 3):
        # a round's summary is a round summary, never a "final" review
        assert (out / f"round-{k}" / "round-summary.json").exists()
        assert not list((out / f"round-{k}").glob("final-*"))
    # one cold review (two readings each, D-196) beside round 1's editing
    # review; later rounds reuse the previous round's cold review after its
    # edits
    finals = [c for c in calls if c[0] in (R.COLD_KIND, R.COLD_KIND_LAST)
              and c[1] == "ColdReviewResult"]
    edits = [c for c in calls if c[0] == "review" and c[1] == "ReviewResult"]
    two = R.COLD_READINGS
    assert len(finals) == 4 * two and len(edits) == 3
    # the third (last) round's after its edits has its own call kind
    assert [c[0] for c in finals] == [R.COLD_KIND] * 3 * two + [R.COLD_KIND_LAST] * two
    assert "EARLIER ROUNDS" not in edits[0][2]
    assert "EARLIER ROUNDS" in edits[1][2] and "Round 1:" in edits[1][2]
    assert "Round 2:" in edits[2][2]
    assert every[1]["step1"]["hybrid"]["cold_reused"] is True
    # round 2 re-proposes round 1's flip: refused, it would undo it
    r2 = every[1]["step1"]
    flips = {f["id"] for f in r2["findings"] if f["action"]["type"] == "flip_sign"}
    plan2 = [p for p in r2["plan"] if p["id"] in flips]
    assert plan2 and all(p["status"] == "record" and "second flip" in p["reason"]
                         for p in plan2)
    # round 3's graph holds every round's edits; the shipped one is round 1's
    j = json.loads((out / "round-3" / "reviewed-graph.json").read_text())
    assert {e["round"] for e in j["metadata"]["review"]["edits"]} >= {1, 2}
    assert j["metadata"]["review"]["rounds"] == 3
    assert (out / "reviewed-graph.json").read_text() == \
        (out / "round-1" / "reviewed-graph.json").read_text()
    s = json.loads((out / "review-summary.json").read_text())
    assert len(s["rounds"]) == 3 and s["stopped"] == "the round cap (3)"
    assert "## Rounds" in (out / "review-summary.md").read_text()
    # the last cold review's major finding is confirmed before the outsider
    # file is written: two more judgments, the case as the cold review read it
    assert set(rv["last_cold_confirmation"]) == {"F1"}
    # (the round's re-checks follow it: they carry their own note)
    confirms = [c for c in calls if c[0] == "review_confirm"
                and "raised on an earlier text" not in c[2]]
    assert confirms and "still reads as a verdict" in confirms[-1][2]
    assert "The reviewer proposes" not in confirms[-1][2]
    total = rv["rounds"][-1]["total_shift_bits"]
    assert total <= R.MODEL_MAX_TOTAL_BITS + 1e-9
    # a finished round is reused on resume: no call at all
    client, calls = _rounds_client(doc)
    again = R.review_folder(plain_run, client, out=out, log=lambda *_: None, rounds=3,
                            resume=True)
    assert calls == [] and again["document"] == res["document"]
    assert again["review"]["rounds"] == rv["rounds"]


def test_the_next_round_reads_a_refusals_suggested_change():
    """D-163 (user, 2026-11-10): an edit the permission check refused with
    a suggested change reaches the next editing read with that change; the
    judge that made it read the whole case."""
    from nl_wrapper.review.state import History
    h = History(of=3)
    h.rounds.append({"round": 1, "findings": [
        {"id": "F3", "severity": "major", "category": "hidden_link", "items": ["n7"],
         "action": "regen_relation", "outcome": "refused",
         "reason": "permission refused (the edit does not fix it): the route stays",
         "amendment": "Rewrite n7 as an oversight rule that names no basis for the levy",
         "why": "w"}]})
    text = R.earlier_rounds_text(h)
    assert "refused (permission refused" in text
    assert "The refusal suggested instead: Rewrite n7 as an oversight rule" in text
    h.rounds[0]["findings"][0]["amendment"] = ""
    assert "suggested instead" not in R.earlier_rounds_text(h)


@needs_pf
def test_the_rounds_run_to_the_cap_unless_a_round_leaves_nothing_open(plain_run, tmp_path,
                                                                        monkeypatch):
    """D-173 (user, 2026-11-10): nothing ends the rounds early, with one
    exception since D-216 (user, 2026-11-13): a round whose ledger leaves no
    open critical or major finding. With that set aside every round runs,
    and the last round's cold read after the edits is the high one
    (COLD_KIND_LAST); with it, the clean case ends after round 1, whose
    reads were all of the first kind."""
    doc = (plain_run / DOCUMENT_FILE).read_text()
    two = R.COLD_READINGS
    client, calls = _rounds_client(doc, final_finding=False)
    res = R.review_folder(plain_run, client, out=tmp_path / "rv", log=lambda *_: None)
    assert [r["round"] for r in res["review"]["rounds"]] == [1]
    assert res["review"]["stopped"] == "round 1 left no open critical or major finding"
    kinds = [c[0] for c in calls]
    assert kinds.count(R.COLD_KIND) == 2 * two and kinds.count(R.COLD_KIND_LAST) == 0
    _patch(monkeypatch, "settled", lambda res, ledger: False)
    client, calls = _rounds_client(doc, final_finding=False)
    res = R.review_folder(plain_run, client, out=tmp_path / "rv2", log=lambda *_: None)
    assert R.ROUNDS == 3                    # the default cap (D-222)
    assert [r["round"] for r in res["review"]["rounds"]] == [1, 2, 3]
    assert res["review"]["stopped"] == "the round cap (3)"
    kinds = [c[0] for c in calls]
    assert kinds.count(R.COLD_KIND) == 3 * two and kinds.count(R.COLD_KIND_LAST) == two
    assert not hasattr(R, "stop_reason")


@needs_pf
def test_the_best_rounds_case_ships_not_the_last(plain_run, tmp_path, monkeypatch):
    """D-174 (user, 2026-11-10): round 2 can leave the case worse than round
    1 (4 of 6 measured reviews did). The case of the round whose cold read
    left the fewest confirmed critical/major findings ships, with that
    round's edits only; the later rounds stay on record. (The stop of D-216
    is set aside: here round 1 leaves nothing open and would end the
    review.)"""
    from nl_wrapper.client import LLMClient
    _patch(monkeypatch, "settled", lambda res, ledger: False)
    from nl_wrapper.schemas import ColdReviewFinding, ColdReviewResult
    doc = (plain_run / DOCUMENT_FILE).read_text()
    base = oracle_mock(json.loads(doc))

    def mock(kind, schema, system, user):
        if kind == R.COLD_KIND_LAST and schema is ColdReviewResult:   # round 2's after-edits read
            return ColdReviewResult(verdict="not_ready", findings=[ColdReviewFinding(
                id="F1", severity="major", category="claim_meaning", items=["K"],
                why_it_misleads="reads as a verdict")])
        return base(kind=kind, schema=schema, system=system, user=user)
    lines = []
    res = R.review_folder(plain_run, LLMClient(mock=mock), out=tmp_path / "rv",
                          log=lines.append, rounds=2)
    rv = res["review"]
    assert [r["confirmed_open"] for r in rv["rounds"]] == [0, 1]
    # what picks the round: each round's ledger (D-180)
    assert all(set(r["open"]) == {"critical", "major", "unsettled"} for r in rv["rounds"])
    assert rv["rounds"][0]["open"]["major"] < rv["rounds"][1]["open"]["major"]
    assert rv["shipped_round"] == 1 and len(rv["later_rounds"]) == 1
    assert not rv["earlier_rounds"]
    r1 = json.loads((tmp_path / "rv" / "round-1" / "reviewed-graph.json").read_text())
    assert json.loads(res["document"]) == r1                       # round 1's case
    # round 1's edits only: round 2 committed some, and none of them ship
    assert json.loads(json.dumps(rv["edits"])) == r1["metadata"]["review"]["edits"]
    assert len(rv["edits"]) == rv["rounds"][0]["committed"]
    assert rv["rounds"][1]["committed"] > 0
    assert any("shipping round 1's case" in str(x) for x in lines)
    assert res["qc_report"]["review"]["shipped_round"] == 1


def test_the_round_that_ships_is_the_one_its_ledger_leaves_least_open():
    """D-180: each round's ledger counts every judgment that applies to its
    texts; the round with the least left open ships (unresolved critical,
    then major, then critical/major still unsettled), ties to the earlier
    round, and a round whose cold read failed only when every round's
    did."""
    def led(*recs):
        return {"records": [{"status": s, "impact": i} for s, i in recs]}
    ok = {"review": {"cold_review": {"verdict": "ready", "findings": []}}}
    failed = {"review": {"cold_review": {"verdict": "failed", "findings": []}}}
    two_major = led(("unresolved", "major"), ("unresolved", "major"), ("fixed", "critical"))
    one_major = led(("unresolved", "major"), ("unresolved", "minor"), ("dismissed", "major"))
    one_critical = led(("unresolved", "critical"))
    assert R.open_counts(two_major) == (0, 2, 0, 0, 0)       # fixed counts for nothing
    assert R.best_round([ok, ok], [two_major, one_major]) == 1
    assert R.best_round([ok, ok], [one_major, one_critical]) == 0    # a critical outweighs
    assert R.best_round([ok, ok], [one_major, one_major]) == 0       # a tie: the earlier
    # a finding not re-checked counts as open (D-182: only the shipped
    # round's are re-checked, after it is chosen)
    waiting = led(("unresolved", "major"), ("not_rechecked", "major"))
    assert R.open_counts(waiting) == (0, 2, 0, 0, 0)
    assert R.best_round([ok, ok], [waiting, one_major]) == 1
    # an unsettled major (disputed, not judged) breaks a tie
    unsettled = led(("unresolved", "major"), ("disputed", "major"))
    assert R.open_counts(unsettled) == (0, 1, 1, 0, 0)
    assert R.best_round([ok, ok], [unsettled, one_major]) == 1
    assert R.best_round([ok, failed], [two_major, led()]) == 0
    assert R.best_round([failed, failed], [two_major, led()]) == 1


def _gated(plain_run, tmp_path, answer):
    """A review state whose edit-gate judges answer `answer(n)` to the n-th
    gate question (None: the oracle's "fixed"), and every call made. Each
    writing of a link's text reads differently from the last."""
    from nl_wrapper.client import LLMClient
    st = _state(plain_run, tmp_path)
    base, calls, asked = oracle_mock(json.loads(st.doc)), [], []

    def mock(kind, schema, system, user):
        calls.append((kind, user))
        if kind == "review_confirm" and R.GATE_NOTE in user:
            asked.append(user)
            got = answer(len(asked))
            if got is not None:
                return got
        got = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "edge_reasons":       # a link written again reads differently
            n = sum(1 for k, _u in calls if k == "edge_reasons")
            for r in got.reasons:
                r.if_true = f"{r.if_true.rstrip('.')}, by the tally of week {n}."
        return got
    st.d.client = LLMClient(mock=mock)
    return st, calls, asked


@needs_pf
def test_an_edit_that_leaves_its_finding_standing_is_made_once_more_then_undone(plain_run,
                                                                               tmp_path):
    """D-184, the edit gate: after a unit's texts pass their checks, the
    confirmers judge its finding on the case as the unit leaves it. Still
    real at its severity: the unit is undone and made once more, its writer
    told what the first attempt wrote and why it failed; still real again,
    it is undone for good with the judges' reason. A number edit has no
    text to write again: one verdict, then undone."""
    from nl_wrapper.schemas import ConfirmVerdict
    still = ConfirmVerdict(real=True, severity="major", reason="the route is still there")
    st, calls, asked = _gated(plain_run, tmp_path, lambda n: still)
    k = next(iter(st.d.relations))
    before = dict(st.d.relations)
    units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _link_finding(1, "major", k)]))
    assert R.execute_unit(st, units[0]) is False
    assert len(asked) == 4                                  # two judges, two attempts
    # the judges read the round's starting case, and what changed in the message
    assert "Everything changed in this round so far:" in asked[0]
    p = units[0][0]
    assert p.status == "carry_over"
    assert "left its finding standing: the route is still there" in p.reason
    assert st.d.relations == before and not st.gate_checks and not st.edits
    # the second attempt's writer read the first one's failure
    writes = [u for kind, u in calls if kind != "review_confirm"
              and "an earlier attempt at this edit was made and undone" in u]
    assert writes and all("the route is still there" in u for u in writes)
    assert st.retry_note == ""

    st, calls, asked = _gated(plain_run, tmp_path, lambda n: still)
    up = R.BAND_NAMES[min(R.link_band(st.d.emap[("A1", "A2")]) + 1, 6)]
    units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="shift_weight", items=["A1", "A2"],
                                          to_band=up))]))
    doc0 = st.doc
    assert R.execute_unit(st, units[0]) is False and st.doc == doc0
    assert len(asked) == 2                                  # no text: no second attempt


@needs_pf
def test_an_edit_that_changed_none_of_its_findings_texts_is_still_made_once_more(plain_run,
                                                                                tmp_path):
    """D-194 as amended 2026-11-11: an edit the gate judges to have left
    its finding standing gets its second attempt whatever it changed (here
    a finding on two claims, answered by a rewrite of the link between
    them). The first build skipped it when the edit changed none of the
    texts the finding names, and counted a gate-text rewrite as missing a
    finding that named the gate claim and its link (nested-1008)."""
    from nl_wrapper.schemas import ConfirmVerdict
    still = ConfirmVerdict(real=True, severity="major", reason="the claim is unchanged")
    st, calls, asked = _gated(plain_run, tmp_path, lambda n: still)
    k = next(iter(st.d.relations))
    units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="regen_relation", items=list(k)))]))
    assert R.execute_unit(st, units[0]) is False
    assert len(asked) == 4                                  # two judges, two attempts
    assert "changed none of the texts" not in units[0][0].reason
    assert [u for _k, u in calls if "an earlier attempt at this edit" in u]


@needs_pf
def test_a_failed_edits_writer_in_the_next_round_reads_what_went_wrong(plain_run, tmp_path):
    """D-194: what a failed edit's last attempt wrote, and what was wrong
    with it, is kept for the same edit's writer in a LATER round: its first
    attempt there reads it. The round the edit failed in does not."""
    from nl_wrapper.schemas import ConfirmVerdict
    still = ConfirmVerdict(real=True, severity="major", reason="the route is still there")
    st, calls, asked = _gated(plain_run, tmp_path, lambda n: still if n <= 4 else None)
    k = next(iter(st.d.relations))

    def unit():
        units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
            _link_finding(1, "major", k)]))
        return units[0]
    assert R.execute_unit(st, unit()) is False              # both attempts fail
    (kept,) = st.history.failed_writes.values()
    assert kept["round"] == 1 and "the route is still there" in kept["note"]
    # the same round: an edit of the same signature starts clean
    st.written.clear()
    n0 = len(calls)
    st.history.round = 2
    assert R.execute_unit(st, unit()) is True
    first = [u for kind, u in calls[n0:] if kind != "review_confirm"
             and "an earlier attempt at this edit was made and undone" in u]
    assert first and all("the route is still there" in u for u in first)
    assert st.gate_checks[-1]["attempt"] == 1


@needs_pf
def test_the_gate_keeps_a_fix_a_partial_fix_and_a_second_attempt_that_works(plain_run,
                                                                           tmp_path):
    """D-184: an edit judged to have fixed its finding is kept, its verdict
    on record; so is one that left the defect at a LOWER severity (a partial
    fix); and a second attempt the judges accept is kept as attempt 2. No
    verdict (the calls fail) does not undo a clean edit."""
    from nl_wrapper.schemas import ConfirmVerdict
    still = ConfirmVerdict(real=True, severity="major", reason="half fixed")

    def run(severity, answer):
        st, _calls, asked = _gated(plain_run, tmp_path, answer)
        k = next(iter(st.d.relations))
        units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
            _link_finding(1, severity, k)]))
        return R.execute_unit(st, units[0]), st, asked
    ok, st, asked = run("major", lambda n: None)            # the oracle: fixed
    assert ok and len(asked) == 2
    (g,) = st.gate_checks
    assert g["finding"] == "F1" and g["conf"]["real"] is False and g["attempt"] == 1
    assert len(g["purview"]) == 16
    ok, st, asked = run("critical", lambda n: still)        # critical -> major
    assert ok and st.gate_checks[0]["conf"]["real"] is True and len(asked) == 2
    ok, st, asked = run("major", lambda n: still if n <= 2 else None)
    assert ok and st.gate_checks[0]["attempt"] == 2 and len(asked) == 4

    def down(n):
        raise RuntimeError("timed out")
    ok, st, asked = run("major", down)
    assert ok and st.gate_checks[0]["conf"]["verdicts"] == []


@needs_pf
def test_a_text_check_that_fails_gets_one_more_attempt_told_why(plain_run, tmp_path):
    """D-184: every judged check on a unit's new text gives the unit one
    more attempt, its writers told what the check found; here a claim
    rewrite that turns a link around, then does not."""
    st, calls, _asked = _gated(plain_run, tmp_path, lambda n: None)
    units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="rewrite_claim", items=["K"]))]))
    real, turned = R.recheck_item, []

    def once(st_, g, k):
        if g == "edge" and not turned:
            turned.append(k)
            return (["- it reads the other way"],
                    [{"kind": "direction", "note": "reads the other way"}], False)
        return real(st_, g, k)
    st.recheck = once
    assert R.execute_unit(st, units[0]) is True
    assert st.gate_checks[0]["attempt"] == 2
    told = [u for _k, u in calls if "an earlier attempt at this edit was made and undone" in u]
    assert told and all("it reads the other way" in u for u in told)


@needs_pf
def test_the_reviews_own_rewrites_are_held_to_the_checks_that_own_them(plain_run, tmp_path,
                                                                      monkeypatch):
    """D-188: a starting-credence text, a gate text and a new report the
    reviewer rewrites are judged by their own checks before the edit is
    kept (a report also for its number), and no text a unit wrote may say
    near-certainty words under a modest number. A flag gives the unit its
    one more attempt, told what the check found; a second flag undoes it.
    (The new report here reads the OTHER way, which no step answers: one
    that reads at another step of its own direction is kept and its number
    moved, D-195.)"""
    real = R.recheck_item

    def run(action, check, finding, always):
        st, calls, _asked = _gated(plain_run, tmp_path, lambda n: None)
        units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
            _finding(1, "major", action)]))
        seen = []

        def flag(st_, g, k):
            if g == check and (always or not seen):
                seen.append(k)
                return (["- it reads too sure"], [finding], False)
            return real(st_, g, k)
        st.recheck = flag
        ok = R.execute_unit(st, units[0])
        told = [u for _k, u in calls if "an earlier attempt at this edit was made and undone" in u]
        assert told and all("it reads too sure" in u for u in told), action.type
        return ok, units[0][0]
    st0 = _state(plain_run, tmp_path)
    gate = next(iter(st0.d.gate_texts))
    cases = [(ReviewAction(type="regen_credence", items=["A0"]), "credence", {"note": "n"}),
             (ReviewAction(type="regen_gate_text", items=[gate[0], gate[2]]), "gate_text",
              {"note": "n"}),
             (ReviewAction(type="regen_observation", items=["A0"]), "evidence",
              {"kind": "magnitude", "graded_factor": 0.5, "gold_factor": 6.9, "note": "n"})]
    for action, check, finding in cases:
        ok, p = run(action, check, finding, always=False)
        assert ok, (action.type, p.reason)
        ok, p = run(action, check, finding, always=True)
        assert ok is False and p.status == "carry_over", action.type
    # the necessity screen: zero calls, on what the unit wrote
    from nl_wrapper.review import commit as C_
    hits = iter([[], [{"item": "relation", "source": "A0", "target": "A1",
                       "note": "if_true (weak) says 'must'"}], [], []])
    monkeypatch.setattr(C_.qc_checks, "necessity_screen", lambda *a, **k: next(hits))
    st, calls, _asked = _gated(plain_run, tmp_path, lambda n: None)
    units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        _finding(1, "major", ReviewAction(type="regen_relation", items=["A0", "A1"]))]))
    assert R.execute_unit(st, units[0]) is True
    assert any("near-certainty words where its strength is modest: if_true (weak) says 'must'"
               in u for _k, u in calls)


@needs_pf
def test_a_reworded_claims_report_that_misses_its_number_is_written_anew(plain_run, tmp_path):
    """D-189 (the user's point 3; connected-1080 n16, twice): a claim
    rewrite keeps its report's source and may add no evidence, so the
    report can be left reading well off its number. It is then written anew
    once, as after `replace_fact`, inside the same attempt; only a miss
    that survives that fails the unit."""
    from nl_wrapper.review.claims import REWORDED_REPORT
    real = R.recheck_item
    miss = {"kind": "magnitude", "graded_factor": 2.0, "gold_factor": 6.9, "note": "too weak"}

    def run(fixed_by_new_report):
        st, calls, _asked = _gated(plain_run, tmp_path, lambda n: None)
        units, _ = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
            _finding(1, "major", ReviewAction(type="rewrite_claim", items=["A0"]))]))

        def check(st_, g, k):
            anew = any(REWORDED_REPORT in u for _kind, u in calls)
            if g == "evidence" and k == "A0" and not (anew and fixed_by_new_report):
                return (["- it reads too weak"], [miss], False)
            return real(st_, g, k)
        st.recheck = check
        ok = R.execute_unit(st, units[0])
        return ok, st, units[0][0], [u for _kind, u in calls if REWORDED_REPORT in u]
    ok, st, p, anew = run(fixed_by_new_report=True)
    assert ok and anew and "it reads too weak" in anew[0]
    assert st.gate_checks[0]["attempt"] == 1          # no second attempt was needed
    ok, st, p, anew = run(fixed_by_new_report=False)
    assert ok is False and "reads at 2.0x, not its number 6.9x" in p.reason


@needs_pf
@pytest.mark.parametrize("verdict, labels, told", [
    ("fixed", {"fixed", "persisting"}, "edited, and judged fixed"),
    ("down", {"committed", "persisting"}, "edited; not judged since")])
def test_a_rounds_edits_are_labelled_by_their_verdicts(plain_run, tmp_path, verdict, labels,
                                                      told, monkeypatch):
    """D-182, D-184, D-185: an edit's label is the edit gate's verdict as
    the round's ledger holds it: fixed, persisting, or committed when no
    judge answered. The round makes no re-check call of its own. The
    round's report, its files and the next round's reviewer read the same
    label; never one reading's silence. A resume makes no call. (Both
    rounds run: the stop of D-216 is set aside.)"""
    from nl_wrapper.client import LLMClient
    _patch(monkeypatch, "settled", lambda res, ledger: False)
    doc = (plain_run / DOCUMENT_FILE).read_text()
    base, calls = oracle_mock(json.loads(doc)), []

    def mock(kind, schema, system, user):
        calls.append((kind, user))
        judged = kind == "review_confirm" and (R.GATE_NOTE in user
                                               or "raised on an earlier text" in user)
        if judged and verdict == "down":
            raise RuntimeError("timed out")
        return base(kind=kind, schema=schema, system=system, user=user)
    out, lines = tmp_path / "rv", []
    res = R.review_folder(plain_run, LLMClient(mock=mock), out=out, log=lines.append, rounds=2)
    rv = res["review"]
    r1 = [*rv["earlier_rounds"], rv][0]
    rows = [r for r in r1["report"]["step1"] if r["status"] == "committed"]
    assert rows and {r["outcome"] for r in rows} <= labels
    assert any(r["outcome"] == sorted(labels)[0] for r in rows)
    log = "\n".join(str(x) for x in lines)
    edits = [n for n, (k, _u) in enumerate(calls) if k == "review"]
    if verdict == "fixed":
        # every kept edit has its gate verdict, and the ledger reads it
        # (a verdict with "of" is a side question of an edit: a feared
        # problem, D-187, or a reworded claim's report, D-205)
        assert ({g["finding"] for g in r1["gate_checks"] if not g.get("of")}
                == {r["id"] for r in rows})
        assert any(j["by"].startswith("the judges of round 1's edit")
                   for r in rv["ledger"]["records"] for j in r["judgments"])
        assert rv["ledger"]["counts"]["not_rechecked"] == 0
    # D-185: the round makes no re-check of its own; only the shipped case
    # is re-checked, after the last round
    assert "own edits" not in log
    assert not [u for k, u in calls[:edits[1]] if "raised on an earlier text" in u]
    # one editing reading a round; a cold review (two readings) beside round
    # 1's and after each round's edits
    assert sum(k in ("review", R.COLD_KIND, R.COLD_KIND_LAST)
               for k, _u in calls) == 2 + 3 * R.COLD_READINGS
    saved = json.loads((out / "round-1" / "review.json").read_text())
    assert [r["outcome"] for r in saved["report"]["step1"]] == \
        [r["outcome"] for r in r1["report"]["step1"]]
    earlier = calls[edits[1]][1].split("EARLIER ROUNDS")[1].split("AUTOMATED FINDINGS")[0]
    words = {"fixed": "edited, and judged fixed", "persisting": "edited, but the problem persists",
             "committed": "edited; not judged since"}
    assert told in earlier
    for r in rows:
        assert re.search(rf"— {r['action']}: {re.escape(words[r['outcome']])}$", earlier,
                         flags=re.M), r
    n = len(calls)
    again = R.review_folder(plain_run, LLMClient(mock=mock), out=out, log=lambda *_: None,
                            rounds=2, resume=True)
    assert len(calls) == n
    assert [*again["review"]["earlier_rounds"], again["review"]][0]["report"] == r1["report"]


@needs_pf
def test_the_shipped_case_alone_gets_the_wide_re_check(plain_run, tmp_path):
    """D-182: once the round is chosen, every finding of its ledger that an
    edit left unjudged goes to the confirmers on the shipped case, told its
    text changed; a reading's finding whose judges gave no verdict gets one
    more try, with no such note; a check's own failed call, and anything
    already settled, is not asked. Saved for the round it was made for."""
    from nl_wrapper.schemas import ConfirmVerdict
    st = _state(plain_run, tmp_path)
    asked = []

    def mock(kind, schema, system, user):
        asked.append(user)
        return ConfirmVerdict(real=False, reason="gone")
    st.d.client = st.client.__class__(mock=mock)

    def rec(status, items, judgments, finding=True):
        f = {"severity": "major", "category": "prose", "items": items, "quote": "",
             "why_it_misleads": f"{status} {items[0]} misleads"}
        return {"status": status, "items": [{"id": i, "type": "claim"} for i in items],
                "judgments": judgments, **({"finding": f} if finding else {})}
    reading = {"kind": "reading", "says": True, "on_shipped_text": True}
    ledger = {"shipped_round": 2, "records": [
        rec("not_rechecked", ["A0"], [{**reading, "on_shipped_text": False}]),
        rec("not_judged", ["A1"], [reading, {"kind": "confirmation", "says": None,
                                             "on_shipped_text": True}]),
        rec("not_judged", ["A2"], [{"kind": "check", "says": None, "on_shipped_text": True}],
            finding=False),
        rec("unresolved", ["K"], [reading]), rec("fixed", ["H"], [reading])]}
    (tmp_path / "p").mkdir()
    progress, lines = R.Progress(tmp_path / "p", "key"), []
    got = R.recheck_shipped(st.d, st.doc, ledger, progress, lines.append)
    assert [x["finding"]["items"] for x in got] == [["A0"], ["A1"]]
    assert all(x["conf"]["real"] is False for x in got)
    assert len(asked) == 4                                    # two judgments each
    edited = [u for u in asked if "raised on an earlier text of the case" in u]
    assert len(edited) == 2 and all("not_rechecked A0 misleads" in u for u in edited)
    # the judges are shown every text of the item, its starting-credence
    # text too, not the claim's wording alone
    assert all("\n- claim A0: " in u and "\n- starting credence of A0: " in u for u in edited)
    assert any("round 2's case, the one that ships: 2 finding(s)" in str(x) for x in lines)
    # saved: asked once for this round, again for another
    assert R.recheck_shipped(st.d, st.doc, ledger, progress, lines.append) == got
    assert len(asked) == 4
    R.recheck_shipped(st.d, st.doc, {**ledger, "shipped_round": 1}, progress, lines.append)
    assert len(asked) == 8


@needs_pf
def test_a_review_resumes_when_only_the_pipelines_notes_changed(plain_run, tmp_path):
    """connected-1080 (2026-11-10): a resume re-judged a residual and its
    note in the document changed, so the review refused its saved rounds.
    The progress key reads the case without the pipeline's notes."""
    import shutil
    folder = tmp_path / "run"
    shutil.copytree(plain_run, folder)
    doc = (folder / DOCUMENT_FILE).read_text()
    client, calls = _rounds_client(doc, final_finding=False)
    out = tmp_path / "rv"
    R.review_folder(folder, client, out=out, log=lambda *_: None, rounds=1)
    j = json.loads(doc)
    j["variables"][0].setdefault("metadata", {})["unresolved"] = ["a re-judged note"]
    (folder / DOCUMENT_FILE).write_text(json.dumps(j, indent=2))
    lines, n = [], len(calls)
    R.review_folder(folder, client, out=out, log=lines.append, rounds=1, resume=True)
    assert any("reused from saved progress" in str(x) for x in lines), lines[-5:]
    assert not [c for c in calls[n:] if c[0].startswith("review")], calls[n:]


@needs_pf
def test_a_round_that_leaves_no_open_critical_or_major_ends_the_review(plain_run, tmp_path,
                                                                       monkeypatch):
    """D-216 (the user, 2026-11-13): "stopping review rounds when a round
    ends with 0 major or critical findings is good enough." The count is
    the round's ledger (unresolved or not re-checked; disputed ones and
    minors do not keep it going). A round whose cold read failed knows
    none of its own findings and never ends the review (the next test: the
    same case, the same mock, runs to its cap)."""
    from nl_wrapper.client import LLMClient
    doc = (plain_run / DOCUMENT_FILE).read_text()

    def run(name, rounds):
        lines = []
        res = R.review_folder(plain_run, LLMClient(mock=oracle_mock(json.loads(doc))),
                              out=tmp_path / name, log=lines.append, rounds=rounds)
        return res, res["review"], lines
    # the oracle's edits mend what its review finds: round 1 leaves nothing open
    res, rv, lines = run("stop", 3)
    assert [r["round"] for r in rv["rounds"]] == [1] and rv["shipped_round"] == 1
    assert (rv["rounds"][0]["open"]["critical"], rv["rounds"][0]["open"]["major"]) == (0, 0)
    assert rv["stopped"] == "round 1 left no open critical or major finding"
    assert any("stopped after round 1" in ln for ln in lines)
    assert not rv["later_rounds"] and res["qc_report"]["review"]["rounds"] == 1
    # the cap's own round is the cap's
    assert run("cap", 1)[1]["stopped"] == "the round cap (1)"
    # one open major keeps it going; disputed ones and minors alone do not
    # (open: critical, major, disputed critical or major, no impact, minor)
    _patch(monkeypatch, "open_counts", lambda ledger: (0, 0, 2, 0, 5))
    assert len(run("disputed", 2)[1]["rounds"]) == 1
    _patch(monkeypatch, "open_counts", lambda ledger: (0, 1, 0, 0, 0))
    res, rv, _ = run("major", 3)
    assert [r["round"] for r in rv["rounds"]] == [1, 2, 3]
    assert rv["stopped"] == "the round cap (3)"


@needs_pf
def test_a_failed_cold_read_after_the_edits_is_unknown_never_clean(plain_run, tmp_path):
    """The cold read after a round's edits gives no answer twice: the round
    records it as failed (no crash), never as a clean case, and the next
    round makes its own cold read instead of reusing the failed one."""
    from nl_wrapper.client import LLMClient
    doc = (plain_run / DOCUMENT_FILE).read_text()
    base, calls = oracle_mock(json.loads(doc)), []

    def mock(kind, schema, system, user):
        if kind in (R.COLD_KIND, R.COLD_KIND_LAST) and schema.__name__ == "ColdReviewResult":
            calls.append(kind)
            if len(calls) > R.COLD_READINGS:    # every read after round 1's first
                raise RuntimeError("timed out")
        return base(kind=kind, schema=schema, system=system, user=user)
    res = R.review_folder(plain_run, LLMClient(mock=mock), out=tmp_path / "rv",
                          log=lambda *_: None, rounds=2)
    rv = res["review"]
    assert [r["cold_verdict"] for r in rv["rounds"]] == ["failed", "failed"]
    assert rv["stopped"] == "the round cap (2)"     # never "no critical or major"
    # round 2 read the case afresh beside its editing review (it failed too)
    assert rv["step1"]["hybrid"]["cold_reused"] is False
    # each read after the edits tried twice, every try two readings
    assert len(calls) == R.COLD_READINGS * (1 + 2 + 1 + 2)


@needs_pf
def test_a_finding_the_cold_review_rated_higher_is_confirmed_and_edited(plain_run, tmp_path):
    """Junction 9 n7 (2026-11-02): major in every cold review, minor in
    every editing review, so never edited. The cold severity and the
    merge's edit go to the confirmation, which decides; a dispute it does
    not confirm gives the editing review its edit back."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import (
        ColdReviewFinding,
        ColdReviewResult,
        ConfirmVerdict,
        MergeLink,
        MergeResult,
    )
    doc = (plain_run / DOCUMENT_FILE).read_text()
    base = oracle_mock(json.loads(doc))
    cold = ColdReviewResult(verdict="not_ready", findings=[
        ColdReviewFinding(id="C1", severity="major", category="prose", items=["K"],
                          why_it_misleads="reads as a verdict"),
        ColdReviewFinding(id="C2", severity="critical", category="prose", items=["K"],
                          why_it_misleads="the same, rated critical")])
    fix = ReviewAction(type="regen_credence", items=["K"], rationale="at major")

    def mock(kind, schema, system, user, real_after=True):
        if kind in (R.COLD_KIND, R.COLD_KIND_LAST) and schema is ColdReviewResult:
            return cold
        if kind == "review_merge":
            minor = re.search(r"^- (F\d+) \(minor, prose\)",
                              user.split("EDITING REVIEW'S FINDINGS:")[1], flags=re.M).group(1)
            flip = re.search(r"^- (F\d+) \(critical, sign\)",
                             user.split("EDITING REVIEW'S FINDINGS:")[1], flags=re.M).group(1)
            return MergeResult(duplicates=[
                MergeLink(cold_id="C1", same_as=minor, action=fix),
                MergeLink(cold_id="C2", same_as=flip)])      # not more severe: no dispute
        if kind == "review_confirm" and "reads as a verdict" not in user and \
                "(minor, prose)" not in user and "regen_credence" in user:
            return ConfirmVerdict(real=True, severity="major")
        return base(kind=kind, schema=schema, system=system, user=user)
    res = R.review_folder(plain_run, LLMClient(mock=mock), out=tmp_path / "h",
                          report_only=True, log=lambda *_: None)
    r1 = res["review"]["step1"]
    disputes = r1["hybrid"]["severity_disputes"]
    (fid, dsp), = disputes.items()
    assert dsp["editing"] == "minor" and dsp["cold"] == "major"
    assert dsp["outcome"] == "confirmed major"
    f = next(x for x in r1["findings"] if x["id"] == fid)
    assert f["severity"] == "major" and f["action"]["type"] == "regen_credence"
    assert r1["hybrid"]["confirmation"][fid]["real"]
    # a dispute not confirmed gives the editing review its edit back
    f = ReviewFinding(id="F1", severity="minor", action=ReviewAction(type="record"))
    result = ReviewResult(verdict="not_ready", findings=[f])
    rec = {"severity_disputes": {"F1": {"cold": "major", "editing": "minor",
                                        "action_before": f.action.model_dump(),
                                        "fallback_before": ReviewAction().model_dump()}}}
    f.severity, f.action = "major", ReviewAction(type="regen_credence", items=["K"])
    rec["confirmation"] = {"F1": {"real": True, "severity": "minor"}}
    R.hybrid.settle_disputes(result, rec)
    assert f.action.type == "record" and f.severity == "major"
    assert rec["severity_disputes"]["F1"]["outcome"] == "confirmed only minor"
    f.action = ReviewAction(type="regen_credence", items=["K"])
    rec["confirmation"] = {"F1": {"real": False, "severity": None}}
    R.hybrid.settle_disputes(result, rec)
    assert f.action.type == "record" and f.severity == "minor"


def _lone_gate(st):
    g = next((k[0] for k in st.d.gate_keys if R.gate_cluster(st.d, k[0]) == {k[0]}), None)
    if g is None:
        pytest.skip("no gate alone in its cluster in this graph")
    return g


def _replacing(st, monkeypatch, *, acts_alone=False, informs=(), flagged=None):
    """Mocks for a replace_fact unit: the claim-edit check finds new
    content, the isolation check finds the new claim informing `informs`,
    the gate-alone judge answers `acts_alone`, and the
    re-checks pass except `flagged` (a check name)."""
    from nl_wrapper.schemas import ClaimEditCheck, GateAloneJudgment
    seen, asked = [], []
    real_rean, real = st.d.reannotate, st.d.client._mock

    def spy(nid, feedback, *a, **kw):
        seen.append(feedback)
        return real_rean(nid, feedback, *a, **kw)

    def mock(kind, schema, system, user):
        if kind == "review_claim_edit":
            return ClaimEditCheck(kind="additive", new_content="a seniority list")
        if kind == "qc_isolation":
            return _informing(informs)
        if kind == "review_gate_alone":
            asked.append(user)
            return GateAloneJudgment(acts_alone=acts_alone, words="the posting rule",
                                     reason="the same subject")
        return real(kind=kind, schema=schema, system=system, user=user)
    monkeypatch.setattr(st.d, "reannotate", spy)
    st.d.client._mock = mock
    rechecked = []

    def recheck(st_, name, key):
        rechecked.append(name)
        if name == flagged:
            return [f"- {name}: flagged"], [{"note": f"{name} flagged"}], False
        return [], [], False
    st.recheck = recheck
    return seen, asked, rechecked


@needs_pf
def test_replace_fact_is_for_a_lone_gate_and_is_judged_again_inside_the_edit(plain_run,
                                                                            tmp_path,
                                                                            monkeypatch):
    """Legal only on a gate claim alone in its cluster; the replaced gate is
    held to the gate checks and stage 1's gate-alone judge, with no plan
    anchor."""
    st = _state(plain_run, tmp_path)
    leaf = next(n for n in st.d.glossary if n != st.d.hyp_id
                and not any(k[0] == n for k in st.d.gate_keys))
    assert "gate claim only" in R.check_action(
        st, ReviewAction(type="replace_fact", items=[leaf]))
    crowded = next((k[0] for k in st.d.gate_keys
                    if R.gate_cluster(st.d, k[0]) != {k[0]}), None)
    if crowded:
        assert "alone in its cluster" in R.check_action(
            st, ReviewAction(type="replace_fact", items=[crowded]))
    g = _lone_gate(st)
    assert R.check_action(st, ReviewAction(type="replace_fact", items=[g])) is None
    # carried out
    st = _row_state(plain_run, tmp_path, "judged")
    g = _lone_gate(st)
    st.d.planned = {**(st.d.planned or {}), g: "the material planned for the gate"}
    seen, asked, rechecked = _replacing(st, monkeypatch)
    units, _ = _run(st, _finding(1, "major", ReviewAction(type="replace_fact", items=[g])))
    assert R.execute_unit(st, units[0]), units[0][0].reason
    assert "still changes how its link's cause acts on the outcome" in seen[0]
    assert "the material planned for the gate" not in seen[0]      # no plan anchor
    chk = st.edits[-1]["claim_checks"][g]
    assert chk["kind"] == "replacing" and chk["new_content"] == "a seniority list"
    assert {"gate_family", "gate_text"} <= set(rechecked)
    assert asked and "While G holds, the link is" in asked[0]
    assert st.d.glossary[g] in asked[0]          # stage 1's judge (qc.check_gate_alone)



@needs_pf
def test_a_replaced_gate_gets_a_new_report_and_one_repair_of_it(plain_run, tmp_path,
                                                                monkeypatch):
    """G4 (both models): n4's report kept the old fact's evidence after a
    replace_fact, since a fitted report never brings in a new source. It is
    now written anew for the new fact (D-126); a report the check still flags
    gets one rewrite with the check's lines, then the unit fails."""
    def check(flag_twice):
        with pytest.MonkeyPatch.context() as mp:
            st = _row_state(plain_run, tmp_path, f"report-{flag_twice}")
            g = _lone_gate(st)
            if g not in st.d.evidence_texts:
                pytest.skip("the lone gate has no report")
            _replacing(st, mp)
            writes, n = [], {"evidence": 0}
            real = st.d.client._mock

            def mock(kind, schema, system, user):
                if kind == "evidence":
                    writes.append(user)
                return real(kind=kind, schema=schema, system=system, user=user)
            st.d.client._mock = mock

            def recheck(st_, name, key):
                if name == "evidence":
                    n["evidence"] += 1
                    if n["evidence"] <= (2 if flag_twice else 1):
                        return ["- the report reads too weak"], [{"note": "too weak"}], False
                return [], [], False
            st.recheck = recheck
            units, _ = _run(st, _finding(1, "major", ReviewAction(type="replace_fact",
                                                                  items=[g])))
            ok = R.execute_unit(st, units[0])
            fresh = [u for u in writes if "NEW fact" in u]
            assert len(fresh) == 2 and "reads too weak" in fresh[1], len(fresh)
            assert n["evidence"] == 2
            assert ok is not flag_twice, units[0][0].reason
            if flag_twice:
                assert "fails the evidence check" in units[0][0].reason
    failed = _failing_rows([(f"flag_twice={f}", f) for f in (False, True)], check)
    assert not failed, failed


@needs_pf
def test_a_replaced_or_rewritten_gate_claim_is_judged_again_as_a_gate(plain_run, tmp_path):
    """A replaced gate that fails any check is undone. A rewrite_claim on a
    gate claim (the rubric's fix for a gate tied to its outcome) gets the
    gate checks replace_fact gets: gate family, gate text, the gate-alone
    judge (2026-11-05)."""
    def check(case):
        how, why = case
        with pytest.MonkeyPatch.context() as monkeypatch:
            st = _row_state(plain_run, tmp_path, why)
            g = _lone_gate(st)
            gl0, rel0 = dict(st.d.glossary), dict(st.d.relations)
            _replacing(st, monkeypatch, **how)
            units, _ = _run(st, _finding(1, "major",
                                         ReviewAction(type="replace_fact", items=[g])))
            assert not R.execute_unit(st, units[0]) and why in units[0][0].reason
            assert st.d.glossary == gl0 and st.d.relations == rel0
    cases = [({"acts_alone": True}, "by itself"),
             ({"flagged": "gate_family"}, "gate_family check"),
             ({"informs": ["D"]}, "now informs D")]
    failed = _failing_rows([(str(how), (how, why)) for how, why in cases], check)
    from nl_wrapper.schemas import ClaimEditCheck, GateAloneJudgment

    def check_rewrite(flagged):
        st = _row_state(plain_run, tmp_path, f"flagged-{flagged}")
        g = next(iter(sorted(st.d.gate_keys)))[0]
        gl0 = dict(st.d.glossary)
        real = st.d.client._mock
        asked = []

        def mock(kind, schema, system, user):
            if kind == "review_claim_edit":
                return ClaimEditCheck(kind="substitutive")
            if kind == "review_gate_alone":
                asked.append(user)
                return GateAloneJudgment(acts_alone=False, words="", reason="gates only")
            return real(kind=kind, schema=schema, system=system, user=user)
        st.d.client._mock = mock
        rechecked = []

        def recheck(st_, name, key):
            rechecked.append(name)
            if name == flagged:
                return [f"- {name}: flagged"], [{"note": f"{name} flagged"}], False
            return [], [], False
        st.recheck = recheck
        units, _ = _run(st, _finding(1, "major", ReviewAction(type="rewrite_claim", items=[g])))
        ok = R.execute_unit(st, units[0])
        assert {"gate_family", "gate_text"} <= set(rechecked)
        if flagged:
            assert not ok and "fails the gate_text check" in units[0][0].reason
            assert st.d.glossary == gl0
        else:
            assert ok, units[0][0].reason
            assert asked                                              # the gate-alone judge ran
    failed |= _failing_rows([(f"flagged={f}", f) for f in (None, "gate_text")],
                            check_rewrite)
    assert not failed, failed


@needs_pf
def test_a_cross_branch_finding_is_edited_only_by_a_quoted_claim_edit(plain_run, tmp_path):
    st = _state(plain_run, tmp_path)
    a, b = "K", next(n for n in st.d.glossary if n not in ("K", st.d.hyp_id))
    st.record_only_pairs = [(a, b)]
    k = next(iter(st.d.relations))

    def f(i, action, quote="the shared embankment"):
        return ReviewFinding(id=f"F{i}", severity="major", category="hidden_link",
                             items=[a, b], quote=quote, action=action)
    _units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[
        f(1, ReviewAction(type="rewrite_claim", items=[a])),
        f(2, ReviewAction(type="rewrite_claim", items=[b]), quote=""),
        f(3, ReviewAction(type="regen_relation", items=list(k)))]))
    by = {p.finding.id: p for p in planned}
    assert by["F1"].status == "pending"
    assert by["F2"].status == "record" and "quoted words" in by["F2"].reason
    assert by["F3"].status == "record" and "compares whole branches" in by["F3"].reason


def test_minor_findings_are_counted_apart():
    """Minor findings are never in one total with the critical and major
    ones (user, 2026-11-04): counts, the summary, the rounds table."""
    fs = [{"id": "F1", "severity": "major", "category": "sign", "items": ["n1"],
           "why_it_misleads": "a"},
          {"id": "F2", "severity": "minor", "category": "prose", "items": ["n2"],
           "why_it_misleads": "b"},
          {"id": "F3", "severity": "Critical", "category": "sign", "items": ["n3"],
           "why_it_misleads": "c"}]
    assert R.severity_counts(fs) == {"critical_major": 2, "minor": 1}
    assert R.counts_text(fs) == "2 critical/major and 1 minor finding(s)"
    s = R.review_summary({"cold_review": {"findings": fs}}, {"step1": []})
    assert s["counts"]["cold_review"] == {"critical_major": 2, "minor": 1}
    md = R.render_summary_md(s)
    major_block, minor_block = md.split("Minor (1):")
    assert "**F1**" in major_block and "**F3**" in major_block
    assert "**F2**" in minor_block and "**F2**" not in major_block
    row = {"round": 1, "findings": 2, "minor_findings": 1, "confirmed": 2, "committed": 1,
           "cold_verdict": "repairable", "open_critical_major": 1, "open_minor": 3,
           "issues": 4, "total_shift_bits": 0.5, "calls": 9, "cost": 1.0}
    head, _, line = R.rounds_table_md([row])
    assert "| minor findings |" in head and "| minor left |" in head
    assert line.startswith("| 1 | 2 | 1 | 2 | 1 | repairable | 1 | 3 | 4 |")


# ── gates with sub-graphs of their own, and nested gates ────────────────────

NESTED = Path(__file__).resolve().parent.parent / "examples" / "nested-gates-20.causal-graph.json"


@needs_pf
def test_a_graph_with_nested_gate_subgraphs_is_reviewed(tmp_path):
    """pf grows gate components and gates their edges ("0.0" inside "0",
    "0.0.0" inside "0.0", …). The whole review runs on such a graph, every
    gate at every depth is in the gate table, and the issues file treats a
    gate's sub-graph as a strand of its own."""
    from nl_wrapper import review_issues as RI
    doc = NESTED.read_text()
    tags = {v["id"]: str((v.get("metadata") or {}).get("cluster"))
            for v in json.loads(doc)["variables"]}
    assert max(t.count(".") for t in tags.values()) >= 2          # nested two deep at least
    run = tmp_path / "run"
    run.mkdir()
    _finished_run(doc, run)
    res = R.review_folder(run, _client(doc), out=tmp_path / "review", log=lambda *_: None)
    rv = res["review"]
    assert rv["step1"]["findings"] and rv["step1"]["hybrid"]["cold"] is not None
    assert res["document"] != res["pre_review_document"]
    assert (tmp_path / "review" / "final-issues.json").exists()
    # gates sit in the outcome's cpd: (gate, the parent it modulates, outcome)
    keys = [(gt["source"], gt["modulates"], c["variable"])
            for c in json.loads(doc)["cpds"] for gt in (c["cpd"].get("gates") or [])]
    assert any(tags[s].count(".") >= 1 for _g, s, _t in keys), \
        "a gate on a link inside a gate's own sub-graph"
    out = json.loads(res["document"])
    gated = {(gt["source"], gt["modulates"], c["variable"])
             for c in out["cpds"] for gt in (c["cpd"].get("gates") or [])}
    assert gated == set(keys)                                     # every gate kept
    texts = {(e["source"], e["target"]) for e in out["edges"]
             if (e.get("metadata") or {}).get("decorations")}
    assert texts                                                  # link texts written
    reader = RI.Reader(res["document"])
    inner = next(n for n, t in tags.items() if t.count(".") >= 2)
    host = next(n for n, t in tags.items() if t == tags[inner].split(".")[0])
    assert reader.across_branches([inner, host])                  # its own strand
    assert res["review"].get("final_issues") is not None
    # every issue the file lists carries an impact: none is ungraded (D-143)
    assert all(x["impact"] for x in res["review"]["final_issues"]["issues"])


@needs_pf
def test_add_edge_works_inside_a_gate_side_branch_and_never_across_it(tmp_path):
    """D-157 (user, 2026-11-10): a gate with a sub-graph takes add_edge like
    any claim, within its own side branch (the gate claim included); a link
    between the side branch and the rest of the case stays illegal."""
    run = tmp_path / "run"
    run.mkdir()
    _finished_run(NESTED.read_text(), run)
    st = _state(run, tmp_path)
    d = st.d
    g = next(k[0] for k in sorted(d.gate_keys) if len(R.gate_cluster(d, k[0])) > 2)
    tag = next(n["cluster"] for n in d.graph["nodes"] if n["id"] == g)
    same = sorted(n["id"] for n in d.graph["nodes"] if n.get("cluster") == tag and n["id"] != g)
    legal = [it for x in same for it in ([x, g], [g, x])
             if R.check_proposal(st, ReviewAction(type="add_edge", items=it,
                                                  direction="promotes", to_band="weak")) is None]
    assert legal                                  # e.g. the gate on to a claim of its branch
    outside = next(n["id"] for n in d.graph["nodes"]
                   if n["id"] != d.hyp_id and n.get("cluster") != tag
                   and not str(n.get("cluster") or "").startswith(f"{tag}."))
    why = R.check_proposal(st, ReviewAction(type="add_edge", items=[outside, g],
                                          direction="promotes", to_band="weak"))
    assert why == "a link may be added only within one cluster"
    # a claim with no causes of its own takes no new link (D-158): staging it
    # failed inside probability-flow before legality said so
    tag_of = {n["id"]: n.get("cluster") for n in d.graph["nodes"]}
    src, root = next((m, r) for r in sorted(tag_of) for m in sorted(tag_of)
                     if r != d.hyp_id and m != r and tag_of[r] and tag_of[m] == tag_of[r]
                     and next(n for n in d.graph["nodes"] if n["id"] == r)["kind"] == "root"
                     and (m, r) not in d.emap and (r, m) not in d.emap)
    why = R.check_proposal(st, ReviewAction(type="add_edge", items=[src, root],
                                            direction="promotes", to_band="weak"))
    assert why == f"{root} has no causes of its own: it takes no new causal link"


@needs_pf
def test_a_link_at_the_hypothesis_is_for_a_critical_or_major_finding_of_a_main_branch(tmp_path):
    """D-210 (the user, 2026-11-12, task 1.15): `add_edge` may join the
    hypothesis and a claim of a main branch, with every other rule of a new
    link in place (no cycle, an outcome with causes of its own, not already
    linked). Never a claim inside a gate's side branch; never for a minor
    finding. An insinuation finding, recorded only until now, may take
    that one edit (its claim and the hypothesis), and no other."""
    run = tmp_path / "run"
    run.mkdir()
    _finished_run(NESTED.read_text(), run)
    st = _state(run, tmp_path)
    d, hyp = st.d, st.d.hyp_id
    tag = {n["id"]: str(n.get("cluster") or "") for n in d.graph["nodes"]}

    def why(x, y):
        return R.check_proposal(st, ReviewAction(type="add_edge", items=[x, y],
                                                 direction="promotes", to_band="weak"))
    main = sorted(n for n in tag if n != hyp and tag[n] and "." not in tag[n]
                  and (n, hyp) not in d.emap and (hyp, n) not in d.emap)
    side = sorted(n for n in tag if "." in tag[n])
    legal = [(x, y) for n in main for x, y in ((n, hyp), (hyp, n)) if why(x, y) is None]
    assert legal, [why(n, hyp) for n in main] + [why(hyp, n) for n in main]
    assert side and all(why(n, hyp) == why(hyp, n) == (
        "a link at the hypothesis joins it to a claim of a main branch, never one inside a "
        "gate's side branch") for n in side)
    x, y = legal[0]
    other = x if y == hyp else y

    def plan(severity, category, items):
        f = ReviewFinding(id="F1", severity=severity, category=category, items=[other],
                          why_it_misleads="w",
                          action=ReviewAction(type="add_edge", items=list(items),
                                              direction="promotes", to_band="weak"))
        _units, planned = R.prescreen(st, ReviewResult(verdict="not_ready", findings=[f]))
        return planned[0].status, planned[0].reason
    assert plan("major", "hidden_link", (x, y))[0] == "pending"
    status, reason = plan("minor", "hidden_link", (x, y))
    assert status == "record" and reason.endswith(
        "structure edits need a critical or major finding")
    # an insinuation finding: this edit and no other
    assert plan("major", "insinuation", (x, y))[0] == "pending"
    assert plan("minor", "insinuation", (x, y))[0] == "record"
    inner = next(((a, b) for a in main for b in main if a != b and tag[a] == tag[b]
                  and R.check_proposal(st, ReviewAction(
                      type="add_edge", items=[a, b], direction="promotes",
                      to_band="weak")) is None), None)
    if inner:
        status, reason = plan("major", "insinuation", inner)
        assert status == "record" and reason.endswith(
            "an insinuation finding takes a link at the hypothesis only")


# ── the vote rules (cleanup E15-E17: rulings Q14a, Q14b, Q34) ──────────────
def _vote_state(answers):
    """A review state whose client answers each judgment in turn."""
    from _support import scripted_client
    d = SimpleNamespace(try_=lambda label, fn, failed=None: fn(), workers=1)
    return SimpleNamespace(client=scripted_client(*answers), d=d, hybrid=None)


def test_the_votes_take_two_judgments_and_a_third_whenever_they_differ():
    """Permission was `qc.majority` (one clean judgment passed, one refusal
    needed two more); now two judgments always, a third on a split. The
    confirmation asks a third judgment on a severity split too and takes
    the middle of the three (D-207; a tie went to the harsher reading)."""
    from nl_wrapper import qc
    from nl_wrapper.review.state import Planned
    from nl_wrapper.schemas import ConfirmVerdict, PermissionVerdict

    def votes(*answers):
        return lambda i: answers[i]
    assert qc.balanced(votes(True, True), bool) == (True, [True, True])
    assert qc.balanced(votes(False, False), bool) == (False, [False, False])
    assert qc.balanced(votes(True, False, False), bool) == (False, [True, False, False])
    assert qc.balanced(votes(False, True, True), bool) == (True, [False, True, True])

    # permission: one refusing judgment no longer refuses an edit alone
    def verdict(ok):
        return PermissionVerdict(defect_real=ok, edit_fixes_it=True, creates_problem=False,
                                 sign_mismatch_clear=True, reason="" if ok else "no")
    f = ReviewFinding(id="F1", severity="major", category="mechanism", items=["A", "B"],
                      why_it_misleads="w")

    def ask(answers):
        p = Planned(finding=f, index=0, action=ReviewAction(type="regen_relation",
                                                           items=["A", "B"]))
        R.permission(_vote_state(answers), "system", [[p]])
        return p
    p = ask([verdict(False), verdict(True), verdict(True)])
    assert p.status == "pending" and len(p.permission) == 3
    p = ask([verdict(True), verdict(False), verdict(False)])
    assert p.status == "refused" and len(p.permission) == 3
    p = ask([verdict(True), verdict(True)])
    assert p.status == "pending" and len(p.permission) == 2
    # the graded vote: two alike settle it; two that differ get a third, and
    # the middle of the three is the answer
    assert qc.graded(votes(2, 2), int) == (2, [2, 2])
    assert qc.graded(votes(2, 3, 2), int) == (2, [2, 3, 2])
    assert qc.graded(votes(0, 2, 1), int) == (1, [0, 2, 1])
    assert qc.graded(votes(0, 1, 0), int) == (0, [0, 1, 0])

    # confirmation (D-207): a severity split asks a third judge too, and one
    # judge of three no longer makes a major or a critical
    def confirm(*verdicts):
        f = ReviewFinding(id="F1", severity="major", category="mechanism", items=["A"],
                          why_it_misleads="w",
                          action=ReviewAction(type="regen_relation", items=["A", "B"]))
        got = R.confirm_findings(_vote_state(list(verdicts)), "{}", [f], workers=1)["F1"]
        return got["real"], got["severity"], len(got["verdicts"]), f.severity, f.action.type
    yes, no = (lambda s: ConfirmVerdict(real=True, severity=s)), ConfirmVerdict(real=False)
    assert confirm(yes("major"), yes("major")) == (True, "major", 2, "major", "regen_relation")
    assert confirm(yes("major"), yes("critical"), yes("major"))[:4] == (True, "major", 3, "major")
    assert confirm(yes("major"), yes("critical"), yes("critical"))[:4] == (True, "critical", 3,
                                                                          "critical")
    assert confirm(yes("minor"), yes("major"), no)[:4] == (True, "minor", 3, "minor")
    assert confirm(yes("major"), no, yes("minor"))[:4] == (True, "minor", 3, "minor")
    assert confirm(yes("major"), no, no) == (False, None, 3, "major", "record")
    # a judgment that calls it real and names no severity keeps the finding's own
    assert confirm(yes(""), yes("major"))[:3] == (True, "major", 2)
    # a confirmation whose call fails is asked once more (D-179); failing
    # twice, it has no verdict and its finding is recorded
    for fails, real in ((1, True), (2, False)):
        st = _vote_state([ConfirmVerdict(real=True, severity="major")] * 2)
        left = [fails]

        def flaky(label, fn, failed=None, left=left):
            if left[0]:
                left[0] -= 1
                return failed
            return fn()
        st.d.try_ = flaky
        g = ReviewFinding(id="F1", severity="major", category="mechanism", items=["A"],
                          why_it_misleads="w",
                          action=ReviewAction(type="regen_relation", items=["A", "B"]))
        got = R.confirm_findings(st, "{}", [g], workers=1)["F1"]
        assert got["real"] is real and len(got["verdicts"]) == (2 if real else 0)


@needs_pf
def test_a_claim_rewrite_reads_the_graph_after_a_structure_edit(plain_run, tmp_path,
                                                               monkeypatch):
    """§H5: `Decoration.reannotate` wrote against the graph the run was
    annotated on, so a rewrite after a structure edit in the same round saw
    the old neighbourhood. It reads the current graph."""
    from nl_wrapper.stage2 import decoration
    st = _state(plain_run, tmp_path)
    seen = []
    monkeypatch.setattr(decoration.annotate, "reannotate",
                        lambda client, graph, *a, **kw: seen.append(graph))
    edited = {**st.d.graph, "edges": list(st.d.graph["edges"])}
    st.d.restore({**st.d.snapshot(), "graph": edited})
    st.d.reannotate("K", "feedback", {}, {})
    assert seen == [edited] and seen[0] is st.d.graph


def test_every_action_has_one_record_in_the_registry():
    """Cleanup E23: one record per action (kind, items, legality, touches,
    size, description, staging) instead of a switch per property."""
    from nl_wrapper.review.actions import ACTIONS
    from nl_wrapper.review.catalogue import (
        ALL_ACTIONS,
        NUMBER_ACTIONS,
        STRUCTURE_ACTIONS,
        STRUCTURE_EXECUTED,
    )
    assert tuple(ACTIONS) == ALL_ACTIONS
    staged = {n for n, a in ACTIONS.items() if a.stage is not None}
    assert staged == set(NUMBER_ACTIONS) | set(STRUCTURE_EXECUTED)
    assert {n for n, a in ACTIONS.items() if a.kind == "structure"} == set(STRUCTURE_ACTIONS)
    assert all(a.arity is None for n, a in ACTIONS.items() if n in STRUCTURE_ACTIONS)
    assert R.check_action(None, ReviewAction(type="sideways")) == "unknown action 'sideways'"
    assert "takes 2 item(s)" in R.check_action(None, ReviewAction(type="flip_sign", items=["a"]))


# ── settings overrides (covered by no other test file) ─────────────────────
def test_overrides_built_in_code_survive_quotes_and_backslashes(tmp_path):
    from nl_wrapper import settings as S
    weird = 'a "quoted" \\ path'
    assert S.parse_value(S.toml_value(weird)) == weird
    assert S.parse_value(S.toml_value([1, "x", True])) == [1, "x", True]
    assert S.parse_value(S.toml_value({"a": 1.5})) == {"a": 1.5}
    assert S.override("run.graph", weird) == f"run.graph={S.toml_value(weird)}"


# ── the movement budget (cleanup F4) ───────────────────────────────────────
@needs_pf
def test_no_sequence_of_model_edits_spends_more_than_the_budget_in_total(plain_run,
                                                                         tmp_path):
    """A property of the 1.5-bit budget (D-54): whatever model edits a round
    makes, in whatever order, no committed one leaves the hypothesis's
    full-reveal credence further than MODEL_MAX_TOTAL_BITS from where the
    review started; a unit that would is undone whole."""
    def check(seed):
        st = _row_state(plain_run, tmp_path, f"seed-{seed}")
        rng = random.Random(seed)
        links = [k for k in sorted(st.d.emap) if R.link_band(st.d.emap[k]) is not None]
        committed = 0
        for i in range(6):
            s, t = rng.choice(links)
            cur = R.link_band(st.d.emap[(s, t)])
            if rng.random() < 0.3:
                a = ReviewAction(type="flip_sign", items=[s, t])
            else:
                step = rng.choice([-2, -1, 1, 2])
                to = min(len(R.BAND_NAMES) - 1, max(0, cur + step))
                if to == cur:
                    continue
                a = ReviewAction(type="shift_weight", items=[s, t], to_band=R.BAND_NAMES[to])
            units, planned = _run(st, _finding(i, "critical", a))
            if not units:
                continue
            doc0, n0 = st.doc, len(st.edits)
            if R.execute_unit(st, units[0]):
                committed += 1
                bits = st.edits[-1]["impact"]["round_shift_bits"]
                assert bits <= R.MODEL_MAX_TOTAL_BITS + 1e-9
            else:
                assert st.doc == doc0 and len(st.edits) == n0     # nothing half-done
        assert committed                     # the property was put to the test
    failed = _failing_rows([(f"seed={s}", s) for s in range(4)], check)
    assert not failed, failed
    # the total counts the edits already committed
    st = _row_state(plain_run, tmp_path, "total")
    (s1, t1), (s2, t2) = [k for k in st.d.emap if R.link_band(st.d.emap[k]) is not None][:2]

    def shift(i, s, t):
        cur = R.link_band(st.d.emap[(s, t)])
        return _run(st, _finding(i, "major", ReviewAction(
            type="shift_weight", items=[s, t],
            to_band=R.BAND_NAMES[cur + 1 if cur < 6 else cur - 1])))[0][0]
    assert R.execute_unit(st, shift(1, s1, t1))
    assert st.edits[-1]["impact"]["round_shift_bits"] <= R.MODEL_MAX_TOTAL_BITS
    st.h_start = 0.001                   # as if earlier edits had moved it far
    u = shift(2, s2, t2)
    assert R.execute_unit(st, u) is False and "the review so far" in u[0].reason


@needs_pf
def test_a_failed_or_refused_edit_hands_its_finding_to_every_fallback_in_turn(plain_run,
                                                                           tmp_path):
    """User, 2026-11-09 (G4: n4's replace_fact failed and its gate-text
    fallback was never tried): a unit that fails, or that permission
    refuses, hands its finding to the next candidate the reviewer gave, and
    that alternative carries the ones after it; an internal error does not."""
    st = _state(plain_run, tmp_path)
    k = next(iter(st.d.relations))
    leaf = k[0]
    fb = ReviewAction(type="regen_credence", items=[leaf])
    f = _finding(1, "major", ReviewAction(type="regen_relation", items=list(k)), fallback=fb)
    _units, planned = _run(st, f)
    assert [a.type for a, _fb in planned[0].alts] == ["regen_credence"]
    for status, reason, handed in (
            ("carry_over", "unit failed: UnitFailed: the mechanism check failed", True),
            ("refused", "permission refused (the edit does not fix it): x", True),
            ("carry_over", "internal error: KeyError: 'x'", False)):
        p = replace(planned[0], status=status, reason=reason, alts=list(planned[0].alts))
        alts = R.alternative_units(st, [p])
        assert [u[0].action.type for u in alts] == (["regen_credence"] if handed else []), reason
        if handed:
            assert alts[0][0].alts == [] and p.alts == []    # handed on once
            assert alts[0][0].reason.startswith("after regen_relation ")


@needs_pf
def test_a_refusal_with_an_amendment_asks_the_amended_edit_once_more(plain_run, tmp_path):
    """User, 2026-11-09 (G4 5.5: refusals that named what would make the
    edit acceptable — the 'shut and bolted once' wording, over-strong
    example sources): the edit is asked once more with the amendment in its
    rationale (D-127), and a second refusal stands."""
    from nl_wrapper.schemas import PermissionVerdict

    def check(grant_second):
        st = _row_state(plain_run, tmp_path, f"amend-{grant_second}")
        k = next(iter(st.d.relations))
        units, planned = _run(st, _finding(1, "major", ReviewAction(
            type="regen_relation", items=list(k), rationale="Say the door was bolted once.")))
        asked = []

        def mock(kind, schema, system, user):
            assert kind == "review_permission"
            asked.append(user)
            ok = grant_second and "Keep the door's state out of it." in user
            return PermissionVerdict(defect_real=ok, edit_fixes_it=True,
                                     creates_problem=False, sign_mismatch_clear=True,
                                     amendment="" if ok else "Keep the door's state out of it.")
        st.d.client._mock = mock
        left = R.permission(st, "sys", units)
        p = planned[0]
        assert len(asked) == 4                       # two judgments, then two again
        # the amendment replaces the rationale: the judges never read both
        assert p.amended and p.action.rationale == "Keep the door's state out of it."
        assert all("bolted once" not in u for u in asked[2:])
        assert (left == [[p]] and p.status == "pending") if grant_second else \
            (left == [[]] and p.status == "refused")
    failed = _failing_rows([(f"grant_second={g}", g) for g in (True, False)], check)
    assert not failed, failed


@needs_pf
def test_an_edit_a_judge_doubts_is_made_and_judged_on_what_it_wrote(plain_run, tmp_path):
    """D-187 (user, 2026-11-10): the permission check no longer refuses an
    edit it expects not to work or to create a problem. The edit is made
    with the judge's suggested change as its rationale and the warning in
    its writer's note, and the edit gate puts the feared problem to the
    confirmers as a finding. Not there: the edit is kept. There and
    critical or major, or made for a minor finding: the edit is made once
    more and then undone. A critical or major finding traded for a MINOR
    problem: the edit is kept and the problem recorded (user, 2026-11-10)."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import ConfirmVerdict, PermissionVerdict
    doubt = PermissionVerdict(
        defect_real=True, edit_fixes_it=False, creates_problem=True, sign_mismatch_clear=True,
        reason="the new account would name the harbour board, which n9 already blames",
        amendment="Keep the harbour board out of it.")

    def run(created, finding="major"):
        st = _row_state(plain_run, tmp_path, f"doubt-{created}-{finding}")
        base, calls = oracle_mock(json.loads(st.doc)), []

        def mock(kind, schema, system, user):
            calls.append((kind, user))
            if kind == "review_permission":
                return doubt
            if kind == "review_confirm" and R.GATE_FEARED_NOTE in user and created:
                return ConfirmVerdict(real=True, severity=created, reason="it names the board")
            return base(kind=kind, schema=schema, system=system, user=user)
        st.d.client = LLMClient(mock=mock)
        k = next(iter(st.d.relations))
        units, planned = _run(st, _finding(1, finding, ReviewAction(
            type="regen_relation", items=list(k), rationale="Say the board ordered it.")))
        left = R.permission(st, "sys", units)
        p = planned[0]
        # granted on two judgments, never asked again; the suggested change
        # is the rationale, the warning the writer's
        assert left == [[p]] and p.status == "pending"
        assert sum(kind == "review_permission" for kind, _u in calls) == 2
        assert p.action.rationale == "Keep the harbour board out of it." and p.amended
        assert p.feared.startswith("the new account would name the harbour board")
        assert "a check of this change warned: it may not fix the problem; it may create " \
            "a new problem: the new account would name" in R.unit_feedback(p)
        ok = R.execute_unit(st, left[0])
        feared = [u for kind, u in calls if kind == "review_confirm" and R.GATE_FEARED_NOTE in u]
        assert feared and all("THE FINDING:\n- F1+ (other)" in u and
                              "the new account would name the harbour board" in u
                              for u in feared)
        return ok, p, st, feared
    ok, p, st, feared = run(created=None)
    assert ok and len(feared) == 2
    assert {g["finding"] for g in st.gate_checks} == {"F1", "F1+"}
    assert not any(g.get("kept") for g in st.gate_checks)
    for created, finding in (("major", "major"), ("critical", "critical"), ("minor", "minor")):
        ok, p, st, feared = run(created, finding)
        assert ok is False and len(feared) == 4, (created, finding)   # two attempts
        assert "the edit created a new problem: it names the board" in p.reason
        assert not st.gate_checks and not st.edits
    # a major traded for a minor: kept, the minor problem on record
    ok, p, st, feared = run("minor", "major")
    assert ok and len(feared) == 2 and st.edits
    made = next(g for g in st.gate_checks if g["finding"] == "F1+")
    assert made["kept"] and made["of"] == "F1" and made["conf"]["severity"] == "minor"
    res = {"next_document": R.document_text(st), "review": {
        "gate_checks": st.gate_checks,
        "step1": {"findings": [p.finding.model_dump()]}}}
    new = next(x for x in R.gate_verdicts(res) if x.get("made_for"))
    assert new["made_for"] == "F1" and new["stands"] is True
    assert new["finding"]["severity"] == "minor"
    assert new["finding"]["why_it_misleads"] == "it names the board"
    assert new["finding"]["items"] == list(p.finding.items)


def test_a_claim_edits_description_names_every_text_it_rewrites():
    """G4 5.5 R2 F3: both permission judges refused a definition rewrite
    because its other texts would stay stale, though the review rewrites
    them; the description they read now says so (D-128)."""
    for t in ("rewrite_claim", "replace_fact", "rewrite_definition"):
        said = R.describe_action(ReviewAction(type=t, items=["n16"]))
        for text in ("accounts of its links", "part texts", "starting-credence text",
                     "its report"):
            assert text in said, (t, text)
    assert "written anew for the new fact" in R.describe_action(
        ReviewAction(type="replace_fact", items=["n4"]))


@needs_pf
def test_a_rejected_finding_stays_rejected_until_a_text_it_reads_changes(plain_run, tmp_path):
    """User, 2026-11-09 (D-130, D-140): a finding the confirmation rejected
    is matched in later rounds on the claims it names, whatever its
    category, and not judged again while nothing it reads changed; a change
    to a related text (its claims, the links between them, a claim in their
    isolation held sets) reconfirms it, an unrelated one nearby does not;
    one later judged real is forgotten."""
    from nl_wrapper.schemas import ConfirmVerdict
    st = _state(plain_run, tmp_path)
    k = next(k for k in st.d.relations if st.d.iso_anc.get(k[1]))
    held = next(iter(set(st.d.iso_anc[k[1]]) - set(k)), None)
    calls, real = [], {"v": False}

    def mock(kind, schema, system, user):
        calls.append(kind)
        return ConfirmVerdict(real=real["v"], severity="major" if real["v"] else "")
    st.d.client._mock = mock

    def finding(cat):
        return ReviewFinding(id="F1", severity="major", category=cat,
                             items=[f"{k[0]}->{k[1]}"],
                             action=ReviewAction(type="regen_relation", items=list(k)))
    out = R.confirm_findings(st, st.doc, [finding("mechanism")], workers=1)
    assert out["F1"]["real"] is False and len(calls) == 2
    st.history.round = 2
    again = finding("non_parent_mechanism")             # a new category, same claims
    out = R.confirm_findings(st, st.doc, [again], workers=1)
    assert len(calls) == 2 and out["F1"]["carried_from"] == 1
    assert again.action.type == "record" and "rejected in round 1" in again.action.rationale
    # an unrelated text near the claims changes (another link into the
    # outcome, a far end's report: D-140, after connected-1080): still rejected
    other = next((j for j in st.d.relations if k[1] in j and j != k), None)
    if other:
        n = len(calls)
        st.d.relations[other] = st.d.relations[other] + " elsewhere"
        R.confirm_findings(st, st.doc, [finding("mechanism")], workers=1)
        assert len(calls) == n, "an unrelated link reconfirmed it"
    # a related text changes: judged again
    changes = [("link", lambda: st.d.relations.__setitem__(k, st.d.relations[k] + " x"))]
    if held:
        changes.append(("held claim", lambda: st.d.glossary.__setitem__(
            held, st.d.glossary[held] + " still")))
    for what, change in changes:
        n = len(calls)
        change()
        R.confirm_findings(st, st.doc, [finding("mechanism")], workers=1)
        assert len(calls) == n + 2, what
    # judged real (after a change): forgotten, so the next round judges it again
    real["v"] = True
    st.d.relations[k] += " y"
    R.confirm_findings(st, st.doc, [finding("mechanism")], workers=1)
    n = len(calls)
    R.confirm_findings(st, st.doc, [finding("mechanism")], workers=1)
    assert len(calls) == n + 2


def test_a_failed_unit_of_several_edits_runs_each_edit_on_its_own():
    """User, 2026-11-09 (D-134; G4 5.5 R1: a sound n13->n12 shift failed with
    the n13 rewrite merged into its unit): each edit of a failed unit of two
    or more runs again alone; a lone edit, a committed unit and an internal
    error are not split."""
    from nl_wrapper.review.state import Planned

    def unit(*statuses, reason="unit failed: UnitFailed: the rewrite of n13 brought in words",
             edits=()):
        edits = edits or [("major", "regen_credence")] * len(statuses)
        out = []
        for i, (s, (sev, t)) in enumerate(zip(statuses, edits)):
            f = _finding(i, sev, ReviewAction(type=t, items=[f"n{i}"]))
            out.append(Planned(finding=f, action=f.action, index=i, status=s, reason=reason))
        return out
    failed, lone = unit("carry_over", "carry_over"), unit("carry_over")
    done = unit("committed", "committed", reason="")
    bug = unit("carry_over", "carry_over", reason="internal error: KeyError: 'x'")
    out = R.split_failed([failed, lone, done, bug])
    assert out == [[failed[0]], [failed[1]]]
    assert all(p.status == "pending" and p.split_from.startswith("unit failed") for p in failed)
    assert lone[0].status == "carry_over" and bug[0].status == "carry_over"
    # the heaviest first: the gravest finding, then a claim edit before a
    # text edit before a number (a text is written once a round)
    mixed = unit("carry_over", "carry_over", "carry_over", "carry_over", edits=[
        ("major", "shift_weight"), ("major", "regen_relation"), ("major", "rewrite_claim"),
        ("critical", "regen_relation")])
    assert [u[0].index for u in R.split_failed([mixed])] == [3, 2, 1, 0]


@needs_pf
def test_a_minor_finding_may_shift_a_strength_one_step_and_no_further(plain_run, tmp_path):
    """D-224 (user, 2026-11-13: "Allow strengths one step off to take a
    shift edit ... The cause order thing stays 2 or more bands apart"): a
    minor finding's `shift_weight` or `shift_report` is admitted when it
    moves its strength exactly one scale step. Two steps is a major
    finding's edit; a flip or a swap needs one too. Before, the reviewer
    recorded such findings ("no number edit is allowed for a minor
    finding") and they shipped."""
    st = _state(plain_run, tmp_path)
    mid = [(k, R.link_band(e)) for k, e in st.d.emap.items()
           if R.link_band(e) is not None and 2 <= R.link_band(e) <= 4]
    (k1, c1), (k2, c2), (k3, _c3) = mid[:3]
    x = next(n for n in st.d.evidence_texts
             if 1 <= R.report_band(causal_graph_lr(st, n))[1] <= 5)
    rc = R.report_band(causal_graph_lr(st, x))[1]
    res = ReviewResult(verdict="not_ready", findings=[
        _finding(1, "minor", ReviewAction(type="shift_weight", items=list(k1),
                                          to_band=R.BAND_NAMES[c1 + 1])),
        _finding(2, "minor", ReviewAction(type="shift_report", items=[x],
                                          to_band=R.BAND_NAMES[rc - 1])),
        _finding(3, "minor", ReviewAction(type="shift_weight", items=list(k2),
                                          to_band=R.BAND_NAMES[c2 + 2])),
        _finding(4, "minor", ReviewAction(type="flip_sign", items=list(k3))),
    ])
    _units, planned = R.prescreen(st, res)
    by = {p.finding.id: p for p in planned}
    assert by["F1"].status == by["F2"].status == "pending"
    assert by["F3"].status == "record"
    assert "a minor finding's shift_weight moves one step only" in by["F3"].reason
    assert by["F4"].status == "record"
    assert "number edits need a critical or major finding" in by["F4"].reason
    assert R.MINOR_NUMBER == ("shift_weight", "shift_report")
    assert "a minor finding may take" in R.legality_text(R.legality(st.d))


@needs_pf
def test_a_minor_findings_shift_may_not_move_the_hypothesis_far(plain_run, tmp_path,
                                                                 monkeypatch):
    """D-226 (user, 2026-11-13: "Cap at 0.5 bits"): a unit whose number
    edits are all minor findings' shifts fails when it moves the
    hypothesis's full-reveal credence by more than MINOR_MAX_BITS, as a
    unit over the review's total does: nothing is committed, and the text
    is fitted to the number instead. The same shift for a major finding is
    held to the total alone. On the Triton run of 2026-11-13 a minor
    finding's one-step shift of a report (1/50 to 1/11) took a hypothesis
    from 0.695 to 0.586, out of the range it was built for."""
    assert R.MINOR_MAX_BITS == 0.5 < R.MODEL_MAX_TOTAL_BITS
    assert f"at most {R.MINOR_MAX_BITS} bits" in R.legality_text(R.legality(
        _state(plain_run, tmp_path).d))
    _patch(monkeypatch, "MINOR_MAX_BITS", -1.0)        # any movement is too far
    for sev, ok in (("minor", False), ("major", True)):
        st = _state(plain_run, tmp_path)
        k, c = next((k, R.link_band(e)) for k, e in st.d.emap.items()
                    if R.link_band(e) is not None and 2 <= R.link_band(e) <= 4)
        fit = ReviewAction(type="regen_relation", items=list(k))
        units, planned = _run(st, _finding(1, sev, ReviewAction(
            type="shift_weight", items=list(k), to_band=R.BAND_NAMES[c + 1]), fallback=fit))
        doc0 = st.doc
        assert R.execute_unit(st, units[0]) is ok, sev
        if ok:
            assert st.doc != doc0 and st.edits[-1]["numbers"]
            continue
        assert st.doc == doc0 and not st.edits
        assert "a minor finding's shift moves the hypothesis" in planned[0].reason
        assert planned[0].over_impact
        # the finding goes on to the text edit that fits the text to the number
        assert [u[0].action.type for u in R.alternative_units(st, planned)] == [
            "regen_relation"]
