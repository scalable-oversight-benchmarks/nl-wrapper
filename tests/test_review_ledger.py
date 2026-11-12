"""The review's ledger of findings (nl_wrapper.review_ledger, D-175, D-177):
one record per defect over every round's readings and stage 2's checks,
tied to the texts it was read on, each with its impact, agreement, fix and
status; and the two files built from it, the short outsider issues file
and the ledger file."""
import json

import pytest
from _support import needs_pf

from nl_wrapper import issues, pipeline, review_issues
from nl_wrapper import review_ledger as L
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock


@pytest.fixture(scope="module")
def decorated():
    from _cg_fixture import build, ids
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None, seed_topic=MOCK_TOPIC)
    return ids(g), res["document"]


def _rewritten(document, s, t):
    """`document` with the link s -> t's text changed, as an edit leaves it."""
    j = json.loads(document)
    e = next(e for e in j["edges"] if (e["source"], e["target"]) == (s, t))
    e["description"] += " Rewritten."
    dec = (e.get("metadata") or {}).get("decorations") or {}
    for k in dec:
        dec[k] += " Rewritten."
    return json.dumps(j)


def _f(fid, sev, cat, items, **kw):
    return {"id": fid, "severity": sev, "category": cat, "items": items,
            "why_it_misleads": f"{fid} misleads.", "quote": "", "summary": f"{fid} summary.",
            "action": {"type": "record", "rationale": ""}, **kw}


def _conf(real, n, m, sev=None):
    return {"real": real, "severity": sev,
            "verdicts": [{"real": i < n} for i in range(m)]}


def _row(fid, sev, cat, items, status, outcome, action="regen_relation", reason=""):
    return {"id": fid, "severity": sev, "category": cat, "items": items, "status": status,
            "outcome": outcome, "action": action, "reason": reason}


def _round(findings=(), conf=None, rows=(), cold=(), reused=False, ledger=(), stances=()):
    return {"step1": {"hybrid": {"cold_reused": reused, "confirmation": dict(conf or {})},
                      "findings": list(findings), "ledger": list(ledger),
                      "findings_list": list(stances)},
            "report": {"step1": list(rows)},
            "cold_review": {"verdict": "not_ready", "findings": list(cold)}}


def _by_item(recs):
    return {tuple(sorted(x["id"] for x in r["items"] if x["type"] != "claim"))
            or tuple(sorted(x["id"] for x in r["items"])): r for r in recs}


@needs_pf
def test_one_record_per_defect_tied_to_the_text_it_was_read_on(decorated):
    i, d0 = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    d1 = _rewritten(d0, A, H)         # round 1 rewrites the link A -> H
    link, other = f"{A}->{H}", f"{B}->{H}"
    round1 = _round(
        [_f("F1", "major", "mechanism", [link]), _f("F2", "major", "mechanism", [other]),
         _f("F3", "minor", "prose", [C])],
        {"F1": _conf(True, 2, 2, "major"), "F2": _conf(False, 0, 2),
         "F3": _conf(False, 1, 3)},
        [_row("F1", "major", "mechanism", [link], "committed", "fixed"),
         _row("F2", "major", "mechanism", [other], "record", "record", "record",
              "not confirmed: 0 of 2 judgments found it real"),
         _row("F3", "minor", "prose", [C], "record", "record", "record",
              "not confirmed: 1 of 3 judgments found it real")],
        # the reading after the edits: F2's defect again, and a new one
        cold=[_f("F1", "major", "mechanism", [f"{B} → {H}"]),
              _f("F2", "critical", "contradiction", [B, C])])
    after = {"F1": _conf(True, 2, 2, "major"), "F2": _conf(True, 2, 3, "critical")}
    recs = L.review_records([d0, d1], [round1], 1, [after])
    by = _by_item(recs)
    assert len(recs) == 4
    # edited, and nothing read the new text for it: not verified
    fixed = by[(link,)]
    assert (fixed["fix"], fixed["verified"]) == ("edited", False)
    assert fixed["readings_without_it"] == 1 and "nothing has judged it" in fixed["fix_note"]
    # rejected before the edits and confirmed after, on the same text: one
    # record for the arrow and the "->" spelling, with every judgment
    split = by[(other,)]
    assert split["verified"] and "confirmers judged it no defect" in split["fix_note"]
    assert [(j["kind"], j["says"]) for j in split["judgments"]] == [
        ("reading", True), ("confirmation", False), ("reading", True), ("confirmation", True)]
    assert L.agreement(split["judgments"]) == "disputed"
    # one reading against a split confirmation (one of three): two judgments
    # of four call it a defect, a dispute; against both confirmers, dismissed
    assert L.agreement(by[(C,)]["judgments"]) == "disputed"
    alone = L.review_records([d0, d0], [_round([_f("F1", "minor", "prose", [C])],
                                                 {"F1": _conf(False, 0, 2)})], 1, [{}])
    assert L.agreement(alone[0]["judgments"]) == "dismissed"
    # found and confirmed after the last edits
    new = by[tuple(sorted((B, C)))]
    assert L.agreement(new["judgments"]) == "agreed" and "no round was left" in new["fix_note"]
    # a confirmation that gave no verdict judged nothing
    none = L.review_records([d0, d0], [_round([_f("F1", "minor", "prose", [C])], {
        "F1": {"real": False, "severity": None, "verdicts": []}})], 1, [{}])
    assert L.agreement(none[0]["judgments"]) == "not_judged"


def test_two_findings_are_one_only_when_ones_items_are_all_the_others(decorated):
    """D-197 (connected-1080 round 2): a mechanism finding on a link that
    also named a report, and a finding on that report and another, became
    one issue carrying two defects. Two findings of one kind are one defect
    when one's principal items are all among the other's, never for one
    shared item where each names another too."""
    i, d0 = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    one, two, three = f"{A}->{H}", f"{B}->{H}", f"{C}->{H}"

    def records(*item_sets):
        fs = [_f(f"F{n}", "major", "mechanism", list(its)) for n, its in enumerate(item_sets, 1)]
        conf = {f["id"]: _conf(True, 2, 2, "major") for f in fs}
        return L.review_records([d0, d0], [_round(fs, conf)], 1, [{}])
    assert len(records([one, two], [two, three])) == 2      # one shared link of two each
    assert len(records([one], [one, two])) == 1             # the same link, and one more
    assert len(records([one, two], [two, one])) == 1
    assert len(records([one], [two])) == 2


@needs_pf
def test_a_defect_named_by_other_items_joins_the_record_that_held_it(decorated):
    """D-225 (the 5-round review, 2026-11-13): readings named one
    definition defect by its report, then by its report and part links,
    then by its part links alone. The last matched no record's LATEST
    finding (a report on one side, part links on the other), so it opened a
    second record: one critical defect counted twice, and round 3 lost its
    place to round 2. A finding that matches no record's latest finding
    joins the record that HELD a finding it is one defect with. Two
    findings that share one item and each name another are still two."""
    i, d0 = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    one, two, three = f"{A}->{H}", f"{B}->{H}", f"{C}->{H}"
    conf = {"F1": _conf(True, 2, 2, "critical")}

    def rnd(items, **kw):
        return _round([_f("F1", "critical", "mechanism", items)], conf, **kw)
    # three rounds on an unchanged case: by one link; by both; by the other
    recs = L.review_records([d0] * 4, [rnd([one]), rnd([one, two], reused=True),
                                       rnd([two], reused=True)], 3, [None] * 3)
    assert len(recs) == 1 and len(recs[0]["judgments"]) == 6
    assert [x["id"] for x in recs[0]["items"] if x["type"] != "claim"] == [two]
    # the latest wording still wins where it matches: nothing changes there
    recs = L.review_records([d0] * 3, [rnd([one]), rnd([one, two], reused=True)], 2, [None] * 2)
    assert len(recs) == 1
    # and a finding no record ever held opens its own
    recs = L.review_records([d0] * 3, [rnd([one, two]), rnd([two, three], reused=True)], 2,
                            [None] * 2)
    assert len(recs) == 2


@needs_pf
def test_a_later_rounds_reading_of_an_unchanged_text_counts_for_the_shipped_case(decorated):
    """The case of round 1 ships; round 2 read on. Its finding on a text
    round 2 never changed is the shipped case's too; its finding on a text
    it rewrote first is not; and the cold reading round 2 took over from
    round 1 is one reading, not two."""
    i, d0 = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    d2 = _rewritten(d0, B, H)
    round1 = _round(cold=[_f("F1", "minor", "prose", [C])])
    round2 = _round([_f("X1", "minor", "prose", [C]),          # round 1's F1 again
                     _f("F2", "minor", "prose", [A])], reused=True,
                    cold=[_f("F1", "major", "mechanism", [f"{B}->{H}"])])
    recs = L.review_records([d0, d0, d2], [round1, round2], 1, [None, None])
    assert sorted(_by_item(recs)) == sorted([(A,), (C,)])   # the rewritten link's is left out
    c = _by_item(recs)[(C,)]
    assert len({j["reader"] for j in c["judgments"]}) == 1 and len(c["judgments"]) == 2
    assert _by_item(recs)[(A,)]["verified"]


@needs_pf
def test_stage_twos_findings_and_the_reviewers_rulings_are_records_too(decorated):
    """`build`: stage 2's findings on the shipped text with the reviewer's
    ruling on each, joined with the review's own record of the same defect;
    a flag one judgment raised is dismissed unless the reviewer endorsed
    it; a failed judge call leaves a record that nothing was judged."""
    i, text = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    edge = {"check": "edge_gate", "source": B, "target": H, "kind": "magnitude",
            "note": "judge landed 2 bands from gold (powerful vs moderate); "
                    "CONFIRMED (2 of 3 judgments)"}
    one_vote = {"check": "isolation_gate", "node": C, "held": [], "advisory": True,
                "links": [{"other": A, "inference": "x"}]}
    before = {"dangling": [A], "edge_gate": {"remaining": [], "advisory": [], "gate_errors": []}}
    after = {"dangling": [A],
             "edge_gate": {"remaining": [edge], "advisory": [], "gate_errors": []},
             "isolation_gate": {"remaining": [], "advisory": [one_vote], "gate_errors": []},
             "judge_failures": {"credence_gate": [{"item": B, "error": "timed out"}]},
             "warnings": {"blurb_variety": [{"nodes": [A, C], "note": "share a phrase"}]}}
    graded = []

    def grade(todo):                      # the review's grading call (D-143)
        graded.extend(x["kind"] for x in todo)
        for x in todo:
            x["severity"] = "minor"

    def build(stance=None, findings=(), conf=None):
        rnd = _round(findings, conf, ledger=[
            {"ref": "P1", "check": "edge_gate", "items": [f"{B}->{H}"], "note": ""},
            {"ref": "P2", "check": "isolation_gate", "items": [C, A], "note": ""}],
            stances=[s for s in (stance,) if s])
        return L.build([text, text], [rnd], 1, [{}], sweep_final=after, pre_final=before,
                       edited={f"{B}->{H}"}, grade=grade, plan_notes={A: ["a plan note"]})
    led = build()
    by = {r["kind"]: r for r in led["records"]}
    assert led["format"] == "nl-wrapper/ledger" and led["shipped_round"] == 1
    # a check's confirmed flag, new since the review's edits, on an edited text
    e = by["link_strength"]
    assert (e["status"], e["agreement"], e["verified"]) == ("unresolved", "agreed", True)
    assert e["judgments"][0]["by"].endswith("check: 2 of 3")
    assert e["fix_note"] == ("Flagged when the checks ran again after the review's edits, "
                             "on a text the review rewrote.")
    # a rule-based screen needs no judgment; flagged before the review too
    v = by["dangling_reference"]
    assert (v["status"], v["agreement"]) == ("unresolved", "rule")
    assert v["fix_note"] == issues.WHY_OPEN["repairs"] and v["fix"] == "edited"
    # one judgment of three: dismissed, in the ledger and no issues file
    assert by["claims_inform_each_other"]["status"] == "dismissed"
    # the failed judge call
    assert by["starting_credence"]["status"] == "not_judged"
    assert sorted(graded) == ["dangling_reference", "link_strength", "starting_credence"]
    assert led["warnings"] == [{"check": "blurb_variety", "items": [A, C],
                                "note": "share a phrase"}]
    assert led["plan_notes"] == {A: ["a plan note"]}
    f = L.issues_file(led, changes={"texts_rewritten": 1, "note": "n"})
    assert (f["version"], f["produced_by"], f["ledger"]) == (2, "review", "ledger.json")
    assert f["counts"] == {"unresolved": 2, "disputed": 0, "not_rechecked": 0, "not_judged": 1,
                           "by_impact": {"minor": 3}}
    assert {x["kind"] for x in f["issues"]} == {"link_strength", "dangling_reference",
                                                "starting_credence"}
    assert all(set(x) <= {"id", "kind", "status", "impact", "items", "summary", "details",
                          "note"} for x in f["issues"])
    assert {r["issue"] for r in led["records"] if r["status"] != "dismissed"} == {
        x["id"] for x in f["issues"]}
    md = L.render_md(led)
    assert "## Dismissed — 1" in md and "## Warning-only notes — 1" in md
    assert "## Stage 1's open plan notes" in md
    # the reviewer's ruling: a dismissed check flag is a dispute (two
    # judgments for, two against), an endorsed one-vote flag too
    d = {r["kind"]: r for r in build({"ref": "P1", "stance": "dismiss", "severity": "minor",
                                      "reason": "it reads at its number"})["records"]}
    assert (d["link_strength"]["status"], d["link_strength"]["impact"]) == ("disputed", "minor")
    issue = next(x for x in L.issues_file(build({
        "ref": "P1", "stance": "dismiss", "reason": "r"}))["issues"]
        if x["kind"] == "link_strength")
    assert issue["note"] == "2 judgments call it a defect, 2 do not."
    u = {r["kind"]: r for r in build({"ref": "P2", "stance": "endorse", "severity": "major",
                                      "reason": "a real tie"})["records"]}
    assert (u["claims_inform_each_other"]["status"],
            u["claims_inform_each_other"]["impact"]) == ("disputed", "major")
    # the review's own finding of the check's defect joins its record
    j = build(findings=[_f("F1", "major", "relative_strength", [f"{B}->{H}"])],
              conf={"F1": _conf(True, 2, 2, "major")})
    (joined,) = [r for r in j["records"] if r["kind"] == "link_strength"]
    assert len(joined["judgments"]) == 3 and joined["summary"] == "F1 summary."
    assert joined["details"][0]["label"] == "Automated check" and joined["impact"] == "major"


@needs_pf
def test_the_reviews_files(decorated):
    """`final_files`: the outsider's graph and issues file, and the ledger
    behind them; the graph keeps no review bookkeeping."""
    i, text = decorated
    A, B, H = (i[k] for k in "ABH")
    j = json.loads(text)
    j.setdefault("metadata", {})["review"] = {"plan_entries": {"x": 1}, "edits": []}
    j["variables"][0].setdefault("metadata", {})["review_edited"] = True
    reviewed = json.dumps(j)
    edits = [{"actions": [], "numbers": [], "texts": {"relations": {f"{B}|{H}": {}}}}]
    led = L.build([text, reviewed], [_round()], 1, [{}], sweep_final={"dangling": [A]},
                  pre_final={"dangling": [A]})
    counts, _listed = review_issues.changes(edits, {})
    f = L.issues_file(led, changes={**counts, "note": review_issues.CHANGES_NOTE})
    assert f["changes"]["texts_rewritten"] == 1 and "answer key" in f["changes"]["note"]
    assert "Changes: texts rewritten 1." in issues.render_md(f)
    files = review_issues.final_files(reviewed, {"final_issues": f, "ledger": led,
                                                 "edits": edits})
    assert set(files) == {"final-graph.json", "final-issues.json", "final-issues.md",
                          "ledger.json", "ledger.md"}
    g = json.loads(files["final-graph.json"])
    assert g["metadata"]["review"] == {"changes": {"texts_rewritten": {"links": [f"{B}->{H}"]}}}
    assert not any("review_edited" in (v.get("metadata") or {}) for v in g["variables"])
    V = {v["id"]: v for v in g["variables"]}
    assert [x["status"] for x in V[A]["metadata"]["issues"]] == ["unresolved"]
    assert json.loads(files["ledger.json"])["records"][0]["issue"] == "I1"
    assert review_issues.final_files(reviewed, {}) == {}


@needs_pf
def test_a_verdict_reaches_the_record_of_the_finding_it_judged(decorated):
    """nested-1008, 2026-11-11: a finding on one report was edited and
    judged gone, at the edit gate and again on the shipped case, and still
    ended "not re-checked". An earlier record, widened by a later reading
    to three reports, held that report too, and took both verdicts. A
    verdict goes to the record that holds a finding on exactly its
    items."""
    i, d0 = decorated
    A, B, G, H = (i[k] for k in "ABGH")
    one, two, three = f"{A}->{H}", f"{B}->{H}", f"{G}->{H}"
    d1 = _rewritten(d0, G, H)
    wide = _f("F1", "major", "mechanism", [one, two])
    narrow = _f("F2", "major", "mechanism", [three])
    widened = _f("X1", "major", "mechanism", [one, two, three])
    yes = _conf(True, 2, 2, "major")
    round1 = _round([wide, narrow, widened], {"F1": yes, "F2": yes, "X1": yes},
                    [_row("F2", "major", "mechanism", [three], "committed", "fixed")])
    gone = {"finding": narrow, "conf": _conf(False, 0, 2), "at": "gate", "stands": True}
    led = L.build([d0, d1], [round1], 1, [{}], sweep_final={}, pre_final={}, rechecks=[[gone]])
    by = {len(r["finding"]["items"]): r for r in led["records"]}
    assert sorted(by) == [1, 3]
    assert by[1]["status"] == "fixed"
    assert by[1]["judgments"][-1]["by"] == "the judges of round 1's edit: 0 of 2"
    assert not any("judges" in j["by"] for j in by[3]["judgments"])
    # the same for the shipped case's re-check, which asks by the record's own finding
    first = L.build([d0, d1], [round1], 1, [{}], sweep_final={}, pre_final={})
    todo = next(r for r in first["records"] if r["finding"]["items"] == [three])
    assert todo["status"] == "not_rechecked"
    led = L.build([d0, d1], [round1], 1, [{}], sweep_final={}, pre_final={},
                  rechecks=[[{"finding": todo["finding"], "conf": _conf(False, 0, 2)}]])
    by = {len(r["finding"]["items"]): r for r in led["records"]}
    assert by[1]["status"] == "fixed"
    assert not any("re-check" in j["by"] for j in by[3]["judgments"])


@needs_pf
def test_a_re_check_reaches_the_record_whose_finding_it_asks_about(decorated):
    """nested-1008 again (the 5-round review of 2026-11-11): two records
    had each held a finding on the same items, the older one from a reading
    it has since moved on from. The shipped case's re-check of the newer
    record's finding went to the older one, and the finding it judged
    stayed "not re-checked". Since D-225 the second record is never
    opened: a finding on items a record HELD joins that record, so the
    re-check has one record to reach."""
    i, d0 = decorated
    A, B, G, H = (i[k] for k in "ABGH")
    one, two, three = f"{A}->{H}", f"{B}->{H}", f"{G}->{H}"
    fs = [_f("F1", "major", "mechanism", [one, two]),     # the record holds [one, two]
          _f("F2", "major", "mechanism", [one]),          # ... and moves on: [one],
          _f("F3", "major", "mechanism", [one, three]),   # then [one, three]
          _f("F4", "major", "mechanism", [one, two]),     # once a record of its own
          _f("F5", "major", "mechanism", [one])]
    round1 = _round(fs, {f["id"]: _conf(True, 2, 2, "major") for f in fs})
    recs = L.review_records([d0, d0], [round1], 1, [{}])
    assert len(recs) == 1 and len(recs[0]["judgments"]) == 10
    asked = dict(_f("F4", "major", "mechanism", [one, two]))
    gone = [{"finding": asked, "conf": _conf(False, 0, 2)}]
    recs = L.review_records([d0, d0], [round1], 1, [{}], [gone])
    assert len(recs) == 1 and recs[0]["judgments"][-1]["kind"] == "recheck"


@needs_pf
def test_a_re_check_settles_a_finding_an_edit_changed(decorated):
    """D-178: a finding whose text an edit changed is judged again on the
    new text. Judged gone, it is fixed and leaves the issues file; judged
    real, it is unresolved; with no re-check it is listed as not
    re-checked. Once fixed, a later edit of the same text does not open it
    again."""
    i, d0 = decorated
    A, H = i["A"], i["H"]
    link = f"{A}->{H}"
    d1 = _rewritten(d0, A, H)
    f1 = _f("F1", "major", "mechanism", [link])
    round1 = _round([f1], {"F1": _conf(True, 2, 2, "major")},
                    [_row("F1", "major", "mechanism", [link], "committed", "fixed")])

    def status(docs, rounds, shipped, rechecks):
        led = L.build(docs, rounds, shipped, [{}] * len(rounds), sweep_final={}, pre_final={},
                      rechecks=rechecks)
        (rec,) = led["records"]
        return rec, L.issues_file(led)
    rec, f = status([d0, d1], [round1], 1, None)
    assert rec["status"] == "not_rechecked" and f["counts"]["not_rechecked"] == 1
    assert f["issues"][0]["note"].startswith("An edit changed this text")
    gone = [{"finding": rec["finding"], "conf": _conf(False, 0, 2)}]
    rec, f = status([d0, d1], [round1], 1, [gone])
    assert (rec["status"], rec["verified"]) == ("fixed", True) and f["issues"] == []
    assert rec["judgments"][-1]["by"] == "the re-check after round 1's edits: 0 of 2"
    still = [{"finding": rec["finding"], "conf": _conf(True, 2, 2, "major")}]
    rec, f = status([d0, d1], [round1], 1, [still])
    assert (rec["status"], rec["fix"]) == ("unresolved", "edited")
    assert "still found on the shipped text" in rec["fix_note"]
    # fixed after round 1; round 2 rewrites the link again and raises nothing
    d2 = _rewritten(d1, A, H)
    rec, _f2 = status([d0, d1, d2], [round1, _round(reused=True)], 2, [gone, []])
    assert rec["status"] == "fixed"
    # a re-check that gave no verdict judged nothing
    none = [{"finding": rec["finding"], "conf": {"real": False, "verdicts": []}}]
    rec, f = status([d0, d1], [round1], 1, [none])
    assert rec["status"] == "not_judged" and f["counts"]["not_judged"] == 1
    # D-185: the edit gate's verdict is read as the round's re-check. One
    # that stands (nothing it rests on changed later in the round) judges
    # the round's case
    at_gate = {"finding": rec["finding"], "at": "gate", "stands": True}
    rec, f = status([d0, d1], [round1], 1, [[{**at_gate, "conf": _conf(False, 0, 2)}]])
    assert (rec["status"], rec["verified"]) == ("fixed", True)
    assert rec["judgments"][-1]["by"] == "the judges of round 1's edit: 0 of 2"
    # judged fixed, then a later edit of the round touched it: still fixed,
    # as a later round's edit leaves it; the verdict is of an earlier text
    stale = {**at_gate, "stands": False}
    rec, f = status([d0, d1], [round1], 1, [[{**stale, "conf": _conf(False, 0, 2)}]])
    assert (rec["status"], rec["verified"]) == ("fixed", False) and f["issues"] == []
    assert rec["judgments"][-1]["on_shipped_text"] is False
    # a partial fix a later edit touched: not re-checked, at the gate's severity
    rec, f = status([d0, d1], [round1], 1, [[{**stale, "conf": _conf(True, 2, 2, "minor")}]])
    assert (rec["status"], rec["impact"]) == ("not_rechecked", "minor")
    # two review findings joined to one check's record keep both their
    # attempts (the second took the first's place: connected-1080)
    def rec(fid, rnd):
        return {"kind": "link_strength", "items": [{"id": link, "type": "link"}],
                "summary": fid, "details": [], "judgments": [], "fix": "edited",
                "fix_note": f"Edited in round {rnd}",
                "attempts": [{"round": rnd, "finding": fid, "fix": "edited", "note": ""}]}
    pipe = {"kind": "link_strength", "items": [{"id": link, "type": "link"}], "summary": "p",
            "details": [], "judgments": [], "attempts": [], "fix": "not_attempted",
            "fix_note": ""}
    (joined,) = L.merge([pipe], [rec("F2", 2), rec("F1", 1)])
    assert [a["finding"] for a in joined["attempts"]] == ["F1", "F2"]
    assert joined["fix_note"] == "Edited in round 2"
    # D-187: a minor problem a kept edit made is a record of its own, never
    # the finding the edit fixed, and it reaches the issues file
    made = {"finding": {"id": "F1+", "severity": "minor", "category": "other", "quote": "",
                        "items": [link], "why_it_misleads": "The new account names the board."},
            "conf": _conf(True, 2, 2, "minor"), "at": "gate", "stands": True, "made_for": "F1"}
    led = L.build([d0, d1], [round1], 1, [{}], sweep_final={}, pre_final={},
                  rechecks=[[{**at_gate, "conf": _conf(False, 0, 2)}, made]])
    fixed, new = sorted(led["records"], key=lambda r: r["status"])
    assert fixed["status"] == "fixed"
    assert (new["status"], new["impact"], new["fix"]) == ("unresolved", "minor", "not_attempted")
    assert new["fix_note"] == ("Made by round 1's edit for F1, which was kept: it fixed a "
                               "graver finding.")
    assert new["summary"] == "The new account names the board."
    (issue,) = L.issues_file(led)["issues"]
    assert issue["impact"] == "minor" and issue["summary"] == new["summary"]


@needs_pf
def test_a_judgment_counts_only_while_the_findings_whole_purview_stands(decorated):
    """D-181: a finding rests on more than the items it names. A judgment
    made before a text AROUND them changed (another cause's account of the
    same outcome, a claim's report, the setting) was made on another case:
    it no longer counts for the shipped one, and the finding is re-checked.
    A change elsewhere in the case leaves it standing."""
    i, d0 = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    link = f"{A}->{H}"
    f1 = _f("F1", "major", "mechanism", [link])
    round1 = _round([f1], {"F1": _conf(True, 2, 2, "major")},
                    [_row("F1", "major", "mechanism", [link], "record", "record", "record")])

    def status(d1):
        (rec,) = L.build([d0, d1], [round1], 1, [{}], sweep_final={},
                         pre_final={})["records"]
        return rec["status"]
    assert status(d0) == "unresolved"
    # the other cause's account of the same outcome was rewritten
    assert status(_rewritten(d0, B, H)) == "not_rechecked"
    # a link at neither of its claims: C -> B
    assert status(_rewritten(d0, C, B)) == "unresolved"
    j = json.loads(d0)
    j.setdefault("metadata", {})["setting"] = "A new line of the setting."
    assert status(json.dumps(j)) == "not_rechecked"
    j = json.loads(d0)
    rep = next(v for v in j["variables"] if v.get("evidence_for") == A)
    rep["name"] += " Rewritten."
    assert status(json.dumps(j)) == "not_rechecked"
    # a number edit changes the case as a rewrite does: the other cause's weight
    j = json.loads(d0)
    cpd = next(c["cpd"] for c in j["cpds"] if c["variable"] == H)
    cpd["weights"][B] *= 0.5
    assert status(json.dumps(j)) == "not_rechecked"
