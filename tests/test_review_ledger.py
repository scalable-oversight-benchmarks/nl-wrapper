"""The review's ledger of findings (nl_wrapper.review_ledger, D-175): one
record per defect over every round's readings, tied to the texts it was
read on, each with its impact, agreement, fix and whether it was read on
the shipped text."""
import json

import pytest
from _support import needs_pf

from nl_wrapper import pipeline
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


@needs_pf
def test_one_record_per_defect_tied_to_the_text_it_was_read_on(decorated):
    i, d0 = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    # round 1 rewrites the link A -> H: the document after it differs there
    d1 = _rewritten(d0, A, H)
    link, other = f"{A}->{H}", f"{B}->{H}"
    round1 = {
        "step1": {
            "hybrid": {"cold_reused": False, "confirmation": {
                "F1": _conf(True, 2, 2, "major"), "F2": _conf(False, 0, 2)}},
            "findings": [_f("F1", "major", "mechanism", [link]),
                         _f("F2", "major", "mechanism", [other]),
                         _f("F3", "minor", "prose", [C])]},
        "report": {"step1": [
            _row("F1", "major", "mechanism", [link], "committed", "fixed"),
            _row("F2", "major", "mechanism", [other], "record", "record", "record",
                 "not confirmed: 0 of 2 judgments found it real"),
            _row("F3", "minor", "prose", [C], "record", "record", "record")]},
        # the reading after the edits: F2's defect again, and a new one
        "cold_review": {"verdict": "not_ready", "findings": [
            _f("F1", "major", "mechanism", [f"{B} → {H}"]),
            _f("F2", "critical", "contradiction", [B, C])]}}
    after = {"F1": _conf(True, 2, 2, "major"), "F2": _conf(True, 2, 3, "critical")}
    recs = L.review_records([d0, d1], [round1], 1, [after])
    by = {(r["kind"], tuple(sorted(x["id"] for x in r["items"] if x["type"] != "claim")) or
           tuple(sorted(x["id"] for x in r["items"]))): r for r in recs}
    assert len(recs) == 4
    # edited, and nothing read the new text for it: not verified
    fixed = by[("missing_mechanism", (link,))]
    assert (fixed["fix"], fixed["verified"], L.section(fixed)) == ("edited", False, "unverified")
    assert fixed["readings_without_it"] == 1 and "nothing has judged it" in fixed["fix_note"]
    # rejected before the edits, confirmed after, on the same text: contested,
    # one record for the arrow and the "->" spelling
    split = by[("missing_mechanism", (other,))]
    assert (split["agreement"], split["verified"], L.section(split)) == (
        "disputed", True, "disputed")
    assert [j_["confirmation"] for j_ in split["judgments"]] == ["0 of 2", "2 of 2"]
    assert split["impact"] == "major" and "confirmers judged it no defect" in split["fix_note"]
    # a minor finding nobody judged again
    once = by[("prose", (C,))]
    assert (once["agreement"], once["fix"], L.section(once)) == (
        "single", "not_attempted", "single")
    # found and confirmed after the last edits
    new = by[("contradiction", tuple(sorted((B, C))))]
    assert (new["agreement"], new["impact"], L.section(new)) == (
        "agreed", "critical", "unresolved")
    assert "no round was left" in new["fix_note"]
    md = L.render_md(recs)
    assert "## Unresolved — 1" in md and "## Edited since, not re-checked — 1" in md
    # one reading against both confirmers, nothing else: dismissed, in no part
    alone = {"step1": {"hybrid": {"cold_reused": False,
                                  "confirmation": {"F1": _conf(False, 0, 2)}},
                       "findings": [_f("F1", "minor", "prose", [C])]},
             "report": {"step1": []}, "cold_review": {"verdict": "ready", "findings": []}}
    gone = L.review_records([d0, d0], [alone], 1, [{}])
    assert [(r["agreement"], L.section(r)) for r in gone] == [("dismissed", "dismissed")]
    assert "1 dismissed" in L.render_md(gone) and "L1" not in L.render_md(gone)
    assert L.IMPACT["critical"] in md


@needs_pf
def test_a_later_rounds_reading_of_an_unchanged_text_counts_for_the_shipped_case(decorated):
    """The case of round 1 ships; round 2 read on. Its finding on a text
    round 2 never changed is the shipped case's too; its finding on a text
    it rewrote first is not; and the cold reading round 2 took over from
    round 1 is one reading, not two."""
    i, d0 = decorated
    A, B, C, H = (i[k] for k in "ABCH")
    d2 = _rewritten(d0, B, H)
    empty = {"hybrid": {"cold_reused": False, "confirmation": {}}, "findings": []}
    round1 = {"step1": empty, "report": {"step1": []},
              "cold_review": {"verdict": "not_ready",
                              "findings": [_f("F1", "minor", "prose", [C])]}}
    round2 = {
        "step1": {"hybrid": {"cold_reused": True, "confirmation": {}},
                  "findings": [_f("X1", "minor", "prose", [C]),          # round 1's F1 again
                               _f("F2", "minor", "prose", [A])]},
        "report": {"step1": []},
        "cold_review": {"verdict": "not_ready", "findings": [
            _f("F1", "major", "mechanism", [f"{B}->{H}"])]}}
    recs = L.review_records([d0, d0, d2], [round1, round2], 1, [None, None])
    kinds = sorted((r["kind"], r["items"][-1]["id"]) for r in recs)
    assert kinds == [("prose", A), ("prose", C)]          # the rewritten link's is left out
    c = next(r for r in recs if r["items"][-1]["id"] == C)
    assert c["agreement"] == "single" and len(c["judgments"]) == 2
    assert next(r for r in recs if r["items"][-1]["id"] == A)["verified"]
