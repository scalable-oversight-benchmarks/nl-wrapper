"""Step 7's sweep: every pipeline check once over the reviewed graph, no
repairs (`Decoration.rejudge`), the pipeline's verdicts carried over for
what was not re-judged; and the documents a cold review reads."""
import json

from .. import causal_graph, describe, errors
from ..stage2 import (
    ADVISORY_ONLY_CHECKS,
    CHECK_ROWS,
    MEASURE_ONLY_CHECKS,
    item_key,
    item_name,
)
from .recheck import run_recheck

#: checks the sweep re-judges on EVERY item, edited or not: a claim's
#: isolation is judged against every claim it has no link to, so an edit
#: anywhere can change it # D-71
SWEEP_FULL_CHECKS = ("isolation",)


def sweep(st):
    """Every pipeline check ONCE over the new graph, no repairs —
    INCREMENTAL (D-71): a check re-judges only the items whose inputs
    changed since their last judgment, passed or failed (each check's own
    fingerprint: the item's text and the texts its judgment reads; the
    final judgment's rule, H7); isolation (`SWEEP_FULL_CHECKS`) re-judges
    every claim. An item not re-judged, whose inputs did not change, keeps
    its last verdict: its findings and advisory flags are carried into the
    result, marked `carried_over`.
    Returns the structured report (the pipeline's `final` shape under
    "final", with `sweep`: per check, how many items were re-judged and
    how many carried over); the pipeline's own report is left as it was."""
    # an item whose inputs changed since its last verdict has no verdict to
    # carry: re-judged, the sweep's stands; not re-judged (the check no
    # longer asks about it: two causes a number edit left level), its old
    # flag goes (D-192; two stale cause-order flags shipped as disputed majors)
    d = st.d
    stale = {g.report_key: {item_key(k) for k in d.stale(g, d.glossary)}
             for g in CHECK_ROWS if g.enabled(d)}
    out, unwritten, live, universe, rejudge = st.d.rejudge(full=SWEEP_FULL_CHECKS)
    # a pass's usage is a difference of the client's totals, and the cold
    # reading runs beside the sweep: its calls would count as the sweep's
    for ph in ("claims", "texts"):
        for r in (out.get(ph) or {}).get("rounds") or []:
            r.pop("usage", None)
            (r.get("end_of_phase") or {}).pop("usage", None)
    final = out.setdefault("final", {})
    final["unwritten"] = unwritten
    # the pipeline's verdicts on what was not re-judged stand
    pre = st.pre_final or {}
    counts = {}
    for g in live:
        rk = g.report_key
        kept = universe[rk] - rejudge.get(rk, set()) - stale.get(rk, set())
        carried = 0
        for lst in ("advisory", "remaining"):
            for f in (pre.get(rk) or {}).get(lst) or []:
                try:
                    k = item_key(g.fkey(f))
                except Exception as e:  # noqa: BLE001 — a malformed entry is not carried
                    errors.internal(e, f"carrying {rk}")      # a bug raises when strict
                    continue
                if k in kept:
                    final.setdefault(rk, {}).setdefault(lst, []).append(
                        {**f, "carried_over": True})
                    carried += 1
                    if lst == "remaining":       # a carried finding is an issue
                        final["issues"] = final.get("issues", 0) + 1
        counts[rk] = {"rejudged": len(rejudge.get(rk, ())), "kept": len(kept),
                      "flags_carried_over": carried}
    final["sweep"] = counts
    retried = _retry_failed(st, live, final)
    if retried:
        st.say(f"review: {retried} failed judge call(s) of the sweep answered on a second try")
    final["judge_failures"] = sweep_judge_failures(final)
    return out


def _retry_failed(st, live, final):
    """Each item a check's judge call failed on is judged once more, on its
    own (D-179): a text with no verdict would ship as not judged. A second
    failure stays a judge failure. A finding the second try confirms joins
    the check's findings as one of its own would: a measured or recorded
    check's as its confirmed advisory. Returns how many were answered."""
    n = 0
    for g in live:
        v = final.get(g.report_key) or {}
        left = []
        for f in v.get("gate_errors") or []:
            try:
                key = g.fkey(f)
            except Exception as e:  # noqa: BLE001 — a malformed entry stays a failure
                errors.internal(e, f"retrying {g.report_key}")
                left.append(f)
                continue
            _lines, found, err = run_recheck(st, g.name, key)
            if err:
                left.append(f)
                continue
            n += 1
            if g.name in MEASURE_ONLY_CHECKS or g.name in ADVISORY_ONLY_CHECKS:
                v.setdefault("advisory", []).extend(
                    {**x, "advisory": True, "confirmed": True,
                     "measure_only": g.name in MEASURE_ONLY_CHECKS} for x in found)
            else:
                v.setdefault("remaining", []).extend(found)
                final["issues"] = final.get("issues", 0) + len(found)
        if "gate_errors" in v:
            v["gate_errors"] = left
    return n


def sweep_judge_failures(final):
    """The sweep's judge calls that still failed, in stage 2's shape
    (`final.judge_failures`: {check: [{"item", "error"}]}): reported in the
    review's QC report, log and the runner's summary, never as issues
    (D-71)."""
    out = {}
    for g in CHECK_ROWS:
        errs = (final.get(g.report_key) or {}).get("gate_errors") or []
        rows = []
        for f in errs:
            try:
                item = item_name(g.fkey(f))
            except Exception as e:  # noqa: BLE001 — a malformed entry is still a failure
                errors.internal(e, f"a judge failure of {g.report_key}")
                item = "?"
            rows.append({"item": item, "error": f.get("note") or f.get("error") or ""})
        if rows:
            out[g.report_key] = rows
    return out


def document_text(st, qc_final=None, doc=None):
    """The decorated document from the current state (pipeline writer);
    `doc`: the numbers' document when it is not yet the state's (a unit
    being judged before it is kept)."""
    from ..document import write_document
    d = st.d
    gold = describe.enrich(d.graph, d.glossary, blurbs=d.blurbs, relations=d.relations,
                           evidence_texts=d.evidence_texts, gate_texts=d.gate_texts,
                           constituent_texts=d.constituent_texts)
    loaded = causal_graph.load(doc or st.doc, hypothesis=d.hyp_id)
    return write_document(loaded, gold, qc_final=qc_final,
                           setting=getattr(d.topic, "world", None))


def strip_for_cold(doc):
    """The graph a cold review reads: no review markers and no pipeline
    notes (`metadata.unresolved`), so it reads the case cold."""
    j = json.loads(doc)
    (j.get("metadata") or {}).pop("review", None)
    for item in [*j.get("variables", []), *j.get("edges", [])]:
        m = item.get("metadata") or {}
        for k in ("review", "review_edited", "unresolved"):
            m.pop(k, None)
    return json.dumps(j, indent=2, ensure_ascii=False)
