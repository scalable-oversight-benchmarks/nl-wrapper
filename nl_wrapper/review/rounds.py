"""The review's rounds: one round (`review_decoration`), the loop over them
to the round cap or to a round that leaves no open critical or major
finding (`review_rounds`, D-216), each round's cold
read confirmed and its edits labelled by the edit gate's verdicts, and the
close: the round that ships and its case's re-check (D-180, D-182, D-185)."""
import copy
import hashlib
from pathlib import Path

from .. import causal_graph, errors, issues, review_issues, review_ledger
from ..schemas import (
    ColdReviewFinding,
    ReviewResult,
    StanceList,
)
from ..util import ThreadPool
from ..util import trunc as _trunc
from .catalogue import ROUNDS, SIZE_CAP
from .commit import execute_unit
from .hybrid import (
    COLD_KIND,
    COLD_KIND_LAST,
    cold_of,
    cold_readings,
    confirm_findings,
    confirmation_note,
    earlier_rounds_text,
    failed_cold,
    grade_issues,
    hybrid_step1,
)
from .ledger import counts_text, findings_list, findings_list_text, item_label, severity_counts
from .legality import edit_sig, legality
from .permission import permission
from .plan import alternative_units, prescreen, refill, split_failed
from .progress import ST_SAVED, Progress, restore_decoration, restore_saved
from .prompts import permission_system, recheck_note, review_message, review_system
from .report import (
    annotate_document,
    output_files,
    render_md,
    round_report,
    round_row,
    rounds_table_md,
    sum_usage,
)
from .stage import build_notes
from .state import History, ReviewState
from .sweep import document_text, strip_for_cold, sweep, sweep_judge_failures


def review_decoration(d, document, qc_report, *, seed=0, report_only=False, log=print,
                      progress=None, plan_from=None, history=None, cold=None):
    """Run ONE round of the whole-graph review on a finished decoration. `d`
    is the live Decoration, `document` its decorated JSON, `qc_report` the
    pipeline's structured QC report (a later round: the previous round's
    sweep as its `final`). `progress` (a `Progress`) checkpoints the round;
    `plan_from` (`plan_from_review`) replaces step 1, the hybrid review
    (`hybrid_step1`); `history` is what earlier rounds left
    (`review_rounds`; changed in place); `cold` a cold review already made of this document (the
    previous round's, after its edits). Returns {"document",
    "pre_review_document", "review", "qc_report", "markdown",
    "next_document"} — `next_document` is the reviewed case without the
    review's markers, the next round's input."""
    n_claims = len(d.graph["nodes"])
    if n_claims > SIZE_CAP:
        log(f"    review skipped: {n_claims} claims > the size cap {SIZE_CAP}")
        return {"document": document, "pre_review_document": document,
                "review": {"skipped": f"{n_claims} claims > {SIZE_CAP}"},
                "qc_report": qc_report}
    d.detach_checkpoint()            # never overwrite the run's checkpoint mid-review
    st = ReviewState(d=d, doc=document, seed=seed, log=log,
                     history=history if history is not None else History())
    st.fitted = set(st.history.fitted)
    st.q = {nid: n.q for nid, n in causal_graph.load(document, hypothesis=d.hyp_id).nodes.items()}
    pre_final = (qc_report or {}).get("final") or {}
    st.pre_final = pre_final                       # the sweep keeps what it does not re-judge
    st.case0 = strip_for_cold(document)            # the edit gate's judges read this case
    u0 = d.client.usage_here()
    d.ctx("review:setup")
    leg = legality(d)
    step1 = _step1(st, document, pre_final, leg, progress, plan_from, cold)
    if step1 is None:
        return {"document": document, "pre_review_document": document,
                "review": {"error": "the review call failed",
                           "gen_errors": d.gen_errors[-3:]}, "qc_report": qc_report}
    result, plist = step1
    st.record_only_pairs = [tuple(p["items"]) for p in plist if p["record_only"]]
    if report_only:
        return _report_only(st, document, qc_report, plist, result, u0)
    state = progress.state if progress else {}
    planned = _edits(st, document, result, state, progress)
    new_doc = document_text(st)                    # the case as the cold review reads it
    swept, cold_after = _sweep_and_cold(st, new_doc, state, progress)
    report = round_report(st, planned, pre_final, swept, cold_after)
    st.history.rounds.append(_round_record(st, planned, report))
    st.history.edited |= st.edited
    st.history.edits += st.edits
    next_doc = document_text(st, qc_final=swept.get("final"))
    out_doc = annotate_document(next_doc, st, report, cold_after)
    review = _review_record(st, result, plist, planned, swept, cold_after, report, u0)
    qc_out = dict(qc_report or {})
    qc_out["review"] = {"usage": review["usage"], "step1_verdict": result.verdict,
                        "findings": severity_counts(result.findings),
                        "committed": sum(p.status == "committed" for p in planned),
                        "carried_over": sum(p.status == "carry_over" for p in planned)}
    qc_out["round_report"] = report
    st.say(f"review: {qc_out['review']['committed']} edit(s) committed, the cold review's "
           f"verdict {cold_after.verdict}, {report['issues']} issue(s)")
    return {"document": out_doc, "pre_review_document": document, "review": review,
            "qc_report": qc_out, "markdown": render_md(review, report),
            "next_document": next_doc}


def _step1(st, document, pre_final, leg, progress, plan_from, cold):
    """Step 1: the reviewer's findings and the ledger (a resumed review's,
    or a plan read from an earlier review of this run, else the hybrid
    review). (result, ledger), or None when the review call failed."""
    d = st.d
    saved = (progress.data.get("step1") if progress else None) or plan_from
    if saved:
        # a resumed review, or a plan read from an earlier review of this run
        result = ReviewResult.model_validate(saved["result"])
        plist, st.stances_missing = saved["ledger"], saved["stances_missing"]
        src = "saved progress" if saved is not plan_from else "from " + saved["source"]
        st.say(f"review step 1 reused ({src}): verdict {result.verdict}, "
               f"{counts_text(result.findings)}")
        st.hybrid = saved.get("hybrid")
    else:
        plist = findings_list(d, pre_final)
        st.say(f"review: {len(plist)} pipeline finding(s) in the ledger")
        d.ctx("review:1")
        result, st.hybrid = hybrid_step1(st, document, plist, leg, cold=cold)
        if result is None:
            return None
        st.say(f"review step 1: verdict {result.verdict}, {counts_text(result.findings)}")
        st.stances_missing = complete_stances(st, result, document, plist, leg)
    if progress and not progress.data.get("step1"):
        progress.put("step1", {"result": result.model_dump(), "ledger": plist,
                                "stances_missing": st.stances_missing,
                                "hybrid": st.hybrid})
    return result, plist


def _edits(st, document, result, state, progress):
    """Steps 2-6: the pre-screen, the permission check and every unit's
    edits, then the alternatives of the units that failed (or the edits a
    resumed review saved). Returns the planned edits."""
    d = st.d
    units, planned = prescreen(st, result)
    build_notes(st, planned)
    if "post_edit" in state:
        restore_saved(st, state["post_edit"])
        planned = state["post_edit"]["planned"]
        st.say(f"review: edits reused from saved progress ({len(st.edits)} committed)")
    elif units:
        d.ctx("review:permission")
        units = permission(st, permission_system(document), units, progress=progress)
        # the slots refused edits held go to the edits over the limit # D-125
        while more := refill(st, planned):
            build_notes(st, planned)
            units += permission(st, permission_system(document), more, progress=progress)
        build_notes(st, planned)
        d.ctx("review:edits")
        for u in units:
            if u:
                ok = execute_unit(st, u)
                st.say(f"review unit [{', '.join(p.finding.id for p in u)}]: "
                       + ("committed" if ok else f"carried over — {u[0].reason}"))
        # a failed unit's edits, each on its own (D-134)
        for u in split_failed(units):
            ok = execute_unit(st, u)
            st.say(f"review unit [{u[0].finding.id}, on its own]: "
                   + ("committed" if ok else f"carried over — {u[0].reason}"))
        # every candidate the reviewer gave, in turn, until one commits or
        # none is left (each alternative carries the ones after it)
        while alts := alternative_units(st, planned):
            build_notes(st, planned)
            d.ctx("review:permission")
            alts = permission(st, permission_system(document), alts, progress=progress)
            d.ctx("review:edits")
            for u in alts:
                if u:
                    ok = execute_unit(st, u)
                    st.say(f"review unit [{u[0].finding.id}, alternative {u[0].action.type}]: "
                           + ("committed" if ok else f"carried over — {u[0].reason}"))
        _record_dead_ends(st, planned)
        st.history.fitted |= st.fitted
    if progress and "post_edit" not in state:
        progress.put_state("post_edit", {"snap": d.snapshot(), "planned": planned,
                                         "st": {k: getattr(st, k) for k in ST_SAVED}})
    return planned


def _saved_or(st, state, progress, key, fn):
    """A step's saved result when the round's progress holds it, else the
    step run (and saved)."""
    if key in state:
        st.say(f"review: {key} reused from saved progress")
        return state[key]
    out = fn()
    if progress and out is not None:
        progress.put_state(key, out)
    return out


def _sweep_and_cold(st, new_doc, state, progress):
    """Step 7: the sweep and the cold review of the edited case, side by
    side. Returns (the sweep's report, the cold review)."""
    d = st.d
    d.ctx("review:cold")
    with ThreadPool(max_workers=2) as ex:
        f_sweep = ex.submit(_saved_or, st, state, progress, "sweep", lambda: sweep(st))
        # the last round's cold review after the edits feeds the outsider
        # issues file: it reads at high effort (COLD_KIND_LAST)
        kind = COLD_KIND_LAST if st.history.round >= st.history.of else COLD_KIND
        def cold():
            return cold_readings(st, strip_for_cold(new_doc), kind=kind)
        # one retry: a failed read leaves the round's findings unknown
        f_cold = ex.submit(_saved_or, st, state, progress, "cold_review",
                           lambda: cold() or cold())
        swept, cold_after = f_sweep.result(), f_cold.result()
    if cold_after is None:
        st.say("review: WARNING: the cold review after the edits failed twice; "
               "this round's open findings are unknown")
        cold_after = failed_cold()
    return swept, cold_after


def _review_record(st, result, plist, planned, swept, cold_after, report, u0):
    """The round's review.json record."""
    u1 = st.d.client.usage_here()
    return {
        "step1": {"verdict": result.verdict, "case_map_notes": result.case_map_notes,
                   "findings_list": [s.model_dump() for s in result.findings_list],
                   "ledger": plist,
                   "hybrid": st.hybrid,
                   "stances_missing": st.stances_missing,
                   "findings": [f.model_dump() for f in result.findings],
                   "plan": [{"id": p.finding.id,
                             "action": p.action.model_dump() if p.action else None,
                             "fallback_used": p.fallback_used, "size": p.size,
                             "status": p.status, "reason": p.reason,
                             "permission": p.permission,
                             "failure_log": p.failure_log}
                            for p in planned]},
        "edits": st.edits,
        "gate_checks": st.gate_checks,
        "cold_readings": st.cold_readings,
        "sweep": swept,
        "cold_review": cold_after.model_dump(),
        "report": report,
        "usage": {k: (u1.get(k, 0) - u0.get(k, 0)) for k in u1
                  if isinstance(u1.get(k), (int, float))},
    }


def _record_dead_ends(st, planned):
    """The round's edits the permission check refused, or whose unit failed
    (with no alternative committed for the finding): `DEAD_END_CAP` rounds of
    the same edit and it is recorded, not tried again."""
    fixed = {p.finding.id for p in planned if p.status == "committed"}
    for p in planned:
        if p.action is None or p.finding.id in fixed:
            continue
        if p.status == "carry_over" and (p.reason or "").startswith("internal error"):
            continue                         # a bug, not a dead end (ruling Q1)
        if p.deferred:
            continue                         # never ran: not a dead end (D-171)
        if p.status == "carry_over" or (p.status == "refused"
                                        and p.reason.startswith("permission refused")):
            st.history.dead_ends.setdefault(edit_sig(p.action), []).append(
                (st.history.round, _trunc(p.reason, 200)))


def _round_record(st, planned, report):
    """One round, as the next editing review reads it (`earlier_rounds_text`)."""
    why = {p.finding.id: p.finding.why_it_misleads for p in planned}
    return {"round": st.history.round,
            "findings": [{**{k: r.get(k, "") for k in ("id", "severity", "category", "items",
                                                         "action", "outcome", "reason",
                                                         "amendment")},
                          "why": why.get(r["id"], "")} for r in report["step1"]],
            "committed": len(st.edits)}


def confirmed_open(res, cold_conf):
    """The cold review's findings after round k that its confirmation
    (`confirm_last_cold`) found real and critical or major (the confirmers'
    severity: they rate every finding afresh, D-176)."""
    cold = cold_of(res["review"])
    cm = ("critical", "major")
    return [f for f in (cold.findings if cold else [])
            if (cold_conf.get(f.id) or {}).get("real")
            and (cold_conf[f.id].get("severity") or f.severity) in cm]


def review_rounds(d, document, qc_report, *, rounds=ROUNDS, out=None, resume=False,
                  key="", log=print, plan_from=None, **kw):
    """The review run again on its own output (D-55), at most
    `rounds` times. Round k+1 reads round k's reviewed case, with round k's
    sweep as its pipeline findings, round k's cold review after the edits
    as its own cold review (the same Part A read of the same text), and what
    earlier rounds did (`History`: the edits, the findings left unedited
    and why, the moves no round may undo, the rewrite counts, the plan
    entries the review replaced, the total impact budget). The rounds end
    at the cap, or after a round that leaves no open critical or major
    finding (`settled`, D-216); nothing else ends them early (D-173). With
    `out`, each round's record and
    checkpoint go to out/round-k/ (`resume` continues from them). Returns
    the result of the last round with every round's record: "rounds" (one
    row each), "stopped", "earlier_rounds" (their full records) and every
    edit."""
    history = History(of=rounds)
    doc, qc, cold, results, table, stopped = document, qc_report, None, [], [], None
    cold_conf, conf_usage, confs, histories, rechecks = {}, [], [], [], []
    for k in range(1, rounds + 1):
        history.round = k
        log(f"=== review round {k} (at most {rounds}) ===")
        progress = None
        if out is not None:
            rdir = Path(out) / f"round-{k}"
            rdir.mkdir(parents=True, exist_ok=True)
            rkey = hashlib.sha256(f"{key}\n{k}\n{strip_for_cold(doc)}".encode()).hexdigest()[:16]
            progress = Progress(rdir, rkey, resume=resume, log=log)
        done = progress.state.get("round_done") if progress else None
        if done:
            res, history = done["res"], done["history"]
            history.of = rounds              # a resume may give a different cap
            restore_decoration(d, done["snap"], history)
            d.restore_judgments(done["judged"])
            log(f"review round {k}: reused from saved progress")
        else:
            res = review_decoration(d, doc, qc, log=log, progress=progress,
                                    plan_from=plan_from if k == 1 else None,
                                    history=history, cold=cold, **kw)
            if "next_document" not in res:          # skipped, or the review call failed
                results.append(res)
                stopped = (res["review"].get("error") or res["review"].get("skipped")
                           or "no review")
                break
            if progress:
                progress.put_state("round_done", {"res": res, "history": history,
                                                  "snap": d.snapshot(), "judged": d.judged})
        results.append(res)
        # the cold read's critical and major findings, confirmed (Q34): the
        # rounds table's count; the last round's are the outsider file's
        u0 = d.client.usage_here()
        cold_conf = confirm_last_cold(d, res, progress, log=log)
        confs.append(cold_conf)
        # whether the round's own edits worked: the edit gate's verdicts
        # (D-184, D-185), read by the ledger; what the round's report says
        # of them, and what the next round's reviewer is told
        rechecks.append(gate_verdicts(res))
        label_edits(res, history, k,
                    _ledger(document, qc_report, results, k, confs, rechecks))
        conf_usage.append(_usage_delta(u0, d.client.usage_here()))
        if out is not None:
            for name, text in output_files(res["document"], res["review"], res["qc_report"],
                                           res.get("markdown"), round_no=k).items():
                (Path(out) / f"round-{k}" / name).write_text(text)
        histories.append(copy.deepcopy(history))     # as round k left it
        table.append({**round_row(k, res, history, d.hyp_id),
                      "confirmed_open": len(confirmed_open(res, cold_conf))})
        log(f"review round {k}: {table[-1]['committed']} edit(s) committed, "
            f"{table[-1]['open_critical_major']} critical/major left in the cold review "
            f"({table[-1]['confirmed_open']} confirmed), "
            f"{table[-1]['total_shift_bits']:.2f} bits moved in all")
        stopped = f"the round cap ({rounds})"
        if k < rounds and settled(res, _ledger(
                document, qc_report, results, k, confs, rechecks,
                edited={item_label(kind, ref) for kind, ref in history.edited})):
            stopped = f"round {k} left no open critical or major finding"
            break
        doc = res["next_document"]
        qc = {"final": (res["review"].get("sweep") or {}).get("final") or {}}
        cold = cold_of(res["review"])   # a failed one: the next round reads afresh
    log(f"review: stopped after round {len(results)} — {stopped}")
    last = results[-1]
    if "next_document" not in last:
        return last
    return _close_review(d, document, qc_report, results, table, histories, stopped,
                         confs, sum_usage(conf_usage), log, progress, rechecks)


def open_counts(ledger):
    """What a round's case still carries, by its ledger (D-180), gravest
    first: (open critical, open major, critical or major that are disputed
    or not judged, open with no impact given, open minor). Open: unresolved,
    or not re-checked: only the shipped round's are re-checked (D-182), and
    a finding nobody edited, with a text near it changed, is most likely
    still there."""
    recs = ledger["records"]
    open_ = ("unresolved", "not_rechecked")

    def n(statuses, *impacts):
        return sum(r["status"] in statuses and r["impact"] in impacts for r in recs)
    return (n(open_, "critical"), n(open_, "major"),
            n(("disputed", "not_judged"), "critical", "major"),
            n(open_, None), n(open_, "minor"))


def settled(res, ledger):
    """Whether a round ends the review (D-216): its cold read after the
    edits gave an answer, and its ledger leaves no open critical and no
    open major finding (`open_counts`: unresolved or not re-checked;
    disputed ones do not count). No finding is matched across rounds: the
    count is of the case this round left."""
    c = open_counts(ledger)
    return cold_of(res["review"]) is not None and c[0] == 0 and c[1] == 0


def best_round(results, ledgers):
    """The index of the round whose case ships (D-174, D-180): the least
    left open by its ledger (`open_counts`), ties to the earlier round. The
    ledger counts every judgment that applies to a round's texts, a later
    round's reading of an unchanged text included, so one lucky reading
    does not pick the case. A round whose cold read failed knows none of
    its own findings: it ships only when every round's did."""
    known = [i for i, r in enumerate(results) if cold_of(r["review"]) is not None]
    return min(known or [len(results) - 1], key=lambda i: (open_counts(ledgers[i]), i))


def _usage_delta(u0, u1):
    return {k: (u1.get(k, 0) - u0.get(k, 0)) for k in u1
            if isinstance(u1.get(k), (int, float))}


def _grader(d, doc, progress, log):
    """`grade_issues` on the reviewed `doc`, each grade saved in the last
    round's `progress` under the issue's identity: a resume makes no call."""
    saved = dict((progress.state.get("graded") if progress else None) or {})

    def grade(todo):
        new = [x for x in todo if issues.identity(x) not in saved]
        if new:
            grade_issues(d, strip_for_cold(doc), new, log, workers=d.workers)
            saved.update({issues.identity(x): x["severity"] for x in new if x.get("severity")})
            if progress is not None:
                progress.put_state("graded", saved)
        for x in todo:
            if not x.get("severity") and issues.identity(x) in saved:
                x["severity"] = saved[issues.identity(x)]
                x.setdefault("review", {})["graded"] = x["severity"]
    return grade


def _close_review(d, document, qc_report, results, table, histories, stopped, confs,
                  conf_usage, log, progress=None, rechecks=None):
    """After the last round (each round's cold read confirmed, its edits
    judged at the edit gate): the BEST round's case ships
    (`best_round`: by each round's ledger, D-180), with that round's edits,
    report and cold read; its other findings an edit left unjudged are
    re-checked (`recheck_shipped`, D-182); every round's record is joined
    into one, and the ledger and the outsider issues file built, the
    findings no judgment graded graded (D-143). `histories`: the review's
    history as each round left it; `confs`: each round's cold-read
    confirmation; `rechecks`: each round's re-checks; `conf_usage`: what
    every confirmation cost before this."""
    rechecks = [list(x) for x in rechecks or [[] for _ in results]]

    def ledger_of(k, **more):
        return _ledger(document, qc_report, results, k, confs, rechecks, edited={
            item_label(kind, ref) for kind, ref in histories[k - 1].edited}, **more)
    ledgers = [ledger_of(k) for k in range(1, len(results) + 1)]
    for row, led in zip(table, ledgers):
        c = open_counts(led)
        row["open"] = {"critical": c[0], "major": c[1], "unsettled": c[2]}
    b = best_round(results, ledgers)
    last, history, cold_conf = results[b], histories[b], confs[b]
    if b < len(results) - 1:
        mine, final = table[b]["open"], table[-1]["open"]
        log(f"review: shipping round {b + 1}'s case — the least left open by the ledger "
            f"({mine['critical']} critical and {mine['major']} major unresolved, against "
            f"{final['critical']} and {final['major']} after round {len(results)})")
    u0 = d.client.usage_here()
    rechecks[b] += recheck_shipped(d, last["next_document"], ledgers[b], progress, log)
    conf_usage = sum_usage([conf_usage, _usage_delta(u0, d.client.usage_here())])
    review = {**last["review"], "edits": history.edits, "rounds": table, "stopped": stopped,
              "plan_entries": history.plan_edits, "shipped_round": b + 1,
              "earlier_rounds": [r["review"] for r in results[:b]],
              "later_rounds": [r["review"] for r in results[b + 1:]],
              "last_cold_confirmation": cold_conf}
    qc_out = dict(qc_report or {})
    # the review of the whole structure: the last round's report
    qc_out["final_report"] = last["qc_report"].get("round_report")
    qc_out["review"] = {**(last["qc_report"].get("review") or {}),
                        "rounds": len(results), "shipped_round": b + 1, "stopped": stopped,
                        "committed": sum(r["committed"] for r in table),
                        "usage": sum_usage([*(r["review"]["usage"] for r in results),
                                             conf_usage])}
    review["usage"] = qc_out["review"]["usage"]
    # the last sweep's failed judge calls: the report's, never issues
    last_final = (last["review"].get("sweep") or {}).get("final") or {}
    qc_out["judge_failures"] = (last_final.get("judge_failures")
                                or sweep_judge_failures(last_final))
    if qc_out["judge_failures"]:
        log("review: WARNING: judge call(s) failed in the closing sweep, not judged: "
            + "; ".join(f"{k} {', '.join(x['item'] for x in v)}"
                        for k, v in qc_out["judge_failures"].items()))
    try:
        # every finding of every round, one record per defect (D-175); the
        # outsider issues file is built from it (D-177)
        ledger = ledger_of(b + 1, grade=_grader(d, last["document"], progress, log),
                           plan_notes=getattr(d.topic, "slot_notes", None))
        counts, _listed = review_issues.changes(
            history.edits, review_issues.Reader(last["document"]).items.ev_of)
        review["final_issues"] = review_ledger.issues_file(
            ledger, changes={**counts, "note": review_issues.CHANGES_NOTE})
        review["ledger"] = ledger
    except Exception as e:  # noqa: BLE001 — the outsider file never fails a review
        errors.internal(e, "the outsider issues file")   # a bug raises when strict
        log(f"review: the outsider issues file failed: {e!r}")
        review["final_issues_error"] = repr(e)
    md = [f"# Whole-graph review: {len(results)} round(s)", "",
          f"Stopped: {stopped}", "", f"Shipped: round {b + 1}'s case", "",
          *rounds_table_md(table), ""]
    for k, r in enumerate(results, 1):
        md += [f"# Round {k}", "", r.get("markdown") or ""]
    return {"document": last["document"], "pre_review_document": document, "review": review,
            "qc_report": qc_out, "markdown": "\n".join(md)}


def _ledger(document, qc_report, results, k, confs, rechecks, edited=(), **more):
    """Round k's ledger: every finding that applies to the case it left."""
    return review_ledger.build(
        [document, *[r["next_document"] for r in results]], [r["review"] for r in results],
        k, confs, sweep_final=(results[k - 1]["review"].get("sweep") or {}).get("final"),
        pre_final=(qc_report or {}).get("final"), edited=edited, rechecks=rechecks, **more)


def _recheck(d, doc, recs, log, what):
    """Ledger records put to the confirmers on `doc`, the WHOLE case as it
    now stands (the system prompt): one finding a call, in parallel
    (`confirm_findings`), never a whole reading. A finding no reading made
    on this text is told so, with its items as they now stand (the message;
    D-181). Judged gone, a finding is fixed; judged real, it stays open.
    Returns [{"finding", "conf"}]; `what` names them in the log."""
    todo = [r["finding"] for r in recs]
    if not todo:
        return []

    def read_here(r):
        return any(j["kind"] == "reading" and j["on_shipped_text"] for j in r["judgments"])
    now = review_ledger.Version(doc)
    d.ctx("review:recheck")
    fs = [ColdReviewFinding(id=f"R{n}", severity=f.get("severity") or "major",
                            category=f.get("category") or "other",
                            items=list(f.get("items") or []), quote=f.get("quote") or "",
                            why_it_misleads=f.get("why_it_misleads") or "")
          for n, f in enumerate(todo, 1)]
    got = confirm_findings(ReviewState(d=d, doc=doc, log=log), strip_for_cold(doc), fs,
                           workers=d.workers, only=True,
                           note={x.id: recheck_note(now.texts_of(r["finding"]))
                                 for x, r in zip(fs, recs) if not read_here(r)})
    out = [{"finding": f, "conf": got[x.id]} for f, x in zip(todo, fs)]
    lost = sum(not x["conf"]["verdicts"] for x in out)
    log(f"review: re-checked {what}: {len(out)} finding(s), "
        f"{sum(bool(x['conf']['real']) for x in out)} still found"
        + (f", {lost} with no verdict (the calls failed)" if lost else ""))
    return out


def gate_verdicts(res):
    """A round's edit-gate verdicts as the ledger reads a re-check (D-185):
    [{"finding", "conf", "at": "gate", "stands"}], and each minor problem a
    kept edit made (`"made_for"`: the finding the edit fixed, D-187), a
    finding of its own for the ledger to record. `stands`: the finding's
    purview in the round's final case is the one the gate judged (D-181),
    so the verdict is a judgment of that case; a later edit of the round
    changed something otherwise. No call: the round makes no re-check of
    its own."""
    final = review_ledger.Version(res["next_document"])
    found = {f["id"]: f for f in res["review"]["step1"]["findings"]}
    out = []
    for g in res["review"].get("gate_checks") or []:
        base = found.get(g.get("of") or g["finding"])
        if base is None or (g.get("of") and not g.get("kept")):
            continue
        f = base
        if g.get("kept"):
            # a minor problem a kept edit made (D-187): a finding of its own,
            # on the edit's items, in the confirmers' words
            why = next((v["reason"] for v in g["conf"]["verdicts"]
                        if v.get("real") and v.get("reason")), g["feared"])
            f = {"id": g["finding"], "severity": "minor", "category": "other", "quote": "",
                 "items": list(g.get("items") or base["items"]), "why_it_misleads": why}
        out.append({"finding": f, "conf": g["conf"], "at": "gate",
                    "stands": g["purview"] == final.purview_key(base),
                    **({"made_for": g["of"]} if g.get("kept") else {})})
    return out


def label_edits(res, history, k, ledger):
    """Whether each of round k's committed edits worked, by the round's
    ledger with its edit gate's verdicts in (D-182, D-185): "fixed" when
    the finding is closed there (the gate, or the confirmers on the cold
    reading, judged it gone), "persisting" when it stands (the gate left a
    partial fix; the cold reading or a check still finds it), "committed"
    when nothing judged it on the new text (the gate's calls failed twice).
    Set in place on the round's report rows and on what the next round's
    reviewer is told (`history.rounds`); the round's markdown is written
    again."""
    # with no record of its own (a finding that names no item: a setting
    # edit), an edit's label is the gate's verdict itself
    gate = {g["finding"]: g["conf"] for g in res["review"].get("gate_checks") or []}
    said = {i: "persisting" if c["real"] else "fixed" for i, c in gate.items() if c["verdicts"]}
    still = {i for i, c in gate.items() if c["real"]}
    for r in ledger["records"]:
        for a in r["attempts"]:
            if a["round"] == k and a["fix"] == "edited":
                # (a partial fix a later edit of the round has since touched
                # is still the gate's "still there")
                said[a["finding"]] = (
                    "fixed" if r["status"] in review_ledger.CLOSED else
                    "persisting" if r["status"] in ("unresolved", "disputed")
                    or a["finding"] in still else "committed")
    report, told = res["review"]["report"], history.rounds[-1]
    assert told["round"] == k, (told["round"], k)
    for row, f in zip(report["step1"], told["findings"], strict=True):
        if row["status"] == "committed":
            row["outcome"] = f["outcome"] = said.get(row["id"], "committed")
    res["qc_report"]["round_report"] = report
    res["markdown"] = render_md(res["review"], report)


def recheck_shipped(d, doc, ledger, progress=None, log=print):
    """The shipped case's re-check (D-182), once, after the round is
    chosen: every finding of its ledger still not re-checked (anything in
    its purview changed by an edit, D-181, and no reading, check or
    re-check has judged it since) is put to the confirmers on `doc`, the
    shipped case (`_recheck`); so is a reading's finding left not judged
    (its confirmation or re-check gave no verdict twice): one more try,
    some rounds later. A check's own failed judge call is not theirs to
    judge. Returns [{"finding", "conf"}]; saved in `progress` (the last
    round's) with the round it was made for."""
    k = ledger["shipped_round"]
    saved = progress.state.get("rechecked_shipped") if progress is not None else None
    if saved and saved["round"] == k:
        log("review: the shipped case's re-check reused from saved progress")
        return saved["found"]
    out = _recheck(d, doc, [r for r in ledger["records"] if r.get("finding")
                            and r["status"] in ("not_rechecked", "not_judged")], log,
                   f"round {k}'s case, the one that ships")
    if progress is not None:
        progress.put_state("rechecked_shipped", {"round": k, "found": out})
    return out


def confirm_last_cold(d, res, progress=None, log=print):
    """A round's cold review's findings, every one (D-176), confirmed as
    the review's step 1 confirms (`confirm_findings`: two judgments, a third
    on a split, the majority's severity): the rounds table counts the
    confirmed critical and major ones (Q34), and the shipped round's feed
    the outsider issues file (D-74). Returns {cold id: record}; saved in
    the round's progress."""
    if progress is not None and "cold_confirmed" in progress.state:
        log("review: the cold review's confirmation reused from saved progress")
        return progress.state["cold_confirmed"]
    cold = cold_of(res["review"])
    todo = list(cold.findings) if cold else []
    out = {}
    if todo:
        d.ctx("review:confirm-cold")
        ctx = ReviewState(d=d, doc=res["next_document"], log=log)
        out = confirm_findings(ctx, strip_for_cold(res["next_document"]), todo,
                               workers=d.workers, only=True)
        log(f"review: the cold review's {len(todo)} finding(s): "
            f"{sum(c['real'] for c in out.values())} confirmed")
    if progress is not None:
        progress.put_state("cold_confirmed", out)
    return out


def complete_stances(st, result, document, plist, leg):
    """Every ledger entry needs an endorse-or-dismiss stance (a ruling the
    rubric states and code now checks): entries the review left out get ONE
    follow-up call; whatever is still missing is returned and recorded."""
    given = {s.ref for s in result.findings_list}
    missing = [p for p in plist if p["ref"] not in given]
    if not missing:
        return []
    extra = st.d.try_("review stances", lambda: st.client.structured(
        kind="review_stances", schema=StanceList, system=review_system(),
        user=(review_message(document, plist, leg, earlier_rounds_text(st.history))
              + "\n\nNO STANCE YET — you gave no stance on these automated findings; "
                "return endorse or dismiss, with a severity and a reason, for each:\n"
              + findings_list_text(missing)
              + "\n\nReturn only `findings_list` (ref, stance, severity, reason) for "
                "these; the "
                "OUTPUT block's other fields do not apply to this call.")))
    want = {p["ref"] for p in missing}
    if extra is not None:
        result.findings_list += [s for s in extra.findings_list if s.ref in want]
    left = sorted(want - {s.ref for s in result.findings_list},
                  key=lambda r: int(r[1:]))
    if left:
        st.say(f"review: still no stance on {', '.join(left)} after one follow-up")
    return left


def _report_only(st, document, qc_report, plist, result, u0):
    """`report_only` (spec §2; the runner's `run.end =
    "stage3.round1.review"`): step 1 alone — the review's verdict,
    stances and findings with the actions it WOULD take, pre-screened for
    legality but never staged; no permission check, no sweep, no cold
    review after edits. The document is returned unchanged."""
    _units, planned = prescreen(st, result)
    u1 = st.d.client.usage_here()
    review = {
        "report_only": True,
        "step1": {"verdict": result.verdict, "case_map_notes": result.case_map_notes,
                   "findings_list": [s.model_dump() for s in result.findings_list],
                   "ledger": plist,
                   "hybrid": st.hybrid,
                   "stances_missing": st.stances_missing,
                   "findings": [f.model_dump() for f in result.findings],
                   "plan": [{"id": p.finding.id,
                             "action": p.action.model_dump() if p.action else None,
                             "fallback_used": p.fallback_used, "size": p.size,
                             "would_be": p.status, "reason": p.reason}
                            for p in planned]},
        "usage": {k: (u1.get(k, 0) - u0.get(k, 0)) for k in u1
                  if isinstance(u1.get(k), (int, float))},
    }
    qc_out = dict(qc_report or {})
    qc_out["review"] = {"report_only": True, "usage": review["usage"],
                        "step1_verdict": result.verdict,
                        "findings": severity_counts(result.findings)}
    lines = ["# Whole-graph review (report only)", "",
             f"Verdict: **{result.verdict}** · {counts_text(result.findings)}", "",
             "## Branches", "", result.case_map_notes or "-", "", "## Findings", ""]
    for f in result.findings:
        a = f.action
        band = f" → {a.to_band}" if a.to_band else ""
        act = f"{a.type} {list(a.items)}{band}" if a.type else "-"
        cn = confirmation_note(st, f.id)
        lines.append(f"- **{f.id}** ({f.severity}, {f.category}) [{', '.join(f.items)}]"
                     + (f" {{{cn}}}" if cn else "")
                     + f": {f.why_it_misleads} — quoted: \"{f.quote}\" — would do: {act}")
    lines += ["", "## Stances on the pipeline's findings", ""]
    lines += [f"- {s.ref}: {s.stance} — {s.reason}" for s in result.findings_list] or ["- none"]
    st.say(f"review (report only): verdict {result.verdict}, {counts_text(result.findings)}")
    return {"document": document, "pre_review_document": document, "review": review,
            "qc_report": qc_out, "markdown": "\n".join(lines) + "\n"}
