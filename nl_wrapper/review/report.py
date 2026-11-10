"""The review's report: one round's record, the markdown, the summaries of
what still stands, and the review's file names."""
import json

from .. import causal_graph, contracts, review_issues
from .. import layout as L
from ..util import natural_key
from .catalogue import RECORD_ONLY_CATEGORIES
from .hybrid import COLD_FAILED, confirmation_note
from .ledger import counts_text, item_label, severity_counts, split_md
from .legality import norm_item


def _items_of_unresolved(final):
    from ..document import unresolved_items
    return {k: v for k, v in unresolved_items(final or {}).items()}


def round_report(st, planned, pre_final, swept, cold):
    """The round's report: the sweep and the cold review after the edits,
    against the state the round started from."""
    pre = _items_of_unresolved(pre_final)
    post = _items_of_unresolved(swept.get("final"))
    by_design, regress, spill, persist = {}, {}, {}, {}
    for item, lines in post.items():
        design = [ln for ln in lines if ln.startswith("band_words") and item in st.fitted]
        rest = [ln for ln in lines if ln not in design]
        if design:
            by_design[item] = design
        if not rest:
            continue
        if item in pre:
            persist[item] = rest
        elif item in st.edited:
            regress[item] = rest
        else:
            spill[item] = rest
    cleared = {item: lines for item, lines in pre.items() if item not in post}
    cold_items = {}
    for f in cold.findings:
        for i in f.items:
            cold_items.setdefault(norm_item(i), set()).add(f.category)
    r1 = []
    for p in planned:
        f = p.finding
        # the cold read spells links "n5→n3" (D-161)
        persists = any(f.category in cold_items.get(norm_item(i), ()) for i in f.items)
        # a failed cold read can't say whether a committed edit fixed it
        state = (p.status if cold.verdict == COLD_FAILED else
                 "fixed" if p.status == "committed" and not persists else
                 "persisting" if p.status == "committed" else
                 p.status)
        r1.append({"id": f.id, "severity": f.severity, "category": f.category,
                   "items": list(f.items), "action": p.action.type if p.action else None,
                   "status": p.status, "outcome": state, "reason": p.reason,
                   # a refusal's suggested change, for the next round (D-163)
                   "amendment": p.amendment if p.status == "refused" else "",
                   "confirmation": confirmation_note(st, f.id)})
    agree = sorted({i for i in cold_items} & {item_label(k, r) for k, r in post})

    def lab(d_):
        return {item_label(k, r): v for (k, r), v in d_.items()}
    open_cm = [f for f in cold.findings if f.severity in ("critical", "major")]
    issues = len(open_cm) + sum(len(v) for v in persist.values()) + \
        sum(len(v) for v in regress.values()) + sum(len(v) for v in spill.values())
    return {"verdict": cold.verdict, "issues": issues,
            "step1": r1, "regressions": lab(regress), "spill_over": lab(spill),
            "persisting": lab(persist), "cleared": lab(cleared),
            "band_words_left_by_design": lab(by_design),
            "agreement": agree,
            # how often the advisory categories are raised (insinuation:
            # decides whether add_edge at the hypothesis is ever allowed)
            "advisory": {cat: {"review": len({p.finding.id for p in planned
                                              if (p.finding.category or "").lower() == cat}),
                               "cold_review": sum((f.category or "").lower() == cat
                                                  for f in cold.findings)}
                         for cat in RECORD_ONLY_CATEGORIES},
            "proposals": [{"id": p.finding.id, "action": p.action.type,
                           "items": list(p.action.items), "legal": p.reason == "legal proposal",
                           "note": p.reason, "also_resolves": list(p.action.also_resolves)}
                          for p in planned if p.status == "proposal"]}


def render_md(review, report):
    r = review["step1"]
    lines = ["# Whole-graph review", "",
             f"Review verdict: **{r['verdict']}** · the cold review's after the edits: "
             f"**{report['verdict']}** · issues: {report['issues']}", "",
             f"## Findings ({counts_text(report['step1'])})", ""]
    lines += split_md(report["step1"], lambda x: (
        f"- **{x['id']}** ({x['severity']}, {x['category']}) "
        f"[{', '.join(x['items'])}]"
        + (f" {{{x['confirmation']}}}" if x.get("confirmation") else "")
        + f" — {x['action'] or 'record'}: "
        f"{x['outcome']}{(' — ' + x['reason']) if x['reason'] else ''}"))
    for title, key in (("Regressions (edited items, newly flagged)", "regressions"),
                       ("Spill-over (untouched items, newly flagged)", "spill_over"),
                       ("Persisting", "persisting"),
                       ("Band words left by design after a number fit",
                        "band_words_left_by_design")):
        lines += ["", f"## {title}", ""]
        lines += [f"- {k}: " + "; ".join(v) for k, v in report[key].items()] or ["- none"]
    after = review["cold_review"]["findings"]
    lines += ["", f"## The cold review after the edits ({counts_text(after)})", ""]
    lines += split_md(after, lambda f: f"- **{f['id']}** ({f['severity']}, {f['category']}) "
                                       f"[{', '.join(f['items'])}]: {f['why_it_misleads']}")
    lines += ["", "## Model edits carried out (the hypothesis at full reveal)", ""]
    lines += [f"- {', '.join(e['findings'])}: "
              + ", ".join(f"{a['type']} {a['items']}" for a in e["actions"])
              + f" — {e['impact']['hypothesis_full_reveal'][0]:.3f} → "
              f"{e['impact']['hypothesis_full_reveal'][1]:.3f} "
              f"({e['impact']['shift_bits']:.2f} bits; the review so far "
              f"{e['impact']['round_shift_bits']:.2f})"
              for e in review.get("edits") or [] if e.get("impact")] or ["- none"]
    lines += ["", "## Advisory categories (recorded, never edited)", ""]
    lines += [f"- {cat}: {n['review']} in the review, {n['cold_review']} in the cold review "
              f"after the edits" for cat, n in report.get("advisory", {}).items()]
    lines += ["", "## Structure proposals", ""]
    lines += [f"- {x['id']}: {x['action']} {x['items']} — {x['note']}"
              for x in report["proposals"]] or ["- none"]
    return "\n".join(lines) + "\n"


def annotate_document(doc, st, report, cold):
    """Add metadata.review, per-item review_edited and the cold review's
    findings as `review:` lines to the document."""
    j = json.loads(doc)
    h = st.history
    j.setdefault("metadata", {})["review"] = {
        "verdict": cold.verdict, "edits": h.edits or st.edits, "rounds": h.round,
        "plan_entries": h.plan_edits, "proposals": report["proposals"]}
    edge_items = {(e["source"], e["target"]): e for e in j.get("edges", [])}
    var_items = {v["id"]: v for v in j.get("variables", [])}
    evidence_edge = {v["evidence_for"]: edge_items.get((v["evidence_for"], v["id"]))
                     for v in j.get("variables", []) if v.get("evidence_for")}

    def target(kind, ref):
        return (var_items.get(ref) if kind == "node" else
                evidence_edge.get(ref) if kind == "evidence" else edge_items.get(tuple(ref)))
    for kind, ref in h.edited | st.edited:
        it = target(kind, ref)
        if it is not None:
            it.setdefault("metadata", {})["review_edited"] = True
    for f in cold.findings:
        for i in f.items:
            kind, ref = (("edge", tuple(i.split("->", 1))) if "->" in i else ("node", i))
            it = target(kind, ref)
            if it is not None:
                lines = it.setdefault("metadata", {}).setdefault("unresolved", [])
                lines.append(f"review: ({f.severity}, {f.category}) {f.why_it_misleads}")
    return json.dumps(j, indent=2, ensure_ascii=False) + "\n"


def sum_usage(usages):
    out = {}
    for u in usages:
        for k, v in (u or {}).items():
            if isinstance(v, (int, float)):
                out[k] = out.get(k, 0) + v
    return out


def round_row(k, res, history, hyp):
    review, rep = res["review"], res["qc_report"].get("round_report") or {}
    conf = ((review["step1"].get("hybrid") or {}).get("confirmation") or {})
    after = review["cold_review"]["findings"]
    h_end = None
    if history.h_start is not None:
        h_end = causal_graph.full_reveal_credence(
            causal_graph.graph_from_document(res["next_document"]), hyp)
    # minor findings are counted apart from the critical and major ones
    found, left = severity_counts(review["step1"]["findings"]), severity_counts(after)
    return {"round": k, "findings": found["critical_major"],
            "minor_findings": found["minor"],
            "confirmed": sum(bool(c.get("real")) for c in conf.values()),
            "not_confirmed": sum(not c.get("real") for c in conf.values()),
            "committed": len(review.get("edits") or []),
            "cold_verdict": review["cold_review"]["verdict"],
            "open_critical_major": left["critical_major"],
            "open_minor": left["minor"], "issues": rep.get("issues"),
            "total_shift_bits": (abs(causal_graph.logit2(h_end)
                                     - causal_graph.logit2(history.h_start))
                                 if h_end is not None else 0.0),
            "calls": (review.get("usage") or {}).get("calls"),
            "cost": (review.get("usage") or {}).get("cost")}


def rounds_table_md(table):
    out = ["| round | critical/major findings | minor findings | confirmed | committed "
           "| cold review verdict | critical/major left (confirmed) | minor left "
           "| issues | bits moved (total) | calls | cost |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        cost = f"${r['cost']:.2f}" if isinstance(r.get("cost"), (int, float)) else "-"
        left = str(r["open_critical_major"]) + (
            f" ({r['confirmed_open']})" if "confirmed_open" in r else "")
        out.append(f"| {r['round']} | {r['findings']} | {r.get('minor_findings', '-')} "
                   f"| {r['confirmed']} | {r['committed']} "
                   f"| {r['cold_verdict']} | {left} "
                   f"| {r.get('open_minor', '-')} | {r['issues']} "
                   f"| {r['total_shift_bits']:.2f} | {r['calls'] or '-'} | {cost} |")
    return out


#: the review's files: the reviewed graph, and our summary of every
#: finding still standing after it (review-summary.*; each round's own:
#: round-summary.*). Only the files an outsider is given carry "final":
#: final-graph.json, final-issues.json / .md, final-graph.png,
#: final-viewer.html (`review_issues`) # D-73
REVIEWED_FILE = L.REVIEWED_FILE


SUMMARY_FILES = L.SUMMARY_FILES


ROUND_SUMMARY_FILES = L.ROUND_SUMMARY_FILES


def review_summary(review, report):
    """Every finding still standing after the review (or after one round),
    from every source: the last cold review of the reviewed graph; the
    pipeline checks the sweep still flags (persisting, newly flagged on
    edited items, newly flagged elsewhere); the last round's findings not
    fixed (recorded, proposed, refused, over the limit, failed, or still
    raised by the cold review), each with its reason; the structure
    proposals."""
    report = report or {}
    cold = (review.get("cold_review") or {}).get("findings") or []
    not_fixed = [r for r in report.get("step1") or [] if r.get("outcome") != "fixed"]
    return {
        "verdict": report.get("verdict"),
        "issues": report.get("issues"),
        "edits_committed": len(review.get("edits") or []),
        # minor findings counted apart from the critical and major ones
        "counts": {"cold_review": severity_counts(cold),
                   "step1_not_fixed": severity_counts(not_fixed)},
        "cold_review": cold,
        "cold_confirmation": review.get("last_cold_confirmation") or {},
        "pipeline_checks": {k: report.get(k) or {}
                            for k in ("persisting", "regressions", "spill_over")},
        "step1_not_fixed": not_fixed,
        "structure_proposals": report.get("proposals") or [],
        "advisory": report.get("advisory") or {},
        "rounds": review.get("rounds") or [],
        "stopped": review.get("stopped"),
        **({"shipped_round": review["shipped_round"]} if review.get("shipped_round") else {}),
        "plan_entries": review.get("plan_entries") or {},
    }


def render_summary_md(s, title="Review summary: the findings still standing"):
    sev = {"critical": 0, "major": 1, "minor": 2}
    lines = [f"# {title}", "",
             f"Verdict (the shipped round's cold review): **{s['verdict']}** · "
             f"issues: {s['issues']} · edits committed: {s['edits_committed']}", ""]
    if s.get("rounds"):
        lines += ["## Rounds", "", f"Stopped: {s['stopped']}", "",
                  *([f"Shipped: round {s['shipped_round']}'s case (the fewest confirmed "
                     f"critical/major findings)", ""] if s.get("shipped_round") else []),
                  *rounds_table_md(s["rounds"]), ""]
        if s.get("plan_entries"):
            lines += [f"Plan entries replaced by the review: "
                      f"{', '.join(sorted(s['plan_entries'], key=natural_key))}", ""]
    lines += ["## The cold review of the shipped graph (rubric Part A, no pipeline "
              f"findings): {counts_text(s['cold_review'])}", ""]
    conf = s.get("cold_confirmation") or {}

    def confirmed(f):
        c = conf.get(f["id"])
        if not c:
            return ""
        n = sum(bool(v.get("real")) for v in c.get("verdicts") or [])
        return (f" {{confirmed {n} of {len(c.get('verdicts') or [])}"
                + (f", {c['severity_before']} → {c['severity']}"
                   if c.get("severity") != c.get("severity_before") else "") + "}"
                if c.get("real") else
                f" {{NOT confirmed: {n} of {len(c.get('verdicts') or [])} found it real}}")
    lines += split_md(sorted(s["cold_review"], key=lambda f: sev.get(f["severity"], 3)),
                      lambda f: f"- **{f['id']}** ({f['severity']}, {f['category']}) "
                                f"[{', '.join(f['items'])}]{confirmed(f)}: {f['why_it_misleads']}"
                                + (f" — quoted: \"{f['quote']}\"" if f.get("quote") else ""))
    for title, key in (("Pipeline checks still flagging (flagged before the review too)",
                        "persisting"),
                       ("Pipeline checks newly flagging items the review edited",
                        "regressions"),
                       ("Pipeline checks newly flagging items the review left alone",
                        "spill_over")):
        lines += ["", f"## {title}", ""]
        lines += [f"- {k}: " + "; ".join(v)
                  for k, v in s["pipeline_checks"][key].items()] or ["- none"]
    lines += ["", "## Findings of the last round not fixed: "
              f"{counts_text(s['step1_not_fixed'])}", ""]
    lines += split_md(sorted(s["step1_not_fixed"], key=lambda r: sev.get(r["severity"], 3)),
                      lambda r: f"- **{r['id']}** ({r['severity']}, {r['category']}) "
                                f"[{', '.join(r['items'])}] "
                                f"— {r['action'] or 'record'}: {r['outcome']}"
                                + (f" — {r['reason']}" if r.get("reason") else ""))
    lines += ["", "## Structure proposals (never carried out)", ""]
    lines += [f"- {x['id']}: {x['action']} {x['items']} — {x['note']}"
              for x in s["structure_proposals"]] or ["- none"]
    if s["advisory"]:
        lines += ["", "## Advisory categories (recorded, never edited)", ""]
        lines += [f"- {cat}: {n['review']} in the last review, {n['cold_review']} in the "
                  f"last cold review" for cat, n in s["advisory"].items()]
    return "\n".join(lines) + "\n"


def output_files(document, review, qc_report, markdown=None, *, round_no=None):
    """{file name: text} of the review's outputs (written by
    `write_outputs`, and per round by `review_rounds`): always
    the full record (review.json, review.md); after a review that ran its
    edits, the reviewed graph (`reviewed-graph.json`) and our summary of
    every finding still standing (review-summary.json / .md; for one round,
    `round_no`, round-summary.json / .md); after the last round, the
    outsider files final-graph.json and final-issues.json / .md
    (`review_issues`; their pictures: `review_issues.write_final_pictures`).
    The pipeline's own document and QC report are never replaced."""
    files = {L.REVIEW_FILE: json.dumps(
        contracts.stamped(review, contracts.REVIEW_FORMAT, contracts.REVIEW_VERSION),
        indent=2, default=str)}
    if markdown:
        files[L.REVIEW_MD] = markdown
    if review.get("report_only") or review.get("skipped") or review.get("error"):
        return files
    qc_report = qc_report or {}
    s = review_summary(review, qc_report.get("final_report")
                       or qc_report.get("round_report"))
    files[REVIEWED_FILE] = document
    if round_no is None:
        files[SUMMARY_FILES[0]] = json.dumps(s, indent=2, default=str)
        files[SUMMARY_FILES[1]] = render_summary_md(s)
        files.update(review_issues.final_files(document, review))
    else:
        files[ROUND_SUMMARY_FILES[0]] = json.dumps(s, indent=2, default=str)
        files[ROUND_SUMMARY_FILES[1]] = render_summary_md(
            s, title=f"Round {round_no}: the findings still standing")
    return files
