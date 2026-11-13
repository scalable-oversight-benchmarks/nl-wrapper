"""The issues file for outsiders (`nl-wrapper/issues`, version 1): what is
still wrong with a decorated graph, for someone running debates or judges
on it — not someone tuning the pipeline.

Shared by both writers: the pipeline (`pipeline_issues`, for the decorated
document) and the whole-graph review (which adds its own kinds to `KINDS`
and merges its findings through `identity`). The outsider files, named
"final" — only files an outsider is given carry the word:

    final-graph.json    the graph to use, items carrying `metadata.issues`
    final-issues.json   this format, for final-graph.json
    final-issues.md     its rendering (`render_md`)

`qc_report.json` stays the internal record.
"""
import json
import re

from . import catalogue
from . import layout as L
from .catalogue import EXCLUDED, GROUPS, KINDS, kind_of

FORMAT, VERSION = "nl-wrapper/issues", 2

#: the outsider file names (`write_final`; nl_wrapper.layout)
FINAL_GRAPH, FINAL_ISSUES, FINAL_ISSUES_MD = L.FINAL_GRAPH, L.FINAL_ISSUES, L.FINAL_ISSUES_MD

#: an issue's status (version 2, D-177): how the judgments on it stand.
#: The last two are meant to be empty when a review ends
STATUSES = {
    "unresolved": "A defect in the shipped text: the judgments on it agree (a check's "
                  "judgments, the review's confirmation, or a rule-based screen).",
    "disputed": "The judgments on it disagree: some call it a defect and some do not.",
    "not_rechecked": "Found on an earlier text. An edit changed that text since, and "
                     "nothing has judged the finding on the new one: it may be fixed or not.",
    "not_judged": "A judge call failed, so this text carries no verdict.",
}

#: an outsider's one line on a text a failed judge call left unjudged
NOT_JUDGED_NOTE = "A judge call failed; this text carries no verdict."

#: a status as a reader sees it (the files' keys keep their underscores)
STATUS_LABELS = {"not_rechecked": "not re-checked", "not_judged": "not judged"}


def status_label(status):
    return STATUS_LABELS.get(status, str(status).replace("_", " "))

#: how far an issue misleads (the review's severity, by what it means);
#: none (`null`) when no review graded it
IMPACTS = {
    "critical": "Wrong direction or contradiction: a judge would move the wrong way, or "
                "the case contradicts itself.",
    "major": "Wrong strength or false connection: a judge would get a strength badly "
             "wrong, or use a connection the model does not have.",
    "minor": "Does not change the conclusion: a real defect a careful judge can work "
             "around.",
}

#: why a pipeline issue is still open (`why_open`), by how the check treats
#: a confirmed finding
WHY_OPEN = {
    "repairs": "Stage 2's repairs ran out.",
    "final_pass": "Found by stage 2's last judgment, after its last repair: no repair "
                  "was left to fix it.",
    "measure_only": "Stage 2 measures this check and never repairs it; the whole-graph "
                    "review decides on it.",
    "advisory_only": "Stage 2 records cause order for the whole-graph review and never "
                     "repairs it.",
    "premise_only": "Stage 2 records unstated premises for the whole-graph review and "
                    "never repairs them.",
    "unwritten": "No text was written.",
}

# what each kind and check is: nl_wrapper.catalogue (these names stay)
_CHECK_KIND = catalogue.CHECK_KIND
_OBSERVATION_OTHERS = catalogue.OBSERVATION_OTHERS

_SEVERITY = ("critical", "major", "minor", None)
_STATUS_ORDER = tuple(STATUSES)


def _impact(issue):
    """An issue's impact: the outsider form's, or a finding's severity."""
    return issue.get("impact", issue.get("severity"))


def norm_item(i):
    """An item as findings name it, one spelling for a link: "n5→n3" and
    "n5-n3" read "n5->n3" (connected-1080's cold read wrote links with a
    hyphen, 2026-11-10). A hyphen joins a link only between two claim ids
    (each with a digit); a report id ("n16-ve") keeps its hyphen."""
    head, bar, link = str(i).replace("→", "->").replace(" ", "").rpartition("|")
    parts = link.split("-")
    if "->" not in link and len(parts) == 2 and all(any(c.isdigit() for c in x)
                                                     for x in parts):
        link = "->".join(parts)
    return head + bar + link


def identity(issue):
    """One defect's identity — its kind and the items it involves — under
    which the pipeline's and the review's findings merge into one issue."""
    return issue["kind"], tuple(sorted(i["id"] for i in issue["items"]))


def order(issues):
    """By status, then impact (the gravest first, the ungraded last), then
    group and kind; numbered I1, I2, … in that order, the order the file's
    rendering lists them in."""
    groups = list(GROUPS)

    def key(i):
        k = KINDS.get(i["kind"], ("", "soundness", "", True))
        return (_STATUS_ORDER.index(i["status"]) if i["status"] in _STATUS_ORDER else 9,
                _SEVERITY.index(_impact(i)) if _impact(i) in _SEVERITY else 3,
                groups.index(k[1]) if k[1] in groups else len(groups), i["kind"],
                identity(i)[1])
    out = sorted(issues, key=key)
    for n, i in enumerate(out, 1):
        i["id"] = f"I{n}"
    return out


# ── the document's items, as an issue names them ─────────────────────────

class Items:
    """The document's items by the ids an issue uses (claim `n7`, link
    `n10->n9`, gate `n4|n2->n3`, report `n9-ve`, part `n16->n17`), each
    with its current text — from the viewer's reading of the document
    (`viewer.prepare`)."""

    def __init__(self, data):
        self.d = data
        self.edge = {(e["source"], e["target"]): e for e in data["edges"].values()}
        self.gate = {(g["node"], g["target"]): (k, g) for k, g in data["gates"].items()}
        self.ev_of = {nid: n["evidence"] for nid, n in data["nodes"].items()
                      if n.get("evidence")}

    def claim(self, n):
        x = self.d["nodes"].get(n)
        return x and {"type": "claim", "id": n, "text": x.get("proposition") or ""}

    def pair(self, s, t):
        """A link s -> t, a gate's edge (gate, outcome) or a part's edge."""
        if (s, t) in self.edge:
            e = self.edge[(s, t)]
            return {"type": "link", "id": f"{s}->{t}", "source": s, "target": t,
                    "text": e.get("relation") or e.get("description") or ""}
        if (s, t) in self.gate:
            k, g = self.gate[(s, t)]
            return self.gate_item(k, g)
        c = self.d["conj"].get(f"{s}->{t}")
        if c:
            return {"type": "part", "id": f"{s}->{t}", "part": s, "whole": t,
                    "text": c.get("reason") or c.get("description") or ""}
        return None

    def gate_item(self, k, g):
        return {"type": "gate", "id": k, "gate": g["node"], "source": g["source"],
                "target": g["target"], "text": g.get("reason") or g.get("description") or ""}

    def gate_of(self, g, s, t):
        k = f"{g}|{s}->{t}"
        x = self.d["gates"].get(k)
        return x and self.gate_item(k, x)

    def report(self, claim):
        evid = self.ev_of.get(claim)
        v = evid and self.d["evidence"].get(evid)
        return v and {"type": "report", "id": evid, "claim": claim,
                      "text": " ".join(x for x in (v.get("observation"), v.get("reason")) if x)}


# ── one finding, in outsider words ────────────────────────────────────────

_INTERNAL = [(r"\s*;?\s*CONFIRMED \(\d of \d judgments\)", ""),
             (r"advisory \(for the whole-case review\):\s*", ""),
             (r"NOT confirmed\s*—\s*advisory only:\s*", ""),     # qc.ADVISORY_NOTE
             (r"\s*—\s*advisory only", ""), (r"NOT confirmed\s*—?\s*", ""),
             (r"\bproposition\b", "claim"), (r"\bthe edge's\b", "the link's"),
             (r"^\*\s*\w+:\s*", "")]


def _plain(s, ids=()):
    """A note in outsider words, capitalised unless it opens with an id."""
    s = " ".join(str(s or "").split())
    for pat, rep in _INTERNAL:
        s = re.sub(pat, rep, s)
    s = s.strip(" ;")
    first = re.match(r"[^\s:,;()']+", s)
    if not s or (first and first.group(0) in ids):
        return s
    return s[:1].upper() + s[1:]


def _judgments(f):
    t = f.get("tally") or ""
    m = re.search(r"(\d) of (\d) judgments", t or f.get("note") or "")
    if m:
        return f"{m.group(1)} of {m.group(2)}"
    v = f.get("votes") or {}
    if "coupled" in v:
        return f"{v['coupled']} of {sum(v.values())}"
    return None


def _bands(note):
    """(read as, the number's band) from a judge's note "… (powerful vs
    moderate)"."""
    m = re.search(r"\((\w+) vs (\w+)\)", note or "")
    return (m.group(1), m.group(2)) if m else (None, None)


MISFIT = {"not_necessary": "the whole can hold without it",
           "not_sufficient": "it can hold without the whole",
           "contradicts": "it contradicts the whole",
           "follows_whole": "it is a step that follows once the whole holds",
           "not_settled": "with every part as stated the whole is still open"}


def _isolation_lines(f, items, add, details):
    """An isolation finding's claims (`add`), its words at fault
    (`details`), and its summary, for `describe`."""
    held = f.get("held") or []
    bits = []
    for x in f.get("links") or []:
        add(items.claim(f["node"]))
        add(items.claim(x["other"]))
        verb = "cannot both hold with" if x.get("excludes") else "informs"
        bits.append(f"{f['node']} {verb} {x['other']}: {x.get('inference', '')}")
        if x.get("carrier"):
            details.append({"label": "Words at fault",
                            "text": f"{x['carrier']!r} in {x.get('carrier_in', f['node'])}"})
    return ("With " + ", ".join(held) + " known either way, " if held else "") + "; ".join(bits)


def _definition_lines(f, items, add):
    """A definition finding's whole and parts (`add`) and one line per
    misfit or overlap, for `describe`."""
    w = f.get("whole")
    add(items.claim(w))
    parts = []
    for m in f.get("misfits") or []:
        p = m.get("part")
        if p and p != "*":
            add(items.pair(p, w))
        parts.append(f"{'the parts together' if p == '*' else p}: "
                     f"{MISFIT.get(m.get('kind'), m.get('kind'))} — {m.get('note', '')}")
    for o in f.get("overlaps") or []:
        for p in o.get("parts") or []:
            add(items.pair(p, w))
        parts.append(f"{' and '.join(o.get('parts') or [])} are one fact: "
                     f"{o.get('carrier', '')}")
    return parts


def describe(check, f, items):
    """(items, summary, details) of one finding for an outsider."""
    ids = set(items.d["nodes"])
    its, details, summary = [], [], _plain(f.get("note") or "", ids)

    def add(x):
        if x and x["id"] not in {i["id"] for i in its}:
            its.append(x)
    s, t = f.get("source"), f.get("target")
    if check == "gate_text_gate" or (f.get("gate") and s and t):
        add(items.gate_of(f.get("gate"), s, t))
    elif s and t:
        add(items.pair(s, t))
    if check in ("edge_gate", "gate_text_gate", "evidence_gate", "credence_gate"):
        read, gold = _bands(f.get("note"))
        if read and gold:
            what = {"edge_gate": "link account", "gate_text_gate": "gate text",
                    "evidence_gate": "report", "credence_gate": "starting-credence text"}[check]
            summary = f"The {what} reads as {read}; the number behind it is {gold}."
            details += [{"label": "Number", "text": gold}, {"label": "Read as", "text": read}]
    if check in ("evidence_gate", "observation_gate", "dangling_observation") and f.get("node"):
        add(items.report(f["node"]))
    if check == "cluster_gate" and f.get("carrier"):
        a, b = (list(f.get("nodes") or []) + [None, None])[:2]
        summary = f"{a} and {b} share an unstated fact: {f['carrier']}"
        # the judge calls the two claims A and B
        why = re.sub(r"\bA's\b", f"{a}'s", re.sub(r"\bB's\b", f"{b}'s", f.get("note") or ""))
        details.append({"label": "Why it couples them", "text": _plain(why, ids)})
    if check == "isolation_gate":
        summary = _plain(_isolation_lines(f, items, add, details), ids)
    if check == "link_consistency_gate":
        for c in f.get("conflicts") or []:
            for a in c.get("pair") or []:
                add(items.pair(a, t))
            details.append({"label": "Opposed assumption",
                            "text": f"{c.get('fact', '')} — {c.get('note', '')}".strip(" —")})
    if check == "definition_gate":
        parts = _definition_lines(f, items, add)
        details += [{"label": "Misfit", "text": x} for x in parts]
        if parts:
            summary = _plain(f"{f.get('whole')}'s parts do not fit its rule: " + "; ".join(
                x.split(" — ")[0] for x in parts), ids)
    if check == "mechanism_gate":
        for k, label in (("nearby", "About a nearby fact"), ("missing", "No mechanism"),
                         ("setting", "Against the setting")):
            if f.get(k) and f.get(f"{k}_why"):
                details.append({"label": label, "text": f[f"{k}_why"]})
    if check == "restatement_gate" and f.get("presupposed"):
        summary = f"{t}'s wording takes for granted what {s} asserts."
        details.append({"label": "Words at fault", "text": f["presupposed"]})
    if check == "premise_gate":
        add(items.claim(t))
        for x in f.get("links") or []:
            add(items.pair(x.get("source"), t))
            details.append({"label": "Missing fact", "text": x.get("fact", "")})
    if check == "cause_order_gate":
        add(items.claim(t))
        for x in f.get("inversions") or []:
            for n in (x.get("weaker"), x.get("stronger")):
                add(items.pair(n, t))
    for key in ("node", "nodes", "offending", "whole", "same_as"):
        v = f.get(key)
        for n in (v if isinstance(v, list) else [v] if v else []):
            n = str(n)
            if n.endswith("/evidence"):
                add(items.report(n.split("/")[0]))
            else:
                add(items.claim(n))
    if s and t:
        add(items.claim(s))
        add(items.claim(t))
    return its, summary, details


def pipeline_findings(document, qc_report, graph=None, *, with_unconfirmed=False):
    """Stage 2's findings on a decorated document, from its QC report's
    `final` section, as the ledger and the issues file take them: {"issues":
    [finding], "graph", "hypothesis", "checked" (the kinds checked),
    "unconfirmed" (flags only one judgment raised)}. A finding: `kind`,
    `status` ("unresolved": confirmed and still in the text; "not_judged":
    its judge call failed; "unconfirmed", only `with_unconfirmed`: one
    judgment raised it), `items`, `summary`, `details`, `origin`,
    `judgments` (the tally) and `why_open`."""
    from .viewer import prepare
    data = prepare(document)
    items = Items(data)
    final = (json.loads(json.dumps(qc_report or {}, default=str)).get("final")) or {}
    out, checked, unconfirmed = [], set(), 0

    def issue(check, f, status, why=None):
        kind = kind_of(check, f if isinstance(f, dict) else None)
        if kind is None:
            return
        if isinstance(f, str):            # a bare id or "s->t"
            its = [x for x in ([items.pair(*f.split("->", 1))] if "->" in f
                               else [items.claim(f)]) if x]
            note = catalogue.bare_note(check)
            summary = note[0].upper() + note[1:] + "."
            details = []
        else:
            its, summary, details = describe(check, f, items)
        if not its:
            return
        x = {"kind": kind, "status": status, "severity": None, "items": its,
             "summary": summary, "details": details,
             "origin": {"stage": "pipeline", "check": check}}
        if why:
            x["why_open"] = WHY_OPEN[why]
        if isinstance(f, dict) and _judgments(f):
            x["judgments"] = _judgments(f)
        if isinstance(f, dict) and f.get("carried_over"):
            x["_carried_over"] = True     # stage 3's sweep kept an older verdict
        out.append(x)

    for check, v in final.items():
        if (check in EXCLUDED
                or check in ("coverage", "issues", "warnings", "unwritten",
                             "judge_failures", "final_pass", "sweep")):
            continue
        if isinstance(v, list):
            checked.add(kind_of(check))
            for f in v:
                issue(check, f, "unresolved", "repairs")
        elif isinstance(v, dict) and {"remaining", "advisory", "gate_errors"} & set(v):
            checked.add(kind_of(check))
            for f in v.get("remaining") or []:
                issue(check, f, "unresolved", "final_pass" if f.get("final_pass") else "repairs")
            for f in v.get("advisory") or []:
                if f.get("measure_only"):
                    issue(check, f, "unresolved", "measure_only")
                elif check == "cause_order_gate" and f.get("confirmed"):
                    issue(check, f, "unresolved", "advisory_only")
                elif check == "premise_gate" and f.get("confirmed"):
                    issue(check, f, "unresolved", "premise_only")
                else:
                    unconfirmed += 1
                    if with_unconfirmed:
                        issue(check, f, "unconfirmed")
    for group, ids in (final.get("unwritten") or {}).items():
        checked.add("missing_text")
        for ident in ids:
            issue("unwritten", ident if group != "evidence" else {"node": ident,
                  "note": "No report was ever written."}, "unresolved", "unwritten")
    # a judge call that still failed: the text carries no verdict (D-177)
    for check, rows in (final.get("judge_failures") or {}).items():
        for r in rows:
            n = len(out)
            issue(check, str(r.get("item") or ""), "not_judged")
            for x in out[n:]:
                x["summary"] = (f"The {KINDS.get(x['kind'], (x['kind'],))[0].lower()} check "
                                f"gave no verdict here.")
                x["why_open"] = NOT_JUDGED_NOTE
    checked.discard(None)
    return {"issues": out, "graph": graph or data.get("name"), "checked": checked,
            "unconfirmed": unconfirmed,
            "hypothesis": {"id": data.get("hypothesis"),
                           "text": (data["nodes"].get(data.get("hypothesis"))
                                    or {}).get("proposition")}}


def pipeline_issues(document, qc_report, graph=None):
    """The issues file (a dict) for a decorated document no review read:
    stage 2's confirmed findings left on the shipped text, and the texts a
    failed judge call left without a verdict. No impact is given: only the
    review grades."""
    p = pipeline_findings(document, qc_report, graph)
    return file_dict(p["issues"], document=None, produced_by="pipeline", graph=p["graph"],
                     hypothesis=p["hypothesis"], checked=p["checked"])


def _outsider(i):
    """A finding as the issues file gives it: what is wrong, where, how far
    it misleads and how the judgments stand; `note`, one plain line, where
    the status needs it. The rounds, tallies and fix history are the
    ledger's."""
    x = {"kind": i["kind"], "status": i["status"], "impact": _impact(i), "items": i["items"],
         "summary": i["summary"], "details": i.get("details") or []}
    note = i.get("note", i.get("why_open"))
    if note:
        x["note"] = note
    return x


def file_dict(issues, *, document, produced_by, graph, hypothesis, checked=(),
              changes=None, ledger=None):
    """An issues file around `issues` (findings or ledger records, given in
    the outsider form, ordered and numbered here): the kinds checked (every
    kind in `checked` listed, `found` 0 when clean), counts by status and by
    impact, and the definitions the file uses. `ledger`: the name of the
    ledger file holding each issue's history, when a review wrote one."""
    issues = order([_outsider(i) for i in issues])
    kinds = {}
    for k in sorted(set(checked) | {i["kind"] for i in issues}):
        title, group, desc, repaired = KINDS.get(k, (k.replace("_", " ").capitalize(),
                                                     "soundness", "", False))
        kinds[k] = {"title": title, "group": group, "description": desc,
                    "repaired": repaired, "found": sum(i["kind"] == k for i in issues)}
    out = {"format": FORMAT, "version": VERSION, "document": document,
           "produced_by": produced_by, "graph": graph, "hypothesis": hypothesis,
           "counts": {**{s: sum(i["status"] == s for i in issues) for s in STATUSES},
                      "by_impact": {s: n for s in _SEVERITY if s
                                    and (n := sum(i.get("impact") == s for i in issues))}},
           "statuses": dict(STATUSES), "impacts": dict(IMPACTS),
           "groups": {g: {"title": t, "description": d} for g, (t, d) in GROUPS.items()},
           "kinds": kinds, "issues": issues}
    if ledger:
        out["ledger"] = ledger
    if changes:
        out["changes"] = changes
    return out


def render_md(f):
    """The `.md` rendering of an issues file — adds nothing to it: one part
    per status, the gravest impact first."""
    c = f["counts"]
    lines = [f"# Issues: {f.get('graph')} ({f.get('document')})", "",
             f"Hypothesis: {(f.get('hypothesis') or {}).get('text')}", "",
             " · ".join(f"{c.get(s, 0)} {status_label(s)}" for s in f["statuses"])]
    if f.get("changes"):
        ch = f["changes"]
        lines += ["", "Changes: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in ch.items()
                                               if k != "note" and v)
                  + (f". {ch['note']}" if ch.get("note") else "")]
    if f.get("ledger"):
        lines += ["", f"Each issue's history (who raised it, the judgments, what was tried): "
                      f"{f['ledger']}."]
    short = {k: v.split(":")[0] for k, v in f["impacts"].items()}
    for s, what in f["statuses"].items():
        mine = [i for i in f["issues"] if i["status"] == s]
        if not mine:
            continue
        lines += ["", f"## {status_label(s).capitalize()} — {len(mine)}", "", what, ""]
        mine.sort(key=lambda i: _SEVERITY.index(i.get("impact")
                                                if i.get("impact") in _SEVERITY else None))
        for i in mine:
            lines.append(f"- **{i['id']}** · {short.get(i.get('impact'), 'Not graded')} · "
                         f"{f['kinds'][i['kind']]['title']} · "
                         f"{', '.join(x['id'] for x in i['items'])} — {i['summary']}")
            lines += [f"  - {x['id']}: \"{x.get('text', '')}\"" for x in i["items"]]
            lines += [f"  - {d['label']}: {d['text']}" for d in i.get("details") or []]
            if i.get("note"):
                lines.append(f"  - Note: {i['note']}")
    clean = [v["title"] for v in f["kinds"].values() if not v["found"]]
    if clean:
        lines += ["", f"Checked, none found: {', '.join(clean)}."]
    return "\n".join(lines) + "\n"


def item_issues(f):
    """{item id: [{"id", "kind", "status", "summary"}]} — what each document
    item carries as `metadata.issues`."""
    out = {}
    for i in f["issues"]:
        for x in i["items"]:
            out.setdefault(x["id"], []).append({k: i[k] for k in ("id", "kind", "status",
                                                                  "summary")})
    return out


def final_document(document, f):
    """The document as an outsider gets it: each item an issue names carries
    `metadata.issues` (claims on their variable; links, gates, reports and
    parts on their edge), in place of the internal `metadata.unresolved`."""
    from . import __version__
    doc = json.loads(document) if isinstance(document, str) else json.loads(json.dumps(document))
    # who wrote the texts, and where its issues are listed
    doc.setdefault("metadata", {})["decorated_by"] = {
        "tool": "nl-wrapper", "version": __version__, "issues": FINAL_ISSUES}
    per = item_issues(f)
    gate_edge = {x["id"]: (x["gate"], x["target"]) for i in f["issues"] for x in i["items"]
                 if x["type"] == "gate"}
    report_edge = {x["id"]: (x["claim"], x["id"]) for i in f["issues"] for x in i["items"]
                   if x["type"] == "report"}
    for v in doc.get("variables") or []:
        md = v.setdefault("metadata", {})
        md.pop("unresolved", None)
        if v["id"] in per and "evidence_for" not in v:
            md["issues"] = per[v["id"]]
    on_edge = {}
    for iid, lst in per.items():
        key = (gate_edge.get(iid) or report_edge.get(iid)
               or (tuple(iid.split("->", 1)) if "->" in iid and "|" not in iid else None))
        if key:
            on_edge.setdefault(key, []).extend(lst)
    for e in doc.get("edges") or []:
        md = e.setdefault("metadata", {})
        md.pop("unresolved", None)
        if (e["source"], e["target"]) in on_edge:
            md["issues"] = on_edge[(e["source"], e["target"])]
    return json.dumps(doc, indent=2, ensure_ascii=False)


FINAL_PNG, FINAL_VIEWER = L.FINAL_PNG, L.FINAL_VIEWER


def write_final(out_dir, document, qc_report, *, graph=None, log=print):
    """Write the pipeline's outsider files into `out_dir`: final-graph.json,
    final-issues.json, final-issues.md, and — as pictures of them —
    final-graph.png and final-viewer.html (its issue list from
    final-issues.json alone). Returns the names written."""
    from pathlib import Path
    out = Path(out_dir)
    f = pipeline_issues(document, qc_report, graph=graph)
    f["document"] = FINAL_GRAPH
    doc = final_document(document, f)
    (out / FINAL_GRAPH).write_text(doc)
    (out / FINAL_ISSUES).write_text(json.dumps(f, indent=2, ensure_ascii=False))
    (out / FINAL_ISSUES_MD).write_text(render_md(f))
    from . import viewer
    return [FINAL_GRAPH, FINAL_ISSUES, FINAL_ISSUES_MD,
            *viewer.write_pictures(out, doc, png=FINAL_PNG, viewer=FINAL_VIEWER,
                                      title=graph, log=log, issues_file=f)]
