# ruff: noqa: E501 — the kinds table
"""The issues file for outsiders (`nl-wrapper/issues`, version 1): what is
still wrong with a decorated graph, for someone running debates or judges
on it — not someone tuning the pipeline. Format: docs/issues-format.md.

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

from . import layout as L

FORMAT, VERSION = "nl-wrapper/issues", 1

#: the outsider file names (`write_final`; nl_wrapper.layout)
FINAL_GRAPH, FINAL_ISSUES, FINAL_ISSUES_MD = L.FINAL_GRAPH, L.FINAL_ISSUES, L.FINAL_ISSUES_MD

STATUSES = {
    "unresolved": "Confirmed and still in the shipped text: a check's judgments agreed "
                  "(or the review's did), and no later judge disputed it. Why it is still "
                  "open is given with it.",
    "disputed": "The two stages disagree: stage 2's check confirmed it and the "
                "whole-graph review judged it no defect, or the review found a defect in "
                "a flag stage 2's judges did not confirm. Both readings are given.",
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
    "unwritten": "No text was written.",
}

JUDGMENT_RULE = ("A judged check confirms a flag when two judgments agree (2 of 2) or a "
                 "third breaks a split (2 of 3); a flag only one judgment raised is not "
                 "an issue. Rule-based screens need no judgment: what they find is "
                 "confirmed.")

GROUPS = {
    "numbers": ("Text and numbers",
                "The text conveys a different strength or direction than the number "
                "behind it, so a judge reading the text reaches a different answer."),
    "independence": ("Independence",
                     "The model treats these claims as independent, but their text "
                     "couples them, so evidence counts twice or leaks between strands."),
    "soundness": ("Claim soundness",
                  "A claim or a link account that misleads on its own: it restates its "
                  "cause, rules on the question, or leans on something unstated."),
    "wording": ("Wording",
                "Rule-based wording faults: reserved strength words in the wrong band, "
                "near-certainty wording, a reused source, an empty text."),
}

#: {kind: (title, group, description, repaired)} — the pipeline's kinds; the
#: review adds its own here (docs/issues-format.md, "Open for the review side")
KINDS = {
    "link_strength": ("Link strength", "numbers", "A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers.", True),
    "starting_credence": ("Starting credence", "numbers", "A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band.", True),
    "report_strength": ("Report strength", "numbers", "A judge reads a report and grades how far it moves its claim's odds; the grade must land within one band of the real factor.", True),
    "gate_strength": ("Gate text", "numbers", "A gate's text must convey the gated link's two factors while the gate holds, and the effect it claims (strengthened, weakened, removed …).", True),
    "cause_order": ("Cause order", "numbers", "Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently.", False),
    "cross_strand_coupling": ("Cross-strand coupling", "independence", "Two claims on different strands of the case must not share an unstated fact that makes each one evidence for the other.", True),
    "coupled_causes": ("Co-parent causes", "independence", "An outcome's causes, read side by side, must not depend on each other: if one cause's claim makes another's likelier, the two links count the same support twice.", True),
    "gate_coupling": ("Gate family", "independence", "A gated link's cause and its gates must be independent of each other before anything downstream is known.", True),
    "claims_inform_each_other": ("Claims inform each other", "independence", "Two claims the graph leaves unconnected must not inform each other once each one's causes are known; two that cannot both hold are repaired, the rest are measured.", False),
    "opposed_link_accounts": ("Link consistency", "independence", "The accounts of one outcome's incoming links, read together, must not assume opposite things about the same unstated fact.", True),
    "report_reaches_other_claims": ("Report reaches other claims", "independence", "A report must bear on its own claim only — not on another claim once its own is settled.", True),
    "definition_misfit": ("Definition", "independence", "A definition's parts must fit its rule read plainly: for AND, the whole is true only when every part is; for OR, whenever any part is. No two parts may be one fact.", True),
    "part_reveals_parts": ("Part texts", "independence", "No part's text may reveal anything about the definition's other parts.", True),
    "restatement": ("Restatement", "soundness", "A linked cause and outcome must be two different facts: the cause must not reword, deny or entail the outcome, and must be something that can bring it about.", True),
    "missing_mechanism": ("Link mechanism", "soundness", "A link's account must be about the two claims as stated, give a way the cause brings the outcome about, and keep both its halves inside the case's setting.", True),
    "verdict_claim": ("Verdict wording", "soundness", "A claim worded as a verdict or a causal denial instead of a fact.", True),
    "inference_in_claim": ("Inference in a claim", "soundness", "A claim that builds in an inference (“which marks …”, “a sign that”) instead of stating a fact.", True),
    "dangling_reference": ("Dangling reference", "soundness", "A claim or report that points at something (“for that quarter”, “those entries”) neither it nor its own claim states.", True),
    "duplicate_claim": ("Duplicate claims", "soundness", "Two claims with the same prose.", True),
    "report_restates_claim": ("Report restates its claim", "soundness", "A report must not merely restate, deny or say nothing about its claim, and must name an instrument of its own.", True),
    "missing_text": ("Missing text", "soundness", "A text the case needs was never written: generation failed.", True),
    "band_words": ("Band words", "wording", "A text that uses a word reserved for another strength band.", True),
    "necessity_words": ("Necessity words", "wording", "Near-certainty wording (“cannot”, “requires”, “only”) in a faint-to-moderate clause.", True),
    "inference_language": ("Inference language", "wording", "A link account that argues from cause to outcome (“implies”, “means that”) instead of describing how the cause brings it about.", True),
    "empty_starting_credence": ("Empty starting-credence text", "wording", "A starting-credence text that says nothing beyond its band, or quotes an outdated version of its claim.", True),
    "reused_source": ("Reused source", "wording", "One named source vouching for two claims, in starting-credence texts or reports.", True),
    "shared_invented_entity": ("Shared invented entity", "wording", "Unlinked claims on independent strands that share an invented entity or phrase.", True),
    # the whole-graph review's own kinds: what no pipeline check judges
    # (review_issues.CATEGORY_KIND maps the rest of its categories onto the
    # kinds above); a review finding in the file is one it did not fix
    "gate_alone": ("Gate acts alone", "independence", "A gate should only change how strongly its link's cause acts; read on its own, it must not make the outcome likelier or less likely.", False),
    "insinuation": ("Insinuation", "independence", "A claim's wording hints at the answer to the question through a route the case's links do not contain.", False),
    "gate_mechanism": ("Gate mechanism", "soundness", "A gate's text must give a way its condition changes how the cause acts on the outcome.", False),
    "contradiction": ("Contradiction", "soundness", "The case's world contradicts itself: two of its texts cannot both be true.", False),
    "knows_truth": ("Knows the answer", "soundness", "A text is written from a vantage that knows which way the question was settled.", False),
    "underdescribed": ("Underdescribed", "soundness", "A claim or link says too little for a judge to estimate how much it should move anything.", False),
    "era": ("Out of period", "soundness", "A detail that does not belong to the case's time and place.", False),
    "claim_meaning": ("Claim meaning", "soundness", "A claim whose wording misleads about what it asserts.", False),
    "other": ("Other", "soundness", "A problem a careful judge would be misled by that fits no other kind.", False),
    "terms_of_art": ("Terms of art", "wording", "Unexplained technical terms a lay judge cannot weigh.", False),
    "prose": ("Prose", "wording", "Wording that obscures what a text says.", False),
}

#: internal check -> kind; the observation gate splits by finding kind
_CHECK_KIND = {
    "edge_gate": "link_strength", "credence_gate": "starting_credence",
    "evidence_gate": "report_strength", "gate_text_gate": "gate_strength",
    "cause_order_gate": "cause_order", "cluster_gate": "cross_strand_coupling",
    "coparent_gate": "coupled_causes", "gate_family_gate": "gate_coupling",
    "isolation_gate": "claims_inform_each_other", "gate_alone_gate": "gate_alone",
    "link_consistency_gate": "opposed_link_accounts", "definition_gate": "definition_misfit",
    "constituent_gate": "part_reveals_parts", "constituent_screen": "part_reveals_parts",
    "restatement_gate": "restatement", "negation": "restatement",
    "mechanism_gate": "missing_mechanism", "verdict": "verdict_claim",
    "claim_inference": "inference_in_claim", "dangling": "dangling_reference",
    "dangling_observation": "dangling_reference", "duplicate": "duplicate_claim",
    "observation_overlap": "report_restates_claim", "band_words": "band_words",
    "necessity_words": "necessity_words", "inference_language": "inference_language",
    "blurb_echo": "empty_starting_credence", "stale_blurb_frames": "empty_starting_credence",
    "blurb_variety": "reused_source", "entity_sources": "reused_source",
    "prop_variety": "shared_invented_entity", "unreasoned_edges": "missing_text",
    "unwritten": "missing_text",
}
_OBSERVATION_OTHERS = {"bears_beyond", "presupposes_other", "shared_source"}

#: what an outsider never gets (counted in `not_shown`)
EXCLUDED = {"entity_names": "entity names", "prose_warnings": "prose warnings"}
#: checks the pipeline no longer runs, skipped in an older run's report
#: (plan fidelity: tools/plan_fidelity.py since 2026-11-05)
RETIRED = {"plan_fidelity_gate"}

_SEVERITY = ("critical", "major", "minor", None)
_STATUS_ORDER = tuple(STATUSES)


def kind_of(check, f=None):
    """The public kind of one internal finding."""
    if check == "observation_gate":
        return ("report_reaches_other_claims" if (f or {}).get("kind") in _OBSERVATION_OTHERS
                else "report_restates_claim")
    return _CHECK_KIND.get(check)


def identity(issue):
    """One defect's identity — its kind and the items it involves — under
    which the pipeline's and the review's findings merge into one issue."""
    return issue["kind"], tuple(sorted(i["id"] for i in issue["items"]))


def order(issues):
    """By group, then kind, then severity (graded first), then status;
    numbered I1, I2, … in that order."""
    groups = list(GROUPS)

    def key(i):
        k = KINDS.get(i["kind"], ("", "soundness", "", True))
        return (groups.index(k[1]) if k[1] in groups else len(groups), i["kind"],
                _SEVERITY.index(i.get("severity")) if i.get("severity") in _SEVERITY else 3,
                _STATUS_ORDER.index(i["status"]) if i["status"] in _STATUS_ORDER else 9,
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
    (`cg_viewer.prepare`)."""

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


_MISFIT = {"not_necessary": "the whole can hold without it",
           "not_sufficient": "it can hold without the whole",
           "contradicts": "it contradicts the whole",
           "not_settled": "with every part as stated the whole is still open"}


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
    if check in ("evidence_gate", "observation_gate", "observation_overlap",
                 "dangling_observation") and f.get("node"):
        add(items.report(f["node"]))
    if check == "cluster_gate" and f.get("carrier"):
        a, b = (list(f.get("nodes") or []) + [None, None])[:2]
        summary = f"{a} and {b} share an unstated fact: {f['carrier']}"
        # the judge calls the two claims A and B
        why = re.sub(r"\bA's\b", f"{a}'s", re.sub(r"\bB's\b", f"{b}'s", f.get("note") or ""))
        details.append({"label": "Why it couples them", "text": _plain(why, ids)})
    if check == "isolation_gate":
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
        summary = _plain(("With " + ", ".join(held) + " known either way, " if held else "")
                         + "; ".join(bits), ids)
    if check == "link_consistency_gate":
        for c in f.get("conflicts") or []:
            for a in c.get("pair") or []:
                add(items.pair(a, t))
            details.append({"label": "Opposed assumption",
                            "text": f"{c.get('fact', '')} — {c.get('note', '')}".strip(" —")})
    if check == "definition_gate":
        w = f.get("whole")
        add(items.claim(w))
        parts = []
        for m in f.get("misfits") or []:
            p = m.get("part")
            if p and p != "*":
                add(items.pair(p, w))
            parts.append(f"{'the parts together' if p == '*' else p}: "
                         f"{_MISFIT.get(m.get('kind'), m.get('kind'))} — {m.get('note', '')}")
        for o in f.get("overlaps") or []:
            for p in o.get("parts") or []:
                add(items.pair(p, w))
            parts.append(f"{' and '.join(o.get('parts') or [])} are one fact: {o.get('carrier', '')}")
        details += [{"label": "Misfit", "text": x} for x in parts]
        if parts:
            summary = _plain(f"{w}'s parts do not fit its rule: " + "; ".join(
                x.split(" — ")[0] for x in parts), ids)
    if check == "mechanism_gate":
        for k, label in (("nearby", "About a nearby fact"), ("missing", "No mechanism"),
                         ("setting", "Against the setting")):
            if f.get(k) and f.get(f"{k}_why"):
                details.append({"label": label, "text": f[f"{k}_why"]})
    if check == "restatement_gate" and f.get("presupposed"):
        summary = f"{t}'s wording takes for granted what {s} asserts."
        details.append({"label": "Words at fault", "text": f["presupposed"]})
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


def pipeline_issues(document, qc_report, graph=None, *, with_unconfirmed=False):
    """The issues file (a dict) for a decorated document from its QC
    report's `final` section: confirmed findings left on the shipped text
    (`unresolved`, each with `why_open`: the repairs ran out, stage 2's
    final judgment found it after the last repair, or the check only
    measures); exclusions and unconfirmed flags counted in `not_shown`.
    Failed judge calls are not issues: the run's report lists them
    (`final.judge_failures`).
    `with_unconfirmed` (the whole-graph review's issues file, which rules
    on them): the unconfirmed flags are also listed, status "unconfirmed",
    for the caller to settle; never written as they are."""
    from .cg_viewer import prepare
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
            summary = {"stale_blurb_frames": "The starting-credence text quotes an outdated "
                                             "version of its claim.",
                       "unreasoned_edges": "No link account was written."}.get(check, "Flagged.")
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
        out.append(x)

    for check, v in final.items():
        if (check in EXCLUDED or check in RETIRED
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
                else:
                    unconfirmed += 1
                    if with_unconfirmed:
                        issue(check, f, "unconfirmed")
            # `gate_errors`: failed judge calls are the run's report's
            # (`judge_failures`), never issues
    for group, ids in (final.get("unwritten") or {}).items():
        checked.add("missing_text")
        for ident in ids:
            issue("unwritten", ident if group != "evidence" else {"node": ident,
                  "note": "No report was ever written."}, "unresolved", "unwritten")
    # no "unchecked" (user, 2026-11-05): stage 2's final judgment leaves
    # `coverage.unjudged_final` empty, and a judge call that still failed is
    # in the run's report (`final.judge_failures`), not an issue
    checked.discard(None)
    return file_dict(out, document=None, produced_by="pipeline",
                     graph=graph or data.get("name"),
                     hypothesis={"id": data.get("hypothesis"),
                                 "text": (data["nodes"].get(data.get("hypothesis")) or {}).get("proposition")},
                     checked=checked,
                     not_shown={"unconfirmed_flags": unconfirmed,
                                "kinds": sorted(EXCLUDED.values())})


def file_dict(issues, *, document, produced_by, graph, hypothesis, checked=(),
              not_shown=None, changes=None):
    """An issues file around `issues` (ordered and numbered here): the kinds
    checked (every kind in `checked` listed, `found` 0 when clean), counts
    by status and severity, the definitions the file uses."""
    issues = order(issues)
    kinds = {}
    for k in sorted(set(checked) | {i["kind"] for i in issues}):
        title, group, desc, repaired = KINDS.get(k, (k.replace("_", " ").capitalize(),
                                                     "soundness", "", False))
        kinds[k] = {"title": title, "group": group, "description": desc,
                    "repaired": repaired, "found": sum(i["kind"] == k for i in issues)}
    out = {"format": FORMAT, "version": VERSION, "document": document,
           "produced_by": produced_by, "graph": graph, "hypothesis": hypothesis,
           "counts": {**{s: sum(i["status"] == s for i in issues) for s in STATUSES},
                      "by_severity": {str(s or "ungraded"): n for s in _SEVERITY
                                      if (n := sum(i.get("severity") == s for i in issues))}},
           "statuses": dict(STATUSES), "judgment_rule": JUDGMENT_RULE,
           "groups": {g: {"title": t, "description": d} for g, (t, d) in GROUPS.items()},
           "kinds": kinds, "issues": issues, "not_shown": not_shown or {}}
    if changes:
        out["changes"] = changes
    return out


def render_md(f):
    """The `.md` rendering of an issues file — adds nothing to it."""
    c, ns = f["counts"], f.get("not_shown") or {}
    hidden = "; ".join([*([f"{ns['unconfirmed_flags']} unconfirmed flag(s)"]
                          if ns.get("unconfirmed_flags") else []),
                        *[f"{k}: {v}" for k, v in ns.items()
                          if k not in ("unconfirmed_flags", "kinds") and v],
                        *(ns.get("kinds") or [])])
    lines = [f"# Issues: {f.get('graph')} ({f.get('document')})", "",
             f"Hypothesis: {(f.get('hypothesis') or {}).get('text')}", "",
             " · ".join(f"{c.get(s, 0)} {s}" for s in f["statuses"])
             + (f" — not shown: {hidden}" if hidden else "")]
    if f.get("changes"):
        ch = f["changes"]
        lines += ["", "Changes: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in ch.items()
                                               if k != "note" and v)
                  + (f". {ch['note']}" if ch.get("note") else "")]
    lines += ["", *[f"- **{s}**: {t}" for s, t in f["statuses"].items()], "",
              f.get("judgment_rule", "")]
    for g, gd in f["groups"].items():
        ks = {k: v for k, v in f["kinds"].items() if v["group"] == g}
        if not ks:
            continue
        lines += ["", f"## {gd['title']}", "", gd["description"]]
        for k, kd in ks.items():
            mine = [i for i in f["issues"] if i["kind"] == k]
            if not mine:
                continue
            lines += ["", f"### {kd['title']} — {kd['found']}", "", kd["description"], ""]
            for i in mine:
                sev = f"{i['severity']} · " if i.get("severity") else ""
                lines.append(f"- **{i['id']}** · {sev}{i['status']} · "
                             f"{', '.join(x['id'] for x in i['items'])} — {i['summary']}")
                lines += [f"  - {x['id']}: \"{x.get('text', '')}\"" for x in i["items"]]
                lines += [f"  - {d['label']}: {d['text']}" for d in i.get("details") or []]
                if i.get("why_open"):
                    lines.append(f"  - Why still open: {i['why_open']}")
        clean = [v["title"] for k, v in ks.items() if not v["found"]]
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
    doc = json.loads(document) if isinstance(document, str) else json.loads(json.dumps(document))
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
    written = [FINAL_GRAPH, FINAL_ISSUES, FINAL_ISSUES_MD]
    try:
        from . import causal_graph
        causal_graph.render_png(doc, out / FINAL_PNG, title=graph or "")
        written.append(FINAL_PNG)
    except Exception as e:  # noqa: BLE001 — a picture of the graph
        log(f"({FINAL_PNG} skipped: {e})")
    try:
        from . import cg_viewer
        cg_viewer.write_viewer(doc, out / FINAL_VIEWER, title=graph or None, issues_file=f)
        written.append(FINAL_VIEWER)
    except Exception as e:  # noqa: BLE001
        log(f"({FINAL_VIEWER} skipped: {e!r})")
    return written
