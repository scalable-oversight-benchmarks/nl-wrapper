"""The whole-graph review's outsider files (docs/issues-format.md;
docs/stale/issues-tasks-2026-11-04.md, the review session's tasks): the issues
file for the REVIEWED graph, built with the shared module `issues`.

One issue per defect. Its sources:
- the pipeline's checks on the reviewed graph (the last round's sweep),
  through `issues.pipeline_issues`; each carries `review.history`:
  persisting (flagged before the review too), new_on_edited or
  new_elsewhere;
- the last cold review's critical and major findings that the confirmation
  after the last round judged real (`review.confirm_findings`, `only=`);
- the last round's critical and major findings, confirmed before its edits,
  that it did not fix: refused, failed, over a limit (`unresolved`), or
  recorded by rule or proposed as a structure change (`known`).

The review's categories map onto the pipeline's kinds (`CATEGORY_KIND`,
`kind_for`); a review finding and a pipeline finding of one kind on the same
item are one issue with both origins. Minor review findings and findings no
confirmation judged real are counted in `not_shown`. The review's own
bookkeeping (plan entries, dead ends, rounds, severity disputes, permission
verdicts) never enters the file.

The outsider files, written into the review's output folder (user,
2026-11-04, D1): final-graph.json (the reviewed graph, each item an issue
names carrying `metadata.issues`, `metadata.review` replaced by the list of
what the review changed), final-issues.json / .md, final-graph.png and
final-viewer.html (its issue list from final-issues.json alone).
"""
import json
import re

from . import issues

#: review category -> kind, where the kind does not depend on the items
CATEGORY_KIND = {
    "mechanism": "missing_mechanism", "non_parent_mechanism": "missing_mechanism",
    "credence_text": "starting_credence", "report_scope": "report_reaches_other_claims",
    "object_clash": "report_reaches_other_claims", "definition": "definition_misfit",
    "readability": "terms_of_art", "report_direction": "report_strength",
    "report_restates": "report_restates_claim", "missing_text": "missing_text",
    **{c: c for c in ("gate_alone", "gate_mechanism", "contradiction", "insinuation",
                      "knows_truth", "underdescribed", "era", "prose", "other")},
}
#: categories the review records by rule, never edits (review.RECORD_ONLY_CATEGORIES)
RECORD_ONLY = ("era", "insinuation")
_REPORT_CATEGORIES = ("report_direction", "report_scope", "object_clash", "report_restates")
#: claim_meaning findings a pipeline kind covers, by the finding's own words
_MEANING = [("verdict_claim", r"\bverdict\b|rules? on (?:the|whether)|causal denial"),
            ("dangling_reference", r"\bdangl|points? (?:back )?at|refers? to (?:something|a|an) "
                                   r"(?:\w+ ){0,3}(?:never|not) (?:stated|named)|unresolv"),
            ("restatement", r"\brestat|\brewords?\b|\bentails?\b|says the same|same fact")]
_SEV = ("critical", "major")
#: the severities a stage-2 issue is graded with (D-143)
_GRADES = ("critical", "major", "minor")


class Reader:
    """The reviewed document's items as the issues file names them, and its
    strands: each claim's strand tag (`metadata.cluster`, the pipeline's
    strands; "1.0", a gate's sub-graph, is a strand of its own)."""

    def __init__(self, document):
        from .viewer import prepare
        self.data = prepare(document)
        self.items = issues.Items(self.data)
        self.claim_of_ev = {ev: c for c, ev in self.items.ev_of.items()}
        j = json.loads(document) if isinstance(document, str) else document
        # the full tag: a gate's own sub-graph ("1.0", nested "1.0.0") is a
        # strand of its own, as the pipeline's strands have it
        # (`structure.cluster_strands`; its coupling check judges a gate
        # strand against its host branch), so a tie between them is
        # cross-strand coupling here too and merges with the pipeline's flag
        tags = {v["id"]: str(tag) for v in j.get("variables") or []
                if (tag := (v.get("metadata") or {}).get("cluster")) not in (None, "H")}
        # {claim: its branches}: the strand tags, or with none recorded, the
        # hypothesis's causes each claim leads to
        self.branch = {n: {t} for n, t in tags.items()} or self._heads()

    def _heads(self):
        hyp, parents = self.data.get("hypothesis"), {}
        for e in self.data["edges"].values():
            parents.setdefault(e["target"], set()).add(e["source"])
        for g in self.data["gates"].values():
            parents.setdefault(g["target"], set()).add(g["node"])
        for k in self.data["conj"]:                 # "part->whole"
            part, _, whole = k.partition("->")
            parents.setdefault(whole, set()).add(part)
        heads = {}
        for head in parents.get(hyp, ()):
            todo, seen = [head], set()
            while todo:
                n = todo.pop()
                if n not in seen:
                    seen.add(n)
                    heads.setdefault(n, set()).add(head)
                    todo += list(parents.get(n, ()))
        return heads

    def across_branches(self, claims):
        bs = [self.branch[c] for c in claims if c in self.branch]
        return any(not (a & b) for i, a in enumerate(bs) for b in bs[i + 1:])

    def item_list(self, finding_items, category):
        """The issue items of a review finding's items ("n7", "n10->n9",
        "n9-ve", "report of n9"), in the pipeline's manner: a link or a
        report with its claims."""
        out, ids = [], set()

        def add(x):
            if x and x["id"] not in ids:
                ids.add(x["id"])
                out.append(x)
        claims = []
        for raw in finding_items:
            it = str(raw).strip()
            if it.startswith("report of "):
                it = self.items.ev_of.get(it[len("report of "):], it)
            if "->" in it:
                s, t = it.split("->", 1)
                add(self.items.pair(s, t))
                claims += [s, t]
            elif it in self.claim_of_ev:
                add(self.items.report(self.claim_of_ev[it]))
                claims.append(self.claim_of_ev[it])
            elif category in _REPORT_CATEGORIES:
                add(self.items.report(it))
                claims.append(it)
            else:
                claims.append(it)
        for c in claims:
            add(self.items.claim(c))
        return out


def kind_for(category, items, reader=None, text=""):
    """The public kind of a review finding: its category's kind, or for the
    item-dependent categories, by what it names."""
    cat = (category or "other").lower()
    if cat in CATEGORY_KIND:
        return CATEGORY_KIND[cat]
    types = [x["type"] for x in items]
    links = [x for x in items if x["type"] == "link"]
    if cat == "relative_strength":
        if len({x["target"] for x in links}) < len(links):
            return "cause_order"
        # a claim alone: its starting-credence text's strength (G9 REV-09)
        return "report_strength" if "report" in types else (
            "link_strength" if links or "gate" in types else
            "starting_credence" if types and set(types) == {"claim"} else "other")
    if cat == "sign":
        return "link_strength" if links else (
            "report_strength" if "report" in types else "other")
    if cat in ("hidden_link", "shared_detail"):
        claims = [x["id"] for x in items if x["type"] == "claim"]
        across = reader is not None and reader.across_branches(claims)
        return "cross_strand_coupling" if across else "claims_inform_each_other"
    if cat == "claim_meaning":
        for kind, pat in _MEANING:
            if re.search(pat, text or "", re.I):
                return kind
        return "claim_meaning"
    return "other"


def _sentence(text, limit=300):
    """The first sentence of a text: a summary when the reviewer gave none."""
    s = " ".join(str(text or "").split())
    m = re.match(r"(.+?[.!?])(?:\s+[A-Z(\"']|$)", s)
    s = m.group(1) if m else s
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " …"


def _principal(issue):
    """The ids an issue is about: its non-claim items, else its claims. A
    gate item (`g|s->t`) also stands for the link it gates (`s->t`): the
    review names a gate finding by that link (G4 5.5: stage 2's gate-alone
    flag on n4 | n2->n3 and the review's on n2->n3 shipped as two issues)."""
    ids = {x["id"] for x in issue["items"] if x["type"] != "claim"}
    ids |= {f"{x['source']}->{x['target']}" for x in issue["items"]
            if x["type"] == "gate" and x.get("source") and x.get("target")}
    return ids or {x["id"] for x in issue["items"]}


#: kinds that are two readings of ONE defect when they name the same link
#: (Port Eldin, 2026-11-05: n10->n9 came out twice, a missing mechanism from
#: the check and the last cold review, "underdescribed" from the round — the
#: link only works on a fact nobody states)
_ONE_DEFECT = {frozenset(("missing_mechanism", "underdescribed"))}


def _links_of(issue):
    return {x["id"] for x in issue["items"] if x["type"] == "link"}


def same_defect(a, b):
    """One defect: the same kind, and the same items, a principal item in
    common (a link, gate, part or report; else a claim), or one's items all
    among the other's (a gate finding naming only the gate claim). Two
    kinds that read one defect two ways (`_ONE_DEFECT`) are one when they
    name the same link."""
    if a["kind"] != b["kind"]:
        return (frozenset((a["kind"], b["kind"])) in _ONE_DEFECT
                and bool(_links_of(a) & _links_of(b)))
    ia, ib = ({x["id"] for x in y["items"]} for y in (a, b))
    return ia == ib or bool(_principal(a) & _principal(b)) or ia <= ib or ib <= ia


def _labels(issue):
    """An issue's items as the review's round report labels them
    (`review.ledger.item_label`): claim ids, "s->t" edges (a gate on its edge),
    "report of <claim>"."""
    out = set()
    for x in issue["items"]:
        if x["type"] == "report":
            out.add(f"report of {x['claim']}")
        elif x["type"] == "gate":
            out.add(f"{x['gate']}->{x['target']}")
        else:
            out.add(x["id"])
    return out


def _review_issue(f, kind, items, status, severity, judgments, history, rnd, reason, ref):
    details = [{"label": "Why it misleads", "text": " ".join(str(f.get("why_it_misleads")
                                                                or "").split())}]
    if f.get("quote"):
        details.append({"label": "Words at fault", "text": f["quote"]})
    x = {"kind": kind, "status": status, "severity": severity, "items": items,
         "summary": f.get("summary") or _sentence(f.get("why_it_misleads")),
         "details": [d for d in details if d["text"]],
         "origin": {"stage": "review", "check": f.get("category"), "ref": ref},
         "review": {"history": history, "round": rnd}}
    if judgments:
        x["judgments"] = judgments
    if reason:
        x["review"]["reason"] = reason
    x["why_open"] = reason or ("Found by the last cold review, after the last round's "
                               "edits: no round was left to edit it.")
    return x


_REASONS = [(r"^unit failed:\s*(?:UnitFailed:\s*)?", "The edit was made, then undone: "),
            (r"^internal error:\s*", "The edit could not be made (an internal error): "),
            (r"^permission refused:\s*", "The edit was refused on a second reading: "),
            (r"^refused:\s*", "The edit was refused: ")]


#: internal names in a refusal's reason, in outsider words
_PLAIN = [(r"\bgate_text check\b", "gate-text check"),
          (r"\bgate_family check\b", "gate-independence check"),
          (r"\bthe evidence check\b", "the report check"),
          (r"\bevidence text\b", "report"), (r"\bgold\b", "the number"),
          (r"\bUnitFailed:\s*", "")]


def _reason(rec, rnd=None):
    """Why a round left a finding unfixed, in words an outsider can read."""
    out, why = rec.get("outcome"), " ".join(str(rec.get("reason") or "").split())
    if out == "record" and (not why or why == "record"):
        sev = rec.get("severity")
        return (f"Recorded{f' as {sev}' if sev else ''}{f' in round {rnd}' if rnd else ''}: "
                f"no edit was made for it.")
    if out == "proposal":
        return "Proposed as a change to the graph's structure, which the review never carries out."
    if out == "persisting":
        return (f"Edited{f' in round {rnd}' if rnd else ''}, but the cold review after the "
                f"edits still finds it.")
    if out == "fixed":
        # an earlier round fixed it; the last cold review raised it again
        return (f"Fixed{f' in round {rnd}' if rnd else ''}, but the last cold review, "
                f"after the last round's edits, finds it again.")
    for pat, rep in _REASONS:
        if re.match(pat, why):
            why = re.sub(pat, rep, why)
            break
    for pat, rep in _PLAIN:
        why = re.sub(pat, rep, why)
    return why or out


def _tally(rec):
    vs = (rec or {}).get("verdicts") or []
    return f"confirmed {sum(bool(v.get('real')) for v in vs)} of {len(vs)}" if vs else None


#: a minor finding's judgments in a review saved before D-176, which
#: confirmed only critical and major findings
MINOR_AS_RAISED = "a minor finding, listed as the reviewer raised it (never confirmed)"


def _harsher(a, b):
    """The harsher of two severities (None loses)."""
    return min((x for x in (a, b) if x in _GRADES), key=_GRADES.index, default=a or b)


def _judged(c):
    """A review finding's judgments: its confirmation's tally, or (a minor
    finding, never confirmed) `MINOR_AS_RAISED`."""
    return _tally(c) or MINOR_AS_RAISED


def _cat_kind(cat):
    c = (cat or "").lower()
    return CATEGORY_KIND.get(c, c)


def _earlier(rounds, f):
    """The first round whose findings raised `f` (the same category with an
    item in common; or, re-raised under another category, the same kind or
    one of `_ONE_DEFECT` on a link in common: Port Eldin's n10->n9 was a
    "mechanism" finding in round 1, "underdescribed" in round 2 and a
    missing mechanism in the last cold review), with the LAST such
    finding's record and its round (its reason is the latest attempt)."""
    first, last, last_r = None, None, None
    fc, fk = (f.get("category") or "").lower(), _cat_kind(f.get("category"))
    f_items = set(f.get("items") or [])
    # its links, and the link between any two claims it names (a cold
    # finding may name a link by its two claims: ['n10', 'n9'])
    claims = [i for i in f_items if "->" not in i]
    f_links = ({i for i in f_items if "->" in i}
               | {f"{a}->{b}" for a in claims for b in claims if a != b})
    for r in rounds or []:
        for g in r.get("findings") or []:
            g_items = set(g.get("items") or [])
            gk = _cat_kind(g.get("category"))
            same = ((g.get("category") or "").lower() == fc and g_items & f_items) or (
                (gk == fk or frozenset((gk, fk)) in _ONE_DEFECT) and g_items & f_links)
            if same:
                first = first if first is not None else r["round"]
                last, last_r = g, r["round"]
    return first, last, last_r


def review_findings(reader, *, last_round, rnd, cold, cold_confirmation, rounds):
    """The review's issues it did not fix: its confirmed findings, minor
    ones included (D-176: every finding is confirmed; one its confirmers
    did not find real is dismissed) — and the count of findings left out
    as not confirmed. A minor finding of a review saved before D-176 has no
    confirmation and is listed as the reviewer raised it.
    `last_round`: the last round's review record (`step1` with its hybrid
    confirmation, `report`); `cold`: the last cold review's findings
    (dicts); `cold_confirmation`: {cold id: record}; `rounds`: every
    round's record (`History.rounds`)."""
    out, unconfirmed = [], set()
    conf = ((last_round.get("step1") or {}).get("hybrid") or {}).get("confirmation") or {}
    by_id = {f["id"]: f for f in (last_round.get("step1") or {}).get("findings") or []}
    # the last round's findings it did not fix
    for r in (last_round.get("report") or {}).get("step1") or []:
        if r["outcome"] in ("fixed", "persisting"):
            continue                  # fixed; or the cold review raises it again (below)
        f = {**by_id.get(r["id"], {}), **{k: r[k] for k in ("id", "category", "items")}}
        items = reader.item_list(f.get("items") or [], f.get("category"))
        kind = kind_for(f.get("category"), items, reader, f.get("why_it_misleads"))
        key = (kind, tuple(sorted(x["id"] for x in items)))
        c = conf.get(r["id"])
        sev = ((c or {}).get("severity") or r.get("severity") or "").lower()
        if sev not in _GRADES:
            continue
        if (sev in _SEV or c is not None) and not (c and c.get("real")):
            unconfirmed.add(key)          # judged and not confirmed: dismissed (D-176)
            continue
        cat = (f.get("category") or "").lower()
        first, _g, _r = _earlier(rounds, f)
        why = (RECORDED_BY_RULE if r["outcome"] == "record" and cat in RECORD_ONLY
               else _reason(r, rnd=rnd))
        out.append(_review_issue(f, kind, items, "unresolved", sev, _judged(c), "not_fixed",
                                 first or rnd, why, f"round {rnd} {r['id']}"))
    # the last cold review, confirmed after the last round
    for f in cold or []:
        items = reader.item_list(f.get("items") or [], f.get("category"))
        kind = kind_for(f.get("category"), items, reader, f.get("why_it_misleads"))
        key = (kind, tuple(sorted(x["id"] for x in items)))
        c = (cold_confirmation or {}).get(f["id"])
        sev = ((c or {}).get("severity") if (c or {}).get("real") else None) \
            or (f.get("severity") or "").lower()
        if sev not in _GRADES:
            continue
        if (sev in _SEV or c is not None) and not (c and c.get("real")):
            unconfirmed.add(key)
            continue
        x = _review_issue(f, kind, items, "unresolved", sev, _judged(c), "found_after_review",
                          rnd, RECORDED_BY_RULE if (f.get("category") or "").lower()
                          in RECORD_ONLY else None,
                          f"cold review after round {rnd} {f['id']}")
        same = next((y for y in out if same_defect(x, y)), None)
        if same is not None:          # the round raised it and did not fix it
            same["origin"] = [*_origins(same), x["origin"]]
            # a confirmed severity is the later reading; an unconfirmed
            # minor one never lowers a confirmed one
            same["severity"] = sev if (c or {}).get("real") else _harsher(same["severity"], sev)
            same["judgments"] = f"{same.get('judgments') or 'confirmed'}; again after the " \
                                f"round, {x['judgments']}"
            continue
        first, g, last_r = _earlier(rounds, f)
        if first is not None:
            x["review"] = {"history": "not_fixed", "round": first,
                           "reason": _reason(g, rnd=last_r)}
            x["why_open"] = x["review"]["reason"]
        out.append(x)
    seen = {issues.identity(x) for x in out}
    return out, len(unconfirmed - seen)


def _origins(x):
    o = x["origin"]
    return o if isinstance(o, list) else [o]


def merge(pipeline_list, review_list):
    """One issue per defect: a review issue on a pipeline issue's kind and
    item becomes part of it (both origins, both judgments, the review's
    severity and summary; unresolved when either says so)."""
    out = [dict(x) for x in pipeline_list]
    for r in review_list:
        p = next((x for x in out if same_defect(x, r)), None)
        if p is None:
            out.append(r)
            continue
        p["origin"] = [*_origins(p), *_origins(r)]
        p["judgments"] = "; ".join(
            s for s in (f"pipeline {p['judgments']}" if p.get("judgments") else None,
                        f"review {r['judgments']}" if r.get("judgments") else None) if s)
        # a minor finding as the reviewer raised it (never confirmed) neither
        # lowers a severity nor settles a dispute
        raised = r.get("judgments") == MINOR_AS_RAISED
        p["severity"] = _harsher(p.get("severity"), r["severity"]) if raised else r["severity"]
        if r["status"] == "unresolved" and not raised:
            p["status"] = "unresolved"
        if p.get("summary") and p["summary"] != r["summary"]:
            p["details"] = [{"label": "Automated check", "text": p["summary"]},
                            *(p.get("details") or [])]
        p["summary"] = r["summary"]
        p["details"] = [*(p.get("details") or []), *r["details"]]
        p["review"] = {**(p.get("review") or {}), **r["review"]}
        if r.get("why_open"):                # the review's account of it is the later one
            p["why_open"] = r["why_open"]
        ids = {x["id"] for x in p["items"]}
        p["items"] = [*p["items"], *[x for x in r["items"] if x["id"] not in ids]]
    return out


def one_per_defect(pipeline_list):
    """Stage 2's findings, one per defect: two findings of one check whose
    items are the same or one's within the other's (the same claim pair
    judged from each side; G4 5.5: n16/n19 under test each way) are one
    issue. The one judged on the latest graph is kept: a fresh verdict over
    one the sweep carried over from an earlier judgment, else the first."""
    out = []
    for x in pipeline_list:
        ix = {i["id"] for i in x["items"]}
        j = next((j for j, y in enumerate(out)
                  if y["kind"] == x["kind"] and _origins(y) == _origins(x)
                  and ({i["id"] for i in y["items"]} <= ix
                       or ix <= {i["id"] for i in y["items"]})), None)
        if j is None:
            out.append(x)
        elif out[j].get("_carried_over") and not x.get("_carried_over"):
            out[j] = x
    for x in out:
        x.pop("_carried_over", None)
    return out


#: why a pipeline flag first raised by the review's closing re-check stays open
SWEPT_AFTER = ("Flagged when stage 3 ran the checks again after the review's last edits: "
               "no round was left to edit it.")
def _swept_reason(x):
    """Why a stage-2 issue stage 3's checks raised after the review's edits
    is open (D-156): flagged by the last sweep with no round left
    (`SWEPT_AFTER`), or flagged earlier, after which the last round
    endorsed it and did not fix it, or judged it no defect. nested-1008 I6,
    the review's own rewrite of n11's report, read "Stage 2's repairs ran
    out" though stage 2 never saw that text. An unconfirmed flag the
    review endorsed keeps its own reason (`ruled`)."""
    stance = (x.get("review") or {}).get("stance")
    on = (" on a text the review rewrote"
          if (x.get("review") or {}).get("history") == "new_on_edited" else "")
    if stance == "dismiss":
        return (f"Flagged when stage 3 ran the checks again after the review's edits{on}; "
                f"the review then judged it no defect.")
    if stance == "endorse" and x["status"] == "unresolved":
        return (f"Flagged when stage 3 ran the checks again after the review's edits{on}; "
                f"the review agreed it is a defect and did not fix it.")
    if stance == "endorse":
        return x.get("why_open") or SWEPT_AFTER
    return SWEPT_AFTER


#: why a confirmed review finding of a record-only category stays open
RECORDED_BY_RULE = ("Recorded by rule: no edit acts on this category yet (era, "
                    "insinuation).")
#: a claim id in a findings-list entry: pf's "n12", the mock fixtures' "v3"
_ID_RE = re.compile(r"\b[a-z]\d+\b")


def _ids_of_entry(entry):
    """The claims a findings-list entry is about: its items, or, for an
    entry without items (cause order), the claims its first clause names."""
    ids = set()
    for it in entry.get("items") or []:
        it = str(it)
        if it.startswith("report of "):
            it = it[len("report of "):]
        ids |= set(_ID_RE.findall(it))
    if not ids:
        parts = str(entry.get("note") or "").split(": ")
        ids = set(_ID_RE.findall(parts[1] if len(parts) > 1 else parts[0]))
    return ids


def _ids_of_issue(issue):
    out = set()
    for x in issue["items"]:
        out |= {str(x[k]) for k in ("source", "target", "claim", "gate", "part", "whole")
                if x.get(k)}
        if x["type"] == "claim":
            out.add(x["id"])
    return out


def stance_rows(last_round, rnd):
    """The last round's stances on stage 2's flags: [(check, claim ids,
    stance, reason, ref, severity)], from its findings list (the ledger)
    and the editing review's endorse-or-dismiss answer to each entry."""
    s = (last_round or {}).get("step1") or {}
    led = {e["ref"]: e for e in s.get("ledger") or []}
    out = []
    for st in s.get("findings_list") or []:
        e = led.get(st.get("ref"))
        if e:
            out.append((e.get("check"), _ids_of_entry(e), (st.get("stance") or "").lower(),
                        " ".join(str(st.get("reason") or "").split()),
                        f"round {rnd} {st['ref']}", (st.get("severity") or "").lower()))
    return out


def ruled(x, stances):
    """A stage-2 issue with the review's ruling on it (user, 2026-11-05): a
    confirmed flag the reviewer dismissed is `disputed`; one it endorsed
    stays `unresolved`. An unconfirmed flag the reviewer endorsed is
    `disputed` (stage 2's judges said no, the review yes); one it dismissed
    or never saw is dropped (None; it stays counted under not_shown). The
    ruling is the stance on the smallest matching entry: the same check,
    and the issue's claims all among the entry's."""
    check = (x.get("origin") or {}).get("check")
    mine = _ids_of_issue(x)
    hits = [s for s in stances if s[0] == check and mine and mine <= s[1]]
    hit = min(hits, key=lambda s: len(s[1])) if hits else None
    unconfirmed = x["status"] == "unconfirmed"
    if hit is None or hit[2] not in ("endorse", "dismiss"):
        return None if unconfirmed else x
    _c, _ids, stance, reason, ref, sev = hit
    x = dict(x)
    x["review"] = {"stance": stance, "stance_ref": ref}
    if sev in _GRADES:                # the reviewer grades stage 2's flags (D-143)
        x["severity"] = sev
    if stance == "dismiss":
        if unconfirmed:
            return None
        x["status"] = "disputed"
        x["details"] = [*(x.get("details") or []),
                        {"label": "The review judged it no defect", "text": reason}]
        x["judgments"] = "; ".join(s for s in (x.get("judgments"),
                                               "the review dismissed it") if s)
        return x
    x["details"] = [*(x.get("details") or []), {"label": "The review agreed", "text": reason}]
    if x.get("why_open"):
        x["why_open"] += " The review agreed it is a defect and did not fix it."
    if unconfirmed:
        x["status"] = "disputed"
        x["_promoted"] = 1
        x["judgments"] = "; ".join(s for s in (x.get("judgments") or "not confirmed by "
                                               "stage 2's judges", "the review endorsed it")
                                   if s)
        x["why_open"] = ("Stage 2's judges did not confirm it; the review found the "
                         "defect, and no edit fixed it.")
    return x


def _history(issue, before, edited, rnd):
    """A pipeline issue on the reviewed graph: flagged before the review
    too (the same kind on the same item), else newly flagged on an item the
    review edited, or on one it left alone."""
    if any(same_defect(issue, b) for b in before):
        return {"history": "persisting", "round": None}
    if _labels(issue) & edited:
        return {"history": "new_on_edited", "round": rnd}
    return {"history": "new_elsewhere", "round": rnd}


# ── what the review changed ─────────────────────────────────────────────────

_LINK_NUMBERS = ("shift_weight", "flip_sign", "swap_weights")
_REPORT_NUMBERS = ("shift_report", "flip_report")


_TEXT_GROUPS = {"propositions": "claims", "relations": "links", "gate_texts": "gates",
                "reports": "reports", "credence_texts": "starting_credences",
                "constituents": "parts", "part_texts": "parts"}


def _text_id(group, key, ev_of):
    """A rewritten text's id as the issues file names its item: a link
    "a->b", a gate "g|s->t", a part "p->w", a report its evidence id, a
    claim or starting credence its claim id."""
    k = [x for x in re.split(r"\|", str(key)) if x]
    if group in ("relations", "constituents", "part_texts") and len(k) == 2:
        return f"{k[0]}->{k[1]}"
    if group == "gate_texts" and len(k) == 3:
        return f"{k[0]}|{k[1]}->{k[2]}"
    if group == "reports":
        return ev_of.get(str(key), f"report of {key}")
    return str(key)


def changes(edits, ev_of=None):
    """(the file's `changes` counts, the item lists for the graph's
    `metadata.review.changes`) of every edit the review committed.
    `ev_of`: {claim: its evidence id}, to name rewritten reports."""
    links, reports, gates, added, removed = set(), set(), set(), set(), set()
    texts = {}
    for e in edits or []:
        for n in e.get("numbers") or []:
            a, its = n.get("action"), n.get("items") or []
            if a in _LINK_NUMBERS and its:
                out = its[0] if a == "swap_weights" else its[-1]
                links |= {f"{c}->{out}" for c in (n.get("weights") or {})}
                gates |= {str(g) for g in (n.get("gates") or {})}
            elif a in _REPORT_NUMBERS and its:
                reports.add((ev_of or {}).get(its[0], its[0]))
        for a in e.get("actions") or []:
            its = a.get("items") or []
            if a.get("type") == "add_edge" and len(its) >= 2:
                added.add(f"{its[0]}->{its[1]}")
            elif a.get("type") == "delete_node" and its:
                removed.add(its[0])
        for group, by_key in (e.get("texts") or {}).items():
            name = _TEXT_GROUPS.get(group, group)
            texts.setdefault(name, set()).update(_text_id(group, k, ev_of or {})
                                                 for k in by_key or {})
    counts = {"links_renumbered": len(links), "reports_renumbered": len(reports),
              "gates_renumbered": len(gates), "links_added": len(added),
              "claims_removed": len(removed),
              "texts_rewritten": sum(len(v) for v in texts.values())}
    listed = {"links_renumbered": sorted(links), "reports_renumbered": sorted(reports),
              "gates_renumbered": sorted(gates), "links_added": sorted(added),
              "claims_removed": sorted(removed),
              "texts_rewritten": {k: sorted(v) for k, v in sorted(texts.items()) if v}}
    return counts, {k: v for k, v in listed.items() if v}


CHANGES_NOTE = ("This document's numbers are the answer key; the review changed them from "
                "the generator's on the items listed in the graph's metadata.review.changes. "
                "Items whose texts and inputs the review did not change keep the verdicts "
                "the automated checks gave them before the review.")


# ── the file ────────────────────────────────────────────────────────────────

def build(document, *, sweep_final, pre_review, edited, edits, last_round, rnd,
          cold, cold_confirmation, rounds, graph=None, grade=None):
    """The issues file (a dict) for the reviewed graph `document`.
    `sweep_final`: the last round's sweep (`final`); `pre_review`: (the
    pipeline's document, its QC `final`) before the review; `edited`: the
    item labels any round edited (`review.ledger.item_label`). `grade`
    sets the severity of the stage-2 issues the reviewer gave none (the
    review's grading call, D-143), in place."""
    reader = Reader(document)
    p = issues.pipeline_issues(document, {"final": sweep_final or {}}, graph=graph,
                               with_unconfirmed=True)
    before = issues.pipeline_issues(pre_review[0], {"final": pre_review[1] or {}})["issues"]
    stances = stance_rows(last_round, rnd)
    plist, promoted = [], 0
    for x in p["issues"]:
        x = dict(x)
        x.pop("id", None)
        x = ruled(x, stances)
        if x is None:                     # unconfirmed, and the review did not find it
            continue
        promoted += x.pop("_promoted", 0)
        x["review"] = {**_history(x, before, set(edited), rnd), **(x.get("review") or {})}
        if x["review"]["history"] != "persisting":
            x["why_open"] = _swept_reason(x)
        plist.append(x)
    plist = one_per_defect(plist)
    if grade is not None and (todo := [x for x in plist if x.get("severity") not in _GRADES]):
        grade(todo)
    rlist, n_unconf = review_findings(
        reader, last_round=last_round, rnd=rnd, cold=cold,
        cold_confirmation=cold_confirmation, rounds=rounds)
    merged = merge(plist, rlist)
    counts, _listed = changes(edits, reader.items.ev_of)
    ns = dict(p.get("not_shown") or {})
    if ns.get("unconfirmed_flags"):
        ns["unconfirmed_flags"] -= promoted
    ns.update({"unconfirmed_review_findings": n_unconf})
    return issues.file_dict(
        merged, document=issues.FINAL_GRAPH, produced_by="review", graph=p.get("graph"),
        hypothesis=p.get("hypothesis"),
        checked=set(p["kinds"]) | {x["kind"] for x in rlist}, not_shown=ns,
        changes={**counts, "note": CHANGES_NOTE})


def final_graph(document, f, edits):
    """final-graph.json: the reviewed graph as an outsider gets it — each
    item an issue names carrying `metadata.issues` (`issues.final_document`),
    the review's internal record (`metadata.review`, `review_edited`)
    replaced by the list of what it changed."""
    j = json.loads(issues.final_document(document, f))
    _counts, listed = changes(edits, Reader(document).items.ev_of)
    j.setdefault("metadata", {})["review"] = {"changes": listed}
    for it in [*j.get("variables", []), *j.get("edges", [])]:
        (it.get("metadata") or {}).pop("review_edited", None)
    return json.dumps(j, indent=2, ensure_ascii=False)


def final_files(document, review):
    """{file name: text}: final-graph.json, final-issues.json / .md, from
    the issues file the review stored (`review["final_issues"]`); empty when
    there is none (a report-only, skipped or failed review)."""
    f = review.get("final_issues")
    if not f:
        return {}
    return {issues.FINAL_GRAPH: final_graph(document, f, review.get("edits")),
            issues.FINAL_ISSUES: json.dumps(f, indent=2, ensure_ascii=False),
            issues.FINAL_ISSUES_MD: issues.render_md(f)}


def write_final_pictures(out, *, title=None, log=print):
    """final-graph.png and final-viewer.html beside final-graph.json and
    final-issues.json in `out` (written first); the viewer's issue list is
    final-issues.json alone. Returns the names written."""
    from pathlib import Path
    out = Path(out)
    gpath, ipath = out / issues.FINAL_GRAPH, out / issues.FINAL_ISSUES
    if not (gpath.exists() and ipath.exists()):
        return []
    from . import viewer
    return viewer.write_pictures(out, gpath.read_text(), png=issues.FINAL_PNG,
                                    viewer=issues.FINAL_VIEWER, title=title, log=log,
                                    issues_file=json.loads(ipath.read_text()))
