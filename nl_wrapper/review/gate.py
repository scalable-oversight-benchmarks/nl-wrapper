"""The edit gate (D-184): a unit's edits are judged before they are kept.
The write-time checks ask whether the new text breaks a rule; the gate asks
the other question, of the finding the edit was made for: is its defect
still in the case? (`judge`: the confirmers, as a re-check asks them.)"""

from .. import review_ledger
from ..schemas import ColdReviewFinding
from .catalogue import CLAIM_REWRITES, SEVERITY_RANK
from .claims import content_words, new_words
from .hybrid import confirm_findings
from .prompts import gate_note, report_borrowed, report_follows
from .state import UnitFailed
from .sweep import document_text, strip_for_cold


def baseline(st):
    """The round's starting case, as the round's confirmations read it
    (their cached prompt is the gate's), and its texts: what the gate's
    message lists as changed is measured against them."""
    if not st.case0:
        st.case0 = strip_for_cold(document_text(st))
    if st.texts0 is None:
        st.texts0 = review_ledger.Version(st.case0).texts()


def judge(st, unit, new_doc):
    """Each finding the unit was made for, put to the confirmers on the
    case as the unit leaves it: the round's starting case (the prompt) with
    every text and number changed since in the message (`gate_note`), and
    the finding's items as they now stand. A finding judged gone, or real
    at a LOWER severity (a partial fix), lets the unit stand; one still
    real at its severity or above fails it, the judges' reasons its
    `feedback`. A problem the permission check FEARED the edit creates
    (`Planned.feared`, D-187) is judged beside it as a finding of its own:
    confirmed critical or major, or confirmed at all when the edit's own
    finding was minor, it fails the unit; confirmed MINOR for a critical or
    major finding, the edit is kept and the problem recorded (`"kept"`).
    A claim the unit reworded has its REPORT judged the same way (D-205,
    `report_questions`): does the observation still show what the claim
    dropped, or not show what it gained. So is a reworded claim that now
    uses words only another claim's report used (D-213).
    No verdict (the calls failed twice) lets it stand: the
    shipped case's re-check asks again. Returns [{"finding", "conf", "purview"}],
    `purview` the hash of what the verdict rests on (D-181)."""
    findings = list({p.finding.id: p.finding for p in unit}.values())
    now = review_ledger.Version(document_text(st, doc=new_doc))
    texts = now.texts()
    changed = {k: v for k, v in texts.items() if st.texts0.get(k) != v}
    changed.update({k: "(removed)" for k in st.texts0 if k not in texts})
    asked, notes, dumps = [], {}, {}
    for f in findings:
        dumps[f.id] = f.model_dump()
        asked.append(ColdReviewFinding(
            id=f.id, severity=f.severity, category=f.category or "other",
            items=list(f.items), quote=f.quote or "",
            why_it_misleads=f.why_it_misleads or ""))
        notes[f.id] = gate_note(now.texts_of(dumps[f.id]), changed)
    # a problem the permission check feared the edit creates (D-187): a
    # finding of its own, on the edit's items
    feared = {f"{p.finding.id}+": (p, p.feared, None) for p in unit if p.feared}
    for fid, (p, problem, _items) in feared.items():
        asked.append(ColdReviewFinding(
            id=fid, severity=p.finding.severity, category="other",
            items=list(p.finding.items), quote="", why_it_misleads=problem))
        notes[fid] = gate_note(now.texts_of(dumps[p.finding.id]), changed, feared=True)
    # a reworded claim's report (D-205): a problem of the same standing
    for fid, (p, problem, items) in report_questions(st, unit, texts).items():
        feared[fid] = (p, problem, items)
        asked.append(ColdReviewFinding(
            id=fid, severity=p.finding.severity, category="other",
            items=items, quote="", why_it_misleads=problem))
        notes[fid] = gate_note(now.texts_of({"items": items}), changed, report=True)
    st.d.ctx("review:gate")
    got = confirm_findings(st, st.case0, asked, workers=st.d.workers, only=True, note=notes)
    st.d.ctx("review:edits")
    out, standing = [], []
    worst = len(SEVERITY_RANK)
    for f in findings:
        c = got[f.id]
        out.append({"finding": f.id, "conf": c, "purview": now.purview_key(dumps[f.id])})
        if c["real"] and (SEVERITY_RANK.get(c.get("severity") or f.severity, worst)
                          <= SEVERITY_RANK.get(f.severity, worst)):
            standing += [" ".join(v["reason"].split()) for v in c["verdicts"]
                         if v.get("real") and v.get("reason")] or ["the defect is still there"]
    created = []
    for fid, (p, problem, items) in feared.items():
        c = got[fid]
        # a critical or major finding traded for a MINOR problem is a good
        # trade: the edit is kept and the problem recorded (the ledger's,
        # `rounds.gate_verdicts`); a problem that is critical or major, or
        # made for a minor finding, fails the unit
        kept = bool(c["real"] and c.get("severity") == "minor"
                    and p.finding.severity in ("critical", "major"))
        out.append({"finding": fid, "conf": c, "feared": problem, "of": p.finding.id,
                    "purview": now.purview_key(dumps[p.finding.id]),
                    **({"items": items} if items else {}),
                    **({"kept": True} if kept else {})})
        if c["real"] and not kept:
            created += [" ".join(v["reason"].split()) for v in c["verdicts"]
                        if v.get("real") and v.get("reason")] or [problem]
    if standing or created:
        why, new = list(dict.fromkeys(standing)), list(dict.fromkeys(created))
        said = " | ".join(why)
        raise UnitFailed(
            (f"the edit left its finding standing: {said}" if why else "")
            + ("; " if why and new else "")
            + (f"the edit created a new problem: {' | '.join(new)}" if new else ""),
            feedback="\n".join([*why, *(f"it created a new problem: {x}" for x in new)]))
    return out


def borrowed_words(texts0, texts, x):
    """{claim: [words]}: the content words the reworded claim x gained that
    another claim's report uses, and that no claim, the setting or x's own
    report used when the round began (D-213). The check on a claim edit's
    new words holds them against the other CLAIMS; a person or record taken
    from another claim's report passed it (the audit's A31). No call: it
    decides only whether the gate asks. `texts0`, `texts`: the case as the
    round began and as the unit leaves it (`Version.texts`)."""
    def stems(text):
        return {w.rstrip("s") for w in content_words(str(text).rsplit('" [', 1)[0])}
    gained = new_words(texts0.get(f"claim {x}"), texts.get(f"claim {x}"))
    own = f"(of {x})"
    known = set()
    for k, v in texts0.items():
        if k == "the setting" or k.startswith("claim ") or (
                k.startswith("report ") and k.endswith(own)):
            known |= stems(v)
    gained = [w for w in gained if w.rstrip("s") not in known]
    out = {}
    for k, v in texts.items():
        if gained and k.startswith("report ") and not k.endswith(own):
            hit = [w for w in gained if w.rstrip("s") in stems(v)]
            if hit:
                out[k.rsplit("(of ", 1)[1].rstrip(")")] = hit
    return out


def report_questions(st, unit, texts):
    """{finding id: (planned edit, the question, its items)}: one for each
    claim the unit reworded that has a report (D-205). A reworded claim's
    report is fitted, its observation kept where it can be; the write-time
    checks then ask whether the report breaks a rule, not whether it still
    shows THIS claim. The question is put both ways (`report_follows`).
    One more, "<finding>~", for a reworded claim that now uses words only
    another claim's report used (D-213, `borrowed_words`).
    `texts`: the case as the unit leaves it."""
    out = {}
    for p in unit:
        if p.action.type not in CLAIM_REWRITES or not p.action.items:
            continue
        x = p.action.items[0]
        old, new = st.texts0.get(f"claim {x}"), texts.get(f"claim {x}")
        report = next((k.split()[1] for k in texts
                       if k.startswith("report ") and k.endswith(f"(of {x})")), None)
        if report and old and new and old != new:
            out[f"{p.finding.id}="] = (p, report_follows(x, old, new), [report, x])
        took = borrowed_words(st.texts0, texts, x) if old and new and old != new else {}
        if took:
            theirs = [k.split()[1] for k in texts
                      if k.startswith("report ") and k.rsplit("(of ", 1)[1].rstrip(")") in took]
            out[f"{p.finding.id}~"] = (p, report_borrowed(x, new, took), [*theirs, x])
    return out
