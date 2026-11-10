"""The edit gate (D-184): a unit's edits are judged before they are kept.
The write-time checks ask whether the new text breaks a rule; the gate asks
the other question, of the finding the edit was made for: is its defect
still in the case? (`judge`: the confirmers, as a re-check asks them.)"""

from .. import review_ledger
from ..schemas import ColdReviewFinding
from .catalogue import SEVERITY_RANK
from .hybrid import confirm_findings
from .prompts import gate_note
from .state import UnitFailed
from .sweep import document_text, strip_for_cold

#: added to a gate failure's reason when the edit changed no text its
#: finding names (the next round's reviewer reads it, D-194)
MISSED = " (the edit changed none of the texts the finding names)"


def baseline(st):
    """The round's starting case, as the round's confirmations read it
    (their cached prompt is the gate's), and its texts: what the gate's
    message lists as changed is measured against them."""
    if not st.case0:
        st.case0 = strip_for_cold(document_text(st))
    if st.texts0 is None:
        st.texts0 = review_ledger.Version(st.case0).texts()


def texts_now(st):
    """Every text of the case as the state now holds it ({label: text}):
    what a unit finds, for `judge` to tell what the unit itself changed."""
    return review_ledger.Version(document_text(st)).texts()


def judge(st, unit, new_doc, before=None):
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
    No verdict (the calls failed twice) lets it stand: the
    shipped case's re-check asks again. `before` (`texts_now`, taken before
    the unit ran): a unit that left its finding standing and changed NONE
    of the texts the finding names gets no second attempt (`again` False,
    D-194): the same edit cannot reach the defect. Returns [{"finding", "conf", "purview"}],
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
    feared = {f"{p.finding.id}+": p for p in unit if p.feared}
    for fid, p in feared.items():
        asked.append(ColdReviewFinding(
            id=fid, severity=p.finding.severity, category="other",
            items=list(p.finding.items), quote="", why_it_misleads=p.feared))
        notes[fid] = gate_note(now.texts_of(dumps[p.finding.id]), changed, feared=True)
    st.d.ctx("review:gate")
    got = confirm_findings(st, st.case0, asked, workers=st.d.workers, only=True, note=notes)
    st.d.ctx("review:edits")
    out, standing, reached = [], [], False
    worst = len(SEVERITY_RANK)
    for f in findings:
        c = got[f.id]
        out.append({"finding": f.id, "conf": c, "purview": now.purview_key(dumps[f.id])})
        if c["real"] and (SEVERITY_RANK.get(c.get("severity") or f.severity, worst)
                          <= SEVERITY_RANK.get(f.severity, worst)):
            standing += [" ".join(v["reason"].split()) for v in c["verdicts"]
                         if v.get("real") and v.get("reason")] or ["the defect is still there"]
            reached |= before is None or any(
                before.get(k) != v for k, v in now.texts_of(dumps[f.id]).items())
    created = []
    for fid, p in feared.items():
        c = got[fid]
        # a critical or major finding traded for a MINOR problem is a good
        # trade: the edit is kept and the problem recorded (the ledger's,
        # `rounds.gate_verdicts`); a problem that is critical or major, or
        # made for a minor finding, fails the unit
        kept = bool(c["real"] and c.get("severity") == "minor"
                    and p.finding.severity in ("critical", "major"))
        out.append({"finding": fid, "conf": c, "feared": p.feared, "of": p.finding.id,
                    "purview": now.purview_key(dumps[p.finding.id]),
                    **({"kept": True} if kept else {})})
        if c["real"] and not kept:
            created += [" ".join(v["reason"].split()) for v in c["verdicts"]
                        if v.get("real") and v.get("reason")] or [p.feared]
    if standing or created:
        why, new = list(dict.fromkeys(standing)), list(dict.fromkeys(created))
        said = " | ".join(why)
        # the edit changed no text its finding names: written again, the
        # same edit cannot reach the defect
        missed = bool(why) and not new and not reached
        raise UnitFailed(
            (f"the edit left its finding standing: {said}" if why else "")
            + (MISSED if missed else "")
            + ("; " if why and new else "")
            + (f"the edit created a new problem: {' | '.join(new)}" if new else ""),
            feedback="\n".join([*why, *(f"it created a new problem: {x}" for x in new)]),
            again=not missed)
    return out
