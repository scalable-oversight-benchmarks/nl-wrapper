"""The unstated-premise repair's guard (D-200). A claim rewritten to state
a missing fact may, with those new words, tell a reader about a claim it has
no link to; stage 2 only measures that (the isolation check), so the swap
would ship unseen. A repair round notes each rewrite made for that finding
ALONE (`note`). When the claim rounds are done and the isolation check has
judged, a noted rewrite whose NEW words carry a confirmed isolation link is
undone (`undo_ties`) BEFORE the phase's last pass, which then judges the
claims put back and may still repair what it finds: the claim goes back,
the links at it are put back or written again, and the unstated premise
is recorded, never repaired a second time (`premise_undone`)."""
import re

from .view import RepairView

_WORD = re.compile(r"[a-z0-9]+")


def anchor_how(modes, nid, kinds):
    """How a claim repair uses its planned material (`repair_anchor`): by
    its kinds, else the round's mode for it, else a whole rewrite."""
    fams = {k.split(":", 1)[0] for k in kinds}
    if fams & {"definition", "definition_whole"}:
        return "definition"
    if fams == {"premise"}:
        return "premise"
    return modes.get(nid) or "whole"


def note(d: RepairView, kinds, before):
    """After a claim repair round applied its plan (`kinds`: {claim: every
    kind of finding it has been repaired for this phase}; `before`: every
    text family before the round): each claim rewritten for unstated
    premises and nothing else, with its text from before, the other claim
    of each such link, and the links at it (each with its other claim's
    text, to tell whether that changed since). A claim another finding has
    changed is not noted: undoing it would undo that repair too."""
    for nid, ks in kinds.items():
        was, now = before["propositions"].get(nid), d.glossary.get(nid)
        if not ks or any(not k.startswith("premise:") for k in ks):
            d.premise_rewrites.pop(nid, None)
            continue
        if was == now:
            continue
        rec = d.premise_rewrites.get(nid) or {
            "before": was,
            "reasons": {k: (v, before["propositions"].get(k[0] if k[1] == nid else k[1]))
                        for k, v in before["reasons"].items() if nid in k}}
        d.premise_rewrites[nid] = {**rec, "after": now,
                                   "others": sorted(k.split(":", 1)[1] for k in ks)}


def _carried_by_new_words(x, nid, rec):
    """Whether an isolation link's carrier sits in `nid`'s claim and is
    made of words its rewrite brought in."""
    carrier = ((x.get("carriers") or {}).get(nid)
               or (x.get("carrier") if x.get("carrier_in") == nid else None))
    words = set(_WORD.findall(str(carrier or "").lower()))
    was = set(_WORD.findall(str(rec["before"] or "").lower()))
    now = set(_WORD.findall(str(rec["after"] or "").lower()))
    return bool(words) and words <= now and not words <= was


def _put_back(d: RepairView, nid, rec):
    """`nid`'s claim as it was before its rewrite, and the links at it: a
    link whose other claim is unchanged since gets its text back; one whose
    other claim was rewritten meanwhile is written again."""
    d.restore_text(("prop", nid), rec["before"])
    d.glossary = d.glossary_now()
    again = []
    for k, (text, other_was) in rec["reasons"].items():
        if d.glossary.get(k[0] if k[1] == nid else k[1]) == other_was:
            d.restore_text(("reason", k), text)
        else:
            again.append((("reason", k), []))
    if again:
        fb, only = d.group_items(again, ("reason",))
        d.regen_texts(fb, only, parallel=False, labels={"reason": "edge-reason regen"})


def undo_ties(d: RepairView, isolation, rounds):
    """When the claim rounds are done (`isolation`: the isolation check's
    judgment of the claims as they stand; `rounds`: the phase's repair
    rounds, none in a judgment that repairs nothing): every noted rewrite,
    still as it was written, whose new words carry a CONFIRMED isolation
    link is undone, and its links are marked never to be repaired again.
    Returns [{"claim", "tied_to", "carrier"}]; the notes are spent."""
    notes, d.premise_rewrites = d.premise_rewrites, {}
    if not rounds:
        return []
    rows = [f for lst in ("failures", "advisory") for f in (isolation or {}).get(lst) or []
            if f.get("confirmed") or not f.get("advisory")]
    undone = []
    for nid, rec in sorted(notes.items()):
        if d.glossary.get(nid) != rec["after"]:
            continue
        hit = next(((f, x) for f in rows for x in f.get("links") or []
                    if nid in (f.get("node"), x.get("other"))
                    and _carried_by_new_words(x, nid, rec)), None)
        if hit is None:
            continue
        f, x = hit
        _put_back(d, nid, rec)
        d.premise_undone |= {frozenset((nid, o)) for o in rec["others"]}
        undone.append({"claim": nid, "carrier": x.get("carrier", ""),
                       "tied_to": x["other"] if f.get("node") == nid else f.get("node")})
    return undone


def undone_line(phase, undone):
    """The log's line for `undo_ties`."""
    return (f"{phase}: {len(undone)} claim(s) made to state a missing fact put back — the "
            f"new words tied " + "; ".join(f"{u['claim']} to {u['tied_to']}" for u in undone)
            + "; one more pass judges the claims as they now stand")
