"""The unstated-premise repair's guard (D-200). A claim rewritten to state
a missing fact may, with those new words, tell a reader about a claim it has
no link to; stage 2 only measures that (the isolation check), so the swap
would ship unseen. A repair round notes each such rewrite (`note`), and at
the end of the claim phase a rewrite whose NEW words carry an isolation
flag is undone (`undo_ties`): the claim and the links at it go back to what
they were, and the unstated premise stays a finding."""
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


def note(d: RepairView, items, before):
    """After a claim repair round applied its plan (`items`: its (key,
    kind, line) rows; `before`: every text family before it): each claim
    rewritten for an unstated premise, with its text and its links' texts
    from before. A claim another finding changed since starts afresh."""
    for nid in {k[1] for k, kind, _l in items if k[0] == "prop" and kind.startswith("premise:")}:
        was, now = before["propositions"].get(nid), d.glossary.get(nid)
        if was == now:
            continue
        rec = d.premise_rewrites.get(nid)
        if rec is None or rec["after"] != was:
            rec = {"before": was, "reasons": {k: v for k, v in before["reasons"].items()
                                              if nid in k}}
        d.premise_rewrites[nid] = {**rec, "after": now}


def _carried_by_new_words(x, nid, rec):
    """Whether an isolation link's carrier sits in `nid`'s claim and is
    made of words its rewrite brought in."""
    carrier = ((x.get("carriers") or {}).get(nid)
               or (x.get("carrier") if x.get("carrier_in") == nid else None))
    words = set(_WORD.findall(str(carrier or "").lower()))
    was = set(_WORD.findall(str(rec["before"] or "").lower()))
    now = set(_WORD.findall(str(rec["after"] or "").lower()))
    return bool(words) and words <= now and not words <= was


def undo_ties(d: RepairView, isolation):
    """The end of the claim phase (`isolation`: the isolation check's
    judgment of the final claims): every noted rewrite, still as it was
    written, whose new words carry a CONFIRMED isolation link is undone.
    Returns [{"claim", "tied_to", "carrier"}]; the notes are spent."""
    rows = [f for lst in ("failures", "advisory") for f in (isolation or {}).get(lst) or []
            if f.get("confirmed") or not f.get("advisory")]
    undone = []
    for nid, rec in sorted(d.premise_rewrites.items()):
        if d.glossary.get(nid) != rec["after"]:
            continue
        hit = next(((f, x) for f in rows for x in f.get("links") or []
                    if nid in (f.get("node"), x.get("other"))
                    and _carried_by_new_words(x, nid, rec)), None)
        if hit is None:
            continue
        f, x = hit
        d.restore_text(("prop", nid), rec["before"])
        for k, text in rec["reasons"].items():
            d.restore_text(("reason", k), text)
        undone.append({"claim": nid, "carrier": x.get("carrier", ""),
                       "tied_to": x["other"] if f.get("node") == nid else f.get("node")})
    d.premise_rewrites.clear()
    if undone:
        d.glossary = d.glossary_now()
    return undone
