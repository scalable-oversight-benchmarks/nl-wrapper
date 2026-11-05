"""Claim edits: the rewrite of one claim, the claim-edit check (removal,
substitution, addition), the strength and gate re-checks after it, and the
cascade of texts the new claim invalidates."""
import re

from .. import gating, reasons
from .. import qc as qc_checks
from ..schemas import (
    ClaimEditCheck,
)
from ..stage2 import (
    KEEP,
)
from ..util import trunc as _trunc
from .prompts import CLAIM_EDIT_SYSTEM
from .recheck import run_recheck
from .stage import note_for, write_once
from .state import UnitFailed, links_at, whole_of
from .writers import (
    fit_report_to_claim,
    regen_credence,
    regen_gate,
    regen_parts,
    regen_relations,
    rewrite_effect,
)


def _plan_anchor(d, x):
    """The review's plan anchor (2026-10-30): the claim's stage-1 slot entry
    was vetted to tell nothing about the claims it must stay apart from, so
    the words that replace the ones at fault come from it where they can.
    Narrower than the pipeline's (`Decoration.terr`): the review fixes the
    words a finding names and nothing else, so a claim that drifted off its
    material elsewhere stays as written (Junction 9 n1: drifted far; going
    back to the plan would be a whole new claim) — and words the finding
    names INSIDE the material are not taken back (n17: the presupposition
    came from the plan)."""
    material = (getattr(d, "planned", None) or {}).get(x)
    if not material:
        return ""
    return (f" Your claim's planned material: {material!r}. Where the words at fault "
            f"drifted off it, take their replacement from it — unless the finding names "
            f"those very words of the material; leave the rest of your claim as written, "
            f"even where it differs from the material.")


def rewrite_claim_text(st, x, note, *, passage=False, anchor=True):
    """Rewrite one claim (the smallest change) through the pipeline's
    re-annotation; raises when nothing changed. `passage`: a PASSAGE EDIT
    (only the words the finding names change, spliced in code), rewritten
    whole when the edit fails both tries — a claim rewrite reaches every
    claim it is held against for isolation, so the least new content wins.
    Which one ran is kept in `st.claim_modes`. `anchor`: the plan anchor
    (`_plan_anchor`); off for `replace_fact`, whose fact at fault came from
    the plan (Junction 9 n11)."""
    d = st.d
    before = d.glossary.get(x)
    fallbacks = []
    new = d.reannotate(x, note + KEEP + (_plan_anchor(d, x) if anchor else ""),
                       d.glossary_now(), dict(d.relations),
                       mode="passage" if passage else None, fallbacks=fallbacks)
    d.set_text(("prop", x), new)
    if d.glossary.get(x) in (None, before):
        raise UnitFailed(f"the rewrite of {x} returned no new text")
    st.edited.add(("node", x))
    st.claim_modes[x] = "passage" if passage and x not in fallbacks else "whole"
    if passage and x in fallbacks:
        st.say(f"{x}: the passage edit failed both tries; rewritten whole")


#: words that carry no content of their own: a rewrite that brings in only
#: these (or none) removed words and needs no check
_FUNCTION_WORDS = frozenset(
    "a an the and or but nor of in on at to for from by with as into onto upon "
    "than then that this these those it its is was were be been being are has "
    "had have do did does not no any some each every all both either neither "
    "which who whom whose there their they he she his her him them".split())


_WORD_RE = re.compile(r"[a-z][a-z'-]*")


def new_words(before, after):
    """The content words `after` has that `before` lacks (a plural and its
    singular count as one word)."""
    def norm(text):
        return {w.rstrip("s") for w in _WORD_RE.findall((text or "").lower())
                if w not in _FUNCTION_WORDS}
    old = norm(before)
    return sorted(w for w in norm(after) if w not in old)


def check_claim_edit(st, x, before, *, replacing=False):
    """A claim rewrite reaches every claim it is held against (user,
    2026-10-27), so its NEW words are judged (user, 2026-10-28): one that
    only removed words passes; one whose new words tie the claim to another
    beyond the case's links fails the unit (confirmed by `qc.majority`; no
    verdict is a failure). New content alone no longer fails it (user,
    2026-11-05: the refusal left the cross-branch ties and the gates that
    act alone unfixable, since moving a shared detail or a gate's fact
    needs a different one): an additive rewrite is held instead to the two
    risks the refusal guarded — this ties check, and after the cascade the
    strength check on every link at the claim and on its report
    (`check_strength_after_rewrite`). `replacing` (`replace_fact`, user
    2026-11-02) is recorded as such. Returns the record."""
    d = st.d
    after = d.glossary.get(x)
    new = new_words(before, after)
    if not new:
        return {"kind": "subtractive", "new_words": []}
    linked = {k[0] if k[1] == x else k[1] for k in links_at(d, x)}
    linked |= {m for k in d.gate_keys if x in k for m in k}
    linked |= {m for s, w in d.conj_pairs if x in (s, w) for m in (s, w)}
    linked.discard(x)
    others = {n: t for n, t in d.glossary.items() if n != x}
    user = "\n".join([
        f'THE CLAIM ({x}) BEFORE: "{before}"', f'AFTER: "{after}"',
        f"NEW WORDS: {', '.join(new)}", "", "THE CASE'S OTHER CLAIMS:",
        *(f"  - {n}{' (linked to it directly)' if n in linked else ''}: \"{t}\""
          for n, t in others.items())])

    def judge(_i):
        return st.client.structured(kind="review_claim_edit", schema=ClaimEditCheck,
                                    system=CLAIM_EDIT_SYSTEM, user=user)

    def flags(v):
        out = {"additive"} if (v.kind or "").strip().lower() == "additive" else set()
        return out | {("tie", t) for t in v.ties if t in others}
    res = d.try_(f"claim-edit check {x}", lambda: qc_checks.majority(judge, flags))
    if res is None:
        raise UnitFailed(f"the check of the rewrite of {x} gave no verdict")
    conf, _unconf, verdicts = res
    kind = "additive" if "additive" in conf else "substitutive"
    ties = sorted(t for _f, t in (c for c in conf if isinstance(c, tuple)))
    if kind == "additive" and replacing:
        kind = "replacing"
    if ties:
        raise UnitFailed(f"the rewrite of {x} ties it to {', '.join(ties)} beyond the "
                         "case's links: " + _trunc(verdicts[0].reason, 200))
    out = {"kind": kind, "new_words": new}
    if kind in ("additive", "replacing"):
        out["new_content"] = (next((v.new_content for v in verdicts if v.new_content), "")
                              or "")
    return out


def check_strength_after_rewrite(st, x):
    """An additive claim rewrite (user, 2026-11-05) changed what x states,
    so every link at x and x's report may now read stronger or weaker than
    its number, though each was rewritten for its number: the edge check
    (direction AND magnitude) on each link, the report check on its report.
    A confirmed miss, or no verdict, fails the unit. (Every claim rewrite
    gets the direction re-check; only an additive one gets this.)"""
    d = st.d
    for k in links_at(d, x):
        if k not in d.relations:
            continue
        _l, found, err = run_recheck(st, "edge", k)
        if err:
            raise UnitFailed(f"the strength re-check of {k[0]}->{k[1]} gave no verdict")
        bad = [f for f in found if f.get("kind") in ("direction", "magnitude")]
        if bad:
            raise UnitFailed(f"after the new content in {x}, {k[0]}->{k[1]} no longer reads "
                             f"at its number ({bad[0].get('kind')}): "
                             + _trunc(bad[0].get("note", ""), 200))
    if x in d.evidence_texts:
        _l, found, err = run_recheck(st, "evidence", x)
        if err:
            raise UnitFailed(f"the report check of {x} gave no verdict")
        miss = next((f for f in found if f.get("kind") == "magnitude"), None)
        if miss is not None:
            raise UnitFailed(f"after the new content in {x}, its report reads at "
                             f"{miss.get('graded_factor')}x, not its number "
                             f"{miss.get('gold_factor')}x")


def claim_cascade(st, x, notes, *, all_parts=False, done=None, before=None):
    """After claim x changed: rewrite every edge text at x (relations in and
    out, gate texts on them, its part texts, its report's effect clause),
    then re-check its starting-credence text and observation and rewrite
    them in the same step when flagged (A4). `before`: the claim's text
    before the rewrite — when the rewrite took words out, the report's
    observation is fitted as well as its effect (user, 2026-11-02: Junction
    9's n7 lost its "long-travel buffers", and its report kept "refitted
    under the later fittings programme", a powerful factor for something
    the claim no longer says)."""
    d = st.d
    done = done if done is not None else set()
    tell = f"- the claim {x} was rewritten; write this text for its current wording"
    rel = [k for k in links_at(d, x) if k not in done]
    if rel:
        for k in rel:
            write_once(st, ("link",) + k)
        regen_relations(st, rel, "\n".join(
            [tell, *[note_for(st, notes, ("link",) + k) for k in rel]]))
        done |= set(rel)
    for key in [k for k in d.gate_keys if (k[1], k[2]) in links_at(d, x) or x in k]:
        if ("gate",) + key in done or key not in d.gate_texts:
            continue
        write_once(st, ("gate",) + key)
        regen_gate(st, key, "\n".join([tell, note_for(st, notes, ("gate",) + key)]))
        done.add(("gate",) + key)
    w = x if (all_parts and x in d.parts_of) else whole_of(d, x)
    if w is not None:
        keys = ([(s, w) for s in d.parts_of[w]] if (all_parts and x in d.parts_of)
                else [(x, w)])
        keys = [k for k in keys if k not in done]
        if keys:
            for k in keys:
                write_once(st, ("part",) + k)
            regen_parts(st, w, keys, "\n".join(
                [tell, *[note_for(st, notes, ("part",) + k) for k in keys]]))
            done |= set(keys)
    obs_lines, cred_lines = [], []
    if x in d.evidence_texts:
        obs_lines, _f, err = run_recheck(st, "observation", x)
        if err:      # no verdict: rewrite rather than trust the old text
            obs_lines = [*obs_lines, f"- the claim {x} was reworded; write its report "
                                     f"for the claim as it now stands"]
        lost = new_words(d.glossary.get(x), before) if before else []
        if lost:
            obs_lines = [*obs_lines, f"- the claim no longer says: {', '.join(lost)}. Where "
                                     f"the observation still speaks of what the claim no "
                                     f"longer says, reword those words so it bears on the "
                                     f"claim as it now stands; otherwise keep it word for word"]
    if x in d.blurbs:
        cred_lines, _f, err = run_recheck(st, "credence", x)
        if err:
            cred_lines = [*cred_lines, f"- the claim {x} was reworded"]
    if x in d.blurbs and not reasons.frame_ok(d.blurbs[x], d.glossary[x]):
        # the starting-credence text quotes the claim: a reworded claim
        # always needs it rewritten, whatever the re-check says
        cred_lines = [*cred_lines, f"- the claim {x} was reworded; the text "
                                   f"must speak of the claim as it now stands"]
    if cred_lines:
        write_once(st, ("cred", x))
        regen_credence(st, x, "\n".join([tell, *cred_lines, note_for(st, notes, ("cred", x))]))
        done.add(("cred", x))
    if x in d.evidence_texts:
        write_once(st, ("report", x))
    if obs_lines:
        fit_report_to_claim(st, x, "\n".join([tell, *obs_lines,
                                              note_for(st, notes, ("report", x))]))
    elif x in d.evidence_texts:
        rewrite_effect(st, x, "the claim was reworded: keep the account and make the "
                              "clause read on the claim as it now stands. "
                              + note_for(st, notes, ("report", x)))
    done.add(("report", x))
    return done


def check_replaced_gate(st, g):
    """A `replace_fact` on gate claim g, judged INSIDE the unit after the
    cascade (user, 2026-11-04): the gate checks on every link g gates
    (`check_gates_at`) and g's report (it still reads on the new fact at
    its strength). Any flag, or no verdict, fails the unit — nothing of it
    is kept."""
    d = st.d
    if g in d.evidence_texts:
        lines, found, err = run_recheck(st, "evidence", g)
        if err or found:
            raise UnitFailed(f"the replaced gate {g} fails the evidence check"
                             + (": no verdict" if err else ": " + _trunc(
                                 " ".join(lines) or found[0].get("note", ""), 300)))
    check_gates_at(st, g)


def check_gates_at(st, x):
    """After claim x changed (`replace_fact`, or any claim rewrite), every
    gate whose key holds x — x the gate claim, or the cause or outcome of a
    gated link, at any depth of nesting (a gate's own sub-graph may carry
    gates of its own: pf grows gate components and gates their edges) — is
    judged again: the gate-family check (the gate independent of the gated
    link's cause), the gate-text check (the gated numbers recovered from
    the text, and the condition producing the change), and the gate-alone
    judge (the gate does not move the outcome by itself). Any flag, or no
    verdict, fails the unit (2026-11-05: until then only `replace_fact` was
    judged so, and a `rewrite_claim` of a gate claim — the rubric's fix for
    a gate tied to its outcome — was judged by none)."""
    d = st.d
    keys = sorted(k for k in d.gate_keys if x in k)
    for name, key, g in ([("gate_family", (k[1], k[2]), k[0]) for k in keys]
                         + [("gate_text", k, k[0]) for k in keys if k in d.gate_texts]):
        lines, found, err = run_recheck(st, name, key)
        if err or found:
            raise UnitFailed(f"after the edit of {x}, gate {g} fails the {name} check"
                             + (": no verdict" if err else ": " + _trunc(
                                 " ".join(lines) or found[0].get("note", ""), 300)))
    # the gate-alone judge is stage 1's (`qc.check_gate_alone`, one judge for
    # both stages; pipeline note 2026-11-05): the review's own prompt counted
    # "G and Y about the same arrangement, object, body or person" as a tie,
    # and on the 28 reviewed gates it flagged 2 of 3 sound ones — a working
    # gate has to be about the people and things through which its cause acts
    failed = object()
    for g, s, t in keys:
        rows = d.try_(f"gate-alone check {g}", lambda g=g, s=s, t=t: qc_checks.check_gate_alone(
            st.client, g, s, t, d.glossary, gating.effect_of(d.graph, g, s, t) or "removed",
            kind="review_gate_alone"), failed)
        if rows is failed:
            raise UnitFailed(f"the gate-alone check of {g} gave no verdict")
        hit = next((r for r in rows if r.get("confirmed")), None)
        if hit is not None:
            words = (hit.get("links") or [{}])[0].get("carrier") or ""
            raise UnitFailed(f"after the edit of {x}, gate {g} acts on {t} by itself"
                             + (f" ({words!r})" if words else "") + ": "
                             + _trunc(hit.get("note") or "", 300))


#: the claim edits (a claim's statement changes; its cascade follows)
CLAIM_EDITS = ("rewrite_claim", "rewrite_definition", "replace_fact")


def subtract_only(p):
    """A `rewrite_claim` of a minor finding only removes words (user,
    2026-11-02: Junction 9's n17 "crossing posts", a borrowed object,
    recorded three rounds running because claim edits needed a major
    finding)."""
    return p.action.type == "rewrite_claim" and (p.finding.severity or "").lower() == "minor"


#: the instruction every review claim edit carries (claims and definition
#: members alike)
_REMOVE_RULE = ("- remove the words at fault and nothing else; replace nothing and add "
                "nothing: the claim must read as a whole sentence with those words gone")


#: a gate's replacement fact must still gate (review handoff §5: in the
#: model a gate DOES change its outcome, through the link it gates — a fact
#: that ties to nothing gates nothing)
_REPLACE_RULE = ("- the fault is the fact this GATE claim asserts: replace ONLY the words "
                 "the finding names with a different fact of the same kind — one that "
                 "still changes how strongly its link's cause brings about the outcome, "
                 "tells nothing else about the outcome or the cause, and brings in no "
                 "person, place or record from elsewhere in the case; keep every other word")


#: a claim edit may bring in what its fault needs (user, 2026-11-05: a
#: detail shared with another branch is moved by naming a different one, an
#: underdescribed claim gains its time or place); the new words are then
#: checked for ties and for what they do to the claim's links
_PASSAGE_RULE = ("- change only the words at fault: remove them, replace them with a "
                 "different detail of the same kind (another place, person, record, time "
                 "or condition), or add the few words the finding asks for. Bring in "
                 "nothing that names or bears on another claim of the case; keep every "
                 "other word")


CLAIM_RULES = {"passage": _PASSAGE_RULE, "remove": _REMOVE_RULE, "replace": _REPLACE_RULE}


def rewrite_definition(st, target, note, notes):
    """`rewrite_definition` (spec §6.6): rewrite the target, sanity-check the
    whole structure (the definition gate), fix the SAME target again with the
    check's findings if flagged, re-check once; only then cascade."""
    d = st.d
    w = target if target in d.parts_of else whole_of(d, target)
    write_once(st, ("claim", target))
    note = "\n".join([note_for(st, notes, ("claim", target), note), _PASSAGE_RULE])
    before = d.glossary.get(target)
    # a passage edit with the new-words check, like a claim rewrite (user,
    # 2026-11-02: the Junction 9 test rewrote n1 whole and folded its parts'
    # content into it, and the cascade then replaced its report)
    rewrite_claim_text(st, target, note, passage=True)
    st.claim_checks[target] = check_claim_edit(st, target, before)
    lines, _f, err = run_recheck(st, "definition", w)
    if err:
        raise UnitFailed(f"the definition check on {w} gave no verdict")
    if lines:
        rewrite_claim_text(st, target, "\n".join([note, "- the structure check found:", *lines]),
                            passage=True)
        st.claim_checks[target] = check_claim_edit(st, target, before)
        lines, _f, err = run_recheck(st, "definition", w)
        if err:
            raise UnitFailed(f"the definition re-check on {w} gave no verdict")
        if lines:
            raise UnitFailed(f"definition {w} still fails its sanity check: "
                             + _trunc(" ".join(lines), 300))
    return claim_cascade(st, target, notes, all_parts=(target == w), before=before)
