"""Claim edits: the rewrite of one claim, the claim-edit check (removal,
substitution, addition), the strength and gate re-checks after it, and the
cascade of texts the new claim invalidates."""
import re

from .. import gating, reasons
from .. import qc as qc_checks
from ..schemas import (
    ClaimEditCheck,
)
from ..util import trunc as _trunc
from .prompts import CLAIM_EDIT_SYSTEM
from .recheck import INFORMS_CHECKS, informed_by, run_recheck, said
from .stage import note_for, write_once
from .state import UnitFailed, links_at, whole_of
from .writers import (
    fit_report_to_claim,
    regen_credence,
    regen_gate,
    regen_observation,
    regen_parts,
    regen_relations,
    report_passes_observation,
    rewrite_effect,
)


def rewrite_claim_text(st, x, note, *, mode="passage"):
    """Rewrite one claim (the smallest change) through the pipeline's
    re-annotation; raises when nothing changed. Every review claim edit is
    a PASSAGE EDIT (only the words the finding names change, spliced in
    code), rewritten whole when the edit fails both tries — a claim rewrite
    reaches every claim it is held against for isolation, so the least new
    content wins. Which one ran is kept in `st.claim_modes`. `mode` (the
    CLAIM_RULES key in `note`) picks the message's ONE material anchor
    (P16): "passage" — the review's plan anchor (D-64: the words that
    replace the ones at fault come from the claim's stage-1 entry where
    they can; a claim that drifted off its material elsewhere stays as
    written, and words the finding names INSIDE the material are not
    taken back); "remove" — none (nothing replaces the words, CL-05);
    "replace" (`replace_fact`) — none, and no material shown at all: the
    fact at fault came from the plan (D-64)."""
    d = st.d
    before = d.glossary.get(x)
    fallbacks = []
    anchor = d.repair_anchor(x, "passage") if mode == "passage" else ""
    new = d.reannotate(x, "\n".join([note, anchor]) if anchor else note,
                       d.glossary_now(), dict(d.relations), mode="passage",
                       fallbacks=fallbacks, material=(mode != "replace"))
    d.set_text(("prop", x), new)
    if d.glossary.get(x) in (None, before):
        raise UnitFailed(f"the rewrite of {x} returned no new text")
    st.edited.add(("node", x))
    st.claim_modes[x] = "whole" if x in fallbacks else "passage"
    if x in fallbacks:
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
    singular count as one word: compared without a final "s", shown as
    written, G9 MSG-36)."""
    def words(text):
        return [w for w in _WORD_RE.findall((text or "").lower())
                if w not in _FUNCTION_WORDS]
    old = {w.rstrip("s") for w in words(before)}
    seen, out = set(), []
    for w in words(after):
        stem = w.rstrip("s")
        if stem not in old and stem not in seen:
            seen.add(stem)
            out.append(w)
    return sorted(out)


def informed_before(st, x):
    """The claims an isolation or hypothesis-tie finding joined to `x` when
    the round began, in either direction, confirmed or not: a flag the edit
    did not make."""
    out = set()
    for key in INFORMS_CHECKS.values():
        rows = (st.pre_final or {}).get(key) or {}
        for f in [*(rows.get("remaining") or []), *(rows.get("advisory") or [])]:
            for r in f.get("links") or []:
                if f.get("node") == x:
                    out.add(r.get("other"))
                elif r.get("other") == x:
                    out.add(f.get("node"))
    return out


def check_claim_edit(st, x, before, *, replacing=False):
    """A claim rewrite reaches every claim it is held against, so its NEW
    words are judged (D-65). One that only removed words passes. One that
    brought words in is held to stage 2's isolation and hypothesis-tie
    checks on the rewritten claim (its causes held known, what the case
    shares by design no link; the second asks it against the question in
    dispute), and fails the unit only on a claim it informs NOW and did not when the
    round began (`informed_before`, D-193); no verdict is a failure. The
    edit's kind is judged for the record and for the strength check that
    follows the cascade (`check_strength_after_rewrite`): new content alone
    fails nothing. `replacing` (`replace_fact`) is recorded as such.
    Returns the record."""
    d = st.d
    after = d.glossary.get(x)
    new = new_words(before, after)
    if not new:
        return {"kind": "subtractive", "new_words": []}
    user = "\n".join([
        f'THE CLAIM ({x}) BEFORE: "{before}"', f'AFTER: "{after}"',
        f"NEW WORDS: {', '.join(new)}"])

    def judge(_i):
        return st.client.structured(kind="review_claim_edit", schema=ClaimEditCheck,
                                    system=CLAIM_EDIT_SYSTEM, user=user)
    res = d.try_(f"claim-edit check {x}", lambda: qc_checks.majority(
        judge, lambda v: {"additive"} if v.kind == "additive" else set()))
    if res is None:
        raise UnitFailed(f"the check of the rewrite of {x} gave no verdict")
    conf, _unconf, verdicts = res
    kind = "additive" if "additive" in conf else "substitutive"
    if kind == "additive" and replacing:
        kind = "replacing"
    rows, errored = informed_by(st, x)
    if errored:
        raise UnitFailed(f"the isolation check of the rewrite of {x} gave no verdict")
    fresh = {o: r for o, r in rows.items() if o not in informed_before(st, x)}
    if fresh:
        what = "; ".join(f"{o} ({r.get('inference')}; the words that carry it: "
                         f"\"{r.get('carrier')}\" in {r.get('carrier_in')})"
                         for o, r in sorted(fresh.items()))
        raise UnitFailed(f"the rewrite of {x} now informs {', '.join(sorted(fresh))} outside "
                         "the case's links: " + _trunc(what, 200),
                         feedback=f"with its causes known, the new wording of {x} told a "
                                  f"reader about a claim it has no link to: {what}")
    out = {"kind": kind, "new_words": new}
    if kind in ("additive", "replacing"):
        out["new_content"] = (next((v.new_content for v in verdicts if v.new_content), "")
                              or "")
    if rows:
        out["informs"] = sorted(rows)       # flags the round began with
    return out


#: a minor finding's claim edit that brought in words, told to its second
#: attempt (D-184)
ONLY_REMOVE = "this edit may only remove words, and it brought in new ones: {words}"


def check_strength_after_rewrite(st, x):
    """An additive or substitutive claim rewrite (D-65, ruling Q35) changed
    what x states, so every link at x and x's report may now read stronger
    or weaker than its number, though each was rewritten for its number:
    the edge check (direction AND magnitude) on each link, the report check
    on its report. A report that misses its number is written anew once
    (D-189). A confirmed miss left, or no verdict, fails the unit. (Every
    claim rewrite gets the direction re-check; a removal-only one, or a
    `replace_fact` with its own checks, does not get this.)"""
    d = st.d
    for k in links_at(d, x):
        if k not in d.relations:
            continue
        lines, found, err = run_recheck(st, "edge", k)
        if err:
            raise UnitFailed(f"the strength re-check of {k[0]}->{k[1]} gave no verdict")
        bad = [f for f in found if f.get("kind") in ("direction", "magnitude")]
        if bad:
            raise UnitFailed(f"after the new content in {x}, {k[0]}->{k[1]} no longer reads "
                             f"at its number ({bad[0].get('kind')}): "
                             + _trunc(bad[0].get("note", ""), 200),
                             feedback=f"with the new wording of {x}, {k[0]}->{k[1]} no longer "
                                      f"reads at its strength: {said(lines, bad)}")
    if x in d.evidence_texts:
        def read():
            lines, found, err = run_recheck(st, "evidence", x)
            if err:
                raise UnitFailed(f"the report check of {x} gave no verdict")
            return lines, next((f for f in found if f.get("kind") == "magnitude"), None)
        lines, miss = read()
        if miss is not None:
            # the kept report cannot carry its number on the reworded claim:
            # a NEW report, once, as after `replace_fact` (D-189; the n16
            # definition rewrite failed twice on a refit held to its source)
            why = "\n".join(t for t in (REWORDED_REPORT, *lines,
                                        note_for(st, {}, ("report", x))) if t)
            regen_observation(st, x, why)
            report_passes_observation(st, x, lambda fb: regen_observation(st, x, f"{why}\n{fb}"))
            lines, miss = read()
        if miss is not None:
            raise UnitFailed(f"after the new content in {x}, its report reads at "
                             f"{miss.get('graded_factor')}x, not its number "
                             f"{miss.get('gold_factor')}x",
                             feedback=f"with the new wording of {x}, its report no longer "
                                      f"reads at its strength: {said([], [miss])}")


#: what a link, gate or part writer is told after its claim was reworded
#: (D-202): fit the text shown under YOUR PREVIOUS TEXT, do not write it anew
FIT = ("- the claim {x} was reworded{gone}. Keep your previous text word for word, "
       "except where it speaks of what the claim no longer says, or where the claim's "
       "new wording makes it read wrongly: change only those words, so the text reads "
       "on the claim as it now stands")


def claim_cascade(st, x, notes, *, all_parts=False, done=None, before=None,
                  fresh_report=False):
    """After claim x changed: fit every edge text at x to its new wording
    (relations in and out, gate texts on them, its part texts: `FIT`,
    D-202), rewrite its report's effect clause,
    then re-check its starting-credence text and observation and rewrite
    them in the same step when flagged (A4). `before`: the claim's text
    before the rewrite — when the rewrite took words out, the report's
    observation is fitted as well as its effect (D-66). `fresh_report`
    (`replace_fact`): the claim states a new fact, so its report is written
    anew, with a source that bears on that fact, never fitted (D-126)."""
    d = st.d
    done = done if done is not None else set()
    # a reworded claim's link, gate and part texts are FITTED: the writer
    # sees each as it stands and changes only what the new wording requires
    # (D-202); a replaced fact (`fresh_report`) gets new texts
    fit = not fresh_report
    gone = new_words(d.glossary.get(x), before) if before else []
    plain = f"- the claim {x} was rewritten; write this text for its current wording"
    tell = (FIT.format(x=x, gone=f" (it no longer says: {', '.join(gone)})" if gone else "")
            if fit else plain)
    rel = [k for k in links_at(d, x) if k not in done]
    if rel:
        for k in rel:
            write_once(st, ("link",) + k)
        regen_relations(st, rel, "\n".join(
            [tell, *[note_for(st, notes, ("link",) + k) for k in rel]]),
            show_previous=fit)
        done |= set(rel)
    for key in [k for k in d.gate_keys if (k[1], k[2]) in links_at(d, x) or x in k]:
        if ("gate",) + key in done or key not in d.gate_texts:
            continue
        write_once(st, ("gate",) + key)
        regen_gate(st, key, "\n".join([tell, note_for(st, notes, ("gate",) + key)]),
                   show_previous=fit)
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
                [tell, *[note_for(st, notes, ("part",) + k) for k in keys]]),
                show_previous=fit)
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
        regen_credence(st, x, "\n".join([plain, *cred_lines, note_for(st, notes, ("cred", x))]),
                       show_previous=False)
        done.add(("cred", x))
    if x in d.evidence_texts:
        write_once(st, ("report", x))
    if fresh_report and x in d.evidence_texts:
        why = "\n".join([NEW_FACT_REPORT, note_for(st, notes, ("report", x))])
        regen_observation(st, x, why)
        report_passes_observation(st, x, lambda fb: regen_observation(st, x, f"{why}\n{fb}"))
    elif obs_lines:
        why = "\n".join([plain, *obs_lines, note_for(st, notes, ("report", x))])
        fit_report_to_claim(st, x, why)
        report_passes_observation(st, x, lambda fb: fit_report_to_claim(st, x, f"{why}\n{fb}"))
    elif x in d.evidence_texts:
        rewrite_effect(st, x, "the claim was reworded: keep the account and make the "
                              "clause read on the claim as it now stands. "
                              + note_for(st, notes, ("report", x)))
    done.add(("report", x))
    return done


#: what the report writer is told after a `replace_fact` (D-126)
NEW_FACT_REPORT = ("- the claim now states a NEW fact: write a new report for it, from a "
                   "source that bears on this fact, landing the report's strength. The old "
                   "report's source and observation were about the fact it replaced")


#: what the report writer is told when a reworded claim's kept report no
#: longer reads at its number (D-189): a new report, as after `replace_fact`
REWORDED_REPORT = ("- the claim was reworded, and its report, kept from before, no longer "
                   "reads at its strength: write a new report for the claim as it now "
                   "stands, from a source that bears on it, landing the report's strength")


def check_replaced_gate(st, g):
    """A `replace_fact` on gate claim g, judged INSIDE the unit after the
    cascade (D-67): the gate checks on every link g gates
    (`check_gates_at`) and g's report (its new report reads on the new fact
    at its strength; one repair with the report check's own lines, D-126).
    Any flag left, or no verdict, fails the unit — nothing of it is kept."""
    d = st.d
    if g in d.evidence_texts:
        lines, found, err = run_recheck(st, "evidence", g)
        if found and not err:
            regen_observation(st, g, "\n".join([NEW_FACT_REPORT, *lines]))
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
    verdict, fails the unit (D-67)."""
    d = st.d
    keys = sorted(k for k in d.gate_keys if x in k)
    for name, key, g in ([("gate_family", (k[1], k[2]), k[0]) for k in keys]
                         + [("gate_text", k, k[0]) for k in keys if k in d.gate_texts]):
        lines, found, err = run_recheck(st, name, key)
        if err or found:
            raise UnitFailed(f"after the edit of {x}, gate {g} fails the {name} check"
                             + (": no verdict" if err else ": " + _trunc(
                                 " ".join(lines) or found[0].get("note", ""), 300)),
                             feedback=None if err else f"with the new wording of {x}, the "
                             f"gate {g} no longer holds up: {said(lines, found)}")
    # the gate-alone judge is stage 1's (`qc.check_gate_alone`, one judge for
    # both stages): a working gate has to be about the people and things
    # through which its cause acts # D-67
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
                             + _trunc(hit.get("note") or "", 300),
                             feedback=f"with the new wording of {x}, the gate {g} moves {t} "
                                      f"by itself: {' '.join(str(hit.get('note') or '').split())}")


#: the claim edits (a claim's statement changes; its cascade follows)
CLAIM_EDITS = ("rewrite_claim", "rewrite_definition", "replace_fact")


def subtract_only(p):
    """A claim or definition-member edit of a minor finding only removes
    words (D-65; a minor `rewrite_claim` on a definition member becomes a
    `rewrite_definition`, G9 REV-19)."""
    return (p.action.type in ("rewrite_claim", "rewrite_definition")
            and p.finding.severity == "minor")


#: the instruction every review claim edit carries (claims and definition
#: members alike)
_REMOVE_RULE = ("- remove the words at fault and nothing else; replace nothing and add "
                "nothing: the claim must read as a whole sentence with those words gone.")


#: a gate's replacement fact must still gate (review handoff §5: in the
#: model a gate DOES change its outcome, through the link it gates — a fact
#: that ties to nothing gates nothing)
_REPLACE_RULE = ("- the fault is the fact this GATE claim asserts: replace ONLY the words "
                 "the finding names with a different fact of the same kind — one that "
                 "still changes how its link's cause acts on the outcome, "
                 "tells nothing else about the outcome or the cause, and brings in no "
                 "person, place or record from elsewhere in the case; keep every other "
                 "word.")


#: a claim edit may bring in what its fault needs (a detail shared with
#: another branch is moved by naming a different one, an underdescribed claim
#: gains its place, never a new time or date); the new words are then checked
#: for ties and for
#: what they do to the claim's links # D-65
_PASSAGE_RULE = ("- change only the words at fault: remove them, replace them with a "
                 "different detail of the same kind (another place, person, record or "
                 "condition), or add the few words the finding asks for, never a time "
                 "or date the case does not already set. Bring in "
                 "nothing that names or bears on another claim of the case; keep every "
                 "other word.")


CLAIM_RULES = {"passage": _PASSAGE_RULE, "remove": _REMOVE_RULE, "replace": _REPLACE_RULE}


def rewrite_definition(st, target, note, notes, *, remove=False):
    """`rewrite_definition` (spec §6.6): rewrite the target, sanity-check the
    whole structure (the definition check), fix the SAME target again with the
    check's findings if flagged, re-check once; only then cascade. `remove`:
    a minor finding's edit, which only removes words (D-65, G9 REV-19)."""
    d = st.d
    w = target if target in d.parts_of else whole_of(d, target)
    write_once(st, ("claim", target))
    mode = "remove" if remove else "passage"
    note = "\n".join([note_for(st, notes, ("claim", target), note), CLAIM_RULES[mode]])
    before = d.glossary.get(target)

    def rewrite(text):
        rewrite_claim_text(st, target, text, mode=mode)
        if remove and new_words(before, d.glossary.get(target)):
            raise UnitFailed(f"the edit of {target} for a minor finding brought in new words "
                             f"({', '.join(new_words(before, d.glossary.get(target)))}): "
                             "a minor finding's claim edit only removes words",
                             feedback=ONLY_REMOVE.format(
                                 words=", ".join(new_words(before, d.glossary.get(target)))))
        st.claim_checks[target] = check_claim_edit(st, target, before)
    # a passage edit with the new-words check, like a claim rewrite # D-65
    rewrite(note)
    lines, _f, err = run_recheck(st, "definition", w)
    if err:
        raise UnitFailed(f"the definition check on {w} gave no verdict")
    if lines:
        rewrite("\n".join([note, "- the structure check found:", *lines]))
        lines, _f, err = run_recheck(st, "definition", w)
        if err:
            raise UnitFailed(f"the definition re-check on {w} gave no verdict")
        if lines:
            raise UnitFailed(f"definition {w} still fails its sanity check: "
                             + _trunc(" ".join(lines), 300))
    return claim_cascade(st, target, notes, all_parts=(target == w), before=before)
