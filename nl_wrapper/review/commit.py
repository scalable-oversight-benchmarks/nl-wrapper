"""Executing one unit of edits (`execute_unit`): stage, write, check, and
commit or undo, with the plan following the edited claims."""

import copy

from .. import causal_graph, errors
from .. import qc as qc_checks
from ..util import trunc as _trunc
from . import gate
from .claims import (
    CLAIM_EDITS,
    CLAIM_RULES,
    ONLY_REMOVE,
    check_claim_edit,
    check_gates_at,
    check_replaced_gate,
    check_strength_after_rewrite,
    claim_cascade,
    new_words,
    rewrite_claim_text,
    rewrite_definition,
    subtract_only,
)
from .legality import (
    action_direction,
    action_kind,
    check_action,
    edit_sig,
    move_sign,
    record_round_moves,
    touch_keys,
)
from .plan import shift_to_reading
from .recheck import run_recheck, said
from .setting import apply_setting, check_setting
from .stage import (
    apply_structure,
    model_impact,
    note_for,
    refresh_numbers,
    restore,
    stage_numbers,
    stage_structure,
    unit_feedback,
    write_once,
)
from .state import OverImpact, RewrittenThisRound, UnitFailed, gate_key, links_at
from .writers import (
    BARE_CURRENT,
    BARE_STRENGTH,
    fix_gate_direction,
    fix_relation_direction,
    fix_relation_strength,
    regen_credence,
    regen_gate,
    regen_observation,
    regen_parts,
    regen_relations,
    report_passes_observation,
    report_reads_at_its_number,
    rewrite_effect,
)


def execute_unit(st, unit):
    """Stage, write, check and judge one unit; nothing of a failed unit is
    kept. The edit gate (D-184): a unit whose new text fails a judged check,
    or leaves its finding standing (`gate.judge`), is undone and made ONCE
    more, its writers told what was wrong; failing again, it is undone for
    good."""
    d = st.d
    snap = d.snapshot()
    edited0, fitted0 = set(st.edited), set(st.fitted)
    gate.baseline(st)
    notes = {}
    for p in unit:
        for k in touch_keys(st, p.action)[0]:
            notes[k] = (notes.get(k, "") + "\n" + unit_feedback(p)).strip()
    st._struct_outcomes = {k[1] for p in unit if action_kind(p.action) == "structure"
                           for k in touch_keys(st, p.action)[0] if k[0] == "cred"}
    for p in unit:                       # the moves, read before anything moves
        if action_kind(p.action) in ("number", "structure"):
            p.moved = {q: (st.history.round, t, move_sign(st, p.action, q),
                           tuple(sorted(p.action.items[1:])) if t == "swap_weights" else ())
                       for q, t in touch_keys(st, p.action)[1].items()}
    # what an earlier round's attempt at the same edit wrote, and why it
    # failed (D-194)
    earlier = "\n".join(dict.fromkeys(
        w["note"] for w in (st.history.failed_writes.get(edit_sig(p.action)) for p in unit)
        if w and w["round"] < st.history.round))
    st.retry_note = earlier
    before = gate.texts_now(st)
    for attempt in (1, 2):
        st._unit_written, st._unit_links = set(), set()
        try:
            new_doc, numbers, structure, impact = _stage_and_write(st, unit, notes)
            checks = gate.judge(st, unit, new_doc, before)
            break
        except Exception as exc:  # noqa: BLE001 — nothing half-done is committed
            note = _attempt_note(st, unit, exc, snap)
            again = note if attempt == 1 and getattr(exc, "again", True) else ""
            if not again:
                _fail_unit(st, unit, exc, snap, note)
            restore(st, snap)
            st.edited, st.fitted = edited0, fitted0
            st.retry_note = "\n".join(x for x in (earlier, again) if x)
            if not again:
                st.retry_note = ""
                return False
            st.say(f"review unit [{', '.join(p.finding.id for p in unit)}]: undone, made once "
                   f"more — {_trunc(str(exc), 200)}")
    st.retry_note = ""
    st.gate_checks += [{**c, "attempt": attempt} for c in checks]
    st.doc = new_doc
    if impact is not None:
        st.h_now = impact["hypothesis_full_reveal"][1]
    st.written |= st._unit_written
    record_round_moves(st, unit)
    plan = _plan_follows(st, snap)
    st.edits.append({"round": st.history.round, "findings": [p.finding.id for p in unit],
                     "actions": [{"type": p.action.type, "items": list(p.action.items),
                                  "to_band": p.action.to_band} for p in unit],
                     "numbers": numbers, "structure": structure, "impact": impact,
                     "texts": _text_diff(d, snap),
                     "claim_edits": {x: st.claim_modes[x] for p in unit
                                     if p.action.type in CLAIM_EDITS
                                     for x in p.action.items[:1] if x in st.claim_modes},
                     "claim_checks": {x: st.claim_checks[x] for p in unit
                                      if p.action.type in CLAIM_EDITS
                                      for x in p.action.items[:1] if x in st.claim_checks},
                     "plan_entries": plan})
    for p in unit:
        p.status = "committed"
    return True


def _stage_and_write(st, unit, notes):
    """One attempt at a unit: its structure and number edits staged on the
    pf graph (structure first: the number edits then act on the new links),
    the model's movement measured, its texts written and checked. Returns
    (the document with its numbers, the number records, the structure
    records, the impact); raises on anything that fails."""
    d = st.d
    errors0 = len(d.gen_errors)
    graph = causal_graph.graph_from_document(st.doc)
    numbers, structure, impact = [], [], None
    for p in unit:
        if action_kind(p.action) == "structure":
            structure.append(stage_structure(st, graph, p))
    for p in unit:
        if action_kind(p.action) == "number":
            numbers.append(stage_numbers(st, graph, p))
    new_doc = causal_graph.check_document(graph) if numbers or structure else st.doc
    if numbers or structure:
        impact = model_impact(st, new_doc)
    if structure:
        apply_structure(st, new_doc, structure)
    elif numbers:
        refresh_numbers(st, new_doc)
    _write_unit_texts(st, unit, notes)
    errs = d.gen_errors[errors0:]
    if errs:
        raise UnitFailed("writer errors: " + "; ".join(e["error"] for e in errs)[:600])
    return new_doc, numbers, structure, impact


def _attempt_note(st, unit, exc, snap):
    """What a later attempt at a unit is told of this one (the second
    attempt, D-184; the same edit's writer in a later round, D-194), or ""
    when it gets none: only a failure a rewrite may answer
    (`UnitFailed.feedback`), in a unit with a text edit (a number edit's
    words follow its number: written again, they read the same). The note:
    what this attempt wrote, and what was wrong with it (a block, as
    `unique_blocks` reads them)."""
    feedback = getattr(exc, "feedback", None) if isinstance(exc, UnitFailed) else None
    if not feedback or all(action_kind(p.action) in ("number", "structure") for p in unit):
        return ""
    wrote = [f'  {k}: "{v["after"]}"' for fam in _text_diff(st.d, snap).values()
             for k, v in fam.items() if isinstance(v["after"], str) and v["after"]]
    return "\n".join(["- an earlier attempt at this edit was made and undone. It wrote:",
                      *wrote, "  What was still wrong with it:",
                      *(f"  {line.strip()}" for line in feedback.splitlines() if line.strip())])


def _fail_unit(st, unit, exc, snap, note=""):
    """Record a unit's failure on its edits (before the state is put back:
    the log reads the writers' errors). `note` (`_attempt_note`) is kept
    for the same edit's writer in a later round (D-194)."""
    d = st.d
    for p in unit if note else ():
        st.history.failed_writes[edit_sig(p.action)] = {"round": st.history.round,
                                                         "note": note}
    # a programming error raises in a strict run; in a real one it is
    # recorded and the unit reads "internal error", never a failed edit
    bug = (errors.internal(exc, f"review unit {unit[0].finding.id}")
           or any(e.get("internal") for e in d.gen_errors[snap["gen_errors"]:]))
    # an impact-limit failure reads as any failed unit; it is flagged
    name = "UnitFailed" if isinstance(exc, UnitFailed) else type(exc).__name__
    log = [f"{name}: {exc}",
           *(f"writer error: {e['stage']}: {e['error']}"
             for e in d.gen_errors[snap["gen_errors"]:])]
    for p in unit:
        p.status = "carry_over"
        p.reason = ("internal error: " if bug else "unit failed: ") + _trunc(log[0], 300)
        p.failure_log = log
        p.over_impact = isinstance(exc, OverImpact)
        p.deferred = isinstance(exc, RewrittenThisRound)


def _plan_follows(st, snap):
    """The stage-1 plan follows the review (D-61): a claim the
    unit rewrote gets its new text as its plan entry, and its false-case
    line is retired, so the next round's claim writer and the plan anchor
    read the claim as the review left it rather than
    pulling it back to the material the review edited away. The entries
    live in the stage-1 result (the claim writer's planned-material block
    reads them; `index_graph` re-derives `d.planned` from it), which is
    replaced, never edited. Returns {claim: {"before", "after"}}."""
    d = st.d
    changed = {x: v for x, v in d.glossary.items()
               if x in snap["glossary"] and snap["glossary"][x] != v}
    if not changed:
        return {}
    planned = d.stage1.entries
    out = {x: {"before": e, "after": changed[x]}
           for x, e in planned.items() if x in changed}
    d.set_plan(d.stage1.with_entries(changed))
    for x, v in out.items():
        first = st.history.plan_edits.get(x, {}).get("before", v["before"])
        st.history.plan_edits[x] = {"round": st.history.round, "before": first,
                                    "after": v["after"]}
    return out


def _text_diff(d, snap):
    """Every text the unit changed: {family: {item: {"before", "after"}}}."""
    def lab(k):
        return "|".join(k) if isinstance(k, tuple) else k
    fams = {"propositions": (snap["glossary"], d.glossary),
            "relations": (snap["relations"], d.relations),
            "credence_texts": (snap["blurbs"], d.blurbs),
            "reports": ({k: (v or {}).get("text") for k, v in snap["evidence"].items()},
                        {k: (v or {}).get("text") for k, v in d.evidence_texts.items()}),
            "gate_texts": ({k: (v or {}).get("text") for k, v in snap["gate_texts"].items()},
                           {k: (v or {}).get("text") for k, v in d.gate_texts.items()}),
            "part_texts": (snap["constituents"], d.constituent_texts)}
    out = {}
    for fam, (a, b) in fams.items():
        ch = {lab(k): {"before": a.get(k), "after": v} for k, v in b.items() if a.get(k) != v}
        if ch:
            out[fam] = ch
    return out


def _write_unit_texts(st, unit, notes):
    """The texts one unit needs, each written ONCE with all its findings'
    notes (D-62):

    1. claim and definition rewrites, each with its whole cascade;
    2. per link: the reviewer's rewrite when asked (written against the new
       numbers, so a flip's direction follows), else a flip's direction
       fix; gates likewise;
    3. part texts; reports (a new observation, else an effect-clause
       rewrite, else a flip's direction fix); starting-credence texts;
    4. after any claim rewrite, every link at a rewritten claim is judged
       again by the edge check: a confirmed DIRECTION miss, or no verdict,
       fails the unit."""
    w = _UnitTexts(st, unit, notes)
    w.setting()
    w.claims()
    w.new_links()
    w.other_causes()
    w.aligned_links()
    w.links()
    w.gates()
    w.parts()
    w.reports()
    w.credences()
    w.check_mechanisms()
    w.check_aligned()
    w.check_new_links()
    w.check_rewritten()
    w.check_setting()
    w.check_necessity()


def _necessity(d):
    """{item: finding} of the necessity screen on the live texts."""
    return {tuple(str(f.get(k)) for k in ("item", "gate", "source", "target", "node")): f
            for f in qc_checks.necessity_screen(d.graph, d.relations, d.gate_texts,
                                                d.evidence_texts)}


def _held(st, check, key, what):
    """A text the reviewer's own rewrite just wrote, judged by the check
    that owns it (D-188): a flag fails the unit, its lines the second
    attempt's feedback. No verdict lets it stand: the sweep judges every
    edited text again."""
    lines, found, err = run_recheck(st, check, key)
    found = [f for f in found if not f.get("advisory")]
    if found and not err:
        why = said(lines, found)
        raise UnitFailed(f"the rewritten {what} fails its check: {_trunc(why, 300)}",
                         feedback=f"the rewritten {what} failed its check: {why}")


def unique_blocks(notes):
    """The feedback blocks of several elements' notes, each once, in order. A
    block is a "- " line and the lines indented under it. A finding about
    both aligned links is in both their notes, and the writer, which writes
    them in one call, read it twice."""
    seen, out = set(), []
    for note in notes:
        blocks = []
        for line in (note or "").splitlines():
            if line.startswith("- ") or not blocks:
                blocks.append(line)
            else:
                blocks[-1] += "\n" + line
        for b in blocks:
            if b.strip() and b not in seen:
                seen.add(b)
                out.append(b)
    return out


class _UnitTexts:
    """One unit's text writing (`_write_unit_texts`): its actions by type and
    the items written so far (`done`). Each method is one step."""

    def __init__(self, st, unit, notes):
        self.st, self.d, self.notes = st, st.d, notes
        self.acts = {}
        for p in unit:
            self.acts.setdefault(p.action.type, []).append(p)
        self.done, self.rewritten = set(), []
        self.added = [tuple(p.action.items) for p in self.acts.get("add_edge", [])]
        self.aligned = []
        self.flips = {tuple(p.action.items) for p in self.acts.get("flip_sign", [])}
        self.setting_before = None
        self.necessity_before = set(_necessity(self.d))

    def setting(self):
        """A setting edit (D-162): the sentence appended to the World line
        before any text of the unit is written."""
        for p in self.acts.get("add_setting_fact", []):
            self.setting_before = apply_setting(self.st, p.action.shared_fact)

    def check_setting(self):
        """Every item whose judge reads the setting, judged again (D-162)."""
        if self.setting_before is not None:
            check_setting(self.st, self.setting_before)

    def claims(self):
        """Claim and definition rewrites, each with its whole cascade."""
        st, d, notes, done = self.st, self.d, self.notes, self.done
        acts = self.acts
        for p in sorted(acts.get("rewrite_claim", []) + acts.get("rewrite_definition", [])
                        + acts.get("replace_fact", []), key=lambda p: p.index):
            x = p.action.items[0]
            if p.action.type == "rewrite_definition":
                done |= rewrite_definition(st, x, unit_feedback(p), notes,
                                           remove=subtract_only(p))
            else:
                write_once(st, ("claim", x))
                before = d.glossary.get(x)
                mode = ("replace" if p.action.type == "replace_fact" else
                        "remove" if subtract_only(p) else "passage")
                rewrite_claim_text(st, x, "\n".join([
                    note_for(st, notes, ("claim", x), unit_feedback(p)), CLAIM_RULES[mode]]),
                    mode=mode)
                # judged before the cascade: a refused rewrite costs no link text
                if mode == "remove" and new_words(before, d.glossary.get(x)):
                    raise UnitFailed(f"the edit of {x} for a minor finding brought in new words "
                                     f"({', '.join(new_words(before, d.glossary.get(x)))}): "
                                     "a minor finding's claim edit only removes words",
                                     feedback=ONLY_REMOVE.format(words=", ".join(
                                         new_words(before, d.glossary.get(x)))))
                st.claim_checks[x] = check_claim_edit(st, x, before,
                                                       replacing=(mode == "replace"))
                done |= claim_cascade(st, x, notes, done=done, before=before,
                                      fresh_report=(mode == "replace"))
                if mode == "replace":
                    check_replaced_gate(st, x)
            if p.action.type != "replace_fact" and any(x in k for k in d.gate_keys):
                check_gates_at(st, x)       # a gate claim, or an end of a gated link
            self.rewritten.append(x)

    def new_links(self):
        """A new link's account, written against its number (a deleted
        claim's texts went with it)."""
        st, notes, done = self.st, self.notes, self.done
        for k in self.added:
            if k in done:
                continue
            p = next(p for p in self.acts["add_edge"] if tuple(p.action.items) == k)
            write_once(st, ("link",) + k)
            regen_relations(st, [k], "\n".join([
                f"- this causal link is NEW: {k[0]} {action_direction(p.action)} {k[1]}; write its "
                "account for its number, by its own mechanism",
                note_for(st, notes, ("link",) + k)]))
            done.add(k)

    def other_causes(self):
        """The outcome's other causes: the model adds each cause's effect on
        its own, so an account that ran through the new cause's content
        still carries a link the model does not have (A6.10) — re-judged,
        and rewritten when it leans on the new cause (or the check gives no
        verdict)."""
        st, d, notes, done = self.st, self.d, self.notes, self.done
        for x, y in self.added:
            for z in sorted(z for z, tt in d.relations if tt == y and z != x):
                k = (z, y)
                if k in done:
                    continue
                _l, found, err = run_recheck(st, "edge", k)
                if not err and not any(x in (f.get("relies_on") or []) for f in found):
                    continue
                write_once(st, ("link",) + k)
                regen_relations(st, [k], "\n".join([
                    f"- {x} is now a cause of {y} in its own right (a new link); with {z} "
                    f"settled, this account must not run through anything {x} states",
                    note_for(st, notes, ("link",) + k)]))
                done.add(k)

    def aligned_links(self):
        """Two accounts of one outcome brought onto ONE fact (`align_links`,
        D-52): written together, each told the fact; judged again by
        `check_aligned`."""
        st, notes, done = self.st, self.notes, self.done
        for p in self.acts.get("align_links", []):
            y, x1, x2 = p.action.items
            keys = [k for k in ((x1, y), (x2, y)) if k not in done]
            for k in keys:
                write_once(st, ("link",) + k)
            if keys:
                regen_relations(st, keys, "\n".join([
                    f"- the accounts of {x1} -> {y} and {x2} -> {y} took opposite views of a "
                    f"fact the case never states. Both now take this as given: "
                    f"“{p.action.shared_fact.strip()}”. Write each account so it holds with "
                    "that fact true and says nothing against it; keep its mechanism, and "
                    "keep its strength words for its number",
                    *unique_blocks(note_for(st, notes, ("link",) + k) for k in keys)]))
                done |= set(keys)
            self.aligned.append((y, x1, x2))

    def links(self):
        """The reviewer's link rewrites, a flip's direction fix, and a swap's
        or a shift's strength fix."""
        st, notes, done, acts = self.st, self.notes, self.done, self.acts
        for k in sorted({tuple(p.action.items) for p in acts.get("regen_relation", [])} - done):
            write_once(st, ("link",) + k)
            regen_relations(st, [k], note_for(st, notes, ("link",) + k))
            done.add(k)
        for k in sorted(self.flips - done):
            write_once(st, ("link",) + k)
            fix_relation_direction(st, *k, note=st.notes.get(("link",) + k))
            done.add(k)
        # a swap or a shift: each text's strength words follow its new number # D-63
        swapped = {(x, p.action.items[0]) for p in acts.get("swap_weights", [])
                   for x in p.action.items[1:]}
        swapped |= {tuple(p.action.items) for p in acts.get("shift_weight", [])}
        for k in sorted(swapped - done):
            write_once(st, ("link",) + k)
            fix_relation_strength(st, *k, note=st.notes.get(("link",) + k))
            done.add(k)

    def gates(self):
        """The reviewer's gate-text rewrites, then a flipped link's gates."""
        st, d, notes, done = self.st, self.d, self.notes, self.done
        for p in self.acts.get("regen_gate_text", []):
            key = gate_key(d, *p.action.items)
            if ("gate",) + key not in done:
                write_once(st, ("gate",) + key)
                regen_gate(st, key, note_for(st, notes, ("gate",) + key))
                _held(st, "gate_text", key, f"gate text of {key[0]} on {key[1]}->{key[2]}")
                done.add(("gate",) + key)
        for key in [k for k in d.gate_keys if (k[1], k[2]) in self.flips]:
            if ("gate",) + key not in done:
                write_once(st, ("gate",) + key)
                fix_gate_direction(st, key, note=st.notes.get(("gate",) + key))
                done.add(("gate",) + key)

    def parts(self):
        st, notes, done = self.st, self.notes, self.done
        for p in self.acts.get("regen_part_text", []):
            k = tuple(p.action.items)
            if k not in done:
                write_once(st, ("part",) + k)
                regen_parts(st, k[1], [k], note_for(st, notes, ("part",) + k))
                done.add(k)

    def reports(self):
        """A report's "Given this, …" clause carries its strength and nothing
        else, so a shifted or flipped report always gets it rewritten for the
        new number (D-63)."""
        st, notes, done, acts = self.st, self.notes, self.done, self.acts
        reports = sorted({p.action.items[0] for t in ("regen_observation", "regen_report_effect",
                                                      "flip_report", "shift_report")
                          for p in acts.get(t, [])})
        for x in reports:
            if ("report", x) in done:
                continue
            write_once(st, ("report", x))
            note = note_for(st, notes, ("report", x))
            if any(p.action.items[0] == x for p in acts.get("regen_observation", [])):
                regen_observation(st, x, note)
                report_passes_observation(
                    st, x, lambda fb, x=x, note=note: regen_observation(st, x, f"{note}\n{fb}"))
                # a new report is held to its number as a new sentence is (D-188)
                self.new_report_at_its_number(x)
            elif any(p.action.items[0] == x for p in acts.get("regen_report_effect", [])):
                flipped = any(p.action.items[0] == x for p in acts.get("flip_report", []))
                rewrite_effect(st, x, ("The report now counts the OTHER WAY. " if flipped else "")
                               + "Fix this problem: " + note + " " + BARE_CURRENT, bare=True)
                if not flipped:
                    report_reads_at_its_number(st, x)
            elif any(p.action.items[0] == x for p in acts.get("flip_report", [])):
                # the kept reasons were written for the other way: the
                # sentence becomes bare, and is held to the report check
                # (D-63, G9 REV-02)
                rewrite_effect(st, x, "The report now counts the OTHER WAY. " + BARE_CURRENT,
                               bare=True)
                report_reads_at_its_number(st, x)
            else:
                if x in st.kept_reports:
                    # the new report that read at this step: kept, and its
                    # strength sentence written for the moved number (D-195)
                    self.d.evidence_texts[x] = copy.deepcopy(st.kept_reports[x])
                rewrite_effect(st, x, BARE_STRENGTH, bare=True)
                # the reviewer's step is held to the report check too # D-63
                report_reads_at_its_number(st, x)
            done.add(("report", x))

    def new_report_at_its_number(self, x):
        """A new report is held to its number (D-188). One that reads at
        another step, for a critical or major finding and with a step its
        number may move to, is KEPT for the `shift_report` that takes the
        finding over (`plan.alternative_units`, D-195): the unit fails with
        no second attempt, since the report itself passed its check. Any
        other miss is its writer's to answer once more."""
        st = self.st
        try:
            report_reads_at_its_number(st, x, rewritten=True)
        except UnitFailed as exc:
            major = any(p.finding.severity in ("critical", "major")
                        for p in self.acts["regen_observation"] if p.action.items[0] == x)
            move = shift_to_reading(st, x) if major and "must move" in str(exc) else None
            if move is not None and check_action(st, move) is None:
                st.kept_reports[x] = copy.deepcopy(self.d.evidence_texts[x])
                exc.again = False
            raise

    def credences(self):
        """The reviewer's starting-credence rewrites; then an outcome that
        gained or lost a cause keeps its number, and its text is judged
        again and rewritten when flagged."""
        st, d, notes, done = self.st, self.d, self.notes, self.done
        for p in self.acts.get("regen_credence", []):
            x = p.action.items[0]
            if ("cred", x) not in done:
                write_once(st, ("cred", x))
                regen_credence(st, x, note_for(st, notes, ("cred", x), unit_feedback(p)))
                _held(st, "credence", x, f"starting-credence text of {x}")
                done.add(("cred", x))
        for y in sorted(st._struct_outcomes):
            if ("cred", y) in done or y not in d.blurbs or y not in d.glossary:
                continue
            lines, _f, err = run_recheck(st, "credence", y)
            if err:
                lines = [f"- the causes of {y} changed; write its text for the case "
                         "as it now stands"]
            if lines:
                write_once(st, ("cred", y))
                regen_credence(st, y, "\n".join([*lines, note_for(st, notes, ("cred", y))]))
                done.add(("cred", y))

    def check_necessity(self):
        """No text the unit wrote may say near-certainty words under a
        faint, weak or moderate number (the necessity screen, zero calls;
        D-188): 5 of the 13 regressions the 1.1.0 sweeps found on edited
        texts were these."""
        new = {k: f for k, f in _necessity(self.d).items() if k not in self.necessity_before}
        if new:
            what = "; ".join(" ".join(str(f.get("note") or "").split()) for f in new.values())
            raise UnitFailed(f"a text the edit wrote says near-certainty words under a modest "
                             f"number: {_trunc(what, 300)}",
                             feedback="the new text says near-certainty words where its "
                                      f"strength is modest: {what}. Say it without them.")

    def check_mechanisms(self):
        """Every link account the unit wrote is judged by the mechanism check
        (D-62): an account about a fact near one of its claims, or with
        no way the cause brings the outcome about, is rewritten ONCE with the
        judge's reading; still flagged, or no verdict, fails the unit."""
        st, d, notes = self.st, self.d, self.notes
        for k in sorted(st._unit_links):
            if k not in d.relations:
                continue
            lines, found, err = run_recheck(st, "mechanism", k)
            if not err and not found:
                continue
            if err:
                raise UnitFailed(f"the mechanism check of {k[0]}->{k[1]} gave no verdict")
            regen_relations(st, [k], "\n".join([*lines, note_for(st, notes, ("link",) + k)]))
            _l, found, err = run_recheck(st, "mechanism", k)
            if err or found:
                raise UnitFailed(f"{k[0]}->{k[1]} still gives no mechanism of its own: "
                                 + ("no verdict" if err else
                                    _trunc(found[0].get("note") or str(found[0]), 200)))

    def check_aligned(self):
        """An aligned pair: the outcome's accounts are read together again
        (the link-consistency check), and neither rewritten account may clash
        with any account at the outcome: not with each other, nor with a
        co-cause the rewrite now contradicts (G4 5.5: an n7/n9 alignment left
        a new n10/n7 clash at n9 unchecked). Each account must still read at
        its number (the edge check)."""
        st = self.st
        for y, x1, x2 in self.aligned:
            _l, found, err = run_recheck(st, "link_consistency", y)
            if err:
                raise UnitFailed(f"the link-consistency check of {y} gave no verdict")
            clash = next((c for f in found for c in (f.get("conflicts") or [])
                          if {x1, x2} & set(c.get("pair") or ())), None)
            if clash is not None:
                p, q = sorted(clash.get("pair") or (x1, x2))
                still = "still " if {p, q} == {x1, x2} else "now "
                about = _trunc(repr(clash.get("fact") or ""), 160)
                raise UnitFailed(f"{p}->{y} and {q}->{y} {still}assume opposite things about "
                                 + about, feedback=f"the accounts {p}->{y} and {q}->{y} "
                                 f"{still}assume opposite things about {about}")
            for k in ((x1, y), (x2, y)):
                lines, found, err = run_recheck(st, "edge", k)
                if err:
                    raise UnitFailed(f"the strength check of {k[0]}->{k[1]} gave no verdict")
                bad = [f for f in found if f.get("kind") in ("direction", "magnitude")]
                if bad:
                    raise UnitFailed(f"aligned, {k[0]}->{k[1]} no longer reads at its number "
                                     f"({bad[0].get('kind')}): "
                                     + _trunc(bad[0].get("note", ""), 200),
                                     feedback=f"{k[0]}->{k[1]} no longer reads at its "
                                              f"strength: {said(lines, bad)}")

    def check_new_links(self):
        for k in self.added:
            lines, found, err = run_recheck(self.st, "edge", k)
            if err:
                raise UnitFailed(f"the direction check of the new link {k[0]}->{k[1]} "
                                 f"gave no verdict")
            bad = [f for f in found if f.get("kind") == "direction"]
            if bad:
                raise UnitFailed(f"the new link {k[0]}->{k[1]} reads the other way from its "
                                 "number: " + _trunc(bad[0].get("note", ""), 200),
                                 feedback=f"{k[0]}->{k[1]} reads the other way from its "
                                          f"direction: {said(lines, bad)}")

    def check_rewritten(self):
        """Every link at a rewritten claim is judged again by the edge check;
        a rewrite that added or substituted words also gets the strength
        re-check (ruling Q35)."""
        st, d = self.st, self.d
        for x in self.rewritten:
            for k in links_at(d, x):
                if k not in d.relations:
                    continue
                lines, found, err = run_recheck(st, "edge", k)
                if err:
                    raise UnitFailed(f"the direction re-check of {k[0]}->{k[1]} gave no verdict")
                bad = [f for f in found if f.get("kind") == "direction"]
                if bad:
                    raise UnitFailed(f"after the rewrite of {x}, {k[0]}->{k[1]} reads the "
                                     f"other way from its number: "
                                     + _trunc(bad[0].get("note", ""), 200),
                                     feedback=f"with the new wording of {x}, {k[0]}->{k[1]} "
                                     f"reads the other way from its direction: "
                                     f"{said(lines, bad)}")
            if (st.claim_checks.get(x) or {}).get("kind") in ("additive", "substitutive"):
                check_strength_after_rewrite(st, x)
