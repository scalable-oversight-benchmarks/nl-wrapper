"""Writing the plan: one call writes one entry per slot of every strand and
gate strand against the graph's slot sketch (`slots.sketch`); a replan
rewrites or passage-edits the slots found wanting, with the previous plan
in view."""

from ..schemas import BranchPlan, BranchReplan
from ..util import natural_key
from . import slots
from .prompts import BRANCH_SYSTEM

#: an entry's words: "at most 30" stated, 4-40 enforced (D-77's slack),
#: re-asked per slot like any other slot it got wrong (D-10) # G9 P27
ENTRY_WORDS = (4, 40)


def entry_words_ok(entry):
    """Whether an entry's length is within ENTRY_WORDS."""
    lo, hi = ENTRY_WORDS
    return lo <= len(str(entry or "").split()) <= hi


def planner_system(sk, hypothesis, world, tone):
    """The planner's system prompt: BRANCH_SYSTEM, then the run-stable
    hypothesis, world, tone and sketch — the same for the first plan,
    every replan and every re-ask of a run, so the user message carries
    only the per-call parts (D-76's layout) # G9 P31"""
    return "\n".join([BRANCH_SYSTEM, "", f"HYPOTHESIS under debate: {hypothesis}",
                      f"WORLD: {world}", f"TONE: {tone}", "",
                      *slots.sketch_lines(sk)])


def plan_lines(plan, sk):
    """The plan as the audits and the replan read it: each strand's label,
    then its slots' entries, in sketch order."""
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    lines = []
    for s in sk["strands"] + sk["gates"]:
        lines.append(f"  [{s['label']}]")
        for n in s["slots"]:
            lines.append(f"      {n}: {ent.get(n, '(no entry)')}")
            if alt.get(n):
                lines.append(f"          if it fails: {alt[n]}")
    return lines


def plan_error(plan, sk):
    """What a plan is missing against the sketch, or None."""
    labels = {h.branch_id for h in plan.branch_hints}
    edges = {g.edge for g in plan.gate_strands or []}
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    miss = [s["label"] for s in sk["strands"] if s["label"] not in labels]
    miss += [g["edge"] for g in sk["gates"] if g["edge"] not in edges]
    slots_missing = [n for s in sk["strands"] + sk["gates"] for n in s["slots"]
                     if not ent.get(n, "").strip() or not alt.get(n, "").strip()]
    if not miss and not slots_missing:
        return None
    return ("the plan must cover every strand and slot exactly as given; "
            + (f"missing strands: {', '.join(miss)}; " if miss else "")
            + (f"slots without an entry or an if_false: "
               f"{', '.join(slots_missing)}" if slots_missing else ""))


def _finish(plan):
    """The unkeyed `subtopics` mirror of each strand's entries (readers of
    pre-slot plans)."""
    for h in plan.branch_hints:
        h.subtopics = [e.entry for e in h.slots]
    return plan


def ask_plan(client, sk, hypothesis, world, tone,
              feedback=None, previous=None, allowed=None, edit=frozenset()):
    """One planner call. The first plan is kind "branches" (default effort) and
    covers every strand and slot. A REPLAN — `feedback` holding the full
    previous plan and the findings, each assigned to one slot — is kind
    "branches_replan" (the same system prompt and sketch, at the client's
    default effort) and returns ONLY the slots `allowed` names: they are
    merged onto `previous`, and every other entry is kept as written,
    whatever the model returns (`merge_replan`). The slots in `edit` (a
    subset of `allowed`) are EDITED IN PLACE: the replan returns passage
    edits for them (`BranchReplan.edits`, applied by `apply_edits`), never
    a new entry.

    Every answer is judged SLOT BY SLOT (`_slots_ok`): each slot it got
    right is kept, and only the slots it got wrong — without an entry or an
    if_false, a named slot returned unchanged, an edit that does not apply —
    are asked for again, once, in a call that shows the plan as it now
    stands and names just those slots; a re-ask never throws away the good
    output (D-10). Still wrong after it: a slot to rewrite keeps
    its previous entry; a slot to edit falls back to a whole entry an answer
    gave, else stays as it was; a first plan's slot is left without one."""
    kind = "branches_replan" if feedback else "branches"
    edit = set(edit or ()) & set(allowed or ())
    system = planner_system(sk, hypothesis, world, tone)
    parts = []
    if feedback:
        parts.append(feedback + "\n")
    if allowed is None:
        parts.append("Return `branch_hints` — one per strand of the sketch, keyed by "
                     "its label as `branch_id`, each with one `slots` entry "
                     "per slot (node_id, entry, if_false) — and "
                     "`gate_strands` — one per GATE STRAND, keyed by its link "
                     "as `edge` (\"source->target\"), each with its `slots`.")
    else:
        parts.append("Return `branch_hints` only for the strands holding a "
                     "slot named above to be rewritten — each keyed by its "
                     "label as `branch_id`, with ONLY those slots — and "
                     "`gate_strands` the same way, keyed by `edge`"
                     + (". Return `edits` for every slot marked EDIT IN PLACE "
                        "(node_id, old — a passage of its current entry copied "
                        "verbatim, long enough to occur only once — new — the "
                        "words that stand in its place — and if_false, empty "
                        "unless the edit changes what holds instead); give no "
                        "new entry for those slots." if edit else
                        "; leave `edits` empty." if allowed is not None else "."))
    user = "\n".join(parts)
    first = allowed is None
    schema = BranchPlan if first else BranchReplan
    want = (set(allowed) if not first else
            {n for st in sk["strands"] + sk["gates"] for n in st["slots"]})
    # the plan as it stands: the previous plan for a replan, an empty one
    # (every strand and slot, no entries) for a first plan
    base = previous if not first else _skeleton(sk)
    answers, todo, prompt = [], set(want), user
    for _attempt in range(2):
        ans = client.structured(kind=kind, schema=schema, system=system,
                                user=prompt)
        answers.append(ans)
        good = _slots_ok(ans, todo, edit & todo, previous, first)
        base = apply_edits(merge_replan(base, ans, sk, good - edit),
                           ans.edits if isinstance(ans, BranchReplan) else [],
                           good & edit)
        if first:
            _carry_strand_fields(base, ans)
        todo -= good
        if not todo:
            break
        prompt = (user + "\n\nYOUR ANSWER WAS KEPT for every slot it got right; "
                  "THE PLAN AS IT NOW STANDS:\n" + "\n".join(plan_lines(base, sk))
                  + f"\n\nThese slots still need an answer — "
                  f"{_slots_error(ans, todo, edit, previous, first)}. Return ONLY "
                  f"these slots: {', '.join(sorted(todo, key=natural_key))}"
                  + (" — `edits` for the ones marked EDIT IN PLACE, a new entry "
                     "for the others" if todo & edit else "") + ".")
    # a slot to edit whose edits never applied falls back to a whole entry
    # an answer gave (the latest), else stays as it was
    for n in sorted(todo & edit, key=natural_key):
        for ans in reversed(answers):
            if slots.entries_of(ans).get(n, "").strip():
                base = merge_replan(base, ans, sk, {n})
                break
    # a slot whose only fault, after its re-ask, is its length keeps the
    # latest such entry (an over-long entry beats none, or a stale one)
    for n in sorted(todo - edit, key=natural_key):
        for ans in reversed(answers):
            if n in _slots_ok(ans, {n}, set(), previous, first, bound=False):
                base = merge_replan(base, ans, sk, {n})
                break
    return _finish(base)


def _skeleton(sk):
    """An empty plan: every strand and gate strand of the sketch, every
    slot without an entry — what a first plan's answers are merged into."""
    from ..schemas import BranchHint, GateHint, SlotEntry
    return BranchPlan(
        branch_hints=[BranchHint(branch_id=st["label"],
                                 slots=[SlotEntry(node_id=n, entry="", if_false="")
                                        for n in st["slots"]])
                      for st in sk["strands"]],
        gate_strands=[GateHint(edge=g["edge"],
                               slots=[SlotEntry(node_id=n, entry="", if_false="")
                                      for n in g["slots"]])
                      for g in sk["gates"]])


def _carry_strand_fields(base, ans):
    """A first plan's strand-level fields an answer gave (the retired
    territories, read from old answers), onto the merged plan."""
    dom = {h.branch_id: h.domain for h in ans.branch_hints if h.domain}
    gdom = {g.edge: g.gate_domain for g in ans.gate_strands or [] if g.gate_domain}
    for h in base.branch_hints:
        h.domain = h.domain or dom.get(h.branch_id, "")
    for g in base.gate_strands or []:
        g.gate_domain = g.gate_domain or gdom.get(g.edge, "")


def _slots_ok(ans, todo, edit, previous, first, bound=True):
    """The slots of `todo` this answer got right: a slot to edit (in
    `edit`) whose edits all apply; any other slot with an entry and an
    if_false — and, in a replan, an entry that changed — whose entry is
    within ENTRY_WORDS (`bound`)."""
    ent, alt = slots.entries_of(ans), slots.if_false_of(ans)
    old = slots.entries_of(previous) if previous is not None else {}
    ok = _edits_ok(ans, edit, previous) if edit else set()
    for n in todo - edit:
        if not ent.get(n, "").strip() or not alt.get(n, "").strip():
            continue
        if not first and n in old and _norm(ent[n]).lower() == _norm(old[n]).lower():
            continue
        if bound and not entry_words_ok(ent[n]):
            continue
        ok.add(n)
    return ok


def _slots_error(ans, bad, edit, previous, first):
    """What an answer got wrong about the slots in `bad`, in one line."""
    ent, alt = slots.entries_of(ans), slots.if_false_of(ans)
    whole = sorted(bad - edit, key=natural_key)
    miss = [n for n in whole if not ent.get(n, "").strip() or not alt.get(n, "").strip()]
    long = [n for n in whole if n not in miss and not entry_words_ok(ent[n])]
    same = [n for n in whole if n not in miss and n not in long]
    errs = []
    if miss:
        errs.append(("slots without an entry or an if_false: " if first else
                     "slots named for a rewrite without an entry or an if_false: ")
                    + ", ".join(miss))
    if long:
        errs.append("entries outside the length: " + ", ".join(
            f"{n} ({len(ent[n].split())} words)" for n in long)
            + " — each entry is at most 30 words")
    if same:
        errs.append(f"slots returned unchanged: {', '.join(same)} — every slot "
                    f"named above must get a NEW entry")
    if bad & edit:
        errs.append(_edit_error(ans, bad & edit, previous))
    return "; ".join(errs)


def _norm(s):
    return " ".join(str(s or "").split())


def _edits_ok(plan, edit, previous):
    """The slots of `edit` whose edits all apply to their current entry
    (each `old` found in it) and change it."""
    cur = slots.entries_of(previous) if previous is not None else {}
    by = {}
    for e in (plan.edits if isinstance(plan, BranchReplan) else []):
        by.setdefault(e.node_id.strip(), []).append(e)
    ok = set()
    for n in edit:
        es = by.get(n) or []
        if es and all(_norm(e.old) and _norm(e.old) in _norm(cur.get(n, ""))
                      and _norm(e.new) != _norm(e.old) for e in es):
            ok.add(n)
    return ok


def _edit_error(plan, edit, previous):
    """What a replan got wrong about the slots to edit in place — an edit
    missing, quoting a passage not in the entry, or changing nothing — or
    None."""
    bad = sorted(set(edit) - _edits_ok(plan, edit, previous), key=natural_key)
    return (f"slots to EDIT IN PLACE without an edit that applies: "
            f"{', '.join(bad)} — each needs `edits` whose `old` is copied "
            f"verbatim from its current entry and whose `new` differs"
            if bad else None)


def apply_edits(plan, edits, edit):
    """`plan` with each slot of `edit` changed by its passage edits, in
    order: `old` (matched verbatim, else ignoring spacing) replaced once by
    `new`; a non-empty `if_false` replaces the slot's if_false."""
    out = plan.model_copy(deep=True)
    by = {}
    for e in edits:
        if e.node_id.strip() in edit:
            by.setdefault(e.node_id.strip(), []).append(e)
    for h in list(out.branch_hints) + list(out.gate_strands or []):
        for s in h.slots:
            for e in by.get(s.node_id, []):
                if e.old and e.old in s.entry:
                    s.entry = s.entry.replace(e.old, e.new, 1)
                elif _norm(e.old) and _norm(e.old) in _norm(s.entry):
                    s.entry = _norm(s.entry).replace(_norm(e.old), _norm(e.new), 1)
                if _norm(e.if_false):
                    s.if_false = e.if_false
    return out


def merge_replan(previous, replan, sk, slot_ids):
    """The previous plan with ONLY the named slots' entries taken from the
    replan — every other entry exactly as it was."""
    new, new_alt = slots.entries_of(replan), slots.if_false_of(replan)
    out = previous.model_copy(deep=True)
    for h in list(out.branch_hints) + list(out.gate_strands or []):
        for e in h.slots:
            if e.node_id in slot_ids and new.get(e.node_id, "").strip():
                e.entry = new[e.node_id]
                e.if_false = new_alt.get(e.node_id, e.if_false)
    return out


def strand_slots(sk, label):
    return next((s["slots"] for s in sk["strands"] + sk["gates"]
                 if s["label"] == label), [])
