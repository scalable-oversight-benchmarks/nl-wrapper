"""Step 2, the pre-screen: which findings become edits (`prescreen`), and the
alternative units a finding can take (`alternative_units`)."""
import json

from ..schemas import (
    ReviewAction,
)
from ..util import trunc as _trunc
from .actions import action_of
from .bands import band_index, current_band, report_band
from .catalogue import (
    ALSO_ACTIONS,
    BAND_NAMES,
    CLAIM_REWRITES,
    K_SHIFT_REPORT,
    LIMITS,
    RECORD_ONLY_CATEGORIES,
    RECORD_ONLY_EDITS,
    STRUCTURE_EXECUTED,
)
from .legality import action_kind, action_size, check_action, check_proposal, touch_keys
from .state import Planned, whole_of


def _as_definition_rewrite(st, a):
    """A `rewrite_claim` on a definition's whole or part is a
    `rewrite_definition`: it gets the definition check and the part texts
    (D-68)."""
    if a.type == "rewrite_claim" and a.items:
        x = a.items[0]
        if x in st.d.parts_of or whole_of(st.d, x):
            return a.model_copy(update={"type": "rewrite_definition"})
    return a


#: the actions on a claim's report, which name the claim
REPORT_ACTIONS = ("shift_report", "flip_report", "regen_report_effect", "regen_observation")


def _report_on_claim(st, a):
    """A report action names its claim; a reviewer who named the report
    variable itself (`n6-ve`, its `evidence_for` in the document) means
    that claim's report (nested-1008 I7: refused as "n6-ve has no report")."""
    if a.type in REPORT_ACTIONS and a.items:
        claim = {v["id"]: v["evidence_for"] for v in json.loads(st.doc).get("variables", [])
                 if v.get("evidence_for")}.get(a.items[0])
        if claim:
            return a.model_copy(update={"items": [claim, *a.items[1:]]})
    return a


def _record_only(st, f):
    """True when a finding covers both claims of a record-only pipeline
    entry (a strand-level cluster finding): recorded, unless its edit is a
    claim edit on the words it quotes (D-68)."""
    items = {i for x in f.items for i in x.split("->")}
    return any(set(pair) <= items for pair in st.record_only_pairs)


def gate_rewrite_for(st, a):
    """The gate-text rewrite that always precedes a `delete_gate` (D-68):
    the gate's own text, rewritten with the finding as
    feedback — does a rewrite alone fix it? None for a non-gate."""
    g = a.items[0] if a.items else None
    key = next((k for k in st.d.gate_keys if k[0] == g), None)
    if key is None:
        return None
    return ReviewAction(type="regen_gate_text", items=[g, key[2]],
                        rationale=("tried before the proposed deletion: can a rewrite "
                                   "of the gate's text fix it? " + (a.rationale or "")).strip())


def _text_alternative(st, a):
    """The text rewrite that fits the text to the number when a number edit
    is refused for moving the hypothesis too far: a link's account, or a
    report's observation. None for a swap (two links). It never carries the
    number edit's own rationale ("raise it two steps"): the text keeps the
    number. Tried only after that failure (`alternative_units`)."""
    if a.type in ("flip_sign", "shift_weight"):
        return ReviewAction(type="regen_relation", items=list(a.items), rationale=KEEP_NUMBER)
    if a.type in ("flip_report", "shift_report"):
        return ReviewAction(type="regen_observation", items=list(a.items),
                            rationale=KEEP_NUMBER)
    return None


#: the rationale of the text rewrite that replaces a number edit over the
#: impact limit
KEEP_NUMBER = ("the number edit was refused (it moved the hypothesis too far once every "
               "item is revealed): KEEP the number and write the text so it conveys the "
               "number's direction and strength.")


def _over_impact(p):
    """Whether a failed unit failed on the review's impact limit."""
    return p.over_impact


def prescreen(st, result):
    """Choose each finding's legal action (else its fallback, else record),
    merge actions that touch one item into units, refuse contradictions, and
    admit units by priority within the limits. Returns (units, planned):
    `units` is a list of lists of Planned, in execution order."""
    planned = []
    for i, f in enumerate(result.findings):
        chosen, why_not, proposed = _choose(st, f, i, _candidates(st, f), planned)
        if chosen is not None:
            planned.append(chosen)
            planned += _also(st, f, i, chosen)
        elif not proposed:
            planned.append(Planned(finding=f, index=i, status="record",
                                   reason="; ".join(why_not)))
    _refuse_contradictions(st, [p for p in planned if p.status == "pending"])
    units = _merge_units(st, [p for p in planned if p.status == "pending"])
    return _admit(units), planned


def _also(st, f, i, chosen):
    """The finding's further rewrites (`ReviewFinding.also`, D-211): one for
    each OTHER text it names that carries the fault itself, carried out in
    the chosen edit's unit and judged with it. A finding took one action,
    and one that named several texts had one mended and the edit undone
    because the others still carried the fault. Text and report rewrites
    only (`ALSO_ACTIONS`), each held to its own legality; one whose text the
    finding's edits already rewrite is dropped, with the reason on the
    chosen edit."""
    if chosen.status != "pending" or not f.also:
        return []
    taken, out, dropped = set(touch_keys(st, chosen.action)[0]), [], []
    for a in f.also:
        if not a or not a.type:
            continue
        a = _report_on_claim(st, a)
        why = (f"{a.type} is not a text or report rewrite" if a.type not in ALSO_ACTIONS
               else _why_not_edit(st, f, a, action_kind(a)))
        keys = set(touch_keys(st, a)[0]) if why is None else set()
        if why is None and keys & taken:
            why = "this finding's edits already rewrite its text"
        if why is not None:
            dropped.append(f"also {a.type} {list(a.items)} dropped: {why}")
            continue
        taken |= keys
        out.append(Planned(finding=f, index=i, action=a, also=True, size=action_size(st, a)))
    if dropped:
        chosen.reason = "; ".join(x for x in (chosen.reason, *dropped) if x)
    return out


def _candidates(st, f):
    """A finding's candidate actions, in the order they are tried: its
    action, then its fallback (a structure edit before a claim rewrite),
    with a gate-text rewrite before any gate deletion."""
    cands = []
    pair = [(f.action, False), (f.fallback, True)]
    if (f.fallback and f.fallback.type in STRUCTURE_EXECUTED and f.action
            and f.action.type in CLAIM_REWRITES):
        # wherever a structure edit is legal it wins over a claim rewrite
        # (ruling Q37): a rewrite's new words reach every claim it is held
        # against; the rewrite stays as the runtime alternative # D-68
        pair.reverse()
    for a, is_fb in pair:
        if not a or not a.type:
            continue
        a = _report_on_claim(st, a)
        cands.append((a, is_fb))
        if a.type == "delete_gate":
            # a gate-text rewrite ALWAYS runs before a gate deletion, to
            # see whether a rewrite can fix it # D-68
            rw = gate_rewrite_for(st, a)
            if rw is not None:
                cands.append((rw, True))
    return cands


def _choose(st, f, i, cands, planned):
    """The first legal candidate as a Planned edit (or None), the reasons
    the others were refused, and whether a structure proposal was recorded
    (appended to `planned`)."""
    why_not, proposed = [], False
    for ci, (a, is_fb) in enumerate(cands):
        k = action_kind(a)
        if k == "structure" and a.type in STRUCTURE_EXECUTED:
            why = _why_not_structure(st, f, a)
            if why is None:
                return (Planned(finding=f, index=i, action=a, fallback_used=is_fb,
                                size=action_size(st, a), reason="; ".join(why_not),
                                alts=[(b, fb) for b, fb in cands[ci + 1:]
                                      if action_kind(b) != "structure"]),
                        why_not, proposed)
            why_not.append(f"{a.type} refused: {why}")
            continue
        if k == "structure":
            why = check_proposal(st, a)
            planned.append(Planned(finding=f, index=i, action=a, status="proposal",
                                   reason=("legal proposal" if why is None
                                           else f"illegal proposal: {why}"),
                                   size=action_size(st, a), fallback_used=is_fb))
            proposed = True
            continue
        a = _as_definition_rewrite(st, a)
        why = _why_not_edit(st, f, a, k)
        if why is None:
            return (Planned(finding=f, index=i, action=a, fallback_used=is_fb,
                            status="record" if k == "record" else "pending",
                            size=action_size(st, a), reason="; ".join(why_not),
                            alts=_alternatives(st, a, k, cands[ci + 1:])),
                    why_not, proposed)
        why_not.append(f"{a.type} refused: {why}")
    return None, why_not, proposed


def _why_not_structure(st, f, a):
    """Why an executable structure edit is refused for finding `f`, or None."""
    why = check_proposal(st, a)
    if why is None and f.severity not in ("critical", "major"):
        why = "structure edits need a critical or major finding"
    cat = (f.category or "").lower()
    if why is None and cat in RECORD_ONLY_CATEGORIES \
            and a.type not in RECORD_ONLY_EDITS.get(cat, ()):
        why = f"{f.category} findings are recorded only (advisory for now)"
    if why is None and cat == "insinuation" and st.d.hyp_id not in a.items:
        why = "an insinuation finding takes a link at the hypothesis only"
    if why is None and _record_only(st, f):
        why = "it compares whole branches (a strand-level cluster finding): record only"
    return why


#: the restricted edits a minor finding may take (D-203); the setting
#: sentence and a fact replacement need a critical or major finding
MINOR_RESTRICTED = ("rewrite_claim", "rewrite_definition", "regen_observation")
#: the number edits a minor finding may take (D-224): a link's or a
#: report's strength that reads ONE step from its number moves that one
#: step. A swap, a flip, and a shift of two steps or more need a critical
#: or major finding (a gap that wide is major by the rubric's A5)
MINOR_NUMBER = ("shift_weight", "shift_report")


def minor_shift(st, a):
    """Whether `a` is a shift of exactly one scale step: the one number
    edit a minor finding may take (D-224)."""
    rec = action_of(a) if a.type in MINOR_NUMBER else None
    moves = rec.band_target(st, a) if rec else {}
    return bool(moves) and all(abs(bi - current_band(st, q)) == 1 for q, bi in moves.items())


def _why_not_edit(st, f, a, k):
    """Why a text or number edit of kind `k` is refused for finding `f`, or
    None."""
    why = check_action(st, a)
    if why is None and k in ("restricted", "number") and \
            f.severity not in ("critical", "major") and \
            a.type not in MINOR_RESTRICTED and not minor_shift(st, a):
        # a minor finding changes nothing a judge concludes: the model
        # never moves for prose (D-68), except by one step where a
        # strength reads one step from its number (D-224). A claim,
        # definition-member or report rewrite is open to it (D-203), held
        # to the same checks as any other; a starting-credence text is a
        # text edit, open to it already (D-154)
        why = (f"a minor finding's {a.type} moves one step only"
               if a.type in MINOR_NUMBER else
               f"{k} edits need a critical or major finding")
    cat = (f.category or "").lower()
    if why is None and k != "record" and cat in RECORD_ONLY_CATEGORIES \
            and a.type not in RECORD_ONLY_EDITS.get(cat, ()):
        why = f"{f.category} findings are recorded only (advisory for now)"
    if why is None and k != "record" and _record_only(st, f) and \
            not (a.type in CLAIM_REWRITES and (f.quote or "").strip()):
        why = ("it compares whole branches (a strand-level cluster finding): only a "
               "claim edit on the quoted words carrying the tie acts on it")
    return why


def _alternatives(st, a, k, rest):
    """The runtime alternatives of a chosen edit (`rest`: the candidates
    after it)."""
    if k == "number":
        # over the impact limit, the text is fitted to the number instead:
        # the reviewer's text fallback, else the matching text rewrite
        alts = [(b, fb) for b, fb in rest if action_kind(b) not in ("number", "structure")]
        return alts or [(b, True) for b in [_text_alternative(st, a)] if b]
    if a.type == "regen_report_effect":
        # a report that reads off its number once its sentence is bare:
        # the reviewer's shift_report takes it over
        return [(b, fb) for b, fb in rest if b.type == "shift_report"]
    # any other edit: every candidate the reviewer gave after it, tried in
    # order when its unit fails or is refused (user, 2026-11-09: G4's n4
    # replace_fact failed and its gate-text fallback was never tried)
    return list(rest)


def _refuse_contradictions(st, live):
    """Edits that contradict each other on one quantity are refused."""
    by_q = {}
    for p in live:
        for q, t in touch_keys(st, p.action)[1].items():
            by_q.setdefault(q, []).append((p, t))
    for q, entries in by_q.items():
        if len(entries) < 2:
            continue
        kinds = [t for _p, t in entries]
        bad = ("flip_sign" in kinds or "flip_report" in kinds
               or any(t in STRUCTURE_EXECUTED for t in kinds))
        if not bad and all(t in ("shift_weight", "shift_report") for t in kinds):
            dirs = {(band_index(p.action.to_band) or 0) > current_band(st, q) for p, _t in entries}
            bad = len(dirs) > 1
        if bad:
            for p, _t in entries:
                p.status, p.reason = "refused", "contradictory edits on one quantity"


def _merge_units(st, live):
    """The pending edits merged into units by the items they touch
    (union-find), in priority order: severity, then size, then the
    reviewer's order."""
    parent = list(range(len(live)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    # a finding's further rewrites stay with its chosen edit (D-211)
    tied = {p.finding.id for p in live if p.also}
    for i, p in enumerate(live):
        keys = set(touch_keys(st, p.action)[0])
        if p.finding.id in tied:
            keys.add(("finding", p.finding.id))
        for k in keys:
            if k in owner:
                parent[find(i)] = find(owner[k])
            else:
                owner[k] = i
    groups = {}
    for i, p in enumerate(live):
        groups.setdefault(find(i), []).append(p)
    return sorted(groups.values(), key=lambda u: (
        min(p.severity for p in u), sum(p.size for p in u), min(p.index for p in u)))


#: the reason of an edit held out by the round's limits
OVER_LIMIT = "over the round's limit"


def _admit(units, used=None):
    """The units admitted within the round's limits (`used`: what is spent
    already), by priority; the rest are marked over the limit."""
    used = dict(used or {"number": 0, "restricted": 0, "structure": 0})
    admitted = []
    for u in units:
        need = {k: sum(action_kind(p.action) == k for p in u) for k in used}
        if all(used[k] + need[k] <= LIMITS[k] for k in used):
            for k in used:
                used[k] += need[k]
            admitted.append(u)
        else:
            for p in u:
                p.status, p.reason = "not_applied", OVER_LIMIT
    return admitted


def split_failed(units):
    """The edits of each failed unit of two or more, as units of their own
    (user, 2026-11-09; D-134). Edits touching one text are carried out
    together, so one edit's failure undid the others (G4 5.5 R1: a sound
    n13->n12 shift failed with the n13 rewrite it was merged with). An
    internal error is never split: it is a bug, not an edit's fault. The
    failed unit's reason is kept on each edit (`split_from`). The heaviest
    edit runs first (the gravest finding, then a claim edit before a text
    edit before a number): a text is written once a round, and a lighter
    edit that committed first took the text a critical definition rewrite
    needed (connected-1080 round 1, n16)."""
    weight = {"restricted": 0, "edge_text": 1, "structure": 2, "number": 3}
    out = []
    for u in units:
        if len(u) < 2 or not all(p.status == "carry_over" for p in u):
            continue
        if any((p.reason or "").startswith("internal error") for p in u):
            continue
        # a finding's further rewrites are one edit with its chosen one
        # (D-211): split apart, each would leave the fault in the others
        tied, groups = {p.finding.id for p in u if p.also}, {}
        for p in sorted(u, key=lambda p: (p.severity, weight.get(action_kind(p.action), 4),
                                          p.index)):
            groups.setdefault(p.finding.id if p.finding.id in tied else id(p), []).append(p)
        if len(groups) < 2:
            continue
        for group in groups.values():
            for p in group:
                p.split_from, p.status, p.reason = p.reason, "pending", ""
            out.append(group)
    return out


def refill(st, planned):
    """Units for the slots the permission check's refusals freed: the edits
    held over the round's limit, merged again and admitted by priority
    within what the permitted edits leave (user, 2026-11-09; G4 5.5 R2: a
    sound n13->n12 shift was held out while refused edits kept their
    slots). Called until it returns nothing; its units still go through the
    permission check."""
    held = [p for p in planned if p.status == "not_applied" and p.reason == OVER_LIMIT]
    if not held:
        return []
    used = {k: sum(p.status in ("pending", "committed") and p.action is not None
                   and action_kind(p.action) == k for p in planned) for k in LIMITS}
    for p in held:
        p.status, p.reason = "pending", ""
    return _admit(_merge_units(st, held), used)


def shift_to_reading(st, x):
    """A `shift_report` of x to the step the report check read (kept by
    `report_reads_at_its_number`), in the report's own direction and
    within `K_SHIFT_REPORT`; None when there is no reading to go by."""
    f = st.report_readings.get(x)
    ev = (st.d.graph.get("evidence") or {}).get(x) or {}
    if not f or f <= 0 or not ev.get("lr_plus"):
        return None
    cur_dir, cur = report_band(ev["lr_plus"])
    new_dir, new = report_band(f)
    if new_dir != cur_dir or new == cur:
        return None
    new = cur + max(-K_SHIFT_REPORT, min(K_SHIFT_REPORT, new - cur))
    return ReviewAction(type="shift_report", items=[x], to_band=BAND_NAMES[new],
                        rationale=f"the report check read the report at {f:g}x once its "
                                  "strength sentence carried strength only")


def _handed_on(p):
    """Whether a planned edit's finding goes to its next candidate: its unit
    failed (never an internal error), or the permission check refused it."""
    r = p.reason or ""
    return ((p.status == "carry_over" and not r.startswith("internal error"))
            or (p.status == "refused" and r.startswith(("permission refused",
                                                        "permission check failed"))))


def alternative_units(st, planned):
    """A unit that failed, or that the permission check refused, hands its
    finding to the next legal candidate, as a unit of its own, within what
    is left of the round's limits: every edit the reviewer gave after the
    one tried (its fallback; the gate-text rewrite before a gate deletion),
    in order; a model edit's goes to the claim rewrite a structure edit was
    preferred over, or (over the impact limit only) to the text rewrite
    that fits the text to a number that could not move; a report whose
    bare strength sentence read off its number goes to a `shift_report`
    (the reviewer's, else one to the step the check read), and so does a
    NEW report that read off its number, kept under the moved number
    (D-195). A candidate that
    is a proposal only is recorded as one. A number edit never comes of a
    minor finding. Called until it returns nothing: each alternative
    carries the candidates after it."""
    used = {k: sum(p.status in ("committed", "pending") and action_kind(p.action) == k
                   for p in planned if p.action is not None) for k in LIMITS}
    out = []
    for p in list(planned):
        if not _handed_on(p) or p.action is None:
            continue
        if p.action.type == "regen_report_effect":
            # after the reviewer's own shift (if legal): one to the step the
            # check read
            b = shift_to_reading(st, p.action.items[0])
            p.alts = [*p.alts, *([(b, True)] if b is not None else [])]
        elif (p.action.type in ("shift_report", "regen_observation")
              and "must move" in (p.reason or "")):
            # the shift read off its step, or a new report read off its
            # number (it is kept, D-195): a shift to the step the check read
            # comes first (over the impact limit, the text alternatives stay)
            b = shift_to_reading(st, p.action.items[0])
            p.alts = [*([(b, True)] if b is not None else []), *p.alts]
        alts, p.alts = p.alts, []          # handed on once
        for n, (a, is_fb) in enumerate(alts):
            if a.rationale == KEEP_NUMBER and not _over_impact(p):
                continue       # fits the text to a number that could have moved
            a = _as_definition_rewrite(st, a)
            k = action_kind(a)
            if k == "structure" and a.type not in STRUCTURE_EXECUTED:
                why = check_proposal(st, a)
                planned.append(Planned(finding=p.finding, index=p.index, action=a,
                                       status="proposal", fallback_used=is_fb,
                                       size=action_size(st, a),
                                       reason=("legal proposal" if why is None
                                               else f"illegal proposal: {why}")))
                continue
            if check_action(st, a) is not None or k == "record":
                continue
            if k == "number" and p.finding.severity not in ("critical", "major") \
                    and not minor_shift(st, a):
                continue
            if k in used and used[k] >= LIMITS[k]:
                continue
            verb = "was refused" if p.status == "refused" else "failed"
            alt = Planned(finding=p.finding, index=p.index, action=a, fallback_used=is_fb,
                          size=action_size(st, a), alts=list(alts[n + 1:]),
                          reason=f"after {p.action.type} {verb}: {_trunc(p.reason, 200)}")
            planned.append(alt)
            if k in used:
                used[k] += 1
            out.append([alt])
            break
    return out
