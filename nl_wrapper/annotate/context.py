"""What the claim writer is shown about one claim: the case so far (the
id-keyed ledger), its neighbourhood in the graph, its planned material and
its strand-mates."""

from .. import calibration as C
from .. import gating, pf_core, reasons
from ..stage1 import structure

# The case-ledger rules sit in the (run-stable, cached) system prompt;
# each message carries only the ledger itself under a one-line header.
CASE_RULES = """\
THE CASE SO FAR. Each message shows THE CASE SO FAR: every claim already
written, and every relation once written, in the order written. It is
fixed: never change or contradict it. Add NEW text: a claim different in
wording AND meaning from every claim in it, grounded in different facts,
actors and records than every claim it is not linked to; and clauses
that reuse none of its relations' mechanisms, sources or invented
specifics, and never take as so what another relation of the same
outcome takes as not so. A TARGETED REPAIR or
PASSAGE EDIT message shows the case without the claim being repaired;
the same rules hold."""


CASE_HEADER = "THE CASE SO FAR (in the order written):"


#: a claim repair's ledger: in the claim phase no relation is written yet
#: (CL-25)
REPAIR_LEDGER_HEADER = ("THE CASE SO FAR — every claim, and every relation "
                        "once written, elsewhere in the case (in the order "
                        "written):")


def case_ledger_lines(graph, case_props, case_reasons=None):
    """The append-only case ledger: claims in the order written, each
    edge attached at its later-written endpoint (strict edges once both
    ends exist; causal edges once their link text exists). Shared by
    the combined annotation calls and the repair-time case block. Edge
    lines spell out each edge's two odds factors as band words."""
    from .. import reasons as _reasons
    case_reasons = case_reasons or {}
    incident = {}
    for e in graph["edges"]:
        incident.setdefault(e["source"], []).append(e)
        incident.setdefault(e["target"], []).append(e)
    lines, seen = [], set()
    for k in case_props:
        seen.add(k)
        lines.append(f'  - {k}: "{case_props[k]}"')
        for e in incident.get(k, ()):
            other = e["target"] if e["source"] == k else e["source"]
            if other in seen:
                key = (e["source"], e["target"])
                if key in case_reasons:
                    lines.append(_reasons.edge_case_line(
                        e, case_reasons.get(key)))
    return lines


def render_case_block(graph, case_props, case_reasons=None, *, header):
    """The case ledger under `header` (the link-text writer's
    `reasons.RELATION_CASE_HEADER`). None when there is nothing to show."""
    if not case_props:
        return None
    return "\n".join([header] + case_ledger_lines(graph, case_props, case_reasons))


def repair_order(graph, only, order=None):
    """The flagged claims `only` in the order they are repaired: the claim
    order (`structure.claim_order`, or the `order` given), except that a
    definitional whole goes before its parts repaired with it, so they fit
    its NEW wording (on the effect side the claim order writes the parts
    first). Repairs write no relations, so the narrator order is free to
    bend."""
    only = set(only)
    order = order if order is not None else structure.claim_order(graph)
    wholes = {g["target"] for g in graph.get("conjunctions") or []
              if g.get("operator") and only & set(g["sources"])}
    return sorted((n for n in order if n in only), key=lambda n: n not in wholes)


class Geometry:
    """Per-graph edge maps the per-node prompt builders share. `down` is
    the effect side (the hypothesis's descendants); `narrated[n]` lists
    the edges node n's call writes — its outgoing edges on the cause
    side, its incoming edges on the effect side (pf_core.narrator)."""

    def __init__(self, graph):
        self.nmap = {n["id"]: n for n in graph["nodes"]}
        self.down = pf_core.effect_side(graph)
        self.gate_above = pf_core.gate_effects(graph)   # node -> its gate node
        self.side = pf_core.side_effects(graph)       # effects of cause-side claims
        self.inc, self.out, self.narrated = {}, {}, {}
        for e in graph["edges"]:
            self.inc.setdefault(e["target"], []).append(e)
            self.out.setdefault(e["source"], []).append(e)
            self.narrated.setdefault(pf_core.narrator(e, self.down),
                                     []).append(e)
        self.conj_sources = {g["target"]: list(g["sources"])
                             for g in graph.get("conjunctions") or []}
        # a constitutive group names its operator (logical and / or, with
        # a leak); a hand-built conjunction without one reads as "and"
        self.conj_ops = {g["target"]: (g.get("operator") or "and")
                         for g in graph.get("conjunctions") or []}
        self.conj_meta = {g["target"]: g for g in graph.get("conjunctions") or []}

    def other(self, e, nid):
        return e["target"] if e["source"] == nid else e["source"]


def conj_rule(op, leak=0.0):
    """How a definitional whole follows from its parts, in words: a logical
    AND or OR (the only operators decoration accepts — pipeline.run refuses
    any other), plus the leak when it is not negligible."""
    rule = {
        "and": "it holds exactly when ALL of them hold",
        "or": "it holds exactly when AT LEAST ONE of them holds",
    }.get(op, f"it holds by the rule '{op}' over them")
    if leak and leak >= 0.005:
        rule += (" — with a small leak: rarely it holds even when the rule is "
                 "not met")
    return rule


def part_role(op):
    """What ONE part is for the whole, per operator (AND / OR): a condition
    between two different facts (D-78), never a piece of
    what the whole means."""
    if op == "and":
        return ("a NECESSARY condition of it — it cannot be true unless "
                "this claim is true, though this claim alone does not make "
                "it true")
    if op == "or":
        return ("a SUFFICIENT condition of it — if this claim is true it is "
                "true, though it can be true without this claim")
    return f"one of its parts under the rule '{op}'"


#: a note under the part's rule, per operator: how the parts together
#: settle the whole, and (AND) the condition the whole needs, never one
#: particular way of meeting it
_PART_NOTE = {
    "and": (". State the condition the whole needs, never one particular "
            "way of meeting it: a BOUND where it needs a quantity (\"over 30 "
            "mph\", never \"at 40 mph\"), a kind where it needs a kind of "
            "thing (\"the door locked with a key\", never \"a brass "
            "five-lever mortise lock\"); a threshold against a fixed number is "
            "fine, but never the other side of the whole's comparison as a "
            "part (\"the limit was below 30 mph\" beside \"the driver was "
            "going over 30 mph\"): it could be revealed false, leaving the whole "
            "undetermined — the whole states that side in its own wording. "
            "State it concretely at its own level, and add no further "
            "condition the whole does not need (an added event, place or "
            "sequel makes it no longer necessary); never a step taken because "
            "the whole holds (no act, decision or record that follows once it "
            "is so): the whole cannot need what comes after it; joined by AND, "
            "the parts must settle the whole fully"),
    "or": (". State the whole's fact under its own one kind, concretely at "
           "its own level, and add no further condition (no added event, "
           "place or sequel): else the whole could hold with no part holding; "
           "joined by OR, the parts must settle the whole fully"),
}


#: the definitional whole's line, per operator: ONE fact of its own, tied
#: to its parts as necessary (AND) or sufficient (OR) conditions, with one
#: worked example each
_WHOLE_RULE = {
    "and": ("Write it as ONE fact one level up from them — the concept their "
            "combination makes, a DIFFERENT fact from each of them, never a "
            "list, summary or rewording of them (their own particulars strung "
            "together) and never a wider umbrella that something else could "
            "also make true — that cannot be true unless every one of them is "
            "true, and that all of them together guarantee: each is a "
            "NECESSARY condition of it, it asserts nothing they do not settle "
            "between them, and it contradicts none of them. (E.g. a window "
            "named by what it does, its two ends set by others: whole "
            "\"The wharf crane's working day ran from first light to the noon "
            "bell\" over \"The crane's driver began the wharf crane's working "
            "day at first light\" and \"The crane's driver ended the wharf "
            "crane's working day at the noon bell\".) "
            "Each part states the condition the whole needs, never one "
            "particular way of meeting it: a part that needs a quantity takes "
            "a BOUND (\"over 30 mph\"), never an exact figure (\"at 40 "
            "mph\"); a part that needs a kind of thing takes the kind (\"the "
            "door locked with a key\"), never one model of it (\"a brass "
            "five-lever mortise lock\"). A threshold against a fixed number "
            "is fine (\"over 30 mph\"). For a whole that compares two "
            "quantities, ask: can the other side of the comparison be "
            "revealed false? If it is itself a claim that could turn out "
            "false (\"the limit was 30 mph\"), the whole is left undetermined "
            "whenever only one side holds — a relation between two uncertain "
            "quantities that no AND of thresholds can express. So the other "
            "side must be fixed, not contested: state it in the whole's own "
            "wording, as this one states the limit, never as a part. Joined "
            "by AND, the "
            "parts must settle the whole fully: once every one of them is "
            "known, nothing the whole asserts is left open."),
    "or": ("Write it as ONE fact one level up from them — what happened, "
           "under a CLOSED set of named kinds whose members are exactly its "
           "parts — that ANY ONE of them guarantees on its own, and that "
           "cannot be true when none of them is: each is a SUFFICIENT "
           "condition of it, and it contradicts none of them. Name the kinds, "
           "never the parts' own particulars strung together, and never a "
           "wider umbrella (\"at least one of some wider sort\") that "
           "something else could also make true; each part is a separate "
           "event, never one event told under different grounds. (E.g. whole "
           "\"The chain ferry broke one of the river act's two "
           "passenger rules: its licensed number or its daylight hours\" "
           "over \"The chain ferry carried more passengers on a "
           "crossing than its licence allowed\" and \"The chain "
           "ferry made a passenger crossing after dark\".) Joined by OR, the "
           "parts must settle the "
           "whole fully: once every one of them is known, nothing the whole "
           "asserts is left open."),
}


def neighbourhood_lines(graph, nid, case, geo, repair=False):
    """The YOUR NODE block: the node's role and its place in the case's
    skeleton — the edges its call writes (on the cause side the outcomes
    it acts on, with its fellow causes and the independence demand on
    them; on the effect side the causes it is an effect of, with its
    fellow effects and the given-the-cause independence demand), the
    gate nodes gating those links, the link it gates, and the
    edges written at other nodes' calls (its causes, written after it on
    the cause side; its effects, written after it on the effect side).
    `case` is the id-keyed ledger of what is already written, used to
    label fellows as written above or later. `repair=True` phrases the
    block for a rewrite of an already-written node (its relations
    regenerate afterwards; every neighbour is already in the case)."""
    role = pf_core.node_role(geo.nmap[nid])
    role = _ROLE_TAG.get(role, role)
    nb = [f"YOUR NODE — {nid} [{role}]:", *_side_lines(geo, nid)]
    narrated, as_effect_of = _narrated_lines(nid, case, geo, repair)
    nb += narrated
    nb += _conjunction_lines(nid, case, geo)
    if len(as_effect_of) > 1:
        nb.append(f"    it is ONE outcome with "
                  f"{len(as_effect_of)} causes above: each must be able "
                  f"to bring it about or hold it off on its own, and "
                  f"the relations you write for them must go by "
                  f"different mechanisms")
    for e in graph["edges"]:
        if nid in pf_core.edge_gates(e):
            # ordering guarantees the gated edge and both its
            # endpoints are already in the case ledger
            nb.append(gating.head_line(e, reasons.edge_id(e), gating.gate_effect(e)))
    return nb + _other_calls_lines(nid, geo, repair)


#: the YOUR NODE role tag, in the ROLE rule's words (CL-28)
_ROLE_TAG = {"root claim": "no causes", "outcome": "has causes"}


def _fellow_label(case, f):
    return f"{f} (written above)" if f in case else f"{f} (written later)"


def _side_lines(geo, nid):
    """Where the claim sits relative to the hypothesis, when it is on the
    effect side."""
    if nid in geo.gate_above:
        return [f"  - it lies BELOW the gate claim {geo.gate_above[nid]}, "
                f"on the EFFECT side of that gate strand: an outcome the "
                f"gate claim produces (see the EFFECT CLAIMS rule); "
                f"it is not an effect of the question in dispute"]
    if nid in geo.side:
        return ["  - it lies on the EFFECT side of the case as an outcome "
                "of a claim on the CAUSE side — it is NOT an effect of "
                "the question in dispute and not one of its causes (see the EFFECT "
                "CLAIMS rule): something its causes bring about or hold "
                "off, bearing on the question in dispute only through what it "
                "reveals about those causes"]
    if nid in geo.down:
        return ["  - it lies BELOW the question in dispute, on the EFFECT side of "
                "the case: an outcome its causes produce (see the "
                "EFFECT CLAIMS rule)"]
    return []


def _narrated_lines(nid, case, geo, repair):
    """The edges this node's call writes: as a cause, with its fellow
    causes; as an effect, with its fellow effects; the gates on each.
    Returns (lines, the edges it is an effect of)."""
    nb, as_effect_of = [], []
    for e in geo.narrated.get(nid, ()):
        eid = reasons.edge_id(e)
        if e["source"] == nid:                      # cause role
            t = e["target"]
            if repair:
                nb.append(f"  - it is a CAUSE of {t} (edge {eid} — its "
                          f"relation is regenerated after this repair)")
            else:
                nb.append(f"  - it is a CAUSE of {t} (edge {eid} — you "
                          f"write its relation in this call, see YOUR "
                          f"EDGES)")
            fellows = sorted(({o["source"] for o in geo.inc.get(t, ())}
                              | set(geo.conj_sources.get(t, ()))) - {nid})
            if fellows:
                lab = ", ".join(_fellow_label(case, f) for f in fellows)
                nb.append(f"    fellow causes of {t}: {lab} — this claim "
                          f"must be a genuinely INDEPENDENT causal factor "
                          f"from each of them (different actors, "
                          f"conditions, mechanisms)")
            for gate_node in pf_core.edge_gates(e):
                status = ("written above" if gate_node in case
                          else "written at its own turn")
                nb.append(gating.notice(eid, nid, t, gate_node, status,
                                        gating.gate_effect(e)))
        else:                                       # effect role
            s = e["source"]
            if repair:
                nb.append(f"  - it is an EFFECT of {s} (edge {eid}; {s} "
                          f"is written above and FIXED — the relation "
                          f"is regenerated after this repair)")
            else:
                nb.append(f"  - it is an EFFECT of {s} (edge {eid}; {s} "
                          f"is written above and FIXED — you write "
                          f"the relation in this call, see YOUR EDGES)")
            as_effect_of.append(e)
            siblings = sorted({o["target"] for o in geo.out.get(s, ())}
                              - {nid})
            if siblings:
                lab = ", ".join(_fellow_label(case, f) for f in siblings)
                nb.append(f"    fellow effects of {s}: {lab} — given "
                          f"{s}, this claim must be a genuinely SEPARATE "
                          f"consequence from each of them (different "
                          f"acts, actors, places, events; nothing in "
                          f"common beyond {s} itself)")
            for gate_node in pf_core.edge_gates(e):
                status = ("written above" if gate_node in case
                          else "written at its own turn")
                nb.append(gating.notice(eid, s, nid, gate_node, status,
                                        gating.gate_effect(e)))
    return nb, as_effect_of


def _conjunction_lines(nid, case, geo):
    """The claim as a conjunction's joint effect, a definitional whole, or
    one of a conjunction's members. A DEFINITIONAL whole (one with an
    operator) on either side takes the definition wording (D-75)."""
    nb = []
    if (nid in geo.down and nid in geo.conj_sources
            and not geo.conj_meta.get(nid, {}).get("operator")):
        # a conjunctive effect: the joint effect of its members, all of
        # which are written before it; conjunction links carry no relation
        members = geo.conj_sources[nid]
        lab = ", ".join(_fellow_label(case, m) for m in members)
        nb.append(f"  - it is the JOINT effect of {lab}: it comes about only "
                  f"when ALL of them hold together (a conjunction — one "
                  f"joint outcome, no relation text for its links); "
                  f"write an OUTCOME that requires each of them")
    elif nid in geo.conj_sources:
        # a DEFINITIONAL whole: written before its parts on the cause side,
        # after them on the effect side; its parts are conditions of it
        members = geo.conj_sources[nid]
        meta = geo.conj_meta.get(nid, {})
        op = geo.conj_ops.get(nid, "and")
        rule = conj_rule(op, meta.get("leak") or 0.0)
        nb.append(f"  - it is a DEFINITIONAL claim over "
                  f"{', '.join(_fellow_label(case, m) for m in members)}: {rule} "
                  f"(a definition, not a causal link). "
                  f"{_WHOLE_RULE.get(op, _WHOLE_RULE['and'])}")
    for t, members in geo.conj_sources.items():
        if nid not in members:
            continue
        others = sorted(set(members) - {nid})
        lab = ", ".join(_fellow_label(case, m) for m in others) or "nothing else"
        meta = geo.conj_meta.get(t, {})
        rule = conj_rule(geo.conj_ops.get(t, "and"), meta.get("leak") or 0.0)
        if t in geo.down and not meta.get("operator"):
            # a conjunction without an operator; a definitional whole on
            # the effect side is still a DEFINITION (its parts may straddle
            # the hypothesis) and takes the constituent wording below
            nb.append(f"  - it is one of the JOINT causes of the effect {t} "
                      f"(written after this one), together with {lab}: {t} "
                      f"comes about only when all of them hold")
        else:
            op = geo.conj_ops.get(t, "and")
            part = part_role(op)
            nb.append(f"  - it is a CONSTITUENT of the definitional claim "
                      f"{_fellow_label(case, t)}{', FIXED' if t in case else ''}, "
                      f"alongside {lab}: {rule}; this claim is {part}. Write a "
                      f"DIFFERENT fact from {t} that is genuinely such a "
                      f"condition of it in this world — never a cause of "
                      f"it, never a rewording of it, never contradicting "
                      f"or presupposing it{_PART_NOTE.get(op, '')}")
    return nb


def _feed(geo, nid, e):
    """A cause or effect written at another call, with its link's
    direction and the band of each half (CL-38: one band hid the other)."""
    up, down = float(e["up"]), float(e["down"])
    if up == down:
        lab = "no bearing" if up == 1.0 else "neutral"
    else:
        halves = []
        for f, when in ((up, "true"), (down, "false")):
            _d, word = C.factor_to_phrase(f)
            halves.append(f"unchanged if {when}" if _d == "none" else f"{word} if {when}")
        lab = f"{'promoter' if up > down else 'inhibitor'}: {', '.join(halves)}"
    return f"{geo.other(e, nid)} (edge {reasons.edge_id(e)}, {lab})"


def _other_calls_lines(nid, geo, repair):
    """The edges written at other nodes' calls: its causes and its effects."""
    nb = []
    narrated_here = {id(e) for e in geo.narrated.get(nid, ())}
    feeders = [e for e in geo.inc.get(nid, ()) if id(e) not in narrated_here]
    effects = [e for e in geo.out.get(nid, ()) if id(e) not in narrated_here]
    if feeders:
        if repair:
            nb.append(f"  - its CAUSES (already written — see the case "
                      f"above): {', '.join(_feed(geo, nid, e) for e in feeders)}; "
                      f"keep it an OUTCOME those causes can bring about "
                      f"or hold off")
        else:
            nb.append(f"  - its CAUSES, written after this one: "
                      f"{', '.join(_feed(geo, nid, e) for e in feeders)} — "
                      f"separate conditions, acts, or events will act on "
                      f"it; write an OUTCOME that such causes could "
                      f"bring about or hold off")
    if effects:
        if repair:
            nb.append(f"  - its EFFECTS (already written — see the case "
                      f"above): {', '.join(_feed(geo, nid, e) for e in effects)}; "
                      f"keep it a cause that could bring about or hold "
                      f"off those effects")
        else:
            nb.append(f"  - its EFFECTS, written after this one: "
                      f"{', '.join(_feed(geo, nid, e) for e in effects)} — each "
                      f"relation is written at the effect's own call; "
                      f"write a condition, act, event, or outcome that "
                      f"such effects could follow from")
    return nb


def planned_material_lines(topic, nid, repair=False):
    """YOUR PLANNED MATERIAL (the node's stage-1 slot entry: the fact to
    state, in the writer's own words — never wording to copy) and its PLAN
    NOTES (the plan check's findings still open on that slot). The fact
    binds where "the material's realm" did not (D-79). In a repair
    (`repair`) the material is printed bare: the repair's feedback carries
    the one anchor that says how to use it (`material_anchor`, P16)."""
    from ..stage1.slots import entries_of, if_false_of
    entry = entries_of(topic).get(nid)
    alt = if_false_of(topic).get(nid)
    lines = []
    if entry and repair:
        lines.append(f"YOUR PLANNED MATERIAL: {entry!r}"
                     + (f" (when the claim is false, instead: {alt!r})" if alt else ""))
    elif entry:
        lines.append(
            f"YOUR PLANNED MATERIAL: {entry!r}"
            + (f" (when the claim is false, instead: {alt!r} — your claim must "
               f"leave that a coherent world)" if alt else "")
            + ". State this material's fact as your claim — the words are "
            "yours, the fact is the plan's: keep what it asserts (its "
            "actors, institutions, records and amounts) and depart from it "
            "only where a claim rule requires. Every claim rule outranks the "
            "entry's wording: if it describes a report, record, finding or "
            "measurement, state the underlying fact (reports are written "
            "separately); if it reads as a conclusion, state the plain fact; "
            "then change only what the rule needs. Stay with this material: "
            "the plan was checked so that each claim's material tells nothing "
            "about the claims it must stay apart from, so a claim that wanders "
            "off its material can collide with claims not yet written.")
    notes = (getattr(topic, "slot_notes", None) or {}).get(nid) or []
    if notes:
        lines.append("PLAN NOTES — the plan check found these in your "
                     "material and they are still open; write your claim so "
                     "that none of them holds:")
        lines += [f"  - {n}" for n in notes]
    return lines


#: how a repair uses its claim's planned material, printed bare above it:
#: ONE anchor per repair message, chosen by the route (P16) — a whole
#: rewrite goes back to the material (D-43), a passage edit takes only the
#: replacement words from it (D-64), a definition repair keeps only its
#: subject (D-45), a claim made to state a missing fact adds it and keeps
#: the rest (D-200); a removal (`remove`) and a replaced fact
#: (`replace_fact`) get none
MATERIAL_ANCHORS = {
    "whole": ("- stay with YOUR PLANNED MATERIAL (above): where your text has "
              "drifted from it, go back to it; move away from it only where the "
              "finding names a problem in the material itself, and only as far "
              "as that problem needs."),
    "passage": ("- where the words at fault drifted off YOUR PLANNED MATERIAL "
                "(above), take their replacement from it — unless the finding "
                "names those very words of the material; leave the rest of your "
                "claim as written, even where it differs from the material."),
    "definition": ("- YOUR PLANNED MATERIAL (above) is where the definition went "
                   "wrong, so it does not bind what you assert: keep its subject "
                   "— its people, institution, place and period — and move what "
                   "it says as far as fitting the definition needs."),
    "premise": ("- the fact the finding names is not in YOUR PLANNED MATERIAL "
                "(above): add it to your claim as it stands, and leave the rest "
                "of your claim as written."),
}


def material_anchor(planned, nid, how):
    """The repair's one material anchor (`MATERIAL_ANCHORS[how]`), or ""
    when the claim has no planned material or `how` takes none."""
    return MATERIAL_ANCHORS.get(how, "") if (planned or {}).get(nid) else ""


def strand_lines(graph, nid, topic, repair=False, material=True):
    """The node's YOUR PLANNED MATERIAL block — its stage-1 slot entry, the
    one guideline it writes from (bare in a repair; none at all when
    `material` is off: a replaced fact came from the plan, D-64) — and
    which claims share its strand: with the claims linked to it, and for a
    gate the two ends of the link it gates (P2, D-44), the only ones it
    may share an invented name with (STRAND-LOCAL INVENTIONS). No strand
    map and no territory (D-76)."""
    from ..stage1.strands import strand_map
    from ..util import natural_key
    _strands, n2s = strand_map(graph, topic)
    lab, mates = n2s.get(nid), set()
    if lab is not None:
        mates = {n for n, x in n2s.items() if x == lab}
    else:
        # a gate stage 1 left unplanned (a topic from before gates were
        # planned): its strand is still its gate cluster
        for e in graph["edges"]:
            for gate_node in pf_core.edge_gates(e):
                cl = set(structure.gate_cluster(graph, gate_node)) | {gate_node}
                if nid in cl:
                    lab, mates = "gate", mates | cl
    mates.discard(nid)
    ends = sorted({x for e in graph["edges"] if nid in pf_core.edge_gates(e)
                   for x in (e["source"], e["target"])}, key=natural_key)
    tail = [""] + (planned_material_lines(topic, nid, repair=repair) if material else [])
    if lab is not None:
        tail.append(
            "YOUR STRAND'S OTHER CLAIMS: "
            + (", ".join(sorted(mates, key=natural_key)) if mates else "none")
            + " — with the claims joined to yours by a link"
            + (f" and the cause and outcome of the link you gate "
               f"({', '.join(ends)})" if ends else "")
            + ", the only claims you may share an invented place, institution, "
              "register, instrument or person with. Never reuse one that a claim "
              "of any other strand invented (see STRAND-LOCAL INVENTIONS).")
    return tail
