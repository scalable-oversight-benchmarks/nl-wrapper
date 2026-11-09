"""Stage 1's SLOT SKETCH: the graph as the planner sees it — every claim a
SLOT, grouped into strands (the hypothesis's cause / effect / mixed strands
and, separately, one GATE STRAND per gated link), each slot with how it is
linked and what it must tell a reader NOTHING about once its own causes are
known (the local Markov property, `qc.isolation_contexts`). The planner
writes one entry per slot against it; the plan check judges the entries
against the same contexts. Pure graph code: no model calls."""
from .. import gating, pf_core
from .. import qc as qc_checks
from ..util import natural_key
from . import structure


def gate_strand_label(edge_key):
    return f"{edge_key}/gate"


def holds_off(edge):
    """Whether a causal link makes its target LESS likely: its factor when
    the cause holds is below 1 (`up`; a hand-built edge's `lr`)."""
    f = edge.get("up", edge.get("lr"))
    return f is not None and f < 1


def sketch(graph):
    """{"hyp": id, "strands": [{"label", "side", "slots"}], "gates":
    [{"label", "edge", "effect", "gates", "slots"}], "parents", "children",
    "defs": {whole: (operator, parts)}, "gated": {(s, t): [gate ids]},
    "off": {(s, t)} (the causal links that hold their target off),
    "contexts": qc.isolation_contexts(graph)} — every claim but the
    hypothesis is in exactly one strand."""
    hyp = pf_core.hypothesis_id(graph["nodes"])
    par, ch = {}, {}
    for s, t in qc_checks.claim_links(graph):
        par.setdefault(t, set()).add(s)
        ch.setdefault(s, set()).add(t)
    gated, gates = {}, []
    in_gate = set()
    for e in graph["edges"]:
        gnodes = pf_core.edge_gates(e)
        if not gnodes:
            continue
        key = f"{e['source']}->{e['target']}"
        gated[(e["source"], e["target"])] = list(gnodes)
        members = set()
        for gate_node in gnodes:
            members |= set(structure.gate_cluster(graph, gate_node))
        members.discard(hyp)
        in_gate |= members
        gates.append({"label": gate_strand_label(key), "edge": key,
                      "source": e["source"], "target": e["target"],
                      "effect": gating.gate_effect(e), "gates": list(gnodes),
                      "slots": sorted(members, key=natural_key)})
    strands = []
    for b in structure.top_level_branches(graph):
        cone = sorted((set(b["cone"]) - in_gate) - {hyp}, key=natural_key)
        if cone:
            strands.append({"label": b["branch_id"], "side": b.get("side", "up"),
                            "slots": cone})
    defs = {c["target"]: (c.get("operator") or "and", list(c["sources"]))
            for c in graph.get("conjunctions") or [] if c.get("operator")}
    off = {(e["source"], e["target"]) for e in graph["edges"] if holds_off(e)}
    return {"hyp": hyp, "strands": strands, "gates": gates, "parents": par,
            "children": ch, "defs": defs, "gated": gated, "off": off,
            "contexts": qc_checks.isolation_contexts(graph),
            "ancestors": {n: set(a) for n, a in
                          qc_checks.isolation_ancestors(graph).items()}}


def strand_of(sk):
    """{slot: its strand label} (gate strands included)."""
    out = {}
    for s in sk["strands"] + sk["gates"]:
        for n in s["slots"]:
            out[n] = s["label"]
    return out


def _names(sk, ids, last="and"):
    names = ["the hypothesis" if n == sk["hyp"] else n
             for n in sorted(ids, key=natural_key)]
    return (", ".join(names[:-1]) + f" {last} " + names[-1]
            if len(names) > 1 else "".join(names))


#: what a slot may never carry unless it acts on the hypothesis directly —
#: stakes OVER THE HYPOTHESIS (BRANCH_SYSTEM's STAKES bullet says what the
#: words mean, and that a reason or a chance for something a slot brings
#: about is that link's own material) # G9 S1-16
_STAKES = "no stakes over the hypothesis"


def _part_links(sk, n, others, whole):
    """{other part: (source, middle claims, target)}: the parts of `whole`
    the case links to part `n` by a causal path that does not pass through
    the whole — directly or through other claims (a connector; D-135)."""
    def path(a, b):
        prev, todo = {a: None}, [a]
        while todo:
            x = todo.pop(0)
            for y in sorted(sk["children"].get(x, ()), key=natural_key):
                if y in prev or y == whole:
                    continue
                prev[y] = x
                if y == b:
                    out = [y]
                    while prev[out[-1]] is not None:
                        out.append(prev[out[-1]])
                    return out[::-1]
                todo.append(y)
        return None
    out = {}
    for o in others:
        p = path(n, o) or path(o, n)
        if p:
            out[o] = (p[0], p[1:-1], p[-1])
    return out


def _linked_clause(sk, links):
    """The part rule's words for the parts the case links to this one: the
    link is the case's own, so it is that part's reason or consequence by
    that link only (D-135)."""
    def one(o, link):
        s, mid, t = link
        via = f" through {_names(sk, mid)}" if mid else ""
        return f"{_names(sk, [s])} acts on {_names(sk, [t])}{via}"
    return "; ".join(f"its link with {_names(sk, [o])} is the case's own "
                     f"({one(o, link)}): it is {_names(sk, [o])}'s reason or "
                     f"consequence only by that link, never by sharing a fact "
                     f"with it" for o, link in links.items())


def hyp_definition(sk):
    """(operator, parts) when the hypothesis is a definition's WHOLE (pf's
    generator leaves it out of definitions; tools/generate_cg.py
    --definitional-hypothesis makes one), else None. Its parts are the
    hypothesis spelled out, not neutral conditions of a further fact: their
    role (`_role`), the sketch's opening (`sketch_lines`) and stage 1's
    definition check (check.check_hyp_definition) say so — and only
    for such a graph."""
    return sk["defs"].get(sk["hyp"])


def role(sk, n):
    """A slot's ROLE in the case, from the graph: what its entry may carry
    and through which slots it reaches the hypothesis — the planner's
    binding note for that slot. A definition's whole carries the
    definition rule after its role (`_whole_rule`)."""
    r = _role(sk, n)
    return f"{r}; {_whole_rule(sk, n)}" if n in sk["defs"] else r


def _whole_rule(sk, w):
    """The whole's side of the definition rule: one level up from its
    parts, the concept they define, closed over exactly them (D-11)."""
    op, parts = sk["defs"][w]
    if op == "and":
        return (f"a DEFINITION over {_names(sk, parts)} (AND): ONE fact one "
                f"level up from them — the concept their combination makes, "
                f"named by what it does (a working window, its two ends set by "
                f"them), never their "
                f"own particulars strung together nor a wider umbrella "
                f"something else could also make true; it holds exactly when "
                f"every one of them does, and once all of them are known "
                f"nothing it asserts is left open (a comparison's other side, a "
                f"date or a place it names is fixed in its own words, never "
                f"left to a part)")
    return (f"a DEFINITION over {_names(sk, parts)} (OR): ONE fact one level "
            f"up from them — what happened, under a CLOSED set of named kinds "
            f"whose members are exactly {_names(sk, parts)} (\"under one of "
            f"three heads: …\"), never a wider umbrella something else could "
            f"also make true, nor the parts' own particulars strung together; "
            f"any one of them guarantees it, and it cannot hold when none of "
            f"them does")


#: every part, AND or OR: a condition of its whole, never what follows it
#: (connected-1080 n17, a referral that read as eligibility's sequel) # D-145
def _never_a_step(sk, w):
    return (f"never a step taken because {_names(sk, [w])} holds (no act, decision "
            f"or record that follows once it is so)")


def _part_rule(sk, w, op):
    """A part's side of the definition rule: the condition the whole needs,
    never one way of meeting it (D-11), never a step that follows it
    (D-145)."""
    if op == "and":
        return (f"it states a condition {_names(sk, [w])} needs, as "
                f"{_names(sk, [w])} needs it, concretely at its own level — a "
                f"bound where it needs a quantity, a kind where it needs a kind "
                f"of thing — never one particular way of meeting it (one exact "
                f"figure, one named bank or office, one route or relation), and "
                f"no further condition {_names(sk, [w])} does not need; "
                f"{_never_a_step(sk, w)}")
    return (f"on its own it guarantees {_names(sk, [w])} — a full way for it "
            f"to hold, never a step toward it: {_names(sk, [w])}'s fact under "
            f"its own one kind, stated concretely at its own level, with no "
            f"further condition (no added event, place or sequel) — else "
            f"{_names(sk, [w])} could hold with no part holding; "
            f"{_never_a_step(sk, w)}")


def _gate_path(sk, n, up):
    """How a gate-strand slot reaches the hypothesis: through the slots it
    brings about that lie upstream of it, through how a gated cause acts on
    the hypothesis itself, or not at all."""
    hyp, ch = sk["hyp"], sk["children"]
    if n not in up:
        return "it bears on the hypothesis in no way"
    into = [s for (s, t), gnodes in sk["gated"].items() if n in gnodes and t == hyp]
    via = [c for c in ch.get(n, ()) if c in up]
    bits = ([f"through how {_names(sk, into)} acts on it"] if into else []) \
        + ([f"through {_names(sk, via)}"] if via else [])
    return f"it reaches the hypothesis ONLY {' and '.join(bits)}"


def _gate_head_role(sk, n, up):
    """A gate's head: a condition on how its links operate."""
    links = [(s, t) for (s, t), gnodes in sk["gated"].items() if n in gnodes]
    # never a bar the outcome must clear # D-05; the plan check's own
    # gate test (GATE_ALONE_SYSTEM, D-30) # G9 S1-11
    ends = "; ".join(f"it tells nothing about {_names(sk, [s])} (it "
                     f"neither presupposes, regulates nor rests on what "
                     f"{_names(sk, [s])} is about), and, apart from changing "
                     f"how {_names(sk, [s])} acts on {_names(sk, [t])}, "
                     f"nothing about {_names(sk, [t])}: picture "
                     f"{_names(sk, [s])}'s subject gone from the case, and "
                     f"{n} must not move {_names(sk, [t])} — never a bar "
                     f"{_names(sk, [t])} must clear whatever brings it about "
                     f"(a rule, limit or requirement on {_names(sk, [t])} "
                     f"itself acts on {_names(sk, [t])} alone, not on the link)"
                     for s, t in links)
    return (f"a gate: a condition on how its link operates, drawn from "
            f"something its source is not about — {ends}; {_gate_path(sk, n, up)} — "
            f"{_STAKES}")


def _hyp_part_role(sk, n):
    """A part of the HYPOTHESIS's definition: the hypothesis spelled out,
    never a neutral condition. # D-06"""
    hyp = sk["hyp"]
    op, parts = sk["defs"][hyp]
    others = [x for x in parts if x != n]
    what = (f"one of the CONDITIONS THAT TOGETHER ARE the hypothesis: it "
            f"holds exactly when every one of {_names(sk, parts)} does, so "
            f"this entry states one component of what the hypothesis itself "
            f"asserts — its own share of it, in the hypothesis's terms — and "
            f"with this one false the hypothesis fails"
            if op == "and" else
            f"one of the WAYS THE HYPOTHESIS HOLDS: it holds exactly when at "
            f"least one of {_names(sk, parts)} does, so this entry states "
            f"one full way for what the hypothesis asserts to be so, in the "
            f"hypothesis's terms")
    links = _part_links(sk, n, others, hyp)
    free = [x for x in others if x not in links]
    never = (f"never {_names(sk, free, 'or')}'s reason or consequence nor "
             f"one of them again in other words" if free else
             "never one of them again in other words")
    linked = f"; {_linked_clause(sk, links)}" if links else ""
    return (f"{what}; NOT a neutral condition — these parts are the "
            f"hypothesis spelled out; {_part_rule(sk, hyp, op)}; a separate "
            f"fact from {_names(sk, others)}'s, {never}{linked} — {_STAKES} "
            f"(those are the material of its parts' causes)")


def _def_part_role(sk, n, wholes):
    """A part of any other definition: neutral on its own (AND), or one of
    the interchangeable ways its whole holds (OR) — which may share its
    whole's subject as a separate event, never as a state or reading of it
    (G9 P5)."""
    w = wholes[0]
    op, parts = sk["defs"][w]
    others = [x for x in parts if x != n]
    links = _part_links(sk, n, others, w)
    free = [x for x in others if x not in links]
    alone = (f"NEUTRAL on its own: what {_names(sk, [w])} carries appears "
             f"only when {_names(sk, others)} also "
             f"hold{'s' if len(others) == 1 else ''} — alone it gives no "
             f"one a reason, a chance or a gain, and while "
             f"{_names(sk, [w])} fails it says nothing about the hypothesis"
             if op == "and" else
             f"one of the interchangeable ways {_names(sk, [w])} can hold: "
             f"about the rest of the case it tells exactly what "
             f"{_names(sk, [w])} tells and no more"
             + (", beyond the links the case draws to and from it" if links else "")
             + f", so which part made {_names(sk, [w])} hold must not matter")
    apart = (f"a fact about a different institution, arrangement or "
             f"circumstance from {_names(sk, others)}'s"
             if op == "and" else
             f"a separate event from {_names(sk, others)}'s: it may share "
             f"{_names(sk, [w])}'s own subject (the one ferry, the one fund), "
             f"never as a state or reading of that subject")
    never = f", never {_names(sk, free, 'or')}'s reason or consequence" if free else ""
    linked = f"; {_linked_clause(sk, links)}" if links else ""
    return (f"a condition of {_names(sk, wholes)}, {alone}; "
            f"{_part_rule(sk, w, op)}; {apart}{never}{linked}")


def _path_role(sk, n, up):
    """A slot outside gates and definitions, by where it sits relative to
    the hypothesis: a direct cause, upstream, downstream, a side effect, or
    on no path."""
    hyp, par, ch, anc = sk["hyp"], sk["parents"], sk["children"], sk["ancestors"]
    # a definitional hypothesis: its parts are the hypothesis spelled out,
    # and a slot that acts directly on one of them is the case's direct
    # cause — the slot that may carry stakes (D-06) # G9 S1-03
    hd = hyp_definition(sk)
    into = [c for c in ch.get(n, ()) if hd and c in hd[1]]
    if into:
        held = all((n, c) in sk.get("off", ()) for c in into)
        return (f"acts on the hypothesis's definition DIRECTLY, through "
                f"{_names(sk, into)} — one of the only slots that may carry a "
                f"motive, an opportunity, a payoff or a risk of being found out"
                + (", here as what tells AGAINST it: a deterrent, an obstacle, "
                   "a check" if held else ""))
    if n in par.get(hyp, ()):
        if (n, hyp) in sk.get("off", ()):
            return ("acts on the hypothesis DIRECTLY, HOLDING IT OFF — one of "
                    "the only slots that may carry a motive, an opportunity, a "
                    "payoff or a risk of being found out, here as what tells "
                    "AGAINST it: a deterrent, an obstacle, a check")
        return ("acts on the hypothesis DIRECTLY — one of the only slots that "
                "may carry a motive, an opportunity, a payoff or a risk of "
                "being found out")
    if n in up:
        via = [c for c in ch.get(n, ()) if c == hyp or c in up]
        return (f"reaches the hypothesis ONLY through {_names(sk, via)}: a "
                f"DIFFERENT KIND of factor that shapes {_names(sk, via)}, "
                f"itself carrying {_STAKES}")
    if hyp in anc.get(n, set()):
        if hyp in par.get(n, ()):
            if (hyp, n) in sk.get("off", ()):
                return ("a CONSEQUENCE the hypothesis HOLDS OFF: something it "
                        "makes LESS likely — what would come about were it "
                        f"false — never a sign of or verdict on it; {_STAKES}")
            return ("a CONSEQUENCE of the hypothesis: something it brings about "
                    f"— never a sign of or verdict on it; {_STAKES}")
        # every cause linked to the hypothesis: its effects, and its causes
        via = [p for p in par.get(n, ())
               if p == hyp or p in up or hyp in anc.get(p, set())]
        return (f"bears on the hypothesis ONLY through {_names(sk, via)}: a "
                f"consequence of {'it' if len(via) == 1 else 'them'} — never a "
                f"fresh sign of the hypothesis; {_STAKES}")
    # a SIDE EFFECT: no path to or from the hypothesis, but a cause it
    # shares with it (it bears on the hypothesis through that cause)
    shared = anc.get(n, set()) & up
    if shared:
        via = [p for p in par.get(n, ()) if p in up or anc.get(p, set()) & up]
        return (f"a SIDE EFFECT of {_names(sk, via)}: it shares a cause with "
                f"the hypothesis and bears on it ONLY through {_names(sk, via)} "
                f"— never a sign of the hypothesis; {_STAKES}")
    return ("on NO path to or from the hypothesis: it bears on the hypothesis "
            f"in no way — {_STAKES}, nor any sign of it")


def _role(sk, n):
    """What slot `n` may carry and how it reaches the hypothesis (the ROLE
    at the end of its sketch line)."""
    hyp = sk["hyp"]
    gate_heads = {g for gnodes in sk["gated"].values() for g in gnodes}
    in_gate = {m for g in sk["gates"] for m in g["slots"]}
    up = sk["ancestors"].get(hyp, set())      # everything upstream of the hypothesis
    wholes = [w for w, (_o, ps) in sk["defs"].items() if n in ps]
    part = (_hyp_part_role(sk, n) if hyp in wholes else
            _def_part_role(sk, n, wholes) if wholes else None)
    # every rule a slot falls under, in one ROLE: a gate nested in another
    # gate's strand, a definition part inside a gate strand (D-136)
    if n in gate_heads:
        # the gates whose strand holds a link this gate gates: it is nested
        # in theirs (pf's cluster tags put it in a strand of its own)
        links = [k for k, gnodes in sk["gated"].items() if n in gnodes]
        outer = sorted({g for gt in sk["gates"] if n not in gt["gates"]
                        and any(s in gt["slots"] or t in gt["slots"] for s, t in links)
                        for g in gt["gates"]}, key=natural_key)
        roles = [_gate_head_role(sk, n, up)]
        if outer:
            roles.append(f"it sits inside the gate strand of {_names(sk, outer)}: "
                         f"it bears on nothing outside that strand except through "
                         f"{_names(sk, outer)}")
    elif n in in_gate:
        roles = [f"inside a gate strand: it bears on nothing outside the strand "
                 f"except through its gate; {_gate_path(sk, n, up)} — {_STAKES}"]
    else:
        return part or _path_role(sk, n, up)
    return "; ".join([*roles, *([f"it is also {part}"] if part else [])])


def slot_line(sk, n):
    """One slot's sketch row: its links, definition or gate role, and the
    slots of its own strand it must tell nothing about once its causes are
    known (cross-strand independence is the plan's general rule)."""
    par, ch = sk["parents"], sk["children"]
    bits = []
    gate_of = [(s, t) for (s, t), gnodes in sk["gated"].items() if n in gnodes]
    for s, t in gate_of:
        g = next(x for x in sk["gates"] if x["edge"] == f"{s}->{t}")
        bits.append(f"a GATE on the link {s} -> {t}: while it holds it "
                    f"{gating.verb(g['effect'])} that link")
    if n in sk["defs"]:
        op, parts = sk["defs"][n]
        bits.append(f"a DEFINITION: holds exactly when "
                    f"{'all' if op == 'and' else 'any one'} of "
                    f"{_names(sk, parts, 'and' if op == 'and' else 'or')} "
                    f"hold{'' if op == 'and' else 's'}")
    for w, (op, parts) in sk["defs"].items():
        if n in parts and w == sk["hyp"]:
            bits.append("a part of THE HYPOTHESIS's definition ("
                        + ("the hypothesis cannot hold without it" if op == "and"
                           else "it is enough on its own for the hypothesis") + ")")
        elif n in parts:
            bits.append(f"a part of definition {w} ("
                        + ("the whole cannot hold without it" if op == "and"
                           else "it is enough on its own for the whole") + ")")
    # causes / effects the bits above do not already state: a definition's
    # parts and a gate's gated target are said there
    gate_parents = {g for (_s, t), gnodes in sk["gated"].items() if t == n for g in gnodes}
    parts = set(sk["defs"][n][1]) if n in sk["defs"] else set()
    causes = set(par.get(n, ())) - gate_parents - parts
    off = sk.get("off", set())
    up_c = {c for c in causes if (c, n) not in off}
    if up_c:
        bits.append(f"brought about by {_names(sk, up_c)}")
    if causes - up_c:
        bits.append(f"HELD OFF by {_names(sk, causes - up_c)} (made less "
                    f"likely by {'it' if len(causes - up_c) == 1 else 'them'})")
    for (s, t), gnodes in sk["gated"].items():
        if t == n:
            bits.append(f"its link from {s} is gated by {', '.join(gnodes)}")
    wholes = {w for w, (_o, ps) in sk["defs"].items() if n in ps}
    gated_targets = {t for s, t in gate_of}
    effects = set(ch.get(n, ())) - wholes - gated_targets
    up_e = {e for e in effects if (n, e) not in off}
    if up_e:
        bits.append(f"brings about {_names(sk, up_e)}")
    if effects - up_e:
        bits.append(f"HOLDS OFF {_names(sk, effects - up_e)} (makes "
                    f"{'it' if len(effects - up_e) == 1 else 'them'} less likely)")
    held, _unknown, targets = sk["contexts"].get(n, ([], [], []))
    own = strand_of(sk)
    mine = own.get(n)
    near = [t for t in targets if own.get(t) == mine]
    for s, t in gate_of:                     # a gate stays clear of its link's source
        if s not in near and s in targets:
            near.append(s)
    if near:
        known = (f"once {_names(sk, held)} {'is' if len(held) == 1 else 'are'} "
                 f"known either way" if held else "with nothing else known")
        bits.append(f"{known}, tells nothing about {_names(sk, near)}")
    bits.append(f"ROLE: {role(sk, n)}")
    return f"  {n} — " + "; ".join(bits)


def sketch_lines(sk):
    """The prompt block: every strand and gate strand, slot by slot."""
    side = {"up": "CAUSE strand (acts on the hypothesis)",
            "down": "EFFECT strand (the hypothesis's consequences)",
            "mixed": "MIXED strand (causes of the hypothesis and consequences "
                     "of it)"}
    lines = ["THE CASE'S SLOTS (the sketch) — every claim the case will hold, "
             "by strand. "
             f"{sk['hyp']} is the hypothesis (its text is fixed; it is not "
             f"planned). What it is about — its disputed document, act, sum "
             f"or body, and what it records or describes — is the case's "
             f"centre, not any strand's subject: at most one consequence slot "
             f"reads it directly (slots downstream of that one may follow "
             f"from what it reads)."]
    hd = hyp_definition(sk)
    if hd:
        op, parts = hd
        lines += ["", f"THE HYPOTHESIS IS A DEFINITION: it holds exactly when "
                      f"{'every one' if op == 'and' else 'at least one'} of "
                      f"{_names(sk, parts, 'and' if op == 'and' else 'or')} "
                      f"hold{'s' if op == 'or' else ''}. Those slots ARE the "
                      f"hypothesis spelled out — together their entries say no "
                      f"more and no less than it asserts — so write them first, "
                      f"from the hypothesis's own words: each "
                      + ("one condition it cannot hold without, all of them "
                         "together settling it" if op == "and" else
                         "one full way for it to hold, and none of them holding "
                         "leaving it false")
                      + ". The rule that a definition's part is neutral on its "
                        "own does not apply to them, and they are the one "
                        "exception to the rule above: each reads the "
                        "hypothesis's own object, as one separate share of what "
                        "it asserts. The hypothesis has no causes of its own: "
                        "the causes of its parts are the case's causes, and the "
                        "slots that act directly on its parts carry its "
                        "stakes."]
    for s in sk["strands"]:
        lines += ["", f"[{s['label']}] {side.get(s['side'], side['up'])}"]
        lines += [slot_line(sk, n) for n in s["slots"]]
    for g in sk["gates"]:
        lines += ["", f"[{g['label']}] GATE STRAND on the link {g['source']} -> "
                      f"{g['target']} (while {_names(sk, g['gates'], 'or')} "
                      f"holds it {gating.verb(g['effect'])} the link)"]
        lines += [slot_line(sk, n) for n in g["slots"]]
    return lines


def strands_of(topic_or_plan):
    """Every planned strand of a topic or a plan (`schemas.Topic`,
    `schemas.BranchPlan`: the same two fields): the branch strands, then
    the gate strands."""
    return [*topic_or_plan.branch_hints, *topic_or_plan.gate_strands]


def check_texts(topic_or_plan, hypothesis, hyp_id):
    """{slot: text} as the plan check reads it: each entry with what holds
    instead when it fails, so "known either way" has both sides; the
    hypothesis's own text."""
    out = {}
    for h in strands_of(topic_or_plan):
        for e in h.slots:
            alt = e.if_false.strip()
            out[e.node_id] = (f"{e.entry} [if it fails: {alt}]" if alt
                              else e.entry)
    out[hyp_id] = hypothesis
    return out


def if_false_of(topic_or_plan):
    """{slot: what holds instead when its entry fails}."""
    out = {}
    for h in strands_of(topic_or_plan):
        out.update({e.node_id: e.if_false for e in h.slots})
    return out


def entries_of(topic_or_plan, hypothesis=None, hyp_id=None):
    """{slot: entry} from a plan or a topic (branch strands and gate
    strands), plus the hypothesis's own text when given."""
    out = {}
    for h in strands_of(topic_or_plan):
        out.update({e.node_id: e.entry for e in h.slots})
    if hypothesis is not None and hyp_id is not None:
        out[hyp_id] = hypothesis
    return out

