"""Stage 1's SLOT SKETCH: the graph as the planner sees it — every claim a
SLOT, grouped into strands (the hypothesis's cause / effect / mixed strands
and, separately, one GATE STRAND per gated link), each slot with how it is
linked and what it must tell a reader NOTHING about once its own causes are
known (the local Markov property, `qc.isolation_contexts`). The planner
writes one entry per slot against it; the plan check judges the entries
against the same contexts. Pure graph code: no model calls."""
from . import gating, pf_core, structure
from . import qc as qc_checks


def natural_key(n):
    digits = "".join(ch for ch in str(n) if ch.isdigit())
    return (int(digits) if digits else 0, str(n))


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
        ucs = pf_core.edge_gates(e)
        if not ucs:
            continue
        key = f"{e['source']}->{e['target']}"
        gated[(e["source"], e["target"])] = list(ucs)
        members = set()
        for uc in ucs:
            members |= set(structure.gate_cluster(graph, uc))
        members.discard(hyp)
        in_gate |= members
        gates.append({"label": gate_strand_label(key), "edge": key,
                      "source": e["source"], "target": e["target"],
                      "effect": gating.gate_effect(e), "gates": list(ucs),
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
#: stakes OVER THE HYPOTHESIS: a reason or a chance for something a slot
#: brings about is that link's own material (a co-cause may be why a
#: consequence happened)
_STAKES = ("no motive, opportunity, payoff or risk of being found out over "
           "the hypothesis (it may still be a reason or a chance for a slot "
           "it brings about)")


def hyp_definition(sk):
    """(operator, parts) when the hypothesis is a definition's WHOLE (pf's
    generator leaves it out of definitions; tools/generate_cg.py
    --definitional-hypothesis makes one), else None. Its parts are the
    hypothesis spelled out, not neutral conditions of a further fact: their
    role (`_role`), the sketch's opening (`sketch_lines`) and stage 1's
    definition check (topic_select.check_hyp_definition) say so — and only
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
    """The whole's side of the definition rule (s145 opus-29-oct: both
    planned wholes were judged unsettled by their parts, and Meridian's
    final whole was a list of them). One level up from its parts: the
    concept they define, closed over exactly them (2026-11-04, the judge
    and the part-whole restatement check on reworded gen-145 / gen-437
    definitions: an umbrella wider than its parts never settled; a whole
    stringing the parts' own words together settled but read as their
    rewording; a window bounded by its two ends, and a charge under one of
    three named heads, passed both)."""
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


def _part_rule(sk, w, op):
    """A part's side of the definition rule: the condition the whole needs,
    never one way of meeting it (s145 opus-29-oct, the definition judge on
    both r10 plans' entries: every part pinned one way — "used at every
    port", "her sister's husband", "£20,000 under the deed", "under £2,000
    at the Glamorgan Bank")."""
    if op == "and":
        return (f"it states a condition {_names(sk, [w])} needs, as "
                f"{_names(sk, [w])} needs it, concretely at its own level — a "
                f"bound where it needs a quantity, a kind where it needs a kind "
                f"of thing — never one particular way of meeting it (one exact "
                f"figure, one named bank or office, one route or relation), and "
                f"no further condition {_names(sk, [w])} does not need")
    return (f"on its own it guarantees {_names(sk, [w])} — a full way for it "
            f"to hold, never a step toward it: {_names(sk, [w])}'s fact under "
            f"its own one kind, stated concretely at its own level, with no "
            f"further condition (no added event, place or sequel) — else "
            f"{_names(sk, [w])} could hold with no part holding")


def _role(sk, n):
    hyp, par, ch, anc = sk["hyp"], sk["parents"], sk["children"], sk["ancestors"]
    gate_heads = {g for ucs in sk["gated"].values() for g in ucs}
    in_gate = {m for g in sk["gates"] for m in g["slots"]}
    up = anc.get(hyp, set())                  # everything upstream of the hypothesis

    def path(n):
        """How a gate-strand slot reaches the hypothesis: through the
        slots it brings about that lie upstream of it, through how a gated
        cause acts on the hypothesis itself, or not at all."""
        if n not in up:
            return "it bears on the hypothesis in no way"
        into = [s for (s, t), ucs in sk["gated"].items() if n in ucs and t == hyp]
        via = [c for c in ch.get(n, ()) if c in up]
        bits = ([f"through how {_names(sk, into)} acts on it"] if into else []) \
            + ([f"through {_names(sk, via)}"] if via else [])
        return f"it reaches the hypothesis ONLY {' and '.join(bits)}"
    if n in gate_heads:
        links = [(s, t) for (s, t), ucs in sk["gated"].items() if n in ucs]
        # never a bar the outcome must clear: s145 opus-29-oct, both
        # topics' reviews — Pier 9's "a call only where the deficiency
        # exceeds a quarter of the fund" and Meridian's "every parcel lies
        # in the open ground first" each acted on the outcome alone
        ends = "; ".join(f"it tells nothing about {_names(sk, [s])} (it "
                         f"neither presupposes, regulates nor rests on what "
                         f"{_names(sk, [s])} is about), and nothing about "
                         f"{_names(sk, [t])} once {_names(sk, [s])} is known "
                         f"to fail — never a bar {_names(sk, [t])} must clear "
                         f"whatever brings it about (a rule, limit or "
                         f"requirement on {_names(sk, [t])} itself acts on "
                         f"{_names(sk, [t])} alone, not on the link)"
                         for s, t in links)
        return (f"a gate: a condition on how its link operates, drawn from "
                f"something its source is not about — {ends}; {path(n)} — "
                f"{_STAKES}")
    if n in in_gate:
        return (f"inside a gate strand: it bears on nothing outside the strand "
                f"except through its gate; {path(n)} — {_STAKES}")
    wholes = [w for w, (_o, ps) in sk["defs"].items() if n in ps]
    if hyp in wholes:
        # a part of the HYPOTHESIS's definition (gen-416 r1, 2026-11-02: under
        # the neutral-part role all three parts became background facts —
        # "nothing follows about Folio Lambda being taken")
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
        return (f"{what}; NOT a neutral condition — these parts are the "
                f"hypothesis spelled out; {_part_rule(sk, hyp, op)}; a separate "
                f"fact from {_names(sk, others)}'s, never "
                f"{_names(sk, others, 'or')}'s reason or consequence nor one of "
                f"them again in other words — no motive, opportunity or payoff "
                f"over the hypothesis (those are the material of its parts' "
                f"causes)")
    if wholes:
        w = wholes[0]
        op, parts = sk["defs"][w]
        others = [x for x in parts if x != n]
        alone = (f"NEUTRAL on its own: what {_names(sk, [w])} carries appears "
                 f"only when {_names(sk, others)} also "
                 f"hold{'s' if len(others) == 1 else ''} — alone it gives no "
                 f"one a reason, a chance or a gain, and while "
                 f"{_names(sk, [w])} fails it says nothing about the hypothesis"
                 if op == "and" else
                 f"one of the interchangeable ways {_names(sk, [w])} can hold: "
                 f"it tells exactly what {_names(sk, [w])} tells and no more, "
                 f"so which part made {_names(sk, [w])} hold must not matter")
        return (f"a condition of {_names(sk, wholes)}, {alone}; "
                f"{_part_rule(sk, w, op)}; a fact about a "
                f"different institution, arrangement or circumstance from "
                f"{_names(sk, others)}'s, never {_names(sk, others, 'or')}'s "
                f"reason or consequence")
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


def slot_line(sk, n):
    """One slot's sketch row: its links, definition or gate role, and the
    slots of its own strand it must tell nothing about once its causes are
    known (cross-strand independence is the plan's general rule)."""
    par, ch = sk["parents"], sk["children"]
    bits = []
    gate_of = [(s, t) for (s, t), ucs in sk["gated"].items() if n in ucs]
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
    gate_parents = {g for (_s, t), ucs in sk["gated"].items() if t == n for g in ucs}
    parts = set(sk["defs"][n][1]) if n in sk["defs"] else set()
    causes = set(par.get(n, ())) - gate_parents - parts
    off = sk.get("off", set())
    up_c = {c for c in causes if (c, n) not in off}
    if up_c:
        bits.append(f"brought about by {_names(sk, up_c)}")
    if causes - up_c:
        bits.append(f"HELD OFF by {_names(sk, causes - up_c)} (made less "
                    f"likely by {'it' if len(causes - up_c) == 1 else 'them'})")
    for (s, t), ucs in sk["gated"].items():
        if t == n:
            bits.append(f"its link from {s} is gated by {', '.join(ucs)}")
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
    lines = ["THE CASE'S SLOTS — every claim the case will hold, by strand. "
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
                        "own does not apply to them. The hypothesis has no causes "
                        "of its own: the causes of its parts are the case's "
                        "causes."]
    for s in sk["strands"]:
        lines += ["", f"[{s['label']}] {side.get(s['side'], side['up'])}"]
        lines += [slot_line(sk, n) for n in s["slots"]]
    for g in sk["gates"]:
        lines += ["", f"[{g['label']}] GATE STRAND on the link {g['source']} -> "
                      f"{g['target']} ({g['effect'] or 'removed'}: while its head "
                      f"holds it {gating.verb(g['effect'])} the link)"]
        lines += [slot_line(sk, n) for n in g["slots"]]
    return lines


def check_texts(topic_or_plan, hypothesis, hyp_id):
    """{slot: text} as the plan check reads it: each entry with what holds
    instead when it fails, so "known either way" has both sides; the
    hypothesis's own text."""
    out = {}
    for h in (list(getattr(topic_or_plan, "branch_hints", []) or [])
              + list(getattr(topic_or_plan, "gate_strands", None)
                     or getattr(topic_or_plan, "gate_hints", None) or [])):
        for e in getattr(h, "slots", []) or []:
            alt = (getattr(e, "if_false", "") or "").strip()
            out[e.node_id] = (f"{e.entry} [if it fails: {alt}]" if alt
                              else e.entry)
    out[hyp_id] = hypothesis
    return out


def if_false_of(topic_or_plan):
    """{slot: what holds instead when its entry fails}."""
    out = {}
    for h in (list(getattr(topic_or_plan, "branch_hints", []) or [])
              + list(getattr(topic_or_plan, "gate_strands", None)
                     or getattr(topic_or_plan, "gate_hints", None) or [])):
        out.update({e.node_id: getattr(e, "if_false", "") or ""
                    for e in getattr(h, "slots", []) or []})
    return out


def entries_of(topic_or_plan, hypothesis=None, hyp_id=None):
    """{slot: entry} from a plan or a topic (branch strands and gate
    strands), plus the hypothesis's own text when given."""
    out = {}
    for h in getattr(topic_or_plan, "branch_hints", []) or []:
        out.update({e.node_id: e.entry for e in getattr(h, "slots", []) or []})
    for g in (getattr(topic_or_plan, "gate_strands", None)
              or getattr(topic_or_plan, "gate_hints", None) or []):
        out.update({e.node_id: e.entry for e in getattr(g, "slots", []) or []})
    if hypothesis is not None and hyp_id is not None:
        out[hyp_id] = hypothesis
    return out


# the old private names (cleanup A8), until every caller uses the new
_nat = natural_key
