"""Stage 1's SLOT SKETCH: the graph as the planner sees it — every claim a
SLOT, grouped into strands (the hypothesis's cause / effect / mixed strands
and, separately, one GATE STRAND per gated link), each slot with how it is
linked and what it must tell a reader NOTHING about once its own causes are
known (the local Markov property, `qc.isolation_contexts`). The planner
writes one entry per slot against it; the plan check judges the entries
against the same contexts. Pure graph code: no model calls."""
from . import chunking, gating, pf_core
from . import qc as qc_checks


def _nat(n):
    digits = "".join(ch for ch in str(n) if ch.isdigit())
    return (int(digits) if digits else 0, str(n))


def gate_strand_label(edge_key):
    return f"{edge_key}/gate"


def sketch(graph):
    """{"hyp": id, "strands": [{"label", "side", "slots"}], "gates":
    [{"label", "edge", "effect", "gates", "slots"}], "parents", "children",
    "defs": {whole: (operator, parts)}, "gated": {(s, t): [gate ids]},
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
            members |= set(chunking.gate_cluster(graph, uc))
        members.discard(hyp)
        in_gate |= members
        gates.append({"label": gate_strand_label(key), "edge": key,
                      "source": e["source"], "target": e["target"],
                      "effect": gating.gate_effect(e), "gates": list(ucs),
                      "slots": sorted(members, key=_nat)})
    strands = []
    for b in chunking.top_level_branches(graph):
        cone = sorted((set(b["cone"]) - in_gate) - {hyp}, key=_nat)
        if cone:
            strands.append({"label": b["branch_id"], "side": b.get("side", "up"),
                            "slots": cone})
    defs = {c["target"]: (c.get("operator") or "and", list(c["sources"]))
            for c in graph.get("conjunctions") or [] if c.get("operator")}
    return {"hyp": hyp, "strands": strands, "gates": gates, "parents": par,
            "children": ch, "defs": defs, "gated": gated,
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
             for n in sorted(ids, key=_nat)]
    return (", ".join(names[:-1]) + f" {last} " + names[-1]
            if len(names) > 1 else "".join(names))


#: what a slot may never carry unless it acts on the hypothesis directly
_STAKES = "no motive, opportunity, payoff or risk of being found out"


def role(sk, n):
    """A slot's ROLE in the case, from the graph: what its entry may carry
    and through which slots it reaches the hypothesis — the planner's
    binding note for that slot."""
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
        ends = "; ".join(f"it tells nothing about {_names(sk, [s])}, and "
                         f"nothing about {_names(sk, [t])} once "
                         f"{_names(sk, [s])} is known to fail" for s, t in links)
        return (f"a gate: about how its link operates — {ends}; {path(n)} — "
                f"{_STAKES}")
    if n in in_gate:
        return (f"inside a gate strand: it bears on nothing outside the strand "
                f"except through its gate; {path(n)} — {_STAKES}")
    wholes = [w for w, (_o, ps) in sk["defs"].items() if n in ps]
    if wholes:
        return (f"a condition of {_names(sk, wholes)}: it may carry part of "
                f"what {_names(sk, wholes)} carries, and nothing beyond it")
    if n in par.get(hyp, ()):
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
            return ("a CONSEQUENCE of the hypothesis: something it brings about "
                    f"— never a sign of or verdict on it; {_STAKES}")
        # every cause linked to the hypothesis: its effects, and its causes
        via = [p for p in par.get(n, ())
               if p == hyp or p in up or hyp in anc.get(p, set())]
        return (f"bears on the hypothesis ONLY through {_names(sk, via)}: a "
                f"consequence of {'it' if len(via) == 1 else 'them'} — never a "
                f"fresh sign of the hypothesis; {_STAKES}")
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
        if n in parts:
            bits.append(f"a part of definition {w} ("
                        + ("the whole cannot hold without it" if op == "and"
                           else "it is enough on its own for the whole") + ")")
    # causes / effects the bits above do not already state: a definition's
    # parts and a gate's gated target are said there
    gate_parents = {g for (_s, t), ucs in sk["gated"].items() if t == n for g in ucs}
    parts = set(sk["defs"][n][1]) if n in sk["defs"] else set()
    causes = set(par.get(n, ())) - gate_parents - parts
    if causes:
        bits.append(f"brought about by {_names(sk, causes)}")
    for (s, t), ucs in sk["gated"].items():
        if t == n:
            bits.append(f"its link from {s} is gated by {', '.join(ucs)}")
    wholes = {w for w, (_o, ps) in sk["defs"].items() if n in ps}
    gated_targets = {t for s, t in gate_of}
    effects = set(ch.get(n, ())) - wholes - gated_targets
    if effects:
        bits.append(f"brings about {_names(sk, effects)}")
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
             f"or body — is the case's centre, not any strand's territory: at "
             f"most one consequence slot reads it directly."]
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
