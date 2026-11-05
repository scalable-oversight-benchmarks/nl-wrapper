"""The plan check's findings as records and lines: which slots a finding
names, how much it weighs, and the line a replan or a plan note says it in."""

from . import slots

#: what each misfit means, as a replan line says it
_DEF_MISFIT = {
    "not_necessary": "the hypothesis could hold while this part fails — under "
                     "AND every part is a condition it cannot hold without",
    "not_sufficient": "this part could hold while the hypothesis fails — under "
                      "OR every part on its own guarantees it",
    "contradicts": "the part and the hypothesis cannot both hold as written",
    "not_settled": "the parts together leave the hypothesis open",
}


def def_items(findings):
    """[(history key, flat item)] for every finding on the hypothesis's
    definition: one per misfit ({"part", "kind", "note"}; part "*" when the
    parts together do not settle it) and one per overlap ({"parts",
    "carrier", "note"})."""
    out = []
    for f in findings.get("definitions") or ():
        for m in f.get("misfits") or ():
            out.append((("def", m["part"], m["kind"]),
                        {"part": m["part"], "kind": m["kind"], "note": m.get("note", "")}))
        for o in f.get("overlaps") or ():
            a, b = o["parts"][:2]
            out.append((("defo", a, b),
                        {"parts": [a, b], "carrier": o.get("carrier", ""),
                         "note": o.get("note", "")}))
    return out


def def_line(sk, x):
    """A finding on the hypothesis's definition, phrased against its rule."""
    op, parts = slots.hyp_definition(sk)
    rule = ("each part is a condition the hypothesis cannot hold without — the "
            "condition it needs (a bound, a kind), never one particular way of "
            "meeting it — and all of them together settle it" if op == "and" else
            "each part on its own guarantees the hypothesis, and it cannot hold "
            "when no part does")
    head = (f"the hypothesis is defined over {', '.join(parts)} ({op.upper()}) "
            f"in the sketch")
    if "parts" in x:
        a, b = x["parts"]
        return (f"{head}, and its parts {a} and {b} are not separate facts: they "
                f"share {x['carrier']!r} ({x['note']}) — each part holds or fails "
                f"independently of the others")
    who = "the parts together" if x["part"] == "*" else f"part {x['part']}"
    return (f"{head}, and the entries do not fit its rule — {who}: "
            f"{_DEF_MISFIT.get(x['kind'], x['kind'])} ({x['note']}). {rule}")


def n_links(findings, borrowed):
    """How many of a check's broken links are borrowed facts (or are not)."""
    return sum((getattr(x, "kind", "") == "borrowed") == borrowed
               for x in findings.get("broken_links") or ())


def count_findings(findings):
    return (len(findings["pairs"]) + len(findings["argumentative"])
            + len(findings["one_object"]) + len(findings["cross_refs"])
            + len(findings.get("broken_links") or ())
            + len(def_items(findings)))


def hyp_pairs(findings, sk):
    """How many of a check's linked pairs have the hypothesis in them."""
    return sum(sk["hyp"] in k for k in findings["pairs"])


def weight(findings, sk):
    """A check's findings for choosing the plan to keep: a pair with the
    hypothesis counts double — those are the links that matter most — and
    so do a pair of entries that cannot both hold (an incoherent case) and a
    misfit of the hypothesis's own definition."""
    return (count_findings(findings) + hyp_pairs(findings, sk) + len(def_items(findings))
            + sum(1 for f in findings["pairs"].values() if f.get("excludes")))


def link_line(sk, x):
    """A broken link, phrased against the sketch: which way it runs, and
    what the entries miss — or, kind "borrowed", the fact an entry takes
    for granted from the slot it is linked to."""
    def name(n):
        return "the hypothesis" if n == sk["hyp"] else n
    a, b = x.where, x.other
    if getattr(x, "kind", "") == "borrowed":
        return (f"{name(a)}'s entry takes for granted what {name(b)}'s asserts: "
                f"{x.note} — {name(a)}'s entry must still read as possible were "
                f"{name(b)}'s to fail; write it so it does not presuppose it")
    s, t = (b, a) if b in sk["parents"].get(a, ()) else (a, b)
    how = ("is a part of" if s in sk["defs"].get(t, ("", []))[1] else
           "gates the link into" if any(s in ucs for (_g, tt), ucs
                                        in sk["gated"].items() if tt == t) else
           "holds off" if (s, t) in sk.get("off", ()) else "brings about")
    return (f"{name(s)} {how} {name(t)} in the sketch, but the entries carry no "
            f"such link: {x.note} — {name(a)}'s entry must change so the link "
            f"holds, in that direction")


def gate_pair(sk, a, b):
    """(gate, source, target) when the pair is a gate and the outcome of a
    link it gates (the plan check's gate-alone test), else None."""
    for row in sk.get("gates") or []:
        for g in row.get("gates") or ():
            if {a, b} == {g, row["target"]}:
                return g, row["source"], row["target"]
    return None


def pair_line(sk, a, b, f):
    def name(n):
        return "the hypothesis" if n == sk["hyp"] else n
    u, o = f["node"], f["other"]
    held = list(f.get("held") or [])
    gp = gate_pair(sk, a, b)
    if gp:
        g, s, t = gp
        need = (f"{name(g)} GATES the link {name(s)} -> {name(t)}: it may change "
                f"only how strongly {name(s)} brings {name(t)} about, and apart "
                f"from that must tell a reader nothing about {name(t)}")
    else:
        need = (f"with {', '.join(name(h) for h in held)} known either way, "
                f"{name(u)} must tell a reader nothing about {name(o)}"
                if held else
                f"{name(u)} and {name(o)} must tell a reader nothing about "
                f"each other")
    return (f"{name(a)} / {name(b)}: {need} — the entries "
            + ("CANNOT BOTH HOLD, though the case lets both hold: "
               if f.get("excludes") else "do: ")
            + f"{f.get('inference', '')} (carried by {f.get('carrier', '')!r} "
            f"in {name(f.get('carrier_in', u))})")


def finding_lines(findings, sk, plan=None):
    """{slot id, or "[strand label]": [lines]} — each finding phrased
    against the sketch's requirement, attached to every slot it names (a
    strand-level finding under its bracketed label: a strand's label is
    also its head slot's id). The claim writer's plan notes: the writer
    sees no other slot's entry, so a pair's note on one slot quotes the
    partner's planned material (from `plan`)."""
    ent = slots.entries_of(plan) if plan is not None else {}
    out = {}
    for (a, b), f in findings["pairs"].items():
        line = pair_line(sk, a, b, f)
        for n, o in ((a, b), (b, a)):
            if n != sk["hyp"]:
                out.setdefault(n, []).append(
                    line + (f" — {o}'s planned material: {ent[o]!r}"
                            if ent.get(o) else ""))
    for x in findings["argumentative"]:
        # an entry's finding goes to its slot (the strand, with no plan)
        slot = argument_slot(x, sk, plan) if plan is not None else None
        out.setdefault(slot or f"[{x.strand}]", []).append(
            f"[{x.strand}] {x.entry!r} is argumentative: {x.note}")
    for x in findings["one_object"]:
        out.setdefault(f"[{x.where}]", []).append(
            f"[{x.where}] reads as successive states of one object: {x.note}")
    for x in findings["cross_refs"]:
        out.setdefault(x.where, []).append(
            f"{x.where} points at {x.other}, which the sketch does not link "
            f"to it: {x.note}")
    for x in findings.get("broken_links") or []:
        out.setdefault(x.where, []).append(link_line(sk, x))
    for _k, x in def_items(findings):
        named = x["parts"] if "parts" in x else (
            list(slots.hyp_definition(sk)[1]) if x["part"] == "*" else [x["part"]])
        for n in named:
            out.setdefault(n, []).append(def_line(sk, x))
    return out


def carrier_slot(f, pair, hyp, gate=None):
    """The slot of `pair` most of the judgments put the link's carrier in
    (`votes`); None on a split or with no votes. A pair with the hypothesis
    has one slot a replan can change, whatever the votes; so does a gate
    and the outcome of a link it gates (`gate`: that gate) — the outcome's
    entry is drawn by its real causes, the gate is the slot that must stay
    clear of it."""
    if hyp in pair:
        return pair[1] if pair[0] == hyp else pair[0]
    if gate is not None:
        return gate
    votes = {n: v for n, v in (f.get("votes") or {}).items() if n in pair}
    top = [n for n, v in votes.items() if v == max(votes.values())]
    return top[0] if len(top) == 1 else None


def argument_slot(x, sk, plan):
    """The slot an argumentative finding is about — the one whose entry it
    quotes, else the slot it names — or None (it quotes no entry: there is
    nothing else in the plan for it to be about)."""
    members = {s["label"]: s["slots"] for s in sk["strands"] + sk["gates"]}
    ent = slots.entries_of(plan)
    quoted = str(x.entry).strip().lower()
    hit = next((n for n in members.get(x.strand, [x.strand])
                if quoted and (quoted in ent.get(n, "").lower()
                               or ent.get(n, "").lower() in quoted)), None)
    # a strand's label is also its head slot's id: read it as the strand
    return hit or (x.strand if x.strand in ent and x.strand not in members
                   else None)
