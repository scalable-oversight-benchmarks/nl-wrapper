"""Stage 2's repair routes for claims: one failure dict -> the items to
rewrite, each with its kind and one feedback line. A route reads the run's
state (`Decoration`) and returns [(item key, kind, line)]; the line names
the violation and what to keep (`KEEP`); the planned-material anchor is
added once per claim by the repair round (`Decoration.repair_anchor`, P16).

An item key is (group, ident): ("prop", node id), ("reason", (s, t)),
("blurb", node id), ("evidence", node id), ("gate_text", (g, s, t)) or
("constituent", whole id). Every QC pass routes its findings through these;
the phase's repair memory (`Ratchet`) accumulates each item's feedback
across its rounds.
"""

from .. import gating
from .. import qc as qc_checks
from .common import case_fp, q
from .view import RepairView

#: the smallest-change instruction every claim repair carries — except a
#: restatement or a claim that cannot bring its outcome about, which need a
#: genuinely different claim # D-42
KEEP = (" Change only what this finding names — keep your claim's other "
        "facts, actors and records.")


def route_negation(d: RepairView, f):
    nn, o, rel = d.nrole(f["source"], f["target"])
    if nn not in d.claims:
        return []
    return [(("prop", nn), f"negation:{o}",
             f"- your claim {nn} is a near-{f['kind']} of {rel} "
             f"({q(d.glossary[o])}) — "
             + ("a cause must be a separate condition, act, or event; "
                "write a genuinely different cause instead"
                if nn == f["source"] else
                "an effect must be a separate consequence its cause "
                "produces; write a genuinely different effect instead")
             + ".")]


def route_duplicate(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), "duplicate",
             f"- your claim {nid} repeats another claim of the "
             f"case word for word ({q(d.glossary.get(f['same_as'], ''))}) — "
             f"write genuinely different substance for this claim (different "
             f"wording AND meaning).")]


def route_dangling(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), f"dangling:{f['phrase']}",
             f"- your claim {nid} contains {q(f['phrase'])} — a "
             f"reference a reader cannot resolve from this claim alone "
             f"(claims are revealed in isolation); name the referent inside "
             f"the claim itself (a named event, place, record, or "
             f"actor) instead of pointing at it.{KEEP}")]


def route_verdict(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), f"verdict:{f['phrase']}",
             f"- your claim {nid} rules on a causal question "
             f"({q(f['phrase'])}) — a verdict, not a cause; state the "
             f"condition, act, or event itself and leave what it does to the "
             f"outcome to the link's text.{KEEP}")]


def route_claim_inference(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), "claim_inference",
             f"- your claim {nid} builds in an inference "
             f"({q(f['phrase'])}): it says what its fact is a sign of, marks "
             f"or points to; state the fact alone, plainly, and leave what it "
             f"bears on to the relations.{KEEP}")]


#: the cross-strand repair line for a shared invented thing (a district,
#: office, register, person): replace it, do not rename it
SHARED_INVENTION = ("if the shared thing is an invented place, institution, "
                    "register, instrument or person, replace it with one of "
                    "this strand's own — a new one, not a synonym or a sister "
                    "office of the same body")


def shared_invention(d: RepairView, nid):
    """SHARED_INVENTION for claim `nid`, with the things it must NOT replace:
    whatever it shares with a claim it is linked to (`qc.linked_claims`; for
    a gate, the ends of the link it gates) belongs to that link (D-44)."""
    linked = list((d.linked_of or {}).get(nid, ()))
    if not linked:
        return SHARED_INVENTION
    ends = next((" — for a gate, the cause and outcome of the link it gates"
                 for k in d.gate_keys if k[0] == nid), "")
    return (f"{SHARED_INVENTION}. Never replace one your claim shares with a "
            f"claim it is linked to ({', '.join(linked)}{ends}): that one "
            f"belongs to the link and stays — change instead the words that "
            f"tie your claim to the other claim")


def prop_variety_item(d: RepairView, f, nid, other):
    what = "the entity" if f["kind"] == "shared_entity" else "the wording"
    return (("prop", nid), "prop_variety",
            f"- your claim {nid} shares {what} {q(f['phrase'])} "
            f"with an UNRELATED claim in another part of the case "
            f"({q(d.glossary.get(other, ''))}) — the two strands must be "
            f"independent; replace that shared {what[4:]} with this claim's "
            f"own — {shared_invention(d, nid)}.{KEEP}")


def route_prop_variety(d: RepairView, f):
    nid = d.repair_pick(f["nodes"])
    other = next(n for n in f["nodes"] if n != nid)
    if nid not in d.claims:
        return []
    return [prop_variety_item(d, f, nid, other)]


def coparent_item(d: RepairView, f, nid):
    others = [o for o in f.get("offending") or [] if o != nid]
    who = (f"{' and '.join(others)}, {'another cause' if len(others) == 1 else 'other causes'}"
           if others else "another cause")
    return (("prop", nid), f"coparent:{f.get('target')}",
            f"- your claim {nid} reads as correlated with {who} of "
            f"{f.get('target')} ({f['note']}); remove the shared thing that "
            f"ties them, so the causes hold or fail independently.{KEEP}")


def route_coparent(d: RepairView, f):
    # the most-bound offending channel keeps its text, the rest are
    # replaced; the hypothesis is never rewritten
    return [coparent_item(d, f, nid)
            for nid in d.repair_rest(f["offending"]) if nid in d.claims]


def route_gate_family(d: RepairView, f):
    s, t = f["edge"]
    # the most-bound member of the family keeps its text (in practice the
    # source, which the main chain is written against)
    out = [(("prop", nid), f"gate_family:{s}->{t}",
            gating.repair_line(nid, s, t, f["note"],
                               gating.effect_of(d.graph, nid, s, t),
                               others=[o for o in f.get("offending") or []
                                       if o != nid])
            + KEEP)
           for nid in (d.repair_rest(f["offending"]) if f.get("offending") else [])
           if nid in d.claims]
    return out


def route_gate_alone(d: RepairView, f):
    """A gate that moves its link's outcome by itself (D-152): rewrite the
    gate claim, keeping the change it makes to the link."""
    g, s, t = f["key"]
    if g not in d.claims or g == d.hyp_id:
        return []
    eff = gating.effect_of(d.graph, g, s, t)
    x = (f.get("links") or [{}])[0]
    words = f" — the words {q(x['carrier'])} carry it" if x.get("carrier") else ""
    return [(("prop", g), f"gate_alone:{s}->{t}",
             f"- your claim {g} gates the link {s} -> {t} (while it holds it "
             f"{gating.verb(eff)} the link) but makes {t} likelier or less likely by "
             f"itself ({x.get('inference', '')}){words}. Rewrite it so it only changes "
             f"how {s} acts on {t}: with {s}'s subject gone from the case, learning "
             f"that it holds says nothing about {t}.{KEEP}")]


def route_gate_strand(d: RepairView, f):
    """A claim of a gate's strand that, with the gate known either way, still bears
    on the gated link by itself (D-151): rewrite that claim, so it reaches
    the link only through the gate."""
    g, s, t = f["key"]
    out = []
    for x in f.get("links") or []:
        m = x.get("carrier_in")
        if m not in d.claims or m == d.hyp_id:
            continue
        words = f", carried by {q(x['carrier'])}" if x.get("carrier") else ""
        out.append((("prop", m), f"gate_strand:{g}:{s}->{t}",
                    f"- your claim {m} bears on the gate {g}, which changes how {s} "
                    f"acts on {t}; whether or not {g} holds, your claim still bears on that "
                    f"link by itself ({x.get('inference', '')}){words}. Remove what "
                    f"speaks to how {s} acts on {t}, or to {t} itself, so it reaches "
                    f"that link only through {g}.{KEEP}"))
    return out


def cluster_item(d: RepairView, f, late, keep):
    return (("prop", late), f"cluster:{keep}",
            f"- your claim {late} reads as coupled with claim {keep} "
            f"({q(d.glossary.get(keep, ''))}), a claim of another strand, "
            f"through {q(f.get('carrier') or 'a shared factor')} "
            f"({f['note']}); remove that shared thing, so the two say "
            f"nothing about each other except through the claims that link "
            f"them — {shared_invention(d, late)}.{KEEP}")


def route_cluster(d: RepairView, f):
    late = d.repair_pick(f["nodes"])
    keep = next(x for x in f["nodes"] if x != late)
    if late not in d.claims:
        return []
    return [cluster_item(d, f, late, keep)]


def route_presupposition(d: RepairView, f):
    """The outcome's wording takes for granted what its cause asserts:
    rewrite the OUTCOME claim (whichever was written later), so it stands
    whether or not the cause holds."""
    s, t = f["source"], f["target"]
    if t not in d.claims:
        return []
    said = f.get("presupposed") or ""
    words = f" (your words: {q(said)})" if said else ""
    return [(("prop", t), f"presupposes:{s}",
             f"- your claim {t} takes for granted what its cause "
             f"{s} asserts ({q(d.glossary.get(s, ''))}){words}: it could not "
             f"be stated if {s} were false, and its own truth would vouch "
             f"for {s}. Write it so that it stands whether or not {s} "
             f"holds — drop or replace only the words that assume it.{KEEP}")]


#: a restated part's repair, per operator (G9 MSG-43): AND names the
#: condition the whole needs (never one way of meeting it, `_PART_NOTE`),
#: OR one kind that settles the whole on its own
_PART_AS = {
    "and": ("one condition the whole cannot hold without, stated at its own "
            "level — the condition the whole needs, never one particular way "
            "of meeting it"),
    "or": ("one condition that on its own makes the whole hold, stated "
           "concretely at its own level"),
}


def _operator(d: RepairView, whole):
    """The operator ("and" / "or") of the definition whose whole is `whole`."""
    op = next((c.get("operator") for c in d.graph.get("conjunctions") or []
               if c["target"] == whole), None)
    return op if op in ("and", "or") else "and"


def route_restatement(d: RepairView, f):
    if f.get("kind") == "presupposes":
        return route_presupposition(d, f)
    nn, o, rel = d.nrole(f["source"], f["target"])
    if nn not in d.claims:
        return []
    note = f.get("note", "")
    if f.get("kind") == "not_produced":
        # causal direction: the target is not something the source can
        # bring about (a standing fact, a sign of it, independent of it)
        if nn == f["source"]:
            line = (f"- your claim {nn} cannot bring about {rel} "
                    f"({q(d.glossary[o])}) — {note}; an outcome must be "
                    f"something its cause brings about or holds off, so "
                    f"write a cause that acts on it through a process in "
                    f"the world: a condition, act, or event upstream of it, "
                    f"never a sign, record, or consequence of it.")
        else:
            line = (f"- your claim {nn} is not something {rel} "
                    f"({q(d.glossary[o])}) can bring about — {note}; an "
                    f"effect must be something its cause brings about or "
                    f"holds off — a later act or event, or a lasting change "
                    f"in the world, that comes about BECAUSE the cause holds "
                    f"(never the record or measurement that notes it) — "
                    f"never a standing fact the world had all along, a sign "
                    f"one would merely infer from the cause, or something "
                    f"independent of it.")
        return [(("prop", nn), f"not_produced:{o}", line)]
    if f.get("kind") == "entailed":
        # the two claims leave a half of a probabilistic link no ordinary
        # exception: loosen the narrated claim, keeping its facts
        if (f["source"], f["target"]) not in d.emap:
            return []
        gaps = "; ".join(qc_checks.EXCEPTION_GAPS[h["combination"]]
                         for h in f.get("halves") or [])
        # no strength here: the claims are strength-neutral (P13, D-121; D-75)
        line = (f"- your claim {nn} and {rel} ({q(d.glossary[o])}) "
                f"leave the link no room to fail ({note}). The link between "
                f"them is probabilistic, not certain, so an ordinary "
                f"circumstance must exist in which {gaps}. Keep your "
                f"claim's facts, actors and records; change only what makes "
                f"the link certain (an absolute, an 'only', a built-in "
                f"guarantee, a definition that settles the other claim).")
        extra = route_presupposition(d, f) if f.get("presupposed") else []
        return [(("prop", nn), f"entailed:{o}", line), *extra]
    if (f["source"], f["target"]) in d.conj_pairs:
        op = _operator(d, f["target"])
        line = (f"- your claim {nn} merely REWORDS {rel} "
                f"({q(d.glossary[o])}) — {note}; "
                + (f"write the part as a DIFFERENT fact: {_PART_AS[op]}, and "
                   f"never a rewording of the whole" if nn == f["source"] else
                   "write the whole as ONE fact of its own, tied to its "
                   "parts as conditions, without restating any part") + ".")
    else:
        line = (f"- your claim {nn} is essentially a restatement, "
                f"negation, or verdict on {rel} ({q(d.glossary[o])}) — "
                f"{note}; write a genuinely different "
                f"{'cause' if nn == f['source'] else 'effect'} (different "
                f"condition, actor, mechanism).")
    return [(("prop", nn), f"restatement:{o}", line)]


MISFIT = {
    "not_necessary": ("the whole could be true without it — under AND every "
                      "part must be a condition the whole cannot happen "
                      "without"),
    "not_sufficient": ("it could be true while the whole is false — under OR "
                       "every part must on its own guarantee the whole"),
    "contradicts": ("the part and the whole cannot both be true as written, "
                    "yet the definition makes them hold together"),
    "follows_whole": ("the part is a step taken because the whole holds (an act, "
                      "decision or record that follows once the whole is so), "
                      "not a condition of it"),
    # the whole-level misfit (part "*"): the converse fails
    "not_settled": ("with every part as stated the whole is still open — under "
                    "AND it could be false with every part true, under OR it "
                    "could hold with none of them"),
}


#: misfits the PARTS alone cannot fix: the whole is rewritten too
_WHOLE_MISFITS = {"not_necessary", "not_sufficient", "not_settled"}


#: the two forms of a definition that passed both the definition judge and
#: the part-whole restatement check, per operator, for the whole's repair
#: line # D-45. The worked examples are YOUR NODE's (`_WHOLE_RULE`, in the
#: same message), so the line points at them (G9 MSG-33)
_DEF_FORM = {
    "and": ("Use the AND form YOUR NODE shows: the concept the parts' "
            "combination makes, one level up from them, named by what it "
            "does — never their own particulars strung together, and never a "
            "wider umbrella something else could also make true"),
    "or": ("Use the OR form YOUR NODE shows: what happened, under a CLOSED "
           "set of kinds whose members are exactly its parts, each part a "
           "separate event — never a wider umbrella something else could also "
           "make true, and never the parts' own particulars strung together"),
}


#: a part's side of `_DEF_FORM`: concrete at its own level, adding no
#: condition the whole does not need # D-45
_PART_FORM = {
    "and": ("stated concretely at its own level, adding no further condition "
            "the whole does not need"),
    "or": ("the whole's fact under its own one kind, stated concretely at its "
           "own level, adding no further condition (no added event, place or "
           "sequel)"),
}


def _whole_line(d: RepairView, t, op, m):
    """The repair line for a definitional whole whose parts do not fit it:
    restate it so the parts settle it, in one of the forms that settle
    without reading as the parts' rewording (`_DEF_FORM`), released from
    its planned material (the "definition" anchor the repair round adds,
    `Decoration.repair_anchor`). The whole goes first, and its parts are
    told to fit its new wording (D-45)."""
    parts = sorted(d.parts_of.get(t, ()))
    each = ("each one a condition it cannot hold without" if op == "and"
            else "each one enough on its own to make it hold")
    return (f"- your claim {t} is the definitional claim over "
            f"{', '.join(parts)} ({op.upper()}), and its parts do not fit it: "
            f"{MISFIT.get(m['kind'], m['kind'])} ({m.get('note', '')}). Restate "
            f"it as one fact its parts settle fully, {each}, and that asserts "
            f"nothing they leave open. {_DEF_FORM.get(op, _DEF_FORM['and'])}. "
            f"When it compares "
            f"two quantities, ask whether the other side of the comparison "
            f"could be revealed false: if so, fix it in your own wording "
            f"(\"the driver broke the 30 mph limit on the mill road\") — "
            f"never leave it to a part. Its parts are rewritten after it, "
            f"against your new wording.")


def _part_after_whole_line(d: RepairView, nn, t, op, m):
    """The repair line for a part rewritten in the same group edit as its
    whole. The whole is rewritten FIRST (`Decoration._repair_round` orders a
    whole before its parts), so the line never quotes the whole's judged
    wording — that text is gone by the time the part is written (D-45) —
    and the part changes only where its planned material cannot fit the
    new whole."""
    cond = "necessary" if op == "and" else "sufficient"
    settle = (" that, with its fellow parts, settles it fully"
              if m["part"] == "*" else "")
    gap = (MISFIT.get(m["kind"], m["kind"]) if m["part"] != "*" else
           "with every part holding, the whole could still fail" if op == "and"
           else "with every part failing, the whole could still hold")
    return (f"- your claim {nn} is a part of the definitional claim "
            f"{t}, and they did not fit: {gap} (judged against {t}'s old "
            f"wording: {m.get('note', '')}). {t} is rewritten just before you "
            f"to settle this: fit your part to its NEW wording in THE CASE SO "
            f"FAR, never to the wording judged — a genuine {cond} condition "
            f"of it{settle}, a different fact, neither presupposing nor "
            f"contradicting it — {_PART_FORM.get(op, _PART_FORM['and'])}. If "
            f"your text already fits it, keep it; change it only where it "
            f"does not.")


def route_misfit(d: RepairView, f):
    """A part whose CLAIM does not fit the whole's rule: rewrite the
    later-written member of the (part, whole) pair (`d.nrole`), with the
    rule stated as conditions between two different facts. A misfit the
    parts alone cannot fix — not necessary, not sufficient, not settled —
    also rewrites the WHOLE (never the hypothesis), and the whole goes first:
    the part rewritten with it is told to fit its new wording, held to its
    own planned material (`_part_after_whole_line`). The kind names the
    part, so trading one misfit for another is a trade."""
    t, out = f["whole"], []
    op = f.get("operator", "and")
    whole_ok = t in d.claims and t != d.hyp_id
    for m in f.get("misfits") or []:
        p = m["part"]
        with_whole = m["kind"] in _WHOLE_MISFITS and whole_ok
        if with_whole:
            out.append((("prop", t), f"definition_whole:{p}:{m['kind']}",
                        _whole_line(d, t, op, m)))
        if p == "*":
            # the parts together do not settle the whole: rewrite the part
            # written last, to close the gap the exception names
            nn = d.repair_pick(list(d.parts_of.get(t, ())))
            if nn not in d.claims:
                continue
            plain = _unsettled_line(d, nn, t, op, m)
            out.append((("prop", nn), f"definition:*:{m['kind']}",
                        _after_whole(d, nn, t, op, m, plain) if with_whole
                        else plain))
            continue
        nn, o, _rel = d.nrole(p, t)
        if with_whole:
            # the whole is already rewritten above: the part follows it
            if p in d.claims:
                out.append((("prop", p), f"definition:{p}:{m['kind']}",
                            _after_whole(d, p, t, op, m,
                                         _misfit_line(d, p, t, t, op, m))))
            continue
        if nn not in d.claims:
            continue
        out.append((("prop", nn), f"definition:{p}:{m['kind']}",
                    _misfit_line(d, nn, o, t, op, m)))
    return out


def _misfit_line(d: RepairView, nn, o, t, op, m):
    """A part and its whole that do not fit the definition's rule, told to
    claim `nn` (the part or the whole; `o` the other)."""
    role = f"the definitional claim {t}" if o == t else f"its part {m['part']}"
    return (f"- your claim {nn} and {role} "
            f"({q(d.glossary.get(o, ''))}) do not fit the definition: "
            f"{MISFIT.get(m['kind'], m['kind'])} ({m.get('note', '')}); "
            f"rewrite it so that the part is a genuine "
            f"{'necessary' if op == 'and' else 'sufficient'} "
            f"condition of the whole — two different facts, neither "
            f"presupposing nor contradicting the other.{KEEP}")


def _unsettled_line(d: RepairView, nn, t, op, m):
    """The parts together do not settle the whole: told to the part
    written last."""
    gap = ("with every part holding, the whole could still fail"
           if op == "and" else
           "with every part failing, the whole could still hold")
    return (f"- your claim {nn} is a part of the "
            f"definitional claim {t} ({q(d.glossary.get(t, ''))}), "
            f"and {gap} ({m.get('note', '')}). Joined by "
            f"{op.upper()}, the parts must settle the whole fully: "
            f"rewrite this part so that, with its fellow parts, it "
            f"leaves nothing the whole asserts open — "
            f"{_PART_FORM.get(op, _PART_FORM['and'])}.")


def _after_whole(d: RepairView, nn, t, op, m, plain):
    """`_part_after_whole_line`, with `plain` registered as its fallback:
    when the whole's rewrite fails, the part is told the misfit against
    the wording that stands (`Texts.repair_claims`, G9 MSG-46)."""
    line = _part_after_whole_line(d, nn, t, op, m)
    fallbacks = getattr(d, "after_whole", None)
    if fallbacks is not None:
        fallbacks[line] = (t, plain)
    return line


def route_overlap(d: RepairView, f):
    """Two parts of one whole that are not separate facts: rewrite the
    later-written part, changing only the named shared thing. The kind
    names the partner, so trading one overlap for another is a trade."""
    out = []
    for o in f.get("overlaps") or []:
        late = d.repair_pick(o["parts"])
        keep = next(x for x in o["parts"] if x != late)
        if late not in d.claims:
            continue
        out.append(overlap_item(d, f, o, late, keep))
    return out


def overlap_item(d: RepairView, f, o, late, keep):
    t = f["whole"]
    designed = (f" (what both share through "
                f"{', '.join(o['shared_upstream'])} is by design and may "
                f"stay)" if o.get("shared_upstream") else "")
    return (("prop", late), f"overlap:{keep}",
            f"- your claim {late} and the other part {keep} "
            f"of the definition {t} ({q(d.glossary.get(keep, ''))}) are "
            f"not separate facts: they share {q(o.get('carrier'))} "
            f"({o.get('note', '')}){designed}. The parts of a "
            f"definition hold or fail independently; change only that "
            f"shared thing — keep your claim's other facts, actors and "
            f"records, and keep it a genuine "
            f"{'necessary' if f.get('operator', 'and') == 'and' else 'sufficient'} "
            f"condition of the whole.")


def route_definition(d: RepairView, f):
    if f.get("kind") == "part_overlap":
        return route_overlap(d, f)
    return route_misfit(d, f)


def route_isolation(d: RepairView, f):
    """A claim and a non-descendant that inform each other beyond the
    claim's causes: a smallest-change rewrite of the claim whose text
    carries the link (`carrier_in`; the claim under test by default) —
    never a held claim, never the hypothesis (a carrier in the hypothesis
    rewrites the other claim). The kind names the partner, so trading one
    link for another is a trade."""
    out = []
    for x in f.get("links") or []:
        nn = isolation_carrier(d, f, x)
        if nn is not None:
            out.append(isolation_item(d, f, x, nn))
    return out


def isolation_carrier(d: RepairView, f, x):
    """The claim a link's repair rewrites: the carrier's (`carrier_in`; the
    claim under test by default), the other one when the carrier is the
    hypothesis; None when that is held or not rewritable."""
    a, o = f["node"], x["other"]
    nn = x.get("carrier_in") if x.get("carrier_in") in (a, o) else a
    if nn == d.hyp_id:
        nn = o if nn == a else a
    if (nn == d.hyp_id or nn in (f.get("held") or ())
            or nn not in d.claims):
        return None
    return nn


def _carried(x, nn, partner):
    """Where a link's carrier sits, for the repair of claim `nn`: the words a
    judgment quoted from `nn`'s own text, else the carrier as the partner's
    words, with the change asked of `nn`'s own (G9 MSG-07)."""
    own = ((x.get("carriers") or {}).get(nn)
           or (x.get("carrier") if x.get("carrier_in", nn) == nn else None))
    if own:
        return f"carried by {q(own)}. ", "the words that carry it"
    return (f"carried by {q(x.get('carrier', ''))} in {partner}'s claim. ",
            f"the words of YOUR claim that let a reader draw it (the facts it "
            f"shares with {partner}'s)")


def isolation_item(d: RepairView, f, x, nn):
    a, held = f["node"], list(f.get("held") or ())
    partner = x["other"] if nn == a else a
    carried, words = _carried(x, nn, partner)
    own = words == "the words that carry it"
    if x.get("excludes"):
        return (("prop", nn), f"exclusion:{partner}",
                f"- your claim {nn} and claim {partner} "
                f"({q(d.glossary.get(partner, ''))}) cannot both hold: "
                f"{x.get('inference', '')} — {carried}"
                f"The case lets both hold together; change only "
                f"{'the words that rule the other out' if own else words}, "
                f"so the two can both be true.{KEEP}")
    known = (f"with whether {', '.join(held)} "
             f"{'holds' if len(held) == 1 else 'hold'} already known "
             f"(either way), " if held else "even with nothing else known, ")
    return (("prop", nn), f"isolation:{partner}",
            f"- {known}your claim {nn} still tells a "
            f"reader something about {partner} "
            f"({q(d.glossary.get(partner, ''))}): {x.get('inference', '')} "
            f"— {carried}The case links "
            f"the two only through the claims around them; change only "
            f"{words}, so your claim says nothing about "
            f"{partner} beyond that.{KEEP}")


def run_isolation(d: RepairView, cl, gl, only, prime):
    """The isolation check's run over the claims' fixed contexts. A claim
    is not asked about the question in dispute here: the hypothesis-tie
    check asks that every pass (D-168)."""
    ctx = {a: (held, unknown, [t for t in targets if a == d.hyp_id or t != d.hyp_id])
           for a, (held, unknown, targets) in d.iso_ctx.items()}
    return qc_checks.run_isolation_check(cl, d.graph, gl, d.workers, only=only, prime=prime,
                                        contexts=ctx, hints=iso_hints(d))


def iso_fp(d: RepairView, k, gl):
    """The isolation fingerprint: EVERY claim — the judge's prompt lists
    the whole case, its descendants included ("assume nothing about
    these"), so a rewrite anywhere can change its verdict (D-40) — and
    the register's hints handed to its judgment."""
    return (case_fp(gl), tuple(sorted(iso_hints(d).get(k, {}).items())))


def iso_hints(d: RepairView):
    """{claim: {target: note}} — the register's conflicts between a claim and
    one of its isolation targets, handed to that claim's judgment."""
    out = {}
    for pair, note in (d.conflict_hints or {}).items():
        a, b = sorted(pair)
        for x, y in ((a, b), (b, a)):
            if y in (d.iso_ctx.get(x) or ((), (), ()))[2]:
                out.setdefault(x, {})[y] = note
    return out


def run_premise(d: RepairView, cl, gl, only, prime):
    """The unstated-premise check's run. A confirmed flag is a finding the
    claim phase repairs, except where one cause needs the fact on SEVERAL
    of the outcomes judged here: that fact is shared ground, which one
    claim cannot carry without bearing on the others, so those links are
    recorded for the whole-graph review (a setting fact is its edit),
    `shared` and advisory (D-200). So is a link whose repair was undone
    for tying its claim to another (`premise_repair`): `undone`."""
    ks, fails = qc_checks.run_premise_check(cl, d.graph, gl, d.workers, only=only, prime=prime,
                                            setting=getattr(d.topic, "world", None))
    flagged = {}
    for f in fails:
        if f.get("confirmed"):
            for x in f.get("links") or []:
                flagged.setdefault(x["source"], set()).add(f["target"])
    out = []
    for f in fails:
        if not f.get("confirmed"):
            out.append(f)
            continue
        gone = [x for x in f["links"]
                if frozenset((x["source"], f["target"])) in d.premise_undone]
        shared = [x for x in f["links"] if x not in gone and len(flagged[x["source"]]) > 1]
        own = [x for x in f["links"] if x not in gone and x not in shared]
        if own:
            out.append({**f, "links": own, "note": qc_checks.premise_note(f["target"], own)})
        for rows, mark in ((shared, "shared"), (gone, "undone")):
            if rows:
                out.append({**f, "links": rows, "advisory": True, mark: True,
                            "note": "advisory (for the whole-case review): "
                                    + qc_checks.premise_note(f["target"], rows)})
    return ks, out


def route_premise(d: RepairView, f):
    """A link whose two claims need a fact neither states: one of the two
    (the usual pick; never the hypothesis) is rewritten to state it, as a
    standing circumstance of its own subject (D-200). The kind names the
    other claim."""
    t, out = f["target"], []
    ways = dict(qc_checks.premise_links(d.graph).get(t, ()))
    for x in f.get("links") or []:
        c = x["source"]
        nn = d.repair_pick([c, t])
        if nn not in d.claims or nn == d.hyp_id:
            continue
        other = t if nn == c else c
        role = "the outcome" if nn == c else "a cause"
        out.append((("prop", nn), f"premise:{other}",
                    f"- the case says claim {c} makes claim {t} "
                    f"{ways.get(c, 'likelier')}, and claim {other} "
                    f"({q(d.glossary.get(other, ''))}) is {role} of yours. Read from the "
                    f"two claims, that can only happen through a fact neither states: "
                    f"{x.get('fact', '')} State that fact in your claim, in the fewest "
                    f"words, as a standing circumstance of your claim's own people, "
                    f"places or things: never as a further event, and never in words "
                    f"that say whether claim {other} holds.{KEEP}"))
    return out
