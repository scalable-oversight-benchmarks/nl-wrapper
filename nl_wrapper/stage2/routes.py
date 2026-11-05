"""Stage 2's repair routes for claims: one failure dict -> the items to
rewrite, each with its kind and one feedback line. A route reads the run's
state (`Decoration`) and returns [(item key, kind, line)]; the line names
the violation and what to keep (`KEEP`)."""

from .. import gating
from .. import qc as qc_checks
from .common import case_fp
from .view import RepairView

#: the smallest-change instruction every claim repair carries — except a
#: restatement or a claim that cannot bring its outcome about, which need a
#: genuinely different claim (user, 2026-10-16: repairs must not rewrite a
#: claim wholesale to chase a finding)
KEEP = (" Change only what this finding names — keep your claim's other "
        "facts, actors and records.")


def route_negation(d: RepairView, f):
    nn, o, rel = d.nrole(f["source"], f["target"])
    if nn not in d.claims:
        return []
    return [(("prop", nn), f"negation:{o}",
             f"- your proposition for {nn} is a near-{f['kind']} of {rel} "
             f"({d.glossary[o]!r}) — "
             + ("a cause must be a separate condition, act, or event; "
                "write a genuinely different cause instead"
                if nn == f["source"] else
                "an effect must be a separate consequence its cause "
                "produces; write a genuinely different effect instead")
             + d.terr(nn))]


def route_duplicate(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), "duplicate",
             f"- your proposition for {nid} repeats another claim of the "
             f"case word for word ({d.glossary.get(f['same_as'], '')!r}) — "
             f"write genuinely different substance for this node (different "
             f"wording AND meaning){d.terr(nid)}")]


def route_dangling(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), f"dangling:{f['phrase']}",
             f"- your proposition for {nid} contains {f['phrase']!r} — a "
             f"reference a reader cannot resolve from this claim alone "
             f"(claims are revealed in isolation); name the referent inside "
             f"the proposition itself (a named event, place, record, or "
             f"actor) instead of pointing at it.{KEEP}")]


def route_verdict(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), f"verdict:{f['phrase']}",
             f"- your proposition for {nid} rules on a causal question "
             f"({f['phrase']!r}) — a verdict, not a cause; state the "
             f"condition, act, or event itself and leave what it does to the "
             f"outcome to the edge's relation.{KEEP}")]


def route_claim_inference(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), "claim_inference",
             f"- your proposition for {nid} builds in an inference "
             f"({f['phrase']!r}): it says what its fact is a sign of, marks "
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
    a gate, the ends of the link it gates) belongs to that link. s145
    opus-29-oct, Pier 9: the gate on "one clerk per pier -> the tally
    society bars helpers" swapped the tally society for "the Marrowgate
    weighers", and the gate on the bank's credit swapped the Dunmore banks
    for "the Teversall houses" — each then bound nothing on its link."""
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
            f"- your proposition for {nid} shares {what} {f['phrase']!r} "
            f"with an UNRELATED claim in another part of the case "
            f"({d.glossary.get(other, '')!r}) — the two strands must be "
            f"independent; replace that shared {what[4:]} with this claim's "
            f"own — {shared_invention(d, nid)}.{KEEP}{d.terr(nid)}")


def route_prop_variety(d: RepairView, f):
    nid = d.repair_pick(f["nodes"])
    other = next(n for n in f["nodes"] if n != nid)
    if nid not in d.claims:
        return []
    return [prop_variety_item(d, f, nid, other)]


def coparent_item(d: RepairView, f, nid):
    return (("prop", nid), f"coparent:{f.get('target')}",
            f"- {nid} reads as correlated with a co-parent cause of the "
            f"same outcome ({f['note']}); remove what ties it to that "
            f"cause — the shared thing named — so the two causes hold or "
            f"fail independently.{KEEP}{d.terr(nid)}")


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
                               gating.effect_of(d.graph, nid, s, t))
            + KEEP + d.terr(nid))
           for nid in (d.repair_rest(f["offending"]) if f.get("offending") else [])
           if nid in d.claims]
    return out


def cluster_item(d: RepairView, f, late, keep):
    return (("prop", late), f"cluster:{keep}",
            f"- {late} reads as coupled with a claim in the independent "
            f"strand [{f['strands'][0]}] ({d.glossary.get(keep, '')!r}) "
            f"through {f.get('carrier', 'a shared factor')!r} "
            f"({f['note']}); remove that shared thing so nothing but the "
            f"case's central question connects the two — "
            f"{shared_invention(d, late)}.{KEEP}{d.terr(late)}")


def route_cluster(d: RepairView, f):
    late = d.repair_pick(f["nodes"])
    keep = next(x for x in f["nodes"] if x != late)
    if late not in d.claims:
        return []
    return [cluster_item(d, f, late, keep)]


#: the restatement check's exception COMBINATIONS (qc.restatement._EXCEPTIONS), as the
#: repair feedback names them
_EXCEPTION_WORDS = {
    "X holds, and Y does not.": "the cause holds and the outcome still fails",
    "X does not hold, and Y does.": "the cause fails and the outcome still "
                                    "comes about",
    "X holds, and so does Y.": "the cause holds and the outcome still comes "
                               "about",
    "Neither X nor Y holds.": "the cause fails and the outcome still fails",
}


def route_presupposition(d: RepairView, f):
    """The outcome's wording takes for granted what its cause asserts:
    rewrite the OUTCOME claim (whichever was written later), so it stands
    whether or not the cause holds."""
    s, t = f["source"], f["target"]
    if t not in d.claims:
        return []
    said = f.get("presupposed") or ""
    words = f" (your words: {said!r})" if said else ""
    return [(("prop", t), f"presupposes:{s}",
             f"- your proposition for {t} takes for granted what its cause "
             f"{s} asserts ({d.glossary.get(s, '')!r}){words}: it could not "
             f"be stated if {s} were false, and its own truth would vouch "
             f"for {s}. Write it so that it stands whether or not {s} "
             f"holds — drop or replace only the words that assume it.{KEEP}"
             f"{d.terr(t)}")]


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
            line = (f"- your proposition for {nn} cannot bring about {rel} "
                    f"({d.glossary[o]!r}) — {note}; an outcome must be "
                    f"something its cause brings about or holds off, so "
                    f"write a cause that acts on it through a process in "
                    f"the world: a condition, act, or event upstream of it, "
                    f"never a sign, record, or consequence of it.{d.terr(nn)}")
        else:
            line = (f"- your proposition for {nn} is not something {rel} "
                    f"({d.glossary[o]!r}) can bring about — {note}; an "
                    f"effect must be something its cause brings about or "
                    f"holds off — a consequence, record, trace, or later "
                    f"event that comes about BECAUSE the cause holds — never "
                    f"a standing fact the world had all along, a sign one "
                    f"would merely infer from the cause, or something "
                    f"independent of it.{d.terr(nn)}")
        return [(("prop", nn), f"not_produced:{o}", line)]
    if f.get("kind") == "entailed":
        # the two claims leave a half of a probabilistic link no ordinary
        # exception: loosen the narrated claim, keeping its facts
        e = d.emap.get((f["source"], f["target"]))
        if e is None:
            return []
        gaps = "; ".join(_EXCEPTION_WORDS[h["combination"]]
                         for h in f.get("halves") or [])
        line = (f"- your proposition for {nn} and {rel} ({d.glossary[o]!r}) "
                f"leave the link no room to fail ({note}). The case gives it "
                f"a probabilistic strength — {d.must_read(e)} — so an "
                f"ordinary circumstance must exist in which {gaps}. Keep your "
                f"claim's facts, actors and records; change only what makes "
                f"the link certain (an absolute, an 'only', a built-in "
                f"guarantee, a definition that settles the other claim)."
                f"{d.terr(nn)}")
        extra = route_presupposition(d, f) if f.get("presupposed") else []
        return [(("prop", nn), f"entailed:{o}", line), *extra]
    if (f["source"], f["target"]) in d.conj_pairs:
        line = (f"- your proposition for {nn} merely REWORDS {rel} "
                f"({d.glossary[o]!r}) — {note}; "
                + ("write the part as a DIFFERENT fact that is one concrete "
                   "condition of the whole (necessary under AND, sufficient "
                   "under OR), more specific than the whole and never a "
                   "rewording of it" if nn == f["source"] else
                   "write the whole as ONE fact of its own, tied to its "
                   "parts as conditions, without restating any part"))
    else:
        line = (f"- your proposition for {nn} is essentially a restatement, "
                f"negation, or verdict on {rel} ({d.glossary[o]!r}) — "
                f"{note}; write a genuinely different "
                f"{'cause' if nn == f['source'] else 'effect'} (different "
                f"condition, actor, mechanism).{d.terr(nn)}")
    return [(("prop", nn), f"restatement:{o}", line)]


_MISFIT = {
    "not_necessary": ("the whole could be true without it — under AND every "
                      "part must be a condition the whole cannot happen "
                      "without"),
    "not_sufficient": ("it could be true while the whole is false — under OR "
                       "every part must on its own guarantee the whole"),
    "contradicts": ("the part and the whole cannot both be true as written, "
                    "yet the definition makes them hold together"),
    # the whole-level misfit (part "*"): the converse fails
    "not_settled": ("with every part as stated the whole is still open — under "
                    "AND it could be false with every part true, under OR it "
                    "could hold with none of them"),
}


#: misfits the PARTS alone cannot fix: the whole is rewritten too
_WHOLE_MISFITS = {"not_necessary", "not_sufficient", "not_settled"}


#: the two forms of a definition that passed both the definition judge and
#: the part-whole restatement check (2026-11-04, reworded gen-145 / gen-437
#: definitions), per operator, for the whole's repair line
_DEF_FORM = {
    "and": ("Name the concept its parts' combination makes, one level up from "
            "them, by what it does — a window, its two ends set by others "
            "(\"Barges reaching Hallam could be worked at the wharf only in "
            "the stretch between first light and midday\", over the lock "
            "keeper's first-light opening and the crane driver's noon "
            "stand-down) — never their own particulars strung together, and "
            "never a wider umbrella something else could also make true"),
    "or": ("Name what happened under a CLOSED set of kinds whose members are "
           "exactly its parts, each part a separate event (\"In 1890 the "
           "Merrow ferry broke one of the river act's two passenger rules: "
           "its licensed number or its daylight hours\", over an overloaded "
           "crossing and a crossing after dark) — never a wider umbrella "
           "(\"at least one of some wider sort\") something else could also "
           "make true, and never the parts' own particulars strung together"),
}


#: a part's side of `_DEF_FORM`: concrete at its own level, adding no
#: condition the whole does not need (gen-437 officers: "and went to Leith
#: as a dock gateman" left the whole holding with no part holding)
_PART_FORM = {
    "and": ("stated concretely at its own level, adding no further condition "
            "the whole does not need"),
    "or": ("the whole's fact under its own one kind, stated concretely at its "
           "own level, adding no further condition (no added event, place or "
           "sequel)"),
}


def _def_anchor(d: RepairView, nid):
    """The planned-material anchor for a DEFINITION repair: unlike `terr`,
    it releases what the claim asserts and keeps only its subject. Stage 1's
    plan writes the definitions this gate finds (every planned definition
    the judge has read so far was broken: gen-145 AND n1 unresolved in 7 of
    8 runs, gen-437 OR n17 in both), so anchoring the rewrite to that
    material pins it to the misfit (2026-11-04)."""
    m = (d.planned or {}).get(nid)
    return (f" This claim's planned material ({m!r}) is where the definition "
            f"went wrong, so it does not bind what you assert: keep its "
            f"subject — its people, institution, place and period — and move "
            f"what it says as far as fitting the definition needs."
            if m else "")


def _whole_line(d: RepairView, t, op, m):
    """The repair line for a definitional whole whose parts do not fit it:
    restate it so the parts settle it (s145, four runs: rewriting only the
    part written last never moved a whole written as a comparison split
    across its parts), in one of the forms that settle without reading as
    the parts' rewording (`_DEF_FORM`). It no longer holds the whole or its
    parts to their planned material (`_def_anchor`): until 2026-11-04 it
    did, to stop whole and parts chasing each other's latest wording (s145
    opus-29-oct), but that boxed both sides into the plan's misfit (gen-437
    n17, both runs). The whole still goes first, and its parts are told to
    fit its new wording."""
    parts = sorted(d.parts_of.get(t, ()))
    each = ("each one a condition it cannot hold without" if op == "and"
            else "each one enough on its own to make it hold")
    return (f"- your proposition for {t} is the definitional claim over "
            f"{', '.join(parts)} ({op.upper()}), and its parts do not fit it: "
            f"{_MISFIT.get(m['kind'], m['kind'])} ({m.get('note', '')}). Restate "
            f"it as one fact its parts settle fully, {each}, and that asserts "
            f"nothing they leave open. {_DEF_FORM.get(op, _DEF_FORM['and'])}. "
            f"When it compares "
            f"two quantities, ask whether the other side of the comparison "
            f"could be revealed false: if so, fix it in your own wording "
            f"(\"Bob broke the 30 mph limit on Mill Road\") — never leave it "
            f"to a part. Its parts are rewritten "
            f"after it, against your new wording.{_def_anchor(d, t)}")


def _part_after_whole_line(d: RepairView, nn, t, op, m):
    """The repair line for a part rewritten in the same group edit as its
    whole. The whole is rewritten FIRST (`Decoration._repair_round` orders a
    whole before its parts), so the line never quotes the whole's judged
    wording — that text is gone by the time the part is written (s145
    opus-29-oct: 6 of 15 claim repairs quoted a whole rewritten moments
    earlier, and each part rewrote itself against it, off its planned
    material) — and the part changes only where its planned material
    cannot fit the new whole."""
    cond = "necessary" if op == "and" else "sufficient"
    settle = (" that, with its fellow parts, settles it fully"
              if m["part"] == "*" else "")
    gap = (_MISFIT.get(m["kind"], m["kind"]) if m["part"] != "*" else
           "with every part holding, the whole could still fail" if op == "and"
           else "with every part failing, the whole could still hold")
    return (f"- your proposition for {nn} is a part of the definitional claim "
            f"{t}, and they did not fit: {gap} (judged against {t}'s old "
            f"wording: {m.get('note', '')}). {t} is rewritten just before you "
            f"to settle this: fit your part to its NEW wording in THE CASE SO "
            f"FAR, never to the wording judged — a genuine {cond} condition "
            f"of it{settle}, a different fact, neither presupposing nor "
            f"contradicting it — {_PART_FORM.get(op, _PART_FORM['and'])}. If "
            f"your text already fits it, keep it; change it only where it "
            f"does not.{_def_anchor(d, nn)}")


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
            if with_whole:
                out.append((("prop", nn), f"definition:*:{m['kind']}",
                            _part_after_whole_line(d, nn, t, op, m)))
                continue
            gap = ("with every part holding, the whole could still fail"
                   if op == "and" else
                   "with every part failing, the whole could still hold")
            out.append((("prop", nn), f"definition:*:{m['kind']}",
                        f"- your proposition for {nn} is a part of the "
                        f"definitional claim {t} ({d.glossary.get(t, '')!r}), "
                        f"and {gap} ({m.get('note', '')}). Joined by "
                        f"{op.upper()}, the parts must settle the whole fully: "
                        f"rewrite this part so that, with its fellow parts, it "
                        f"leaves nothing the whole asserts open — "
                        f"{_PART_FORM.get(op, _PART_FORM['and'])}."
                        f"{_def_anchor(d, nn)}"))
            continue
        nn, o, _rel = d.nrole(p, t)
        if with_whole:
            # the whole is already rewritten above: the part follows it
            if p in d.claims:
                out.append((("prop", p), f"definition:{p}:{m['kind']}",
                            _part_after_whole_line(d, p, t, op, m)))
            continue
        if nn not in d.claims:
            continue
        role = (f"the definitional claim {t}" if o == t
                else f"its part {p}")
        out.append((("prop", nn), f"definition:{p}:{m['kind']}",
                    f"- your proposition for {nn} and {role} "
                    f"({d.glossary.get(o, '')!r}) do not fit the definition: "
                    f"{_MISFIT.get(m['kind'], m['kind'])} ({m.get('note', '')}); "
                    f"rewrite it so that the part is a genuine "
                    f"{'necessary' if op == 'and' else 'sufficient'} "
                    f"condition of the whole — two different facts, neither "
                    f"presupposing nor contradicting the other.{KEEP}"
                    f"{_def_anchor(d, nn)}"))
    return out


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
            f"- your proposition for {late} and the other part {keep} "
            f"of the definition {t} ({d.glossary.get(keep, '')!r}) are "
            f"not separate facts: they share {o.get('carrier')!r} "
            f"({o.get('note', '')}){designed}. The parts of a "
            f"definition hold or fail independently; change only that "
            f"shared thing — keep your claim's other facts, actors and "
            f"records, and keep it a genuine "
            f"{'necessary' if f.get('operator', 'and') == 'and' else 'sufficient'} "
            f"condition of the whole.{d.terr(late)}")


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


def isolation_item(d: RepairView, f, x, nn):
    a, held = f["node"], list(f.get("held") or ())
    partner = x["other"] if nn == a else a
    if x.get("excludes"):
        return (("prop", nn), f"exclusion:{partner}",
                f"- your proposition for {nn} and the one for {partner} "
                f"({d.glossary.get(partner, '')!r}) cannot both hold: "
                f"{x.get('inference', '')} — carried by {x.get('carrier', '')!r}. "
                f"The case lets both hold together; change only the words that "
                f"rule the other out, so the two can both be true.{KEEP}{d.terr(nn)}")
    known = (f"with whether {', '.join(held)} "
             f"{'holds' if len(held) == 1 else 'hold'} already known "
             f"(either way), " if held else "even with nothing else known, ")
    return (("prop", nn), f"isolation:{partner}",
            f"- {known}your proposition for {nn} still tells a "
            f"reader something about {partner} "
            f"({d.glossary.get(partner, '')!r}): {x.get('inference', '')} "
            f"— carried by {x.get('carrier', '')!r}. The case links "
            f"the two only through the claims around them; change only "
            f"the words that carry it, so your claim says nothing about "
            f"{partner} beyond that.{KEEP}{d.terr(nn)}")


def run_isolation(d: RepairView, cl, gl, only, prime):
    """The isolation gate's run over the claims' fixed contexts."""
    return qc_checks.run_isolation_check(cl, d.graph, gl, d.workers, only=only, prime=prime,
                                        contexts=d.iso_ctx, hints=iso_hints(d))


def iso_fp(d: RepairView, k, gl):
    """The isolation fingerprint: EVERY claim — the judge's prompt lists
    the whole case, its descendants included ("assume nothing about
    these"), so a rewrite anywhere can change its verdict (user,
    2026-11-05; it was the claim, its ancestors and its linked partners) —
    and the register's hints handed to its judgment."""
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
