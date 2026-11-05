"""Stage 2's repair routes for the generated texts: link accounts, starting
credences, reports, gate texts and part texts. A text route never rewrites
a claim."""

from .. import calibration as C
from .common import EV_SUFFIX
from .view import RepairView


def route_stale_frame(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "stale_frame",
             f"- the blurb frame for {nid} quotes outdated claim text; write "
             f"a fresh blurb for the current claim")]


def route_blurb_echo(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "echo",
             f"- your blurb for {nid} only states its band ({f['text']!r}); "
             f"give the reason, from how such things usually go in a world "
             f"like this one, that this claim starts where it does, and carry "
             f"the band word inside that sentence")]


def route_blurb_variety(d: RepairView, f):
    """A collision pair repairs the entry whose CLAIM is the less bound of
    the two (the other keeps its text). An observation (key
    "<node>/evidence") routes to the evidence family, a blurb to the
    blurb family."""
    later = min(f["nodes"], key=lambda n: (
        d.repair_cost(d.vbase(n)),
        -d.claim_rank(d.vbase(n)), n))
    other = next(x for x in f["nodes"] if x != later)
    nid = d.vbase(later)
    if nid not in d.claims:
        return []
    if later.endswith(EV_SUFFIX):
        return [(("evidence", nid), f"variety:{other}",
                 f"- your observation for {nid} shares the instrument or "
                 f"wording {f['phrase']!r} with another entry ({other}) — "
                 f"use a clearly DIFFERENT instrument and source, with a "
                 f"keeper and place of its own (never an office, register or "
                 f"district another claim names)")]
    return [(("blurb", nid), f"variety:{other}",
             f"- your blurb for {nid} shares the wording "
             f"{f['phrase']!r} with the blurb for {other} — write a "
             f"clearly DIFFERENT framing and colour; a blurb names no "
             f"source, record, or witness at all")]


def route_edge(d: RepairView, f):
    """Every edge-gate finding is the RELATION's: "direction" /
    "magnitude" / "mismatch" (the relation answers a weakened version of
    the cause) / "inference" (the clauses argue from the cause to the
    outcome instead of describing production) / "relies_on" (the
    mechanism runs through a fact another claim states; it also rides on
    the other kinds) -> regenerate it with the miss quoted. The claims are
    never rewritten here: a restatement is the restatement check's question,
    a near-certain pairing its near-entailment question."""
    key = (f["source"], f["target"])
    relies = [(("reason", key), f"relies_on:{c}",
               f"- edge {key[0]} -> {key[1]}: your clauses' mechanism relies "
               f"on what claim {c} states ({d.glossary.get(c, '')!r}"
               + (f"; your words: {f['relied_words']!r}"
                  if f.get("relied_words") else "")
               + f") — that claim is not part of this link, and the case "
                 f"weighs it on its own; describe how the cause acts on the "
                 f"outcome through a process of its own, neither assuming "
                 f"{c} holds nor that it fails; {d.must_read(d.emap[key])}")
              for c in f.get("relies_on") or []]
    if f.get("kind") == "relies_on":
        return relies
    if f.get("kind") == "inference":
        text = f.get("reason_text") or d.relations.get(key, "")
        return [*relies, (("reason", key), "inference",
                 f"- edge {key[0]} -> {key[1]}: a blind judge read your "
                 f"clauses ({text!r}) as an INFERENCE from the cause to the "
                 f"outcome, or the cause as evidence of it — {_PRODUCTION}; "
                 f"{d.must_read(d.emap[key])}")]
    return [*relies, (("reason", key), f.get("kind", "edge"),
             f"- edge {f['source']} -> {f['target']}: {f['note']}; "
             f"{d.must_read(d.emap[key])}")]


# the repair instruction shared by both relation-level direction failures
def route_mechanism(d: RepairView, f):
    """A link account about a fact NEAR one of its claims, or with no way
    the cause brings the outcome about (the mechanism check) -> regenerate
    it with the judge's reading quoted. The claims are never rewritten
    here: an account that needs a fact no claim states is left, if the
    regeneration cannot do without it, to the whole-graph review."""
    key = (f["source"], f["target"])
    if key not in d.emap:
        return []
    bits = []
    if f.get("nearby"):
        bits.append("they work on a fact NEAR one of the claims instead of "
                    f"the claim as stated ({f.get('nearby_why', '')})")
    if f.get("missing"):
        bits.append("they give no way the cause as stated brings the outcome "
                    f"about ({f.get('missing_why', '')})")
    if f.get("setting"):
        bits.append("one of them relies on something the case's setting says "
                    f"is not so ({f.get('setting_why', '')}); both happen inside "
                    f"the setting")
    return [(("reason", key), f"mechanism:{f.get('kind', 'mechanism')}",
             f"- edge {key[0]} -> {key[1]}: a blind judge read your clauses "
             f"as follows — {'; and '.join(bits)}. Rewrite them about the two "
             f"claims exactly as stated — the cause's own object, party and "
             f"step, and every part of the outcome — through a process the "
             f"case states or a reader can take for granted; "
             f"{d.must_read(d.emap[key])}")]


_PRODUCTION = ("rewrite both clauses as PRODUCTION: how the cause, holding "
               "or not, brings the outcome about or holds it off through a "
               "process in the world — never what its truth would let a "
               "reader conclude about the outcome")


def route_inference_language(d: RepairView, f):
    """The zero-call screen's hit: the relation's clauses use inference
    wording -> regenerate that relation with the phrases quoted."""
    key = (f["source"], f["target"])
    if key not in d.emap or d.narr.get(key) not in d.claims:
        return []
    said = ", ".join(repr(p) for p in f["phrases"])
    return [(("reason", key), "inference_language",
             f"- edge {key[0]} -> {key[1]}: your clauses use inference "
             f"language ({said}) — they argue FROM the cause TO the outcome; "
             f"{_PRODUCTION}, and use none of those words; "
             f"{d.must_read(d.emap[key])}")]


def route_band_words(d: RepairView, f):
    """The zero-call screen's hit: a generated text uses a reserved word of
    another band -> regenerate it with the words and its own band named
    (band words only, never numbers)."""
    words = ", ".join(repr(w) for c in f["clauses"] for w in c["words"])
    rule = (f"uses {words}, reserved strength word(s) of ANOTHER band; a "
            f"text may use its own band's words or none, never another "
            f"band's — convey the size through substance and register")
    item = f.get("item")
    if item == "relation":
        key = (f["source"], f["target"])
        if key not in d.emap or d.narr.get(key) not in d.claims:
            return []
        return [(("reason", key), "band_words",
                 f"- edge {key[0]} -> {key[1]}: your clauses ({f['note']}) "
                 f"{rule}; {d.must_read(d.emap[key])}")]
    if item == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.claims:
            return []
        g = d.gate_keys[key]
        return [(("gate_text", key), "band_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: your "
                 f"clauses ({f['note']}) {rule}; while the gate holds the "
                 f"cause {C.factor_phrase(g['up'], g['down'], 'the outcome')}")]
    if item == "evidence":
        if f["node"] not in d.claims:
            return []
        return [(("evidence", f["node"]), "band_words",
                 f"- your effect sentence for {f['node']} ({f['note']}) {rule}")]
    if item == "blurb":
        if f["node"] not in d.claims:
            return []
        return [(("blurb", f["node"]), "band_words",
                 f"- your blurb for {f['node']} ({f['note']}) uses {words}, "
                 f"likelihood word(s) reserved for ANOTHER credence band; use "
                 f"the claim's own band word or none, never another band's")]
    return []


def route_necessity_words(d: RepairView, f):
    """Near-certainty wording under a faint-to-moderate factor: regenerate
    the text with the words quoted (`qc.text_screens.NECESSITY_BLOCKING`)."""
    words = ", ".join(repr(w) for c in f["clauses"] for w in c["words"])
    rule = (f"uses {words}, wording that claims near-certainty, under a "
            f"weak link; say how much the odds move without claiming the "
            f"outcome is required, ruled out or the only possibility")
    if f.get("item") == "relation":
        key = (f["source"], f["target"])
        if key not in d.emap or d.narr.get(key) not in d.claims:
            return []
        return [(("reason", key), "necessity_words",
                 f"- edge {key[0]} -> {key[1]}: your clauses ({f['note']}) "
                 f"{rule}; {d.must_read(d.emap[key])}")]
    if f.get("item") == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.claims:
            return []
        return [(("gate_text", key), "necessity_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
                 f"your clauses ({f['note']}) {rule}")]
    if f.get("item") == "evidence" and f["node"] in d.claims:
        return [(("evidence", f["node"]), "necessity_words",
                 f"- your effect sentence for {f['node']} ({f['note']}) {rule}")]
    return []


def route_credence(d: RepairView, f):
    """A blurb whose stance a blind judge read in the wrong credence band:
    regenerate it with the miss named — band words only, never numbers."""
    nid = f["node"]
    if nid not in d.claims:
        return []
    words = f" ({f['grounds_words']!r})" if f.get("grounds_words") else ""
    out = [(("blurb", nid), f"grounds:{c}",
            f"- your blurb for {nid} rests on what claim {c} states "
            f"({d.glossary.get(c, '')!r}){words}: a starting credence comes from "
            f"how often claims like this hold in a world like this one, never "
            f"from another claim's content") for c in f.get("leans_on") or []]
    if f.get("invented"):
        out.append((("blurb", nid), "grounds:invented",
                    f"- your blurb for {nid} introduces a fact of this case "
                    f"that no claim states{words}: give the reason from how "
                    f"such things usually go in a world like this one"))
    if f.get("kind") == "grounds":
        return out
    got = C.credence_to_phrase(f.get("graded_credence", 0.5))
    want = C.credence_to_phrase(f.get("gold_credence", 0.5))
    return out + [(("blurb", nid), "credence",
                   f"- your blurb for {nid} reads as {got!r}, but the claim's "
                   f"starting credence is {want!r}: state that stance plainly, "
                   f"carrying the band word {want!r} (or a close equivalent)")]


def route_evidence(d: RepairView, f):
    if f["node"] not in d.claims:
        return []
    return [(("evidence", f["node"]), "evidence_gate",
             f"- {f['node']}: {f['note']}")]


def route_observation(d: RepairView, f):
    """Every verdict of the observation check regenerates the evidence text:
    "bears_beyond" (kind "observation_beyond:<claim>": screening off),
    "restates_claim" (kind "observation_restates", with the re-asserting
    words quoted), "denies_claim" (kind "observation_denies", with the
    denying words quoted), presupposition and a shared source."""
    nid = f["node"]
    if nid not in d.claims:
        return []
    out = []
    if f.get("restates_claim"):
        said = f.get("restated") or f.get("observation", "")
        out.append((("evidence", nid), "observation_restates",
                    f"- your observation for {nid} merely RE-ASSERTS its own "
                    f"claim ({said!r} — {f['note']}); the claim is the state "
                    f"of the world, the observation is an instrument's "
                    f"reading: name a procedure, record or measurement and "
                    f"what it registered — something that would come out "
                    f"this way if the claim held and differently if not — "
                    f"never the claim's condition, quantity or conclusion "
                    f"again, nor the record the claim itself describes"))
    if f.get("denies_claim"):
        said = f.get("denied") or f.get("observation", "")
        out.append((("evidence", nid), "observation_denies",
                    f"- your observation for {nid} DENIES its own claim "
                    f"({said!r} — {f['note']}); the observation is an "
                    f"instrument's reading, never a verdict on the claim "
                    f"either way: name a procedure, record or measurement "
                    f"and what it registered, whose bearing on the claim "
                    f"the effect sentence states"))
    if f.get("direction_mismatch"):
        why = f" ({f['points_why']})" if f.get("points_why") else ""
        out.append((("evidence", nid), "observation_direction",
                    f"- your observation for {nid}, read as stated, makes its "
                    f"claim {f.get('points')}{why}, but the report's number makes "
                    f"it {f.get('number_points')}: write a reading whose fact, as "
                    f"any reader would take it, points the way the effect sentence "
                    f"says"))
    if f.get("bears_beyond"):
        other = f.get("beyond_claim", "")
        why = f" ({f['beyond_why']})" if f.get("beyond_why") else ""
        out.append((("evidence", nid), f"observation_beyond:{other}",
                    f"- your observation for {nid} would still bear on claim "
                    f"{other} ({d.glossary.get(other, '')!r}) even with {nid} "
                    f"settled, true or false{why}; a report speaks to the rest "
                    f"of the case only through its own claim: read on {nid} "
                    f"through a record that, once {nid} is settled either way, "
                    f"says nothing more about {other} or about the question in "
                    f"dispute"))
    if f.get("presupposes_other"):
        other = f.get("other_claim", "")
        out.append((("evidence", nid), f"observation_presupposes:{other}",
                    f"- your observation for {nid} presupposes or contradicts "
                    f"claim {other} ({d.glossary.get(other, '')!r} — "
                    f"{f['note']}); it must read on this claim through its "
                    f"own record and stay true whether that claim is true or "
                    f"false — take nothing it introduces for granted and say "
                    f"nothing it rules out"))
    if f.get("shared_source"):
        out += shared_source_items(d, nid, f.get("source_of", ""), f["note"])
    return out


def shared_source_items(d: RepairView, a, b, note):
    """One source behind the reports of two claims: regenerate the report
    of the less-bound claim (`d.repair_pick`), naming the other report."""
    if not b:
        return []
    pick = d.repair_pick([a, b])
    other = b if pick == a else a
    if pick not in d.claims:
        return []
    src = (d.evidence_texts.get(other) or {}).get("source", "")
    return [(("evidence", pick), f"shared_source:{other}",
             f"- your observation for {pick} draws on the same source as the "
             f"report on {other}"
             + (f" ({src!r})" if src else "")
             + f" — {note}; one source never reports on two claims: use a "
               f"different record, witness or office of this claim's own, "
               f"under its own name")]


def route_observation_overlap(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("evidence", nid), "observation_overlap",
             f"- your observation for {nid} repeats its own claim's wording "
             f"({', '.join(repr(w) for w in f['shared'])}) and names no "
             f"instrument of its own — it reads as the claim again behind an "
             f"instrument wrapper; name a separate procedure, record or "
             f"measurement and what IT registered, identifying the claim's "
             f"subject without re-asserting its content")]


def route_dangling_observation(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("evidence", nid), f"dangling_observation:{f['phrase']}",
             f"- your observation for {nid} contains {f['phrase']!r} — a "
             f"reference neither it nor its claim resolves (a report is read "
             f"beside its own claim only); name the period, record or thing "
             f"itself inside the observation instead of pointing at it")]


def route_gate_text(d: RepairView, f):
    key = (f["gate"], f["source"], f["target"])
    if key not in d.gate_keys or f["gate"] not in d.claims:
        return []
    g = d.gate_keys[key]
    return [(("gate_text", key), f.get("kind", "gate_text"),
             f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
             f"{f['note']}; while the gate holds the cause "
             f"{C.factor_phrase(g['up'], g['down'], 'the outcome')}")]


# A constituent item is ("constituent", whole id): the repair regenerates
# every part text of that whole in one call. The violation kind carries the
# part, so a repair that clears one part's leak but opens another's counts
# as a traded violation in the ratchet.
_ATOMIC = ("parts are revealed one at a time, so write it about this part "
           "and the whole only — never mention, count or allude to any "
           "other part")


def route_constituent_screen(d: RepairView, f):
    t = f["whole"]
    if t not in d.claims:
        return []
    if f.get("kind") == "constituent_identity":
        return [(("constituent", t), f"constituent_identity:{f['part']}",
                 f"- your text for part {f['part']} of the whole {t} "
                 f"({f['text']!r}) uses {f['phrase']!r}: it says the part IS "
                 f"the whole, or is a clue to it; say what the part is a "
                 f"CONDITION for (\"could not have happened unless …\", \"on "
                 f"its own guarantees …\")")]
    return [(("constituent", t), f"constituent_leak:{f['part']}",
             f"- your text for part {f['part']} of the whole {t} "
             f"({f['text']!r}) uses {f['phrase']!r}, which points at the "
             f"whole's other parts; {_ATOMIC}")]


def route_link_consistency(d: RepairView, f):
    """Two link accounts of one outcome that assume opposite things about
    one unstated fact: rewrite both, each told the other's assumption. The
    kind names the partner, so trading one conflict for another is a trade."""
    t, out = f["target"], []
    for c in f.get("conflicts") or []:
        a, b = c["pair"]
        for s, o in ((a, b), (b, a)):
            item = conflict_item(d, t, c, s, o)
            if item is not None:
                out.append(item)
    return out


def conflict_item(d: RepairView, t, c, s, o):
    key = (s, t)
    if key not in d.emap or d.narr.get(key) not in d.claims:
        return None
    return (("reason", key), f"conflict:{o}",
            f"- edge {s} -> {t}: your clauses and those of {o} -> "
            f"{t} assume opposite things about {c['fact']!r}; no "
            f"claim states it, so describe how {s} acts on {t} "
            f"without assuming it either way; "
            f"{d.must_read(d.emap[key])}")


def route_constituent(d: RepairView, f):
    t = f["whole"]
    if t not in d.claims:
        return []
    return [(("constituent", t), f"structure_leak:{p['part']}",
             f"- your text for part {p['part']} of the whole {t} "
             f"({p['text']!r}) reveals something about the whole's other "
             f"parts" + (f" ({p['words']!r})" if p.get("words") else "")
             + (f": {p['note']}" if p.get("note") else "") + f"; {_ATOMIC}")
            for p in f.get("parts") or []]


def route_entity_sources(d: RepairView, f):
    """One source behind the reports of several claims: every report but
    the most-bound one is regenerated, each told which report keeps the
    source."""
    nodes = [n for n in f["nodes"] if n in d.evidence_texts]
    if len(nodes) < 2:
        return []
    keep = max(nodes, key=lambda n: (d.repair_cost(n), d.claim_rank(n), n))
    out = []
    for n in nodes:
        if n == keep or n not in d.claims:
            continue
        out += [(("evidence", n), f"shared_source:{keep}",
                 f"- your observation for {n} draws on {f['entity']!r}, the "
                 f"same source as the report on {keep}; one source never "
                 f"reports on two claims: use a different record, witness "
                 f"or office of this claim's own, under its own name")]
    return out
