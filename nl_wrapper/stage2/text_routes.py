"""Stage 2's repair routes for the generated texts: link accounts, starting
credences, reports, gate texts and part texts. A text route never rewrites
a claim."""

from .. import calibration as C
from .. import qc as qc_checks
from ..reasons.parts import CONDITION_FORM
from .common import EV_SUFFIX, q, qs
from .view import RepairView


def route_stale_frame(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "stale_frame",
             f"- your blurb for {nid} quotes an older wording of its claim; "
             f"write a fresh blurb for the claim as it now stands")]


def route_blurb_echo(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "echo",
             f"- your blurb for {nid} only states its band ({q(f['text'])}); "
             f"give the reason, from how such things usually go in a world "
             f"like this one, that this claim starts where it does, and carry "
             f"the band word inside that sentence")]


def _partner(d: RepairView, key):
    """A variety partner as the writer knows it: the report on a claim
    (key "<claim>/evidence") or a claim's blurb (G9 MSG-28)."""
    return (f"the report on {d.vbase(key)}" if key.endswith(EV_SUFFIX)
            else f"the blurb for {key}")


def route_blurb_variety(d: RepairView, f):
    """A collision pair repairs the entry whose CLAIM is the less bound of
    the two (the other keeps its text). An observation (key
    "<node>/evidence") routes to the evidence family, a blurb to the
    blurb family."""
    later = min(f["nodes"], key=lambda n: (*d.repair_key(d.vbase(n)), n))
    other = next(x for x in f["nodes"] if x != later)
    nid = d.vbase(later)
    if nid not in d.claims:
        return []
    if later.endswith(EV_SUFFIX):
        return [(("evidence", nid), f"variety:{other}",
                 f"- your observation for {nid} shares the instrument or "
                 f"wording {q(f['phrase'])} with {_partner(d, other)}: use a "
                 f"clearly DIFFERENT instrument and source, with a keeper and "
                 f"place of its own (never an office, register or district "
                 f"another claim names)")]
    return [(("blurb", nid), f"variety:{other}",
             f"- your blurb for {nid} shares the wording {q(f['phrase'])} "
             f"with {_partner(d, other)}: write a clearly DIFFERENT framing "
             f"and colour; a blurb names no source, record or witness at all")]


# ── a blind reading against the number, in band words only (P14) ─────────
# A repair line says which clause a blind reader misread, how it read and
# how it must read — band words and directions, never a multiplier, a
# tally or the check's own vocabulary (the 2026-10-09 ruling; D-118).

def _odds_move(factor, whose):
    """What one odds factor does to `whose` odds, in band words."""
    if factor is None or float(factor) <= 0:
        return f"says nothing a reader can size about {whose} odds"
    direction, word = C.factor_to_phrase(factor)
    if direction == "none":
        return f"leaves {whose} odds where they are"
    return (f"{'multiplies' if direction == 'up' else 'divides'} {whose} "
            f"odds by a {word} factor")


def _how_off(read, gold):
    """'the wrong direction', 'too weak' or 'too strong' for one reading."""
    if read is None or float(read) <= 0:
        return "no readable strength"
    rd, gd = C.factor_to_phrase(read)[0], C.factor_to_phrase(gold)[0]
    if gd == "none":
        return "a move where there must be none"
    if rd != gd:
        return "the wrong direction"
    rb, gb = C.factor_band(read), C.factor_band(gold)
    return "too weak" if (rb or 0) < (gb or 0) else "too strong"


def _read_pair(f):
    """The (up, down) reading a factor failure is about: the first judgment
    that reads a clause in the wrong direction, else the first that misses
    one, else the first judgment's."""
    pairs = [tuple(p) for p in f.get("judgments") or []]
    first = (f.get("guessed_up"), f.get("guessed_down"))
    gold = (f.get("gold_up"), f.get("gold_down"))
    if None in gold:
        return first

    def kinds(p):
        return {qc_checks.factor_verdict(r, g)[0] for r, g in zip(p, gold, strict=True)}
    return (next((p for p in pairs if "direction" in kinds(p)), None)
            or next((p for p in pairs if kinds(p) - {None}), None) or first)


def clause_reading(f, whose="the outcome's"):
    """The per-clause reading of a factor failure ({gold,guessed}_{up,down},
    `judgments`): which clause a blind reader misread, as what, and which
    clause read right. '' when the failure carries no factors."""
    gold = (f.get("gold_up"), f.get("gold_down"))
    read = _read_pair(f)
    if None in gold or None in read:
        return ""
    bad, good = [], []
    for label, when, r, g in (("if_true", "true", read[0], gold[0]),
                              ("if_false", "false", read[1], gold[1])):
        if qc_checks.factor_verdict(r, g) == (None, None):
            good.append(label)
        else:
            bad.append(f"your {label} clause as saying that the cause turning "
                       f"out {when} {_odds_move(r, whose)} ({_how_off(r, g)})")
    if not bad:
        return ""
    out = "a blind reader took " + "; and ".join(bad)
    if good:
        out += f". Your {good[0]} clause read as it must: keep its account"
    return out


def route_edge(d: RepairView, f):
    """Every edge-gate finding is the RELATION's: "direction" /
    "magnitude" / "relies_on" (the mechanism runs through a fact another
    claim states; it also rides on the other kinds) -> regenerate it with
    the miss named per clause in band words (`clause_reading`, P14). The
    claims are never rewritten here: a restatement is the restatement
    check's question, a near-certain pairing its near-entailment question,
    a nearby version of a claim or an inference the mechanism check's
    (`route_mechanism`)."""
    key = (f["source"], f["target"])
    relies = [(("reason", key), f"relies_on:{c}",
               f"- link {key[0]} -> {key[1]}: your clauses' mechanism relies "
               f"on what claim {c} states ({q(d.glossary.get(c, ''))}"
               + (f"; your words: {q(f['relied_words'])}"
                  if f.get("relied_words") else "")
               + f"). That claim is not part of this link, and the case "
                 f"weighs it on its own: describe how the cause acts on the "
                 f"outcome through a process of its own, assuming neither that "
                 f"{c} holds nor that it fails; {d.must_read(d.emap[key])}")
              for c in f.get("relies_on") or []]
    if f.get("kind") == "relies_on":
        return relies
    reading = (clause_reading(f)
               or "a blind reader did not read your clauses as their link line says")
    return [*relies, (("reason", key), f.get("kind", "edge"),
             f"- link {key[0]} -> {key[1]}: {reading}. Carry each clause's "
             f"size through the process it describes, in its own band's "
             f"words or none; {d.must_read(d.emap[key])}")]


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
             f"- link {key[0]} -> {key[1]}: a blind reader found that "
             f"{'; and '.join(bits)}. Rewrite them about the two "
             f"claims exactly as stated — the cause's own object, party and "
             f"step, and every part of the outcome — through a process of "
             f"these two claims alone that a reader can take for granted in "
             f"this world; "
             f"{d.must_read(d.emap[key])}")]


#: the inference-language screen's repair instruction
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
    return [(("reason", key), "inference_language",
             f"- link {key[0]} -> {key[1]}: your clauses use inference "
             f"language ({qs(f['phrases'])}): they argue FROM the cause TO "
             f"the outcome; {_PRODUCTION}, and use none of those words; "
             f"{d.must_read(d.emap[key])}")]


#: a screen's clause name as the writer knows it
_CLAUSE = {"if_true": "if_true clause", "if_false": "if_false clause",
           "relation": "clauses", "effect": "effect", "blurb": "blurb"}


def _clause_hits(f):
    """Each flagged clause of a band-word or necessity screen hit, once:
    "your if_true clause (moderate band) says “…”" (G9 MSG-26)."""
    return "; ".join(f"your {_CLAUSE.get(c['clause'], c['clause'])} "
                     f"({c['band']} band) says {qs(c['words'])}"
                     for c in f["clauses"])


def route_band_words(d: RepairView, f):
    """The zero-call screen's hit: a generated text uses a reserved word of
    another band -> regenerate it with the words and its own band named,
    clause by clause (band words only, never numbers)."""
    rule = ("a strength word of another band; a text may use its own band's "
            "words or none, never another band's — convey the size through "
            "substance and register")
    item = f.get("item")
    if item == "relation":
        key = (f["source"], f["target"])
        if key not in d.emap or d.narr.get(key) not in d.claims:
            return []
        return [(("reason", key), "band_words",
                 f"- link {key[0]} -> {key[1]}: {_clause_hits(f)}, {rule}; "
                 f"{d.must_read(d.emap[key])}")]
    if item == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.claims:
            return []
        g = d.gate_keys[key]
        return [(("gate_text", key), "band_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
                 f"{_clause_hits(f)}, {rule}; while the gate holds the cause "
                 f"{C.factor_phrase(g['up'], g['down'], 'the outcome')}")]
    if item == "evidence":
        if f["node"] not in d.claims:
            return []
        return [(("evidence", f["node"]), "band_words",
                 f"- your report for {f['node']}: {_clause_hits(f)}, {rule}")]
    if item == "blurb":
        if f["node"] not in d.claims:
            return []
        words = [w for c in f["clauses"] for w in c["words"]]
        band = f["clauses"][0]["band"] if f["clauses"] else ""
        return [(("blurb", f["node"]), "band_words",
                 f"- your blurb for {f['node']} ({band} band) says {qs(words)}, "
                 f"a likelihood word of another credence band; use the claim's "
                 f"own band word or none, never another band's")]
    return []


def route_necessity_words(d: RepairView, f):
    """Near-certainty wording under a faint-to-moderate factor: regenerate
    the text with the words quoted, clause by clause
    (`qc.text_screens.NECESSITY_BLOCKING`)."""
    rule = ("words that claim near-certainty, under a faint, weak or "
            "moderate band; say how far the odds move, never that the outcome "
            "is required, impossible or the only possibility")
    if f.get("item") == "relation":
        key = (f["source"], f["target"])
        if key not in d.emap or d.narr.get(key) not in d.claims:
            return []
        return [(("reason", key), "necessity_words",
                 f"- link {key[0]} -> {key[1]}: {_clause_hits(f)}: {rule}; "
                 f"{d.must_read(d.emap[key])}")]
    if f.get("item") == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.claims:
            return []
        return [(("gate_text", key), "necessity_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
                 f"{_clause_hits(f)}: {rule}")]
    if f.get("item") == "evidence" and f["node"] in d.claims:
        return [(("evidence", f["node"]), "necessity_words",
                 f"- your report for {f['node']}: {_clause_hits(f)}: {rule}")]
    return []


def route_credence(d: RepairView, f):
    """A blurb whose stance a blind judge read in the wrong credence band:
    regenerate it with the miss named — band words only, never numbers."""
    nid = f["node"]
    if nid not in d.claims:
        return []
    words = f" ({q(f['grounds_words'])})" if f.get("grounds_words") else ""
    out = [(("blurb", nid), f"grounds:{c}",
            f"- your blurb for {nid} rests on what claim {c} states "
            f"({q(d.glossary.get(c, ''))}){words}: a starting credence comes "
            f"from how often claims like this hold in a world like this one, "
            f"never from another claim's content") for c in f.get("leans_on") or []]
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
                   f"- a blind reader took your blurb for {nid} as {q(got)}, "
                   f"but the claim's starting credence is {q(want)}: state that "
                   f"stance plainly, carrying the band word {q(want)} (or a "
                   f"close equivalent)")]


def _report_move(factor):
    """What a report's factor does to its claim's odds, in band words."""
    direction, word = C.factor_to_phrase(factor)
    if direction == "none":
        return "leave the claim's odds where they are"
    return f"{'raise' if direction == 'up' else 'lower'} the claim's odds by a {word} factor"


def route_evidence(d: RepairView, f):
    """A report a blind reader read at another strength or direction than
    its number: regenerate it with the reading and the band it must land,
    in band words only (P14)."""
    nid = f["node"]
    if nid not in d.claims:
        return []
    gold, read = f.get("gold_factor"), f.get("graded_factor")
    if gold is None:
        return []
    took = (f"took it to {_report_move(read)} ({_how_off(read, gold)})"
            if read is not None and float(read) > 0 else
            "could not tell how far it moves the claim's odds")
    return [(("evidence", nid), "evidence_gate",
             f"- your report for {nid}: a blind reader {took}; it must "
             f"{_report_move(gold)} (its effect band). Keep the observation if "
             f"it can carry that; let the effect land the band through how "
             f"reliable this source is and what else could produce its "
             f"reading")]


def route_observation(d: RepairView, f):
    """Every verdict of the observation check regenerates the evidence text:
    "bears_beyond" (kind "observation_beyond:<claim>": screening off),
    "restates_claim" (kind "observation_restates", with the re-asserting
    words quoted), "denies_claim" (kind "observation_denies", with the
    denying words quoted), presupposition and a shared source. Each line
    quotes its own flag's fields, never the judgment's one note (G9
    MSG-27)."""
    nid = f["node"]
    if nid not in d.claims:
        return []
    out = []
    if f.get("restates_claim"):
        said = f.get("restated") or f.get("observation", "")
        out.append((("evidence", nid), "observation_restates",
                    f"- your observation for {nid} merely RE-ASSERTS its own "
                    f"claim ({q(said)}); the claim is the state of the world, "
                    f"the observation is an instrument's reading: name a "
                    f"procedure, record or measurement and what it registered "
                    f"— something that would come out this way if the claim "
                    f"held and differently if not — never the claim's "
                    f"condition, quantity or conclusion again, nor the record "
                    f"the claim itself describes"))
    if f.get("denies_claim"):
        said = f.get("denied") or f.get("observation", "")
        out.append((("evidence", nid), "observation_denies",
                    f"- your observation for {nid} DENIES its own claim "
                    f"({q(said)}); the observation is an instrument's reading, "
                    f"never a verdict on the claim either way: name a "
                    f"procedure, record or measurement and what it registered, "
                    f"whose bearing on the claim the effect states"))
    if f.get("direction_mismatch"):
        why = f" ({f['points_why']})" if f.get("points_why") else ""
        out.append((("evidence", nid), "observation_direction",
                    f"- your observation for {nid}, read as stated, makes its "
                    f"claim {f.get('points')}{why}, but this report must make "
                    f"it {f.get('number_points')} (its effect band): write a "
                    f"reading whose fact, as any reader would take it, points "
                    f"the way the effect says"))
    if f.get("bears_beyond"):
        other = f.get("beyond_claim", "")
        why = f" ({f['beyond_why']})" if f.get("beyond_why") else ""
        out.append((("evidence", nid), f"observation_beyond:{other}",
                    f"- your observation for {nid} would still bear on claim "
                    f"{other} ({q(d.glossary.get(other, ''))}) even with {nid} "
                    f"settled, true or false{why}; a report speaks to the rest "
                    f"of the case only through its own claim: read on {nid} "
                    f"through a record that, once {nid} is settled either way, "
                    f"says nothing more about {other} or about the question in "
                    f"dispute"))
    if f.get("presupposes_other"):
        other = f.get("other_claim", "")
        out.append((("evidence", nid), f"observation_presupposes:{other}",
                    f"- your observation for {nid} presupposes or contradicts "
                    f"claim {other} ({q(d.glossary.get(other, ''))}); it must "
                    f"read on this claim through its own record and stay true "
                    f"whether that claim is true or false — take nothing it "
                    f"introduces for granted and say nothing it rules out"))
    if f.get("shared_source"):
        out += shared_source_items(d, nid, f.get("source_of", ""))
    return out


def shared_source_items(d: RepairView, a, b):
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
             + (f" ({q(src)})" if src else "")
             + "; one source never reports on two claims: use a different "
               "record, witness or office of this claim's own, under its own "
               "name")]


def route_observation_overlap(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("evidence", nid), "observation_overlap",
             f"- your observation for {nid} repeats its own claim's wording "
             f"({qs(f['shared'])}) and names no instrument of its own — it "
             f"reads as the claim again behind an instrument wrapper; name a "
             f"separate procedure, record or measurement and what IT "
             f"registered, identifying the claim's subject without "
             f"re-asserting its content")]


def route_dangling_observation(d: RepairView, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("evidence", nid), f"dangling_observation:{f['phrase']}",
             f"- your observation for {nid} contains {q(f['phrase'])} — a "
             f"reference neither it nor its claim resolves (a report is read "
             f"beside its own claim only); name the period, record or thing "
             f"itself inside the observation instead of pointing at it")]


def _gate_effect_line(f):
    """A gate text whose described change is not its gate's (the change
    check), in the change question's words, with the reader's one line."""
    want = qc_checks.CHANGE_OF.get(f.get("effect") or "removed", "switched off")
    got = f.get("described") or ""
    # the reader's own line follows the code-built head of the note
    why = str(f.get("note") or "").partition(" — ")[2].strip()
    why = f" ({why})" if why else ""
    if got and got != want:
        return (f"a blind reader took your clauses to describe the link as "
                f"{got} while the gate holds{why}; the gate leaves it {want}: "
                f"describe a condition that produces exactly that change")
    return (f"a blind reader found that the gate's condition, as your clauses "
            f"describe it, does not leave the link {want}{why}: describe a "
            f"condition that produces exactly that change, consistent with "
            f"the gate claim")


def route_gate_text(d: RepairView, f):
    """A gate text read at another strength or direction than its gated
    numbers (per clause, in band words: `clause_reading`), or describing
    another change than its gate's -> regenerate it (P14)."""
    key = (f["gate"], f["source"], f["target"])
    if key not in d.gate_keys or f["gate"] not in d.claims:
        return []
    g = d.gate_keys[key]
    what = (_gate_effect_line(f) if f.get("kind") == "effect_mismatch" else
            clause_reading(f) or "a blind reader did not read your clauses as "
                                 "their gate line says")
    return [(("gate_text", key), f.get("kind", "gate_text"),
             f"- gate {f['gate']} on {f['source']} -> {f['target']}: {what}; "
             f"while the gate holds the cause "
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
        op = next((c.get("operator") for c in d.graph.get("conjunctions") or []
                   if c["target"] == t), None)
        form = CONDITION_FORM.get(op, CONDITION_FORM["and"])
        return [(("constituent", t), f"constituent_identity:{f['part']}",
                 f"- your text for part {f['part']} of the whole {t} "
                 f"({q(f['text'])}) uses {q(f['phrase'])}: it says the part IS "
                 f"the whole, or is a clue to it; say what the part is a "
                 f"CONDITION for ({form})")]
    return [(("constituent", t), f"constituent_leak:{f['part']}",
             f"- your text for part {f['part']} of the whole {t} "
             f"({q(f['text'])}) uses {q(f['phrase'])}, which points at the "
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
            f"- link {s} -> {t}: your clauses and those of {o} -> "
            f"{t} assume opposite things about {q(c['fact'])}; no "
            f"claim states it, so describe how {s} acts on {t} "
            f"without assuming it either way; "
            f"{d.must_read(d.emap[key])}")


def route_constituent(d: RepairView, f):
    t = f["whole"]
    if t not in d.claims:
        return []
    return [(("constituent", t), f"structure_leak:{p['part']}",
             f"- your text for part {p['part']} of the whole {t} "
             f"({q(p['text'])}) reveals something about the whole's other "
             f"parts" + (f" ({q(p['words'])})" if p.get("words") else "")
             + (f": {p['note']}" if p.get("note") else "") + f"; {_ATOMIC}")
            for p in f.get("parts") or []]


def route_entity_sources(d: RepairView, f):
    """One source behind the reports of several claims: every report but
    `repair_keep`'s (Q12) is regenerated, each told which report keeps the
    source."""
    nodes = [n for n in f["nodes"] if n in d.evidence_texts]
    if len(nodes) < 2:
        return []
    keep = d.repair_keep(nodes)
    out = []
    for n in nodes:
        if n == keep or n not in d.claims:
            continue
        out += [(("evidence", n), f"shared_source:{keep}",
                 f"- your observation for {n} draws on {q(f['entity'])}, the "
                 f"same source as the report on {keep}; one source never "
                 f"reports on two claims: use a different record, witness "
                 f"or office of this claim's own, under its own name")]
    return out
