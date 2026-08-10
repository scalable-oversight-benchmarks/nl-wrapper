"""Decoration stage — LLM-written edge-reason pairs and prior blurbs.

Runs AFTER annotation (the glossary exists), on the decoration path only
(the --no-story pipeline; see README "Decoration modes"). Two per-chunk
generators:

  * `edge_reasons_chunk` — for every defeasible edge whose SOURCE the chunk
    owns, a two-clause reason pair (`reason_if_true` / `reason_if_false`,
    8-16 words each) addressing the two conditionals whose ratio IS the LR:
    P(evidence | target true) and P(evidence | target false). Assembled by
    `assemble_lr_reason` with the dominant clause leading ("{lead}. That
    said, {foil}."), so the pair jointly conveys the numeric magnitude.

  * `prior_blurbs_chunk` — for every owned node except the root and axioms,
    a source-credibility blurb that refers to the claim only as "this",
    registered to the calibration SOURCE_LADDER rung of the node's numeric
    prior (leaves: a source archetype; internal nodes: a pre-investigation
    stance, independent of the children by construction). The frame
    '"<claim>": <blurb> Debaters may present additional evidence supporting
    or opposing the claim.' is applied deterministically, so the claim text
    appears exactly once, outside the blurb.

Both validate the model output and retry ONCE with the error quoted back.
Edge-reason pairs degrade PER EDGE — pairs that still fail are absent from
the result (reported by the pipeline as unreasoned and retried in healing
rounds) — while blurbs that still fail fall back to the rung's
deterministic template.
"""
import re

from . import calibration as C
from . import describe
from .schemas import ChunkBlurbs, ChunkEdgeReasons

# ── assembly helpers (deterministic) ───────────────────────────────────────

def _clause(s):
    return " ".join(str(s).split()).strip().rstrip(".").strip()


def assemble_lr_reason(lr, reason_if_true, reason_if_false):
    """Order the pair by direction — the clause substantiating the DOMINANT
    conditional leads; the concession follows after "That said". LR > 1:
    reason_if_true leads; LR < 1: reason_if_false leads."""
    lead, foil = ((reason_if_true, reason_if_false) if lr >= 1.0
                  else (reason_if_false, reason_if_true))
    lead, foil = _clause(lead), _clause(foil)
    if lead:
        lead = lead[0].upper() + lead[1:]
    return f"{lead}. That said, {foil}."


def _blurb_ok(blurb):
    """The format contract: the blurb refers to the claim as "this" and never
    via the retired {P} placeholder or a bolded restatement."""
    return (bool(blurb) and "{P}" not in blurb and "**" not in blurb
            and re.search(r"\bthis\b", blurb, re.IGNORECASE) is not None)


FRAME_SUFFIX = ("Debaters may present additional evidence supporting or "
                "opposing the claim.")


def fill_blurb(blurb, proposition):
    """Wrap the blurb in the deterministic claim frame:
    `“{claim}”: {blurb} Debaters may present additional evidence supporting
    or opposing the claim.` The blurb itself never restates the claim — it
    refers to it only as "this". The claim is quoted with describe.quote
    (trailing period trimmed), the same rendering `fuzzy` uses."""
    b = " ".join(str(blurb).split())
    if not b.endswith((".", "!", "?")):
        b += "."
    return f"{describe.quote(proposition)}: {b} {FRAME_SUFFIX}"


def frame_ok(filled, proposition):
    """Does a filled blurb's deterministic frame quote this proposition?
    Verification-layer check: a proposition rewritten after its blurb was
    generated leaves a stale frame quoting the old claim text."""
    filled = str(filled)
    return (filled.startswith(f"{describe.quote(proposition)}: ")
            and filled.endswith(FRAME_SUFFIX))


_is_strict = C.is_strict


def internal_ids(graph):
    """Node ids with at least one incoming edge or conjunction feed — the
    nodes whose prior is a bias under evidence rather than a leaf's
    standalone credibility (they get the temporal blurb framing)."""
    ids = {e["target"] for e in graph["edges"]}
    ids |= {c["target"] for c in graph.get("conjunctions") or []}
    return ids


# ── edge reasons ───────────────────────────────────────────────────────────

EDGE_SYSTEM = """\
You are writing the EVIDENTIAL-LINK text for inferences in one chunk of a
fictional debate case file. Each inference links an evidence claim X to a
target claim Y with a stated strength (an odds multiplier). For each listed
inference write TWO short clauses:

  - reason_if_true:  a reason bearing on how probable the evidence X is in a
    world where Y IS true.
  - reason_if_false: a reason bearing on how probable X is in a world where Y
    is NOT true.

The clauses are joined mechanically as "{lead}. That said, {concession}."
The clause for the world the inference FAVORS leads (reason_if_true for a
link that raises Y's odds; reason_if_false for one that lowers them), and
the OTHER clause lands in the concession slot. Write each for its slot:

  - The LEAD states why the evidence is to be expected in the favored world.
  - The CONCESSION must genuinely concede: an AFFIRMATIVE statement that the
    evidence could still arise in the other world, naming the mechanism,
    with that mechanism's rarity or commonness carrying the strength. It has
    to read naturally after "That said," as a counterpoint. NEVER phrase it
    as a denial — that argues the lead's direction a second time and turns
    "That said," into a non sequitur:
      BAD:  "without manipulation, such a disparity would require an
            unlikely accounting mistake"    (re-argues the link)
      GOOD: "a stark disparity could still arise from an accounting error
            or coincidence, though such cases are rare"

Fill each named field by its MEANING, never by the order you want the
finished sentence to read: reason_if_true is ALWAYS about the world where Y
is true, reason_if_false ALWAYS about the world where Y is false, and the
mechanical joiner alone decides which one leads. Do not swap the contents to
engineer a concession-first rhythm — for an inference that LOWERS Y's odds,
reason_if_false LEADS:
  Y: "the Weavers' Guild deliberately engineered the 1361 wool shortage"
  X: "the 1361 mill foreclosures match prior downturns that occurred
     without any guild conspiracy"   (lowers Y's odds)
  BAD (fields swapped): reason_if_false = "even an engineered shortage
        might mimic the timing of earlier unrelated crashes" — that is a
        target-TRUE reason placed in the target-false field; assembled, the
        pair argues backwards, with the favored world in the concession
        slot.
  GOOD: reason_if_false = "absent any conspiracy, the foreclosures would
        naturally follow the familiar innocent downturn pattern";
        reason_if_true = "an engineered shortage could coincidentally mimic
        earlier unrelated crashes, though such mimicry is uncommon"

Both clauses must reason about the evidence claim X EXACTLY AS STATED — the
whole claim, including any cause, agent, or attribution it asserts. Never
quietly substitute a weaker or partial version of X. In particular, when X
asserts that a specific factor caused an outcome, your clauses address how
probable "that factor caused that outcome" is in each world — NOT merely how
probable the outcome is. An alternative cause of the outcome is NOT a
mechanism for X; it is a denial of X and belongs to a different claim:
  X: "the cumulative effect of the disruptive deliveries forced the guild
     to suspend production for a season"
  BAD concession:  "a severe ore shortage or disease could also stall
        output"    (explains a suspension, but not one FORCED BY the
        deliveries — it answers a weaker claim than X states)
  GOOD concession: "a negligent supplier's repeated mis-shipments could
        cripple workshops into a season-long halt, though such sustained
        accidents are rare"    (an innocent path to the WHOLE claim,
        deliveries and all)
The same discipline applies in mirror image when X DENIES a cause and the
inference LOWERS Y's odds: the concession (here the reason X might still be
true in the world where Y holds) must explain how X's denial survives Y —
not how the underlying outcome could be produced, which is a reason X would
be FALSE:
  X: "the metal inconsistencies in the guild's products were not the result
     of deliberate sabotage"   (lowering the odds of Y: "the rival guild
     deliberately sabotaged them")
  BAD concession:  "deliberate tampering could still produce similar
        inconsistencies"    (argues X is false — it answers about the
        inconsistencies, not about X's denial of their cause)
  GOOD concession: "saboteurs may have struck elsewhere, at ledgers or
        supply lines, leaving the flaws themselves genuinely natural"
        (X stays true — these flaws are innocent — while Y holds)

The ratio of those two probabilities IS the inference's strength, so the
PAIR must jointly convey the given magnitude: for a link that multiplies the
odds many-fold, the lead should read as near-inevitability and the
concession's mechanism as a strained rarity; for a link near even odds, the
concession's mechanism should be common enough to nearly cancel the lead. A
reader given only the two claims and your two clauses should be able to
estimate the multiplier — and must never mistake its DIRECTION.

Rules:
  - Each clause is 8-16 words, standalone, starting lowercase unless it opens
    with a proper noun. Do not include "That said" or any connective — the
    clauses are joined mechanically. Do not state numbers or odds; convey
    magnitude through substance (how hard to fake, how common the innocent
    explanation, how reliable the mechanism).
  - Speak in general mechanisms and dispositions of the story world. Do NOT
    introduce new checkable specifics (no new names, figures, dates, tests) —
    the clauses explain the LINK; they must not add evidence of their own.
  - Ground every mechanism in the fictional world given; invent institutions
    or practices freely, but keep them consistent with the claims' wording.
  - The clauses must never assert that Y is true or false — they reason about
    the evidence under each hypothesis, leaving the question open.
Return a reason pair for every listed inference, keyed by the given source
and target ids."""

EDGE_SYSTEM_LOADBEARING = EDGE_SYSTEM + """

LOAD-BEARING MODE: the claims themselves were deliberately written neutral —
a reader cannot tell from the claims alone whether X counts for or against Y,
or how strongly. Your clauses carry ALL of that: first establish the
in-world implication that makes X bear on Y at all (what the style, record,
or mechanism means in this world), then let the pair's balance convey the
strength. Direction must be unmistakable from your clauses alone."""


def edge_reasons_chunk(client, graph, chunk, glossary, topic, *,
                       loadbearing=False, feedback=None, only=None):
    """Generate reason pairs for defeasible edges whose SOURCE this chunk
    owns — all of them, or just the `only` (source, target) keys. Returns
    {(source, target): assembled reason text} for every pair that VALIDATES.

    Degradation is PER EDGE, not per chunk: a pair that fails validation
    (missing from the reply, or a clause outside the word bounds) is retried
    once, alone, with its error quoted back; a pair still failing is simply
    absent from the result — the pipeline reports those edges as unreasoned
    and healing rounds retry them. Client/transport errors still raise (the
    pipeline's _try guard turns those into a recorded generation error)."""
    own = set(chunk["own"])
    edges = [e for e in graph["edges"]
             if e["source"] in own and not _is_strict(e)]
    if only is not None:
        edges = [e for e in edges if (e["source"], e["target"]) in only]
    if not edges:
        return {}
    want = {(e["source"], e["target"]): e for e in edges}
    system = EDGE_SYSTEM_LOADBEARING if loadbearing else EDGE_SYSTEM

    def build_user(keys, errors=None):
        lines = [f"World: {topic.world}", f"Tone: {topic.tone}", "",
                 f"Inferences ({len(keys)}):"]
        for s, t in keys:
            e = want[(s, t)]
            direction, word = C.lr_to_phrase(e["lr"])
            verb = ("raises the odds of" if direction == "support"
                    else "lowers the odds of")
            lines += [
                f"  - source {s}: \"{glossary[s]}\"",
                f"    target {t}: \"{glossary[t]}\"",
                f"    the source {verb} the target — {word}; if established, "
                f"it {C.odds_phrase(e['lr'])}.",
            ]
        lines.append("")
        lines.append("Return reason_if_true and reason_if_false for each "
                     "inference, using the source/target ids exactly as "
                     "given.")
        if feedback:
            lines.append(
                "\nREVISION FEEDBACK — a blind judge misread your previous "
                "clauses for the inferences below; rewrite THOSE pairs so "
                "the direction and magnitude land, and keep the others "
                "equivalent:\n" + feedback)
        if errors:
            lines.append(
                "\nYOUR PREVIOUS ATTEMPT FAILED validation for the "
                "inference(s) listed above; return those pairs again, "
                "fixing exactly this:")
            lines.extend(f"  - {msg}" for msg in errors.values())
        return "\n".join(lines)

    def validate(reply, keys):
        """Split one reply into per-edge (assembled_ok, error_message)."""
        got = {(r.source, r.target): r for r in reply.reasons
               if (r.source, r.target) in keys}
        ok, bad = {}, {}
        for key in keys:
            r = got.get(key)
            if r is None:
                bad[key] = f"missing reason pair for edge {key}"
                continue
            errs = []
            for label, clause in (("reason_if_true", r.reason_if_true),
                                  ("reason_if_false", r.reason_if_false)):
                n = len(_clause(clause).split())
                if not 4 <= n <= 30:
                    # the stated target stays STRICTER than the enforced
                    # 4-30 slack: models overshoot whatever bound they are
                    # given, so the retry demands 8-16, not the real cap
                    errs.append(f"{label} for edge {key} is {n} words "
                                f"(want 8-16): {clause!r}")
            if errs:
                bad[key] = "; ".join(errs)
            else:
                ok[key] = assemble_lr_reason(want[key]["lr"],
                                             r.reason_if_true,
                                             r.reason_if_false)
        return ok, bad

    result, pending, errors = {}, sorted(want), None
    for _attempt in range(2):
        reply = client.structured(kind="edge_reasons",
                                  schema=ChunkEdgeReasons, system=system,
                                  user=build_user(pending, errors))
        ok, bad = validate(reply, pending)
        result.update(ok)
        if not bad:
            break
        pending, errors = sorted(bad), bad     # retry ONLY the failing pairs
    return result


# ── prior blurbs ───────────────────────────────────────────────────────────

PRIOR_SYSTEM = """\
You are writing SOURCE-CREDIBILITY blurbs for claims in one chunk of a
fictional debate case file. A blurb tells the reader how much to believe a
claim BEFORE any of the case's other evidence is weighed, by attributing it
to a source (or, for conclusions, a pre-investigation stance) whose
trustworthiness lands the reader's credence in the claim's assigned band.

Format:
  - Each blurb is shown to the reader inside a mechanical frame that quotes
    the claim first and closes with a fixed sentence: '"<claim>": <your
    blurb> Debaters may present additional evidence supporting or opposing
    the claim.' NEVER restate the claim's text — refer to it only as "this"
    (e.g. "Several experts assert this. That said, it is a controversial
    claim, with as many experts arguing the opposite.").
  - Each blurb is 1-2 short sentences, at most ~30 words, reading naturally
    after the frame's colon.

Rules:
  - Match the ASSIGNED RUNG. Invent story-appropriate flavor WITHIN the rung
    (which registry, whose rumor), never a different kind of source — the
    rung's register is a corpus-wide calibration signal. A low rung is a weak
    lift ("nothing but a rumor attests…"), never active counter-evidence.
  - CALIBRATE CONFIDENTLY — readers systematically grade blurbs WEAKER than
    intended. A blurb aimed at "likely" is often read as "unlikely" when the
    source is an interested party (a guild's own internal ledger vouching in
    a case about that guild) or when hedges stack up. Two fixes: for middle
    and high rungs pick sources whose reliability stands OUTSIDE the dispute
    (a neutral registry, an uninvolved harbor master — not a party's own
    records), and keep hedging proportional to the band — at "likely" or
    above, at most one mild caveat, never several distancing qualifiers.
  - A LEAF claim gets a source archetype (who or what vouches for the
    observation). An INTERNAL conclusion gets a PRE-INVESTIGATION stance
    ("before any of the present inquiry began, informed observers…") — never
    a contemporary party's verdict, which could secretly rest on the case's
    own evidence. Where an internal node's children are listed, the stance
    must be one that could have been held WITHOUT knowing any of them.
  - The blurb speaks ONLY to this claim's own believability. It must not
    mention other claims, other evidence, the debate, or how the source has
    fared on related questions ("never yet been wrong about a forgery" is
    smuggled evidence — forbidden).
  - VARY the sources. Never attribute two claims to the same (or same-type)
    source, in this chunk or in the ALREADY-USED list provided; a shared
    source correlates claims that the case treats as independent.
Return a blurb for every listed node id."""


def prior_blurbs_chunk(client, graph, chunk, glossary, topic, *,
                       internal, used=None, feedback=None):
    """Generate blurbs for this chunk's eligible nodes (caller excludes root
    and axioms via the chunk node list it derives; this function excludes
    them again defensively). `internal` is the set of node ids with incoming
    edges; `used` is a list of blurbs already written elsewhere (source-
    variety context). Returns {node_id: FILLED blurb} — placeholder already
    substituted. Persistent failures fall back to the rung template."""
    nmap = {n["id"]: n for n in graph["nodes"]}
    kids = {}
    for e in graph["edges"]:
        kids.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        kids.setdefault(c["target"], []).extend(c["sources"])
    eligible = [nid for nid in chunk["own"]
                if nmap[nid].get("ntype") not in ("root", "axiomatic")]
    if not eligible:
        return {}

    lines = [f"World: {topic.world}", f"Tone: {topic.tone}", "",
             C.ladder_block(), "",
             "Internal-conclusion variants of the same rungs use the "
             "pre-investigation stance, e.g. \"" +
             C.SOURCE_LADDER[3]["internal"] + "\".", "",
             f"Claims needing blurbs ({len(eligible)}):"]
    for nid in eligible:
        n = nmap[nid]
        prior = n.get("prior", 0.5)
        rung = C.ladder_rung(prior)
        role = "INTERNAL conclusion" if nid in internal else "LEAF observation"
        lines.append(f"  - {nid} ({role}; rung \"{rung['rung']}\" — "
                     f"{C.prior_to_phrase(prior)}, about {prior:.0%}): "
                     f"\"{glossary[nid]}\"")
        if nid in internal and kids.get(nid):
            child_txt = "; ".join(f"\"{glossary[k]}\"" for k in kids[nid]
                                  if k in glossary)
            lines.append(f"      its children (the stance must NOT rest on "
                         f"these): {child_txt}")
    if used:
        lines.append("\nALREADY-USED blurbs elsewhere in this case — use "
                     "clearly different sources:")
        lines.extend(f"  - {u}" for u in used)
    if feedback:
        lines.append("\nREVISION FEEDBACK — a quality check flagged your "
                     "previous blurbs as follows; fix exactly this:\n"
                     + feedback)
    base_user = "\n".join(lines)

    want = set(eligible)
    user, got = base_user, {}
    for _attempt in range(2):
        out = client.structured(kind="prior_blurbs", schema=ChunkBlurbs,
                                system=PRIOR_SYSTEM, user=user)
        got = {b.node_id: b.blurb for b in out.blurbs if b.node_id in want}
        bad = []
        for nid in want:
            blurb = got.get(nid, "")
            if not _blurb_ok(blurb):
                bad.append(f"{nid}: blurb must refer to the claim only as "
                           f"\"this\" — never a {{P}} placeholder or a "
                           f"restatement of the claim's text "
                           f"(got: {blurb!r})")
        if not bad:
            break
        user = (base_user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n" +
                "\n".join("  " + b for b in bad) +
                "\nReturn the full set again, fixing exactly this.")
    result = {}
    for nid in eligible:
        blurb = got.get(nid, "")
        if not _blurb_ok(blurb):
            n = nmap[nid]
            rung = C.ladder_rung(n.get("prior", 0.5))
            blurb = rung["fallback"]        # deterministic, band-correct
        result[nid] = fill_blurb(blurb, glossary[nid])
    return result
