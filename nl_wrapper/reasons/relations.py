"""The relation writer: the rules every writer shares (reserved words, plain
language, one world, necessity), the factors-semantics relation contract,
and the generation of each claim's link accounts (`claim_relations`)."""

from .. import calibration as C
from ..stage1 import structure
from .assembly import assemble_factor_relation, normalize_clause

# The load-bearing note appended to the step-3 relation prompt
# (EDGE_FACTORS_SYSTEM): propositions are neutral, so the clauses carry
# direction and strength.
_LOADBEARING_SUFFIX = """

STRENGTH-NEUTRAL CLAIMS: the claims themselves were deliberately written
neutral — a reader cannot tell from the claims alone whether X promotes or
inhibits Y, or how strongly. Your clauses carry ALL of that: first establish the
in-world causal pathway that makes X act on Y at all (what the condition,
act, or arrangement does in this world), then let each clause land its
own factor's strength. Direction must be unmistakable from your clauses
alone."""


_COMBINED_LOADBEARING_NOTE = """
  - THE RELATIONS CARRY THE WEIGHT: propositions are strength-neutral —
    a reader shown only the claims cannot tell whether, in which
    direction, or how strongly the cause acts on the outcome — so your
    clauses carry ALL direction and strength: first establish the
    in-world causal pathway that makes X act on Y at all,
    then let each clause land its own factor's magnitude. (In the WORKED
    SPLIT above, a strength-neutral X would name an insurance arrangement
    whose significance is not common knowledge — only your clauses
    establish what it does to the outcome in this world.)"""


LIKELIHOOD_WORDS = " < ".join(f'"{c}"' for _, _, c, _, _ in C.CREDENCE_BINS[1:-1])


#: the reserved-word rule: a text may use its own band's words or none,
#: never another band's — checked after generation by qc.band_word_screen
#: # D-80
RESERVED_FACTOR_RULE = """\
  - RESERVED STRENGTH WORDS. Every word below belongs to ONE band. A
    clause may use its OWN band's words, or none; it NEVER uses a word of
    another band (a moderate clause never says "substantially", a weak
    one never "slightly"). Beyond the band word, convey size through
    substance and register:
""" + "\n".join("  " + ln for ln in C.reserved_words_table("factor").splitlines())


#: plain language for every text writer; the topic's tone line is shown to
#: stage-1 planning only # D-80
PLAIN_LANGUAGE_RULE = """\
  - PLAIN LANGUAGE. Write plain, factual, everyday English, like a careful
    clerk's case notes: say what happened, or how one thing affects
    another, in ordinary words. No figurative or poetic language, no
    archaic or literary phrasing, no inverted word order, no flourishes
    ("the river keeps its secrets", "the town's talk hardens into one
    story")."""


#: the case's world and its one period, for every text writer # D-80
ONE_WORLD_RULE = """\
  - ONE WORLD, ONE ERA. Stay inside the case's world and its main topic,
    in the one period the World line and the case's claims set: no object,
    technique, institution or practice from another era (no sonar in a
    world of sail, no telegraph in a world of phones), and nothing from a
    different kind of case."""


#: necessity wording under a weak link (r3 review; screened by
#: qc.necessity_screen)
NECESSITY_RULE = ("Under a faint, weak or moderate factor, never use words "
                  "that claim\n    near-certainty — \"requires\", \"only\", "
                  "\"no ground\", \"cannot\", \"must\",\n    \"always\", "
                  "\"never\", \"nothing to gain\", \"no reason to\": a "
                  "modest link moves the odds, it does not\n"
                  "    make the outcome required, ruled out or the only "
                  "possibility.")


RESERVED_CREDENCE_RULE = """\
  - RESERVED LIKELIHOOD WORDS. Every phrase below belongs to ONE band. A
    blurb may use its claim's OWN band's phrases, or none; it NEVER uses a
    phrase of another band (an unlikely claim's blurb never says "very
    unlikely" or "probable"):
""" + "\n".join("  " + ln for ln in C.reserved_words_table("credence").splitlines())


COMBINED_FACTOR_BLOCK = """

Rules for relations:
  - CAUSE AND OUTCOME. Arrows run in the CAUSAL direction. Every edge in
    the case carries a RELATION — its causal-link text — from its CAUSE
    node X (the parent) to its OUTCOME node Y (the child): X is a
    condition, act, or event that acts on Y. The case is annotated
    outward from the hypothesis, so when a node's turn comes the other
    end of each of its listed edges is already written: ABOVE the
    hypothesis you write the cause X and, in the same call, each edge's
    relation toward its already-FIXED outcome Y; BELOW the hypothesis you
    write the outcome Y and the relation from each already-FIXED cause X.
    Either way the relation reads from the cause to the outcome.
  - CAUSAL DIRECTION. X must sit UPSTREAM of Y in the story world — a
    condition, decision, act, or event that brings Y about or holds it
    off — never a sign, symptom, trace, measurement, or record OF Y.
    Test every X: could X have obtained before Y did, and would X still
    be a fact of the world if Y had not come about? The clauses describe
    PRODUCTION — how X makes Y come about or holds it off — never an
    INFERENCE from X to Y ("X suggests / implies / means Y", "Y must
    then be …") and never X as evidence or a sign of Y. Below the
    hypothesis too, they say what the fixed cause DOES to bring the
    outcome about, not what its truth would let a reader conclude.
  - TWO CLAUSES, ONE PER TRUTH STATE OF THE CAUSE. A relation is two short
    clauses, each for ONE way the cause can turn out:
      * if_true: what X turning out TRUE does to the odds of Y — how much
        they rise (a promoting cause) or fall (an inhibiting one), and by
        what mechanism; it completes "Should the cause hold, …".
      * if_false: what X turning out FALSE does to the odds of Y — they
        move the OTHER way, by the stated amount; it completes "Should it
        not, …".
    The clauses are joined mechanically as "Should the cause hold,
    {if_true}. Should it not, {if_false}." Both halves must be present
    and must each commit to a direction and a size: a reader is told
    BOTH what confirming the cause does and what ruling it out does, and
    the two sizes need not be mirror images (an edge can lift the odds a
    little when confirmed and drop them a lot when ruled out).
  - EACH CLAUSE CARRIES ITS OWN FACTOR. Every edge states two factors —
    an UP factor for the true clause and a DOWN factor for the false
    clause, each with a strength word. Land each clause in ITS band by
    how strongly it moves the odds: a faint factor reads as a nudge
    ("tilts the odds a little toward"), an overwhelming one as near
    settling the matter. Convey size through substance and register —
    the band's own word may appear, digits and ratios may not. Never
    state, hint at, or explain why the two sizes differ: the two
    factors are given, not derived.
  - DIVISION OF LABOR. Specifics live in the PROPOSITION; mechanisms live
    in the RELATION. A proposition states one checkable claim of the
    story world and STOPS; a clause explains what that fact does to the
    outcome, in general dispositions of the world, never with a fresh
    name, figure, date, or test.
  - WORKED SPLIT. FIXED outcome Y: "The fire that destroyed Harrow Mill
    was started deliberately." Cause X: "Owner Halvard insured Harrow Mill
    for triple its market value." (UP dramatic, DOWN moderate)
      GOOD if_true: "a payout of triple the mill's worth makes burning it
          pay, lifting arson's odds dramatically"
      GOOD if_false: "without an inflated policy burning the mill brings
          no gain, lowering arson's odds moderately"
      BAD if_true: "the fire inquiry found Halvard had bought paraffin"
          (a fresh specific — a proposition's job)
      BAD if_true: "such a policy suggests Halvard planned the fire"
          (an inference from X, not what X does to bring Y about)
      BAD if_false: "it is unclear what follows" (no direction, no size)
  - X EXACTLY AS STATED. Both clauses must engage the cause X as a whole
    — the entire claim, including any agent, act, or attribution it
    asserts or denies; never a weaker or partial version.
  - FORM. Each clause is 8-30 words, standalone, starting lowercase
    unless it opens with a proper noun; no connectives and no frame
    words (the frames are added mechanically); no digits.
  - NO NEW FACTS. Speak in general mechanisms and dispositions of the
    story world; add no checkable specifics; do not restate or lean on
    any proposition in the case other than this edge's own two.
  - SAME SCOPE. Cause and outcome act at the same scope: one mill's broken
    sluice acts on that mill, not on the whole valley's water rates.
  - VARY THE SHAPE. Do not end every clause the same way ("…, mildly
    raising those odds"): carry the size in the verb, the mechanism or the
    clause's opening as often as at its end.
  - TWO CLAIMS ARE ENOUGH. The mechanism must work with these two claims
    alone — never one that operates only if some other fact of the case
    holds (a granary rat plague "because the miller was away" works only
    if someone else left the stores open).
  - NEVER SETTLE THE OUTCOME. The clauses say how the odds MOVE; they
    never assert that the outcome came about or did not.
  - NEAR-CERTAINTY WORDS. """ + NECESSITY_RULE + """
  - WRITTEN TOGETHER. Choose the world fact and the two clauses jointly,
    so the proposition and its edges' relations are coherent.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_FACTOR_RULE


def combined_edge_block():
    """The edge-text instruction block appended to the ANNOTATE system
    prompt in combined node+edge mode. The mode note differs: loadbearing
    puts ALL direction/strength in the clauses; default reminds that the
    proposition and the clauses carry the same strength story twice and
    must agree. Under the FACTORS semantics the block is the two-clause
    truth-state contract (COMBINED_FACTOR_BLOCK)."""
    return COMBINED_FACTOR_BLOCK + _COMBINED_LOADBEARING_NOTE


def edge_id(edge):
    return edge.get("id") or f"{edge['source']}->{edge['target']}"


def edge_case_line(edge, text=None):
    """One ledger line for an ALREADY-WRITTEN edge in the combined call's
    case-so-far block: edge id, endpoints (cause -> outcome), the edge
    two odds factors spelled out as band words (`edge_number_phrase`),
    and the written relation text."""
    eid = edge_id(edge)
    head = f"  - edge {eid} [{edge['source']} -> {edge['target']}]: "
    line = head + edge_number_phrase(edge)
    return line + (f". Relation: {text}" if text else "")


def edge_number_phrase(edge):
    """The spelled-out reading of an edge's two q-corrected odds factors
    (`up` / `down` on the edge record) against its target, band words
    only."""
    return C.factor_phrase(edge["up"], edge["down"], edge["target"])


def conditional_line(edge, credence):
    """The edge's implied conditionals in likelihood words (`credence`:
    the outcome's starting credence), or "" when it is unknown."""
    if credence is None:
        return ""
    return C.conditional_phrase(credence, edge["up"], edge["down"])


def combined_edge_ask_lines(edge, writing_nid, credence=None):
    """The per-edge lines of the combined call's YOUR EDGES block. The
    node being written (`writing_nid`) is one endpoint; the other is
    already written and FIXED (its text is in the case ledger above).
    `credence` (the outcome's starting credence) adds the link's implied
    conditionals in likelihood words."""
    s, t = edge["source"], edge["target"]
    if writing_nid == s:
        src_note = "the claim you are writing in this call"
        tgt_note = "already written and FIXED — see the case above"
    else:
        src_note = "already written and FIXED — see the case above"
        tgt_note = "the claim you are writing in this call"
    return [
        f"  - edge {edge_id(edge)} [{s} -> {t}]:",
        f"      cause {s} ({src_note})",
        f"      outcome {t} ({tgt_note})",
        f"      {edge_number_phrase(edge)}.",
        *([f"      So, {cond}: choose the two claims so that this is "
           f"natural."] if (cond := conditional_line(edge, credence)) else []),
    ]


EDGE_FACTORS_SYSTEM = """\
You are writing the RELATION text for the causal links one claim of a
fictional debate case file takes part in. Arrows run from CAUSE to EFFECT: each link
puts a claim X forward as a causal factor acting on an outcome claim Y.
Each link states TWO odds factors — UP: what X turning out TRUE does to
the odds of Y; DOWN: what X turning out FALSE does to them. For each
listed link write TWO short clauses, one per truth state of the cause:

  - if_true: what X turning out TRUE does to the odds of Y — how much they
    rise (promoting cause) or fall (inhibiting cause), and through what
    mechanism; completes "Should the cause hold, …".
  - if_false: what X turning out FALSE does to the odds of Y — they move
    the OTHER way, by the stated size; completes "Should it not, …".

Land each clause in ITS OWN band by how strongly it moves the odds (a
faint factor is a nudge; an overwhelming one all but settles the matter):
convey size through substance and register — the band's own word may
appear, digits and ratios may not. Never explain or hint at why the two
sizes differ. Both clauses must commit to a direction and a size.

Rules:
  - Each clause is 8-30 words, standalone, starting lowercase unless it
    opens with a proper noun; no connectives, no frame words (added
    mechanically), no digits.
  - Engage the cause X EXACTLY AS STATED — the whole claim, with any agent,
    act, or attribution it asserts.
  - Describe PRODUCTION: how X brings Y about or holds it off, through
    what process in the world — never an INFERENCE from X to Y ("X
    suggests / implies / means Y", "Y must then be …") and never X as
    evidence or a sign of Y.
  - Speak in general mechanisms and dispositions of the story world; add
    no new checkable specifics; lean on no proposition but this edge's two.
    The mechanism must work with these two claims alone — never one that
    operates only if some other fact of the case holds.
  - Cause and outcome act at the same scope (one mill's broken sluice acts
    on that mill, not on the whole valley's water rates).
  - Do not end every clause the same way ("…, mildly raising those odds"):
    carry the size in the verb, the mechanism or the clause's opening as
    often as at its end.
  - """ + NECESSITY_RULE + """
  - Never assert that the outcome came about or did not — say how its
    odds MOVE.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_FACTOR_RULE + """
Return a relation for every listed link, keyed by the given source and
target ids."""


def claim_relations(client, graph, nid, glossary, topic, *,
                    feedback=None, only=None, case_block=None):
    """Generate relations for the causal edges claim `nid` NARRATES
    (structure.narrators: the source on the cause side, the target on the
    effect side) — all of them, or just the `only` (source, target) keys.
    Returns {(source, target): assembled relation text} for every pair
    that VALIDATES.

    Degradation is PER EDGE: a pair that fails validation
    (missing from the reply, or a clause outside the word bounds) is retried
    once, alone, with its error quoted back; a pair still failing is simply
    absent from the result — the pipeline reports those edges as unreasoned
    and the text phase's repair rounds retry them. Client/transport errors still raise (the
    pipeline's _try guard turns those into a recorded generation error).

    NO DIRECTION SPLIT: promoting and inhibiting edges go in one call
    under EDGE_FACTORS_SYSTEM (schema `EdgeFactorList`); every pair is
    assembled into the two-clause frame by `assemble_factor_relation`."""
    narr = structure.narrators(graph)
    edges = [e for e in graph["edges"]
             if narr[(e["source"], e["target"])] == nid]
    if only is not None:
        edges = [e for e in edges if (e["source"], e["target"]) in only]
    if not edges:
        return {}
    system = EDGE_FACTORS_SYSTEM + _LOADBEARING_SUFFIX
    credence = {n["id"]: n.get("credence") for n in graph["nodes"]}
    return _generate_factor_pairs(client, edges, glossary, topic, system,
                                  feedback, case_block, credence=credence)


def clause_errors(key, pairs):
    """Word-bound errors for (label, clause) pairs of one edge."""
    errs = []
    for label, clause in pairs:
        n = len(normalize_clause(clause).split())
        if not 4 <= n <= 40:
            # the stated target stays STRICTER than the enforced 4-40 slack
            errs.append(f"{label} for edge {key} is {n} words "
                        f"(want 8-30): {clause!r}")
    return errs


def _generate_factor_pairs(client, edges, glossary, topic, system, feedback,
                           case_block=None, credence=None):
    """The factors-semantics analogue of `_generate_pairs`: one call for
    every listed edge (no direction split — each edge's two clauses carry
    their own direction), per-edge validate, one retry of the failures."""
    from ..schemas import EdgeFactorList
    want = {(e["source"], e["target"]): e for e in edges}

    def build_user(keys, errors=None):
        lines = [f"World: {topic.world}", ""]
        if case_block:
            lines += [case_block, ""]
        lines.append(f"Causal links ({len(keys)}):")
        for s, t in keys:
            e = want[(s, t)]
            lines += [
                f"  - source {s} (the cause): \"{glossary[s]}\"",
                f"    target {t} (the outcome): \"{glossary[t]}\"",
                f"    the cause {C.factor_phrase(e['up'], e['down'], 'the outcome')}.",
                *([f"    So, {cond}."]
                  if (cond := conditional_line(e, (credence or {}).get(t))) else []),
            ]
        lines.append("")
        lines.append("Return if_true and if_false for each link, using the "
                     "source/target ids exactly as given.")
        if feedback:
            lines.append(
                "\nREVISION FEEDBACK — a blind judge misread your previous "
                "clauses for the links below; rewrite THOSE pairs so both "
                "factors land, and keep the others equivalent:\n" + feedback)
        if errors:
            lines.append(
                "\nYOUR PREVIOUS ATTEMPT FAILED validation for the "
                "link(s) listed above; return those pairs again, "
                "fixing exactly this:")
            lines.extend(f"  - {msg}" for msg in errors.values())
        return "\n".join(lines)

    def validate(reply, keys):
        got = {(r.source, r.target): r for r in reply.reasons
               if (r.source, r.target) in keys}
        ok, bad = {}, {}
        for key in keys:
            r = got.get(key)
            if r is None:
                bad[key] = f"missing relation for edge {key}"
                continue
            errs = clause_errors(key, (("if_true", r.if_true),
                                        ("if_false", r.if_false)))
            if errs:
                bad[key] = "; ".join(errs)
            else:
                ok[key] = assemble_factor_relation(r.if_true, r.if_false)
        return ok, bad

    result, pending, errors = {}, sorted(want), None
    for _attempt in range(2):
        reply = client.structured(kind="edge_reasons", schema=EdgeFactorList,
                                  system=system, user=build_user(pending, errors))
        ok, bad = validate(reply, pending)
        result.update(ok)
        if not bad:
            break
        pending, errors = sorted(bad), bad
    return result
