"""The relation writer: the rules every writer shares (reserved words, plain
language, one world, necessity), the factors-semantics relation contract,
and the generation of each claim's link accounts (`claim_relations`)."""

import textwrap

from .. import calibration as C
from .. import describe
from ..stage1 import structure
from .assembly import (
    assemble_factor_relation,
    clause_pair_line,
    normalize_clause,
    revision_lines,
    split_factor_relation,
)

LIKELIHOOD_WORDS = " < ".join(f'"{c}"' for _, _, c, _, _ in C.CREDENCE_BINS[1:-1])


#: the reserved-word rule: a text may use its own band's words or none,
#: never another band's — checked after generation by qc.band_word_screen
#: # D-80
RESERVED_FACTOR_RULE = """\
  - RESERVED STRENGTH WORDS. Every word below belongs to ONE band. A
    clause may use its own band's words, or none; it never uses a word of
    another band (a moderate clause never says "substantially", a weak
    one never "slightly"). Beyond the band word, convey size through
    substance and register. The word "factor" in the lines you are given
    is ours: never write it.
""" + "\n".join("  " + ln for ln in C.reserved_words_table("factor").splitlines())


#: plain language for every text writer; the topic's tone line is shown to
#: stage-1 planning only # D-80
PLAIN_LANGUAGE_RULE = """\
  - PLAIN LANGUAGE. Write plain, factual, everyday English, like a careful
    clerk's case notes: say what happened, or what one fact has to do with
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


#: the near-certainty words, as the writers are told them: the words the
#: necessity screen fails under a faint, weak or moderate band
#: (qc.text_screens._NECESSITY_RE; a bare "only" passes it)
NECESSITY_WORDS = ('"requires", "must", "cannot", "can\'t", "necessarily", '
                   '"inevitably", "certain(ly)", "impossible", "always", "never", '
                   '"the only", "only way", "leaves only", "no way / chance / '
                   'ground / reason / need to", "nothing but", "nothing to gain"')


def necessity_rule(text="link", outcome="the outcome"):
    """The near-certainty rule as one writer's bullet (`text`: what moves
    the odds, `outcome`: whose odds) — screened by qc.necessity_screen,
    blocking (D-35)."""
    return textwrap.fill(
        f"  - NEAR-CERTAINTY WORDS. Under a faint, weak or moderate band, "
        f"never use words that claim near-certainty — {NECESSITY_WORDS}: a "
        f"modest {text} moves the odds; it does not make {outcome} required, "
        f"impossible or the only possibility.",
        74, subsequent_indent="    ", break_on_hyphens=False)


#: necessity wording under a faint-to-moderate link (r3 review; screened
#: by qc.necessity_screen)
NECESSITY_RULE = necessity_rule()


RESERVED_CREDENCE_RULE = """\
  - RESERVED LIKELIHOOD WORDS. Every phrase below belongs to ONE band. A
    starting-credence text may use its claim's own band's phrases, or
    none; it never uses a phrase of another band (an unlikely claim's text
    never says "very unlikely" or "probable"):
""" + "\n".join("  " + ln for ln in C.reserved_words_table("credence").splitlines())


# ── the relation rules both relation writers share: the link-text writer
# (EDGE_FACTORS_SYSTEM) and the claim writer's relation block
# (COMBINED_FACTOR_BLOCK, which leaves out SAME SCOPE: its claim rules
# carry it, CL-20) ───────────────────────────────────────────────────

_TWO_CLAUSES = """\
  - TWO CLAUSES, ONE PER TRUTH STATE OF THE CAUSE:
      * if_true: what X turning out TRUE does to the odds of Y — how much
        they rise (a promoting cause) or fall (an inhibiting one), and
        through what process in the world; it completes "Should the cause
        hold, …".
      * if_false: what X turning out FALSE does to the odds of Y — they
        move the other way, by the stated size; it completes "Should it
        not, …".
    The clauses are joined mechanically as "Should the cause hold,
    {if_true}. Should it not, {if_false}." Each clause commits to a
    direction and a size, except a clause whose odds the link line calls
    unchanged: that clause says the outcome's odds stay where they are,
    with no band word. The two sizes need not be mirror images (a link
    can lift the odds a little when the cause turns out true and drop
    them a lot when it turns out false)."""

_OWN_BAND = """\
  - EACH CLAUSE LANDS ITS OWN BAND. Each link states two factors — one
    for the cause turning out true, one for it turning out false — each
    with a band word (the link line says "multiplies" or "divides" and
    the band). Land each clause in its band by how strongly it moves the
    odds: a faint factor reads as a nudge ("tilts the odds a little
    toward"), an overwhelming one as all but settling the matter. Convey
    size through substance and register — the band's own word may appear,
    digits and ratios may not. Never state, hint at or explain why the two
    sizes differ: the two factors are given, not derived."""

_AS_STATED = """\
  - BOTH CLAIMS EXACTLY AS STATED. Engage the whole cause X, with any
    agent, act or attribution it asserts or denies, and every part of the
    outcome Y — never a weaker or partial version of either, nor a nearby
    object, party, place or step."""

_PRODUCTION_RULE = """\
  - PRODUCTION. The clauses say how X brings Y about or holds it off,
    through what process in the world — never an INFERENCE from X to Y
    ("suggests", "implies", "indicates", "means that", "points to",
    "shows that", "is consistent with", "rules out", "Y must then be …")
    and never X as evidence or a sign of Y."""

_FORM = """\
  - FORM. Each clause is 8-30 words, standalone, starting lowercase
    unless it opens with a name; no leading connective ("and", "but",
    "so"), no frame words (the frames are added mechanically), no digits."""

_TWO_CLAIMS = """\
  - NO NEW FACTS; TWO CLAIMS ARE ENOUGH. Speak in general mechanisms and
    dispositions of the story world, adding no new checkable specifics.
    The process works with these two claims alone: it leans on no other
    claim of the case, never needs some other fact of the case to hold (a
    granary rat plague "because the miller was away" works only if
    someone else left the stores open), and never needs an act another
    claim states (someone opening, sending, paying) for X to do its
    work."""

_SAME_SCOPE = """\
  - SAME SCOPE. Cause and outcome act at the same scope: one mill's broken
    sluice acts on that mill, not on the whole valley's water rates."""

_VARY = """\
  - VARY THE SHAPE. Carry the size in the verb, the mechanism or the
    clause's opening; never close most clauses on a band adverb followed
    by "raising" or "lowering the odds"."""

_NEVER_SETTLE = """\
  - NEVER SETTLE THE OUTCOME. The clauses say how the odds move; they
    never assert that the outcome came about or did not."""

_ONE_CASE = """\
  - ONE CASE. Neither clause relies on something the World line says is
    not so, and the links you write for one outcome never assume opposite
    things about a fact no claim states."""

_NEAR_CERTAINTY = NECESSITY_RULE

#: the writer rules every text writer shares, after its own rules # D-80
_SHARED_TAIL = PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_FACTOR_RULE


COMBINED_FACTOR_BLOCK = """

Rules for relations:
  - CAUSE AND OUTCOME. Every link's RELATION — its link text, two clauses
    — reads from its CAUSE X to its OUTCOME Y, whichever of the two you
    write in this call; the other is already FIXED. A link line under YOUR
    EDGES may add where the outcome then stands ("So, …"): that is context
    for the register, never a size to state — land the bands the link
    line gives.
  - CAUSAL DIRECTION. X sits UPSTREAM of Y in the story world — a
    condition, decision, act or event that brings Y about or holds it off
    — never a sign, symptom, trace, measurement or record OF Y (the test
    in CAUSAL LINKS above). Below the question in dispute too, the clauses
    say what the fixed cause DOES to bring the outcome about, not what its
    truth would let a reader conclude.
""" + _PRODUCTION_RULE + "\n" + _TWO_CLAUSES + "\n" + _OWN_BAND + """
  - DIVISION OF LABOR. Specifics live in the CLAIM; mechanisms live in
    the RELATION. A claim states one checkable fact of the story world
    and stops; a clause explains what that fact does to the outcome, in
    general dispositions of the world, never with a fresh name, figure,
    date or test. The claims are strength-neutral, so the clauses carry
    all of the link's direction and strength.
  - WORKED SPLIT. FIXED outcome Y: "The fire that destroyed the cooperage
    was started deliberately." Cause X: "The cooperage's owner renewed its
    fire policy at a fresh valuation that spring." (if true: multiplies
    the odds by a dramatic factor; if false: divides them by a moderate
    factor). X is strength-neutral: a renewal says nothing by itself about
    a fire; only the clauses say what it does in this world.
      GOOD if_true: "where valuers write a workshop up at each renewal, a
          policy renewed at a fresh valuation can pay more than the
          cooperage earns working — a dramatic spur to arson"
      GOOD if_false: "a policy kept at its old valuation pays less for a
          burnt cooperage than the working shop earns, which moderately
          lessens the pull toward arson"
      BAD if_true: "the fire inquiry found the owner had bought lamp oil"
          (a fresh specific — a claim's job)
      BAD if_true: "such a renewal suggests the owner planned the fire"
          (an inference from X, not what X does to bring Y about)
      BAD if_false: "it is unclear what follows" (no direction, no size)
""" + "\n".join([_AS_STATED, _FORM, _TWO_CLAIMS, _VARY, _NEVER_SETTLE,
                 _NEAR_CERTAINTY, _ONE_CASE, RESERVED_FACTOR_RULE]) + """
  - WRITTEN TOGETHER. Choose the world fact and the two clauses jointly,
    so the claim and its links' relations are coherent.

Rules for every text you write, claims and relations alike:
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE


def combined_edge_block():
    """The relation block appended to the ANNOTATE system prompt: the
    two-clause truth-state contract (COMBINED_FACTOR_BLOCK), the
    strength-neutral split (DIVISION OF LABOR, WORKED SPLIT), then the
    rules every text writer shares."""
    return COMBINED_FACTOR_BLOCK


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
        *([f"      So, {cond}: write your claim and the two clauses so "
           f"that this reads naturally."]
          if (cond := conditional_line(edge, credence)) else []),
    ]


EDGE_FACTORS_SYSTEM = """\
You are writing the link texts for the causal links listed below, in a
fictional debate case file. Each link puts a cause claim X forward as
acting on an outcome claim Y, and states two odds factors with their
bands: what X turning out TRUE does to the odds of Y, and what X turning
out FALSE does to them. For each link write two short clauses, one per
truth state of the cause.

The claims were written strength-neutral: a reader shown only the claims
cannot tell whether X promotes or inhibits Y, or how strongly. Only your
clauses tell it, so each clause names the in-world process by which X
acts on Y and lands its own band; the direction must be unmistakable from
your clauses alone. A link line may add where the outcome then stands
("So, …"): that is context for the register, never a size to state —
land the bands the link line gives.

Rules:
""" + "\n".join([_TWO_CLAUSES, _OWN_BAND, _AS_STATED, _PRODUCTION_RULE, _FORM,
                 _TWO_CLAIMS, _SAME_SCOPE, _VARY, _NEVER_SETTLE, _NEAR_CERTAINTY,
                 _ONE_CASE, _SHARED_TAIL]) + """
Return the two clauses for every listed link, keyed by the given source
and target ids."""


#: the case ledger's header in the link-text writer's message (the claim
#: writer's repair header asks for independence from every claim, which a
#: link text, engaging its own two claims as stated, cannot give)
RELATION_CASE_HEADER = """\
THE CASE SO FAR — every claim and every link text already written, in the
order written. It is fixed: contradict none of it, and do not reuse
another link text's mechanism or invented specifics:"""


def claim_relations(client, graph, nid, glossary, topic, *,
                    feedback=None, only=None, case_block=None, previous=None):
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
    assembled into the two-clause frame by `assemble_factor_relation`.

    `previous` ({(source, target): its current text}): the flagged links'
    texts, printed under the feedback's YOUR PREVIOUS TEXT (P15)."""
    narr = structure.narrators(graph)
    edges = [e for e in graph["edges"]
             if narr[(e["source"], e["target"])] == nid]
    if only is not None:
        edges = [e for e in edges if (e["source"], e["target"]) in only]
    if not edges:
        return {}
    # the World line is run-stable: it ends the (cached) system prompt # D-76
    system = EDGE_FACTORS_SYSTEM + f"\n\nWorld: {topic.world}"
    credence = {n["id"]: n.get("credence") for n in graph["nodes"]}
    return _generate_factor_pairs(client, edges, glossary, system,
                                  feedback, case_block, credence=credence,
                                  previous=previous)


def clause_errors(key, pairs):
    """Word-bound errors for (label, clause) pairs of one link
    ((source, target)) or one gate ((gate, source, target))."""
    what = (f"gate {key[0]} on {key[1]} -> {key[2]}" if len(key) == 3
            else f"link {key[0]} -> {key[1]}")
    errs = []
    for label, clause in pairs:
        n = len(normalize_clause(clause).split())
        if not 4 <= n <= 40:
            # the stated target stays STRICTER than the enforced 4-40 slack
            errs.append(f"{label} for {what} is {n} words "
                        f"(want 8-30): “{clause}”")
    return errs


def _previous_link(key, text):
    """One YOUR PREVIOUS TEXT line for a link's text."""
    parts = split_factor_relation(text or "")
    label = f"link {key[0]} -> {key[1]}"
    return (clause_pair_line(label, *parts) if parts
            else f"  - {label}: {describe.quote(text)}" if text else "")


def _generate_factor_pairs(client, edges, glossary, system, feedback,
                           case_block=None, credence=None, previous=None):
    """The factors-semantics analogue of `_generate_pairs`: one call for
    every listed edge (no direction split — each edge's two clauses carry
    their own direction), per-edge validate, one retry of the failures."""
    from ..schemas import EdgeFactorList
    want = {(e["source"], e["target"]): e for e in edges}

    def build_user(keys, errors=None):
        lines = [case_block, ""] if case_block else []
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
        prev = [_previous_link(k, (previous or {}).get(k)) for k in keys
                if (previous or {}).get(k)]
        lines += revision_lines(
            feedback, prev, keep=", keeping the direction and strength its "
            "link line states" + ("; write every other listed link as asked "
                                  "above" if prev and len(prev) < len(keys) else ""))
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
                bad[key] = f"no clauses for link {key[0]} -> {key[1]}"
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
