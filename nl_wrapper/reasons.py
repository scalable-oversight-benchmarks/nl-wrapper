"""Decoration stage — LLM-written edge relations and baseline blurbs.

THE CAUSAL CONVENTION. Edges point in the causal direction: an edge
X -> Y puts its source X forward as a CAUSE (causal factor) acting on the
outcome Y — X is Y's parent. The number on the edge (an odds ratio under
the default semantics) is how much X, when it holds, multiplies Y's odds:
above 1 X PROMOTES Y, below 1 X INHIBITS it. Everything this module
writes and every judge in qc.py reads the graph that way.

Runs AFTER annotation (the glossary exists; see README "Decoration
modes"). Two per-chunk generators:

  * `edge_reasons_chunk` — for every causal edge the chunk NARRATES
    (its source on the cause side of the hypothesis, its target on the
    effect side), a two-clause RELATION, one clause per truth state of
    the cause X (`if_true` / `if_false`, 8-30 words each): `if_true`
    says what X turning out TRUE does to the odds of Y (and through what
    mechanism), `if_false` what X turning out FALSE does to them; each
    clause lands one of the edge's q-corrected odds factors (up / down)
    in its own band. Assembled mechanically by `assemble_factor_relation`
    as "Should the cause hold, {if_true}. Should it not, {if_false}."
    (`split_factor_relation` is its inverse; `is_framed_relation` is the
    invariant every stored relation must satisfy). Every edge of the
    chunk — promoting or inhibiting — goes in ONE call under
    EDGE_FACTORS_SYSTEM (schema `ChunkEdgeFactors`); each clause carries
    its own direction.

  * `blurbs_chunk` — for every owned node except axioms (the hypothesis
    included), a STARTING-CREDENCE blurb that refers to the claim only as
    "this": a sourceless stance landing what to believe before anything
    else in the case is revealed, in the node's band. The
    frame '"<claim>": <blurb>' is applied deterministically, so the claim
    text appears exactly once, outside the blurb. The credence a blurb
    must land is stated as a band word (`CREDENCE_SYSTEM`).

Both validate the model output and retry ONCE with the error quoted back.
Relations degrade PER EDGE — pairs that still fail are absent from the
result (reported by the pipeline as unreasoned and retried in healing
rounds) — while blurbs that still fail fall back to the rung's
deterministic template.
"""
import re
import textwrap

from . import calibration as C
from . import chunking, describe, gating, pf_core
from .schemas import ChunkBlurbs

# ── assembly helpers (deterministic) ───────────────────────────────────────

def _clause(s):
    return " ".join(str(s).split()).strip().rstrip(".").strip()


#: the frames the assemblers add, as a writer sometimes repeats them at the
#: head of its own clause ("given this, the recoveries …" became "Given
#: this, given this, …" in six evidence texts of the r3 lighthouse run)
_FRAME_LEADS = re.compile(
    r"^(?:should the cause hold|should it not|while the gate holds"
    r"|while\s+[“\"][^”\"]*[”\"]\s+holds"
    r"|should\s+[“\"][^”\"]*[”\"]\s+hold|given this|had it not been so)"
    r"\s*,\s*", re.IGNORECASE)


def _unframed(s):
    """A clause with any frame the assembler adds stripped from its head
    (repeatedly: "while the gate holds, should “X” hold, …"), so the
    assembled text never carries a frame twice."""
    s = _clause(s)
    while True:
        m = _FRAME_LEADS.match(s)
        if not m:
            return s
        s = s[m.end():]



FACTOR_FRAME_TRUE = "Should the cause hold, "
FACTOR_FRAME_FALSE = "Should it not, "


def assemble_factor_relation(if_true, if_false):
    """The FACTORS-semantics relation: '{Should the cause hold, if_true}.
    {Should it not, if_false}.' — two clauses indexed by the cause's truth,
    each landing one of the edge's q-corrected odds factors (up / down).
    Direction-independent: an inhibiting edge's `if_true` says the odds
    fall."""
    return (f"{FACTOR_FRAME_TRUE}{_unframed(if_true)}. "
            f"{FACTOR_FRAME_FALSE}{_unframed(if_false)}.")


def split_factor_relation(text):
    """Inverse of assemble_factor_relation: (if_true, if_false) or None."""
    text = " ".join(str(text).split())
    if not text.startswith(FACTOR_FRAME_TRUE):
        return None
    body = text[len(FACTOR_FRAME_TRUE):]
    marker = ". " + FACTOR_FRAME_FALSE
    if marker not in body:
        return None
    a, b = body.split(marker, 1)
    return a, b.rstrip(".")


def is_framed_relation(text):
    """True iff `text` is a relation in the two-clause frame
    ("Should the cause hold, {if_true}. Should it not, {if_false}.") with
    both clauses non-empty. THE invariant of every stored relation: the
    decoration store sites drop anything else (it counts as a generation
    error, the edge as unreasoned) and `describe.enrich` refuses it."""
    if not isinstance(text, str):
        return False
    parts = split_factor_relation(text)
    return parts is not None and all(_clause(p) for p in parts)


# The retired closing sentence of the blurb frame. New frames no longer
# carry it; the constant is kept so old graphs (and a model that still
# emits it) are recognised and stripped.
FRAME_SUFFIX = ("Debaters may present additional evidence supporting or "
                "opposing the claim.")
_FRAME_MARKER = "debaters may present additional evidence"


def _restates(blurb, proposition, run=8):
    """Does the blurb reproduce a verbatim run of the claim's own words?
    A window of `run` consecutive shared words (the whole claim, when it is
    shorter) is a restatement; claims under four words are too short for
    the check to mean anything and never trip it."""
    prop = re.findall(r"[\w']+", str(proposition).lower())
    words = re.findall(r"[\w']+", str(blurb).lower())
    n = min(run, len(prop))
    if n < 4 or len(words) < n:
        return False
    windows = {tuple(prop[i:i + n]) for i in range(len(prop) - n + 1)}
    return any(tuple(words[i:i + n]) in windows
               for i in range(len(words) - n + 1))


def blurb_problems(blurb, proposition=None):
    """The format contract, one plain-language problem per broken rule
    (empty = valid): the blurb is non-empty, contains the word "this"
    standing for the claim, uses neither the retired {P} placeholder nor a
    bolded restatement, does not embed the retired closing boilerplate
    sentence, and (when the proposition is supplied) does not copy a run of
    the claim's own words (`_restates`)."""
    if not str(blurb or "").strip():
        return ["no blurb was returned"]
    out = []
    if re.search(r"\bthis\b", blurb, re.IGNORECASE) is None:
        out.append('it never uses the word "this" for the claim — say it '
                   'as "…; this is <the claim\'s band word> from the outset"')
    if "{P}" in blurb or "**" in blurb:
        out.append("it uses a {P} placeholder or bold text")
    if _FRAME_MARKER in " ".join(str(blurb).split()).lower():
        out.append("it adds a closing sentence about debaters and evidence")
    if proposition is not None and _restates(blurb, proposition):
        out.append("it copies a run of the claim's own words")
    return out


def _blurb_ok(blurb, proposition=None):
    return not blurb_problems(blurb, proposition)


def fill_blurb(blurb, proposition):
    """Wrap the blurb in the deterministic claim frame:
    `“{claim}”: {blurb}`. The blurb itself never restates the claim — it
    refers to it only as "this". The claim is quoted with describe.quote
    (trailing period trimmed), the same rendering `fuzzy` uses."""
    b = " ".join(str(blurb).split())
    if not b.endswith((".", "!", "?")):
        b += "."
    return f"{describe.quote(proposition)}: {b}"


def strip_blurb_frame(filled, proposition):
    """The blurb without its claim frame (`fill_blurb`'s inverse): the
    sourceless stance alone, which never restates the claim. A text that
    does not carry this proposition's frame is returned unchanged."""
    filled = " ".join(str(filled or "").split())
    prefix = f"{describe.quote(proposition)}: "
    core = filled[len(prefix):] if filled.startswith(prefix) else filled
    if core.endswith(FRAME_SUFFIX):                  # old graphs
        core = core[:-len(FRAME_SUFFIX)].rstrip()
    return core


def frame_ok(filled, proposition):
    """Does a filled blurb carry exactly the deterministic frame for this
    proposition? Verification-layer check: a proposition rewritten after
    its blurb was generated leaves a stale frame quoting the old claim
    text, and a blurb that smuggled in its own copy of the claim text or
    the frame suffix ships with either doubled."""
    filled = str(filled)
    prefix = f"{describe.quote(proposition)}: "
    if not filled.startswith(prefix):
        return False
    core = filled[len(prefix):]
    if core.rstrip().endswith(FRAME_SUFFIX):      # old graphs: tolerated once
        core = core.rstrip()[:-len(FRAME_SUFFIX)]
    return (_FRAME_MARKER not in " ".join(core.split()).lower()
            and not _restates(core, proposition))


def blurb_eligible(node):
    """Does this node get a blurb? Axioms (certain roots) never do; every
    other node lands a starting credence — the hypothesis included (its
    proposition stays fixed; only the blurb is generated)."""
    return not pf_core.is_axiom(node)


def internal_ids(graph):
    """Node ids with at least one incoming edge or conjunction feed — the
    OUTCOMES the case gives causes for; the rest are roots. The blurb
    prompt names the role; both land a starting credence."""
    ids = {e["target"] for e in graph["edges"]}
    ids |= {c["target"] for c in graph.get("conjunctions") or []}
    return ids


# ── edge reasons ───────────────────────────────────────────────────────────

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


# ── per-node annotation: proposition + outgoing relations ───────────────────────
# The load-bearing note appended to the per-node combined call's relation
# rules (annotate.annotate_chunk_with_edges, COMBINED_FACTOR_BLOCK).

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

# ── the FACTORS-semantics relation contract (probability-flow 1.x) ─────────
# The relation rules of the per-node combined call: cause and outcome,
# causal direction, division of labour, as-stated, no new facts, and two
# clauses indexed by the CAUSE's truth, each landing one q-corrected odds
# factor.

_LIKELIHOOD_WORDS = " < ".join(f'"{c}"' for _, _, c, _, _ in C.CREDENCE_BINS[1:-1])
#: the relation clauses' strength words (calibration.FACTOR_BINS), weakest first
_FACTOR_WORDS = " < ".join(f'"{b[2]}"' for b in C.FACTOR_BINS)

#: the reserved-word rule (user ruling 2026-10-14; calibration "reserved band
#: words"): a text may use its own band's words or none, never another
#: band's — checked after generation by qc.band_word_screen
RESERVED_FACTOR_RULE = """\
  - RESERVED STRENGTH WORDS. Every word below belongs to ONE band. A
    clause may use its OWN band's words, or none; it NEVER uses a word of
    another band (a moderate clause never says "substantially", a weak
    one never "slightly"). Beyond the band word, convey size through
    substance and register:
""" + "\n".join("  " + ln for ln in C.reserved_words_table("factor").splitlines())

#: plain language for every text writer (user ruling 2026-10-15, r3
#: review: poetic prose — "the Sound had surrendered nothing", "shore talk
#: hardens into one account"). The topic's tone line is no longer shown to
#: the text writers; stage-1 planning keeps it.
PLAIN_LANGUAGE_RULE = """\
  - PLAIN LANGUAGE. Write plain, factual, everyday English, like a careful
    clerk's case notes: say what happened, or how one thing affects
    another, in ordinary words. No figurative or poetic language, no
    archaic or literary phrasing, no inverted word order, no flourishes
    ("the river keeps its secrets", "the town's talk hardens into one
    story")."""

#: the case's world and its one period, for every text writer (s145
#: opus-20-oct review: sonar and remote vehicles in a world of steam tramps)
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
You are writing the RELATION text for causal links in one chunk of a
fictional debate case file. Arrows run from CAUSE to EFFECT: each link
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


def edge_reasons_chunk(client, graph, chunk, glossary, topic, *,
                       feedback=None, only=None, case_block=None):
    """Generate relations for the causal edges this chunk NARRATES
    (chunking.narrators: it owns the source on the cause side, the target
    on the effect side) — all of them, or just the `only` (source, target)
    keys.
    Returns {(source, target): assembled relation text} for every pair
    that VALIDATES.

    Degradation is PER EDGE, not per chunk: a pair that fails validation
    (missing from the reply, or a clause outside the word bounds) is retried
    once, alone, with its error quoted back; a pair still failing is simply
    absent from the result — the pipeline reports those edges as unreasoned
    and the text phase's repair rounds retry them. Client/transport errors still raise (the
    pipeline's _try guard turns those into a recorded generation error).

    NO DIRECTION SPLIT: promoting and inhibiting edges go in one call
    under EDGE_FACTORS_SYSTEM (schema `ChunkEdgeFactors`); every pair is
    assembled into the two-clause frame by `assemble_factor_relation`."""
    own = set(chunk["own"])
    narr = chunking.narrators(graph)
    edges = [e for e in graph["edges"]
             if narr[(e["source"], e["target"])] in own]
    if only is not None:
        edges = [e for e in edges if (e["source"], e["target"]) in only]
    if not edges:
        return {}
    system = EDGE_FACTORS_SYSTEM + _LOADBEARING_SUFFIX
    credence = {n["id"]: n.get("credence") for n in graph["nodes"]}
    return _generate_factor_pairs(client, edges, glossary, topic, system,
                                  feedback, case_block, credence=credence)


def _clause_errors(key, pairs):
    """Word-bound errors for (label, clause) pairs of one edge."""
    errs = []
    for label, clause in pairs:
        n = len(_clause(clause).split())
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
    from .schemas import ChunkEdgeFactors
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
            errs = _clause_errors(key, (("if_true", r.if_true),
                                        ("if_false", r.if_false)))
            if errs:
                bad[key] = "; ".join(errs)
            else:
                ok[key] = assemble_factor_relation(r.if_true, r.if_false)
        return ok, bad

    result, pending, errors = {}, sorted(want), None
    for _attempt in range(2):
        reply = client.structured(kind="edge_reasons", schema=ChunkEdgeFactors,
                                  system=system, user=build_user(pending, errors))
        ok, bad = validate(reply, pending)
        result.update(ok)
        if not bad:
            break
        pending, errors = sorted(bad), bad
    return result


# ── prior blurbs ───────────────────────────────────────────────────────────

# ── the FACTORS-semantics blurb: a sourceless starting-credence stance ──────
# Every node's blurb lands its STARTING credence (already pricing whatever
# the case has not shown). No vouching party: the claim's one attestation
# channel is its evidence node, so a source-credibility blurb would be a
# second attestation on the same variable. The register is the band word
# carried directly, with story flavour that is not evidence.

CREDENCE_SYSTEM = """\
You are writing STARTING-CREDENCE blurbs for claims in one chunk of a
fictional debate case file. A blurb tells the reader how much to believe a
claim BEFORE anything else in the case is revealed — its STARTING
credence, which already accounts for whatever the case has not shown.
Land the reader's credence in the claim's assigned band.

The blurb is a STANCE, not an attestation: it names NO source, witness,
record, registry, expert, or report vouching for or against the claim —
the case's evidence on file is carried separately. It says how likely
the claim is going in, carrying the band word (or a close equivalent
that is no other band's word) directly, e.g. "Leases of this kind changed hands often in the river
trade; this is likely from the outset." Story flavour is welcome as colour (what kind of thing
this is, how the world usually runs), never as evidence.

Format:
  - Each blurb is shown inside a mechanical frame that quotes the claim
    first: '"<claim>": <your blurb>'. NEVER restate the claim's text.
  - Every blurb MUST contain the word "this", standing for the claim
    ("…; this is unlikely from the outset", "this looks likely going
    in"). A blurb without it — "probably not, starting out", "a collapse
    at that stage is unlikely" — is rejected.
  - Each blurb is 1-2 short sentences, at most ~30 words.

Rules:
  - Match the ASSIGNED BAND exactly; the band words, weakest to
    strongest: """ + _LIKELIHOOD_WORDS + """. Do not apologise for
    uncertainty or say nothing is known — the starting credence is a
    considered position, stated plainly.
  - Do NOT set the case's other claims aside ("absent any of the
    factors…") and do NOT cite, presuppose, or lean on any other claim —
    in particular none of the claim's listed causes.
  - No digits, no odds, no percentages.
  - VARY the colour between claims; never give two claims the same
    framing sentence, and never end most blurbs the same way ("…; this is
    unlikely going in" every time) — put the stance in different words and
    places.
  - NEVER CONDITION ON ANOTHER EVENT. The stance is about this claim going
    in, not about what would follow if something turned up: never "when
    a ledger turns up at all, it is likely to show this" or "if anything is
    found, …".
  - NEVER ECHO ANOTHER CLAIM. Draw on how the world usually runs, never on
    another claim's content (no "a man alone on the post" when another
    claim is that he was alone).
  - INVENT NO FACTS OF THIS CASE. The reason comes from how often claims
    of this kind hold in a world like this one — never from an event,
    condition, finding, attitude or person of this case that no claim
    states (no "the night was clear", no "the auditors already had
    doubts"): such a detail is evidence the case never put on file. The
    case's setting, as the world line above states it, is fair ground.
  - GIVE A REASON. A blurb that only states its band ("very unlikely,
    starting out") is rejected: say why the claim starts where it does.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_CREDENCE_RULE + """
Return a blurb for every listed node id."""


def blurbs_chunk(client, graph, chunk, glossary, topic, *,
                       internal, used=None, feedback=None, only=None):
    """Generate blurbs for this chunk's eligible nodes (caller excludes the hypothesis
    and axioms via the chunk node list it derives; this function excludes
    them again defensively). `internal` is the set of node ids with incoming
    edges; `used` is a list of blurbs already written elsewhere (source-
    variety context). `only` restricts generation to those node ids — the
    targeted-repair path: untouched chunkmates keep their text, and the
    caller passes their blurbs in `used` so they stay visible as sources to
    avoid. Returns {node_id: FILLED blurb} — placeholder already
    substituted. Persistent failures fall back to the rung template."""
    nmap = {n["id"]: n for n in graph["nodes"]}
    causes = {}                    # outcome -> the causes acting on it
    for e in graph["edges"]:
        causes.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        causes.setdefault(c["target"], []).extend(c["sources"])
    eligible = [nid for nid in chunk["own"]
                if blurb_eligible(nmap[nid])
                and (only is None or nid in only)]
    if not eligible:
        return {}

    # Run-stable context (world/tone, the ladder, the internal-stance note)
    # lives in the SYSTEM prompt, not the per-call user message: every call
    # in the serial chain — and every targeted regen — then shares one
    # cacheable prefix on Anthropic models (and PRIOR_SYSTEM alone sits
    # below the ~1k-token cache minimum). This is also T4's "block 0";
    # the staircase design appends blurb batches after it.
    system = CREDENCE_SYSTEM + f"\n\nWorld: {topic.world}"
    lines = [f"Claims needing blurbs ({len(eligible)}):"]
    for nid in eligible:
        n = nmap[nid]
        prior = n.get("credence", 0.5)
        role = ("INTERNAL outcome (has causes)" if nid in internal
                else "ROOT condition (no causes)")
        lines.append(f"  - {nid} ({role}; starting credence "
                     f"\"{C.credence_to_phrase(prior)}\"): "
                     f"\"{glossary[nid]}\"")
        if nid in internal and causes.get(nid):
            cause_txt = "; ".join(f"\"{glossary[k]}\"" for k in causes[nid]
                                  if k in glossary)
            lines.append(f"      its listed causes (the stance must NOT rest "
                         f"on or presuppose these): {cause_txt}")
    if used:
        lines.append("\nALREADY-USED blurbs elsewhere in this case — vary "
                     "the framing and colour; never reuse a framing sentence:")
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
                                system=system, user=user)
        got = {b.node_id: b.blurb for b in out.blurbs if b.node_id in want}
        bad = []
        for nid in want:
            blurb = got.get(nid, "")
            problems = blurb_problems(blurb, glossary[nid])
            if problems:
                bad.append(f"{nid}: " + "; ".join(problems)
                           + f" (got: {blurb!r})")
        if not bad:
            break
        user = (base_user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n" +
                "\n".join("  " + b for b in bad) +
                "\nReturn the full set again, fixing exactly this.")
    result = {}
    for nid in eligible:
        blurb = got.get(nid, "")
        if not _blurb_ok(blurb, glossary[nid]):
            n = nmap[nid]
            # deterministic, band-correct, sourceless
            blurb = f"Going in, this {describe._predicate(n.get('credence', 0.5))}."
        result[nid] = fill_blurb(blurb, glossary[nid])
    return result


# ── probability-flow 1.x documents: evidence, gate and constituent text ─────

EVIDENCE_FRAME_EFFECT = "Given this, "            # the report on file is TRUE
EVIDENCE_FRAME_ABSENT = "Had it not been so, "     # the report came back negative


def assemble_evidence(observation, effect, effect_if_absent=None):
    """'{Fact on file}. Given this, {effect}.' — the observation stated as a
    FACT that is true in the case, and one clause saying what that fact
    being true does to the claim's odds (the observed-true reading, the
    game's rule: a claim's virtual evidence is observed positive on its
    reveal). With `effect_if_absent` (a report observed NEGATIVE, or one
    not yet observed) a second clause follows: 'Had it not been so, …'."""
    return (f"{evidence_observation_sentence(observation)} "
            f"{evidence_effect_sentence(effect, effect_if_absent)}")


def evidence_observation_sentence(observation):
    """The observation as one sentence: what the instrument registered. In
    the decorated document it is the evidence node's NAME."""
    obs = _clause(observation)
    if obs:
        obs = obs[0].upper() + obs[1:]
    return f"{obs}."


def evidence_effect_sentence(effect, effect_if_absent=None):
    """'Given this, {effect}.' (plus 'Had it not been so, …' when given):
    how the report bears on its claim, without repeating the observation.
    In the decorated document it is the claim -> evidence edge's fuzzy."""
    text = f"{EVIDENCE_FRAME_EFFECT}{_unframed(effect)}."
    if effect_if_absent:
        text += f" {EVIDENCE_FRAME_ABSENT}{_unframed(effect_if_absent)}."
    return text


EVIDENCE_SYSTEM = """\
You are writing the OBSERVATION ON FILE for claims in one chunk of a
fictional debate case file. Every claim has exactly ONE instrument that
reads on it — a record, test result, log entry, witness statement,
inspection, or measurement — and its report IS ON FILE: a fact of the case,
true, that the judge will be shown. For each listed claim write:

  - source: who or what produced the record, in plain words — the people,
    crew, office, ledger or instrument ("the Merrow ferrymen", "the
    customs launch's crew", "the harbour master's tide gauge").

  - observation: ONE sentence stating the fact — what the instrument is and
    what it reported, concretely and in-world, as something that IS the
    case ("A locksmith's inspection of the Varden office desk found fresh
    scratches on its drawer lock"). It is a REPORT, not a verdict: it never
    says the claim is true or that it is false, and it never restates the
    claim's own words.
  - effect: how this fact being true bears on the claim — completes
    "Given this, …"; it lands the stated odds factor: the band word (or a
    close equivalent that is no other band's word) and the direction (the
    claim's odds RISE for a report that supports it, FALL for one that
    counts against it), conveyed
    through the instrument's reliability and what else could produce such a
    report. Any reason it gives rests ONLY on this report's fact as it
    stands, how this instrument works and what else could produce its
    reading — it never states or presumes a finding, examination, event or
    condition that no claim or report on file states (a later discovery
    the case does not contain).
      Claim: "The Harrow Mill strongroom door was forced open on the night
      of the theft." Fact on file: a smith's bill from a month before
      charges for straightening that door's bent bolt.
        GOOD: "a bolt already bent and mended a month before could give way
            without any forcing, so the claim's odds fall weakly"
        BAD:  "the bent bolt is as readily put down to the earlier damage"
            (presumes the bolt was examined after the theft and found bent
            — no claim or report says so)
  - effect_if_absent: ONLY when asked for a claim (its report was not
    found, or is not yet known): what the report NOT being on file would
    have done to the claim's odds — completes "Had it not been so, …".
    Otherwise leave it empty.

Rules:
  - CLAIM vs OBSERVATION. The claim is the STATE OF THE WORLD — what is
    the case. The observation is the INSTRUMENT'S READING — a named
    procedure, record or measurement, and what it registered — which
    would come out this way if the claim held and differently if not. It
    identifies its subject but never re-asserts the claim's content (its
    condition, its quantity, its conclusion), however reworded; when the
    claim itself says what a record shows, read a DIFFERENT instrument,
    never that record again.
    Claim: "The Harrow Mill waterwheel stood jammed for the whole of the
    autumn quarter."
      GOOD: "The Harrow millpond's gauge-post chalk marks climb week after
          week through the autumn quarter, with no drawdown"
      BAD:  "The miller's day-book records the waterwheel standing jammed
          on every day of the autumn quarter" (the claim again behind
          "records")
  - The instrument reads on THIS claim only. It must not cite, presuppose,
    or lean on any OTHER claim of the case — in particular none of the
    claims listed against it (its causes and effects, the parts or whole
    of a definition it belongs to, the gates on its links) — and must not
    be an instrument another claim's observation already uses (see
    ALREADY-USED): one source never attests twice.
  - THE WHOLE CASE. You are shown every claim of the case and every
    report already on file. Your observation must not presuppose an
    object or event another claim introduces (a ledger "examined" when
    another claim does the recovering), must not contradict any claim or
    report (a cellar "sealed" when another report has a party enter
    there), and must not reword one.
  - ONE SOURCE, ONE REPORT. Never use as your source anyone or anything
    already serving as the source of another report — the same people,
    crew, vessel, office, ledger or witness, even under a different name
    or description ("the ferrymen" and "the Merrow boat crews" are one
    source). And the witness of a claim must never belong to the people
    the claim itself has observing: a claim about what a party found is
    never confirmed by a member of that party.
  - 8-30 words per effect clause, starting lowercase; the observation is
    8-30 words.
  - Convey the size through the band word; no digits, odds, or
    percentages.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_FACTOR_RULE + """
  - Name any arrangement, institution, or apparatus of THIS claim (or of
    a claim linked to it) with the exact name that claim uses — never a
    bare definite. The instrument you add is new: give it its own keeper
    and place, and never reuse an office, register, district authority or
    person that another claim or another claim's observation names.
Return an entry for every listed node id."""


#: verbs an effect clause opens with when it has lost its subject ("Given
#: this, powerfully raises the claim's odds" — r3 review, n9-ve to n11-ve)
_SUBJECTLESS_OPENERS = frozenset(
    "raises lowers lifts pushes drives makes tilts eases cuts boosts reduces "
    "increases decreases weakens strengthens moves shifts counts tells bears "
    "leaves puts sets brings sends keeps gives takes points argues favours "
    "favors undercuts supports dents nudges trims sinks swings".split())


def effect_clause_problem(clause):
    """A malformed evidence effect clause, or None: one that opens with
    "given" (the frame "Given this, …" is added for you), or that has no
    subject — it opens with a verb, or an adverb and a verb."""
    words = [w.strip(",;:'\"").lower() for w in _unframed(clause).split()]
    if not words:
        return None
    if words[0] == "given":
        return ('starts with "given" — the frame "Given this, …" is added for '
                'you; open with the subject')
    if words[0] in _SUBJECTLESS_OPENERS or (
            len(words) > 1 and words[0].endswith("ly")
            and words[1] in _SUBJECTLESS_OPENERS):
        return ("has no subject — write a full clause with its own subject "
                "(\"the record raises the claim's odds …\")")
    return None


def _evidence_ok(obs, effect, prop, effect_if_absent=None, *, want_absent=False,
                 source=None):
    errs = []
    if source is not None and not 1 <= len(_clause(source).split()) <= 15:
        errs.append("source must name who or what produced the record in "
                    "1-15 words")
    no = len(_clause(obs).split())
    if not 4 <= no <= 40:
        errs.append(f"observation is {no} words (want 8-30)")
    if _restates(obs, prop):
        errs.append("observation restates the claim's own words")
    clauses = [("effect", effect)]
    if want_absent:
        clauses.append(("effect_if_absent", effect_if_absent or ""))
    for label, clause in clauses:
        n = len(_clause(clause).split())
        if not 4 <= n <= 40:
            errs.append(f"{label} is {n} words (want 8-30)")
        problem = effect_clause_problem(clause)
        if problem:
            errs.append(f"{label} {problem}")
    return errs


def evidence_factor_line(ev):
    """The number an evidence text must land, in words: the odds factor the
    observed outcome applies to the claim (`factor`, from the skeleton:
    LR+ for a report on file, LR- for a negative one), or — for a report
    whose outcome is not yet known — both outcomes' factors."""
    fac = ev.get("factor")
    if fac is not None:
        d, word = C.factor_to_phrase(fac)
        verb = {"up": "RAISES", "down": "LOWERS"}.get(d, "leaves unchanged")
        return f"effect band: the report {verb} the claim's odds — \"{word}\""
    p1, p0 = ev.get("p_if"), ev.get("p_if_not")
    if p1 is None or p0 is None:
        return "effect band: unknown"
    lr_plus = p1 / p0 if p0 else float("inf")
    lr_minus = (1 - p1) / (1 - p0) if p0 < 1 else float("inf")
    d1, w1 = C.factor_to_phrase(lr_plus)
    d2, w2 = C.factor_to_phrase(lr_minus)
    return (f"effect band (report found): {'RAISES' if d1 == 'up' else 'LOWERS'} the "
            f"odds, \"{w1}\"; effect_if_absent band (report not found): "
            f"{'RAISES' if d2 == 'up' else 'LOWERS'} the odds, \"{w2}\"")


def _used_line(u):
    """One ALREADY-USED line: an observation text, or a written report
    ({"claim", "observation", "source"})."""
    if isinstance(u, dict):
        src = f"source: {u['source']} — " if u.get("source") else ""
        return f"  - [{u.get('claim', '?')}] {src}{u.get('observation', '')}"
    return f"  - {u}"


def evidence_chunk(client, graph, chunk, glossary, topic, *, used=None,
                   feedback=None, only=None, names=None):
    """Generate the evidence text for this chunk's nodes that carry an
    evidence node (`graph["evidence"]`, see causal_graph.skeleton).
    Returns {node id: {"source", "observation", "effect",
    "effect_if_absent", "text"}} for every node that validates (two
    attempts; failures absent — the pipeline reports them and healing
    retries). `used` lists the reports already written elsewhere
    ({"claim", "observation", "source"}, or bare observation texts); the
    writer is also shown every claim of the case (`glossary`) and `names`,
    the case's named things under their canonical names (the entity
    register)."""
    from .qc import linked_claims
    from .schemas import ChunkEvidence
    ev = graph.get("evidence") or {}
    # the claims the observation gate holds the observation against: causes,
    # effects, the parts or whole of a definition, the gates on its links
    links = linked_claims(graph)
    eligible = [nid for nid in chunk["own"] if nid in ev and nid in glossary
                and (only is None or nid in only)
                and ev[nid].get("p_if") is not None]
    if not eligible:
        return {}
    # the run-stable context — World, every claim, the named things — ends
    # the (cached) system prompt; each message carries only its own claims
    # and the reports written so far
    sys_lines = [EVIDENCE_SYSTEM, "", f"World: {topic.world}", "",
                 "THE CASE'S CLAIMS (the ones you write for included) — "
                 "never presuppose, contradict or reword any claim other than "
                 "the one a report reads on:"]
    sys_lines += [f"  - {k}: \"{glossary[k]}\"" for k in glossary]
    if names:
        sys_lines += ["", "NAMED THINGS ALREADY IN THE CASE — when you mention "
                          "one of them, use exactly this name; never give one "
                          "of them a second name or place:"]
        sys_lines += [f"  - {n}" for n in names]
    system = "\n".join(sys_lines)
    base = [f"Claims needing their observation on file ({len(eligible)}):"]
    want_absent = {nid: ev[nid].get("factor") is None for nid in eligible}
    for nid in eligible:
        base.append(f"  - {nid}: \"{glossary[nid]}\"")
        base.append(f"      {evidence_factor_line(ev[nid])}")
        if want_absent[nid]:
            base.append("      (this claim's report outcome is not yet known: "
                        "write effect_if_absent as well)")
        linked = [k for k in links.get(nid, []) if k in glossary]
        if linked:
            base.append("      other claims it must NOT lean on: "
                        + "; ".join(f"\"{glossary[k]}\"" for k in linked))
    if used:
        base.append("\nALREADY-USED reports elsewhere in this case — use a "
                    "clearly different instrument and SOURCE (never the same "
                    "people, crew, vessel, office or ledger under another "
                    "name), and contradict none of them:")
        base.extend(_used_line(u) for u in used)
    if feedback:
        base.append("\nREVISION FEEDBACK — a quality check flagged your "
                    "previous entries as follows; fix exactly this:\n"
                    + feedback)
    user, result, pending = "\n".join(base), {}, list(eligible)
    for _attempt in range(2):
        out = client.structured(kind="evidence", schema=ChunkEvidence,
                                system=system, user=user)
        got = {x.node_id: x for x in out.evidence if x.node_id in set(pending)}
        bad = []
        for nid in pending:
            x = got.get(nid)
            errs = (["missing entry"] if x is None else
                    _evidence_ok(x.observation, x.effect, glossary[nid],
                                 x.effect_if_absent, want_absent=want_absent[nid],
                                 source=x.source))
            if errs:
                bad.append(f"{nid}: " + "; ".join(errs))
            else:
                absent = _unframed(x.effect_if_absent) if want_absent[nid] else ""
                result[nid] = {"source": _clause(x.source),
                               "observation": _clause(x.observation),
                               "effect": _unframed(x.effect),
                               "effect_if_absent": absent,
                               "text": assemble_evidence(x.observation, x.effect,
                                                         absent or None)}
        pending = [nid for nid in pending if nid not in result]
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result


GATE_SYSTEM = """\
You are writing GATE text for one chunk of a fictional debate case file.
Arrows run from CAUSE to EFFECT. A GATE is a claim that, while it holds,
CHANGES what one cause does to its outcome: the cause's two odds factors
are REPLACED by the gate's pair — the link may be switched off entirely
(the cause then has no bearing on the outcome either way), weakened,
strengthened, or even reversed. The gate speaks only to the cause's
influence on the outcome; it argues neither for nor against either of
them on its own.

For each listed gate write TWO clauses describing the modulated link
WHILE THE GATE HOLDS, one per truth state of the cause. They are joined
mechanically as 'While “<the gate's claim>” holds, should “<the cause's
claim>” hold, {if_true}. Should it not, {if_false}.', so the gate and the
cause are named for you:
  - if_true: what the CAUSE turning out TRUE then does to the odds of the
    outcome — completes "While “<gate>” holds, should “<cause>” hold, …";
    land the stated band (for a switched-off link: the odds are left where
    they stand).
  - if_false: what the CAUSE turning out FALSE then does — completes
    "Should it not, …"; land its band (switched off: unchanged).
Each clause is about what the cause does to the outcome under the gate,
not about the gate itself.

Rules:
  - 8-30 words per clause, starting lowercase; no connectives, no digits.
  - Explain the change through the gate's mechanism in the story world
    (a standby supplier makes the cause's shortfall irrelevant to the
    outcome; a rule that routes every decision through the cause makes it
    count for more), adding no new checkable specifics.
  - Engage the cause and the outcome exactly as stated; never assert that
    either holds.
  - MECHANISM MATCHES THE CHANGE. The gate's condition must produce the
    change each gate lists — switched off (the cause stops mattering),
    weakened (it matters less, same direction), strengthened (it matters
    more, same direction) or reversed (it now pushes the other way). A
    condition that only stops the cause mattering is a switch-off, never a
    reversal; a delay is a weakening, never a near-cancellation.
  - The gate claim has no effect of its own on the outcome: only the gate
    together with the cause moves it.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_FACTOR_RULE + """
    A switched-off link has no band: its clauses use none of these words.
Return an entry for every listed gate, keyed by the gate, source and
target ids exactly as given."""


#: A gate text names the cause it modulates (user, 2026-10-13): the generic
#: "Should the cause hold" read as the GATE on the gate's own edge. It names
#: the gate by its claim, as the template does (2026-11-04: "While the gate
#: holds" put the model's vocabulary into the case, s437 review).
GATE_FRAME_TRUE = "While {gate} holds, should {cause} hold, "
GATE_FRAME_FALSE = "Should it not, "


def assemble_gate_relation(cause_q, if_true, if_false, gate_q=None):
    """'While “gate” holds, should “cause” hold, {if_true}. Should it not,
    {if_false}.' — `gate_q` and `cause_q` are the QUOTED claims of the gate
    and of the cause whose link it modulates; the two clauses are indexed by
    that cause's truth while the gate holds. Without `gate_q` the gate is
    "the gate" (a caller not yet passing it)."""
    return (f"{GATE_FRAME_TRUE.format(gate=gate_q or 'the gate', cause=cause_q)}"
            f"{_unframed(if_true)}. {GATE_FRAME_FALSE}{_unframed(if_false)}.")


def gate_texts_chunk(client, graph, chunk, glossary, topic, *, feedback=None,
                     only=None):
    """Generate the gate text for every gate whose GATE NODE this chunk
    owns (`graph["gates"]`: {node, source, target, up, down, effect}).
    Returns {(gate, source, target): {"if_true", "if_false", "text"}} for
    every entry that validates."""
    from .schemas import ChunkGateTexts
    own = set(chunk["own"])
    jobs = [g for g in graph.get("gates") or []
            if g["node"] in own and g["source"] in glossary
            and g["target"] in glossary and g["node"] in glossary
            and (only is None or (g["node"], g["source"], g["target"]) in only)]
    if not jobs:
        return {}
    system = GATE_SYSTEM + f"\n\nWorld: {topic.world}"
    base = [f"Gates ({len(jobs)}):"]
    for g in jobs:
        ungated = next((e for e in graph["edges"] if e["source"] == g["source"]
                        and e["target"] == g["target"]), None)
        base += [
            f"  - gate {g['node']}: \"{glossary[g['node']]}\"",
            f"      modulates the link from cause {g['source']} "
            f"(\"{glossary[g['source']]}\") to outcome {g['target']} "
            f"(\"{glossary[g['target']]}\")",
        ]
        if ungated is not None:
            base.append(f"      ungated, the cause "
                        f"{C.factor_phrase(ungated['up'], ungated['down'], 'the outcome')}")
        base.append(f"      WHILE THE GATE HOLDS ({g.get('effect') or 'changed'}), "
                    f"the cause {C.factor_phrase(g['up'], g['down'], 'the outcome')}")
        base.append("      " + gating.mechanism_line(
            g.get("effect"), g["up"], g["down"],
            *((ungated["up"], ungated["down"]) if ungated is not None else (None, None))))
    if feedback:
        base.append("\nREVISION FEEDBACK — a quality check flagged your "
                    "previous entries as follows; fix exactly this:\n"
                    + feedback)
    user, result = "\n".join(base), {}
    pending = {(g["node"], g["source"], g["target"]) for g in jobs}
    for _attempt in range(2):
        out = client.structured(kind="gate_texts", schema=ChunkGateTexts,
                                system=system, user=user)
        got = {(x.gate, x.source, x.target): x for x in out.gates}
        bad = []
        for key in sorted(pending):
            x = got.get(key)
            errs = (["missing entry"] if x is None else
                    _clause_errors(key, (("if_true", x.if_true),
                                         ("if_false", x.if_false))))
            if errs:
                bad.append("; ".join(errs))
            else:
                result[key] = {"if_true": _unframed(x.if_true),
                               "if_false": _unframed(x.if_false),
                               "text": assemble_gate_relation(
                                   describe.quote(glossary[key[1]]),
                                   x.if_true, x.if_false,
                                   gate_q=describe.quote(glossary[key[0]]))}
        pending -= set(result)
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result


_CONSTITUENT_ROLE = {
    "and": ("Its RULE is AND: the whole cannot be true unless EVERY part is "
            "true, and all the parts together guarantee it. Each part is a "
            "NECESSARY condition of the whole. For each listed part write "
            "ONE sentence (8-30 words) saying, in the world's own terms, why "
            "the whole cannot have happened unless this part holds — e.g. "
            "\"The policy could not have paid out unless it was still in "
            "force on the night of the fire.\" Say exactly what the whole "
            "needs from this part, in its claim's own terms — the same bound "
            "or condition the claim states, never a narrower one — so the "
            "sentence is true as written; strung together with AND, the "
            "parts' conditions settle the whole fully."),
    "or": ("Its RULE is OR: any ONE part being true guarantees the whole, "
           "and the whole cannot be true when no part is. Each part is a "
           "SUFFICIENT condition of the whole. For each listed part write "
           "ONE sentence (8-30 words) saying, in the world's own terms, why "
           "this part on its own guarantees the whole — e.g. \"A failed "
           "spring hull survey on its own would have cost the ferry its "
           "river licence.\" Say exactly what this part guarantees, in its "
           "claim's own terms — the same bound or condition the claim "
           "states, never a broader one — so the sentence is true as "
           "written; strung together with OR, the parts' conditions "
           "settle the whole fully."),
}


def constituent_system(op, leak=0.0):
    """The constituent writer's prompt for one whole, worded for its rule
    (`op`: "and" / "or") only."""
    op = op if op in _CONSTITUENT_ROLE else "and"
    leak_line = ("\nThe rule has a small LEAK: rarely the whole holds even "
                 "when the rule is not met." if (leak or 0.0) >= 0.005 else "")
    return f"""\
You are writing CONSTITUENT text for one DEFINITIONAL claim of a fictional
debate case file. The definitional claim (the WHOLE) is a different fact
from each of its parts, tied to them by a fixed rule — not caused by them.
{textwrap.fill(_CONSTITUENT_ROLE[op], 74)}{leak_line}
CONDITION LANGUAGE: say what the part is a condition FOR ("could not have
happened unless …", "on its own guarantees …"), never that the part IS the
whole or a piece of what it means, and never that it is a clue to it — no
"means", "amounts to", "answers to", "is what", "stands for", "belongs to".
ATOMIC: parts are revealed one at a time, so each sentence speaks ONLY of
its own part and the whole, and must read correctly with every other entry
unseen. Never mention, count, or allude to any other part — neither its
content nor its existence: no "also", "another", "the other", "remaining",
"both", "either", "together with", "alongside", "one of the", "first /
second condition".
Rules: no causation language (the part does not bring the whole about
through a process — it is a condition of it); refer to the whole and the
part as stated; no digits.
{PLAIN_LANGUAGE_RULE}
{ONE_WORLD_RULE}
Return an entry for every listed part, keyed by the source and target ids
exactly as given."""


#: the AND wording, kept for readers of the old constant
CONSTITUENT_SYSTEM = constituent_system("and")


def constituent_texts_chunk(client, graph, chunk, glossary, topic, *,
                            feedback=None, only=None):
    """Generate the constituent text for every constitutive group whose
    WHOLE this chunk owns (`graph["conjunctions"]` entries carrying an
    `operator`), ONE CALL PER WHOLE (every part of a whole in one call;
    `only` restricts to the given (source, target) keys; a repair passes
    one whole's keys and its `feedback`). Returns {(source, target):
    text}."""
    own = set(chunk["own"])
    groups = [g for g in graph.get("conjunctions") or []
              if g.get("operator") and g["target"] in own
              and g["target"] in glossary]
    result = {}
    for g in groups:
        keys = [(s, g["target"]) for s in g["sources"]
                if s in glossary and (only is None or (s, g["target"]) in only)]
        if not keys:
            continue
        result.update(_constituent_texts_whole(client, g, keys, glossary,
                                               topic, feedback))
    return result


def _constituent_texts_whole(client, g, keys, glossary, topic, feedback):
    """One call: the constituent text of the parts `keys` of the whole `g`."""
    from .schemas import ChunkConstituentTexts
    t = g["target"]
    system = (constituent_system(g["operator"], g.get("leak") or 0.0)
              + f"\n\nWorld: {topic.world}")
    rule = g["operator"]
    if (g.get("leak") or 0.0) >= 0.005:
        rule += ", with a small leak"
    base = [f"The whole {t}: \"{glossary[t]}\" — rule \"{rule}\"",
            f"Its parts to write ({len(keys)}):"]
    base += [f"  - part {s}: \"{glossary[s]}\"" for s, _ in keys]
    if feedback:
        base.append("\nREVISION FEEDBACK — a quality check flagged your "
                    "previous entries as follows; fix exactly this:\n"
                    + feedback)
    user, result, pending = "\n".join(base), {}, set(keys)
    for _attempt in range(2):
        out = client.structured(kind="constituent_texts",
                                schema=ChunkConstituentTexts,
                                system=system, user=user)
        got = {(x.source, x.target): x for x in out.constituents}
        bad = []
        for key in sorted(pending):
            x = got.get(key)
            n = len(_clause(x.text).split()) if x is not None else 0
            if x is None:
                bad.append(f"missing entry for {key}")
            elif not 4 <= n <= 40:
                bad.append(f"text for {key} is {n} words (want 8-30)")
            else:
                txt = _clause(x.text)
                result[key] = txt[0].upper() + txt[1:] + "."
        pending -= set(result)
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result
