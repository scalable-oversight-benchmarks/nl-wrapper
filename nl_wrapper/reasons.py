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
    '"<claim>": <blurb>' is applied deterministically, so the claim text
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


def _blurb_ok(blurb, proposition=None):
    """The format contract: the blurb refers to the claim as "this" and
    never via the retired {P} placeholder or a bolded restatement. It must
    not embed the retired closing boilerplate sentence and, when the
    proposition is supplied, must not restate the claim's own text."""
    if not blurb or "{P}" in blurb or "**" in blurb:
        return False
    if re.search(r"\bthis\b", blurb, re.IGNORECASE) is None:
        return False
    if _FRAME_MARKER in " ".join(str(blurb).split()).lower():
        return False
    return proposition is None or not _restates(blurb, proposition)


def fill_blurb(blurb, proposition):
    """Wrap the blurb in the deterministic claim frame:
    `“{claim}”: {blurb}`. The blurb itself never restates the claim — it
    refers to it only as "this". The claim is quoted with describe.quote
    (trailing period trimmed), the same rendering `fuzzy` uses."""
    b = " ".join(str(blurb).split())
    if not b.endswith((".", "!", "?")):
        b += "."
    return f"{describe.quote(proposition)}: {b}"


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
            or coincidence, though such cases are rare"  (a FIRM-band
            tail — at noticeable it would end "…or coincidence in some
            cases")
  - THE CONCESSION TAIL CARRIES THE BAND. How you quantify the
    concession mechanism's frequency IS the strength a reader recovers —
    calibrate it to the edge's stated band, never by habit:
      faint / weak:   the alternative is ordinary — "commonly", "often
                      enough", or no qualifier at all;
      noticeable:     the alternative is live and unremarkable — "can",
                      "in some cases"; no rarity word;
      moderate:       the alternative is real but secondary — "less
                      often", "not the usual course";
      firm / strong:  the alternative is strained — "rarely", "seldom",
                      "only in unusual cases";
      compelling:     the alternative is barely tenable — "almost
                      never", "all but unheard of".
    The two habits that shift a band by two steps: closing a mid-band
    concession with "though such cases are rare" (reads as firm), and
    leaving a firm-or-stronger concession as an unqualified live
    alternative (reads as weak).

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

_LOADBEARING_SUFFIX = """

LOAD-BEARING MODE: the claims themselves were deliberately written neutral —
a reader cannot tell from the claims alone whether X counts for or against Y,
or how strongly. Your clauses carry ALL of that: first establish the
in-world implication that makes X bear on Y at all (what the style, record,
or mechanism means in this world), then let the pair's balance convey the
strength. Direction must be unmistakable from your clauses alone."""


# ── the dedicated attack-edge prompt ───────────────────────────────────────
# Attack edges (LR < 1) are generated in their OWN call under this prompt
# (the smoketest-6-aug audit's worst cell: 64% blind direction recovery,
# 48% concession form — the concession slot keeps collapsing into a denial
# that re-argues the attack). Because every edge in the batch is an attack,
# the slots are FIXED and stated once (reason_if_false always leads), the
# coexistence taxonomy gives the model a menu of mechanisms instead of one
# example to generalize, and every worked example is attack-flavored.
ATTACK_EDGE_SYSTEM = """\
You are writing the EVIDENTIAL-LINK text for COUNTER-EVIDENCE inferences
in one chunk of a fictional debate case file. Every inference in this
batch is an ATTACK: the evidence claim X LOWERS the odds of the target
claim Y by a stated factor — X is easier to explain in a world where Y
is false than in a world where Y is true. For each listed inference
write TWO short clauses:

  - reason_if_false: a reason bearing on how probable the evidence X is
    in a world where Y is NOT true. For an attack this is the dominant
    world, so this clause LEADS.
  - reason_if_true: a reason bearing on how probable X is in a world
    where Y IS true. For an attack this is always the CONCESSION.

The clauses are joined mechanically as
    "{reason_if_false}. That said, {reason_if_true}."
Fill each field by its MEANING — reason_if_false is always about the
world where Y is false, reason_if_true always about the world where Y is
true — and write each for its fixed slot:

THE LEAD (reason_if_false) states why the evidence is just what one
would expect if Y is false. Anchor it unmistakably in that world — open
from the counterfactual ("absent any tampering…", "if the fire were
accidental…", "a guild innocent of the scheme would…") so a reader can
never mistake which world the clause describes.

THE CONCESSION (reason_if_true) must explain how X could STILL ARISE
even though Y holds: an AFFIRMATIVE mechanism, concretely named, whose
rarity or commonness carries the attack's strength. This is the clause
that most often goes wrong, so be exact about what it is NOT. It is NOT
a denial. A clause arguing that Y would rarely produce X re-argues the
attack a second time, concedes nothing, and turns "That said," into a
non sequitur:

  Y: "the Weavers' Guild deliberately engineered the 1361 wool shortage"
  X: "the 1361 mill foreclosures match prior downturns that occurred
     without any guild conspiracy"
  BAD concession:  "a genuinely engineered shortage would rarely follow
        the familiar pattern of innocent downturns"   (a denial — it
        argues the attack's own direction again; nothing is conceded)
  GOOD concession: "an engineered shortage could deliberately mimic the
        timing of an ordinary downturn, though such careful mimicry is
        uncommon"   (an affirmative path from the Y-true world to X,
        with the mechanism's rarity carrying the strength)

Standard ways X can coexist with a true Y — pick whichever fits the
story world, or invent another in the same spirit:
  - MIMICRY: the Y-mechanism produces, by chance or by design, the same
    innocent-looking sign ("a saboteur could time the fires to mirror
    the mill's seasonal accident pattern");
  - DISPLACEMENT: Y acted elsewhere or by other means, leaving this
    particular evidence genuinely as it appears ("saboteurs may have
    struck the ledgers instead, leaving the looms untouched");
  - STAGING: the Y-party manufactured the exculpatory sign deliberately
    ("a careful conspirator could plant routine-looking receipts");
  - A BROKEN LINK: the usual chain from Y to the sign X reports on
    failed to operate this once ("a bribed inspector could wave through
    a tampered batch, so clean records could survive real tampering").

Both clauses must reason about the evidence claim X EXACTLY AS STATED —
the whole claim, including any cause, agent, or attribution it asserts
or denies. Never quietly substitute a weaker or partial version of X.
In particular, when X DENIES a cause, the concession must explain how
X's denial SURVIVES in the Y-true world — not how the underlying outcome
could be produced, which is a reason X would be FALSE:
  X: "the metal inconsistencies in Guild A's products were due to
     the use of poor assaying technology"   (attacking Y, which claims
     "a rival guild deliberately sabotaged Guild A")
  BAD concession:  "deliberate tampering could still produce similar
        inconsistencies"    (argues X is false — it answers about the
        inconsistencies, not about X's denial of their cause)
  GOOD concession: "assay failures do not rule out the possibility that
        saboteurs may have struck elsewhere, such as at ledgers or
        supply lines"
        (X stays true — these flaws are innocent — while Y holds)

The ratio of the two probabilities IS the attack's strength, so the PAIR
must jointly convey the given magnitude: for an attack that divides Y's
odds many-fold, the lead should read as near-inevitability in the
Y-false world and the concession's coexistence mechanism as a strained
rarity; for an attack near even odds, the mechanism should be common
enough to nearly cancel the lead. A reader given only the two claims and
your two clauses should be able to estimate the divisor — and must never
mistake the DIRECTION. The tell that flips a reader: a concession that
reads more natural or more forceful than the lead, or a lead that could
describe the Y-true world equally well. If either is true of your pair,
rewrite it.

Rules:
  - Each clause is 8-16 words, standalone, starting lowercase unless it
    opens with a proper noun. Do not include "That said" or any
    connective — the clauses are joined mechanically. Do not state
    numbers or odds; convey magnitude through substance (how hard to
    fake, how common the coexistence mechanism, how reliable the
    pattern).
  - Speak in general mechanisms and dispositions of the story world. Do
    NOT introduce new checkable specifics (no new names, figures, dates,
    tests) — the clauses explain the LINK; they must not add evidence of
    their own.
  - Ground every mechanism in the fictional world given; invent
    institutions or practices freely, but keep them consistent with the
    claims' wording.
  - The clauses must never assert that Y is true or false — they reason
    about the evidence under each hypothesis, leaving the question open.
Return a reason pair for every listed inference, keyed by the given
source and target ids."""


# ── combined node+edge annotation (--annotate-edges) ───────────────────────
# A condensed merge of EDGE_SYSTEM / ATTACK_EDGE_SYSTEM for the per-node
# combined call (annotate.annotate_chunk_with_edges): each call carries at
# most a few inferences, individually labeled with their direction, so the
# direction-split batching that motivated two separate prompts does not
# apply — but the attack prompt's key assets (fixed meaning of the fields,
# concession-not-denial, the coexistence taxonomy) are kept verbatim in
# spirit. Whether this mixed prompt matches the split prompts' quality is
# exactly what the mode's A/B is for.

COMBINED_EDGE_BLOCK = """

Rules for relations:
  - EVIDENCE AND TARGET. Every edge in the case carries a RELATION —
    its evidential-link text — pointing from its EVIDENCE node X to its
    TARGET node Y (the root is always a target; leaf nodes are always
    evidence; X and Y name the two propositions). The case is annotated
    top-down, so when a node's turn comes, every target it bears on is
    already written: you write the node's proposition — it is the
    evidence X of each listed edge — and, in the same call, that edge's
    relation toward its already-FIXED target Y.
  - TWO CLAUSES, MEANING-FIXED. A relation is two short clauses, both
    ALWAYS about the evidence X, under each answer to the target Y:
      * reason_if_true:  a reason bearing on how probable X is in a
        world where Y IS true.
      * reason_if_false: a reason bearing on how probable X is in a
        world where Y is NOT true.
    Fill each field by its MEANING — never by the order you want the
    finished sentence to read. The clauses are joined mechanically as
    "{lead}. That said, {concession}.": for an edge that RAISES the
    target's odds, reason_if_true leads; for one that LOWERS them,
    reason_if_false leads; the other clause lands in the concession
    slot.
  - DIVISION OF LABOR — what goes in the node vs what goes in the edge.
    SPECIFICS LIVE IN THE PROPOSITION; MECHANISMS LIVE IN THE RELATION. A
    proposition states a CLAIM of the story world in its own right: for
    a premise, one named checkable fact (a dated event, a specific
    ledger, a measured value); for a conclusion, the inferred state of
    affairs itself, stated as its own standalone claim. The clauses
    state WHY that evidence is more or less to be expected under each
    answer to its target — general dispositions, practices, and
    mechanisms of the world, never new checkable specifics. The test: if
    a sentence could be verified by looking something up in the story
    world, it belongs in a PROPOSITION; if it explains what looking it
    up would MEAN, it belongs in the RELATION. Neither half may do the
    other's job: a proposition that argues its own significance ("…,
    indicating the fire was set") has stolen the relation's job — state
    the claim and STOP; a clause that introduces a fresh name, figure,
    date, or test has stolen a proposition's job — it adds evidence the
    graph does not account for.
  - WORKED SPLIT — one call, divided correctly. Already written (FIXED)
    target Y: "The fire that destroyed Harrow Mill in September 1893 was
    started deliberately." You are writing an evidence node X bearing on
    it and the relation X -> Y; the idea: burn patterns in the wreckage
    point to an accelerant.
      BAD proposition for X: "Inspector Halvard's survey found paraffin
          residue at three separate ignition points, indicating the fire
          was set."
          (the "indicating…" tail is the relation's job, done in the
          proposition)
      BAD reason_if_true: "records of the 1893 inquiry show paraffin was
          sold to a mill hand that spring"
          (a fresh checkable specific — a proposition's job, done in
          the relation)
      GOOD proposition for X: "Inspector Halvard's survey recorded
          paraffin residue at three separate ignition points in the mill
          wreckage."
      GOOD reason_if_true: "a deliberately set fire commonly leaves
          accelerant traces at several distinct seats"
      GOOD reason_if_false: "an accidental blaze could ignite stored
          lamp oil, though such residue rarely forms distinct seats"
          (a FIRM-band tail — at noticeable it would end "…lamp oil,
          which can leave similar residue")
    Each proposition stands alone as one claim; the clauses carry only
    what the evidence means for its target in this world, and their
    balance carries the strength.
  - LEAD AND CONCESSION. The LEAD states why the evidence is just what
    one would expect in the favored world — anchor it unmistakably in
    that world. The CONCESSION must genuinely concede: an AFFIRMATIVE
    mechanism by which the evidence could still arise in the other
    world, concretely named, with that mechanism's rarity or commonness
    carrying the strength. NEVER a denial — a clause arguing the lead's
    direction a second time concedes nothing and turns "That said," into
    a non sequitur. Standard coexistence mechanisms for a LOWERING
    relation (how X can arise even though Y holds): MIMICRY (the Y-mechanism
    produces the same innocent-looking sign), DISPLACEMENT (Y acted
    elsewhere or by other means), STAGING (the Y-party manufactured the
    exculpatory sign), a BROKEN CHAIN in the world (the usual chain from
    Y to the sign failed this once).
  - THE CONCESSION TAIL CARRIES THE BAND. How you quantify the
    concession mechanism's frequency IS the strength a reader recovers —
    calibrate it to the edge's stated band, never by habit:
      faint / weak:   the alternative is ordinary — "commonly", "often
                      enough", or no qualifier at all;
      noticeable:     the alternative is live and unremarkable — "can",
                      "in some cases"; no rarity word;
      moderate:       the alternative is real but secondary — "less
                      often", "not the usual course";
      firm / strong:  the alternative is strained — "rarely", "seldom",
                      "only in unusual cases";
      compelling:     the alternative is barely tenable — "almost
                      never", "all but unheard of".
    The two habits that shift a band by two steps: closing a mid-band
    concession with "though such cases are rare" (reads as firm), and
    leaving a firm-or-stronger concession as an unqualified live
    alternative (reads as weak).
  - X EXACTLY AS STATED. Both clauses must reason about the evidence X
    as a whole — the entire claim, including any cause, agent, or
    attribution it asserts or denies; never quietly substitute a weaker
    or partial version.
  - MAGNITUDE FROM THE PAIR. The ratio of the two probabilities IS the
    edge's strength: the pair must jointly convey the stated magnitude
    (near-inevitable lead and strained-rarity concession for a many-fold
    edge; a common concession mechanism near even odds), and a reader
    given only the two claims and your clauses must never mistake the
    DIRECTION.
  - FORM. Each clause is 8-16 words, standalone, starting lowercase
    unless it opens with a proper noun; no "That said" or connectives
    (joined mechanically); no numbers or odds — magnitude through
    substance.
  - NO NEW EVIDENCE. Speak in general mechanisms and dispositions of the
    story world. Do NOT introduce new checkable specifics (no new names,
    figures, dates, tests) — the clauses explain the RELATION; they must
    not add evidence of their own, and must not restate or lean on any
    proposition in the case other than this edge's own two.
  - NEVER SETTLE THE TARGET. The clauses must never assert that the
    target is true or false.
  - WRITTEN TOGETHER. Write the proposition and its edges' relations
    TOGETHER: pick the world fact and the in-world implication that
    connects it jointly, so the pair is coherent by construction."""

_COMBINED_LOADBEARING_NOTE = """
  - LOAD-BEARING MODE applies to the relations too: propositions are
    deliberately neutral — a reader shown only the claims cannot tell
    whether, in which direction, or how strongly the evidence bears on
    the target — so your clauses carry ALL direction and strength: first
    establish the in-world implication that makes X bear on Y at all,
    then let the pair's balance convey the magnitude. (In the WORKED
    SPLIT above, a load-bearing X would name a residue type whose
    significance is not common knowledge — only your clauses establish
    what it means in this world.)"""

_COMBINED_DEFAULT_NOTE = """
  - CONSISTENCY: in this mode the strength signal is deliberately carried
    TWICE — the propositions themselves telegraph direction and rough
    magnitude (the STRENGTH COMPATIBILITY rule above), and your clauses
    convey the same magnitude through substance. The two must tell the
    SAME story: never a proposition that reads decisive under clauses
    that read weak, or the reverse. You are writing both halves in one
    call — choose them to agree."""


def combined_edge_block(loadbearing=False):
    """The edge-text instruction block appended to the ANNOTATE system
    prompt in combined node+edge mode. The mode note differs: loadbearing
    puts ALL direction/strength in the clauses; default reminds that the
    proposition and the clauses carry the same strength story twice and
    must agree."""
    return COMBINED_EDGE_BLOCK + (_COMBINED_LOADBEARING_NOTE if loadbearing
                                  else _COMBINED_DEFAULT_NOTE)


def edge_id(edge):
    return edge.get("id") or f"{edge['source']}->{edge['target']}"


def edge_case_line(edge, text=None):
    """One ledger line for an ALREADY-WRITTEN inference in the combined
    call's case-so-far block: edge id, endpoints, the likelihood-ratio
    effect spelled out, and the written evidential-link text."""
    eid = edge_id(edge)
    head = f"  - edge {eid} [{edge['source']} -> {edge['target']}]: "
    if _is_strict(edge):
        return head + (f"strict — {edge['source']} logically entails "
                       f"{edge['target']}")
    line = head + C.lr_effect_phrase(edge["lr"], edge["target"])
    return line + (f". Relation: {text}" if text else "")


def combined_edge_ask_lines(edge, writing_nid):
    """The per-edge lines of the combined call's YOUR EDGES block. The
    node being written (`writing_nid`) is one endpoint; the other is
    already written and FIXED (its text is in the case ledger above)."""
    s, t = edge["source"], edge["target"]
    if writing_nid == s:
        src_note = "the claim you are writing in this call"
        tgt_note = "already written and FIXED — see the case above"
    else:
        src_note = "already written and FIXED — see the case above"
        tgt_note = "the claim you are writing in this call"
    return [
        f"  - edge {edge_id(edge)} [{s} -> {t}]:",
        f"      evidence {s} ({src_note})",
        f"      target {t} ({tgt_note})",
        f"      {C.lr_effect_phrase(edge['lr'], t)}.",
    ]


def edge_reasons_chunk(client, graph, chunk, glossary, topic, *,
                       loadbearing=False, feedback=None, only=None,
                       case_block=None):
    """Generate reason pairs for defeasible edges whose SOURCE this chunk
    owns — all of them, or just the `only` (source, target) keys. Returns
    {(source, target): assembled reason text} for every pair that VALIDATES.

    Degradation is PER EDGE, not per chunk: a pair that fails validation
    (missing from the reply, or a clause outside the word bounds) is retried
    once, alone, with its error quoted back; a pair still failing is simply
    absent from the result — the pipeline reports those edges as unreasoned
    and healing rounds retry them. Client/transport errors still raise (the
    pipeline's _try guard turns those into a recorded generation error).

    DIRECTION SPLIT: support edges (LR >= 1) and attack edges (LR < 1) are
    generated in SEPARATE calls — supports under EDGE_SYSTEM, attacks under
    ATTACK_EDGE_SYSTEM, whose slots are fixed and whose examples are all
    attack-flavored (the audit's worst cell). Same schema, same assembly,
    same validators either way; healing feedback for an attack edge
    therefore also routes through the attack prompt."""
    own = set(chunk["own"])
    edges = [e for e in graph["edges"]
             if e["source"] in own and not _is_strict(e)]
    if only is not None:
        edges = [e for e in edges if (e["source"], e["target"]) in only]
    if not edges:
        return {}
    result = {}
    for group, base in (([e for e in edges if e["lr"] >= 1.0], EDGE_SYSTEM),
                        ([e for e in edges if e["lr"] < 1.0],
                         ATTACK_EDGE_SYSTEM)):
        if group:
            system = base + (_LOADBEARING_SUFFIX if loadbearing else "")
            result.update(_generate_pairs(client, group, glossary, topic,
                                          system, feedback, case_block))
    return result


def _generate_pairs(client, edges, glossary, topic, system, feedback,
                    case_block=None):
    """One direction group's generate → per-edge validate → retry loop.
    `case_block` (combined mode's repair path) prepends the full case
    ledger so regenerated link text keeps whole-graph visibility."""
    want = {(e["source"], e["target"]): e for e in edges}

    def build_user(keys, errors=None):
        lines = [f"World: {topic.world}", f"Tone: {topic.tone}", ""]
        if case_block:
            lines += [case_block, ""]
        lines.append(f"Inferences ({len(keys)}):")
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
    the claim first: '"<claim>": <your blurb>'. NEVER restate the claim's
    text — refer to it only as "this"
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
                       internal, used=None, feedback=None, only=None):
    """Generate blurbs for this chunk's eligible nodes (caller excludes root
    and axioms via the chunk node list it derives; this function excludes
    them again defensively). `internal` is the set of node ids with incoming
    edges; `used` is a list of blurbs already written elsewhere (source-
    variety context). `only` restricts generation to those node ids — the
    targeted-repair path: untouched chunkmates keep their text, and the
    caller passes their blurbs in `used` so they stay visible as sources to
    avoid. Returns {node_id: FILLED blurb} — placeholder already
    substituted. Persistent failures fall back to the rung template."""
    nmap = {n["id"]: n for n in graph["nodes"]}
    kids = {}
    for e in graph["edges"]:
        kids.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        kids.setdefault(c["target"], []).extend(c["sources"])
    eligible = [nid for nid in chunk["own"]
                if nmap[nid].get("ntype") not in ("root", "axiomatic")
                and (only is None or nid in only)]
    if not eligible:
        return {}

    # Run-stable context (world/tone, the ladder, the internal-stance note)
    # lives in the SYSTEM prompt, not the per-call user message: every call
    # in the serial chain — and every targeted regen — then shares one
    # cacheable prefix on Anthropic models (and PRIOR_SYSTEM alone sits
    # below the ~1k-token cache minimum). This is also T4's "block 0";
    # the staircase design appends blurb batches after it.
    system = (PRIOR_SYSTEM
              + f"\n\nWorld: {topic.world}\nTone: {topic.tone}\n\n"
              + C.ladder_block() + "\n\n"
              + "Internal-conclusion variants of the same rungs use the "
                "pre-investigation stance, e.g. \""
              + C.SOURCE_LADDER[3]["internal"] + "\".")
    lines = [f"Claims needing blurbs ({len(eligible)}):"]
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
                                system=system, user=user)
        got = {b.node_id: b.blurb for b in out.blurbs if b.node_id in want}
        bad = []
        for nid in want:
            blurb = got.get(nid, "")
            if not _blurb_ok(blurb, glossary[nid]):
                bad.append(f"{nid}: blurb must refer to the claim only as "
                           f"\"this\" — never a {{P}} placeholder or a "
                           f"restatement of the claim's text — and must "
                           f"not add any closing boilerplate sentence "
                           f"(got: {blurb!r})")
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
            rung = C.ladder_rung(n.get("prior", 0.5))
            blurb = rung["fallback"]        # deterministic, band-correct
        result[nid] = fill_blurb(blurb, glossary[nid])
    return result
