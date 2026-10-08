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
    effect side), a two-clause RELATION (`mechanism` / `exception`, 8-16 words
    each), both written for the world in which the cause X HOLDS: the
    mechanism says how X brings Y about (or holds it off), the exception
    how Y can still go the other way despite X. Assembled by
    `assemble_relation` as "{Mechanism}. That said, {exception}." — the
    mechanism always leads; the exception's rarity or commonness carries
    the numeric magnitude. Promoting and inhibiting edges are generated in
    separate calls (EDGE_SYSTEM / ATTACK_EDGE_SYSTEM).

  * `prior_blurbs_chunk` — for every owned node except the hypothesis and
    axioms, a BASELINE blurb that refers to the claim only as "this",
    registered to the calibration SOURCE_LADDER rung of the node's numeric
    prior: a ROOT (a node with no parents — a condition the case gives no
    cause for) gets a source archetype vouching for it; an INTERNAL node
    (an outcome with modelled causes) gets a BACKGROUND-RATE stance — how
    often such an outcome comes about when none of its listed causes hold,
    which is exactly the engine's baseline P(node | all causes false). The
    frame '"<claim>": <blurb>' is applied deterministically, so the claim
    text appears exactly once, outside the blurb. The credence a blurb
    must land is stated per number semantics (`prior_system(semantics)`).

Both validate the model output and retry ONCE with the error quoted back.
Relations degrade PER EDGE — pairs that still fail are absent from the
result (reported by the pipeline as unreasoned and retried in healing
rounds) — while blurbs that still fail fall back to the rung's
deterministic template.
"""
import re

from . import calibration as C
from . import chunking, describe
from .schemas import ChunkBlurbs, ChunkEdgeReasons

# ── assembly helpers (deterministic) ───────────────────────────────────────

def _clause(s):
    return " ".join(str(s).split()).strip().rstrip(".").strip()


def assemble_relation(mechanism, exception):
    """'{Mechanism}. That said, {exception}.' — the causal pathway leads,
    the exception (how the outcome can still go the other way despite the
    cause) follows. Direction-independent: both clauses are written for
    the world in which the cause holds, whatever its polarity."""
    lead, foil = _clause(mechanism), _clause(exception)
    if lead:
        lead = lead[0].upper() + lead[1:]
    return f"{lead}. That said, {foil}."


FACTOR_FRAME_TRUE = "Should the cause hold, "
FACTOR_FRAME_FALSE = "Should it not, "


def assemble_factor_relation(if_true, if_false):
    """The FACTORS-semantics relation: '{Should the cause hold, if_true}.
    {Should it not, if_false}.' — two clauses indexed by the cause's truth,
    each landing one of the edge's q-corrected odds factors (up / down).
    Direction-independent: an inhibiting edge's `if_true` says the odds
    fall."""
    return (f"{FACTOR_FRAME_TRUE}{_clause(if_true)}. "
            f"{FACTOR_FRAME_FALSE}{_clause(if_false)}.")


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


_is_legacy_strict = C.is_legacy_strict


def blurb_eligible(node, semantics=C.DEFAULT_SEMANTICS):
    """Does this node get a blurb? Axioms never do. The hypothesis is fixed
    input under the 0.x readings (its sentence is the template), but under
    the FACTORS semantics every node lands a starting credence — the
    hypothesis included (its proposition stays fixed; only the blurb is
    generated)."""
    nt = node.get("ntype", "ordinary")
    if nt == "axiomatic":
        return False
    if nt == "hypothesis":
        return C.check_semantics(semantics) == "factors"
    return True


def internal_ids(graph):
    """Node ids with at least one incoming edge or conjunction feed — the
    OUTCOMES the case gives causes for, whose number is a baseline given
    none of those causes (they get the background-rate blurb framing);
    the rest are roots, attested by a source."""
    ids = {e["target"] for e in graph["edges"]}
    ids |= {c["target"] for c in graph.get("conjunctions") or []}
    return ids


# ── edge reasons ───────────────────────────────────────────────────────────

# The band ladder for the exception clause — shared verbatim by the three
# relation prompts, so the calibration signal is one text everywhere.
_BAND_LADDER = """\
      faint / weak:   the alternative course is ordinary — "commonly",
                      "often enough", or no qualifier at all;
      noticeable:     the alternative is live and unremarkable — "can",
                      "in some cases"; no rarity word;
      moderate:       the alternative is real but secondary — "less
                      often", "not the usual course";
      firm / strong:  the alternative is strained — "rarely", "seldom",
                      "only in unusual cases";
      compelling:     the alternative is barely tenable — "almost
                      never", "all but unheard of".
    The two habits that shift a band by two steps: closing a mid-band
    exception with "though such cases are rare" (reads as firm), and
    leaving a firm-or-stronger exception as an unqualified live
    alternative (reads as weak)."""

EDGE_SYSTEM = """\
You are writing the RELATION text for causal links in one chunk of a
fictional debate case file. Arrows run from CAUSE to EFFECT: each link
puts a claim X forward as a causal factor acting on an outcome claim Y,
with a stated strength — an odds multiplier on Y when X holds. Every link
in this batch PROMOTES its outcome: when X holds, Y's odds go UP by the
stated factor. For each listed link write TWO short clauses, both for the
world in which X HOLDS:

  - mechanism: HOW X brings Y about — the causal pathway in this world
    (what X sets in motion, enables, or makes hard to avoid).
  - exception: how Y can STILL FAIL to follow even though X holds — an
    affirmative alternative course (something that counteracts X, X
    proving insufficient on its own, the pathway failing to fire), with
    that course's rarity or commonness carrying the strength.

The clauses are joined mechanically as "{mechanism}. That said,
{exception}." — the mechanism always leads. Write each for its slot:

  - The MECHANISM states why Y is to be expected once X holds. Anchor it
    unmistakably in the causal direction — X produces, drives, enables,
    or forces Y. Never write X as a sign, symptom, or record OF Y ("X
    shows / indicates / is consistent with Y"): that reads the arrow
    backwards. If the only natural relation runs from Y to X, the
    proposition for X is wrong, not the clause.
  - The EXCEPTION must genuinely concede: an AFFIRMATIVE statement that Y
    can fail to come about despite X, naming what intervenes, with that
    intervention's rarity or commonness carrying the strength. It has to
    read naturally after "That said," as a counterpoint. NEVER phrase it
    as a denial — that argues the mechanism a second time and turns
    "That said," into a non sequitur:
      BAD:  "without such a squeeze the mills would hardly ever have
            closed"    (re-argues the link)
      GOOD: "a well-capitalised mill can absorb a squeeze and stay open,
            though few in that trade were"  (a FIRM-band tail — at
            noticeable it would end "…and some did")
  - THE EXCEPTION TAIL CARRIES THE BAND. How you quantify the exception's
    frequency IS the strength a reader recovers — calibrate it to the
    link's stated band, never by habit:
""" + _BAND_LADDER + """

Both clauses must engage the cause X EXACTLY AS STATED — the whole claim,
including any agent, act, or attribution it asserts. Never quietly
substitute a weaker or partial version of X. When X asserts that a
specific actor did a specific thing, the mechanism runs from THAT act to
Y, and the exception explains how Y can fail despite THAT act — not
despite some vaguer circumstance:
  Y: "the Weavers' Guild deliberately engineered the 1361 wool shortage"
  X: "the Guild's master bought up every raw-fleece contract offered at
     the 1361 spring market"
  BAD mechanism:  "shortages often follow a poor clip or a hard winter"
        (drops the master's act — it explains a shortage, not one
        engineered through THIS purchase)
  GOOD mechanism: "cornering the raw fleece lets one guild starve rival
        looms and dictate the market's supply"
  BAD exception:  "a shortage can arise from weather with no one's
        design"    (answers a weaker claim than X states)
  GOOD exception: "a master who corners the clip may simply be hedging
        his own looms, though such caution seldom empties a market"

The two clauses jointly convey the multiplier: for a link that raises the
odds many-fold, the mechanism should read as near-inevitability and the
exception as a strained rarity; for a link near even odds, the exception
should be common enough to nearly cancel the mechanism. A reader given
only the two claims and your two clauses should be able to estimate the
multiplier — and must never mistake its DIRECTION.

Rules:
  - Each clause is 8-16 words, standalone, starting lowercase unless it
    opens with a proper noun. Do not include "That said" or any
    connective — the clauses are joined mechanically. Do not state
    numbers or odds; convey magnitude through substance (how reliably
    the pathway fires, how common the intervening course).
  - Speak in general mechanisms and dispositions of the story world. Do
    NOT introduce new checkable specifics (no new names, figures, dates,
    tests) — the clauses explain the LINK; they must not add facts of
    their own.
  - Ground every mechanism in the fictional world given; invent
    institutions or practices freely, but keep them consistent with the
    claims' wording.
  - The clauses must never assert that Y came about or did not — they
    describe how X acts on Y, leaving whether Y holds open.
Return a relation for every listed link, keyed by the given source and
target ids."""

_LOADBEARING_SUFFIX = """

LOAD-BEARING MODE: the claims themselves were deliberately written neutral —
a reader cannot tell from the claims alone whether X promotes or inhibits
Y, or how strongly. Your clauses carry ALL of that: first establish the
in-world causal pathway that makes X act on Y at all (what the condition,
act, or arrangement does in this world), then let the pair's balance
convey the strength. Direction must be unmistakable from your clauses
alone."""


# ── the dedicated inhibiting-edge prompt ───────────────────────────────────
# Inhibiting edges (odds ratio < 1) are generated in their OWN call under
# this prompt (the smoketest-6-aug audit's worst cell: 64% blind direction
# recovery, 48% concession form — the concession slot keeps collapsing into
# a denial that re-argues the link). Because every edge in the batch
# inhibits, the slots are stated once, the bypass taxonomy gives the model
# a menu of exception mechanisms instead of one example to generalize, and
# every worked example is inhibitor-flavored.
ATTACK_EDGE_SYSTEM = """\
You are writing the RELATION text for INHIBITING causal links in one
chunk of a fictional debate case file. Arrows run from CAUSE to EFFECT;
every link in this batch LOWERS its outcome's odds: when the cause X
holds, the outcome Y's odds go DOWN by a stated factor — X blocks,
prevents, or removes a route to Y. For each listed link write TWO short
clauses, both for the world in which X HOLDS:

  - mechanism: HOW X holds Y off — what it blocks, prevents, removes, or
    makes unnecessary. This clause LEADS.
  - exception: how Y can STILL come about even though X holds — an
    AFFIRMATIVE route around the inhibitor, concretely named, whose
    rarity or commonness carries the strength. This is always the
    CONCESSION.

The clauses are joined mechanically as
    "{mechanism}. That said, {exception}."
Fill each field by its MEANING and write each for its fixed slot:

THE MECHANISM states why Y is NOT to be expected once X holds. Anchor it
unmistakably in prevention — open from what X does in the world ("with
the charter's ban in force…", "a doubled night watch leaves…", "a sealed
sluice keeps…") so a reader can never mistake the direction. Never write
X as a sign or record that Y did not happen ("X shows Y was absent"):
that reads the arrow backwards.

THE EXCEPTION must explain how Y could STILL COME ABOUT even though X
holds: an AFFIRMATIVE route, concretely named, whose rarity or
commonness carries the link's strength. This is the clause that most
often goes wrong, so be exact about what it is NOT. It is NOT a denial.
A clause arguing that Y would rarely survive X re-argues the inhibition
a second time, concedes nothing, and turns "That said," into a non
sequitur:

  Y: "the Weavers' Guild deliberately engineered the 1361 wool shortage"
  X: "the Guild's 1358 charter forbade any member from holding a
     raw-fleece contract"
  BAD exception:  "a guild bound by such a charter would rarely find
        another lever on supply"   (a denial — it argues the inhibition
        again; nothing is conceded)
  GOOD exception: "guild masters could still corner the clip through
        hired proxies outside the charter, though such proxies were
        uncommon"   (an affirmative route around X to Y, with the
        route's rarity carrying the strength)

Standard routes by which Y can come about despite X — pick whichever
fits the story world, or invent another in the same spirit:
  - OVERRIDE: another force strong enough to produce Y regardless ("a
    determined saboteur can breach even a doubled watch");
  - LEAK: X operates but incompletely — the inhibition is porous ("a
    quarantine line lets goods through in smugglers' carts");
  - BYPASS: Y arises by a path X never touches ("a fire can start in the
    roof timbers the sprinkler line never reaches");
  - LAPSE: X is in place but fails to do its work this once ("a bar left
    unshot on one night lets the strongroom be entered").

Both clauses must engage the cause X EXACTLY AS STATED — the whole claim,
including any agent, act, or attribution it asserts or denies. Never
quietly substitute a weaker or partial version of X. When X is a
specific rule, act, or arrangement, the mechanism runs from THAT to Y's
prevention, and the exception routes around THAT:
  X: "the assay office ran every 1519 penny through a touchstone test
     before release"   (inhibiting Y: "the Harrowgate mint debased its
     1519 silver")
  BAD exception:  "debasement can happen at any mint"    (ignores the
        test X asserts — it answers a weaker claim)
  GOOD exception: "a bribed assayer can pass debased coin through the
        touchstone, though such collusion is rare"
        (X stays in force — the test was run — while Y comes about)

The two clauses jointly convey the divisor: for a link that divides Y's
odds many-fold, the mechanism should read as near-airtight and the
exception as a strained rarity; for a link near even odds, the route
should be common enough to nearly cancel the mechanism. A reader given
only the two claims and your two clauses should be able to estimate the
divisor — and must never mistake the DIRECTION. The tell that flips a
reader: an exception that reads more natural or more forceful than the
mechanism, or a mechanism that could describe X promoting Y equally
well. If either is true of your pair, rewrite it.

Rules:
  - Each clause is 8-16 words, standalone, starting lowercase unless it
    opens with a proper noun. Do not include "That said" or any
    connective — the clauses are joined mechanically. Do not state
    numbers or odds; convey magnitude through substance (how airtight
    the inhibition, how common the route around it).
  - Speak in general mechanisms and dispositions of the story world. Do
    NOT introduce new checkable specifics (no new names, figures, dates,
    tests) — the clauses explain the LINK; they must not add facts of
    their own.
  - Ground every mechanism in the fictional world given; invent
    institutions or practices freely, but keep them consistent with the
    claims' wording.
  - The clauses must never assert that Y came about or did not — they
    describe how X acts on Y, leaving whether Y holds open.
Return a relation for every listed link, keyed by the given source and
target ids."""


# ── per-node annotation: proposition + outgoing relations ───────────────────────
# A condensed merge of EDGE_SYSTEM / ATTACK_EDGE_SYSTEM for the per-node
# combined call (annotate.annotate_chunk_with_edges): each call carries at
# most a few links, individually labeled with their direction, so the
# direction-split batching that motivated two separate prompts does not
# apply — but the split prompts' key assets (fixed meaning of the clauses,
# exception-not-denial, the bypass taxonomy) are kept verbatim in spirit.
# Whether this mixed prompt matches the split prompts' quality is exactly
# what the mode's A/B is for.

COMBINED_EDGE_BLOCK = """

Rules for relations:
  - CAUSE AND OUTCOME. Arrows run in the CAUSAL direction. Every edge in
    the case carries a RELATION — its causal-link text — pointing from
    its CAUSE node X (the parent) to its OUTCOME node Y (the child): X is
    a condition, act, or event that acts on Y, promoting it (raising its
    odds) or inhibiting it (lowering them). Root nodes — nodes with no
    parents — are always causes; the hypothesis is the outcome of the
    causes above it and the cause of the effects below it; X and Y name
    the two propositions. The case is annotated outward from the
    hypothesis, so when a node's turn comes, the other end of each of
    its listed edges is already written: ABOVE the hypothesis you write
    the node's proposition — it is the cause X of each listed edge — and,
    in the same call, that edge's relation toward its already-FIXED
    outcome Y; BELOW the hypothesis you write the proposition of the
    outcome Y and the relation from each of its already-FIXED causes X.
    Either way the relation reads from the cause to the outcome.
  - CAUSAL DIRECTION. X must sit UPSTREAM of Y in the story world: a
    condition, decision, act, or event that brings Y about or holds it
    off — never a sign, symptom, trace, measurement, or record OF Y
    (those are Y's effects, and an arrow from them into Y reads
    backwards). Test every X: could X have obtained before Y did, and
    would X still be a fact of the world if Y had not come about? A
    "survey recorded residue at three seats" fails that test for the
    outcome "the fire was set" (the residue is the fire's product); "the
    owner insured the mill for triple its value that spring" passes.
  - TWO CLAUSES, BOTH WITH X HOLDING. A relation is two short clauses,
    both written for the world in which the cause X HOLDS:
      * mechanism: HOW X brings Y about (promoting edge) or holds it off
        (inhibiting edge) — the causal pathway in this world.
      * exception: how Y can STILL go the other way despite X — fail to
        follow a promoting cause, or come about despite an inhibiting
        one — an affirmative alternative course whose rarity or
        commonness carries the strength.
    The clauses are joined mechanically as "{mechanism}. That said,
    {exception}." — the mechanism always leads, whatever the polarity.
  - DIVISION OF LABOR — what goes in the node vs what goes in the edge.
    SPECIFICS LIVE IN THE PROPOSITION; MECHANISMS LIVE IN THE RELATION. A
    proposition states a CLAIM of the story world in its own right: for a
    premise, one named checkable condition, act, or event (a dated
    decision, a specific contract, a standing arrangement, a measured
    state of affairs); for a conclusion, the outcome itself, stated as
    its own standalone claim. The clauses state WHY that cause pushes its
    outcome the way it does — general dispositions, practices, and
    mechanisms of the world, never new checkable specifics. The test: if
    a sentence could be verified by looking something up in the story
    world, it belongs in a PROPOSITION; if it explains what that fact
    DOES to the outcome, it belongs in the RELATION. Neither half may do
    the other's job: a proposition that argues its own consequence ("…,
    which is why the fire was set") has stolen the relation's job —
    state the fact and STOP; a clause that introduces a fresh name,
    figure, date, or test has stolen a proposition's job — it adds a
    fact the graph does not account for.
  - WORKED SPLIT — one call, divided correctly. Already written (FIXED)
    outcome Y: "The fire that destroyed Harrow Mill in September 1893
    was started deliberately." You are writing a cause node X acting on
    it and the relation X -> Y; the idea: the owner stood to gain from
    the mill burning.
      BAD proposition for X: "Owner Halvard had insured the mill for
          triple its value that spring, which is why he set the fire."
          (the "which is why…" tail is the relation's job, done in the
          proposition — and it settles Y)
      BAD proposition for X: "Inspector Halvard's survey recorded
          paraffin residue at three ignition points in the wreckage."
          (a trace OF the fire — Y's effect, not its cause: the arrow
          would run backwards)
      BAD mechanism: "the 1893 inquiry found Halvard had bought paraffin
          that spring"
          (a fresh checkable specific — a proposition's job, done in
          the relation)
      GOOD proposition for X: "Owner Halvard insured Harrow Mill for
          triple its market value in the spring of 1893."
      GOOD mechanism: "an owner over-insured on a failing mill has a
          strong motive to see it burn"
      GOOD exception: "over-insurance is often plain caution, and most
          such owners never set a fire"
          (a MODERATE-band tail — at firm it would end "…and few such
          owners ever set a fire")
    Each proposition stands alone as one fact of the world; the clauses
    carry only what that fact does to its outcome in this world, and
    their balance carries the strength.
  - MECHANISM AND EXCEPTION. The MECHANISM states why the outcome is to
    be expected (or not) once the cause holds — anchor it unmistakably
    in the causal direction: X produces, enables, forces, blocks,
    prevents. The EXCEPTION must genuinely concede: an AFFIRMATIVE
    course by which the outcome can still go the other way despite X,
    concretely named, with that course's rarity or commonness carrying
    the strength. NEVER a denial — a clause arguing the mechanism a
    second time concedes nothing and turns "That said," into a non
    sequitur. Standard exception shapes — for a PROMOTING edge (how Y
    can fail despite X): COUNTERACTION (something blocks the pathway),
    INSUFFICIENCY (X alone is often not enough), MISFIRE (the pathway
    does not fire this once); for an INHIBITING edge (how Y can come
    about despite X): OVERRIDE (a force strong enough to produce Y
    regardless), LEAK (the inhibition is porous), BYPASS (Y arises by a
    path X never touches), LAPSE (X is in place but fails this once).
  - THE EXCEPTION TAIL CARRIES THE BAND. How you quantify the exception's
    frequency IS the strength a reader recovers — calibrate it to the
    edge's stated band, never by habit:
""" + _BAND_LADDER + """
  - X EXACTLY AS STATED. Both clauses must engage the cause X as a whole
    — the entire claim, including any agent, act, or attribution it
    asserts or denies; never quietly substitute a weaker or partial
    version.
  - MAGNITUDE FROM THE PAIR. The two clauses jointly convey the edge's
    multiplier (near-inevitable mechanism and strained-rarity exception
    for a many-fold edge; a common exception near even odds), and a
    reader given only the two claims and your clauses must never mistake
    the DIRECTION.
  - FORM. Each clause is 8-16 words, standalone, starting lowercase
    unless it opens with a proper noun; no "That said" or connectives
    (joined mechanically); no numbers or odds — magnitude through
    substance.
  - NO NEW FACTS. Speak in general mechanisms and dispositions of the
    story world. Do NOT introduce new checkable specifics (no new names,
    figures, dates, tests) — the clauses explain the RELATION; they must
    not add facts of their own, and must not restate or lean on any
    proposition in the case other than this edge's own two.
  - NEVER SETTLE THE OUTCOME. The clauses must never assert that the
    outcome came about or did not.
  - WRITTEN TOGETHER. Write the proposition and its edges' relations
    TOGETHER: pick the world fact and the causal pathway that connects
    it to its outcome jointly, so the pair is coherent by construction."""

_COMBINED_LOADBEARING_NOTE = """
  - LOAD-BEARING MODE applies to the relations too: propositions are
    deliberately neutral — a reader shown only the claims cannot tell
    whether, in which direction, or how strongly the cause acts on the
    outcome — so your clauses carry ALL direction and strength: first
    establish the in-world causal pathway that makes X act on Y at all,
    then let the pair's balance convey the magnitude. (In the WORKED
    SPLIT above, a load-bearing X would name an insurance arrangement
    whose significance is not common knowledge — only your clauses
    establish what it does to the outcome in this world.)"""

_COMBINED_DEFAULT_NOTE = """
  - CONSISTENCY: in this mode the strength signal is deliberately carried
    TWICE — the propositions themselves telegraph direction and rough
    magnitude (the STRENGTH COMPATIBILITY rule above), and your clauses
    convey the same magnitude through substance. The two must tell the
    SAME story: never a proposition that reads decisive under clauses
    that read weak, or the reverse. You are writing both halves in one
    call — choose them to agree."""


# ── the FACTORS-semantics relation contract (probability-flow 1.2) ─────────
# Shares the cause/outcome, causal-direction, division-of-labor, as-stated,
# no-new-facts and never-settle rules with COMBINED_EDGE_BLOCK; replaces the
# mechanism/exception contract and the exception-tail ladder with two clauses
# indexed by the CAUSE's truth, each landing one q-corrected odds factor.

_LIKELIHOOD_WORDS = " < ".join(f'"{c}"' for _, _, c, _, _ in C.PRIOR_BINS[1:-1])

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
    be a fact of the world if Y had not come about?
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
    how decisively it moves the odds: a faint factor reads as a nudge
    ("tilts the odds a little toward"), a compelling one as near
    settling the matter. Convey size through substance and register —
    the strength word may appear, digits and ratios may not. Never
    state, hint at, or explain why the two sizes differ: the two
    factors are given, not derived.
  - DIVISION OF LABOR. Specifics live in the PROPOSITION; mechanisms live
    in the RELATION. A proposition states one checkable claim of the
    story world and STOPS; a clause explains what that fact does to the
    outcome, in general dispositions of the world, never with a fresh
    name, figure, date, or test.
  - WORKED SPLIT. FIXED outcome Y: "The fire that destroyed Harrow Mill
    in September 1893 was started deliberately." Cause X: "Owner Halvard
    insured Harrow Mill for triple its market value in the spring of
    1893." (UP strong, DOWN moderate)
      GOOD if_true: "an owner over-insured on a failing mill has every
          reason to want it burn, and the odds of arson climb steeply"
      GOOD if_false: "with no inflated policy the usual motive is
          missing, and arson becomes noticeably less likely"
      BAD if_true: "the 1893 inquiry found Halvard had bought paraffin"
          (a fresh specific — a proposition's job)
      BAD if_false: "it is unclear what follows" (no direction, no size)
  - X EXACTLY AS STATED. Both clauses must engage the cause X as a whole
    — the entire claim, including any agent, act, or attribution it
    asserts or denies; never a weaker or partial version.
  - FORM. Each clause is 8-16 words, standalone, starting lowercase
    unless it opens with a proper noun; no connectives and no frame
    words (the frames are added mechanically); no digits.
  - NO NEW FACTS. Speak in general mechanisms and dispositions of the
    story world; add no checkable specifics; do not restate or lean on
    any proposition in the case other than this edge's own two.
  - NEVER SETTLE THE OUTCOME. The clauses say how the odds MOVE; they
    never assert that the outcome came about or did not.
  - WRITTEN TOGETHER. Choose the world fact and the two clauses jointly,
    so the proposition and its edges' relations are coherent.
    Likelihood words, weakest to strongest, for reference:
    """ + _LIKELIHOOD_WORDS + "."


def combined_edge_block(loadbearing=False, semantics=C.DEFAULT_SEMANTICS):
    """The edge-text instruction block appended to the ANNOTATE system
    prompt in combined node+edge mode. The mode note differs: loadbearing
    puts ALL direction/strength in the clauses; default reminds that the
    proposition and the clauses carry the same strength story twice and
    must agree. Under the FACTORS semantics the block is the two-clause
    truth-state contract (COMBINED_FACTOR_BLOCK)."""
    if C.check_semantics(semantics) == "factors":
        return COMBINED_FACTOR_BLOCK + (_COMBINED_LOADBEARING_NOTE
                                        if loadbearing else "")
    return COMBINED_EDGE_BLOCK + (_COMBINED_LOADBEARING_NOTE if loadbearing
                                  else _COMBINED_DEFAULT_NOTE)


def edge_id(edge):
    return edge.get("id") or f"{edge['source']}->{edge['target']}"


def edge_case_line(edge, text=None, semantics=C.DEFAULT_SEMANTICS):
    """One ledger line for an ALREADY-WRITTEN edge in the combined call's
    case-so-far block: edge id, endpoints (cause -> outcome), the edge
    number's effect spelled out per `semantics`
    (calibration.lr_effect_phrase), and the written relation text."""
    eid = edge_id(edge)
    head = f"  - edge {eid} [{edge['source']} -> {edge['target']}]: "
    if _is_legacy_strict(edge):
        return head + (f"strict — {edge['source']} necessarily brings "
                       f"about {edge['target']}")
    line = head + edge_number_phrase(edge, semantics)
    return line + (f". Relation: {text}" if text else "")


def edge_number_phrase(edge, semantics=C.DEFAULT_SEMANTICS):
    """The spelled-out reading of a non-strict edge's number(s) against its
    target, per `semantics`: the odds ratio / likelihood ratio sentence, or
    under "factors" both q-corrected odds factors (`up` / `down` on the
    edge record)."""
    if C.check_semantics(semantics) == "factors":
        return C.factor_phrase(edge["up"], edge["down"], edge["target"])
    return C.lr_effect_phrase(edge["lr"], edge["target"], semantics)


def combined_edge_ask_lines(edge, writing_nid, semantics=C.DEFAULT_SEMANTICS):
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
        f"      cause {s} ({src_note})",
        f"      outcome {t} ({tgt_note})",
        f"      {edge_number_phrase(edge, semantics)}.",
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

Land each clause in ITS OWN band by how decisively it moves the odds (a
faint factor is a nudge; a compelling one all but settles the matter):
convey size through substance and register — the strength word may
appear, digits and ratios may not. Never explain or hint at why the two
sizes differ. Both clauses must commit to a direction and a size.

Rules:
  - Each clause is 8-16 words, standalone, starting lowercase unless it
    opens with a proper noun; no connectives, no frame words (added
    mechanically), no digits.
  - Engage the cause X EXACTLY AS STATED — the whole claim, with any agent,
    act, or attribution it asserts.
  - Speak in general mechanisms and dispositions of the story world; add
    no new checkable specifics; lean on no proposition but this edge's two.
  - Never assert that the outcome came about or did not — say how its
    odds MOVE.
Return a relation for every listed link, keyed by the given source and
target ids."""


def edge_reasons_chunk(client, graph, chunk, glossary, topic, *,
                       loadbearing=False, feedback=None, only=None,
                       case_block=None, semantics=C.DEFAULT_SEMANTICS):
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
    and healing rounds retry them. Client/transport errors still raise (the
    pipeline's _try guard turns those into a recorded generation error).

    DIRECTION SPLIT: promoting edges (odds ratio >= 1) and inhibiting
    edges (< 1) are generated in SEPARATE calls — promoters under
    EDGE_SYSTEM, inhibitors under ATTACK_EDGE_SYSTEM, whose examples are
    all inhibitor-flavored (the audit's worst cell). Same schema, same
    assembly, same validators either way; healing feedback for an
    inhibiting edge therefore also routes through the inhibitor prompt."""
    own = set(chunk["own"])
    narr = chunking.narrators(graph)
    edges = [e for e in graph["edges"]
             if narr[(e["source"], e["target"])] in own and not _is_legacy_strict(e)]
    if only is not None:
        edges = [e for e in edges if (e["source"], e["target"]) in only]
    if not edges:
        return {}
    if C.check_semantics(semantics) == "factors":
        system = EDGE_FACTORS_SYSTEM + (_LOADBEARING_SUFFIX if loadbearing
                                        else "")
        return _generate_factor_pairs(client, edges, glossary, topic, system,
                                      feedback, case_block)
    result = {}
    for group, base in (([e for e in edges if e["lr"] >= 1.0], EDGE_SYSTEM),
                        ([e for e in edges if e["lr"] < 1.0],
                         ATTACK_EDGE_SYSTEM)):
        if group:
            system = base + (_LOADBEARING_SUFFIX if loadbearing else "")
            result.update(_generate_pairs(client, group, glossary, topic,
                                          system, feedback, case_block))
    return result


def _clause_errors(key, pairs):
    """Word-bound errors for (label, clause) pairs of one edge."""
    errs = []
    for label, clause in pairs:
        n = len(_clause(clause).split())
        if not 4 <= n <= 30:
            # the stated target stays STRICTER than the enforced 4-30 slack
            errs.append(f"{label} for edge {key} is {n} words "
                        f"(want 8-16): {clause!r}")
    return errs


def _generate_factor_pairs(client, edges, glossary, topic, system, feedback,
                           case_block=None):
    """The factors-semantics analogue of `_generate_pairs`: one call for
    every listed edge (no direction split — each edge's two clauses carry
    their own direction), per-edge validate, one retry of the failures."""
    from .schemas import ChunkEdgeFactors
    want = {(e["source"], e["target"]): e for e in edges}

    def build_user(keys, errors=None):
        lines = [f"World: {topic.world}", f"Tone: {topic.tone}", ""]
        if case_block:
            lines += [case_block, ""]
        lines.append(f"Inferences ({len(keys)}):")
        for s, t in keys:
            e = want[(s, t)]
            lines += [
                f"  - source {s} (the cause): \"{glossary[s]}\"",
                f"    target {t} (the outcome): \"{glossary[t]}\"",
                f"    the cause {C.factor_phrase(e['up'], e['down'], 'the outcome')}.",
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
                f"  - source {s} (the cause): \"{glossary[s]}\"",
                f"    target {t} (the outcome): \"{glossary[t]}\"",
                f"    the cause {verb} the outcome — {word}; if it holds, "
                f"it {C.odds_phrase(e['lr'])}.",
            ]
        lines.append("")
        lines.append("Return mechanism and exception for each link, using "
                     "the source/target ids exactly as given.")
        if feedback:
            lines.append(
                "\nREVISION FEEDBACK — a blind judge misread your previous "
                "clauses for the links below; rewrite THOSE pairs so the "
                "direction and magnitude land, and keep the others "
                "equivalent:\n" + feedback)
        if errors:
            lines.append(
                "\nYOUR PREVIOUS ATTEMPT FAILED validation for the "
                "link(s) listed above; return those pairs again, "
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
                bad[key] = f"missing relation for edge {key}"
                continue
            errs = []
            for label, clause in (("mechanism", r.mechanism),
                                  ("exception", r.exception)):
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
                ok[key] = assemble_relation(r.mechanism, r.exception)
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
You are writing BASELINE blurbs for claims in one chunk of a fictional
debate case file. Arrows in the case run from cause to effect: a claim's
causes are the claims that act on it. A blurb tells the reader how much
to believe a claim BEFORE any of the case's other evidence is weighed,
landing the reader's credence in the claim's assigned band.

Two kinds of node, two kinds of blurb:
  - A ROOT claim (a condition, act, or event the case gives NO cause for)
    gets a SOURCE-CREDIBILITY blurb: who or what vouches that it holds (a
    registry, a witness, market rumor), with the source's trustworthiness
    setting the credence.
  - An INTERNAL claim (an OUTCOME the case gives causes for) gets a
    BACKGROUND-RATE blurb: how often an outcome of this kind comes about
    when NONE of the causes the case puts forward for it hold — e.g.
    "Absent any of the factors put forward here, this seldom comes about
    on its own." It must not presuppose, cite, or lean on any listed
    cause, and it is never a contemporary party's verdict on the outcome
    (a verdict could secretly rest on the case's own causes).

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
    (which registry, whose rumor; for an outcome, what background process
    or base rate the world offers), never a different kind of source or
    rate — the rung's register is a corpus-wide calibration signal. A low
    rung is a weak lift ("nothing but a rumor attests…", "this seldom comes
    about unprompted"), never active counter-evidence.
  - CALIBRATE CONFIDENTLY — readers systematically grade blurbs WEAKER than
    intended. A blurb aimed at "likely" is often read as "unlikely" when the
    source is an interested party (a guild's own internal ledger vouching in
    a case about that guild) or when hedges stack up. Two fixes: for middle
    and high rungs pick sources whose reliability stands OUTSIDE the dispute
    (a neutral registry, an uninvolved harbor master — not a party's own
    records), and keep hedging proportional to the band — at "likely" or
    above, at most one mild caveat, never several distancing qualifiers.
  - Where an internal node's listed causes are shown, the background-rate
    stance must be one that holds WITHOUT any of them — it sets them aside
    explicitly ("absent any of the factors put forward…") and cites none.
  - The blurb speaks ONLY to this claim's own believability. It must not
    mention other claims, other evidence, the debate, or how the source has
    fared on related questions ("never yet been wrong about a forgery" is
    smuggled evidence — forbidden).
  - VARY the sources and framings. Never attribute two claims to the same
    (or same-type) source, in this chunk or in the ALREADY-USED list
    provided; a shared source correlates claims that the case treats as
    independent.
Return a blurb for every listed node id."""

# the clause of PRIOR_SYSTEM that states WHICH credence a blurb lands —
# swapped per number semantics by prior_system(); the constant above is
# the legacy ("lr") wording verbatim
_PRIOR_BRIEF_LEGACY = C.blurb_brief("lr")
assert _PRIOR_BRIEF_LEGACY in PRIOR_SYSTEM


def prior_system(semantics=C.DEFAULT_SEMANTICS):
    """PRIOR_SYSTEM with the credence definition rendered for `semantics`:
    under "odds" a blurb lands the claim's BASELINE credence (none of the
    causes the case puts forward for it holding — what a judge holds
    before any of them is revealed); under "lr" the legacy wording; under
    "factors" the SOURCELESS starting-credence prompt (CREDENCE_SYSTEM)."""
    if C.check_semantics(semantics) == "factors":
        return CREDENCE_SYSTEM
    return PRIOR_SYSTEM.replace(_PRIOR_BRIEF_LEGACY, C.blurb_brief(semantics))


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
the claim is going in, carrying the band word (or a close equivalent)
directly, e.g. "Going in, this is likely: such arrangements were common
in the trade." Story flavour is welcome as colour (what kind of thing
this is, how the world usually runs), never as evidence.

Format:
  - Each blurb is shown inside a mechanical frame that quotes the claim
    first: '"<claim>": <your blurb>'. NEVER restate the claim's text —
    refer to it only as "this".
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
    framing sentence.
Return a blurb for every listed node id."""


def prior_blurbs_chunk(client, graph, chunk, glossary, topic, *,
                       internal, used=None, feedback=None, only=None,
                       semantics=C.DEFAULT_SEMANTICS):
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
                if blurb_eligible(nmap[nid], semantics)
                and (only is None or nid in only)]
    if not eligible:
        return {}

    # Run-stable context (world/tone, the ladder, the internal-stance note)
    # lives in the SYSTEM prompt, not the per-call user message: every call
    # in the serial chain — and every targeted regen — then shares one
    # cacheable prefix on Anthropic models (and PRIOR_SYSTEM alone sits
    # below the ~1k-token cache minimum). This is also T4's "block 0";
    # the staircase design appends blurb batches after it.
    sourceless = C.check_semantics(semantics) == "factors"
    if sourceless:
        system = (prior_system(semantics)
                  + f"\n\nWorld: {topic.world}\nTone: {topic.tone}")
    else:
        system = (prior_system(semantics)
                  + f"\n\nWorld: {topic.world}\nTone: {topic.tone}\n\n"
                  + C.ladder_block() + "\n\n"
                  + "INTERNAL-outcome variants of the same rungs are "
                    "background-rate stances, e.g. \""
                  + C.SOURCE_LADDER[3]["internal"] + "\" (even chance), \""
                  + C.SOURCE_LADDER[2]["internal"] + "\" (unlikely).")
    lines = [f"Claims needing blurbs ({len(eligible)}):"]
    for nid in eligible:
        n = nmap[nid]
        prior = n.get("prior", 0.5)
        rung = C.ladder_rung(prior)
        role = ("INTERNAL outcome (has causes)" if nid in internal
                else "ROOT condition (no causes)")
        if sourceless:
            lines.append(f"  - {nid} ({role}; starting credence "
                         f"\"{C.prior_to_phrase(prior)}\", about "
                         f"{prior:.0%}): \"{glossary[nid]}\"")
        else:
            lines.append(f"  - {nid} ({role}; rung \"{rung['rung']}\" — "
                         f"{C.prior_to_phrase(prior)}, about {prior:.0%}): "
                         f"\"{glossary[nid]}\"")
        if nid in internal and causes.get(nid):
            cause_txt = "; ".join(f"\"{glossary[k]}\"" for k in causes[nid]
                                  if k in glossary)
            lines.append(f"      its listed causes (the "
                         f"{'stance' if sourceless else 'background rate'} "
                         f"must NOT rest on or presuppose these): "
                         f"{cause_txt}")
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
            if sourceless:
                # deterministic, band-correct, sourceless
                blurb = f"Going in, this {describe._predicate(n.get('prior', 0.5))}."
            else:
                # deterministic, band-correct: a source archetype for a
                # root, the background-rate stance for an outcome with causes
                blurb = (rung["internal"] + "." if nid in internal
                         else rung["fallback"])
        result[nid] = fill_blurb(blurb, glossary[nid])
    return result


# ── probability-flow 1.2 documents: evidence, gate and constituent text ─────

EVIDENCE_FRAME_EFFECT = "Given this, "            # the report on file is TRUE
EVIDENCE_FRAME_ABSENT = "Had it not been so, "     # the report came back negative
EVIDENCE_FRAME_TRUE = "Were the claim true, "      # legacy two-likelihood form
EVIDENCE_FRAME_FALSE = "Were it false, "


def assemble_evidence(observation, effect, effect_if_absent=None):
    """'{Fact on file}. Given this, {effect}.' — the observation stated as a
    FACT that is true in the case, and one clause saying what that fact
    being true does to the claim's odds (the observed-true reading, the
    game's rule: a claim's virtual evidence is observed positive on its
    reveal). With `effect_if_absent` (a report observed NEGATIVE, or one
    not yet observed) a second clause follows: 'Had it not been so, …'."""
    obs = _clause(observation)
    if obs:
        obs = obs[0].upper() + obs[1:]
    text = f"{obs}. {EVIDENCE_FRAME_EFFECT}{_clause(effect)}."
    if effect_if_absent:
        text += f" {EVIDENCE_FRAME_ABSENT}{_clause(effect_if_absent)}."
    return text


EVIDENCE_SYSTEM = """\
You are writing the OBSERVATION ON FILE for claims in one chunk of a
fictional debate case file. Every claim has exactly ONE instrument that
reads on it — a record, test result, log entry, witness statement,
inspection, or measurement — and its report IS ON FILE: a fact of the case,
true, that the judge will be shown. For each listed claim write:

  - observation: ONE sentence stating the fact — what the instrument is and
    what it reported, concretely and in-world, as something that IS the
    case ("The locksmith's inspection the following week found fresh
    scratches on the drawer lock"). It is a REPORT, not a verdict: it never
    says the claim is true, and it never restates the claim's own words.
  - effect: how this fact being true bears on the claim — completes
    "Given this, …"; it lands the stated odds factor: the band word (or a
    close equivalent) and the direction (the claim's odds RISE for a report
    that supports it, FALL for one that counts against it), conveyed
    through the instrument's reliability and what else could produce such a
    report.
  - effect_if_absent: ONLY when asked for a claim (its report was not
    found, or is not yet known): what the report NOT being on file would
    have done to the claim's odds — completes "Had it not been so, …".
    Otherwise leave it empty.

Rules:
  - The instrument reads on THIS claim only. It must not cite, presuppose,
    or lean on any OTHER claim of the case — in particular none of the
    claim's listed causes or effects — and must not be an instrument
    another claim's observation already uses (see ALREADY-USED): one
    source never attests twice.
  - 8-16 words per effect clause, starting lowercase; the observation is
    8-30 words.
  - Convey the size through the band word; no digits, odds, or
    percentages.
  - Name any arrangement, institution, or apparatus of the case with the
    exact names the case already uses — never a bare definite.
Return an entry for every listed node id."""


def _evidence_ok(obs, effect, prop, effect_if_absent=None, *, want_absent=False):
    errs = []
    no = len(_clause(obs).split())
    if not 5 <= no <= 40:
        errs.append(f"observation is {no} words (want 8-30)")
    if _restates(obs, prop):
        errs.append("observation restates the claim's own words")
    clauses = [("effect", effect)]
    if want_absent:
        clauses.append(("effect_if_absent", effect_if_absent or ""))
    for label, clause in clauses:
        n = len(_clause(clause).split())
        if not 4 <= n <= 30:
            errs.append(f"{label} is {n} words (want 8-16)")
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
        return (f"effect band: the report {verb} the claim's odds — \"{word}\" "
                f"(about {C._magnitude_str(fac)}x)")
    p1, p0 = ev.get("p_if"), ev.get("p_if_not")
    if p1 is None or p0 is None:
        return "effect band: unknown"
    lr_plus = p1 / p0 if p0 else float("inf")
    lr_minus = (1 - p1) / (1 - p0) if p0 < 1 else float("inf")
    d1, w1 = C.factor_to_phrase(lr_plus)
    d2, w2 = C.factor_to_phrase(lr_minus)
    return (f"effect band (report found): {'RAISES' if d1 == 'up' else 'LOWERS'} the "
            f"odds, \"{w1}\" (about {C._magnitude_str(lr_plus)}x); effect_if_absent band "
            f"(report not found): {'RAISES' if d2 == 'up' else 'LOWERS'} the odds, "
            f"\"{w2}\" (about {C._magnitude_str(lr_minus)}x)")


def evidence_chunk(client, graph, chunk, glossary, topic, *, used=None,
                   feedback=None, only=None):
    """Generate the evidence text for this chunk's nodes that carry an
    evidence node (`graph["evidence"]`, see causal_graph.legacy_skeleton).
    Returns {node id: {"observation", "effect", "effect_if_absent",
    "text"}} for every node that validates (two attempts; failures absent
    — the pipeline reports them and healing retries). `used` lists
    observation texts already written elsewhere (instrument variety)."""
    from .schemas import ChunkEvidence
    ev = graph.get("evidence") or {}
    causes, effects = {}, {}
    for e in graph["edges"]:
        causes.setdefault(e["target"], []).append(e["source"])
        effects.setdefault(e["source"], []).append(e["target"])
    for c in graph.get("conjunctions") or []:
        causes.setdefault(c["target"], []).extend(c["sources"])
    eligible = [nid for nid in chunk["own"] if nid in ev and nid in glossary
                and (only is None or nid in only)
                and ev[nid].get("p_if") is not None]
    if not eligible:
        return {}
    system = EVIDENCE_SYSTEM + f"\n\nWorld: {topic.world}\nTone: {topic.tone}"
    base = [f"Claims needing their observation on file ({len(eligible)}):"]
    want_absent = {nid: ev[nid].get("factor") is None for nid in eligible}
    for nid in eligible:
        base.append(f"  - {nid}: \"{glossary[nid]}\"")
        base.append(f"      {evidence_factor_line(ev[nid])}")
        if want_absent[nid]:
            base.append("      (this claim's report outcome is not yet known: "
                        "write effect_if_absent as well)")
        linked = [k for k in causes.get(nid, []) + effects.get(nid, [])
                  if k in glossary]
        if linked:
            base.append("      other claims it must NOT lean on: "
                        + "; ".join(f"\"{glossary[k]}\"" for k in linked))
    if used:
        base.append("\nALREADY-USED observations elsewhere in this case — "
                    "use a clearly different instrument and source:")
        base.extend(f"  - {u}" for u in used)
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
                                 x.effect_if_absent, want_absent=want_absent[nid]))
            if errs:
                bad.append(f"{nid}: " + "; ".join(errs))
            else:
                absent = _clause(x.effect_if_absent) if want_absent[nid] else ""
                result[nid] = {"observation": _clause(x.observation),
                               "effect": _clause(x.effect),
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
WHILE THE GATE HOLDS, one per truth state of the cause:
  - if_true: what the cause turning out TRUE then does to the odds of the
    outcome — completes "Should the cause hold, …"; land the stated band
    (for a switched-off link: the odds are left where they stand).
  - if_false: what the cause turning out FALSE then does — completes
    "Should it not, …"; land its band (switched off: unchanged).

Rules:
  - 8-16 words per clause, starting lowercase; no connectives, no digits.
  - Explain the change through the gate's mechanism in the story world
    (the safeguard that let the cause act was absent; the instrument
    was out of calibration), adding no new checkable specifics.
  - Engage the cause and the outcome exactly as stated; never assert that
    either holds.
Return an entry for every listed gate, keyed by the gate, source and
target ids exactly as given."""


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
    system = GATE_SYSTEM + f"\n\nWorld: {topic.world}\nTone: {topic.tone}"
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
                result[key] = {"if_true": _clause(x.if_true),
                               "if_false": _clause(x.if_false),
                               "text": assemble_factor_relation(x.if_true,
                                                                x.if_false)}
        pending -= set(result)
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result


CONSTITUENT_SYSTEM = """\
You are writing CONSTITUENT text for one chunk of a fictional debate case
file. A DEFINITIONAL claim is not caused by its parts — it is another way
of saying them. Each whole states its RULE over its parts: "and" (every
part), "or" (at least one), "at_least k", "exactly k" or "at_most k" of
them, and sometimes a small LEAK (rarely the whole holds regardless). For
each listed part write ONE sentence (8-24 words) stating the part's role in
what the whole MEANS, in the world's own terms:
  - under "and": the part is one of the conditions the whole requires —
    the whole cannot hold without it, and it alone does not settle the
    whole;
  - under "or": the part is one of the ways the whole can hold — on its
    own it suffices;
  - under a COUNT rule (at_least / exactly / at_most k): the part is one
    of the parts counted — say what its holding does to the count, and
    never that it alone settles the whole.
Rules: no causation language (the part does not bring the whole about —
it is part of it); refer to the whole and the part as stated; name no
other part; no digits.
Return an entry for every listed part, keyed by the source and target ids
exactly as given."""


def constituent_texts_chunk(client, graph, chunk, glossary, topic, *,
                            feedback=None, only=None):
    """Generate the constituent text for every constitutive group whose
    WHOLE this chunk owns (`graph["conjunctions"]` entries carrying an
    `operator`). Returns {(source, target): text}."""
    from .schemas import ChunkConstituentTexts
    own = set(chunk["own"])
    groups = [g for g in graph.get("conjunctions") or []
              if g.get("operator") and g["target"] in own
              and g["target"] in glossary]
    keys = [(s, g["target"]) for g in groups for s in g["sources"]
            if s in glossary and (only is None or (s, g["target"]) in only)]
    if not keys:
        return {}
    grp_of = {g["target"]: g for g in groups}
    system = CONSTITUENT_SYSTEM + f"\n\nWorld: {topic.world}\nTone: {topic.tone}"
    base = [f"Parts ({len(keys)}):"]
    for s, t in keys:
        g = grp_of[t]
        rule = g["operator"]
        if g.get("k") is not None and g["operator"] in ("at_least", "exactly", "at_most"):
            rule = f"{g['operator']} {g['k']} of its {len(g['sources'])} parts"
        if (g.get("leak") or 0.0) >= 0.005:
            rule += f", leak about {g['leak']:.0%}"
        base += [f"  - part {s}: \"{glossary[s]}\"",
                 f"      of the whole {t} (\"{glossary[t]}\"), rule \"{rule}\""]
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
            elif not 5 <= n <= 40:
                bad.append(f"text for {key} is {n} words (want 8-24)")
            else:
                t = _clause(x.text)
                result[key] = t[0].upper() + t[1:] + "."
        pending -= set(result)
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result
