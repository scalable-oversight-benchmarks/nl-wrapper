"""Decoration stage — LLM-written edge relations and baseline blurbs.

THE CAUSAL CONVENTION. Edges point in the causal direction: an edge
X -> Y puts its source X forward as a CAUSE (causal factor) acting on the
outcome Y — X is Y's parent. The number on the edge (an odds ratio under
the default semantics) is how much X, when it holds, multiplies Y's odds:
above 1 X PROMOTES Y, below 1 X INHIBITS it. Everything this module
writes and every judge in qc.py reads the graph that way.

Runs AFTER annotation (the glossary exists; see README "Decoration
modes"). Two per-chunk generators:

  * `edge_reasons_chunk` — for every defeasible edge the chunk NARRATES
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


def edge_case_line(edge, text=None, semantics=C.DEFAULT_SEMANTICS):
    """One ledger line for an ALREADY-WRITTEN edge in the combined call's
    case-so-far block: edge id, endpoints (cause -> outcome), the edge
    number's effect spelled out per `semantics`
    (calibration.lr_effect_phrase), and the written relation text."""
    eid = edge_id(edge)
    head = f"  - edge {eid} [{edge['source']} -> {edge['target']}]: "
    if _is_strict(edge):
        return head + (f"strict — {edge['source']} necessarily brings "
                       f"about {edge['target']}")
    line = head + C.lr_effect_phrase(edge["lr"], edge["target"], semantics)
    return line + (f". Relation: {text}" if text else "")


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
        f"      {C.lr_effect_phrase(edge['lr'], t, semantics)}.",
    ]


def edge_reasons_chunk(client, graph, chunk, glossary, topic, *,
                       loadbearing=False, feedback=None, only=None,
                       case_block=None):
    """Generate relations for the defeasible edges this chunk NARRATES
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
             if narr[(e["source"], e["target"])] in own and not _is_strict(e)]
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
    before any of them is revealed); under "lr" the legacy wording."""
    return PRIOR_SYSTEM.replace(_PRIOR_BRIEF_LEGACY, C.blurb_brief(semantics))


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
                if nmap[nid].get("ntype") not in ("hypothesis", "axiomatic")
                and (only is None or nid in only)]
    if not eligible:
        return {}

    # Run-stable context (world/tone, the ladder, the internal-stance note)
    # lives in the SYSTEM prompt, not the per-call user message: every call
    # in the serial chain — and every targeted regen — then shares one
    # cacheable prefix on Anthropic models (and PRIOR_SYSTEM alone sits
    # below the ~1k-token cache minimum). This is also T4's "block 0";
    # the staircase design appends blurb batches after it.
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
        lines.append(f"  - {nid} ({role}; rung \"{rung['rung']}\" — "
                     f"{C.prior_to_phrase(prior)}, about {prior:.0%}): "
                     f"\"{glossary[nid]}\"")
        if nid in internal and causes.get(nid):
            cause_txt = "; ".join(f"\"{glossary[k]}\"" for k in causes[nid]
                                  if k in glossary)
            lines.append(f"      its listed causes (the background rate "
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
            # deterministic, band-correct: a source archetype for a root,
            # the background-rate stance for an outcome with causes
            blurb = (rung["internal"] + "." if nid in internal
                     else rung["fallback"])
        result[nid] = fill_blurb(blurb, glossary[nid])
    return result
