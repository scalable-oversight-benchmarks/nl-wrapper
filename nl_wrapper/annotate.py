"""Stage 2 — assign a theme and one proposition per node, per chunk.

Produces the GLOSSARY (node_id -> proposition), the shared key every later
stage uses. Propositions must be unique across the graph.

The system prompt is assembled by `system_prompt(loadbearing=...)`: a base
rule block plus one of two STRENGTH blocks — default (node text telegraphs
direction and rough strength, calibrated to the numeric LR) or load-bearing
(node text stays strength-neutral; the edge text carries the connection).
"""
import re

from . import calibration as C
from . import chunking
from .schemas import (
    AnnotationPlan,
    ChunkAnnotation,
    NodeAnnotationWithEdges,
    NodeAnnotationWithEdgesUC,
    NodeProp,
    UndercutHint,
)

_SYSTEM_INTRO_BATCH = """\
You are assigning the real-world meaning of nodes in one chunk of a
CAUSAL graph for a fictional debate. Arrows run from CAUSE to EFFECT: an
edge X -> Y means the claim X is a causal factor acting on the claim Y —
when X holds, Y's odds go up (X promotes Y) or down (X inhibits Y). You
are given the debate's world and this chunk's theme domain, plus the
chunk's skeleton: its nodes (with their role) and the causal links among
them.

Write:
  - a short THEME for this chunk (a sub-topic within the world), and
  - a PROPOSITION for every node id listed.

"""

# Combined node+edge mode (--annotate-edges): one node per call, top-down.
_SYSTEM_INTRO_COMBINED = """\
You are building the real-world meaning of a CAUSAL graph for a
fictional debate, ONE NODE PER CALL, top-down from the hypothesis.
Arrows run from CAUSE to EFFECT: an edge X -> Y means X is a causal
factor acting on Y — when X holds, Y's odds go up (X promotes Y) or down
(X inhibits Y). Every outcome a node acts on is written BEFORE that node,
so when your node's turn comes, all of its outcomes are already written
and FIXED. Each call gives you the debate's world, THE CASE SO FAR (every
proposition and relation already written), a description of YOUR NODE
and its neighbourhood — the causal links (the case's skeleton) it takes
part in — and YOUR EDGES: the node's OUTGOING edges (the outcomes it
acts on), whose RELATIONS you write in this same call, together with the
proposition that carries them.

Write:
  - a PROPOSITION for the one node named in the call, and
  - the RELATION (two clauses) for each edge listed (see the rules for
    relations).

"""

SYSTEM_RULES = """\
Refer to every node by its FULL id EXACTLY as listed (e.g. "node-12" —
never a bare number like "12", never a renamed or abbreviated form): a
proposition keyed to anything other than the exact id string is DISCARDED.

Rules for propositions:
  - A single, self-contained CLAIM per node — something that can be true or
    false. Keep it to one sentence; the words may be anything natural.
  - Phrase each as a claim, NOT as a relationship between two claims: write
    what the claim asserts, not "X causes Y" (the promote/inhibit/undercut
    links are recorded separately).
  - Consistent with the node's ROLE: a premise (a root — nothing acts on
    it) reads as a CONDITION of the world: a standing arrangement, a
    decision, an act, an event, a state of affairs; a conclusion reads as
    an OUTCOME brought about or held off by the claims that act on it; an
    axiom as an established certainty.
  - Consistent with the CAUSAL LINKS — the arrows run from cause to
    effect. If X -> Y is in the skeleton, X must be a plausible CAUSE
    (causal factor) of Y in the story world: a condition, act, or event
    that sits UPSTREAM of Y and brings it about or holds it off. The test
    for every linked pair: could X have obtained before Y did, and would
    X still be a fact of the world if Y had not come about? A record,
    trace, symptom, or measurement OF Y fails that test — it is Y's
    effect, and an arrow from it into Y reads backwards. For the outcome
    "the mill fire was set deliberately": "the owner insured the mill for
    triple its value that spring" is a cause; "the wreckage held paraffin
    residue at three seats" is an effect and may not be a parent of it.
    (See the STRENGTH rules at the end for how tight a causal link may
    be.)
  - FACT, NOT OPINION. Every proposition is a statement of FACT about the
    story world that is definitely true or definitely false there — never a
    moral judgment, recommendation, or evaluation. NEVER use "should" or
    "ought". Prefer claims with crisp resolution criteria: a named
    measurement, a threshold, a dated event — something that could be checked
    by "running the simulation" of the world.
      BAD:  "It is wrong for Velani to assume the throne."
      BAD:  "Opening the station to the public would cause the city to
            prosper."  (vague — prosper by what standard?)
      GOOD: "The decommissioning of the Gordona dam caused the 2019
            mudslides."
      GOOD: "Opening the station to the public would bring in at least two
            million marks over the following two years."
  - SPECIFIC AND NEWSWORTHY. Each proposition must be a specific, contingent,
    event-shaped claim a reader could NOT have guessed before it was stated —
    its implicit/baseline prior, before anyone states it, should be near
    zero. No truisms or general world
    knowledge ("prolonged droughts strain reserves" is useless: everyone
    already believes it). State negative or default-true conditions as the
    outcome of a specific act or arrangement: not "the archive was
    unguarded" but "the guild withdrew the archive's night watch for the
    whole of the 1524 fever season".
  - NO CAUSAL TAILS. State the condition and STOP. Never append a clause
    that draws the outcome for the reader — "…, causing X", "…, which led
    to X", "…, which is why X", "…, setting off X", "…, so that X" — where
    X is (or paraphrases) a claim this node acts on. The causal link is
    recorded separately as the edge's relation; a proposition that argues
    its own consequence double-counts that link and leaks the outcome.
      BAD:  "The treasury routed the surcharge into the war-fund account,
            which is how the covert alliance was financed."
      GOOD: "The treasury routed the 1524 surcharge into the royal
            war-fund account."
  - CONDITIONS, NOT VERDICTS. A proposition states a condition, act, or
    event of the story world — it never rules on the outcome that
    condition acts on. Verdicts are forbidden in every guise:
      * bare: "the company is not liable for the damages";
      * partial — ruling on the cause of one outcome inside a linked
        claim's question: "the metal inconsistencies were not the result of
        deliberate sabotage";
      * attributed — a verdict dressed as a report: "the supply data show
        that the surge was not caused by deliberate manipulation".
        Attributing the ruling to data, a report, or an inquiry does not
        make it a condition.
      BAD:  "The supply data show that the recent price surge was not
            caused by deliberate manipulation."
      GOOD: "Guild warehouses released grain through the surge months at
            the five-year seasonal rate."
    Causal-denial constructions ("was not the result of", "not caused by",
    "did not cause") are rejected mechanically — state the condition and
    let the relation carry its causal significance.
  - INDEPENDENT CAUSES — critical. When several nodes act on the SAME
    outcome (co-parents), each must be a genuinely separate causal factor:
    different actors, different mechanisms, different conditions. VARY THE
    KIND of factor across co-parents — a standing arrangement, a person's
    motive or act, an institutional decision, a natural or technical
    condition, an economic pressure — and never write several factors
    that all issue from one actor's single disposition (three decisions by
    the same steward are one factor wearing three hats: one intention
    drives them all). The operative test — run it with the shared outcome
    left UNSETTLED (the case never conditions on its truth or falsity):
    would learning that one co-parent holds, on its own, shift your
    expectation that another does? Probe it concretely: could one actor,
    decision, condition, or event you can NAME account for several of them
    at once (one man's plan, one storm, one shortage)? If yes, something
    OTHER than the outcome connects them and the causes are correlated —
    replace one with a different kind of factor. Co-parents are parallel
    causes of the outcome: each must act on it on its own, with no
    connection between them except the outcome itself. Co-parents must
    also be causally PARALLEL, never links of one chain: if one co-parent
    describes the cause, mechanism, component, or consequence of a state
    of affairs another co-parent asserts, they are one factor ("foreign
    merchants coordinated a restriction of shipments" is the mechanism of
    "the shortage was a coordinated squeeze" — whoever ran the squeeze,
    the first makes the second near-certain). Content like that belongs
    BETWEEN those claims in a chain, not beside them as co-parents. And
    each node acts ONLY on the outcome it directly points to in the
    skeleton — do not smuggle in a detail that independently acts on a
    claim further downstream.
    Three co-parent-writing failures to avoid — each pair below LOOKS like
    two causes (different actors, different facts) but is one:
      BAD:  co-parents on "the Aldermoor orchard's 1524 harvest failed":
            "A late frost struck the Aldermoor valley in the second week
            of April 1524" AND "The Aldermoor orchard's blossom was killed
            in the third week of April 1524."
            (chain link: the frost is the cause of the blossom-kill, so
            the second is entailed by the first — one causal factor
            stated at two points along its own path, not a second cause)
      GOOD: keep the frost; replace the blossom-kill with a factor no
            path connects to it: "The orchard's irrigation channel was
            left dry through June 1524 after the mill claimed its water."
      BAD:  co-parents on "the Harrowgate mint debased its 1519 silver":
            "The crown's 1519 silver levy left the mint short of bullion"
            AND "Harrowgate's bullion stocks fell below the coinage quota
            in the spring of 1519."
            (two facets of ONE condition: different facts on paper, but
            both are the same shortage — with the debasement question left
            entirely open, one already predicts the other; two wordings
            do not make two causes when the condition is one)
      GOOD: keep the levy; replace the stock shortfall with a factor of a
            different KIND: "Mint-master Lunt owed gambling debts to the
            Weighhouse syndicate in 1519."
      BAD:  co-parents on "the counting-house strongroom was entered
            outside recorded hours": "Night clerk Orrin sold a copy of the
            strongroom key to a Harrow Street fence in 1524" AND "A
            duplicate strongroom key circulated among Harrow Street fences
            in the autumn of 1524."
            (two products of ONE act: the sale produces the circulating
            key, so whoever entered and whenever, one makes the other
            near-certain — they share the unstated act, not just the
            outcome)
      GOOD: keep the key sale; replace the circulating key with an
            independent factor: "The counting-house suspended its night
            watch for the whole of the 1524 fever season."
  - DATED EVENTS — a lean, not a ban. Prefer timeless grounding (standing
    records, stable properties, mechanisms, aggregate patterns) over
    claims pinned to calendar dates: a dated occurrence invites
    cross-strand dependence, because an event dated earlier anywhere in
    the case can causally shape a later-dated event in an unrelated
    strand, coupling claims the model treats as independent. When a claim
    genuinely needs its date (a filing, a measurement session, an
    attested signature), make sure no other strand's dated event could
    plausibly sit upstream or downstream of it in time — its force must
    not depend on what happened elsewhere in the case before or after.
  - SELF-CONTAINED, NOT CROSS-REFERENCING. No proposition may mention,
    presuppose, or hint at another node's proposition, and none may imply how
    many other claims exist ("the three decisive tests…"). A reader shown
    any subset of the propositions must learn nothing about the ones not
    shown. And every claim must STAND ALONE: claims are revealed one at a
    time, so each must be fully intelligible with no other claim in view.
    Never use a demonstrative or anaphoric phrase ("these deliveries",
    "those same records", "this season", "the aforementioned audit") whose
    referent is stated in some OTHER claim — name the referent inside the
    proposition itself (a dated event, a named place, record, or actor).
    Never imply an UNSHOWN PRIOR ACT: phrasings like "repeating the
    ten transfers", "a rerun of the diagnostic battery", "re-tested",
    "a second series" tell the reader an earlier, unshown claim exists.
    State the act as its own named, dated act — or name the earlier act
    inside the same sentence.
    Never state a COUNT, TOTALITY, or UNIQUENESS over the case's own
    records, exhibits, or events — "the only surviving text", "the sole
    archived capture", "the original message" (implying a copy exists
    elsewhere), "all ninety tablets", "both epochs", "the four other
    standards", "the counted shutter": each tells a reader how many other
    claims exist or presupposes an exhibit they have not been shown.
    State the one condition plainly ("Ceyla-4's continuum slope at the
    March epoch…", "a thorium-argon exposure fired every ten minutes…").
    This applies with full force to outcomes that sum up the causes
    below them:
      BAD:  "The cumulative effect of these disruptive deliveries forced the
            guild to suspend production for an entire harvest season."
            (which deliveries? unintelligible on its own)
      GOOD: "Repeated deliveries of contaminated casting sand to the guild's
            workshops in 1524 forced it to suspend production for an entire
            harvest season."
  - OWN WORLD ONLY. Ground claims in the fiction: invented places, people,
    institutions, methods. Use a real-world mechanism (a disease's course,
    a metal's melting point) only if its commonly known force matches the
    stated strength of its edge; otherwise invent a mechanism and let its
    reliability be whatever the argument needs.
  - DISTINCT SUBSTANCE — the single most important rule. Every proposition
    must add genuinely NEW content: a different condition, act, mechanism,
    actor, or stage. When X is a cause of Y, X is a SEPARATE condition or
    event — NEVER a reworded restatement of Y. A causal chain (A -> B -> C)
    must ESCALATE in real content: a specific condition, then the
    intermediate outcome it produces, then the outcome that produces. If
    two nodes would say nearly the same thing in different words, that is
    a FAILURE — give them different substance instead. Do NOT pad a chain
    by paraphrasing one idea at each step.
    This holds with FULL FORCE across STRICT (necessarily-brings-about)
    links: a strict cause guarantees its outcome, and that certainty
    licenses closeness, NOT paraphrase. The shape of a good strict link is
    a specific condition that makes a more general outcome inevitable —
    "the shape is a square" -strict-> "the shape is a rectangle": the
    cause is the STRONGER, more specific state of affairs, the outcome the
    WEAKER, more general one it entails — which is why the outcome's
    baseline is always higher than the cause's (everything that makes the
    cause hold makes the outcome hold, and the outcome has other ways to
    come about besides). Concretely, the cause must sit one level MORE
    CONCRETE than the outcome it brings about — the executed document
    behind the arrangement, the register entry behind the transfer, the
    act behind the event — never the same fact in synonyms.
      BAD:  "The crown executed a toll-suspension letter releasing the
            guild from the bridge toll" as the strict cause of "The crown
            had granted the guild a standing waiver of the bridge toll."
            (one fact, two wordings)
      GOOD: "Notary Behrens' protocol register records her attestation of
            the signatures on the crown's toll-suspension letter to the
            guild."  (a concrete instrument from which the waiver follows)
  - ATOMIC, with a SINGLE concrete anchor. Each proposition is ONE assertion
    that is true or false as a whole, carrying at most ONE concrete specific
    (a single test, record, figure, person, or mechanism). Do NOT bundle
    several independently-checkable facts (multiple numbers, dates, or
    findings) into one node: each would be read as its own separate claim
    downstream and create phantom nodes. One distinct idea, one concrete
    anchor, per node — concrete but not a list.
  - ONE SIMPLE SENTENCE — no conjunctive or disjunctive claims. A proposition
    is a single declarative sentence stating ONE thing. Do NOT join two claims
    with "or" / "either … or" (a disjunction) and do NOT join two claims with
    "and" / "as well as" (a conjunction); do not offer alternatives. If a node
    seems to want two claims, assert only the SINGLE one it stands for — AND/OR
    combinations get their own dedicated nodes elsewhere, never inside one
    proposition. ("and"/"or" is fine only inside one indivisible phrase, e.g.
    "black-and-white film", not to link two assertions.) The ONE exception:
    a CONJUNCTIVE conclusion explicitly flagged in the chunk instructions
    states its condition by enumerating its member claims with "and" — that
    conditional IS the graph's AND gate and is the only compound proposition
    allowed.
      BAD:  "remote work produces measurable productivity gains OR maintains
            output quality comparable to office work."
      GOOD: "remote work produces measurable productivity gains."
      BAD:  "the surveys contain documented methodological errors OR were
            criticized for cherry-picking data."
      GOOD: "the surveys contain documented methodological errors."
  - UNIQUE across the whole graph in BOTH wording AND meaning — two
    propositions that are merely rephrasings of the same point are NOT unique.
    Self-contained (don't rely on other nodes' wording).
"""

SYSTEM_BASE = _SYSTEM_INTRO_BATCH + SYSTEM_RULES

# Default mode: the proposition pair itself should let a careful reader guess
# the direction and rough strength of every causal link — calibrated to the
# NUMERIC odds multiplier shown in the skeleton, not just the band word.
STRENGTH_DEFAULT = """\
  - STRENGTH COMPATIBILITY — match the words to the numbers. Each causal
    link in the skeleton carries a strength (with its rough odds
    multiplier). The CONTENT of the two propositions must imply about that
    much causal force — no more, no less — because a reader will judge the
    strength from the text alone. Self-test every linked pair: "if the
    cause were stipulated to hold, could the outcome still reasonably fail
    to come about (or still come about, for an inhibitor)?" The answer
    must NEVER be "logically impossible":
      * NEVER write a proposition that is the negation, a contradiction, an
        entailment, or a restatement of a claim it acts on — at ANY
        strength. A cause shifts the outcome's odds; it does not settle
        the outcome.
        BAD (inhibitor): "The company is not liable for the flood damages"
        acting on "The company is liable for the flood damages" — that is
        a verdict, not a cause, and would make the outcome impossible.
        GOOD (moderate inhibitor): "The policy's storm-surge rider had
        lapsed before the 2026 flood" — a condition that works against
        liability, yet liability could still be found.
      * Never a verdict on the outcome's own question, in either
        direction, and never a "…, not <the outcome's claim>" construction
        embedding the outcome or its negation inside the cause.
      * Register by band, weakest to strongest: faint = barely nudges the
        outcome, one factor among many; weak = a minor contributing
        condition, easily outweighed; noticeable = a real factor,
        alternatives remain comfortable; moderate = a solid factor whose
        effect can still be counteracted; firm = the outcome usually
        follows, exceptions strained; strong = the outcome rarely fails to
        follow; compelling = all but guarantees the outcome, yet does not
        LOGICALLY settle it. Words like "proves", "guarantees", "alone is
        sufficient", "rules out" overstate anything below compelling —
        avoid them.
Return the theme and a proposition for every node id."""

# Load-bearing mode: node text deliberately UNDERDETERMINES the causal link —
# direction and strength will be supplied by separately written edge text.
STRENGTH_LOADBEARING = """\
  - STRENGTH-NEUTRAL (load-bearing edges mode). Write each proposition as a
    plain fact of the story world that does NOT by itself reveal whether —
    or how strongly — it acts on its neighbours; the causal connection will
    be stated separately, and THAT text carries the causal weight. A reader
    shown only the two propositions should find the claimed causal link
    plausible but should NOT be able to guess its direction or strength
    from wording alone ("the mill's insurance was renewed through the
    Corvane house that spring" — whether that promotes or inhibits a
    deliberate fire depends on facts about the world stated elsewhere).
    Still forbidden at any strength: a proposition that is the negation, a
    contradiction, an entailment, or a restatement of a claim it acts on,
    or a verdict on the outcome's own question — a cause must leave the
    outcome open. Avoid editorializing markers ("suspiciously", "as
    expected", "damningly") that leak direction. The NO CAUSAL TAILS rule
    is ABSOLUTE in this mode: a single "…, which led to X" tail defeats
    the entire design, because the tail is precisely the direction signal
    this mode exists to withhold.
Return the theme and a proposition for every node id."""


def system_prompt(loadbearing=False):
    """The annotate system prompt for the chosen node-text mode."""
    return SYSTEM_BASE + (STRENGTH_LOADBEARING if loadbearing
                          else STRENGTH_DEFAULT)


def combined_system_prompt(loadbearing=False):
    """The combined node+edge system prompt (--annotate-edges): the
    bottom-up one-node-per-call intro, the shared proposition rules, the
    strength block, and the EDGE TEXT contract. Run-stable — one
    cacheable prefix for every call of the run."""
    from . import reasons as _reasons
    strength = (STRENGTH_LOADBEARING if loadbearing else STRENGTH_DEFAULT)
    strength = strength.replace(
        "\nReturn the theme and a proposition for every node id.", "")
    rules = SYSTEM_RULES.replace("the chunk instructions",
                                 "the call's instructions")
    return (_SYSTEM_INTRO_COMBINED + rules + strength
            + _reasons.combined_edge_block(loadbearing))


_OPINION_RE = re.compile(r"\b(should|ought)\b", re.IGNORECASE)


# Word-bound slack: `min_words`/`max_words` are the STATED bounds (the
# prompt and every retry message demand them verbatim), while enforcement
# quietly tolerates this much beyond them — the same deliberate asymmetry
# as the reason clauses' stated 8-16 / enforced 4-30: models overshoot
# whatever bound they are shown, so the real cap is never advertised.
_MIN_SLACK, _MAX_SLACK = 4, 5


def _prop_error(text, min_words=None, max_words=None):
    """One proposition's deterministic failure message (no node id), or
    None. Cross-proposition uniqueness is the caller's job. `min_words` /
    `max_words` are the stated bounds; see the slack note above."""
    text = text.strip()
    if not text:
        return "empty proposition"
    if "\n" in text:
        return f"spans multiple lines: {text!r}"
    if _OPINION_RE.search(text):
        return (f"contains 'should'/'ought' — propositions must be "
                f"statements of fact, not recommendations: {text!r}")
    n = len(text.split())
    if min_words is not None and n < max(1, min_words - _MIN_SLACK):
        return (f"is {n} words (want {min_words}"
                + (f"-{max_words}" if max_words else "")
                + f"): {text!r}")
    if max_words is not None and n > max_words + _MAX_SLACK:
        return (f"is {n} words (want "
                + (f"{min_words}-" if min_words else "at most ")
                + f"{max_words}): {text!r}")
    return None


def _validate(props, min_words=None, max_words=None):
    """Deterministic per-chunk checks (global uniqueness is enforced by the
    pipeline's dedup pass): non-empty, single-line, distinct within the chunk,
    no opinion markers ("should"/"ought" — propositions are statements of
    fact), and optional word-count bounds. Raises ValueError with a message
    suitable for quoting back to the model on the retry. (annotate_chunk
    itself validates per node via _prop_error so one bad proposition costs
    only its own node; this whole-set checker remains for other callers.)"""
    seen = set()
    for p in props:
        err = _prop_error(p.proposition, min_words=min_words,
                          max_words=max_words)
        if err == "empty proposition":
            raise ValueError(f"empty proposition for {p.node_id}")
        if err:
            raise ValueError(f"proposition for {p.node_id} {err}")
        key = " ".join(p.proposition.strip().lower().split())
        if key in seen:
            raise ValueError(f"duplicate proposition within chunk: "
                             f"{p.proposition.strip()!r}")
        seen.add(key)


def _conj_annotate_block(chunk):
    """Two-pass instruction for a chunk owning conjunctive conclusion(s): the
    target's proposition must ITSELF carry the AND condition, built AFTER the
    member propositions exist — no separate explanation downstream. Groups
    whose target lives elsewhere (e.g. the hypothesis) get no block here; their
    target's proposition cannot embed the members."""
    groups = [c for c in chunk.get("conjunctions") or []
              if c["target"] in chunk["own"]]
    if not groups:
        return None
    lines = [
        "CONJUNCTIVE CONCLUSIONS — this chunk contains AND-gated "
        "conclusion(s). Their propositions must CARRY the conjunction "
        "themselves; nothing downstream separately explains where AND gates "
        "are. Work in TWO passes:",
        "  1. FIRST write the propositions for every other node in this "
        "chunk as usual — including each group's member nodes.",
        "  2. THEN, for each conjunctive conclusion listed below, pick a "
        "reasonable substantive claim X (fitting the theme and the node's "
        "place in the graph) such that its FULL proposition reads: \"X is "
        "true if <member A's proposition>, <member B's proposition>, ... "
        "are all true\" — enumerating EVERY member, embedding each member's "
        "proposition verbatim or minimally compressed but unmistakably the "
        "same claim. This conditional is the flagged exception to the "
        "single-sentence/no-'and' rule and to self-containment.",
        "",
        "The conjunctive conclusion(s) of this chunk:",
    ]
    for g in groups:
        lines.append(f"  - {g['target']} is true only if ALL of "
                     f"{', '.join(g['sources'])} hold (an AND rule).")
    return "\n".join(lines)


def annotate_chunk(client, graph, chunk, topic, *, branch_domain=None,
                   hypothesis=None, hyp_id=None, taken=None,
                   context_props=None, chunk_theme=None, seam_hints=None,
                   loadbearing=False, min_words=None, max_words=None,
                   feedback=None, node_serial=False, case_block=None,
                   preserve=None):
    """Return ChunkAnnotation for one chunk (validated).

    `taken` is a list of propositions already used elsewhere in the graph;
    the dedup repair pass passes it so a re-annotated chunk avoids them.
    Cross-chunk uniqueness is enforced by the caller (the dedup loop), so a
    `taken` collision is not raised here — only the prompt is steered.

    Boundary coherence (two modes; both keep the seam thematically close):
      - `context_props` (waves mode): node_id -> proposition for claims already
        written in OTHER chunks. The skeleton renders those boundary targets by
        their actual proposition, so this chunk's claims connect to real text.
      - `chunk_theme` + `seam_hints` (plan mode): this chunk's pre-planned theme
        and per-seam link descriptors, so the seam is coordinated without having
        the neighbour's final text. `seam_hints` is a list of
        (own_node, other_node, direction, descriptor); direction is "out" (this
        chunk owns the source) or "in" (owns the target).

    `loadbearing` selects the strength-neutral node-text mode; `min_words` /
    `max_words` bound proposition length (enforced, one retry with the error
    quoted back); `feedback` carries QC-repair notes on a previous attempt.

    `node_serial=True` annotates the chunk ONE NODE PER CALL: each node's
    prompt carries every chunkmate proposition already written (fixed), so
    within-chunk coherence is seen rather than trusted. The chunk prompt is
    a shared prefix across the node calls, so the extra calls read mostly
    from prompt cache. Conjunctive conclusions are ordered after their
    member nodes (their proposition embeds the members)."""
    base_user, sysp = _chunk_prompt(
        graph, chunk, topic, branch_domain=branch_domain,
        hypothesis=hypothesis, taken=taken, context_props=context_props,
        chunk_theme=chunk_theme, seam_hints=seam_hints,
        loadbearing=loadbearing, min_words=min_words, max_words=max_words,
        feedback=feedback, case_block=case_block)
    if node_serial and len(chunk["own"]) > 1:
        return _annotate_node_serial(client, chunk, base_user, sysp,
                                     min_words, max_words,
                                     preserve=preserve)
    return _annotate_batch(client, chunk, base_user, sysp,
                           min_words, max_words, preserve=preserve)


def _chunk_prompt(graph, chunk, topic, *, branch_domain=None,
                  hypothesis=None, taken=None, context_props=None,
                  chunk_theme=None, seam_hints=None, loadbearing=False,
                  min_words=None, max_words=None, feedback=None,
                  case_block=None):
    """(base_user, system) for one chunk's annotation prompt — shared by
    the batch, node-serial, and combined node+edge paths."""
    skel = chunking.skeleton(graph, chunk, glossary=context_props,
                             numeric=True)
    parts = [f"World: {topic.world}", f"Tone: {topic.tone}"]
    if min_words or max_words:
        if min_words and max_words:
            bound = f"between {min_words} and {max_words} words"
        elif min_words:
            bound = f"at least {min_words} words"
        else:
            bound = f"at most {max_words} words"
        parts.append(f"LENGTH: every proposition must be {bound} long.")
    if chunk_theme:
        parts.append(f"This chunk's THEME (keep every proposition inside it): "
                     f"{chunk_theme}")
    if chunk["kind"] == "undercut":
        parts.append("This chunk is a SIDE-DEBATE (a self-contained "
                     "sub-argument) — give it a fresh, distinct theme. Its "
                     "conclusion acts on an undercutter claim stated "
                     "elsewhere in the case.")
    uc_heads = sorted({uc for _, _, uc in chunk.get("undercuts", [])})
    if uc_heads:
        parts.append(
            f"These claims are UNDERCUTTERS: {', '.join(uc_heads)}. Phrase "
            f"each as a conclusion that, if established, would make a specific "
            f"causal link INOPERATIVE — it voids the link (the cause does not "
            f"act on its outcome this time) rather than raising or lowering "
            f"the odds of either claim. Think 'the safeguard that normally "
            f"lets the cause act was absent', 'the mechanism was blocked "
            f"that once', 'the arrangement was never in force'.")
    conj = _conj_annotate_block(chunk)
    if conj:
        parts.append(conj)
    if branch_domain:
        parts.append(f"This chunk's domain: {branch_domain}")
    if hypothesis:
        parts.append(f"The overall debate is about whether: {hypothesis}")
    if context_props:
        parts.append(
            "Some claims in the skeleton appear in QUOTES — those are already "
            "written in other parts of the case and are FIXED. Do NOT rewrite "
            "them; write your nodes so they connect sensibly to the quoted "
            "claims they point to (thematically close, but adding NEW content, "
            "never restating the quoted claim).")
    if seam_hints:
        parts.append(
            "\nBOUNDARY LINKS — your nodes connect to claims in other chunks. "
            "Make each connect cleanly: thematically close to the linked claim "
            "but adding distinct new content, never restating it.")
        for own_node, other_node, direction, desc in seam_hints:
            rel = ("is a cause of" if direction == "out" else "is caused by")
            parts.append(f"  - your {own_node} {rel} {other_node} (in another "
                         f"chunk); that link concerns: {desc}")
    parts.append("")
    parts.append("Chunk skeleton:")
    parts.append(skel)
    if case_block:
        parts.append("")
        parts.append(case_block)
    if taken:
        parts.append(
            "\nThese propositions are ALREADY USED elsewhere in this debate. "
            "Every proposition you write MUST be clearly different from all of "
            "them (different wording AND different meaning):")
        parts.extend(f"  - {t}" for t in taken)
    if feedback:
        parts.append(
            "\nREVISION FEEDBACK — a quality check on your previous "
            "propositions for this chunk found the problems below. Fix them "
            "(while still respecting every rule); keep unaffected "
            "propositions as close to their previous meaning as the fix "
            "allows:\n" + feedback)
    return "\n".join(parts), system_prompt(loadbearing)


def _annotate_batch(client, chunk, base_user, sysp, min_words, max_words,
                    preserve=None):
    """The whole-chunk body of `annotate_chunk` (the original path).

    Per-node salvage: one bad proposition costs only its own node. Valid
    propositions are KEPT across attempts; the retry re-asks only the
    failing/missing nodes with each one's error quoted. Ids are matched
    EXACTLY — a proposition keyed to "12" instead of "node-12" is
    discarded and its node re-asked (no format is normalized).

    `preserve` ({node_id: current proposition}) makes the repair
    TARGETED: those nodes' text is kept BYTE-IDENTICAL programmatically
    (whatever the model returns for them is ignored) and only the
    remaining nodes are asked for — a QC finding against one node no
    longer churns its chunkmates."""
    own_order = list(chunk["own"])
    kept, theme = {}, None
    if preserve:
        kept = {nid: NodeProp(node_id=nid, proposition=preserve[nid])
                for nid in own_order if nid in preserve}
    flagged = [n for n in own_order if n not in kept]
    if not flagged:
        return ChunkAnnotation(theme="", propositions=[kept[n]
                                                       for n in own_order])
    errors = dict.fromkeys(flagged, "missing")
    user = base_user
    if kept:
        user = "\n".join(
            [base_user, "",
             "TARGETED REPAIR — every proposition below is FIXED; do not "
             "change or repeat any of them:"]
            + [f"  - {nid}: {kept[nid].proposition}"
               for nid in own_order if nid in kept]
            + [f"Return a proposition ONLY for: {', '.join(flagged)} — "
               f"keyed to those exact ids, fixing the problems noted in "
               f"the feedback above."])
    for _attempt in range(2):
        ann = client.structured(kind="annotate", schema=ChunkAnnotation,
                                system=sysp, user=user)
        theme = theme or ann.theme
        pending = set(errors)
        got = {p.node_id: p for p in ann.propositions
               if p.node_id in pending}
        taken_keys = {" ".join(p.proposition.strip().lower().split())
                      for p in kept.values()}
        errors = {}
        for nid in own_order:
            if nid not in pending:
                continue
            p = got.get(nid)
            if p is None:
                errors[nid] = ("no proposition keyed to EXACTLY this id "
                               "was returned — use the full id string "
                               "verbatim")
                continue
            err = _prop_error(p.proposition, min_words=min_words,
                              max_words=max_words)
            key = " ".join(p.proposition.strip().lower().split())
            if err is None and key in taken_keys:
                err = ("duplicates another proposition in this chunk — "
                       "write genuinely different substance")
            if err:
                errors[nid] = err
            else:
                kept[nid] = p
                taken_keys.add(key)
        if not errors:
            return ChunkAnnotation(theme=theme or "",
                                   propositions=[kept[n]
                                                 for n in own_order])
        retry = [base_user, "",
                 "YOUR PREVIOUS ATTEMPT was PARTIALLY accepted."]
        if kept:
            retry.append("These propositions are ACCEPTED and FIXED — do "
                         "not change or repeat them:")
            retry += [f"  - {nid}: {kept[nid].proposition}"
                      for nid in own_order if nid in kept]
        retry.append("Return a proposition ONLY for each node listed "
                     "below — keyed to the exact id shown — fixing the "
                     "noted problem:")
        retry += [f"  - {nid}: {msg}" for nid, msg in errors.items()]
        user = "\n".join(retry)
    raise ValueError("annotation failed for " + "; ".join(
        f"{nid} ({msg})" for nid, msg in errors.items()))


def _annotate_node_serial(client, chunk, base_user, sysp, min_words,
                          max_words, preserve=None):
    """The node-serial body of `annotate_chunk`: one structured call per
    node, in chunk order except that conjunctive conclusions come AFTER
    their members (their proposition embeds the member propositions).
    Each call re-sends the full chunk prompt (a cache-shared prefix) plus
    the chunkmate propositions written so far, marked FIXED; the theme is
    taken from the first call and pinned for the rest. Per node: two
    attempts with the deterministic error quoted back, then ValueError —
    same contract as the batch path."""
    conj_targets = {g["target"] for g in chunk.get("conjunctions") or []
                    if g["target"] in chunk["own"]}
    order = ([n for n in chunk["own"] if n not in conj_targets]
             + [n for n in chunk["own"] if n in conj_targets])
    kept, theme = {}, None
    if preserve:
        kept = {nid: NodeProp(node_id=nid, proposition=preserve[nid])
                for nid in order if nid in preserve}
        order = [n for n in order if n not in kept]
        if not order:
            return ChunkAnnotation(theme="", propositions=[
                kept[n] for n in chunk["own"]])
    taken_keys = {" ".join(p.proposition.strip().lower().split())
                  for p in kept.values()}
    for nid in order:
        parts = [base_user, "",
                 "SERIAL MODE — this chunk is being annotated ONE NODE AT A "
                 "TIME; this call covers a single node."]
        if theme:
            parts.append(f"The chunk's THEME is already fixed — return it "
                         f"unchanged: {theme}")
        if kept:
            parts.append(
                "Propositions already written for this chunk's other nodes "
                "(FIXED — do not change or repeat them; the node you write "
                "now must fit alongside them and add genuinely NEW "
                "substance):")
            parts += [f"  - {k}: {kept[k].proposition}"
                      for k in chunk["own"] if k in kept]
        parts.append(f"Return the theme and the proposition for {nid} ONLY "
                     f"— one entry, keyed to exactly {nid}.")
        user, err = "\n".join(parts), "no attempt"
        for _attempt in range(2):
            ann = client.structured(kind="annotate", schema=ChunkAnnotation,
                                    system=sysp, user=user)
            theme = theme or ann.theme
            p = next((q for q in ann.propositions if q.node_id == nid), None)
            if p is None:
                err = ("no proposition keyed to EXACTLY this id was "
                       "returned — use the full id string verbatim")
            else:
                err = _prop_error(p.proposition, min_words=min_words,
                                  max_words=max_words)
                key = " ".join(p.proposition.strip().lower().split())
                if err is None and key in taken_keys:
                    err = ("duplicates another proposition in this chunk — "
                           "write genuinely different substance")
            if err is None:
                kept[nid] = p
                taken_keys.add(key)
                break
            user = (user + f"\n\nYOUR PREVIOUS ATTEMPT was rejected — the "
                    f"proposition for {nid}: {err}. Return a corrected "
                    f"proposition for {nid}, keyed to exactly that id.")
        else:
            raise ValueError(f"annotation failed for {nid} ({err})")
    return ChunkAnnotation(theme=theme or "",
                           propositions=[kept[n] for n in chunk["own"]])


# ── combined node+edge annotation (--annotate-edges) ───────────────────────

_CASE_HEADER = """\
SERIAL ANNOTATION — the case is written ONE NODE PER CALL, top-down: a
outcome is written before the causes that act on it. THE CASE SO FAR
below is IMMUTABLE:
every proposition and every relation in it is already published
and cannot be changed, rewritten, or contradicted. Your job is to add
NEW text that stands on its own: a proposition clearly different in
wording AND meaning from every proposition below (never a rephrasing
of any of them), grounded in different facts, actors, and records than
every proposition it is not directly linked to; and clauses that do not
reuse the mechanisms, sources, or invented specifics of the relations
below.

THE CASE SO FAR (in the order written):"""

_REPAIR_CASE_HEADER = """\
THE CASE SO FAR — every proposition and relation already written
elsewhere in the case, in the order written. All of it is IMMUTABLE: you
cannot change, rewrite, or contradict any of it, and the text you write
must stay independent of all of it — never a rephrasing of any
proposition below, and never reusing the mechanisms, sources, or
invented specifics of the relations below:"""


def case_ledger_lines(graph, case_props, case_reasons=None,
                      semantics=C.DEFAULT_SEMANTICS):
    """The append-only case ledger: claims in the order written, each
    edge attached at its later-written endpoint (strict edges once both
    ends exist; defeasible edges once their link text exists). Shared by
    the combined annotation calls and the repair-time case block. Edge
    lines spell out the number's effect per `semantics`."""
    from . import reasons as _reasons
    case_reasons = case_reasons or {}
    incident = {}
    for e in graph["edges"]:
        incident.setdefault(e["source"], []).append(e)
        incident.setdefault(e["target"], []).append(e)
    lines, seen = [], set()
    for k in case_props:
        seen.add(k)
        lines.append(f'  - {k}: "{case_props[k]}"')
        for e in incident.get(k, ()):
            other = e["target"] if e["source"] == k else e["source"]
            if other in seen:
                key = (e["source"], e["target"])
                if _reasons._is_strict(e) or key in case_reasons:
                    lines.append(_reasons.edge_case_line(
                        e, case_reasons.get(key), semantics))
    return lines


def render_case_block(graph, case_props, case_reasons=None,
                      semantics=C.DEFAULT_SEMANTICS):
    """The repair-time full-visibility block (combined mode): the case
    ledger under an immutability/independence header. None when there is
    nothing to show."""
    if not case_props:
        return None
    return "\n".join([_REPAIR_CASE_HEADER]
                     + case_ledger_lines(graph, case_props, case_reasons,
                                         semantics))


_UC_PHRASING = ("phrase this node as a conclusion that, if established, "
                "makes THAT edge's causal link INOPERATIVE — it voids the "
                "edge (think 'the safeguard that normally lets the cause "
                "act was absent', 'the mechanism was blocked that once', "
                "'the arrangement was never in force'); it argues neither "
                "for nor against either of the edge's propositions. The "
                "test: in the absence of the cause claim, your claim "
                "ALONE must not make the outcome more or less likely — "
                "and it must not by itself make the cause more or less "
                "likely to hold either; it speaks only to whether the "
                "cause's influence on the outcome carries. Name any of "
                "the main case's arrangements, institutions, or "
                "apparatus you touch with the exact names the case "
                "already uses — never a bare definite whose referent "
                "lives in another claim")


def _own_order_combined(graph, chunk):
    """Top-down within-chunk order for the combined path: a node comes
    AFTER every own node it feeds — every target is annotated before its
    sources, so each node's call can write ALL of its outgoing edge text
    against fixed targets. An undercutter head additionally comes AFTER
    the source of the edge it attacks: by its turn the attacked edge and
    both its endpoints are all written. (Conjunction links are ordered
    like plain feed links; the conjunctive-conclusion embedding needs its
    own combined-mode handling — a known TODO.) Topological with the
    original own-order as tiebreak; falls back to original order on an
    (impossible in a DAG) cycle."""
    own = list(chunk["own"])
    own_set = set(own)
    after = {n: set() for n in own}          # n comes after these
    for e in graph["edges"]:
        if e["source"] in own_set and e["target"] in own_set:
            after[e["source"]].add(e["target"])
        ucs = (e.get("undercutter_ids")
               or ([e["undercutter_id"]] if e.get("undercutter_id") else []))
        for uc in ucs:
            if uc in own_set and e["source"] in own_set:
                after[uc].add(e["source"])
    for g in chunk.get("conjunctions") or []:
        for m in g["sources"]:
            if m in own_set and g["target"] in own_set:
                after[m].add(g["target"])
    order, placed, pending = [], set(), list(own)
    while pending:
        ready = [n for n in pending if after[n] <= placed]
        if not ready:
            order.extend(pending)            # cycle guard
            break
        order.extend(ready)
        placed.update(ready)
        pending = [n for n in pending if n not in placed]
    return order


def annotate_chunk_with_edges(client, graph, chunk, topic, *,
                              other_domains=None, strand_map=None,
                              node_strands=None, hypothesis=None,
                              hyp_id=None, case_props=None,
                              case_reasons=None, loadbearing=False,
                              min_words=None, max_words=None,
                              semantics=C.DEFAULT_SEMANTICS):
    """COMBINED node+edge annotation, TOP-DOWN: one call per node writes
    the node's proposition AND the relation clauses for ALL of its
    OUTGOING edges. Annotation runs hypothesis-outward — every node the current
    node feeds into is annotated before it — so each outgoing edge's
    target is fixed by its source's turn, and incoming edges are never
    written at a target's call (each belongs to its source). An
    undercutter head is ordered after the source of the edge it attacks,
    so the attacked inference and both its endpoints are all written by
    the undercutter's turn. Conjunctive conclusions need their own
    combined-mode handling (their proposition embeds member propositions
    that do not exist yet under this order) — a known TODO; conjunction
    links are ordered like plain feed links for now.

    Layout is cache-shaped for the harness path, which caches the SYSTEM
    prompt across its one-turn sessions but never the user message: all
    run-stable context — world, tone, bounds, hypothesis, and the STRAND
    MAP when `strand_map` is given (the stage-1 plan as shared
    background: every strand's label, domain, and planned materials,
    framed as a quarry rather than a blueprint) — is appended to the
    system prompt. The USER message carries only the immutability header,
    THE CASE SO FAR — an append-only ledger of every written claim
    (id-keyed) and every written inference (edge id, LR effect, link
    text) in the order written — and the per-call tail: YOUR NODE (role,
    neighbourhood: what it acts on, fellow causes and the independence
    demand, undercut relations, what will later feed it), YOUR STRAND
    (`node_strands`: the node's own strand label + domain and the labels
    of the strands to stay out of; falls back to the DOMAINS TO AVOID
    note fed by `other_domains` — a plain list applied to every node, or
    a {node_id: [domains]} dict), and YOUR EDGES (the edges to write,
    orientation spelled out).

    Requires annotate_mode="serial" (the ordering must be globally
    targets-first). Returns (ChunkAnnotation with theme="" — nothing
    consumes the theme — and {(source, target): assembled reason text}).
    A reason pair that fails validation twice is ABSENT from the result
    (the pipeline reports the edge unreasoned; step 3 / healing
    regenerate it); a proposition that fails twice raises ValueError.
    `semantics` (calibration.SEMANTICS) picks how each edge's number is
    spelled out in the ledger and the YOUR EDGES block."""
    from . import reasons as _reasons
    C.check_semantics(semantics)
    sysp = combined_system_prompt(loadbearing)
    nmap = {n["id"]: n for n in graph["nodes"]}
    emap_in, emap_out = {}, {}
    for e in graph["edges"]:
        emap_in.setdefault(e["target"], []).append(e)
        emap_out.setdefault(e["source"], []).append(e)
    conj_of_target = {g["target"]: g
                      for g in graph.get("conjunctions") or []}
    conj_sources = {t: list(g["sources"])
                    for t, g in conj_of_target.items()}

    # ── run-stable context RIDES IN THE SYSTEM PROMPT (byte-identical
    # for every call of the run). Measured on the Claude Code harness
    # path (2026-08-26): the CLI's one-turn sessions cache the system
    # prefix reliably but NEVER the user message — its cache breakpoint
    # sits at the end of the whole message, and each call's per-node tail
    # breaks the prefix match, so user-side static content was re-written
    # to cache on every call. Everything byte-stable therefore goes in
    # the system prompt; the user message carries only the growing ledger
    # and the per-call tail. (The API path caches the system prompt the
    # same way, so nothing is lost there.)
    ctx = ["", f"World: {topic.world}", f"Tone: {topic.tone}"]
    if hypothesis:
        ctx.append(f"The overall debate is about whether: {hypothesis}")
    if min_words or max_words:
        if min_words and max_words:
            bound = f"between {min_words} and {max_words} words"
        elif min_words:
            bound = f"at least {min_words} words"
        else:
            bound = f"at most {max_words} words"
        ctx.append(f"LENGTH: every proposition must be {bound} long.")
    if strand_map:
        ctx += ["", "STRAND MAP — the plan behind the case. Each "
                "strand is one independent line of causation acting on "
                "the hypothesis, with its own territory; no strand may "
                "draw on another's. The "
                "entries under a strand are its planned MATERIALS: "
                "related but distinct sub-topics of that one strand, "
                "with no particular hierarchy or order among them. "
                "They are a quarry, not a blueprint — draw on one "
                "where it fits your claim's role and the case so far, "
                "adapt or replace it freely; the skeleton and the "
                "case ledger always rule."]
        for s in strand_map:
            ctx.append(f"  [{s['label']}] {s['domain']}")
            ctx += [f"      * {r}" for r in s.get("rungs") or []]
    sysp = sysp + "\n" + "\n".join(ctx)
    prefix = [_CASE_HEADER]

    def _ledger(case, case_lr):
        return case_ledger_lines(graph, case, case_lr, semantics)

    def _fellow_label(f, case):
        return f"{f} (written above)" if f in case else f"{f} (written later)"

    order = _own_order_combined(graph, chunk)
    case = dict(case_props or {})
    case_lr = dict(case_reasons or {})
    kept, lr_texts = {}, {}
    taken_keys = {" ".join(str(p).strip().lower().split())
                  for p in case.values()}
    for nid in order:
        # the edges this call writes: ALL of the node's outgoing
        # defeasible edges — every target is already annotated (top-down)
        pairs = [e for e in emap_out.get(nid, ())
                 if not _reasons._is_strict(e) and e["target"] in case]

        # ── YOUR NODE: role + neighbourhood ──
        role = chunking._ROLE.get(nmap[nid].get("ntype"), "claim")
        nb = [f"YOUR NODE — {nid} [{role}]:"]
        if chunk["kind"] == "undercut":
            nb.append("  - it belongs to a SIDE-DEBATE: a self-contained "
                      "sub-argument, distinct in grounding from the main "
                      "case, whose conclusion voids a causal link "
                      "elsewhere (the cause does not act on its outcome "
                      "when it holds). When your claim touches the "
                      "main case's arrangements, institutions, or apparatus, "
                      "NAME them with the exact names the case has "
                      "already used — never a bare definite ('the "
                      "network's digitisers', 'the certified recording "
                      "chain') whose referent lives in another claim")
        for e in emap_out.get(nid, ()):
            t, eid = e["target"], _reasons.edge_id(e)
            if _reasons._is_strict(e):
                nb.append(f"  - it STRICTLY brings about {t} (edge {eid}; "
                          f"strict edges carry no relation)")
            else:
                nb.append(f"  - it is a CAUSE of {t} (edge {eid} — you "
                          f"write its relation in this call, see YOUR "
                          f"EDGES)")
            fellows = sorted(({o["source"] for o in emap_in.get(t, ())}
                              | set(conj_sources.get(t, ()))) - {nid})
            if fellows:
                lab = ", ".join(_fellow_label(f, case) for f in fellows)
                nb.append(f"    fellow causes of {t}: {lab} — this node "
                          f"must be a genuinely INDEPENDENT causal factor "
                          f"from each of them (different actors, "
                          f"conditions, mechanisms)")
            ucs = (e.get("undercutter_ids")
                   or ([e["undercutter_id"]]
                       if e.get("undercutter_id") else []))
            for uc in ucs:
                status = ("written above" if uc in case
                          else "written at its own turn")
                nb.append(f"    the edge {eid} [{nid} -> {t}] is "
                          f"attacked by undercutter {uc}: a separate "
                          f"claim that voids this link ({status})")
        for e in graph["edges"]:
            ucs = (e.get("undercutter_ids")
                   or ([e["undercutter_id"]]
                       if e.get("undercutter_id") else []))
            if nid in ucs:
                # ordering guarantees the attacked edge and both its
                # endpoints are already in the case ledger
                nb.append(f"  - it UNDERCUTS edge {_reasons.edge_id(e)} "
                          f"[{e['source']} -> {e['target']}] — that "
                          f"causal link and its relation text appear in "
                          f"the case above: {_UC_PHRASING}")
        feeders = [e for e in emap_in.get(nid, ())]
        if feeders:
            def _feed(e):
                direction, word = C.lr_to_phrase(e["lr"]) \
                    if not _reasons._is_strict(e) else ("strict", "strict")
                lab = ("strict" if direction == "strict"
                       else f"{word} {'promoter' if direction == 'support' else 'inhibitor'}")
                return f"{e['source']} (edge {_reasons.edge_id(e)}, {lab})"
            nb.append(f"  - its CAUSES, written after this one: "
                      f"{', '.join(_feed(e) for e in feeders)} — "
                      f"separate conditions, acts, or events will act on "
                      f"it; write an OUTCOME that such causes could "
                      f"bring about or hold off")

        # ── YOUR STRAND / DOMAINS TO AVOID + YOUR EDGES + the ask ──
        tail = [""] + nb
        ns = (node_strands or {}).get(nid)
        if ns is None and strand_map:
            # a mint can land mid-chunk: an undercutter co-owned with the
            # attacked edge's own chunk misses the pipeline's per-chunk
            # strand snapshot, so its strand resolves here, at node time,
            # from the live registry
            reg = {h.edge: h.undercutter_domain
                   for h in getattr(topic, "undercut_hints", []) or []}
            for e in graph["edges"]:
                mkey = f"{e['source']}->{e['target']}"
                if mkey not in reg:
                    continue
                ucs = (e.get("undercutter_ids")
                       or ([e["undercutter_id"]]
                           if e.get("undercutter_id") else []))
                if any(nid == uc or nid in
                       chunking.evidence_cone(graph, uc) for uc in ucs):
                    ns = {"label": f"{mkey}/undercutter",
                          "domain": reg[mkey],
                          "avoid": [s["label"] for s in strand_map]}
                    break
        if ns:
            tail.append("")
            tail.append(f"YOUR STRAND: [{ns['label']}] — {ns['domain']}")
            if ns.get("avoid"):
                tail.append("Ground this node inside your strand's "
                            "territory. Do NOT draw on the other "
                            "strands' territories or materials — in "
                            "particular: "
                            + ", ".join(f"[{a}]" for a in ns["avoid"]))
            # minted undercutter strands are resolved at NODE time (a
            # mint can land mid-chunk, after the chunk's strand snapshot)
            minted_now = [(f"{h.edge}/undercutter", h.undercutter_domain)
                          for h in getattr(topic, "undercut_hints", [])
                          or []]
            am = [(lb, d) for lb, d in minted_now if lb != ns["label"]]
            if am:
                tail.append("Also avoid the undercutter strand(s) named "
                            "during annotation:")
                tail += [f"  - [{lb}] {d}" for lb, d in am]
        else:
            doms = (other_domains.get(nid)
                    if isinstance(other_domains, dict) else other_domains)
            if doms:
                tail.append("")
                tail.append("DOMAINS TO AVOID — other strands of this "
                            "case already occupy these subtopics; keep "
                            "this node's grounding out of all of them:")
                tail += [f"  - {d}" for d in doms]
        if pairs:
            tail.append("")
            tail.append("YOUR EDGES — write the RELATION (two clauses) "
                        "for each of these edges in this call:")
            for e in pairs:
                tail += _reasons.combined_edge_ask_lines(e, nid, semantics)
            ask = (f"Return the proposition for {nid} ONLY (one entry, "
                   f"keyed to exactly {nid}) and the two clauses for EACH "
                   f"edge under YOUR EDGES, keyed by the exact source "
                   f"and target ids shown (mechanism: how this cause "
                   f"brings its outcome about or holds it off; exception: "
                   f"how the outcome can still go the other way despite "
                   f"it — both with the cause holding).")
        else:
            ask = (f"Return the proposition for {nid} ONLY — one entry, "
                   f"keyed to exactly {nid}.")

        # ── mint the undercutter strand's domain at the source's turn ──
        # (only now does the attacked inference's actual text exist, so
        # the domain can fit what really landed there; the call runs at
        # high effort — see client.KIND_EFFORT["annotate_edges_uc"])
        minted_keys = {h.edge for h in
                       getattr(topic, "undercut_hints", []) or []}
        mint = []
        for e in emap_out.get(nid, ()):
            mkey = f"{e['source']}->{e['target']}"
            ucs = (e.get("undercutter_ids")
                   or ([e["undercutter_id"]]
                       if e.get("undercutter_id") else []))
            if ucs and e["target"] in case and mkey not in minted_keys:
                mint.append((mkey, ucs))
        if mint:
            tail.append("")
            tail.append("NAME THE UNDERCUTTER STRAND(S) — the causal "
                        "link(s) you just wrote are each attacked by an "
                        "UNDERCUTTER: a separate side-debate, written "
                        "after this call, whose claims argue that the "
                        "cause does not act on the outcome this time "
                        "(arguing neither for nor against either "
                        "endpoint). For each, return one "
                        "`undercutter_domains` entry — a short "
                        "noun-phrase label plus a one-line description of "
                        "the territory that side-debate's claims will "
                        "draw on. It must be about that link's "
                        "operation, yet draw through a channel "
                        "DISJOINT from every strand in the STRAND MAP — "
                        "their domains AND their planned materials — and "
                        "from this claim's own grounding: different "
                        "records, different instruments, different "
                        "people. It must NOT be another discretionary "
                        "action by an actor or institution whose conduct "
                        "any strand reads (one actor's decisions all flow"
                        " from one underlying assessment and would rise "
                        "and fall together); prefer definitional, "
                        "procedural, technical, or third-party "
                        "conditions.")
            for mkey, ucs in mint:
                tail.append(f"  - the {mkey} link, undercut by "
                            f"{', '.join(ucs)} (return key \"{mkey}\")")
            ask += (" Also return one undercutter_domains entry per "
                    "link listed above, keyed by the exact edge "
                    "key shown.")
        tail += ["", ask]

        user = "\n".join(prefix + _ledger(case, case_lr) + tail)
        want_pairs = {(e["source"], e["target"]): e for e in pairs}
        pair_ok, prop_err = {}, "no attempt"
        mint_ok = {}
        for _attempt in range(2):
            ann = client.structured(
                kind="annotate_edges_uc" if mint else "annotate_edges",
                schema=(NodeAnnotationWithEdgesUC if mint
                        else NodeAnnotationWithEdges),
                system=sysp, user=user)
            errs = []
            for mkey, _ucs in mint:
                if mkey in mint_ok:
                    continue
                got_d = next((d.undercutter_domain for d in
                              getattr(ann, "undercutter_domains", [])
                              if d.edge == mkey
                              and d.undercutter_domain.strip()), None)
                if got_d is None:
                    errs.append(f"missing undercutter_domains entry for "
                                f"edge key \"{mkey}\"")
                else:
                    mint_ok[mkey] = got_d.strip()
            if nid not in kept:
                p = next((q for q in ann.propositions
                          if q.node_id == nid), None)
                if p is None:
                    prop_err = ("no proposition keyed to EXACTLY this id "
                                "was returned — use the full id string "
                                "verbatim")
                else:
                    prop_err = _prop_error(p.proposition,
                                           min_words=min_words,
                                           max_words=max_words)
                    key = " ".join(p.proposition.strip().lower().split())
                    if prop_err is None and key in taken_keys:
                        prop_err = ("duplicates a claim already written "
                                    "in the case — write genuinely "
                                    "different substance")
                    if prop_err is None:
                        kept[nid] = p
                        taken_keys.add(key)
                if nid not in kept:
                    errs.append(f"the proposition for {nid}: {prop_err}")
            got = {(r.source, r.target): r for r in ann.reasons
                   if (r.source, r.target) in want_pairs}
            for pk, e in want_pairs.items():
                if pk in pair_ok:
                    continue
                r = got.get(pk)
                if r is None:
                    errs.append(f"missing clause pair for edge "
                                f"{_reasons.edge_id(e)} [{pk[0]} -> "
                                f"{pk[1]}]")
                    continue
                bad = []
                for label, clause in (("mechanism", r.mechanism),
                                      ("exception", r.exception)):
                    n = len(_reasons._clause(clause).split())
                    if not 4 <= n <= 30:
                        # stated target stays stricter than the enforced
                        # slack, same as the split reason path
                        bad.append(f"{label} for edge {pk[0]} -> {pk[1]} "
                                   f"is {n} words (want 8-16): {clause!r}")
                if bad:
                    errs.append("; ".join(bad))
                else:
                    pair_ok[pk] = _reasons.assemble_relation(
                        r.mechanism, r.exception)
            if not errs:
                break
            user = (user + "\n\nYOUR PREVIOUS ATTEMPT was rejected:\n"
                    + "\n".join(f"  - {m}" for m in errs)
                    + "\nReturn the corrected output for this node again "
                      "— the proposition (keyed to exactly the id) and "
                      "the two clauses for each edge under YOUR EDGES.")
        if nid not in kept:
            raise ValueError(f"annotation failed for {nid} ({prop_err})")
        case[nid] = kept[nid].proposition
        lr_texts.update(pair_ok)             # failed pairs stay absent
        case_lr.update(pair_ok)
        # commit minted undercutter domains to the topic's registry (the
        # undercutter chunk is ordered after this call, so its strand
        # exists by its turn); a persistently missing mint degrades soft:
        # the undercutter cluster simply stays strand-less
        for mkey, dom in mint_ok.items():
            topic.undercut_hints.append(
                UndercutHint(edge=mkey, undercutter_domain=dom))
    # theme "" by design: nothing downstream consumes the chunk theme, so
    # the combined call does not ask for one (see NodeAnnotationWithEdges)
    return (ChunkAnnotation(theme="",
                            propositions=[kept[n] for n in chunk["own"]]),
            lr_texts)


# ── plan mode: coordinate chunk themes + seam descriptors up front ─────────
PLAN_SYSTEM = """\
You are planning the chunks of an argument graph for a fictional debate before
each chunk is written up. Each CHUNK is a small cluster of claims; chunks join
at SEAMS — a causal link from a node in one chunk to a node in another
(arrows run from cause to effect).

Do two things:
  1. Give each chunk a THEME: a specific sub-topic (within its branch domain and
     the world) that its claims will explore. Two chunks joined by a seam must be
     thematically CLOSE — close enough that the source claim is plausibly a
     cause of the target claim — but DISTINCT: neither may cover the other's
     ground or restate it. Non-adjacent chunks should read as clearly separate
     lines of causation.
  2. For each seam, write a one-line DESCRIPTOR of what that specific connection
     is about: the shared ground where the source claim meets the target claim,
     so both chunks can be written to meet there without overlapping.

Use the chunk ids and node ids exactly as given."""


def plan_annotation(client, graph, chunks, topic, node2domain):
    """Plan mode: ONE call assigning each chunk a theme and each seam a link
    descriptor, so parallel annotation keeps adjacent chunks thematically close
    but distinct. Returns (theme_of {chunk_id: theme},
    seam_of {(source, target): descriptor})."""
    nmap = {n["id"]: n for n in graph["nodes"]}
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}

    def domain(c):
        return next((node2domain[n] for n in c["own"] if n in node2domain), None)

    def roles(c):
        return ", ".join(f"{nid}:{chunking._ROLE[nmap[nid]['ntype']]}"
                         for nid in c["own"])

    seams = [(e["source"], e["target"], e) for e in graph["edges"]
             if owner[e["source"]] != owner[e["target"]]]

    lines = [f"World: {topic.world}", f"Tone: {topic.tone}",
             f"Hypothesis: {topic.hypothesis}", "",
             f"CHUNKS ({len(chunks)}):"]
    for c in chunks:
        d = domain(c)
        lines.append(f"  - {c['id']} [{c['kind']}]"
                     + (f" domain: {d}" if d else "")
                     + f"; nodes: {roles(c)}")
    lines += ["", "SEAMS (source_node -> target_node, the connecting inference):"]
    for s, t, e in seams:
        direction, word = chunking._edge_phrase(e)
        rel = ("STRICTLY implies" if direction == "strict"
               else "supports" if direction == "support" else "argues against")
        strg = "" if direction == "strict" else f" ({word})"
        lines.append(f"  - {s} {rel} {t}{strg}   [chunk {owner[s]} -> "
                     f"chunk {owner[t]}]")
    lines += ["", f"Return a theme for every chunk id and a descriptor for "
              f"every seam ({len(seams)} seams)."]

    plan = client.structured(kind="plan", schema=AnnotationPlan,
                             system=PLAN_SYSTEM, user="\n".join(lines))
    theme_of = {c.chunk_id: c.theme for c in plan.chunks}
    seam_of = {(s.source, s.target): s.descriptor for s in plan.seams}
    return theme_of, seam_of
