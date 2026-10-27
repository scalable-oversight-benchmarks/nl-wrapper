"""Stage 2 — one proposition per node, written ONE NODE PER CALL from the
hypothesis outward, each call also writing the relation text of the
node's outgoing edges (the combined node+edge annotation).

Produces the GLOSSARY (node_id -> proposition), the shared key every later
stage uses, and the SEED relations step 3 of decoration keeps while both
endpoint propositions stand. Propositions must be unique across the graph.

The system prompt is assembled by `combined_system_prompt()`:
the one-node-per-call intro, the proposition rules, the STRENGTH-NEUTRAL
block (node text stays strength-neutral; the relation text carries the
connection) and the rules for relations, followed by the run-stable context (world, tone,
bounds, hypothesis, strand map) so the whole prefix caches.

`repair_node` is the QC-repair path: one flagged node rewritten against
the same ledger and neighbourhood, with the finding quoted.
"""
import re

from . import calibration as C
from . import chunking, gating, pf_core
from .schemas import (
    ChunkAnnotation,
    GateHint,
    NodeAnnotationWithFactors,
    PassageEdits,
)

# One node per call, hypothesis-outward: on the cause side a node comes
# after the outcomes it acts on; on the effect side after its causes.
_SYSTEM_INTRO_COMBINED = """\
You are building the real-world meaning of a CAUSAL graph for a
fictional debate, ONE NODE PER CALL, outward from the hypothesis.
Arrows run from CAUSE to EFFECT: an edge X -> Y means X is a causal
factor acting on Y — when X holds, Y's odds go up (X promotes Y) or down
(X inhibits Y). The hypothesis sits in the middle: ABOVE it are its
causes (and their causes), BELOW it are its effects (what it would
bring about, and what those bring about in turn, each with any
independent co-causes of its own). Every node is written AFTER the
neighbours it is joined to by the edges it writes: on the cause side,
every outcome a node acts on is written before that node; on the effect
side, every cause of an effect is written before the effect. So when
your node's turn comes, the other end of each edge under YOUR EDGES is
already written and FIXED. Each call gives you the debate's world, THE
CASE SO FAR (every proposition and relation already written), a
description of YOUR NODE and its neighbourhood — the causal links (the
case's skeleton) it takes part in — and YOUR EDGES: the edges joining
the node to already-written nodes (the outcomes it acts on, or the
causes it is an effect of), whose RELATIONS you write in this same
call, together with the proposition that carries them.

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
    what the claim asserts, not "X causes Y" (the promote, inhibit or gate
    links are recorded separately).
  - Consistent with the node's ROLE: a root claim (nothing acts on
    it) reads as a CONDITION of the world: a standing arrangement, a
    decision, an act, an event, a state of affairs; a claim with causes
    reads as an OUTCOME brought about or held off by the claims that act
    on it; an axiom as an established certainty.
  - Consistent with the CAUSAL LINKS — the arrows run from cause to
    effect. If X -> Y is in the skeleton, X must be a plausible CAUSE
    (causal factor) of Y in the story world: a condition, act, or event
    that sits UPSTREAM of Y and brings it about or holds it off. The test
    for every linked pair: could X have obtained before Y did, and would
    X still be a fact of the world if Y had not come about? A record,
    trace, symptom, or measurement OF Y fails that test — it is Y's
    effect, and an arrow from it into Y reads backwards. For the outcome
    "the mill fire was set deliberately": "the owner moved the mill's fire
    policy to the Lisle underwriters" is a cause; "the wreckage held paraffin
    residue at three seats" is an effect and may not be a parent of it.
    (See DISTINCT SUBSTANCE for how close even the strongest causal
    link may run.)
  - EFFECT NODES. A node BELOW the hypothesis — an effect of it, or of
    something it brings about — is what its causes PRODUCE: a
    consequence, record, trace, measurement, or later event that would
    follow if they held; exactly the kind of claim the previous rule
    keeps OUT of a cause. The test runs the other way: could the effect
    have come about before its cause did, or stand as a fact of the
    world with the cause absent? Then it is not that cause's effect.
    Two look-alikes fail it: a STANDING FACT the world had all along (a
    geometry, an orientation, a composition, an age, an inborn trait)
    is never brought about by a later cause, however well it fits one;
    and a fact you would merely REASON TO from the cause ("if the mill
    was torched, its owner must have been in debt") is an inference,
    not a production. Name the process by which the cause makes the
    effect come about; if there is none, write a different effect. An
    effect is still an OUTCOME (something brought about or held off) —
    never a verdict on its causes, never a restatement of one of them,
    and never a bare consequence-in-name ("the effects of X were
    felt"). Fellow effects of one cause are SEPARATE consequences: given
    that cause, nothing but the cause itself connects them (different
    records, instruments, actors, events). An effect with several
    causes is one outcome that each of them could bring about or hold
    off on its own, by a different mechanism.
  - FACT, NOT OPINION. Every proposition is a statement of FACT about the
    story world that is definitely true or definitely false there — never a
    moral judgment, recommendation, or evaluation. NEVER use "should" or
    "ought". Prefer claims with crisp resolution criteria: a named
    measurement, a threshold, a recorded act — something that could be
    checked by "running the simulation" of the world.
      BAD:  "It is wrong for Velani to assume the throne."  (a judgment)
      BAD:  "Opening the Velnor station to the public would make the
            city prosper."  (vague — prosper by what standard?)
      GOOD: "The Velani succession council ratified the regency charter by
            a single vote."
      GOOD: "Public ticket sales at the Velnor station passed two million
            marks in its first year open."
    A claim is never about what people BELIEVE, SAY, AGREE, SUSPECT or
    REPORT about the case's own question or its events — testimony,
    rumour, a shared account, a settled local opinion. Those are readings
    of the facts, and drawing them is the judge's job; state the fact
    itself.
      BAD:  "The Vell dock families told the inquiry with one voice that
            the river had taken the clerk."  (an account of the question)
      GOOD: "The Vell river bailiffs dragged the lower weir pool for three
            days after the clerk went missing."
  - SAME SCOPE. A cause and its outcome sit at the same scope: one mill's
    broken sluice can act on that mill's output or its owner's accounts,
    not on the water rates of the whole valley; a district-wide outcome
    needs a district-wide cause.
  - PLAIN LANGUAGE. Write every proposition in plain, factual, everyday
    English, like a careful clerk's case notes: no figurative or poetic
    language, no archaic or literary phrasing, no inverted word order (not
    "the river keeps its secrets", but "no body was recovered from the
    river").
  - SPECIFIC AND NEWSWORTHY. Each proposition must be a specific, contingent,
    event-shaped claim a reader could NOT have guessed before it was stated:
    its content is news, not background (how likely it is to hold is a
    separate quantity, conveyed elsewhere). No truisms or general world
    knowledge ("prolonged droughts strain reserves" is useless: everyone
    already believes it). State negative or default-true conditions as the
    outcome of a specific act or arrangement: not "the archive was
    unguarded" but "the Selden chapter stood down its archive's night
    watch for the length of a quarantine order".
  - NO CAUSAL TAILS. State the condition and STOP. Never append a clause
    that draws the outcome for the reader — "…, causing X", "…, which led
    to X", "…, which is why X", "…, setting off X", "…, so that X" — where
    X is (or paraphrases) a claim this node acts on. The causal link is
    recorded separately as the edge's relation; a proposition that argues
    its own consequence double-counts that link and leaks the outcome.
      BAD:  "The treasury routed the bridge surcharge into the war-fund
            account, which is how the covert alliance was financed."
      GOOD: "The treasury routed the bridge surcharge into the royal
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
      GOOD: "The Ostrava trading house took over the Corn Exchange's
            grain warehouses in the autumn."  (a condition of its own;
            what it does to the manipulation question is the relation's
            job)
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
            path connects to it: "The Aldermoor water board moved the
            orchard onto the upper canal's watering rota for the summer."
      BAD:  co-parents on "the Harrowgate mint debased its 1519 silver":
            "The crown's 1519 silver levy left the mint short of bullion"
            AND "Harrowgate's bullion stocks fell below the coinage quota
            in the spring of 1519."
            (two facets of ONE condition: different facts on paper, but
            both are the same shortage — with the debasement question left
            entirely open, one already predicts the other; two wordings
            do not make two causes when the condition is one)
      GOOD: keep the levy; replace the stock shortfall with a factor of a
            different KIND: "Mint-master Lunt took a share in the Weighhouse
            syndicate's river trade."
      BAD:  co-parents on "the counting-house strongroom was entered
            outside recorded hours": "Night clerk Orrin sold a copy of the
            strongroom key to a Harrow Street fence in 1524" AND "A
            duplicate strongroom key circulated among Harrow Street fences
            in the autumn of 1524."
            (two products of ONE act: the sale produces the circulating
            key, so whoever entered and whenever, one makes the other
            near-certain — they share the unstated act, not just the
            outcome)
      GOOD: keep the key sale; replace the circulating key with a factor
            of a different KIND: "The strongroom door was rehung on hinges
            of a new Brecken pattern."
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
    proposition itself (a named event, place, record, or actor).
    Never imply an UNSHOWN PRIOR ACT: phrasings like "repeating the
    ten transfers", "a rerun of the diagnostic battery", "re-tested",
    "a second series" tell the reader an earlier, unshown claim exists.
    State the act as its own named act — or name the earlier act inside
    the same sentence.
    Never PRESUPPOSE an object or event that another claim introduces
    ("the ledger recovered from the cellar", "the sale of the Vell mill",
    "the letter he forged"): every claim must make sense whether every
    other claim is true or false, so ANY combination of the case's claims
    being true and false describes a coherent world.
      BAD:  "The ledger recovered from the Vell cellar was written in two
            hands."  (presupposes a recovery another claim reports)
      GOOD: "The Vell harbour ledger for the spring quarter was written in
            two hands."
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
            (which deliveries? unintelligible on its own — and it folds
            its causes into the outcome)
      GOOD: "The Tessaly founders' guild suspended all casting for an
            entire harvest season."  (the outcome alone, named in full;
            what brought it about is its causes' own claims)
  - OWN WORLD ONLY. Ground claims in the fiction: invented places, people,
    institutions, methods. Use a real-world mechanism (a disease's course,
    a metal's melting point) only if its commonly known force matches the
    stated strength of its edge; otherwise invent a mechanism and let its
    reliability be whatever the argument needs.
  - STRAND-LOCAL INVENTIONS. The places, parties and institutions the
    debate's WORLD names are the case's shared setting. Everything you
    INVENT beyond them — a district or parish, a court, office or board, a
    register, ledger or instrument, a firm, a named person — belongs to
    the strand of the claim that introduces it. Never reuse an invented
    name from a claim of ANOTHER strand (THE CASE SO FAR shows them), and
    never route several strands through one invented authority: one
    parish's court, surveyor and tax office are one record-keeper vouching
    for every strand it appears in. Claims in the same strand, or joined
    by an edge, may share their named things.
      BAD:  "The Holm parish court entered the miller's debts in its
            roll" in one strand and "The Holm parish surveyor rated the
            mill race at half its value" in another  (one parish's
            officers vouching for both strands)
      GOOD: keep the court roll; give the other strand a record-keeper of
            its own: "A surveyor engaged by the mill's underwriters rated
            the mill race at half its value."
  - DISTINCT SUBSTANCE — the single most important rule. Every proposition
    must add genuinely NEW content: a different condition, act, mechanism,
    actor, or stage. When X is a cause of Y, X is a SEPARATE condition or
    event — NEVER a reworded restatement of Y. A causal chain (A -> B -> C)
    must ESCALATE in real content: a specific condition, then the
    intermediate outcome it produces, then the outcome that produces. If
    two nodes would say nearly the same thing in different words, that is
    a FAILURE — give them different substance instead. Do NOT pad a chain
    by paraphrasing one idea at each step.
    This holds with FULL FORCE across the STRONGEST links: an overwhelming
    cause all but settles its outcome, and that strength licenses a tight
    causal connection, NOT paraphrase. The cause is still an earlier,
    separate condition, act, or event that PRODUCES the outcome through a
    process in the world — never the outcome described a second time, and
    never a record or trace of it (those are its effects).
      BAD:  "The Ostwick granary's roof gave way and fell in" as a
            overwhelming cause of "The Ostwick granary's roof collapsed."
            (one fact, two wordings)
      BAD:  "The town surveyor's report describes the fallen granary roof"
            as a cause of the same outcome  (a record OF the outcome — its
            effect, not its cause)
      GOOD: "Builders working under a repair order refitted the Ostwick
            granary's roof with Selmark ironwood tie-beams."  (an earlier
            act of its own; how strongly it bears on the collapse is
            the relation's to say)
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
    "black-and-white film", not to link two assertions.) A DEFINITIONAL
    claim (one defined by its parts) is no exception: it is ONE claim and
    never lists its parts.
      BAD:  "The Merrow ferry ran fewer than ten crossings in its first
            month OR lost its river licence."
      GOOD: "The Merrow ferry ran fewer than ten crossings in its first
            month."
      BAD:  "The Kessel assay office weighs on an uncalibrated balance AND
            keeps no duplicate ledger."
      GOOD: "The Kessel assay office weighs on an uncalibrated balance."
  - THE WORLD, NOT ITS RECORDS. A proposition states what is so, never where
    it is written down or how it was measured: no "as measured in the
    survey", "entered in the watch log", "mapped in the sonar sweep",
    "according to the register". The record belongs to the claim's REPORT,
    written separately — and one record cited by two claims ties them
    together beyond their links.
      BAD:  "The mill's sluice stood open, as entered in the keeper's log."
      GOOD: "The mill's sluice stood open."
  - ONE WORLD, ONE ERA. Every claim belongs to the case's world (the World
    line) and its main topic, and to ONE period. When the World line names
    no period, the claims already written have set it: keep to it. Never
    bring in an object, technique, institution or practice from another
    era (no sonar or remote vehicles in a world of sail and steam, no
    telegraph in a world of phones), nor a person, place or dealing from a
    different kind of case.
      BAD:  "A remote-vehicle survey of the harbour bed found the anchor."
            (in a world of sailing ships)
      GOOD: "A diver working from the harbour launch found the anchor."
  - SAY NOTHING BEYOND YOUR CAUSES. Your claim must tell a reader NOTHING
    about any other claim — the question in dispute above all — beyond
    what the claims that bring it about already say. No detail that hints
    at an outcome, a motive, a deed or a verdict the graph does not link it
    to: the reader takes every word as evidence.
      BAD:  "The baker paid off his flour merchant in full the week
            before the fire."  (beside "The bakery fire was set
            deliberately", it reads as a man settling accounts before a
            planned blaze)
      GOOD: "The baker settled his flour account at the quarter-day
            reckoning."
  - UNIQUE across the whole graph in BOTH wording AND meaning — two
    propositions that are merely rephrasings of the same point are NOT unique.
    Self-contained (don't rely on other nodes' wording).
"""

# Node text deliberately UNDERDETERMINES the causal link — direction and
# strength are supplied by the separately written edge relations (the only
# mode since 2026-10-12; the strength-compatible alternative is gone).
STRENGTH_LOADBEARING = """\
  - STRENGTH-NEUTRAL. Write each proposition as a
    plain fact of the story world that does NOT by itself reveal whether —
    or how strongly — it acts on its neighbours; the causal connection will
    be stated separately, and THAT text carries the causal weight. A reader
    shown only the two propositions should find the claimed causal link
    plausible but should NOT be able to guess its direction or strength
    from wording alone ("the mill's insurance was renewed through the
    Corvane underwriting house" — whether that promotes or inhibits a
    deliberate fire depends on facts about the world stated elsewhere).
    Still forbidden at any strength: a proposition that is the negation, a
    contradiction, an entailment, or a restatement of a claim it acts on,
    or a verdict on the outcome's own question — a cause must leave the
    outcome open. Avoid editorializing markers ("suspiciously", "as
    expected", "damningly") that leak direction. The NO CAUSAL TAILS rule
    is ABSOLUTE here: a single "…, which led to X" tail defeats the
    entire design, because the tail is precisely the direction signal
    neutral claims exist to withhold."""


def combined_system_prompt():
    """The annotation system prompt: the one-node-per-call intro, the
    shared proposition rules, the strength block, and the rules for
    relations (two clauses, one per truth state of the cause). Run-stable — one cacheable
    prefix for every call of the run (the per-run context is appended by
    `_run_context`)."""
    from . import reasons as _reasons
    strength = STRENGTH_LOADBEARING
    return (_SYSTEM_INTRO_COMBINED + SYSTEM_RULES + strength
            + _reasons.combined_edge_block() + "\n\n" + _CASE_RULES)


def _run_context(topic, *, hypothesis=None, min_words=None, max_words=None,
                 strand_map=None):
    """The run-stable context appended to the system prompt: world, tone,
    the hypothesis, the length bound, and the stage-1 STRAND MAP. It must be
    byte-identical for every call of a run, so minted gate node strands
    never enter it (they ride in the per-call tails).

    Measured on the Claude Code harness path (2026-08-26): the CLI's
    one-turn sessions cache the system prefix reliably but NEVER the user
    message — its cache breakpoint sits at the end of the whole message,
    and each call's per-node tail breaks the prefix match — so everything
    byte-stable goes in the system prompt and the user message carries only
    the growing ledger and the per-call tail. (The API path caches the
    system prompt the same way, so nothing is lost there.)"""
    # no tone line: it invited a poetic register (r3 review, user
    # 2026-10-15); claims are written in plain language
    ctx = ["", f"World: {topic.world}"]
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
                "the hypothesis — or, for a strand marked EFFECT, one "
                "independent line of the hypothesis's consequences — "
                "with its own territory; no strand may "
                "draw on another's. The entries under a strand are its "
                "planned MATERIALS, one per claim (keyed by id): each "
                "claim is written in its own entry's realm, never from "
                "another claim's material; the skeleton, the claim rules "
                "and the case ledger always rule."]
        for s in strand_map:
            tag = " (EFFECT strand)" if s.get("side") == "down" else ""
            ctx.append(f"  [{s['label']}]{tag} {s['domain']}")
            ctx += [f"      * {r}" for r in s.get("rungs") or []]
    return "\n" + "\n".join(ctx)


_OPINION_RE = re.compile(r"\b(should|ought)\b", re.IGNORECASE)


# Word-bound slack: `min_words`/`max_words` are the STATED bounds (the
# prompt and every retry message demand them verbatim), while enforcement
# quietly tolerates this much beyond them — the same deliberate asymmetry
# as the reason clauses' stated 8-30 / enforced 4-40: models overshoot
# whatever bound they are shown, so the real cap is never advertised. At
# the CLI defaults (8 / 30, user ruling 2026-10-15) a proposition is
# enforced at 4-40 words, like every other generated text.
_MIN_SLACK, _MAX_SLACK = 4, 10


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


# ── per-node annotation: proposition + outgoing relations ───────────────────────

# The case-ledger rules sit in the (run-stable, cached) system prompt;
# each message carries only the ledger itself under a one-line header.
_CASE_RULES = """\
THE CASE SO FAR — SERIAL ANNOTATION. The case is written ONE NODE PER
CALL, outward from the hypothesis: above it an outcome is written before
the causes that act on it; below it a cause is written before its effects.
Each message shows THE CASE SO FAR: every proposition and relation already
written, in the order written. It is IMMUTABLE: every proposition and
every relation in it is already published and cannot be changed,
rewritten, or contradicted. Your job is to add NEW text that stands on its
own: a proposition clearly different in wording AND meaning from every
proposition in it (never a rephrasing of any of them), grounded in
different facts, actors, and records than every proposition it is not
directly linked to; and clauses that do not reuse the mechanisms, sources,
or invented specifics of the relations in it. A TARGETED REPAIR message
shows the case without the node being repaired; the same rules hold."""

_CASE_HEADER = "THE CASE SO FAR (in the order written):"
_REPAIR_LEDGER_HEADER = ("THE CASE SO FAR — every proposition and relation "
                         "already written elsewhere in the case (in the "
                         "order written):")

_REPAIR_CASE_HEADER = """\
THE CASE SO FAR — every proposition and relation already written
elsewhere in the case, in the order written. All of it is IMMUTABLE: you
cannot change, rewrite, or contradict any of it, and the text you write
must stay independent of all of it — never a rephrasing of any
proposition below, and never reusing the mechanisms, sources, or
invented specifics of the relations below:"""


def case_ledger_lines(graph, case_props, case_reasons=None):
    """The append-only case ledger: claims in the order written, each
    edge attached at its later-written endpoint (strict edges once both
    ends exist; causal edges once their link text exists). Shared by
    the combined annotation calls and the repair-time case block. Edge
    lines spell out each edge's two odds factors as band words."""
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
                if key in case_reasons:
                    lines.append(_reasons.edge_case_line(
                        e, case_reasons.get(key)))
    return lines


def render_case_block(graph, case_props, case_reasons=None):
    """The repair-time full-visibility block (combined mode): the case
    ledger under an immutability/independence header. None when there is
    nothing to show."""
    if not case_props:
        return None
    return "\n".join([_REPAIR_CASE_HEADER]
                     + case_ledger_lines(graph, case_props, case_reasons))


def _own_order_combined(graph, chunk, down=None):
    """Hypothesis-outward within-chunk order: every edge's NARRATOR (the
    endpoint whose call writes the relation — the source on the cause
    side, the target on the effect side, see pf_core.narrator) comes
    AFTER the edge's other endpoint, so each node's call can write ALL of
    its edges against fixed neighbours: on the cause side every target is
    annotated before its sources, on the effect side every cause before
    its effects. A gate node head additionally comes AFTER the
    narrator of the edge it attacks: by its turn the gated edge and
    both its endpoints are all written. (Conjunction links are ordered
    like plain feed links; the conjunctive-conclusion embedding needs its
    own combined-mode handling — a known TODO.) Topological with the
    original own-order as tiebreak; falls back to original order on an
    (impossible in a DAG) cycle."""
    if down is None:
        down = pf_core.effect_side(graph)
    own = list(chunk["own"])
    own_set = set(own)
    after = {n: set() for n in own}          # n comes after these
    for e in graph["edges"]:
        narr = pf_core.narrator(e, down)
        other = e["target"] if narr == e["source"] else e["source"]
        if narr in own_set and other in own_set:
            after[narr].add(other)
        for uc in pf_core.edge_gates(e):
            if uc in own_set and narr in own_set:
                after[uc].add(narr)
    # conjunction links: on the cause side the target comes first (a member
    # is written after the conclusion it jointly establishes); on the effect
    # side the members come first — a conjunctive effect is written after
    # the causes it is the joint effect of, like any other effect
    for g in chunk.get("conjunctions") or []:
        for m in g["sources"]:
            if m in own_set and g["target"] in own_set:
                if g["target"] in down:
                    after[g["target"]].add(m)
                else:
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


class _Geometry:
    """Per-graph edge maps the per-node prompt builders share. `down` is
    the effect side (the hypothesis's descendants); `narrated[n]` lists
    the edges node n's call writes — its outgoing edges on the cause
    side, its incoming edges on the effect side (pf_core.narrator)."""

    def __init__(self, graph):
        self.nmap = {n["id"]: n for n in graph["nodes"]}
        self.down = pf_core.effect_side(graph)
        self.uc_effects = pf_core.gate_effects(graph)   # node -> its gate node
        self.side = pf_core.side_effects(graph)       # effects of cause-side claims
        self.inc, self.out, self.narrated = {}, {}, {}
        for e in graph["edges"]:
            self.inc.setdefault(e["target"], []).append(e)
            self.out.setdefault(e["source"], []).append(e)
            self.narrated.setdefault(pf_core.narrator(e, self.down),
                                     []).append(e)
        self.conj_sources = {g["target"]: list(g["sources"])
                             for g in graph.get("conjunctions") or []}
        # a constitutive group names its operator (logical and / or, with
        # a leak); a hand-built conjunction without one reads as "and"
        self.conj_ops = {g["target"]: (g.get("operator") or "and")
                         for g in graph.get("conjunctions") or []}
        self.conj_meta = {g["target"]: g for g in graph.get("conjunctions") or []}

    def other(self, e, nid):
        return e["target"] if e["source"] == nid else e["source"]


def _conj_rule(op, leak=0.0):
    """How a definitional whole follows from its parts, in words: a logical
    AND or OR (the only operators decoration accepts — pipeline.run refuses
    any other), plus the leak when it is not negligible."""
    rule = {
        "and": "it holds exactly when ALL of them hold",
        "or": "it holds exactly when AT LEAST ONE of them holds",
    }.get(op, f"it holds by the rule '{op}' over them")
    if leak and leak >= 0.005:
        rule += (" — with a small leak: rarely it holds even when the rule is "
                 "not met")
    return rule


def _part_role(op):
    """What ONE part is for the whole, per operator (AND / OR): a condition
    between two different facts (user ruling 2026-10-15), never a piece of
    what the whole means."""
    if op == "and":
        return ("a NECESSARY condition of it — it cannot be true unless "
                "this claim is true, though this claim alone does not make "
                "it true")
    if op == "or":
        return ("a SUFFICIENT condition of it — if this claim is true it is "
                "true, though it can be true without this claim")
    return f"one of its parts under the rule '{op}'"


#: a note under the part's rule, per operator: how the parts together
#: settle the whole, and (AND) the condition the whole needs, never one
#: particular way of meeting it
_PART_NOTE = {
    "and": (". State the condition the whole needs, never one particular "
            "way of meeting it: a BOUND where it needs a quantity (\"over 30 "
            "mph\", never \"at 40 mph\"), a kind where it needs a kind of "
            "thing (\"the door locked with a key\", never \"a brass Holloway "
            "five-lever lock\"); a threshold against a fixed number is fine, "
            "but never the other side of the whole's comparison as a part "
            "(\"the limit was below 30 mph\" beside \"Bob was going over 30 "
            "mph\"): it could be revealed false, leaving the whole "
            "undetermined — the whole states that side in its own wording; "
            "joined by AND, the parts must settle the whole fully"),
    "or": ("; joined by OR, the parts must settle the whole fully"),
}


#: the definitional whole's line, per operator: ONE fact of its own, tied
#: to its parts as necessary (AND) or sufficient (OR) conditions, with one
#: worked example each
_WHOLE_RULE = {
    "and": ("Write it as ONE fact of its own — a DIFFERENT fact from each of "
            "them, never a list, summary or rewording of them — that cannot "
            "be true unless every one of them is true, and that all of them "
            "together guarantee: each is a NECESSARY condition of it, and it "
            "contradicts none of them. (E.g. whole \"Bob broke the 30 mph "
            "limit on Mill Road\" over \"Bob drove Mill Road at over 30 mph\" "
            "and \"Mill Road's 30 mph limit was in force when he drove\".) "
            "Each part states the condition the whole needs, never one "
            "particular way of meeting it: a part that needs a quantity takes "
            "a BOUND (\"over 30 mph\"), never an exact figure (\"at 40 "
            "mph\"); a part that needs a kind of thing takes the kind (\"the "
            "door locked with a key\"), never one model of it (\"a brass "
            "Holloway five-lever lock\"). A threshold against a fixed number "
            "is fine (\"over 30 mph\"). For a whole that compares two "
            "quantities, ask: can the other side of the comparison be "
            "revealed false? If it is itself a claim that could turn out "
            "false (\"the limit was 30 mph\"), the whole is left undetermined "
            "whenever only one side holds — a relation between two uncertain "
            "quantities that no AND of thresholds can express. So the other "
            "side must be fixed, not contested: state it in the whole's own "
            "wording, as this one states the limit, never as a part. Joined "
            "by AND, the "
            "parts must settle the whole fully: once every one of them is "
            "known, nothing the whole asserts is left open."),
    "or": ("Write it as ONE fact of its own — a DIFFERENT fact from each of "
           "them, never a list, summary or rewording of them — that ANY ONE "
           "of them guarantees on its own, and that cannot be true when none "
           "of them is: each is a SUFFICIENT condition of it, and it "
           "contradicts none of them. (E.g. whole \"The Merrow ferry lost "
           "its river licence\" over \"The ferry failed its spring hull "
           "survey\" and \"The ferry's master was convicted of carrying "
           "passengers drunk\".) Joined by OR, the parts must settle the "
           "whole fully: once every one of them is known, nothing the whole "
           "asserts is left open."),
}


def _neighbourhood_lines(graph, chunk, nid, case, geo, repair=False):
    """The YOUR NODE block: the node's role and its place in the case's
    skeleton — the edges its call writes (on the cause side the outcomes
    it acts on, with its fellow causes and the independence demand on
    them; on the effect side the causes it is an effect of, with its
    fellow effects and the given-the-cause independence demand), the
    gate nodes attacking those links, the link it gates, and the
    edges written at other nodes' calls (its causes, written after it on
    the cause side; its effects, written after it on the effect side).
    `case` is the id-keyed ledger of what is already written, used to
    label fellows as written above or later. `repair=True` phrases the
    block for a rewrite of an already-written node (its relations
    regenerate afterwards; every neighbour is already in the case)."""
    from . import reasons as _reasons

    def _fellow_label(f):
        return f"{f} (written above)" if f in case else f"{f} (written later)"

    def _feed(e):
        direction, word = C.factor_to_phrase(e["up"])
        lab = (f"{word} {'promoter' if direction == 'up' else 'inhibitor'}"
               if direction != "none" else "inert")
        return f"{geo.other(e, nid)} (edge {_reasons.edge_id(e)}, {lab})"

    _ucs = pf_core.edge_gates

    role = pf_core.node_role(geo.nmap[nid])
    nb = [f"YOUR NODE — {nid} [{role}]:"]
    if nid in geo.uc_effects:
        nb.append(f"  - it lies BELOW the gate node {geo.uc_effects[nid]}, "
                  f"on the EFFECT side of that gate strand: an outcome the "
                  f"gate node's claim produces (see the EFFECT NODES rule); "
                  f"it is not an effect of the main case's hypothesis")
    elif nid in geo.side:
        nb.append("  - it lies on the EFFECT side of the case as an outcome "
                  "of a claim on the CAUSE side — it is NOT an effect of "
                  "the hypothesis and not one of its causes (see the EFFECT "
                  "NODES rule): something its causes bring about or hold "
                  "off, bearing on the hypothesis only through what it "
                  "reveals about those causes")
    elif nid in geo.down:
        nb.append("  - it lies BELOW the hypothesis, on the EFFECT side of "
                  "the case: an outcome its causes produce (see the "
                  "EFFECT NODES rule)")
    if chunk["kind"] == "gate":
        own = set(chunk["own"])
        nb.append(gating.side_debate_line(
            [gating.gate_effect(e) for e in graph["edges"]
             if set(_ucs(e)) & own]))
    # ── the edges this node's call writes ──
    as_effect_of = []
    for e in geo.narrated.get(nid, ()):
        eid = _reasons.edge_id(e)
        if e["source"] == nid:                      # cause role
            t = e["target"]
            if repair:
                nb.append(f"  - it is a CAUSE of {t} (edge {eid} — its "
                          f"relation is regenerated after this repair)")
            else:
                nb.append(f"  - it is a CAUSE of {t} (edge {eid} — you "
                          f"write its relation in this call, see YOUR "
                          f"EDGES)")
            fellows = sorted(({o["source"] for o in geo.inc.get(t, ())}
                              | set(geo.conj_sources.get(t, ()))) - {nid})
            if fellows:
                lab = ", ".join(_fellow_label(f) for f in fellows)
                nb.append(f"    fellow causes of {t}: {lab} — this node "
                          f"must be a genuinely INDEPENDENT causal factor "
                          f"from each of them (different actors, "
                          f"conditions, mechanisms)")
            for uc in _ucs(e):
                status = ("written above" if uc in case
                          else "written at its own turn")
                nb.append(gating.notice(eid, nid, t, uc, status,
                                        gating.gate_effect(e)))
        else:                                       # effect role
            s = e["source"]
            if repair:
                nb.append(f"  - it is an EFFECT of {s} (edge {eid}; {s} "
                          f"is written above and FIXED — the relation "
                          f"is regenerated after this repair)")
            else:
                nb.append(f"  - it is an EFFECT of {s} (edge {eid}; {s} "
                          f"is written above and FIXED — you write "
                          f"the relation in this call, see YOUR EDGES)")
            as_effect_of.append(e)
            siblings = sorted({o["target"] for o in geo.out.get(s, ())}
                              - {nid})
            if siblings:
                lab = ", ".join(_fellow_label(f) for f in siblings)
                nb.append(f"    fellow effects of {s}: {lab} — given "
                          f"{s}, this node must be a genuinely SEPARATE "
                          f"consequence from each of them (different "
                          f"records, instruments, actors, events; "
                          f"nothing in common beyond {s} itself)")
            for uc in _ucs(e):
                status = ("written above" if uc in case
                          else "written at its own turn")
                nb.append(gating.notice(eid, s, nid, uc, status,
                                        gating.gate_effect(e)))
    # a conjunctive effect: the joint effect of its members, all of which
    # are written before it; conjunction links carry no relation text. A
    # DEFINITIONAL whole (one with an operator) on either side takes the
    # definition wording below — r3's effect-side n18 (OR) was told here
    # that ALL its parts hold
    if (nid in geo.down and nid in geo.conj_sources
            and not geo.conj_meta.get(nid, {}).get("operator")):
        members = geo.conj_sources[nid]
        lab = ", ".join(_fellow_label(m) for m in members)
        nb.append(f"  - it is the JOINT effect of {lab}: it comes about only "
                  f"when ALL of them hold together (a conjunction — one "
                  f"joint outcome, no relation text for its links); "
                  f"write an OUTCOME that requires each of them")
    elif nid in geo.conj_sources:
        # a DEFINITIONAL whole: written before its parts on the cause side,
        # after them on the effect side; its parts are conditions of it
        members = geo.conj_sources[nid]
        meta = geo.conj_meta.get(nid, {})
        op = geo.conj_ops.get(nid, "and")
        rule = _conj_rule(op, meta.get("leak") or 0.0)
        nb.append(f"  - it is a DEFINITIONAL claim over "
                  f"{', '.join(_fellow_label(m) for m in members)}: {rule} "
                  f"(a definition, not a causal link). "
                  f"{_WHOLE_RULE.get(op, _WHOLE_RULE['and'])}")
    for t, members in geo.conj_sources.items():
        if nid not in members:
            continue
        others = sorted(set(members) - {nid})
        lab = ", ".join(_fellow_label(m) for m in others) or "nothing else"
        meta = geo.conj_meta.get(t, {})
        rule = _conj_rule(geo.conj_ops.get(t, "and"), meta.get("leak") or 0.0)
        if t in geo.down and not meta.get("operator"):
            # a conjunction without an operator; a definitional whole on
            # the effect side is still a DEFINITION (its parts may straddle
            # the hypothesis) and takes the constituent wording below
            nb.append(f"  - it is one of the JOINT causes of the effect {t} "
                      f"(written after this one), together with {lab}: {t} "
                      f"comes about only when all of them hold")
        else:
            op = geo.conj_ops.get(t, "and")
            part = _part_role(op)
            nb.append(f"  - it is a CONSTITUENT of the definitional claim "
                      f"{_fellow_label(t)}{', FIXED' if t in case else ''}, "
                      f"alongside {lab}: {rule}; this node is {part}. Write a "
                      f"DIFFERENT fact from {t} that is genuinely such a "
                      f"condition of it in this world — never a cause of "
                      f"it, never a rewording of it, never contradicting "
                      f"or presupposing it{_PART_NOTE.get(op, '')}")
    if len(as_effect_of) > 1:
        nb.append(f"    it is ONE outcome with "
                  f"{len(as_effect_of)} causes above: each must be able "
                  f"to bring it about or hold it off on its own, and "
                  f"the relations you write for them must go by "
                  f"different mechanisms")
    for e in graph["edges"]:
        if nid in _ucs(e):
            # ordering guarantees the gated edge and both its
            # endpoints are already in the case ledger
            nb.append(gating.head_line(e, _reasons.edge_id(e),
                                       gating.gate_effect(e)))
    # ── the edges written at other nodes' calls ──
    narrated_here = {id(e) for e in geo.narrated.get(nid, ())}
    feeders = [e for e in geo.inc.get(nid, ()) if id(e) not in narrated_here]
    effects = [e for e in geo.out.get(nid, ()) if id(e) not in narrated_here]
    if feeders:
        if repair:
            nb.append(f"  - its CAUSES (already written — see the case "
                      f"above): {', '.join(_feed(e) for e in feeders)}; "
                      f"keep it an OUTCOME those causes can bring about "
                      f"or hold off")
        else:
            nb.append(f"  - its CAUSES, written after this one: "
                      f"{', '.join(_feed(e) for e in feeders)} — "
                      f"separate conditions, acts, or events will act on "
                      f"it; write an OUTCOME that such causes could "
                      f"bring about or hold off")
    if effects:
        if repair:
            nb.append(f"  - its EFFECTS (already written — see the case "
                      f"above): {', '.join(_feed(e) for e in effects)}; "
                      f"keep it a cause that could bring about or hold "
                      f"off those effects")
        else:
            nb.append(f"  - its EFFECTS, written after this one: "
                      f"{', '.join(_feed(e) for e in effects)} — each "
                      f"relation is written at the effect's own call; "
                      f"write a condition, act, event, or outcome that "
                      f"such effects could follow from")
    return nb


def planned_material_lines(topic, nid):
    """YOUR PLANNED MATERIAL (the node's stage-1 slot entry, a realm to
    write in — never wording to copy) and its PLAN NOTES (the plan check's
    findings still open on that slot)."""
    from .slots import entries_of, if_false_of
    entry = entries_of(topic).get(nid)
    alt = if_false_of(topic).get(nid)
    lines = []
    if entry:
        lines.append(
            f"YOUR PLANNED MATERIAL: {entry!r}"
            + (f" (if it fails: {alt!r})" if alt else "")
            + ". Write your claim in this "
            "material's realm. Every claim rule outranks the entry's wording: "
            "if it describes a report, record, finding or measurement, state "
            "the underlying fact (reports are the evidence channel's "
            "territory); if it reads as a conclusion, state the plain fact. "
            "Never take material planned for another claim.")
    notes = (getattr(topic, "slot_notes", None) or {}).get(nid) or []
    if notes:
        lines.append("PLAN NOTES — the plan check found these in your "
                     "material and they are still open; write your claim so "
                     "that none of them holds:")
        lines += [f"  - {n}" for n in notes]
    return lines


def _strand_lines(graph, nid, topic, *, node_strands=None, strand_map=None,
                  other_domains=None):
    """The YOUR STRAND block (the node's own strand label + domain, the
    branch strands to stay out of, and the gate node strands minted so
    far), or the DOMAINS TO AVOID fallback fed by `other_domains`. A
    minted gate node strand is resolved here at node time, because a
    mint can land mid-chunk, after the pipeline's per-chunk strand
    snapshot."""
    tail = []
    ns = (node_strands or {}).get(nid)
    if ns is None and strand_map:
        reg = {h.edge: h.gate_domain
               for h in getattr(topic, "gate_hints", []) or []}
        for e in graph["edges"]:
            mkey = f"{e['source']}->{e['target']}"
            if mkey not in reg:
                continue
            ucs = pf_core.edge_gates(e)
            if any(nid == uc or nid in
                   chunking.gate_cluster(graph, uc) for uc in ucs):
                ns = {"label": f"{mkey}/gate",
                      "domain": reg[mkey],
                      "avoid": [s["label"] for s in strand_map]}
                break
        if ns is None:
            # a gate claim names its own strand in this very call (see NAME
            # THE GATE STRAND): it takes the strand's label now, and the
            # same avoid lists every named strand gets
            mkey = next((f"{e['source']}->{e['target']}" for e in graph["edges"]
                         if nid in pf_core.edge_gates(e)
                         and f"{e['source']}->{e['target']}" not in reg), None)
            if mkey is not None:
                ns = {"label": f"{mkey}/gate",
                      "domain": "named by you in this call (see NAME THE "
                                "GATE STRAND)",
                      "avoid": [s["label"] for s in strand_map]}
    if ns:
        tail.append("")
        tail.append(f"YOUR STRAND: [{ns['label']}] — {ns['domain']}")
        tail += planned_material_lines(topic, nid)
        if ns.get("avoid"):
            tail.append("Ground this node inside your strand's "
                        "territory. Do NOT draw on the other "
                        "strands' territories or materials — in "
                        "particular: "
                        + ", ".join(f"[{a}]" for a in ns["avoid"])
                        + ". Never reuse a place, institution, register, "
                          "instrument or person that a claim of another "
                          "strand invented (see STRAND-LOCAL INVENTIONS).")
        minted_now = [(f"{h.edge}/gate", h.gate_domain)
                      for h in getattr(topic, "gate_hints", [])
                      or []]
        am = [(lb, d) for lb, d in minted_now if lb != ns["label"]]
        if am:
            tail.append("Also avoid the gate node strand(s) named "
                        "during annotation:")
            tail += [f"  - [{lb}] {d}" for lb, d in am]
    else:
        doms = (other_domains.get(nid)
                if isinstance(other_domains, dict) else other_domains)
        if doms:
            tail.append("")
            tail.append("DOMAINS TO AVOID — other strands of this "
                        "case already occupy these territories; keep "
                        "this node's grounding out of all of them:")
            tail += [f"  - {d}" for d in doms]
    return tail


def annotate_chunk_with_edges(client, graph, chunk, topic, *,
                              other_domains=None, strand_map=None,
                              node_strands=None, hypothesis=None,
                              hyp_id=None, case_props=None,
                              case_reasons=None,
                              min_words=None, max_words=None):
    """COMBINED node+edge annotation, hypothesis-outward: one call per
    node writes the node's proposition AND the relation clauses for ALL
    of the edges it NARRATES (pf_core.narrator) — on the cause side its
    outgoing edges (every node it feeds into is annotated before it, so
    each target is fixed by its source's turn), on the effect side its
    incoming edges (every cause of an effect is annotated before it). An
    gate node head is ordered after the narrator of the edge it
    attacks, so the gated inference and both its endpoints are all
    written by the gate node's turn. Conjunctive conclusions need their own
    combined-mode handling (their proposition embeds member propositions
    that do not exist yet under this order) — a known TODO; conjunction
    links are ordered like plain feed links for now.

    Layout is cache-shaped for the harness path, which caches the SYSTEM
    prompt across its one-turn sessions but never the user message: all
    run-stable context — world, tone, bounds, hypothesis, and the STRAND
    MAP when `strand_map` is given (the stage-1 plan as shared
    background: every strand's label, territory, and its planned entries
    keyed by claim) — is appended to the
    system prompt. The USER message carries only the immutability header,
    THE CASE SO FAR — an append-only ledger of every written claim
    (id-keyed) and every written inference (edge id, LR effect, link
    text) in the order written — and the per-call tail: YOUR NODE (role,
    neighbourhood: what it acts on, fellow causes and the independence
    demand, gating relations, what will later feed it), YOUR STRAND
    (`node_strands`: the node's own strand label + domain and the labels
    of the strands to stay out of; falls back to the DOMAINS TO AVOID
    note fed by `other_domains` — a plain list applied to every node, or
    a {node_id: [domains]} dict), and YOUR EDGES (the edges to write,
    orientation spelled out).

    Returns (ChunkAnnotation with theme="" — nothing consumes the theme —
    and {(source, target): assembled reason text}). A reason pair that
    fails validation twice is ABSENT from the result (the pipeline
    reports the edge unreasoned; step 3 / healing regenerate it); a
    proposition that fails twice raises ValueError."""
    from . import reasons as _reasons
    from .schemas import NodeAnnotationWithFactors, NodeAnnotationWithFactorsUC
    sysp = combined_system_prompt() + _run_context(
        topic, hypothesis=hypothesis, min_words=min_words,
        max_words=max_words, strand_map=strand_map)
    geo = _Geometry(graph)
    prefix = [_CASE_HEADER]
    # the relation contract: (clause labels, assembler, schemas)
    labels = ("if_true", "if_false")
    assemble = _reasons.assemble_factor_relation
    schema_plain, schema_uc = (NodeAnnotationWithFactors,
                               NodeAnnotationWithFactorsUC)
    ask_clauses = ("if_true: what this cause turning out TRUE does to "
                   "the odds of its outcome; if_false: what it turning "
                   "out FALSE does to them — each landing its stated "
                   "factor")

    def _ledger(case, case_lr):
        return case_ledger_lines(graph, case, case_lr)

    order = _own_order_combined(graph, chunk, geo.down)
    case = dict(case_props or {})
    case_lr = dict(case_reasons or {})
    kept, lr_texts = {}, {}
    taken_keys = {" ".join(str(p).strip().lower().split())
                  for p in case.values()}
    for nid in order:
        # the edges this call writes: ALL of the node's narrated
        # causal edges — the other endpoint is already annotated
        pairs = [e for e in geo.narrated.get(nid, ())
                 if geo.other(e, nid) in case]

        # ── YOUR NODE + YOUR STRAND / DOMAINS TO AVOID + YOUR EDGES ──
        tail = ([""] + _neighbourhood_lines(graph, chunk, nid, case, geo)
                + _strand_lines(graph, nid, topic, node_strands=node_strands,
                                strand_map=strand_map,
                                other_domains=other_domains))
        if pairs:
            tail.append("")
            tail.append("YOUR EDGES — write the RELATION (two clauses) "
                        "for each of these edges in this call:")
            for e in pairs:
                tail += _reasons.combined_edge_ask_lines(
                    e, nid, credence=geo.nmap.get(e["target"], {}).get("credence"))
            ask = (f"Return the proposition for {nid} ONLY (one entry, "
                   f"keyed to exactly {nid}) and the two clauses for EACH "
                   f"edge under YOUR EDGES, keyed by the exact source "
                   f"and target ids shown ({ask_clauses}).")
        else:
            ask = (f"Return the proposition for {nid} ONLY — one entry, "
                   f"keyed to exactly {nid}.")

        # ── the GATE CLAIM names its own strand (user, 2026-10-16) ──
        # A gate claim is ordered after both ends of the link it gates
        # (and the link's text), so its own call names the gate strand's
        # territory with the whole link in view; the claims of its strand
        # (its causes) are written after it, inside that territory. The
        # call runs at high effort — client.KIND_EFFORT["annotate_edges_uc"].
        minted_keys = {h.edge for h in
                       getattr(topic, "gate_hints", []) or []}
        mint = []
        for e in graph["edges"]:
            mkey = f"{e['source']}->{e['target']}"
            ucs = pf_core.edge_gates(e)
            if nid in ucs and mkey not in minted_keys:
                mint.append((mkey, ucs, gating.gate_effect(e)))
        if mint:
            tail.append("")
            tail.append(gating.mint_header([eff for _, _, eff in mint]))
            for mkey, ucs, eff in mint:
                tail.append(gating.mint_item(mkey, ucs, eff))
            ask += (" Also return one gate_domains entry per "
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
                schema=schema_uc if mint else schema_plain,
                system=sysp, user=user)
            errs = []
            for mkey, _ucs, _eff in mint:
                if mkey in mint_ok:
                    continue
                got_d = next((d.gate_domain for d in
                              getattr(ann, "gate_domains", [])
                              if d.edge == mkey
                              and d.gate_domain.strip()), None)
                if got_d is None:
                    errs.append(f"missing gate_domains entry for "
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
                clauses = tuple(getattr(r, lab) for lab in labels)
                bad = []
                for label, clause in zip(labels, clauses):
                    n = len(_reasons._clause(clause).split())
                    if not 4 <= n <= 40:
                        # stated target stays stricter than the enforced
                        # slack, same as the split reason path
                        bad.append(f"{label} for edge {pk[0]} -> {pk[1]} "
                                   f"is {n} words (want 8-30): {clause!r}")
                if bad:
                    errs.append("; ".join(bad))
                else:
                    pair_ok[pk] = assemble(*clauses)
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
        # commit the named gate strand to the topic's registry (the gate
        # claim's own causes are written after it, inside it); a
        # persistently missing name degrades soft: the gate strand simply
        # stays strand-less
        for mkey, dom in mint_ok.items():
            topic.gate_hints.append(
                GateHint(edge=mkey, gate_domain=dom))
    # theme "" by design: nothing downstream consumes the chunk theme, so
    # the combined call does not ask for one (see NodeAnnotationWithFactors)
    return (ChunkAnnotation(theme="",
                            propositions=[kept[n] for n in chunk["own"]]),
            lr_texts)


# ── QC repair: one flagged node, rewritten against the same ledger ─────────

def _repair_context(graph, chunk, nid, topic, *, case_props, case_reasons,
                    strand_map, node_strands, other_domains, hypothesis,
                    min_words, max_words):
    """(system prompt, context lines, case) shared by every claim repair:
    the annotation call's system prompt and run-stable context, THE CASE SO
    FAR minus this node, its neighbourhood and its strand."""
    sysp = combined_system_prompt() + _run_context(
        topic, hypothesis=hypothesis, min_words=min_words,
        max_words=max_words, strand_map=strand_map)
    geo = _Geometry(graph)
    case = {k: v for k, v in case_props.items() if k != nid}
    case_lr = {k: v for k, v in (case_reasons or {}).items()
               if nid not in k}
    lines = ([_REPAIR_LEDGER_HEADER]
             + case_ledger_lines(graph, case, case_lr)
             + [""] + _neighbourhood_lines(graph, chunk, nid, case, geo,
                                           repair=True)
             + _strand_lines(graph, nid, topic, node_strands=node_strands,
                             strand_map=strand_map,
                             other_domains=other_domains))
    return sysp, lines, case


#: a passage edit may replace at most this share of the claim's characters —
#: beyond it, the "edit" is a rewrite (the cascade the edit exists to stop)
PASSAGE_MAX_SHARE = 0.6


def apply_passage_edits(current, edits, max_share=PASSAGE_MAX_SHARE):
    """(new text, None) after applying `edits` [(old, new)] to `current`,
    or (None, error). Every `old` must occur in the CURRENT text exactly
    once, the edits may not overlap, and together they may replace at most
    `max_share` of it."""
    if not edits:
        return None, "no edits were returned"
    spans = []
    for old, new in edits:
        if not old:
            return None, "an edit has an empty passage to replace"
        i = current.find(old)
        if i < 0:
            return None, (f"the passage {old!r} is not in the current text — "
                          f"copy each passage verbatim")
        if current.find(old, i + 1) >= 0:
            return None, (f"the passage {old!r} occurs more than once — quote "
                          f"enough words to make it unique")
        spans.append((i, i + len(old), new))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        return None, "two edits overlap — merge them into one"
    replaced = sum(j - i for i, j, _n in spans)
    if replaced > max_share * len(current):
        return None, (f"the edits replace {replaced} of {len(current)} "
                      f"characters — change only the words the findings name")
    out, pos = [], 0
    for i, j, new in spans:
        out += [current[pos:i], new]
        pos = j
    out.append(current[pos:])
    new_text = " ".join("".join(out).split())
    if new_text == " ".join(current.split()):
        return None, "the edits leave the text unchanged"
    return new_text, None


def edit_node(client, graph, chunk, nid, topic, *, current, feedback,
              case_props, case_reasons=None, strand_map=None,
              node_strands=None, other_domains=None, hypothesis=None,
              min_words=None, max_words=None):
    """Repair ONE node's proposition by a PASSAGE EDIT: the same context as
    `repair_node`, but the model returns replacements for exact passages of
    the current text and the code splices them in — everything else stays
    word for word (`apply_passage_edits`). Two attempts with the error
    quoted back; the result must pass the proposition rules and differ
    from every other proposition. Returns the new proposition; raises
    ValueError when both attempts fail."""
    sysp, lines, case = _repair_context(
        graph, chunk, nid, topic, case_props=case_props,
        case_reasons=case_reasons, strand_map=strand_map,
        node_strands=node_strands, other_domains=other_domains,
        hypothesis=hypothesis, min_words=min_words, max_words=max_words)
    lines = (lines
             + ["", f"PASSAGE EDIT — the proposition for {nid} currently "
                    f"reads:",
                f'  "{current}"',
                "A quality check flagged words in it:",
                feedback, "",
                "Return `edits`: each replaces ONE passage of the current text "
                "— copied VERBATIM, long enough to occur only once — with the "
                "words that stand in its place. Replace only the words the "
                "findings name (or the fewest around them that must change "
                "with them); every other word stays exactly as it is, so the "
                "claim keeps its facts, actors, records and its role in the "
                "case. The edited claim must still read as one plain "
                "statement."])
    user = "\n".join(lines)
    taken_keys = {" ".join(str(p).strip().lower().split())
                  for p in case.values()}
    err = "no attempt"
    for _attempt in range(2):
        got = client.structured(kind="annotate_edit", schema=PassageEdits,
                                system=sysp, user=user)
        new, err = apply_passage_edits(
            current, [(e.old, e.new) for e in got.edits])
        if new is not None:
            err = _prop_error(new, min_words=min_words, max_words=max_words)
            if err is None and " ".join(new.lower().split()) in taken_keys:
                err = ("duplicates a proposition already in the case — "
                       "replace the passage with genuinely different words")
            if err is None:
                return new
        user = (user + f"\n\nYOUR PREVIOUS EDITS were rejected: {err}. "
                f"Return corrected edits to the current text quoted above.")
    raise ValueError(f"passage edit failed for {nid} ({err})")


def repair_node(client, graph, chunk, nid, topic, *, current, feedback,
                case_props, case_reasons=None, strand_map=None,
                node_strands=None, other_domains=None, hypothesis=None,
                min_words=None, max_words=None):
    """Rewrite ONE node's proposition after a QC finding. The prompt is the
    annotation call's own: the same system prompt and run-stable context,
    THE CASE SO FAR (every proposition and relation except this node's,
    under the immutability header), the node's neighbourhood and strand,
    then a TARGETED REPAIR block quoting the current text and the finding.
    Only the proposition is asked for — the relations touching the node
    are regenerated by step 3 / healing once the new text stands. Two
    attempts with the deterministic error quoted back; the new text must
    differ from every proposition in the case. Returns the new
    proposition; raises ValueError when both attempts fail."""
    sysp, lines, case = _repair_context(
        graph, chunk, nid, topic, case_props=case_props,
        case_reasons=case_reasons, strand_map=strand_map,
        node_strands=node_strands, other_domains=other_domains,
        hypothesis=hypothesis, min_words=min_words, max_words=max_words)
    lines = (lines
             + ["", f"TARGETED REPAIR — the proposition for {nid} currently "
                    f"reads:",
                f'  "{current}"',
                "A quality check flagged it:",
                feedback, "",
                f"Return a corrected proposition for {nid} ONLY (one entry, "
                f"keyed to exactly {nid}): fix exactly the problems noted "
                f"while respecting every rule, keep the node's role and its "
                f"place in the case, and add genuinely different substance "
                f"from every proposition in the case. Return no relations — "
                f"the case's relation text is regenerated separately."])
    user = "\n".join(lines)
    taken_keys = {" ".join(str(p).strip().lower().split())
                  for p in case.values()}
    err = "no attempt"
    for _attempt in range(2):
        ann = client.structured(kind="annotate_repair",
                                schema=NodeAnnotationWithFactors,
                                system=sysp, user=user)
        p = next((q for q in ann.propositions if q.node_id == nid), None)
        if p is None:
            err = ("no proposition keyed to EXACTLY this id was returned — "
                   "use the full id string verbatim")
        else:
            err = _prop_error(p.proposition, min_words=min_words,
                              max_words=max_words)
            key = " ".join(p.proposition.strip().lower().split())
            if err is None and key in taken_keys:
                err = ("duplicates a proposition already in the case — "
                       "write genuinely different substance")
            if err is None:
                return p.proposition
        user = (user + f"\n\nYOUR PREVIOUS ATTEMPT was rejected — the "
                f"proposition for {nid}: {err}. Return a corrected "
                f"proposition for {nid}, keyed to exactly that id.")
    raise ValueError(f"repair failed for {nid} ({err})")
