"""The claim writer's system prompt (one call per claim: its proposition and
the relations it narrates) and the rules a proposition must pass."""
import re

from .context import CASE_RULES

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
  - ONE TENSE. Write in the tense of the question in dispute: when it
    tells of a past event, standing arrangements are told in the past too.
      BAD:  "The miller keeps his accounts with one bank." (beside "the
            mill was flooded deliberately")
      GOOD: "The miller kept his accounts with one bank."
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
  - NO CLOSING WORDS. Never close a class of the world with "only",
    "sole", "none but", "no other" or a count of its members ("held by
    just two men", "the one licensed carrier in the valley"): a claim that
    says how many there were, or that nothing else was, rules on every
    other claim whose fact falls in that class — the reader learns that
    claim cannot hold, or must. State the positive fact and leave the
    class open.
      BAD:  "Only two carters in the Ashby valley held the toll-road
            licence."  (beside "The two bidders for the toll-road contract
            were Ashby carters", it fixes who could have bid)
      GOOD: "The Ashby toll-road licence required a bonded wagon and five
            years' carting in the valley."
    A definitional whole under OR is the one claim that names a closed set
    (see its own rule), and its set is drawn no wider than its parts: "one
    of three charges attending the ferry's relicensing", never "one of three
    heads only" over every charge in the year's accounts, which closes out
    every other charge the case could mention.
  - UNIQUE across the whole graph in BOTH wording AND meaning — two
    propositions that are merely rephrasings of the same point are NOT unique.
    Self-contained (don't rely on other nodes' wording).
"""


# Node text deliberately UNDERDETERMINES the causal link — direction and
# strength are supplied by the separately written edge relations # D-75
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
    `run_context`)."""
    from .. import reasons as _reasons
    strength = STRENGTH_LOADBEARING
    return (_SYSTEM_INTRO_COMBINED + SYSTEM_RULES + strength
            + _reasons.combined_edge_block() + "\n\n" + CASE_RULES)


def run_context(topic, *, hypothesis=None, min_words=None, max_words=None):
    """The run-stable context appended to the system prompt: world, the
    hypothesis and the length bound. It must be byte-identical for every
    call of a run. No stage-1 strand map: each call carries only its own
    claim's planned material, in its per-call tail. Everything byte-stable
    goes in the system prompt and the user message carries only the growing
    ledger and the per-call tail (D-76)."""
    # no tone line: claims are written in plain language # D-77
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
    return "\n" + "\n".join(ctx)


_OPINION_RE = re.compile(r"\b(should|ought)\b", re.IGNORECASE)


# Word-bound slack: `min_words`/`max_words` are the STATED bounds (the
# prompt and every retry message demand them verbatim), while enforcement
# quietly tolerates this much beyond them — the same deliberate asymmetry
# as the reason clauses' stated 8-30 / enforced 4-40: models overshoot
# whatever bound they are shown, so the real cap is never advertised. At
# the CLI defaults (8 / 30) a proposition is enforced at 4-40 words, like
# every other generated text # D-77
_MIN_SLACK, _MAX_SLACK = 4, 10


def prop_error(text, min_words=None, max_words=None):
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
