"""The claim writer's system prompt (one call per claim: its proposition and
the relations it narrates) and the rules a proposition must pass."""
import re

from .context import CASE_RULES

# One claim per call, outward from the question in dispute: on the cause
# side a claim comes after the outcomes it acts on; on the effect side after
# its causes. Order: the task and what a call carries, the key claim rules,
# STRENGTH-NEUTRAL, the style rules and edge cases, then the relation block
# and the case rules (CL-21).
_SYSTEM_INTRO_COMBINED = """\
You write the claims of a CAUSAL graph for a fictional debate, ONE CLAIM
PER CALL, outward from the question in dispute. A link X -> Y means the
cause X acts on the outcome Y: when X holds, Y's odds go up (X promotes
Y) or down (X inhibits Y). ABOVE the question in dispute are its causes
(and their causes); BELOW it are its effects (what it would bring about,
and what those bring about, each with any independent causes of its
own). A claim is written after the claims its call's links join it to:
on the cause side, after the outcomes it acts on; on the effect side,
after its causes. So the other end of each link under YOUR EDGES is
already written and FIXED.

Each call gives you THE CASE SO FAR; YOUR NODE: your claim's place among
the links (what it acts on or is an effect of, its fellow causes or
effects, any gate); YOUR PLANNED MATERIAL: the fact your claim states,
in your own words, with any PLAN NOTES still open on it and your
strand's claims; and YOUR EDGES: the links joining your claim to claims
already written. Write the CLAIM for the one node named in the call (the
`proposition` field) and the RELATION (two clauses) for each link under
YOUR EDGES. The World line, the question in dispute and the length bound
close these instructions.

"""


#: the key claim rules, first (CL-21); the style rules and edge cases
#: follow STRENGTH-NEUTRAL (`_CLAIM_RULES_MORE`)
_CLAIM_RULES_KEY = """\
Refer to every claim by its id exactly as listed — never a bare number,
a renamed or an abbreviated form; an answer keyed to any other string is
rejected.

Rules for claims:
  - ONE CLAIM, ONE SENTENCE. Each claim is one declarative sentence, true
    or false as a whole, carrying at most one concrete anchor (a single
    test, record, figure, person or mechanism). Write what the claim
    asserts, never "X causes Y": the links are written separately. Never
    join two claims with "or" / "either … or" or with "and" / "as well
    as", never offer alternatives, and never bundle facts that could each
    be checked on their own (several numbers, dates or findings). "And"
    or "or" inside one indivisible phrase is fine ("black-and-white
    film"). If your node seems to want two facts, assert the one it
    stands for.
      BAD:  "The assay office weighed on an uncalibrated balance AND kept
            no duplicate ledger."
      GOOD: "The assay office weighed on an uncalibrated balance."
  - ROLE. A claim with no causes reads as a CONDITION of the world: a
    standing arrangement, a decision, an act, an event, a state of
    affairs. A claim with causes reads as an OUTCOME its causes bring
    about or hold off. An axiom reads as an established fact of the case,
    specific to it, that no one disputes.
  - FACT, NOT OPINION. A claim states a FACT of the story world,
    definitely true or definitely false there — never a moral judgment, a
    recommendation or an evaluation, never "should" or "ought". Prefer
    crisp resolution criteria: a named measure, a threshold, a recorded
    act — something an inquiry in the story world could settle.
      BAD:  "Opening the new railway station to the public would make the
            city prosper."  (vague — prosper by what standard?)
      GOOD: "Public ticket sales at the new railway station passed two
            million marks in its first year open."
    Nor is a claim about what people BELIEVE, SAY, AGREE, SUSPECT or
    REPORT about the case's own question or its events (testimony,
    rumour, a shared account, a settled local opinion): drawing those
    readings is the judge's job; state the fact itself.
      BAD:  "The dock families told the inquiry with one voice that the
            river had taken the clerk."  (an account of the question)
      GOOD: "The river bailiffs dragged the lower weir pool for three days
            in the spring quarter."
  - CONDITIONS, NOT VERDICTS. A claim states a condition, act or event of
    the story world; it never rules on the outcome that condition acts
    on, in any guise:
      * bare: "the company is not liable for the damages";
      * partial — ruling on the cause of one outcome inside a linked
        claim's question: "the metal inconsistencies were not the result of
        deliberate sabotage";
      * attributed to data, a report or an inquiry, which does not make
        it a condition: "the supply data show that the surge was not
        caused by deliberate manipulation".
      GOOD: "A trading house from the coast took over the town's grain
            warehouses in the autumn."  (a condition of its own; what it
            does to the manipulation question is the relation's job)
    Causal-denial constructions ("was not the result of", "not caused by",
    "did not cause") are rejected mechanically: state the condition and
    let the relation carry its causal significance.
  - DISTINCT SUBSTANCE. Every claim adds NEW content: a different
    condition, act, mechanism, actor or stage, never nearly what another
    claim says in different words. A causal chain (A -> B -> C)
    escalates in real content: a specific condition, then the
    intermediate outcome it produces, then the outcome that produces;
    never pad it by paraphrasing one idea at each step. A cause of Y is
    an earlier, SEPARATE condition, act or event that PRODUCES Y through
    a process in the world, never Y reworded or described a second time.
    This holds for the strongest links too: an overwhelming cause all but
    settles its outcome, and that licenses a tight causal connection, not
    paraphrase.
      BAD:  "The granary's roof gave way and fell in" as an overwhelming
            cause of "The granary's roof collapsed."  (one fact, two
            wordings)
      GOOD: "Builders working under a repair order refitted the granary's
            roof with green-timber tie-beams."  (an earlier act of its
            own; how strongly it bears on the collapse is the relation's to
            say)
  - CAUSAL LINKS. For X -> Y, X is a plausible CAUSE of Y in the story
    world: a condition, act or event UPSTREAM of Y that brings it about
    or holds it off. The test for every linked pair: could X have
    obtained before Y did, and would X still be a fact of the world if Y
    had not come about? A record, trace, symptom or measurement OF Y
    fails it: it is Y's effect, and a link from it into Y reads
    backwards. For the outcome "the mill fire was set deliberately": "the
    owner moved the mill's fire policy to a new underwriter" is a cause;
    "the wreckage held paraffin residue at three seats" is an effect and
    may not be a cause of it.
  - INDEPENDENT CAUSES. Claims that act on the SAME outcome (co-parents)
    are parallel, genuinely separate causal factors: different actors,
    mechanisms and conditions, each acting on the outcome on its own,
    with no connection between them but the outcome itself. VARY THE
    KIND of factor across co-parents — a standing arrangement, a
    person's motive or act, an institutional decision, a natural or
    technical condition, an economic pressure — and never write several
    factors that issue from one actor's single disposition (three
    decisions by the same steward are one factor wearing three hats).
    The test, with the shared outcome left UNSETTLED (nothing in the case
    settles it): would learning that one co-parent holds, on its own,
    shift your expectation that another does? Probe it: could one actor,
    decision, condition or event you can NAME account for several of
    them at once (one man's plan, one storm, one shortage)? If yes, they
    are correlated: replace one with a different kind of factor. Two
    co-parents are also one factor when one describes the cause,
    mechanism, component or consequence of what the other asserts
    ("foreign merchants coordinated a restriction of shipments" is the
    mechanism of "the shortage was a coordinated squeeze" — whoever ran
    the squeeze, the first makes the second near-certain), or fixes the
    other's date, count or content by arithmetic or a known constant (a
    conception season and the birth month; a total and one of its
    addends): such content belongs BETWEEN them in a chain, not beside
    them. And each claim acts only on the outcome it is linked to:
    smuggle in no detail that acts on a claim further downstream.
      BAD:  co-parents on "the mint debased its silver coinage that year":
            "The crown's silver levy left the mint short of bullion" AND
            "The mint's bullion stocks fell below the coinage quota in the
            spring."  (two facets of ONE condition: different facts on
            paper, but both are the same shortage — with the debasement
            question left open, one already predicts the other)
      GOOD: keep the levy; replace the stock shortfall with a factor of a
            different KIND: "The mint-master took a share in a
            river-trading syndicate."
  - SELF-CONTAINED. No claim may mention, presuppose or hint at another
    claim. Claims are revealed one at a time, so each is fully
    intelligible on its own, and a reader shown any subset of them must
    not learn from one claim's wording that another exists or what it
    says:
      * no demonstrative or back-reference ("these deliveries", "those
        same records", "this season", "the aforementioned audit") whose
        referent another claim states — name the referent inside the claim
        itself;
      * no UNSHOWN PRIOR ACT ("repeating the ten transfers", "a rerun of
        the diagnostic battery", "re-tested", "a second series"): state
        the act as its own act, or name the earlier act in the same
        sentence;
      * Never PRESUPPOSE an object or event that another claim introduces
        ("the ledger recovered from the cellar", "the sale of the mill",
        "the letter he forged"): every claim must make sense whether
        every other claim is true or false, so that
        ANY combination of the case's claims being true and false
        describes a coherent world.
    An outcome that sums up the causes below it is the commonest offender:
      BAD:  "The cumulative effect of these disruptive deliveries forced the
            guild to suspend production for an entire harvest season."
            (which deliveries? unintelligible on its own — and it folds
            its causes into the outcome)
      GOOD: "The founders' guild suspended all casting for an entire
            harvest season."  (the outcome alone, named in full; what
            brought it about is its causes' own claims)
  - NO COUNTS, NO CLOSING WORDS. Never state how many of the case's own
    records, exhibits or events there are, or that one is the only one —
    "the three decisive tests", "the only surviving text", "the original
    message" (implying a copy elsewhere), "both sittings": each tells a
    reader how many other claims exist, or presupposes an exhibit not
    shown. Nor close a class of the world with "only", "sole", "none
    but", "no other" or a count of its members ("held by just two men",
    "the one licensed carrier in the valley"): that rules on every other
    claim whose fact falls in the class. State the positive fact and
    leave the class open.
      BAD:  "Only two carters in the valley held the toll-road licence."
            (beside "The toll-road contract went to a valley carter", it
            fixes who could have won it)
      GOOD: "The toll-road licence required five years' carting in the
            valley."
    A definitional claim is the one claim that may close a set: under OR
    it names its closed set of kinds, under AND the window or bound its
    parts fix — drawn no wider than its parts ("one of three charges
    attending the ferry's relicensing", never "one of three heads only"
    over every charge in the year's accounts).
  - SAY NOTHING BEYOND YOUR LINKS. Your claim tells a reader nothing about
    any claim it is not linked to (the question in dispute above all)
    beyond what its causes already say, and carries no hint of direction
    or strength toward the claims it acts on (STRENGTH-NEUTRAL): no
    detail hinting at an outcome, a motive, a deed or a verdict the graph
    does not link it to. The reader takes every word as evidence.
      BAD:  "The baker paid off his flour merchant in full the week
            before the fire."  (beside "The bakery fire was set
            deliberately", it reads as a man settling accounts before a
            planned blaze)
      GOOD: "The baker settled his flour account at the quarter-day
            reckoning."
  - NO CAUSAL TAILS. State the condition and stop. Never append a clause
    that draws the outcome for the reader — "…, causing X", "…, which led
    to X", "…, which is why X", "…, setting off X", "…, so that X" — where
    X is (or paraphrases) a claim this one acts on: the link is its
    relation's to state, and a claim that argues its own consequence
    counts that link twice and gives the outcome away.
      BAD:  "The treasury routed the bridge surcharge into the war-fund
            account, which is how the covert alliance was financed."
      GOOD: "The treasury routed the bridge surcharge into the royal
            war-fund account."
  - SPECIFIC AND NEWSWORTHY. Each claim is specific, contingent and
    event-shaped: news a reader could NOT have guessed before it was
    stated, not background (how likely it is to hold is conveyed
    elsewhere). No truisms or general world knowledge ("prolonged
    droughts strain reserves"). State negative or default-true
    conditions as the outcome of a specific act or arrangement: not "the
    archive was unguarded" but "the cathedral chapter stood down its
    archive's night watch for the length of a quarantine order".
  - THE WORLD, NOT ITS RECORDS. A claim states what is so, never where it
    is written down or how it was measured: the record belongs to the
    claim's REPORT, written separately, and one record cited by two
    claims ties them together beyond their links.
      BAD:  "The mill's sluice gate was left raised through the night of
            the flood, as entered in the keeper's log."
      GOOD: "The mill's sluice gate was left raised through the night of
            the flood."
"""


#: the style rules and the edge cases, after STRENGTH-NEUTRAL (CL-21);
#: PLAIN LANGUAGE and ONE WORLD, ONE ERA are the shared rules every text
#: writer reads, at the end of the relation block (CL-20)
_CLAIM_RULES_MORE = """
  - SAME SCOPE. A cause and its outcome sit at the same scope, in the
    claims and in the relation between them: one mill's broken sluice can
    act on that mill's output or its owner's accounts, not on the water
    rates of the whole valley; a district-wide outcome needs a
    district-wide cause.
  - ONE TENSE. Write in the tense of the question in dispute: when it
    tells of a past event, standing arrangements are told in the past too.
      BAD:  "The miller keeps his accounts with the county bank."  (beside
            "the mill was flooded deliberately")
      GOOD: "The miller kept his accounts with the county bank."
  - STRAND-LOCAL INVENTIONS. The places, parties and institutions the
    World line and the question in dispute name are the case's shared
    setting. Anything you INVENT beyond them — a district or parish, a
    court, office or board, a register, ledger or instrument, a firm, a
    named person — belongs to the strand of the claim that introduces it.
    Never reuse a name a claim of ANOTHER strand invented (THE CASE SO FAR
    shows them), and never route several strands through one invented
    authority: one parish's court, surveyor and tax office are one
    record-keeper vouching for every strand it appears in. A claim may
    share named things with its own strand's claims, the claims linked
    to it, and — a GATE claim — with the cause and
    outcome of the link it gates.
      BAD:  one parish named in two strands — its court "entered the
            miller's debts in its roll" in one, its surveyor "rated the
            mill race at half its value" in the other  (one parish's
            officers vouching for both strands)
      GOOD: keep the court roll; give the other strand a record-keeper of
            its own: "A surveyor engaged by the mill's underwriters rated
            the mill race at half its value."
  - OWN WORLD ONLY. Ground claims in the fiction: invented places, people,
    institutions, methods. Use a real-world mechanism (a disease's course,
    a metal's melting point) only if its commonly known force matches the
    stated strength of its link; otherwise invent a mechanism and let its
    reliability be whatever the argument needs.
  - EFFECT CLAIMS. A claim BELOW the question in dispute (an effect of
    it, or of something it brings about) is a change its causes PRODUCE
    in the world: a later act or event, or a lasting mark the cause leaves
    (a residue, a changed arrangement, a gap in a stock). State the
    change itself, never the record, report or
    measurement that notes it: that is the claim's REPORT, written
    separately. The test runs the other way from CAUSAL LINKS: if the
    effect could have come about before its cause did, or stand as a fact
    of the world with the cause absent, it is not that cause's effect.
    Two look-alikes fail it: a STANDING FACT the world had all along (a
    geometry, an orientation, a composition, an age, an inborn trait),
    however well it fits a later cause; and a fact you would merely
    REASON TO from the cause ("if the mill was torched, its owner must
    have been in debt"), an inference, not a production. Name the process
    by which the cause makes the effect come about; if there is none,
    write a different effect. An effect that carries a date or term
    places it after its cause in its own wording ("in the term after …",
    "by the following spring"), or leaves the date out. An effect is
    still an OUTCOME: never a verdict on its causes, a restatement of one
    of them, or a bare consequence-in-name ("the effects of X were
    felt"). Fellow effects of one cause are SEPARATE consequences
    (different acts, actors, places, events): given that cause, nothing
    but the cause itself connects them. An effect with several causes is
    one outcome each of them could bring about or hold off on its own, by
    a different mechanism — unless YOUR NODE calls it a JOINT effect,
    which needs all its causes together.
  - DEFINITIONAL CLAIMS. A definitional claim (YOUR NODE says when yours
    is one, and gives its own rule) is ONE claim: it states the fact its
    parts settle, one level up from them (under OR, the kinds its parts
    fall under), never the parts' own particulars strung together.
  - DATED EVENTS — a lean, not a ban. An event needs no calendar date:
    give one only when it carries the claim's force. A date invites
    dependence across strands: an event dated earlier anywhere in the
    case can shape a later-dated event in an unrelated strand. When a
    claim needs its date (a filing, a witnessed signature), make sure no
    other strand's dated event could plausibly sit upstream or downstream
    of it in time.
"""


#: every rule for claims, in the order the system prompt carries them
#: around STRENGTH-NEUTRAL
SYSTEM_RULES = _CLAIM_RULES_KEY + _CLAIM_RULES_MORE


# Claim text deliberately UNDERDETERMINES the causal link — direction and
# strength are supplied by the separately written relations # D-75
STRENGTH_NEUTRAL = """\
  - STRENGTH-NEUTRAL. Write each claim as a plain fact that does not by
    itself reveal whether, or how strongly, it acts on its neighbours: the
    relations carry the direction and strength. A reader shown only the
    two claims of a link should find it plausible but NOT be able to
    guess its direction or strength from the wording ("the mill's
    insurance was renewed through a new underwriting house": whether that
    promotes or inhibits a deliberate fire depends on facts stated
    elsewhere). Still forbidden at any strength: a claim that is the
    negation, a contradiction, an entailment or a restatement of a claim
    it acts on, or a verdict on the outcome's own question — a cause must
    leave the outcome open. No editorializing markers ("suspiciously", "as
    expected", "damningly")."""


def combined_system_prompt():
    """The annotation system prompt: the one-claim-per-call intro, the key
    claim rules, the strength block, the claim style rules and edge cases,
    the rules for relations (two clauses, one per truth state of the
    cause, and the rules every text writer shares), then the case rules.
    Run-stable — one cacheable prefix for every call of the run (the
    per-run context is appended by `run_context`)."""
    from .. import reasons as _reasons
    return (_SYSTEM_INTRO_COMBINED + _CLAIM_RULES_KEY + STRENGTH_NEUTRAL
            + _CLAIM_RULES_MORE + _reasons.combined_edge_block() + "\n\n" + CASE_RULES)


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
        ctx.append(f"The question in dispute: {hypothesis}")
    if min_words or max_words:
        if min_words and max_words:
            bound = f"between {min_words} and {max_words} words"
        elif min_words:
            bound = f"at least {min_words} words"
        else:
            bound = f"at most {max_words} words"
        ctx.append(f"LENGTH: every claim must be {bound} long.")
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
        return f"spans multiple lines: “{text}”"
    if _OPINION_RE.search(text):
        return (f"contains 'should'/'ought' — propositions must be "
                f"statements of fact, not recommendations: “{text}”")
    n = len(text.split())
    if min_words is not None and n < max(1, min_words - _MIN_SLACK):
        return (f"is {n} words (want {min_words}"
                + (f"-{max_words}" if max_words else "")
                + f"): “{text}”")
    if max_words is not None and n > max_words + _MAX_SLACK:
        return (f"is {n} words (want "
                + (f"{min_words}-" if min_words else "at most ")
                + f"{max_words}): “{text}”")
    return None
