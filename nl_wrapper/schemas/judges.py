"""The QC judges' verdict schemas (the qc package) and the entity
register."""
from typing import Annotated, List

from pydantic import BaseModel, BeforeValidator
from pydantic.json_schema import SkipJsonSchema

from .common import _choice

# ── Decoration QC gates (the qc package) — blind graders, numbers hidden ──
# FIELD ORDER: answer fields first, `reasoning` LAST. sonnet-5's
# forced-tool output intermittently drifts from JSON into XML parameter
# syntax mid-object or truncates (a stochastic, time-varying provider-side
# fault — byte-identical requests fail ~35% in a bad window and 0% minutes
# later; NOT schema-determined). Answer-first is damage geometry: the
# answer field is the only REQUIRED one, so any prefix that gets it out
# validates, and client-side recovery (salvage.py + the schema
# retry) handles the rest. Both default judges reason natively, so nothing
# is lost by putting the scratchpad last. EVERY judge verdict has at least
# one answer field with no default (J-09): a cut-off or empty answer fails
# validation and is asked again, never read as a clean pass.


def _id_list(v):
    """A list of claim ids; a judge that writes one id as a bare string (or
    an empty string for none) is read as that list."""
    if isinstance(v, str):
        return [v.strip()] if v.strip() else []
    return v


class GateFactorEstimate(BaseModel):
    """The two odds multipliers a gate text conveys while the gate holds."""
    # the gate-text check (qc.FACTOR_CHECK_SYSTEM alone): no reliance
    # question is asked there (J-22)
    up: float               # odds multiplier on Y when X turns out TRUE
    down: float             # odds multiplier on Y when X turns out FALSE
    reasoning: str = ""


class FactorEstimate(BaseModel):
    """The two odds multipliers a link account conveys, and the other claims
    its mechanism relies on."""
    # the edge check (FACTOR_CHECK_SYSTEM + EDGE_RELIANCE_RULES). Whether
    # the account is about its claims as stated and gives a way the cause
    # acts is the mechanism judge's (MechanismVerdict; ruling P21, G9)
    up: float               # odds multiplier on Y when X turns out TRUE
    down: float             # odds multiplier on Y when X turns out FALSE
    # the ids of OTHER claims of the case whose facts the account's
    # mechanism relies on
    relies_on: Annotated[List[str], BeforeValidator(_id_list)] = []
    relied_words: str = ""  # the account's words that take those facts in
    reasoning: str = ""


class EvidenceFactorEstimate(BaseModel):
    """The one odds multiplier a report on file applies to its claim."""
    factor: float           # > 1 raises the claim's odds, < 1 lowers them
    reasoning: str = ""


class GateEffectVerdict(BaseModel):
    """Which change a gate text describes, and whether the gate's
    condition can produce it."""
    # `change` is REQUIRED: an unread change is never a pass (J-09, J-23)
    # the change the text describes; "no different" (the link works as it
    # normally does) was "unchanged" before G9 (J-03), which still reads so
    change: _choice("switched off", "weakened", "strengthened", "reversed",
                    "no different", prefixes={
                        "switched off": ("switch",), "weakened": ("weak",),
                        "strengthened": ("strength",), "reversed": ("revers",),
                        "no different": ("unchang", "no change", "the same")})
    mechanism_fits: bool = True   # does the gate claim's condition, as
    #                               described, produce that change, with
    #                               both clauses consistent with the claim?
    note: str = ""
    reasoning: str = ""


class CredenceEstimate(BaseModel):
    """The one probability a starting-credence text conveys for its
    claim."""
    probability: float      # P(claim) before anything else is revealed
    # (credence gate, with the case) what the account rests on: "general"
    # (general knowledge and the setting), "claim" (another claim's
    # content: its id in grounds_claim) or "invented" (a fact of the case
    # nobody states); grounds_words quotes the account
    grounds: _choice("general", "claim", "invented") = "general"
    grounds_claim: str = ""
    grounds_words: str = ""
    reasoning: str = ""


class LinkRanking(BaseModel):
    """One claim's links, by label, strongest first."""
    order: List[str]
    reasoning: str = ""




class RestatementVerdict(BaseModel):
    """The verdict on one pair of claims, read without any link text."""
    restatement: bool       # X is Y (or its negation/verdict) in disguise
    brings_about: bool = True   # (causal pairs) Y is something X can bring
    #                             about or hold off — not a standing fact,
    #                             a sign of X, or independent of X
    # (causal pairs) can each listed COMBINATION of X and Y happen —
    # "ordinary" / "far-fetched" / "impossible" — and one concrete
    # circumstance for it (qc.entailed_halves)
    combination_a: _choice("ordinary", "far-fetched", "impossible") = "ordinary"
    circumstance_a: str = ""
    combination_b: _choice("ordinary", "far-fetched", "impossible") = "ordinary"
    circumstance_b: str = ""
    # (causal pairs) does Y's wording take for granted an event, act,
    # object or arrangement that X asserts?
    presupposes_cause: bool = False
    presupposed: str = ""   # Y's words that take it for granted
    note: str = ""          # one line naming the shared state of affairs
    #                         (or, when brings_about is false, why not)
    reasoning: str = ""


class PartRewordingVerdict(BaseModel):
    """Is a part of a definitional claim its whole reworded?"""
    # the constitutive-pair check (qc.CONSTITUTIVE_PAIR_SYSTEM): only the
    # three fields its prompt asks (J-08)
    restatement: bool       # X is Y reworded at the same level
    note: str = ""          # one line naming the shared same-level fact
    reasoning: str = ""


class IndependenceVerdict(BaseModel):
    independent: bool       # the causes stay independent (outcome unsettled)?
    offending: List[str] = []   # ids of a correlated pair/set (when not)
    note: str = ""          # one line: the shared factor found
    reasoning: str = ""


class CouplingVerdict(BaseModel):
    coupled: bool           # do the two claims inform each other beyond
    #                         the case's own inference channels?
    # how far A moves a reader's expectation of B (only "clear" counts)
    shift: _choice("none", "slight", "clear") = "none"
    carrier: str = ""       # the named shared thing carrying the coupling
    note: str = ""          # one line for the report
    reasoning: str = ""


class ObservationIndependence(BaseModel):
    """The verdict on one report's observation, read beside its claim."""
    # screening off is the screening judge's (`ScreeningVerdict`): the three
    # fields below are kept out of the schema this judge fills
    bears_beyond: SkipJsonSchema[bool] = False
    beyond_claim: SkipJsonSchema[str] = ""
    beyond_why: SkipJsonSchema[str] = ""
    # in the order the prompt asks them; `restates_claim` (question 1) is
    # REQUIRED, so an empty or cut-off answer is never a pass (J-09)
    restates_claim: bool    # does the observation merely re-assert its OWN
    #                         claim (an instrument wrapper on its content)?
    restated: str = ""      # the observation's words that re-assert it
    denies_claim: bool = False  # does the observation DENY its own claim
                                # (the claim's negation behind an instrument
                                # wrapper — a verdict against it)? Defaults
                                # to pass.
    denied: str = ""        # the observation's words that deny it
    presupposes_other: bool = False   # does it presuppose or contradict
    #                                   ANOTHER claim of the case (linked
    #                                   or not)?
    other_claim: str = ""   # that claim's id, when true
    shared_source: bool = False       # is its source, in substance, the
    #                                   source of another report on file?
    source_of: str = ""     # the other report's claim id, when true
    # read as stated, with its claim, which way the observation points:
    # "likelier" / "less likely" / "neither" (empty: not answered)
    points: _choice("likelier", "less likely", "neither", "") = ""
    points_why: str = ""
    note: str = ""
    reasoning: str = ""


class BeyondClaim(BaseModel):
    """A claim a report still bears on once its own claim is settled."""
    claim: str              # the claim's id exactly as listed
    # the supposition under which it does
    when: _choice("true", "false", "both", "") = ""
    why: str = ""           # one line


class ScreeningVerdict(BaseModel):
    """Every claim a report still bears on with its own claim settled,
    either way."""
    beyond: List[BeyondClaim]   # REQUIRED: empty only when it bears on none
    reasoning: str = ""


class MechanismVerdict(BaseModel):
    """The verdict on one link account: does it work on a fact near a
    claim instead of the claim as stated, does it lack a way the cause
    brings the outcome about, and does either half contradict the
    setting?"""
    nearby: bool            # REQUIRED: no answer is never a pass (J-09)
    nearby_why: str = ""
    missing: bool = False
    missing_why: str = ""
    setting: bool = False   # a half of the account contradicts the setting
    setting_why: str = ""
    reasoning: str = ""


class ConstituentLeak(BaseModel):
    """One part whose text points at the whole's other parts."""
    part: str               # the part's id exactly as given
    words: str = ""         # the offending words, quoted from its text
    note: str = ""          # one line


class ConstituentLeakVerdict(BaseModel):
    """Every part of one whole whose text reveals anything about the other
    parts."""
    leaks: List[ConstituentLeak]
    reasoning: str = ""


class PartOverlap(BaseModel):
    """Two parts of one whole that are not separate facts."""
    a: str                  # a part id exactly as given
    b: str                  # the other part id
    carrier: str = ""       # the named shared thing
    note: str = ""          # one line


class DefinitionPart(BaseModel):
    """The answer for one part, read plainly: AND — is the
    whole true only when this part is true? OR — is the whole true whenever
    this part is true?"""
    part: str               # the part's id exactly as given
    holds: bool = True
    contradicts: bool = False   # the part and the whole cannot both be true
    follows: bool = False   # a step taken because the whole holds (D-146)
    why: str = ""           # one line


class DefinitionVerdict(BaseModel):
    """The verdict on the claims of one whole and its parts, read plainly:
    each part's answer; the converse (AND: with every part true, is the
    whole true? OR: is the whole false whenever no part is true?); and
    every pair of parts that are not separate facts."""
    # qc.definition_check_system; calibrated 2026-10-29 against built
    # controls, no hunting for "ordinary" exceptions (D-29)
    parts: List[DefinitionPart] = []
    converse_holds: bool    # REQUIRED: no answer is never a pass (J-09)
    converse_why: str = ""
    overlaps: List[PartOverlap] = []
    reasoning: str = ""


class CausePair(BaseModel):
    """One pair of an outcome's causes, as the cause-order gate asks it."""
    first: str              # a cause's id exactly as given
    second: str             # the other cause's id exactly as given
    stronger: _choice("first", "second", "comparable") = "comparable"
    why: str = ""           # one line


class PremiseLink(BaseModel):
    """One cause of an outcome, as the unstated-premise check asks it."""
    cause: str              # the cause's id exactly as given
    needs_fact: bool = False
    fact: str = ""          # the missing fact, one line
    why: str = ""           # one line


class PremiseVerdict(BaseModel):
    """For each listed cause of one outcome: can it act on the outcome,
    in the direction given, from the two claims alone (D-147)?"""
    links: List[PremiseLink]  # REQUIRED: one entry per listed cause
    reasoning: str = ""


class CauseOrderVerdict(BaseModel):
    """For each listed pair of one outcome's causes, which would move the
    outcome's odds more at its stronger side — read from the claims
    alone."""
    pairs: List[CausePair]  # REQUIRED: one entry per listed pair
    reasoning: str = ""


class IsolationLink(BaseModel):
    """One text to check that the text under test informs, or is informed
    by, beyond its held causes."""
    other: str              # the other text's id exactly as listed
    inference: str = ""     # what a careful reader would infer, one line
    carrier: str = ""       # the quoted words that carry it
    carrier_in: str = ""    # the id of the claim whose text holds them
    excludes: bool = False  # the two cannot both hold


class IsolationVerdict(BaseModel):
    """With the held texts known either way and nothing else known, every
    text to check that the text under test and it inform each other."""
    # the claim-level isolation gate (qc.ISOLATION_CHECK_SYSTEM) and the
    # stage-1 plan check (qc.PLAN_ISOLATION_SYSTEM); `links` is REQUIRED
    # (empty when nothing links): no answer is never a pass (J-09)
    links: List[IsolationLink]
    reasoning: str = ""


class StrandClaim(BaseModel):
    """One claim of a gate's strand, as the gate-strand check asks it."""
    claim: str              # the claim's id exactly as given
    adds: bool = False      # with the gate known either way, it still bears on the link
    words: str = ""         # the fewest words of the claim carrying it
    why: str = ""           # one line


class GateStrandVerdict(BaseModel):
    """For each claim of one gate's strand: with the gate known either way,
    does it still bear on the gated link by itself (D-151)?"""
    claims: List[StrandClaim]   # REQUIRED: one entry per listed claim
    reasoning: str = ""


class GateAloneJudgment(BaseModel):
    """A gate against the outcome of the link it gates: apart from changing
    how the link's cause acts, does the gate move the outcome by itself?"""
    # every field REQUIRED: no answer is never a pass
    acts_alone: bool
    words: str              # the fewest words of the gate carrying the tie
    reason: str


class LinkConflict(BaseModel):
    """Two of one outcome's link accounts that assume opposite things about
    the same unstated fact."""
    a: str                  # a cause's id exactly as listed
    b: str                  # the other cause's id exactly as listed
    fact: str = ""          # the unstated fact, one line
    note: str = ""


class LinkConsistencyVerdict(BaseModel):
    """Pairs of one outcome's link accounts that assume opposite things
    about the same unstated fact."""
    conflicts: List[LinkConflict]   # REQUIRED: empty when the accounts agree
    reasoning: str = ""


# ── the case's entity register (phase C of the r3 review plan) ────────────
class EntityMention(BaseModel):
    item: str               # the tagged item id exactly as given ("n3",
    #                         "n3/evidence", "n3/source", "n3/blurb", ...)
    words: str = ""         # the words used there


class Entity(BaseModel):
    """One person, group, vessel, institution, place or record, with every
    alias merged into one entry."""
    name: str               # one canonical name
    kind: str = ""          # person / group / vessel / institution /
    #                         place / record
    setting: bool = False   # part of the world's shared setting (named in
    #                         the WORLD or HYPOTHESIS lines)
    mentions: List[EntityMention] = []


class EntityConflict(BaseModel):
    entity: str             # the canonical name
    items: List[str] = []   # the item tags of the texts in conflict
    note: str = ""          # the incompatible names or attributes


class EntityRegister(BaseModel):
    # answer first, `reasoning` last (MSG-31); `entities` is REQUIRED, so an
    # empty or cut-off answer is asked again, never read as an empty register
    entities: List[Entity]
    conflicts: List[EntityConflict] = []
    reasoning: str = ""


