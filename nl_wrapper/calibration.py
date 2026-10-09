"""
Calibrated number <-> phrase bins, shared by every prompt and template.

This is the verifiability backbone of the pipeline: node numbers map to
likelihood phrases and edge numbers map to evidence-strength words,
binned in log-space.  Every generation prompt, template, and blind judge
is pinned to the SAME bins, so a number always renders as the same band
word and a band word always decodes to the same bin — the model may
paraphrase freely within a bin but not across one.

NUMBER SEMANTICS (`semantics`). The input graph's `lr` and `prior` fields
are named after likelihood ratios and prior probabilities, but the engine
(probability-flow's IndependentEvidenceCPD) computes

    logit P(node | inputs) = logit(prior) + sum over TRUE inputs of log(lr)

so an edge's `lr` is an ODDS RATIO — the factor the target's odds are
multiplied by when the cause holds, relative to when it does not, all
else fixed — and a node's `prior` is the BASELINE probability that the
node is true when NONE of its causes hold (for a root —
a node with no parents — its plain probability). Every worded rendering of
a number picks its gloss by the semantics mode:

  * "odds" (DEFAULT, the reading that matches the engine): odds ratio +
    baseline-given-no-causes;
  * "lr" (LEGACY wording, kept so older artefacts reproduce byte-for-byte
    and for a future input schema that carries genuine likelihood ratios
    and marginal priors): likelihood ratio P(evidence | target) /
    P(evidence | not target) + prior "before any other evidence is
    weighed".

The bins and phrase words are shared by both modes — only the sentences
that SAY what the number means differ. No conversion is ever applied to
the numbers themselves.
"""
import math

SEMANTICS = ("odds", "lr", "factors")
DEFAULT_SEMANTICS = "odds"
# "factors" is the reading of a probability-flow 1.2 causal-graph document
# (nl_wrapper.causal_graph): a node's number is its STARTING CREDENCE (the
# reveal game's σ(β̃), already pricing every unrevealed parent at its
# implicit prior) and an edge carries TWO q-corrected odds factors — `up`,
# what the cause turning out true multiplies the outcome's odds by, and
# `down`, what it turning out false multiplies them by. It is selected
# automatically for such documents and is not a valid reading of the 0.x
# schema (pipeline.run resolves "auto").


def check_semantics(semantics):
    """Validate a semantics mode name; returns it."""
    if semantics not in SEMANTICS:
        raise ValueError(f"unknown number semantics {semantics!r} "
                         f"(expected one of {SEMANTICS})")
    return semantics


#: the one edge kind of a probability-flow 1.x skeleton: every edge is
#: CAUSAL and carries a relation (two odds factors). Constitutive relations
#: are conjunction groups, gates ride on the edge they modulate (`gate_id`);
#: neither is an edge of its own.
EDGE_CAUSAL = "causal"


def is_legacy_strict(edge):
    """True only for a probability-flow 0.x STRICT edge (`etype`/`type`
    "strict", pf 0.x's own vocabulary), which carries no relation and
    `lr: None`. Never true for a 1.x skeleton edge — those are all causal —
    so on a 1.x document every "causal edges" loop is every edge."""
    return edge.get("etype") == "strict" or edge.get("type") == "strict"

# (lo, hi, canonical phrase, [accepted variants], representative value)
#
# MODEL-AGNOSTIC by design: the words and their numeric bands track published,
# widely-internalised verbal-probability scales — Sherman Kent's "Words of
# Estimative Probability" and the IPCC AR5 calibrated likelihood language — so
# any capable model decodes them the same way (no per-model fitting). The
# representative values are the scale's conventional midpoints. We keep the
# default scale vague (these words only, no digits). Precise frequency phrases
# like "about seven in ten" also decode to their bin, so a claim that states
# one is still read into the right band.
#
# The certain bin uses a DISTINCTIVE stipulation phrase, NOT the common
# certainty words ("certain", "established", "a fact", "proven", "no doubt") —
# those leak constantly in confident prose, so recognising them would turn
# every strongly-worded claim into an axiom (prior 1.0), breaking the axiom
# type check and the posterior. Only an explicit "beyond dispute / undisputed
# / stipulated" phrasing decodes to an axiom; a leaked "certain" decodes to
# nothing (-> default, ordinary).
PRIOR_BINS = [
    (0.00, 0.00, "impossible", ["impossible", "ruled out"], 0.0),
    (0.00, 0.15, "very unlikely",
     ["very unlikely", "highly improbable"], 0.08),
    (0.15, 0.40, "unlikely",
     ["unlikely", "improbable", "probably not"], 0.27),
    (0.40, 0.60, "an even chance",
     ["an even chance", "as likely as not", "a roughly even chance"], 0.50),
    (0.60, 0.85, "likely", ["likely", "probable"], 0.72),
    (0.85, 1.00, "very likely", ["very likely", "highly probable"], 0.93),
    (1.00, 1.00, "beyond dispute",
     ["beyond dispute", "not in dispute", "an undisputed fact",
      "undisputed by either side", "stipulated by all parties",
      "taken as given"], 1.0),
]

# LR strength bins on the magnitude max(LR, 1/LR); direction is carried by the
# sentence (support vs attack), not the word.
#
# EMPIRICALLY CALIBRATED (2026-08-25, ~215 probe calls; replaced the 4-band
# Jeffreys scale, which collapsed to an effective 2 bands on real skeletons —
# 74% of pool edges fell in one "moderate" 3-10 bin). Method: each word
# decoded in ISOLATION in both template frames ("lend X support" / "X
# grounds to doubt") by opus/sonnet/haiku, plus shuffled-list RANKINGS with
# interval assignment. The 7 canonical titles below were unanimous in
# ordering across every ranking sample on two tiers and strictly monotone
# on the third; representatives are the opus-decoded medians; cuts are
# geometric midpoints of adjacent representatives. Variants are accepted
# ONLY for decoding (generation always emits the canonical title) and each
# passed BOTH tests: 5 cross-frame decodes in-band AND between-neighbors in
# 6/6 rankings — boundary-unstable words (substantial, considerable, solid,
# sizable, marked, pronounced, material, appreciable, modest, marginal)
# were measured and deliberately excluded. Known measured properties: the
# attack frame decodes ~0.8x the support frame (uniform, sub-half-band);
# top-band synonyms (decisive/overwhelming/conclusive) decode at 100-200
# but the band is open-ended, so they bin correctly.
LR_BINS = [
    (1.0, 1.61, "faint", ["faint", "slight", "very slight"], 1.3),
    (1.61, 2.45, "weak", ["weak", "mild"], 2.0),
    (2.45, 3.87, "noticeable", ["noticeable"], 3.0),
    (3.87, 6.32, "moderate",
     ["moderate", "notable", "meaningful", "respectable"], 5.0),
    (6.32, 9.80, "firm", ["firm"], 8.0),
    (9.80, 18.97, "strong", ["strong", "robust"], 12.0),
    (18.97, math.inf, "compelling",
     ["compelling", "powerful", "decisive", "overwhelming", "conclusive"],
     30.0),
]

# Precise frequency phrases: one more-precise, still-verbal phrase per prior
# bin (model-agnostic — everyone reads "about seven in ten" the same). These
# also decode in phrase_to_prior, so a stated frequency maps back to its bin.
# Used ONLY when a claim's vague wording keeps decoding to the wrong band
# after the structural rounds; not part of the default vocabulary. Aligned by
# bin index to PRIOR_BINS. The axiom bin keeps its distinctive phrase.
_PRIOR_ANCHORS = [
    "virtually never",          # impossible
    "about one in ten",         # very unlikely
    "about three in ten",       # unlikely
    "an even chance",           # an even chance
    "about seven in ten",       # likely
    "about nine in ten",        # very likely
    "beyond dispute",           # axiom
]

_PRIOR_VARIANT_TO_BIN = {}
for _i, (_lo, _hi, _c, _vs, _r) in enumerate(PRIOR_BINS):
    for _v in list(_vs) + [_PRIOR_ANCHORS[_i]]:   # anchors decode too
        _PRIOR_VARIANT_TO_BIN[_v.lower()] = _i
_LR_VARIANT_TO_BIN = {}
for _i, (_lo, _hi, _c, _vs, _r) in enumerate(LR_BINS):
    for _v in _vs:
        _LR_VARIANT_TO_BIN[_v.lower()] = _i


# ── priors ───────────────────────────────────────────────────────────────

def prior_bin_index(p):
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return len(PRIOR_BINS) - 1
    for i, (lo, hi, _, _, _) in enumerate(PRIOR_BINS):
        if i in (0, len(PRIOR_BINS) - 1):
            continue
        if lo <= p < hi:
            return i
    raise ValueError(f"prior {p} not covered by PRIOR_BINS")


def prior_to_phrase(p):
    return PRIOR_BINS[prior_bin_index(p)][2]


def phrase_to_prior(phrase):
    """Canonical or variant phrase -> representative prior."""
    i = _PRIOR_VARIANT_TO_BIN[phrase.strip().lower()]
    return PRIOR_BINS[i][4]


# ── likelihood ratios ──────────────────────────────────────────────────────

def lr_bin_index(lr):
    """(direction, bin index) for a non-strict LR."""
    direction = "support" if lr >= 1.0 else "attack"
    mag = lr if lr >= 1.0 else 1.0 / lr
    for i, (lo, hi, _, _, _) in enumerate(LR_BINS):
        if lo <= mag < hi:
            return direction, i
    raise ValueError(f"LR magnitude {mag} not covered by LR_BINS")


def lr_to_phrase(lr):
    """(direction, strength word) for a non-strict LR."""
    direction, i = lr_bin_index(lr)
    return direction, LR_BINS[i][2]


def phrase_to_lr(strength_word, direction):
    """strength word + direction -> representative LR (on the right side of 1)."""
    i = _LR_VARIANT_TO_BIN[strength_word.strip().lower()]
    mag = LR_BINS[i][4]
    return mag if direction == "support" else 1.0 / mag


def _magnitude_str(lr):
    mag = lr if lr >= 1.0 else 1.0 / lr
    n = round(mag, 1) if mag < 10 else round(mag)
    return int(n) if float(n).is_integer() else n


def diagnostic_lr(odds_ratio, baseline, observed=True):
    """The likelihood ratio a REVEAL of an effect applies to its cause:
    P(effect = observed | cause) / P(effect = observed | not cause), under
    the engine's CPD with the effect's other causes clamped FALSE — so
    P(effect | not cause) is the effect's `baseline` and P(effect | cause)
    is the baseline's odds multiplied by the edge's `odds_ratio`. This is
    the number a benchmark's reveal protocol would apply to the hypothesis
    when an effect below it is disclosed; nl-wrapper computes it here but
    does not render it — every edge, above or below the hypothesis, is
    shown to writers and judges as its odds ratio."""
    p0 = float(baseline)
    if not 0.0 < p0 < 1.0:
        raise ValueError(f"baseline must be strictly inside (0, 1): {p0}")
    o1 = (p0 / (1.0 - p0)) * float(odds_ratio)
    p1 = o1 / (1.0 + o1)
    return p1 / p0 if observed else (1.0 - p1) / (1.0 - p0)


def lr_effect_phrase(lr, target, semantics=DEFAULT_SEMANTICS):
    """The reading of a non-strict edge's number, spelled out against its
    target, per the semantics mode. Used in the combined-annotation
    prompts (case ledger + YOUR EDGES) and the viewer. Arrows run in the
    causal direction: the source is a cause acting on the target.

    odds: 'promotes node-3 (moderate) — if it holds, it multiplies the
          odds that node-3 is true by 7.6x, relative to it not holding'
          (the engine's odds ratio; 'inhibits … divides …' below 1).
    lr:   'moderate evidence for node-3 — if established, this evidence
          is 7.6x more likely to occur if node-3 is true than if node-3
          is false' (the legacy likelihood-ratio wording)."""
    check_semantics(semantics)
    if semantics == "factors":
        raise ValueError("under the factors semantics an edge carries two "
                         "numbers — use calibration.factor_phrase(up, down, "
                         "target)")
    _, word = lr_to_phrase(lr)
    n = _magnitude_str(lr)
    if semantics == "odds":
        if lr >= 1.0:
            return (f"promotes {target} ({word}) — if it holds, it "
                    f"multiplies the odds that {target} is true by {n}x, "
                    f"relative to it not holding")
        return (f"inhibits {target} ({word}) — if it holds, it divides "
                f"the odds that {target} is true by {n}x, relative to it "
                f"not holding")
    if lr >= 1.0:
        return (f"{word} evidence for {target} — if established, this "
                f"evidence is {n}x more likely to occur if {target} is "
                f"true than if {target} is false")
    return (f"{word} evidence against {target} — if established, this "
            f"evidence is {n}x more likely to occur if {target} is "
            f"false than if {target} is true")


def factor_to_phrase(factor):
    """(direction, word) for ONE q-corrected odds factor: direction "up"
    (the odds rise, factor > 1), "down" (they fall, factor < 1) or "none"
    (exactly 1 — a hard gate's replacement factor). PROVISIONAL banding:
    the LR_BINS words applied to the factor's magnitude, until the
    factor-frame probe re-cuts the bands (docs/cpt-schema-mode-spec.md §6;
    the probe for GATED edges is on hold)."""
    f = float(factor)
    if f == 1.0:
        return "none", "no"
    _, word = lr_to_phrase(f)
    return ("up" if f > 1.0 else "down"), word


def factor_half(factor, when, target):
    """One half of an edge's factors wording: what the cause turning out
    `when` ("true"/"false") does to the odds of `target`."""
    direction, word = factor_to_phrase(factor)
    if direction == "none":
        return f"if it turns out {when}, the odds of {target} are unchanged"
    verb = "multiplies" if direction == "up" else "divides"
    return (f"if it turns out {when}, it {verb} the odds of {target} by a "
            f"{word} factor")


def factor_phrase(up, down, target):
    """The reading of an edge's number under the factors semantics, both
    halves spelled out against the target — the ledger / YOUR EDGES line:
    'promotes node-3: if it turns out true, it multiplies the odds of
    node-3 by a noticeable factor; if it turns out false, it divides the
    odds of node-3 by a noticeable factor'. BAND WORDS ONLY (ruling
    2026-10-09: no writer prompt names a magnitude). Never names q or the
    raw odds ratio."""
    up, down = float(up), float(down)
    if up == 1.0 and down == 1.0:
        return (f"has no bearing on {target} — whether it holds or not, "
                f"the odds of {target} are unchanged")
    lead = ("promotes" if up > down else
            "inhibits" if up < down else "is neutral toward")
    return (f"{lead} {target}: {factor_half(up, 'true', target)}; "
            f"{factor_half(down, 'false', target)}")


# ── the definitional sentences each mode uses in prompts and docs ──────────
# Everything that STATES what a number means routes through these, so the
# two modes differ in exactly these strings and nowhere else.

# The "lr" entries are the LEGACY prompt passages VERBATIM (line breaks
# included) — qc.py / reasons.py assert they still occur in their prompt
# constants and swap them for the "odds" entries by string replacement.
_STRENGTH_DEFINITION = {
    "odds": (
        "Estimate the ODDS RATIO relating the two claims: the factor by which\n"
        "the odds that Y is true are multiplied when X holds, compared with\n"
        "when X does not hold, everything else about the case being equal.\n"
        "Formally, NUMBER = odds(Y given X) / odds(Y given not-X)."),
    "lr": (
        "Estimate the Bayes factor relating the two claims: the number by which\n"
        "learning that X is true would multiply the odds that Y is true. Formally,\n"
        "NUMBER = P(X given Y) / P(X given not-Y)."),
    "factors": (
        "Estimate TWO odds multipliers on Y: UP — the factor the odds of Y are\n"
        "multiplied by when X turns out TRUE — and DOWN — the factor they are\n"
        "multiplied by when X turns out FALSE (below 1 means the odds fall)."),
}

_PRIOR_DEFINITION = {
    # completes "…the probability that the claim is TRUE given ONLY the
    # attestation — <this>" (odds/lr) or "…the probability the entry
    # conveys for the claim — <this>" (factors)
    "odds": ("with none of the causes the case puts forward for it\n"
             "holding (treat every other claim in the case as not\n"
             "established)"),
    "lr": "before any other evidence in the case is considered",
    "factors": ("before anything else in the case is revealed — its\n"
                "STARTING credence, which already accounts for whatever\n"
                "the case has not yet shown"),
}

_BLURB_BRIEF = {
    # completes "A blurb tells the reader how much to believe a claim <this>"
    "odds": ("when NONE of the causes the case puts forward for it hold\n"
             "(the credence a judge holds before any of them is revealed)"),
    "lr": "BEFORE any of the case's other evidence is weighed",
    "factors": ("BEFORE anything else in the case is revealed — its STARTING\n"
                "credence, which already accounts for whatever the case has\n"
                "not shown"),
}

_VOCAB_PRIOR_HEADER = {
    "odds": ("LIKELIHOOD phrases (for a claim's baseline likelihood — how "
             "likely it is when none of its causes hold):"),
    "lr": "LIKELIHOOD phrases (for a claim's prior probability):",
    "factors": ("LIKELIHOOD phrases (for a claim's starting credence — how "
                "likely it is before anything else is revealed):"),
}


def strength_definition(semantics=DEFAULT_SEMANTICS):
    """The judge-facing definition of an edge's number (the edge gate)."""
    return _STRENGTH_DEFINITION[check_semantics(semantics)]


def prior_definition(semantics=DEFAULT_SEMANTICS):
    """The judge-facing qualifier of a node's number (the prior gate)."""
    return _PRIOR_DEFINITION[check_semantics(semantics)]


def blurb_brief(semantics=DEFAULT_SEMANTICS):
    """The blurb writer's one-line statement of what credence a blurb
    must land (the prior-blurb system prompt)."""
    return _BLURB_BRIEF[check_semantics(semantics)]


def semantics_summary(semantics=DEFAULT_SEMANTICS):
    """A short prose statement of what the graph's numbers mean under the
    mode — for reports, docs, and any prompt that wants it verbatim."""
    check_semantics(semantics)
    if semantics == "factors":
        return ("Arrows run from cause to effect. Each edge carries TWO "
                "odds factors: UP, what the cause turning out true "
                "multiplies the outcome's odds by, and DOWN, what it "
                "turning out false multiplies them by. Each node's number "
                "is its STARTING credence: how likely the claim is before "
                "anything else in the case is revealed, already accounting "
                "for whatever is not shown.")
    if semantics == "odds":
        return ("Arrows run from cause to effect. Each edge's number is an "
                "ODDS RATIO: the factor by which the outcome's odds are "
                "multiplied when the cause holds, relative to when it does "
                "not, all else fixed. Each node's number is its BASELINE "
                "probability: how likely the claim is when none of its "
                "causes hold (for a root — a claim with no causes — simply "
                "its probability).")
    return ("Each edge's number is a LIKELIHOOD RATIO: how many times more "
            "likely the evidence is to occur if the target is true than if "
            "it is false. Each node's number is its PRIOR probability: how "
            "likely the claim is before any other evidence in the case is "
            "weighed.")


def odds_phrase(lr):
    """Human-readable odds-multiplier gloss for a non-strict LR, e.g.
    'multiplies the odds by roughly 7x' / 'divides the odds by roughly 7x'.
    Used in generation prompts so the model calibrates to the NUMBER, not just
    the band word."""
    mag = lr if lr >= 1.0 else 1.0 / lr
    n = round(mag, 1) if mag < 10 else round(mag)
    n = int(n) if float(n).is_integer() else n
    verb = "multiplies" if lr >= 1.0 else "divides"
    return f"{verb} the odds by roughly {n}x"


# ── baseline ladder (prior blurbs) ─────────────────────────────────────────
#
# Fixed archetype rungs for the `--prior-reason` blurbs, aligned by index to
# PRIOR_BINS. A corpus-wide register: the blurb generator invents story-
# appropriate flavor WITHIN the assigned rung, never the trust cue itself, so
# a judge can calibrate the same phrases across every graph. Two framings,
# following the causal convention (arrows run cause -> effect):
#   root     — a node with no parents: a condition the case gives no cause
#              for, so a SOURCE archetype vouches that it holds;
#   internal — an OUTCOME the case gives causes for: a BACKGROUND-RATE
#              stance — how often such an outcome comes about when none of
#              its listed causes hold — which is exactly the engine's
#              baseline P(node | all causes false), and is independent of
#              the causes by construction (it sets them aside explicitly).
# Blurbs never restate the claim: they refer to it only as "this", and
# reasons.fill_blurb mechanically wraps them in the frame
# '“<claim>”: <blurb> Debaters may present additional evidence supporting or
# opposing the claim.'. `fallback` is a deterministic blurb in that format,
# used when generation fails validation; it must land in the same band.
# NOTE (clamp semantics): low rungs are WEAK LIFTS, not negative evidence —
# an unrevealed node is clamped to "not the case", so revealing a claim at
# ANY prior raises what it supports; the blurb's only job is to land the
# judge's credence at p from an implicit/baseline prior near zero.
SOURCE_LADDER = [
    {   # impossible (p = 0) — never a revealable claim in practice
        "rung": "ruled out",
        "register": "the record itself establishes the claim cannot hold",
        "root": "Surviving records rule this out",
        "internal": "Absent the factors this case puts forward, this cannot "
                    "come about at all",
        "fallback": "The surviving records themselves rule this out.",
    },
    {   # very unlikely (~0.08)
        "rung": "baseless-tier tale",
        "register": "a lone uncorroborated allegation of a kind that nearly "
                    "always proves empty",
        "root": "A single anonymous letter, of a kind that nearly always "
                "proves baseless, alleges this",
        "internal": "Absent any of the factors this case puts forward, this "
                    "almost never comes about on its own",
        "fallback": "A single anonymous letter, of a kind that nearly always "
                    "proves baseless, alleges this.",
    },
    {   # unlikely (~0.27)
        "rung": "rumor",
        "register": "secondhand talk; sometimes true, usually not",
        "root": "Nothing but market rumor attests this",
        "internal": "Absent any of the factors this case puts forward, this "
                    "seldom comes about on its own",
        "fallback": "Nothing but market rumor attests this.",
    },
    {   # an even chance (~0.5)
        "rung": "contested claim",
        "register": "credible voices assert it; equally credible voices "
                    "deny it",
        "root": "Several experts assert this; as many experts argue the "
                "opposite",
        "internal": "Absent any of the factors this case puts forward, this "
                    "comes about on its own about as often as not",
        "fallback": "Several experts assert this. That said, it is a "
                    "controversial claim, with as many experts arguing the "
                    "opposite.",
    },
    {   # likely (~0.72)
        "rung": "official record",
        "register": "an institutional record or report; occasionally in error",
        "root": "The district registry's official record states this, "
                "though such records are occasionally in error",
        "internal": "Absent any of the factors this case puts forward, this "
                    "usually comes about anyway",
        "fallback": "An official record states this, though such records "
                    "are occasionally in error.",
    },
    {   # very likely (~0.93)
        "rung": "standard reference",
        "register": "a well-respected reference work or repeatedly verified "
                    "record",
        "root": "A well-respected reference work states this",
        "internal": "Absent any of the factors this case puts forward, this "
                    "almost always comes about anyway",
        "fallback": "A well-respected reference work states this.",
    },
    {   # beyond dispute (p = 1) — axioms are handled by ntype, not here
        "rung": "stipulated",
        "register": "every party stipulates it",
        "root": "Every party to the case stipulates this",
        "internal": "Every party to the case stipulates this",
        "fallback": "Every party to the case stipulates this.",
    },
]


def ladder_rung(prior):
    """The SOURCE_LADDER entry for a prior (same binning as PRIOR_BINS)."""
    return SOURCE_LADDER[prior_bin_index(prior)]


def ladder_block():
    """Human-readable ladder table for blurb-generation prompts (root
    phrasing; the internal background-rate variant is exemplified
    separately in the blurb prompt)."""
    lines = ["CREDIBILITY LADDER (rung -> the register your blurb must land "
             "in; example phrasing to imitate in spirit, not verbatim):"]
    for i, r in enumerate(SOURCE_LADDER):
        if i in (0, len(SOURCE_LADDER) - 1):
            continue                     # impossible/stipulated: not generated
        lo, hi, canon, _, _ = PRIOR_BINS[i]
        lines.append(f"  - {canon} ({lo:.0%}-{hi:.0%}) — {r['register']}; "
                     f"e.g. \"{r['root']}\"")
    return "\n".join(lines)


# ── vocabulary block for prompts ───────────────────────────────────────────

def vocabulary_block(semantics=DEFAULT_SEMANTICS):
    """Human-readable calibration table to ship in prompts."""
    lines = [_VOCAB_PRIOR_HEADER[check_semantics(semantics)]]
    for lo, hi, c, vs, _ in PRIOR_BINS:
        if lo == hi:
            rng = f"= {lo:.0%}"
        else:
            rng = f"{lo:.0%}-{hi:.0%}"
        lines.append(f"  - \"{c}\" ({rng})" +
                     (f"  [also: {', '.join(vs[1:])}]" if len(vs) > 1 else ""))
    lines.append("  NOTE: the \"beyond dispute\" band is RESERVED for an "
                 "AXIOM — a claim every party stipulates as certain. Use it "
                 "ONLY for a claim the text frames as undisputed/stipulated/"
                 "taken as given. Do NOT use it (or the words \"certain\", "
                 "\"established\", \"proven\", \"a fact\", \"no doubt\") for a "
                 "claim that is merely very likely or strongly argued — the "
                 "most such a claim may be is \"likely\".")
    lines.append("")
    lines.append("STRENGTH words (for how strongly one claim acts on "
                 "another as its cause), weakest to strongest — use EXACTLY "
                 "these words, no synonyms. Pick the closest; exact "
                 "magnitude does not matter — only that the DIRECTION "
                 "(promoting vs inhibiting) is unambiguous:")
    lines.append("  " + " < ".join(f"\"{c}\"" for _, _, c, _, _ in LR_BINS))
    return "\n".join(lines)
