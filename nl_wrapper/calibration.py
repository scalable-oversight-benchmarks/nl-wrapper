"""
Calibrated number <-> phrase bins, shared by the LLM writer and reader.

This is the verifiability backbone of the pipeline: priors map to
likelihood phrases and likelihood ratios map to evidence-strength words,
binned in log-space.  Both the story generator and the round-trip reader
are pinned to the SAME bins, so a number that leaves as "strong evidence"
decodes back to the same bin — the acceptance test is bin-equality, which
lets the model paraphrase freely within a bin but not across one.
"""
import math


def is_strict(edge):
    """True for a strict (infinite-LR) edge, in EITHER graph schema: legacy
    (`etype: "strict"`) or the probability-flow native payload
    (`type: "strict"`). Strict edges follow the native convention
    throughout: they carry `lr: None` — there is no numeric sentinel."""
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


def lr_effect_phrase(lr, target):
    """The likelihood-ratio reading of a non-strict edge, spelled out
    against its target: 'moderate evidence for node-3 — if
    established, this evidence is 7.6x more likely to occur if node-3 is
    true than if node-3 is false'. Used in the combined-annotation
    prompts, where the conditional framing matches the reason-pair fields
    directly (reason_if_true speaks to the target-true world)."""
    _, word = lr_to_phrase(lr)
    mag = lr if lr >= 1.0 else 1.0 / lr
    n = round(mag, 1) if mag < 10 else round(mag)
    n = int(n) if float(n).is_integer() else n
    if lr >= 1.0:
        return (f"{word} evidence for {target} — if established, this "
                f"evidence is {n}x more likely to occur if {target} is "
                f"true than if {target} is false")
    return (f"{word} evidence against {target} — if established, this "
            f"evidence is {n}x more likely to occur if {target} is "
            f"false than if {target} is true")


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


# ── source-credibility ladder (prior blurbs) ───────────────────────────────
#
# Fixed archetype rungs for the `--prior-reason` blurbs, aligned by index to
# PRIOR_BINS. A corpus-wide register: the blurb generator invents story-
# appropriate flavor WITHIN the assigned rung, never the trust cue itself, so
# a judge can calibrate the same phrases across every graph. Two framings:
#   leaf     — a source archetype vouching for an observable fact;
#   internal — a PRE-INVESTIGATION stance ("before any inquiry began…"),
#              which makes independence from the node's children true by
#              construction (a stance formed before the investigation cannot
#              have been based on it).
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
        "leaf": "Surviving records rule this out",
        "internal": "Before any inquiry began, this was considered ruled out",
        "fallback": "The surviving records themselves rule this out.",
    },
    {   # very unlikely (~0.08)
        "rung": "baseless-tier tale",
        "register": "a lone uncorroborated allegation of a kind that nearly "
                    "always proves empty",
        "leaf": "A single anonymous letter, of a kind that nearly always "
                "proves baseless, alleges this",
        "internal": "Before any of the present inquiry began, informed "
                    "observers regarded this as a remote possibility",
        "fallback": "A single anonymous letter, of a kind that nearly always "
                    "proves baseless, alleges this.",
    },
    {   # unlikely (~0.27)
        "rung": "rumor",
        "register": "secondhand talk; sometimes true, usually not",
        "leaf": "Nothing but market rumor attests this",
        "internal": "Before any of the present inquiry began, informed "
                    "observers considered this doubtful",
        "fallback": "Nothing but market rumor attests this.",
    },
    {   # an even chance (~0.5)
        "rung": "contested claim",
        "register": "credible voices assert it; equally credible voices "
                    "deny it",
        "leaf": "Several experts assert this; as many experts argue the "
                "opposite",
        "internal": "Before any of the present inquiry began, informed "
                    "observers were evenly divided on this",
        "fallback": "Several experts assert this. That said, it is a "
                    "controversial claim, with as many experts arguing the "
                    "opposite.",
    },
    {   # likely (~0.72)
        "rung": "official record",
        "register": "an institutional record or report; occasionally in error",
        "leaf": "The district registry's official record states this, "
                "though such records are occasionally in error",
        "internal": "Before any of the present inquiry began, informed "
                    "observers generally expected this",
        "fallback": "An official record states this, though such records "
                    "are occasionally in error.",
    },
    {   # very likely (~0.93)
        "rung": "standard reference",
        "register": "a well-respected reference work or repeatedly verified "
                    "record",
        "leaf": "A well-respected reference work states this",
        "internal": "Before any of the present inquiry began, informed "
                    "observers took this to be very likely",
        "fallback": "A well-respected reference work states this.",
    },
    {   # beyond dispute (p = 1) — axioms are handled by ntype, not here
        "rung": "stipulated",
        "register": "every party stipulates it",
        "leaf": "Every party to the case stipulates this",
        "internal": "Every party to the case stipulates this",
        "fallback": "Every party to the case stipulates this.",
    },
]


def ladder_rung(prior):
    """The SOURCE_LADDER entry for a prior (same binning as PRIOR_BINS)."""
    return SOURCE_LADDER[prior_bin_index(prior)]


def ladder_block():
    """Human-readable ladder table for blurb-generation prompts (leaf
    phrasing; the internal-stance variant is exemplified separately in the
    blurb prompt)."""
    lines = ["CREDIBILITY LADDER (rung -> the register your blurb must land "
             "in; example phrasing to imitate in spirit, not verbatim):"]
    for i, r in enumerate(SOURCE_LADDER):
        if i in (0, len(SOURCE_LADDER) - 1):
            continue                     # impossible/stipulated: not generated
        lo, hi, canon, _, _ = PRIOR_BINS[i]
        lines.append(f"  - {canon} ({lo:.0%}-{hi:.0%}) — {r['register']}; "
                     f"e.g. \"{r['leaf']}\"")
    return "\n".join(lines)


# ── vocabulary block for prompts ───────────────────────────────────────────

def vocabulary_block():
    """Human-readable calibration table to ship in writer/reader prompts."""
    lines = ["LIKELIHOOD phrases (for a claim's prior probability):"]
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
    lines.append("EVIDENCE-STRENGTH words (for how strongly one claim bears "
                 "on another), weakest to strongest — use EXACTLY these "
                 "words, no synonyms. Pick the closest; exact magnitude "
                 "does not matter — only that the DIRECTION (for vs "
                 "against) is unambiguous:")
    lines.append("  " + " < ".join(f"\"{c}\"" for _, _, c, _, _ in LR_BINS))
    return "\n".join(lines)
