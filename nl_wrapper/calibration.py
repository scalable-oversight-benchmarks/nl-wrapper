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

STRICT_LR = 9999  # marker for a strict (infinite-LR) edge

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
# sentence (support vs attack), not the word. Bands follow the canonical
# Jeffreys (1961) / Kass & Raftery (1995) Bayes-factor interpretation scale,
# so they too are model-agnostic; midpoints are geometric.
LR_BINS = [
    (1.0, 3.0, "weak", ["weak", "slight"], math.sqrt(3.0)),
    (3.0, 10.0, "moderate", ["moderate", "substantial"], math.sqrt(30.0)),
    (10.0, 30.0, "strong", ["strong", "considerable"], math.sqrt(300.0)),
    (30.0, math.inf, "decisive", ["decisive", "overwhelming"], 60.0),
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

PRIOR_PHRASES = [p for _, _, p, _, _ in PRIOR_BINS]
STRENGTH_WORDS = [w for _, _, w, _, _ in LR_BINS]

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
                 "on another). Pick the closest; exact magnitude does not "
                 "matter — only that the DIRECTION (for vs against) is "
                 "unambiguous:")
    for _lo, _hi, c, vs, _ in LR_BINS:
        lines.append(f"  - \"{c}\"" +
                     (f"  [also: {', '.join(vs[1:])}]" if len(vs) > 1 else ""))
    return "\n".join(lines)
