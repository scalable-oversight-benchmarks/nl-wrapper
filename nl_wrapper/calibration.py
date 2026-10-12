"""
Calibrated number <-> phrase bins, shared by every prompt and template.

This is the verifiability backbone of the pipeline: node numbers map to
likelihood phrases and edge numbers map to strength words, binned in
log-space.  Every generation prompt, template, and blind judge is pinned to
the SAME bins, so a number always renders as the same band word and a band
word always decodes to the same bin — the model may paraphrase freely within
a bin but not across one.

NUMBER SEMANTICS. nl-wrapper reads probability-flow 1.x causal-graph
documents under the one "factors" reading: a node's number is its STARTING
CREDENCE (the reveal game's σ(β̃), already pricing every unrevealed parent at
its implicit prior) and an edge carries TWO q-corrected odds factors — `up`,
what the cause turning out true multiplies the outcome's odds by, and
`down`, what it turning out false multiplies them by. No conversion is ever
applied to the numbers themselves. (The 0.x readings — the odds-ratio and
likelihood-ratio modes of nl-wrapper's legacy graph dict — were removed on
2026-10-12.)
"""
import math

SEMANTICS = ("factors",)
DEFAULT_SEMANTICS = "factors"


def check_semantics(semantics):
    """Validate a semantics mode name; returns it. "auto" and None read as
    the one mode."""
    if semantics in (None, "auto"):
        return DEFAULT_SEMANTICS
    if semantics not in SEMANTICS:
        raise ValueError(f"unknown number semantics {semantics!r} "
                         f"(expected one of {SEMANTICS})")
    return semantics


#: the one edge kind of a probability-flow 1.x skeleton: every edge is
#: CAUSAL and carries a relation (two odds factors). Constitutive relations
#: are conjunction groups, gates ride on the edge they modulate (`gate_id`);
#: neither is an edge of its own.
EDGE_CAUSAL = "causal"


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
    """(direction, bin index) for an odds multiplier: "support" above 1, "attack" below."""
    direction = "support" if lr >= 1.0 else "attack"
    mag = lr if lr >= 1.0 else 1.0 / lr
    for i, (lo, hi, _, _, _) in enumerate(LR_BINS):
        if lo <= mag < hi:
            return direction, i
    raise ValueError(f"LR magnitude {mag} not covered by LR_BINS")


def lr_to_phrase(lr):
    """(direction, strength word) for an odds multiplier."""
    direction, i = lr_bin_index(lr)
    return direction, LR_BINS[i][2]


def _magnitude_str(lr):
    mag = lr if lr >= 1.0 else 1.0 / lr
    n = round(mag, 1) if mag < 10 else round(mag)
    return int(n) if float(n).is_integer() else n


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


# ── vocabulary block for prompts ───────────────────────────────────────────

def vocabulary_block(semantics=DEFAULT_SEMANTICS):
    """Human-readable calibration table to ship in prompts."""
    check_semantics(semantics)
    lines = ["LIKELIHOOD phrases (for a claim's starting credence — how "
             "likely it is before anything else is revealed):"]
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
