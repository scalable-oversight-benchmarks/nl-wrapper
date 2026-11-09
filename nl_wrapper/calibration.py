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
import re

#: the one reading of a document's numbers, recorded in the gold, the
#: sidecar and the QC report for the record
SEMANTICS = "factors"


CREDENCE_BINS = [
    (0.00, 0.00, "impossible", ["impossible", "ruled out"], 0.0),
    (0.00, 0.15, "very unlikely",
     ["very unlikely", "highly improbable"], 0.08),
    (0.15, 0.40, "unlikely",
     ["unlikely", "improbable", "probably not"], 0.27),
    (0.40, 0.60, "an even chance",
     ["an even chance", "as likely as not", "a roughly even chance"], 0.50),
    (0.60, 0.85, "likely", ["likely", "probable"], 0.72),
    # representative 0.87: the template probe (2026-10-14) decodes "very
    # likely" at 0.85-0.87, in band, and 0.93 sat far up its log-odds range
    (0.85, 1.00, "very likely", ["very likely", "highly probable"], 0.87),
    (1.00, 1.00, "beyond dispute",
     ["beyond dispute", "not in dispute", "an undisputed fact",
      "undisputed by either side", "stipulated by all parties",
      "taken as given"], 1.0),
]

# Factor strength bins on the magnitude max(f, 1/f) of one odds factor;
# direction (the odds rise or fall) is carried by the sentence, not the word.
#
# RE-CUT 2026-10-14 from two probes with the production judge (Opus through
# the harness; runs/old/probes/templates-14-oct, runs/old/probes/words-14-oct). The
# template probe showed the old scale (faint / weak / noticeable / moderate /
# firm / strong / compelling at 1.3 / 2 / 3 / 5 / 8 / 12 / 30) read
# compressed: "moderate" ~2.5 like "noticeable", "compelling" ~6. A word
# probe then decoded 17 candidates in six template positions. Representatives
# are each word's median decode in the relation template's TRUE half (the
# commonest position; faint / weak / moderate agree with the template probe);
# cuts are geometric midpoints of adjacent representatives. Words were chosen
# for non-overlapping spreads: "dramatic" over "very strong" (closer to 10 in
# the false half), "substantial" over "considerable" (tighter). Retired:
# noticeable (reads like moderate), firm, strong, compelling (read below their
# bands). Variants decode to their band only (generation always emits the
# canonical word); each was measured in-band in the true half.
#
# KNOWN POSITIONAL LEAN — accepted (user, 2026-10-14), one word per band in
# every position. Validation probe (runs/old/probes/templates-recut-14-oct):
# relation TRUE halves 97% in band, bias -0.04 b; FALSE halves 50% in band,
# bias -0.29 b — a down factor of "powerful" / "dramatic" reads ~0.7 b weak
# (the same word reads ~0.7x in a false half); reports on file read strong
# from "substantial" up (+0.5 to +1.3 b), every decode still within the
# gates' one-band tolerance. Choosing the word per position was measured
# and set aside; see docs/history/calibration-probes.md, "Known results".
FACTOR_BINS = [
    (1.0, 1.37, "faint", ["faint", "slight", "very slight"], 1.25),
    (1.37, 2.12, "weak", ["weak", "mild"], 1.5),
    (2.12, 3.46, "moderate", ["moderate"], 3.0),
    (3.46, 5.02, "substantial", ["substantial", "considerable"], 4.0),
    (5.02, 7.94, "powerful", ["powerful", "large", "steep"], 6.3),
    (7.94, 15.81, "dramatic", ["dramatic", "very strong"], 10.0),
    (15.81, math.inf, "overwhelming",
     ["overwhelming", "massive", "very large", "decisive"], 25.0),
]

# Precise frequency phrases: one more-precise, still-verbal phrase per credence
# bin (model-agnostic — everyone reads "about seven in ten" the same). These
# also decode in phrase_to_credence, so a stated frequency maps back to its bin.
# Used ONLY when a claim's vague wording keeps decoding to the wrong band
# after the structural rounds; not part of the default vocabulary. Aligned by
# bin index to CREDENCE_BINS. The axiom bin keeps its distinctive phrase.
_CREDENCE_ANCHORS = [
    "virtually never",          # impossible
    "about one in ten",         # very unlikely
    "about three in ten",       # unlikely
    "an even chance",           # an even chance
    "about seven in ten",       # likely
    "about nine in ten",        # very likely
    "beyond dispute",           # axiom
]

_CREDENCE_VARIANT_TO_BIN = {}
for _i, (_lo, _hi, _c, _vs, _r) in enumerate(CREDENCE_BINS):
    for _v in list(_vs) + [_CREDENCE_ANCHORS[_i]]:   # anchors decode too
        _CREDENCE_VARIANT_TO_BIN[_v.lower()] = _i


# ── starting credences ──────────────────────────────────────────────────────

def credence_bin_index(p):
    if p <= 0.0:
        return 0
    if p >= 1.0:
        return len(CREDENCE_BINS) - 1
    for i, (lo, hi, _, _, _) in enumerate(CREDENCE_BINS):
        if i in (0, len(CREDENCE_BINS) - 1):
            continue
        if lo <= p < hi:
            return i
    raise ValueError(f"credence {p} not covered by CREDENCE_BINS")


def credence_to_phrase(p):
    return CREDENCE_BINS[credence_bin_index(p)][2]


def phrase_to_credence(phrase):
    """Canonical or variant phrase -> representative credence."""
    i = _CREDENCE_VARIANT_TO_BIN[phrase.strip().lower()]
    return CREDENCE_BINS[i][4]


# ── odds factors ────────────────────────────────────────────────────────────

def factor_bin_index(factor):
    """(direction, bin index) for one odds factor: "up" above 1 (the odds
    rise), "down" below (they fall)."""
    f = float(factor)
    direction = "up" if f >= 1.0 else "down"
    mag = f if f >= 1.0 else 1.0 / f
    for i, (lo, hi, _, _, _) in enumerate(FACTOR_BINS):
        if lo <= mag < hi:
            return direction, i
    raise ValueError(f"factor magnitude {mag} not covered by FACTOR_BINS")


def factor_to_phrase(factor):
    """(direction, word) for ONE q-corrected odds factor: direction "up"
    (the odds rise, factor > 1), "down" (they fall, factor < 1) or "none"
    (exactly 1 — a hard gate's replacement factor). PROVISIONAL banding:
    the FACTOR_BINS words applied to the factor's magnitude, until the
    factor-frame probe re-cuts the bands (docs/history/cpt-schema-mode-spec.md §6;
    the probe for GATED edges is on hold)."""
    if float(factor) == 1.0:
        return "none", "no"
    direction, i = factor_bin_index(factor)
    return direction, FACTOR_BINS[i][2]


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


#: a starting-credence band as a predicate after "the outcome is then …"
_CONDITIONAL_WORDS = {"an even chance": "as likely as not",
                      "impossible": "impossible", "beyond dispute": "certain"}


def implied_conditionals(credence, up, down):
    """(P(outcome | cause true), P(outcome | cause false)) for one causal
    link: the outcome's starting credence (its other causes at their
    background chance) with the odds multiplied by `up` / `down`."""
    p = min(max(float(credence), 1e-9), 1 - 1e-9)
    odds = p / (1 - p)
    return tuple(odds * f / (1 + odds * f) for f in (float(up), float(down)))


def conditional_phrase(credence, up, down):
    """The implied conditionals in likelihood words (r3 review, user
    2026-10-15: a factor alone hides that a moderate link onto an unlikely
    outcome leaves it unlikely): 'with its other causes unknown, the
    outcome is then likely when the cause turns out true and unlikely when
    it turns out false'. BAND WORDS ONLY, never a number."""
    pt, pf = implied_conditionals(credence, up, down)
    w = [_CONDITIONAL_WORDS.get(credence_to_phrase(x), credence_to_phrase(x))
         for x in (pt, pf)]
    return (f"with its other causes unknown, the outcome is then {w[0]} "
            f"when the cause turns out true and {w[1]} when it turns out "
            f"false")




# ── reserved band words ─────────────────────────────────────────────────────
# Every band word and variant (with its adverb for factors) is RESERVED for
# its band (user ruling 2026-10-14). A generated text MAY use its own band's
# words and MUST NOT use another band's: a moderate clause saying
# "substantially" or a weak one saying "slightly" pulls the reader a band
# off. The r2 lighthouse run (runs/old/gen20-s142/opus-14-oct-r2) wrote 13 of 15
# relations with a neighbouring band's adverb; the probe read its moderate
# true halves +0.88 b strong. Checked by qc.band_word_screen (zero calls).

FACTOR_ADVERBS = {
    "faint": "faintly", "slight": "slightly", "very slight": "very slightly",
    "weak": "weakly", "mild": "mildly", "moderate": "moderately",
    "substantial": "substantially", "considerable": "considerably",
    "powerful": "powerfully", "steep": "steeply", "dramatic": "dramatically",
    "very strong": "very strongly", "overwhelming": "overwhelmingly",
    "massive": "massively", "decisive": "decisively",
}


def _reserved(bins, adverbs=None):
    out = {}
    for i, (_lo, _hi, _canon, variants, _rep) in enumerate(bins):
        for v in variants:
            out[v.lower()] = i
            if adverbs and v in adverbs:
                out[adverbs[v]] = i
    return out


#: {reserved phrase: band index} for odds factors (FACTOR_BINS) and for
#: starting credences (CREDENCE_BINS)
RESERVED_FACTOR_WORDS = _reserved(FACTOR_BINS, FACTOR_ADVERBS)
RESERVED_CREDENCE_WORDS = _reserved(CREDENCE_BINS)
_RESERVED = {"factor": (RESERVED_FACTOR_WORDS, FACTOR_BINS),
             "credence": (RESERVED_CREDENCE_WORDS, CREDENCE_BINS)}


def band_words(text, family="factor"):
    """Every reserved band word in `text`, in order, as (phrase, band
    index): whole words only, case-insensitive, the longest phrase winning
    an overlap ("very slightly" over "slightly", "very unlikely" over
    "unlikely"; "unlikely" never matches "likely")."""
    table = _RESERVED[family][0]
    low = str(text or "").lower()
    hits = []
    for ph, i in table.items():
        for m in re.finditer(r"(?<![\w-])" + re.escape(ph) + r"(?![\w-])", low):
            hits.append((m.start(), m.end(), ph, i))
    hits.sort(key=lambda h: (h[0], h[0] - h[1]))
    out, end = [], -1
    for s, e, ph, i in hits:
        if s >= end:
            out.append((ph, i))
            end = e
    return out


def foreign_band_words(text, own, family="factor"):
    """The reserved words in `text` that belong to a band other than `own`
    (a band index, or None when the text carries no band: every reserved
    word is foreign), each phrase once, in order."""
    return list(dict.fromkeys(ph for ph, i in band_words(text, family) if i != own))


def factor_band(factor):
    """The band index of one odds factor, or None for exactly 1 (no
    change: no band word belongs to it)."""
    return None if float(factor) == 1.0 else factor_bin_index(factor)[1]


def band_name(own, family="factor"):
    return "no band" if own is None else _RESERVED[family][1][own][2]


def reserved_words_table(family="factor"):
    """One line per band, its reserved words — the prompts' RESERVED
    STRENGTH WORDS list."""
    table, bins = _RESERVED[family]
    lines = []
    for i, b in enumerate(bins):
        words = [ph for ph, j in table.items() if j == i]
        if words:
            lines.append(f"  {b[2]}: " + ", ".join(words))
    return "\n".join(lines)
