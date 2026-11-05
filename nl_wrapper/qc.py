"""Decoration QC — deterministic validators + blind LLM gates.

Primitives only: the pipeline orchestrates the
single-retry repair loop; everything here either checks text
deterministically or asks one blind judge question per item, with all gold
numbers hidden from the judge. Every check returns None on pass or a
JSON-serializable failure dict; batch runners fan out over a thread pool and
return the failure list (plus counts).

Gates are the deliberate seam for the deferred generate -> blind-guess ->
revise iteration: each is exactly the loop's inner measurement.
"""
import math
import re
import textwrap
from collections import Counter

from . import calibration as C
from . import gating, pf_core
from .pf_core import edge_gates as _edge_gates
from .schemas import (
    CouplingVerdict,
    IndependenceVerdict,
    RestatementVerdict,
    StrandScreen,
)
from .util import pmap as _pmap


def _guard(base, fn):
    """Run one gate check. A judge-call failure (malformed structured output,
    API error) must never kill the decoration — the gate is advisory. It is
    recorded as kind='gate_error' (reported, never repaired) instead."""
    try:
        return fn()
    except Exception as e:
        return {**base, "kind": "gate_error",
                "note": f"gate call failed: {str(e)[:200]}"}


# ── deterministic: negation / restatement between linked claims ────────────

_NEGATORS = {"not", "no", "never", "cannot", "nor", "neither", "without"}
_WORD_RE = re.compile(r"[a-z0-9']+")


def _content_tokens(text):
    toks = _WORD_RE.findall(str(text).lower().replace("n't", " not"))
    return [t for t in toks if t not in _NEGATORS], \
        any(t in _NEGATORS for t in toks)


def negation_pairs(graph, glossary, threshold=0.85):
    """Causal edges whose endpoint propositions are near-identical modulo
    negation — the "X is liable" vs "X is not liable" failure, caught with
    zero API calls. Token-set Jaccard on content words (negators stripped)
    >= `threshold` flags the pair: whether it is a bare negation (negator
    presence differs) or a restatement (it doesn't), a cause's text must
    never sit that close to its outcome's. Returns a list of failure dicts."""
    fails = []
    for e in graph["edges"]:
        s, t = e["source"], e["target"]
        if s not in glossary or t not in glossary:
            continue
        st, s_neg = _content_tokens(glossary[s])
        tt, t_neg = _content_tokens(glossary[t])
        if not st or not tt:
            continue
        a, b = set(st), set(tt)
        jac = len(a & b) / len(a | b)
        if jac >= threshold:
            kind = ("negation" if s_neg != t_neg else "restatement")
            fails.append({
                "check": "negation", "source": s, "target": t,
                "source_text": glossary[s], "target_text": glossary[t],
                "overlap": round(jac, 3), "kind": kind,
                "note": f"source proposition is a near-{kind} of its target "
                        f"(content-token overlap {jac:.0%}) — a cause must "
                        f"be a separate claim, not the outcome's "
                        f"{kind}"})
    return fails


# ── deterministic: verdict-shaped propositions (causal denials) ────────────

# "X was not the result of sabotage" rules on a causal question instead of
# reporting an observation — a verdict wearing an evidential costume, and
# the partial/attributed form of the negation failure ("the data show that
# the surge was not caused by manipulation"). The positive contrast form is
# the same ruling stated affirmatively: "was the product of a coordinated
# squeeze RATHER THAN an unplanned disruption" asserts one cause AND rules
# out the alternative class. The constructions themselves are the tell, so
# they are rejected mechanically; reporting verbs alone ("records show that
# water levels remained stable") are NOT flagged — whether an attributed
# finding is secretly a verdict on the linked claim's question is semantic,
# and belongs to the edge gate's restatement question. Also exempt: positive
# causal conclusions WITHOUT the ruled-out alternative ("the dam
# decommissioning caused the 2019 mudslides" is a legitimate inferred
# claim), non-causal "rather than" contrasts ("used oak rather than pine"),
# and present-tense generics ("the assay does not produce false matches" —
# stated method reliability is how fictional grounding works).
_VERDICT_RE = re.compile(
    r"\b(?:was|were|is|are)\s+not\s+(?:the\s+result\s+of|caused\s+by|"
    r"due\s+to|attributable\s+to|responsible\s+for|liable\s+for)\b"
    r"|\bdid\s+not\s+(?:cause|result\s+in|result\s+from|lead\s+to)\b"
    r"|\b(?:was|were|is|are)\s+(?:the\s+(?:product|result|work)\s+of|"
    r"caused\s+by|due\s+to|attributable\s+to)\s+[^.;]{0,80}?"
    r"\brather\s+than\b"
    r"|\b(?:resulted|stemmed|arose)\s+from\s+[^.;]{0,80}?\brather\s+than\b",
    re.IGNORECASE)


#: inference built into a CLAIM (r3 review: n17's "the worked crab shell
#: that marks rocks where drowned men have lodged" announces its bearing):
#: a proposition states a fact, never what that fact is a sign of
_CLAIM_INFERENCE_RE = re.compile(
    r"\b(?:(?:that|which|and)\s+(?:marks|signals|betrays|reveals|indicates|"
    r"suggests|proves|shows|points\s+to)|(?:a|the|an?\s+\w+)\s+(?:sure\s+|"
    r"telltale\s+|clear\s+)?(?:sign|mark|signal|token|proof|evidence)\s+"
    r"(?:of|that)|signs?\s+that|tell-?tale|indicat(?:es|ing|ed)\s+that|"
    r"suggest(?:s|ing)\s+that|proves?\s+that|shows?\s+that|"
    r"evidence\s+(?:of|that))\b",
    re.IGNORECASE)


def claim_inference(glossary, skip=()):
    """Propositions with an inference built in — what the stated fact is a
    sign of, marks, proves or points to — instead of the fact alone. Zero
    API calls; `skip` lists exempt ids (the hypothesis is fixed input)."""
    fails = []
    for nid, prop in glossary.items():
        if nid in skip:
            continue
        m = _CLAIM_INFERENCE_RE.search(str(prop))
        if m:
            phrase = " ".join(m.group(0).split())
            fails.append({"check": "claim_inference", "node": nid,
                          "text": str(prop), "phrase": phrase,
                          "note": f"the claim builds in an inference "
                                  f"({phrase!r}) — what its fact is a sign "
                                  f"of — instead of stating the fact alone"})
    return fails


def verdict_shaped(glossary, skip=()):
    """Propositions built on a causal-denial construction — a ruling on an
    outcome's question rather than a statement of a condition, act, or
    event of the world. Zero API calls. Returns failure dicts; `skip` lists
    exempt node ids (the hypothesis is fixed input).

    Direction-neutral: in a causal graph every node is a condition, act, or
    event, whether it sits upstream of the hypothesis (a cause) or
    downstream (an effect); what one node does to another is the EDGE's
    relation. A node that rules on a causal question ("the collapse was
    not caused by scouring") settles an edge's question in its own text,
    so it is rejected on either side of the hypothesis."""
    fails = []
    for nid, prop in glossary.items():
        if nid in skip:
            continue
        text = str(prop)
        m = _VERDICT_RE.search(text)
        if m:
            phrase = " ".join(m.group(0).split())
            fails.append({
                "check": "verdict", "node": nid, "text": text,
                "phrase": phrase,
                "note": f"proposition rules on a causal question "
                        f"({phrase!r}) — a verdict, not a condition, act, "
                        f"or event; state the thing itself and leave what "
                        f"it does to (or follows from) the linked claims to "
                        f"the edges' relations"})
    return fails


# ── deterministic: dangling references — every claim must stand alone ──────

# A demonstrative determiner opening a noun phrase ("these disruptive
# deliveries", "the aforementioned audit") points at content that lives in
# some OTHER node — unintelligible to a reader shown this claim alone, which
# is exactly how reveal semantics show it. Comparative PRONOUN uses ("larger
# than those in the Crown pamphlets", "match those listed in the manifest")
# are legitimate and exempt: there the next word is a preposition or a
# participle-plus-preposition, and the antecedent sits earlier in the same
# sentence.
_ANAPHOR_RE = re.compile(
    r"\b(?:these|those|this|the\s+(?:aforementioned|foregoing|said))\b"
    r"((?:\s+[A-Za-z'’-]+){1,3})", re.IGNORECASE)
# "that" before a time word ("for that quarter", "during that same
# winter"): a period fixed only by some other claim. Only after a
# preposition — "records show that winter storms …" is a conjunction
_THAT_TIME_RE = re.compile(
    r"\b(?:for|in|during|through|throughout|on|at|by|until|till|over|of|from|"
    r"since|before|after|across|within|into)\s+that"
    r"(\s+(?:same\s+|very\s+)?(?:quarter|year|month|week|fortnight|day|night|"
    r"morning|afternoon|evening|hour|period|season|spring|summer|autumn|"
    r"winter|term|shift|voyage|date|time|decade)s?)\b", re.IGNORECASE)
#: words that state a period: any of them said earlier anchors a time
#: reference ("…her last passage… that voyage", "…the season… those months")
_PERIOD_WORDS = {"quarter", "year", "month", "week", "fortnight", "day", "night",
                 "morning", "afternoon", "evening", "hour", "period", "season",
                 "spring", "summer", "autumn", "winter", "term", "shift", "voyage",
                 "passage", "date", "time", "decade"}
_PRONOUN_NEXT = {
    "of", "in", "from", "with", "on", "at", "by", "for", "to", "who",
    "whose", "which", "that", "whom", "the", "a", "an", "is", "are", "was",
    "were", "would", "could", "can", "may", "might", "will", "and", "or"}
_PREPS = {"of", "in", "from", "with", "on", "at", "by", "for", "to",
          "under", "over", "against", "between", "during", "as"}
_VAGUE_MODIFIERS = {"same", "specific", "particular", "very", "exact"}


def _stem(w):
    w = w.lower().strip("'’-.,;:")
    if w.endswith(("'s", "’s")):
        w = w[:-2]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def dangling_refs(glossary, skip=()):
    """Propositions that do not stand alone: a demonstrative noun phrase
    whose referent is stated in some other node, or "that" before a time
    word ("for that quarter"). Zero API calls. An in-proposition antecedent
    (a content word of the phrase already appears earlier in the sentence —
    "…filed forty complaints…, and these complaints…", "…in the autumn
    quarter… for that quarter") anchors the reference and passes. Returns
    failure dicts; `skip` lists node ids exempt from the check (the
    hypothesis is fixed input and cannot be re-annotated)."""
    fails = []
    for nid, prop in glossary.items():
        if nid in skip:
            continue
        text = str(prop)
        for phrase in _dangling_phrases(text):
            fails.append({
                "check": "dangling", "node": nid, "text": text,
                "phrase": phrase,
                "note": f"proposition contains {phrase!r} — a reference a "
                        f"reader cannot resolve from this claim alone; every "
                        f"claim must stand alone (claims are revealed in "
                        f"isolation)"})
    return fails


def dangling_observations(observations, glossary):
    """Reports that do not stand with their claim: an observation whose
    demonstrative ("those entries", "for that quarter") is anchored
    neither earlier in the observation nor anywhere in its OWN claim — a
    report is read beside its claim and nothing else. Zero API calls.
    `observations` and `glossary` are keyed by the claim's id."""
    fails = []
    for nid, obs in observations.items():
        text = str(obs or "")
        for phrase in _dangling_phrases(text, anchor=str(glossary.get(nid, ""))):
            fails.append({
                "check": "dangling_observation", "node": nid, "text": text,
                "phrase": phrase,
                "note": f"the observation contains {phrase!r} — a reference "
                        f"neither it nor its claim resolves; a report is read "
                        f"beside its own claim only"})
    return fails


def _dangling_phrases(text, anchor=""):
    """The unresolved demonstrative phrases of `text`, in order. A content
    word of the phrase said earlier in `text`, or anywhere in `anchor`,
    anchors it."""
    out = []
    found = sorted([(m, False) for m in _ANAPHOR_RE.finditer(text)]
                   + [(m, True) for m in _THAT_TIME_RE.finditer(text)],
                   key=lambda x: x[0].start())
    for m, timed in found:
        words = [w.strip(".,;:") for w in m.group(1).split()]
        first = words[0].lower()
        if not timed:
            if first in _PRONOUN_NEXT:
                continue                    # pronoun use: "than those in …"
            if (len(words) > 1 and words[1].lower() in _PREPS
                    and not first.endswith("s")):
                continue        # pronoun + postmodifier: "those listed in …",
                                # "those visible in …", "those typical of …"
            if first.endswith("ing"):
                continue                    # "those using alternative sources"
            if (first in ("type", "kind", "sort", "class", "nature")
                    and text[:m.start()].rstrip().lower().endswith(" of")):
                continue                    # reflexive: "canopies of this type"
        before = {_stem(w) for w in
                  _WORD_RE.findall((anchor + " " + text[:m.start()]).lower())}
        # a time word anchors at any length ("on the day … that day")
        if any(_stem(w) in before for w in words
               if (len(w) > 3 or timed) and w.lower() not in _VAGUE_MODIFIERS):
            continue                        # anchored
        if ((timed or _stem(first) in _PERIOD_WORDS)
                and before & _PERIOD_WORDS):
            continue                        # a period is stated: it refers there
        out.append(" ".join(m.group(0).split()))
    return out


# ── deterministic: inference language in relation clauses ─────────────────

# A relation describes PRODUCTION — how the cause brings the outcome about
# or holds it off. These phrasings argue FROM the cause TO the outcome
# instead (an inference, or the cause read as evidence of the outcome).
# Deliberately conservative: only constructions that are evidential in
# (nearly) every use. Left to the edge gate's `production` question:
# "thus"/"hence"/"therefore" (also causal connectives), bare "must"
# (as often a mechanism's necessity — "crews must buy footholds" — as an
# inference — "material must orbit across our sightline"), "infer" /
# "conclude" (usually an ACTOR inferring, part of a mechanism), "reveals" /
# "confirms" / "signals" / "reflects" (literal senses in instrument and
# optics worlds), "explains", "a poorer culprit"-style abductive talk.
INFERENCE_PHRASES = (
    ("suggests", r"suggest(?:s|ed|ing)?"),
    ("implies", r"impl(?:y|ies|ied|ying)"),
    ("indicates", r"indicat(?:e|es|ed|ing)"),
    ("is evidence", r"(?:is|are|was|were|be|been|as)\s+(?:\w+\s+)?evidence"
                    r"|evidence\s+(?:that|for)"),
    ("points to", r"point(?:s|ed|ing)?\s+to"),
    ("means that", r"(?:means?|meant)\s+that"),
    ("it follows", r"it\s+follows|follows\s+that"),
    ("must be / must have", r"must\s+(?:first\s+)?(?:be|have|mean)"),
    ("rules out", r"rul(?:e|es|ed|ing)\s+out"),
    ("a sign of", r"(?:a|the|one)\s+(?:\w+\s+)?sign\s+(?:of|that)"),
    ("consistent with", r"consistent\s+with"),
    ("shows that", r"(?:shows|showed|proves|proved|proven)\s+that"),
    ("hints at", r"hint(?:s|ed|ing)?\s+(?:at|that)"),
    ("tells us", r"tells?\s+us"),
)
_INFERENCE_RE = re.compile(
    r"\b(?:" + "|".join(f"(?P<p{i}>{rx})"
                        for i, (_, rx) in enumerate(INFERENCE_PHRASES))
    + r")\b", re.IGNORECASE)


def inference_phrases(text):
    """[(label, matched phrase)] of every inference construction in
    `text`, in order."""
    out = []
    for m in _INFERENCE_RE.finditer(str(text)):
        i = int(next(k for k, v in m.groupdict().items() if v)[1:])
        out.append((INFERENCE_PHRASES[i][0], " ".join(m.group(0).split())))
    return out


def inference_language(relations):
    """Relation texts ({(source, target): text}) whose clauses argue from
    the cause to the outcome — "suggests", "implies", "must be", "rules
    out", … (INFERENCE_PHRASES) — instead of describing how the cause
    brings the outcome about. Zero API calls. Returns one failure dict
    per flagged relation, quoting every matched phrase."""
    fails = []
    for (s, t), text in sorted(relations.items()):
        hits = inference_phrases(text)
        if not hits:
            continue
        phrases = list(dict.fromkeys(p for _, p in hits))
        fails.append({
            "check": "inference_language", "kind": "inference_language",
            "source": s, "target": t, "text": text, "phrases": phrases,
            "note": "relation argues from the cause to the outcome ("
                    + ", ".join(repr(p) for p in phrases)
                    + ") instead of describing how the cause brings the "
                      "outcome about or holds it off"})
    return fails


# ── deterministic: reserved band words ─────────────────────────────────────

def _band_clauses(text, up, down):
    """A relation's two clauses with their factors: the text after "Should
    it not," is the false clause; a text without that frame is checked
    whole against both factors' bands."""
    head, sep, tail = str(text or "").partition("Should it not,")
    if not sep:
        return [("relation", text, {C.factor_band(up), C.factor_band(down)})]
    return [("if_true", head, {C.factor_band(up)}),
            ("if_false", tail, {C.factor_band(down)})]


def _band_fail(item, clauses, family="factor", **ids):
    """One failure for an item whose clauses use another band's reserved
    words, or None. `clauses`: [(name, text, allowed band indices)]."""
    found = []
    for name, text, own in clauses:
        words = list(dict.fromkeys(ph for ph, i in C.band_words(text, family)
                                   if i not in own))
        if words:
            found.append({"clause": name, "words": words,
                          "band": " / ".join(sorted({C.band_name(o, family)
                                                     for o in own}))})
    if not found:
        return None
    return {"check": "band_words", "kind": "band_words", "item": item, **ids,
            "clauses": found,
            "note": "; ".join(f"{c['clause']} ({c['band']}) uses "
                              + ", ".join(repr(w) for w in c["words"])
                              for c in found)
                    + " — reserved words of another band"}


#: necessity wording: words that claim near-certainty (r3 review: "requires",
#: "leave only disappearance", "no ground exists" under weak / moderate
#: words). Screened in faint, weak and moderate clauses only.
_NECESSITY_RE = re.compile(
    r"\b(?:requires?|required|requiring|necessarily|must|cannot|can\s*not|"
    r"can't|impossible|inevitabl[ey]|certain(?:ly)?|always|never|"
    r"no\s+(?:ground|way|chance|possibility)|nothing\s+but|"
    r"nothing\s+(?:to|left\s+to)\s+(?:gain|lose|win|fear)|"
    r"no\s+(?:reason|call|cause|need|motive)\s+(?:to|for)|"
    r"(?:the|its|his|her|their)\s+only|leaves?\s+only|left\s+only|"
    r"only\s+(?:way|route|means|course|relief|explanation|path))\b",
    re.IGNORECASE)

#: the highest band (index) whose clauses are screened: moderate
NECESSITY_MAX_BAND = 2
#: True (user, 2026-10-15): findings are blocking, routed to a rewrite like
#: the band-word screen; False turns them into warnings only
NECESSITY_BLOCKING = True


def necessity_phrases(text):
    """The necessity phrases in one text, lower-cased, de-duplicated."""
    return list(dict.fromkeys(" ".join(m.group(0).lower().split())
                              for m in _NECESSITY_RE.finditer(str(text or ""))))


def necessity_screen(graph, relations=None, gate_texts=None, evidence_texts=None):
    """Clauses that claim near-certainty under a faint, weak or moderate
    factor: each relation / gate clause against its own factor, each
    evidence effect sentence against its report's factor. One finding per
    item (the shape of `band_word_screen`'s, kind "necessity_words").
    Zero API calls."""
    def hits(clauses):
        found = []
        for name, text, bands in clauses:
            if any(b is not None and b <= NECESSITY_MAX_BAND for b in bands):
                words = necessity_phrases(text)
                if words:
                    found.append({"clause": name, "words": words,
                                  "band": " / ".join(sorted({C.band_name(b) for b in bands}))})
        return found

    def fail(item, found, **ids):
        return {"check": "necessity_words", "kind": "necessity_words",
                "item": item, **ids, "clauses": found,
                "note": "; ".join(f"{c['clause']} ({c['band']}) says "
                                  + ", ".join(repr(w) for w in c["words"])
                                  for c in found)
                        + " — near-certainty wording under a weak link"}
    out = []
    E = {(e["source"], e["target"]): e for e in graph["edges"]}
    for (s, t), text in sorted((relations or {}).items()):
        e = E.get((s, t))
        if e is not None and (found := hits(_band_clauses(text, e["up"], e["down"]))):
            out.append(fail("relation", found, source=s, target=t))
    G = {(g["node"], g["source"], g["target"]): g for g in graph.get("gates") or []}
    for key, gt in sorted((gate_texts or {}).items()):
        g = G.get(key)
        if g is None or not gt:
            continue
        found = hits([("if_true", gt.get("if_true", ""), {C.factor_band(g["up"])}),
                      ("if_false", gt.get("if_false", ""), {C.factor_band(g["down"])})])
        if found:
            out.append(fail("gate_text", found, gate=key[0], source=key[1], target=key[2]))
    ev = graph.get("evidence") or {}
    for nid, et in sorted((evidence_texts or {}).items()):
        x = ev.get(nid) or {}
        factor = x.get("factor") or (x["p_if"] / x["p_if_not"]
                                     if x.get("p_if_not") and x.get("p_if") is not None
                                     else None)
        if factor and (found := hits([("effect", et.get("effect", ""),
                                       {C.factor_band(factor)})])):
            out.append(fail("evidence", found, node=nid))
    return out


def band_word_screen(graph, glossary, relations=None, gate_texts=None,
                     evidence_texts=None, blurbs=None):
    """Generated texts that use a RESERVED band word of another band
    (calibration.RESERVED_FACTOR_WORDS / RESERVED_CREDENCE_WORDS): a text
    may use its own band's words or none, never another band's. Each
    relation clause and gate-text clause is held to its own factor's band,
    an evidence effect sentence to its report's band (LR+), a blurb (frame
    stripped) to its claim's starting-credence band. Propositions,
    observations and constituent texts state facts, not strengths, and are
    not screened. Zero API calls. One failure per item."""
    from .reasons import strip_blurb_frame
    fails = []
    E = {(e["source"], e["target"]): e for e in graph["edges"]}
    for (s, t), text in sorted((relations or {}).items()):
        e = E.get((s, t))
        if e is not None:
            f = _band_fail("relation", _band_clauses(text, e["up"], e["down"]),
                           source=s, target=t)
            if f:
                fails.append(f)
    G = {(g["node"], g["source"], g["target"]): g for g in graph.get("gates") or []}
    for key, gt in sorted((gate_texts or {}).items()):
        g = G.get(key)
        if g is None or not gt:
            continue
        f = _band_fail("gate_text", [("if_true", gt.get("if_true", ""), {C.factor_band(g["up"])}),
                                     ("if_false", gt.get("if_false", ""),
                                      {C.factor_band(g["down"])})],
                       gate=key[0], source=key[1], target=key[2])
        if f:
            fails.append(f)
    ev = graph.get("evidence") or {}
    for nid, et in sorted((evidence_texts or {}).items()):
        x = ev.get(nid) or {}
        # the factor the effect sentence lands: the report's factor under
        # the observation policy, else its LR+
        factor = x.get("factor") or (x["p_if"] / x["p_if_not"]
                                     if x.get("p_if_not") and x.get("p_if") is not None
                                     else None)
        if not factor:
            continue
        own = {C.factor_band(factor)}
        f = _band_fail("evidence", [("effect", et.get("effect", ""), own),
                                    ("effect_if_absent", et.get("effect_if_absent", ""), own)],
                       node=nid)
        if f:
            fails.append(f)
    cred = {n["id"]: n.get("credence") for n in graph["nodes"]}
    for nid, b in sorted((blurbs or {}).items()):
        if not b or cred.get(nid) is None or nid not in glossary:
            continue
        f = _band_fail("blurb", [("blurb", strip_blurb_frame(b, glossary[nid]),
                                  {C.credence_bin_index(cred[nid])})],
                       family="credence", node=nid)
        if f:
            fails.append(f)
    return fails


# ── blind gate: the two odds factors (factors semantics, pf 1.x) ───────────

# ── the judgment rule every check follows (user, 2026-10-16) ─────────────
# One judgment; if it flags, a second; if both flag, the finding is
# CONFIRMED (2 calls); if they split, a third decides. A pass costs one
# call, and no single judgment ever repairs anything: an unconfirmed
# finding is reported as advisory.

def _hint_line(note):
    """A register conflict handed to a judge as a hint, never a verdict."""
    return (f"NOTE: a reading of the whole case set these two at odds — {note}. "
            f"Judge it yourself: it may be a misreading.")


def majority(judge, flags):
    """`judge(i)` -> one verdict; `flags(verdict)` -> the findings it raises
    (hashable keys: a kind, a part id, a pair). Only the FIRST judgment's
    findings are in play: each is confirmed when the second judgment raises
    it too; one the second does not raise goes to a third judgment, which
    decides. Returns (confirmed, unconfirmed, verdicts): two sets of
    findings and every verdict taken, in order."""
    v1 = judge(0)
    f1 = set(flags(v1))
    if not f1:
        return set(), set(), [v1]
    v2 = judge(1)
    verdicts = [v1, v2]
    confirmed = f1 & set(flags(v2))
    split = f1 - confirmed
    if split:
        v3 = judge(2)
        verdicts.append(v3)
        confirmed |= split & set(flags(v3))
    return confirmed, f1 - confirmed, verdicts


def _tally(confirmed, verdicts, flagged):
    """"k of n" for a report note: how many judgments raised the finding."""
    k = sum(1 for v in verdicts if flagged(v))
    return f"{k} of {len(verdicts)} judgments"


FACTOR_GATE_SYSTEM = """\
You will be given two claims, X and Y, describing a fictional world, and
the case file's account of how X acts on Y. Arrows run from CAUSE to
EFFECT: X is put forward as a causal factor acting on the outcome Y.
Assume this world operates under the same physical, causal, and
statistical regularities as the real world; ignore narrative conventions.

The account has two clauses: "Should the cause hold, …" says what X
turning out TRUE does to the odds of Y; "Should it not, …" says what X
turning out FALSE does to them. Estimate the TWO odds multipliers the
account conveys:
- UP: the factor the odds of Y are multiplied by when X turns out TRUE.
- DOWN: the factor the odds of Y are multiplied by when X turns out FALSE.
A multiplier above 1 means the odds rise, below 1 that they fall; 1 means
no change. For a cause that promotes Y, UP is above 1 and DOWN below 1;
for one that inhibits Y the reverse. Read each clause for ITS OWN size —
the two need not be mirror images.

Also answer: does the account engage X AS STATED — the whole claim,
with any agent, act, or attribution it asserts — or quietly answer a
weaker or different claim (addresses_cause false)? And: do the clauses
describe PRODUCTION — X bringing Y about or holding it off through some
process in the world — or do they argue from X to Y instead: an
INFERENCE ("X suggests / implies / means Y", "Y must then be …") or X
treated as EVIDENCE or a sign of Y (production false)?

You always have incomplete context; commit to your single best positive
numbers anyway. Fill EVERY field of the structured output: reasoning
(brief), up (a positive number), down (a positive number),
addresses_cause (true or false), production (true or false)."""

EDGE_RELIANCE_RULES = """

ONE MORE QUESTION (screening off). THE CASE'S CLAIMS, after these
instructions, are every claim of the case file. Take X as settled — known
true, or known false. Does the account then make how Y moves depend on any
OTHER claim of the case? The case adds up each cause's effect on its own:
with X settled, no other claim's truth may change what the account says
X's truth does to Y. An account fails when its process runs through a
thing, event, quantity or arrangement another claim asserts (another
claim's sluice, its loan, its witness), when X is only the opportunity or
the means and the process needs an act another claim states (someone
opening, sending, paying), or when it only works if another claim holds —
whichever claim that is: a cause of X, another cause of Y, the question
in dispute, or any other. X's and Y's own content and the case's shared
setting (the same ship, port, people or period) never count. Give that
claim's id exactly as listed in relies_on, and the account's words that
take it in in relied_words; leave both empty when, with X settled,
nothing else matters. This question does not change UP or DOWN: estimate
those from the account as written. Fill relies_on and relied_words too."""


def edge_case_system(glossary):
    """The edge gate's system prompt: the factor instructions, the reliance
    question, then THE CASE'S CLAIMS — every claim, the same for every
    edge of one pass, so the list sits in the cached prefix."""
    from .describe import quote
    lines = [FACTOR_GATE_SYSTEM + EDGE_RELIANCE_RULES, "", "THE CASE'S CLAIMS", ""]
    lines += [f"  - {nid}: {quote(p)}" for nid, p in glossary.items()]
    return "\n".join(lines)


#: tolerance for a recovered factor: ±1 bin of the (PROVISIONAL) factor
#: banding (see calibration), for every factor gate — the edge gate's
#: entries, its implied-odds-ratio backup and magnitude confirm, the
#: gate-text gate, and the evidence gate on a report on file. Two bands let
#: a "noticeable" report whose text read "firm" pass (ruling 2026-10-13).
FACTOR_BIN_TOL = 1


def _factor_verdict(guess, gold):
    """(kind, note) for one recovered factor against gold, or (None, None)."""
    if guess <= 0:
        return "magnitude", "judge returned a non-positive factor"
    g_dir, g_word = C.factor_to_phrase(gold)
    j_dir, j_word = C.factor_to_phrase(guess)
    if g_dir == "none":
        # a hard gate's factor: the judge must read "unchanged" — accept
        # anything within the faint band of 1
        faint_top = C.FACTOR_BINS[0][1]
        return (None, None) if abs(math.log(guess)) <= math.log(faint_top) else (
            "magnitude", f"judge read a {j_dir}ward move of {guess:g}x where "
                         f"the odds are unchanged")
    if j_dir != g_dir:
        return ("direction", f"judge read the odds moving {j_dir} ({guess:g}x), "
                             f"gold moves them {g_dir}")
    gi = C.factor_bin_index(max(gold, 1 / gold))[1]
    ji = C.factor_bin_index(max(guess, 1 / guess))[1]
    if abs(gi - ji) > FACTOR_BIN_TOL:
        return ("magnitude", f"judge landed {abs(gi - ji)} bands from gold "
                             f"({j_word} vs {g_word})")
    return None, None


def check_factors(client, edge, src_prop, tgt_prop, reason_text, up, down,
                  *, label="edge_gate", context=None, judge_production=True,
                  case_claims=None, own_gates=()):
    """Blind-judge one two-clause relation: does (propositions + relation
    text, no numbers) recover BOTH q-corrected odds factors — the UP factor
    from the "Should the cause hold" clause and the DOWN factor from the
    "Should it not" clause — within the band tolerance, with the right
    directions? Entries first; the implied odds ratio up/down within the
    tolerance of the gold ratio is the BACKUP when one entry misses but
    the directions agree. A weakened cause (MISMATCH), an INFERENCE (the
    clauses argue from the cause instead of describing production), a wrong
    DIRECTION and a MAGNITUDE miss are all decided by `majority` (a
    restatement is the restatement gate's question) — unconfirmed, the
    flag is advisory (no repair). `judge_production=False` ignores the
    production verdict (a switched-off gate's text describes no
    production). `context` (gate text) prefixes the judge's user message.
    `case_claims` ({id: proposition}, the edge gate) adds the screening-off
    question: with the cause settled true or false, does the account make
    the outcome's movement depend on ANY other claim (the cause's own
    causes included — given the cause, the model adds each cause's effect
    on its own)? The prompt is the same for every edge of a pass, so it
    caches. A reliance flag is decided by `majority` on its own (per claim
    named) and rides on the failure as `relies_on`; alone, its kind is
    "relies_on". The link's `own_gates` are never "another claim": a gate
    is about the link's mechanism by design, and the relation text
    describes the link with the gate off. Returns None on pass, else a
    failure dict whose `kind` routes the repair."""
    user = (f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"\n'
            f'Account on file: "{reason_text}"')
    if context:
        user = context + "\n" + user
    from .schemas import FactorEstimate

    system = (edge_case_system(case_claims) if case_claims
              else FACTOR_GATE_SYSTEM)
    others = (set(case_claims or ()) - {edge["source"], edge["target"]}
              - set(own_gates or ()))

    def ask():
        return client.structured(kind="qc_factors", schema=FactorEstimate,
                                 system=system, user=user)

    def relied(est):
        r = str(getattr(est, "relies_on", "") or "").strip()
        return r if r in others else ""

    def verdict(u, d):
        ku, nu = _factor_verdict(u, up)
        kd, nd = _factor_verdict(d, down)
        if ku == "direction" or kd == "direction":
            return "direction", "; ".join(x for x in (nu, nd) if x)
        if ku is None and kd is None:
            return None, None
        # BACKUP: the implied odds ratio within tolerance of the gold ratio
        if u > 0 and d > 0 and up != down:
            gold_or, got_or = up / down, u / d
            if ((gold_or > 1) == (got_or > 1)
                    and abs(C.factor_bin_index(max(gold_or, 1 / gold_or))[1]
                            - C.factor_bin_index(max(got_or, 1 / got_or))[1])
                    <= FACTOR_BIN_TOL):
                return None, None
        return "magnitude", "; ".join(x for x in (nu, nd) if x)

    def classify(est):
        """(kind, note) of one judgment's first failure, or (None, None)."""
        if not est.addresses_cause:
            return "mismatch", (
                "the relation text answers a weaker or altered version of "
                "the cause claim, not the claim as stated — the clauses must "
                "engage the WHOLE proposition")
        if judge_production and not est.production:
            return "inference", (
                "judge read the clauses as an INFERENCE from the cause to "
                "the outcome (or the cause as evidence of it), not as the "
                "cause producing or holding off the outcome")
        return verdict(float(est.up), float(est.down))

    def flags(est):
        out = {"fail"} if classify(est)[0] else set()
        if relied(est):
            out.add(("relies", relied(est)))
        return out

    confirmed, _u, ests = majority(lambda _i: ask(), flags)
    est = ests[0]
    first = flags(est)
    if not first:
        return None
    kind1, note1 = classify(est)
    rel_ok = sorted(k[1] for k in confirmed if isinstance(k, tuple))
    if relied(est):
        words = str(getattr(est, "relied_words", "") or "").strip()
        rel_note = (f"the account's mechanism relies on what claim "
                    f"{relied(est)} states" + (f" ({words!r})" if words else ""))
        if kind1 is None:
            kind1, note1 = "relies_on", rel_note
    base = {"check": label, "source": edge["source"], "target": edge["target"],
            "source_text": src_prop, "target_text": tgt_prop,
            "reason_text": reason_text, "gold_up": round(up, 4),
            "gold_down": round(down, 4),
            "guessed_up": round(float(est.up), 4),
            "guessed_down": round(float(est.down), 4),
            "judgments": [[round(float(e.up), 4), round(float(e.down), 4)]
                          for e in ests]}
    if len(ests) > 1:
        base["confirm_up"] = round(float(ests[1].up), 4)
        base["confirm_down"] = round(float(ests[1].down), 4)
    if rel_ok:
        base["relies_on"] = rel_ok
        base["relied_words"] = next(
            (str(e.relied_words).strip() for e in ests
             if relied(e) in rel_ok and str(e.relied_words or "").strip()), "")
    tally = _tally(confirmed, ests, lambda e: flags(e))
    if not confirmed:
        return {**base, "kind": kind1, "advisory": True, "note":
                f"{kind1} flag NOT confirmed ({note1}; flagged by {tally}) — "
                f"advisory only"}
    if "fail" not in confirmed:          # only the reliance is confirmed
        return {**base, "kind": "relies_on", "confirmed": True,
                "note": f"the account's mechanism relies on what claim(s) "
                        f"{', '.join(rel_ok)} state; CONFIRMED ({tally})"}
    # the most severe failure any flagging judgment found
    kind, note = max((classify(e) for e in ests if classify(e)[0]),
                     key=lambda kn: _SEVERITY[kn[0]])
    return {**base, "kind": kind, "confirmed": True,
            "note": f"{note}; CONFIRMED ({tally})"}


#: the factor judge's failure kinds, most severe last: a confirming
#: judgment that finds a MORE severe failure than the first reports it
_SEVERITY = {"magnitude": 0, "direction": 1, "inference": 2, "mismatch": 3}


def run_edge_gate(client, graph, glossary, relations, workers,
                  only=None, prime=True):
    """Gate every causal edge that has reason text (optionally only the
    (source, target) keys in `only`): the judge recovers the two odds
    factors (`check_factors`) and says whether, with the cause settled, the
    account still depends on another claim — every claim of the case rides
    in the shared system prompt. Returns (checked keys, failures)."""
    jobs = {}
    for e in graph["edges"]:
        key = (e["source"], e["target"])
        if key not in relations:
            continue
        if only is not None and key not in only:
            continue
        jobs[key] = (lambda e=e, k=key: _guard(
            {"check": "edge_gate", "source": e["source"],
             "target": e["target"]},
            lambda: check_factors(client, e, glossary[e["source"]],
                                  glossary[e["target"]], relations[k],
                                  e["up"], e["down"], case_claims=glossary,
                                  own_gates=_edge_gates(e))))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


def run_gate_text_gate(client, graph, glossary, gate_texts, workers,
                       only=None, prime=True):
    """Gate every gate text ({(gate, source, target): {"text", ...}}): the
    judge, told the gate holds, must recover the GATED factor pair from
    the two clauses. Returns (checked keys, failures)."""
    gates = {(g["node"], g["source"], g["target"]): g
             for g in graph.get("gates") or []}
    jobs = {}
    for key, gt in gate_texts.items():
        g = gates.get(key)
        if g is None or (only is not None and key not in only):
            continue
        if not all(k in glossary for k in key):
            continue
        ctx = (f'Established gate: "{glossary[key[0]]}" — the account '
               f'below describes the link WHILE this gate holds. It reads '
               f'"While “<the gate>” holds, should X hold, …" for X turning out '
               f'TRUE and "Should it not, …" for X turning out FALSE.')
        edge = {"source": g["source"], "target": g["target"]}
        ungated = next((e for e in graph.get("edges") or []
                        if e["source"] == g["source"] and e["target"] == g["target"]),
                       None)
        normal = (C.factor_phrase(ungated["up"], ungated["down"], "the outcome")
                  if ungated is not None and ungated.get("up") is not None
                  else "acts on the outcome")

        def job(key=key, g=g, gt=gt, edge=edge, ctx=ctx, normal=normal):
            out = [_with_gate(check_factors(
                client, edge, glossary[key[1]], glossary[key[2]], gt["text"],
                g["up"], g["down"], label="gate_text_gate", context=ctx,
                # a switched-off link: the text says the cause has no
                # bearing, so there is no production to describe
                judge_production=g.get("effect") != "removed"), key[0])]
            # the change the text describes must be the gate's effect, by a
            # mechanism the gate claim produces (r3's n4: a switch-off
            # mechanism for a REVERSED link)
            eff = check_gate_effect(client, glossary[key[0]], glossary[key[1]],
                                    glossary[key[2]], normal, gt["text"],
                                    g.get("effect"))
            if eff is not None:
                out.append({**eff, "gate": key[0], "source": key[1],
                            "target": key[2]})
            return [f for f in out if f]

        jobs[key] = (lambda key=key, job=job: _guard(
            {"check": "gate_text_gate", "gate": key[0], "source": key[1],
             "target": key[2]}, job))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


GATE_EFFECT_SYSTEM = """\
You will be given one causal link from a fictional case file — a cause X
acting on an outcome Y — how the link works normally, a GATE claim, and
the case's account of the link WHILE THE GATE HOLDS ("While “<the gate
claim>” holds, should X hold, … Should it not, …"). Assume this world runs on the
same physical, causal and social regularities as the real world.

Answer two questions.

1. CHANGE: compared with the link's normal working, which change does the
account describe while the gate holds?
  - "switched off": X no longer makes any difference to Y;
  - "weakened": X still pushes Y the same way, but less;
  - "strengthened": X pushes Y the same way, but more;
  - "reversed": X now pushes Y the OTHER way;
  - "unchanged": no change at all.

2. MECHANISM: does the gate claim's condition, as the account describes
it, actually produce that change — and are both clauses consistent with
the gate claim itself (neither one contradicting what the gate says)? A
condition that only stops X mattering produces a switch-off, not a
reversal; a delay produces a weakening, not a cancellation.

Fill EVERY field of the structured output: reasoning (brief), change (one
of the five, as written above), mechanism_fits (true or false), and note
(one line)."""

#: the gate effects pf records, in the change question's words
_CHANGE_OF = {"removed": "switched off", "weakened": "weakened",
              "strengthened": "strengthened", "reversed": "reversed"}


def _norm_change(text):
    t = " ".join(str(text or "").lower().replace("_", " ").replace("-", " ").split())
    for word in ("switched off", "weakened", "strengthened", "reversed", "unchanged"):
        if t.startswith(word.split()[0]):
            return word
    return ""


def check_gate_effect(client, gate_prop, src_prop, tgt_prop, normal, text, effect):
    """Judge whether a gate text describes its gate's effect, through a
    mechanism the gate claim produces. A mismatch (or a mechanism that does
    not fit) is decided by `majority`; unconfirmed, advisory. Returns None
    on pass, else one failure (kind "effect_mismatch")."""
    from .schemas import GateEffectVerdict
    want = _CHANGE_OF.get(effect or "removed", "switched off")
    user = (f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"\n'
            f"Normally, the cause {normal}.\n"
            f'Gate: "{gate_prop}"\nAccount while the gate holds: "{text}"')

    def ask():
        v = client.structured(kind="qc_gate_effect", schema=GateEffectVerdict,
                              system=GATE_EFFECT_SYSTEM, user=user)
        got = _norm_change(v.change)
        bad = (got and got != want) or not v.mechanism_fits
        return bad, got, v.note

    confirmed, _u, vs = majority(lambda _i: ask(),
                                 lambda r: {"bad"} if r[0] else set())
    bad, got, note = vs[0]
    if not bad:
        return None
    what = (f"the text describes the link as {got}, but the gate leaves it "
            f"{want}" if got and got != want else
            f"the gate's condition does not produce a link {want}")
    base = {"check": "gate_text_gate", "kind": "effect_mismatch",
            "effect": effect, "described": got,
            "note": f"{what}" + (f" — {note}" if note else "")}
    if not confirmed:
        return {**base, "advisory": True,
                "note": f"single-judgment flag NOT confirmed ({base['note']}) — "
                        f"advisory only"}
    return {**base, "confirmed": True}


def _with_gate(fail, gate):
    if fail is not None:
        fail["gate"] = gate
    return fail


# ── blind gate: evidence text (the two row probabilities) ──────────────────

EVIDENCE_GATE_SYSTEM = """\
You will be given an entry from a fictional case file: a claim (quoted),
then the OBSERVATION the case has on file about it — what some record,
test, witness, log, or instrument reported — followed by two sentences:
"Were the claim true, …" and "Were it false, …", describing how likely
such a report would be in each case. Assume the fictional world operates
under the same regularities as the real world.

Estimate the two probabilities the entry conveys:
- p_if: the probability of this report appearing if the claim is TRUE;
- p_if_not: the probability of this report appearing if the claim is
  FALSE.
Commit to your best estimates. Fill EVERY field of the structured
output: reasoning (brief), p_if and p_if_not (numbers between 0 and 1)."""

EVIDENCE_FACTOR_GATE_SYSTEM = """\
You will be given an entry from a fictional case file: a claim (quoted),
then a FACT on file about it — what some record, test, witness, log, or
instrument reported; this report is true — followed by a sentence,
"Given this, …", saying what that fact bears on the claim. Assume the
fictional world operates under the same regularities as the real world.

Estimate the ONE odds multiplier the entry conveys: the factor the claim's
odds are multiplied by given this report. Above 1 means the report raises
the claim's odds, below 1 that it lowers them, 1 means it bears not at all.
Weigh the instrument's reliability and what else could produce such a
report. Commit to your best estimate. Fill EVERY field of the structured
output: reasoning (brief), factor (a positive number)."""


def check_evidence(client, node_id, claim_prop, text, p_if, p_if_not,
                   tol=0.2, observed=True, factor=None):
    """Blind-grade one evidence text. For a report ON FILE (`observed` not
    None — the game's rule is True) the judge recovers the ONE odds factor
    the text conveys (`factor`: LR+ for a positive report, LR- for a
    negative one) and it must land within the factor bands' tolerance in
    the right direction, as the edge gate's factors must. For a report
    whose outcome is not known the two row probabilities are recovered
    instead, within `tol`. Decided by `majority` (a pass costs one call);
    the graded value is the median of the judgments that missed. Returns
    None on pass, else a failure dict (advisory when not confirmed)."""
    from .describe import quote
    from .schemas import EvidenceEstimate, EvidenceFactorEstimate
    user = f"{quote(claim_prop)}: {text}"

    if observed is not None and factor is not None:
        def _ask(_i=0):
            est = client.structured(kind="qc_evidence", schema=EvidenceFactorEstimate,
                                    system=EVIDENCE_FACTOR_GATE_SYSTEM, user=user)
            return float(est.factor)

        def ok(f):
            return f > 0 and _factor_verdict(f, factor) == (None, None)

        confirmed, _u, ests = majority(_ask,
                                       lambda f: set() if ok(f) else {"miss"})
        if ok(ests[0]):
            return None
        misses = sorted(e for e in ests if not ok(e) and e > 0) or [ests[0]]
        med = misses[len(misses) // 2]
        kind, note = _factor_verdict(med, factor)
        g_dir, g_word = C.factor_to_phrase(factor)
        out = {"check": "evidence_gate", "node": node_id, "text": text,
               "kind": kind or "magnitude", "observed": observed,
               "gold_factor": round(factor, 4), "graded_factor": round(med, 4),
               "estimates": [round(e, 4) for e in ests],
               "note": (f"evidence text graded at {med:g}x ({len(misses)} of "
                        f"{len(ests)} judgments off); the report "
                        f"{'raises' if g_dir == 'up' else 'lowers'} the odds by "
                        f"a {g_word} factor" + (f" — {note}" if note else ""))}
        if not confirmed:
            return {**out, "advisory": True,
                    "note": f"NOT confirmed ({out['note']}) — advisory only"}
        return {**out, "confirmed": True}

    def _ask_rows(_i=0):
        est = client.structured(kind="qc_evidence", schema=EvidenceEstimate,
                                system=EVIDENCE_GATE_SYSTEM, user=user)
        return float(est.p_if), float(est.p_if_not)

    def ok_rows(pair):
        return (abs(pair[0] - p_if) <= tol and abs(pair[1] - p_if_not) <= tol
                and all(0.0 <= x <= 1.0 for x in pair))

    confirmed, _u, ests = majority(_ask_rows,
                                   lambda pr: set() if ok_rows(pr) else {"miss"})
    if ok_rows(ests[0]):
        return None
    misses = [e for e in ests if not ok_rows(e)]
    med = (sorted(e[0] for e in misses)[len(misses) // 2],
           sorted(e[1] for e in misses)[len(misses) // 2])
    extra = ({} if confirmed else {"advisory": True})
    return {**extra, "check": "evidence_gate", "node": node_id, "text": text,
            "gold_p_if": round(p_if, 3), "gold_p_if_not": round(p_if_not, 3),
            "graded_p_if": round(med[0], 3), "graded_p_if_not": round(med[1], 3),
            "estimates": [[round(a, 3), round(b, 3)] for a, b in ests],
            "note": (f"evidence text graded at {med[0]:.2f} / {med[1]:.2f} "
                     f"(medians of {len(ests)}); the rows are {p_if:.2f} "
                     f"({C.credence_to_phrase(p_if)}) / {p_if_not:.2f} "
                     f"({C.credence_to_phrase(p_if_not)})")}


# ── blind gate: a blurb's starting credence ───────────────────────────────
# A blurb carries a claim's STARTING CREDENCE in words (reasons.CREDENCE_SYSTEM:
# the band word or a close equivalent, as a sourceless stance). The judge
# reads the claim and the blurb — no numbers — and states the one
# probability it conveys. The credence bands are few and wide, so the pass
# rule is the gold's own band, or within CREDENCE_TOL of the exact number
# (slack at a band edge: 0.62 read as 0.58 passes). A flag is confirmed by
# one independent re-judgment before any repair; unconfirmed, advisory.

CREDENCE_GATE_SYSTEM = """\
You will be given a claim (quoted) describing a fictional world, and the
case file's account of how far the claim should be believed before
anything else in the case is revealed. Assume this world operates under
the same physical, causal, and statistical regularities as the real
world; ignore narrative conventions.

Estimate the ONE probability the account conveys: how likely the claim is
to be true, before any other evidence in the case is revealed. Read the
strength the account itself states — do not substitute your own view of
the claim. 0 means it cannot be true, 1 that it is beyond dispute.

You always have incomplete context; commit to your single best estimate.
Fill EVERY field of the structured output: reasoning (brief), probability
(a number between 0 and 1)."""

#: a decoded credence passes within this distance of the exact number, even
#: across a band edge
CREDENCE_TOL = 0.10


CREDENCE_CASE_RULES = """

ONE MORE QUESTION (grounds). THE CASE, after these instructions, gives the
case's setting and every claim of the case file. A starting-credence
account must rest on how often claims of this kind hold in a world like
this one — the setting included. Does it instead rest on ANOTHER claim's
content (what one of the other listed claims states), or on a fact of
this case that neither the setting nor any claim states (an event, a
condition, a finding, an attitude or a person it introduces)? Answer
grounds: "general" when it rests on general knowledge and the setting
only, "claim" when it leans on another claim (that claim's id exactly as
listed in grounds_claim), "invented" when it introduces a fact of the
case nobody states; quote the account's words in grounds_words. Estimate
the probability from the account as written, as before."""


def credence_case_system(glossary, setting=None):
    """The credence gate's system prompt with the grounds question: the
    instructions, then THE CASE — its setting and every claim — the same
    for every claim of one pass (the cached prefix)."""
    from .describe import quote
    lines = [CREDENCE_GATE_SYSTEM + CREDENCE_CASE_RULES, "", "THE CASE", ""]
    if setting:
        lines += [f"The setting: {setting}", ""]
    lines += ["The case's claims:"]
    lines += [f"  - {nid}: {quote(p)}" for nid, p in glossary.items()]
    return "\n".join(lines)


def credence_user(claim_prop, blurb):
    from .describe import quote
    return f'Claim: {quote(claim_prop)}\nAccount on file: "{blurb}"'


def _credence_verdict(guess, gold):
    """(kind, note) for one decoded credence against gold, or (None, None):
    the gold's band, or within CREDENCE_TOL of it; reading the claim on the
    wrong side of an even chance is a "direction" miss."""
    if not 0.0 <= guess <= 1.0:
        return "magnitude", f"judge returned {guess:g}, not a probability"
    gb, jb = C.credence_to_phrase(gold), C.credence_to_phrase(guess)
    if gb == jb or abs(guess - gold) <= CREDENCE_TOL:
        return None, None
    if (gold >= 0.6 and guess < 0.4) or (gold <= 0.4 and guess > 0.6):
        return "direction", (f"judge read the claim as {jb} ({guess:.2f}); its "
                             f"starting credence is {gb}")
    return "magnitude", f"judge read the claim as {jb} ({guess:.2f}), not {gb}"


def check_credence(client, node_id, claim_prop, blurb, credence,
                   case_claims=None, setting=None):
    """Blind-judge one starting-credence blurb: does (claim + blurb, no
    numbers) convey the claim's starting credence? With `case_claims`
    ({id: proposition}) and `setting` the judge also says what the blurb
    rests on: leaning on another claim's content, or inventing a fact of
    the case, is a finding of its own (`leans_on` / `invented`), decided
    by `majority` apart from the credence miss. Returns None on pass, else
    a failure dict; an unconfirmed flag is advisory."""
    from .schemas import CredenceEstimate
    user = credence_user(claim_prop, blurb)
    system = (credence_case_system(case_claims, setting) if case_claims
              else CREDENCE_GATE_SYSTEM)
    others = set(case_claims or ()) - {node_id}

    def ask():
        return client.structured(kind="qc_credence", schema=CredenceEstimate,
                                 system=system, user=user)

    def miss(est):
        return _credence_verdict(float(est.probability), credence)[0] is not None

    def grounds(est):
        g = str(getattr(est, "grounds", "general") or "general").strip().lower()
        c = str(getattr(est, "grounds_claim", "") or "").strip()
        if g == "claim" and c in others:
            return ("claim", c)
        if g == "invented" and case_claims:
            return ("invented",)
        return None

    def flags(est):
        out = {"miss"} if miss(est) else set()
        if grounds(est):
            out.add(grounds(est))
        return out

    confirmed, _u, ests = majority(lambda _i: ask(), flags)
    if not flags(ests[0]):
        return None
    gs = [float(e.probability) for e in ests]
    first = gs[0]
    kind1, note1 = _credence_verdict(first, credence)
    reads = ", ".join(f"{g:.2f}" for g in gs)
    base = {"check": "credence_gate", "node": node_id, "blurb": blurb,
            "kind": kind1 or "grounds", "gold_credence": round(credence, 4),
            "graded_credence": round(first, 4),
            "judgments": [round(g, 4) for g in gs]}
    if len(gs) > 1:
        base["confirm_credence"] = round(gs[1], 4)
    words = next((str(e.grounds_words).strip() for e in ests
                  if grounds(e) and str(e.grounds_words or "").strip()), "")
    leans = sorted(k[1] for k in confirmed if isinstance(k, tuple) and k[0] == "claim")
    if leans:
        base["leans_on"] = leans
    if ("invented",) in confirmed:
        base["invented"] = True
    if words and (leans or base.get("invented")):
        base["grounds_words"] = words
    tally = _tally(confirmed, ests, flags)
    if not confirmed:
        what = note1 or f"the blurb rests on {grounds(ests[0])}"
        return {**base, "advisory": True, "note":
                f"{base['kind']} flag NOT confirmed ({what}; judgments read "
                f"{reads}, {tally}) — advisory only"}
    if "miss" not in confirmed:
        base["kind"] = "grounds"
        return {**base, "confirmed": True, "note":
                "the blurb rests on " + ("another claim's content ("
                                         + ", ".join(leans) + ")" if leans
                                         else "a fact of the case nobody states")
                + (f" ({words!r})" if words else "") + f"; CONFIRMED ({tally})"}
    base["credence_miss"] = True
    return {**base, "confirmed": True, "note":
            f"{note1}; CONFIRMED ({tally}; judgments read {reads})"}


def run_credence_gate(client, graph, glossary, blurbs, workers, only=None,
                      prime=True, setting=None):
    """Gate every claim's starting-credence blurb (`blurbs`: {node id: the
    framed blurb}); the judge sees the claim and the blurb without its
    frame. Axioms carry no blurb. Returns (checked node ids, failures)."""
    from .reasons import strip_blurb_frame
    cred = {n["id"]: n.get("credence") for n in graph["nodes"]}
    jobs = {}
    for nid, filled in blurbs.items():
        if nid not in glossary or cred.get(nid) is None or not filled:
            continue
        if only is not None and nid not in only:
            continue
        text = strip_blurb_frame(filled, glossary[nid])
        jobs[nid] = (lambda nid=nid, text=text: _guard(
            {"check": "credence_gate", "node": nid},
            lambda: check_credence(client, nid, glossary[nid], text, cred[nid],
                                   case_claims=glossary, setting=setting)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


def run_evidence_gate(client, graph, glossary, evidence_texts, workers,
                      only=None, tol=0.2, prime=True):
    ev = graph.get("evidence") or {}
    jobs = {}
    for nid, et in evidence_texts.items():
        if nid not in ev or nid not in glossary or ev[nid].get("p_if") is None:
            continue
        if only is not None and nid not in only:
            continue
        jobs[nid] = (lambda nid=nid, et=et: _guard(
            {"check": "evidence_gate", "node": nid},
            lambda: check_evidence(client, nid, glossary[nid], et["text"],
                                   ev[nid]["p_if"], ev[nid]["p_if_not"], tol,
                                   observed=ev[nid].get("observed"),
                                   factor=ev[nid].get("factor"))))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── deterministic: a starting-credence text that only states its band ──────
# The writer falls back to "Going in, this <band predicate>." when its
# blurbs fail validation twice; a model blurb can also shrink to the band
# alone ("very unlikely, starting out"). Either way the reader gets no
# reason the claim starts where it does. What is left once the band words
# and the stance vocabulary are removed must be at least ECHO_MIN_WORDS
# words.

ECHO_MIN_WORDS = 3

_ECHO_STOP = frozenset("""
    this that it is be to true but possible plausible as not of a an the
    and so going in at start starting out from outset begin beginning with
    first glance call put chance even likely unlikely very quite fairly
    rather probable improbable beyond dispute cannot looks seems on its
    own face""".split())


def blurb_echoes(cores):
    """Starting-credence texts ({id: text without its claim frame}) that
    say nothing beyond their band. Zero API calls."""
    out = []
    for nid, core in sorted(cores.items()):
        text = str(core or "")
        for ph, _i in C.band_words(text, "credence"):
            text = re.sub(re.escape(ph), " ", text, flags=re.I)
        content = [w for w in re.findall(r"[a-z]+", text.lower())
                   if w not in _ECHO_STOP]
        if len(content) < ECHO_MIN_WORDS:
            out.append({"check": "blurb_echo", "node": nid, "text": core,
                        "note": "the starting-credence text only states its "
                                "band — no reason why the claim starts where "
                                "it does"})
    return out


# ── deterministic: blurb source-variety net ────────────────────────────────
# Source variety is the one GLOBAL cross-item constraint on blurbs: a single
# source (or same-type source) vouching for several claims re-correlates
# channels the graph treats as independent. Until now it was enforced by
# prompt trust + the serial used-list alone — never verified. This net is
# the verification: zero API calls, two collision species:
#   * named_source — the same proper-noun phrase (a named person, guild,
#     registry, place) appears in two different nodes' blurb cores; always
#     level="failure" (one instance must never attest twice);
#   * shared_phrase — two cores share a >= `min_ngram`-word run of content
#     wording; level="failure" for CO-PARENT pairs (sources of a common
#     target — the BN-critical scope), level="warning" elsewhere.
# Only the model-written CORE is compared (the frame quotes the claim and
# carries fixed boilerplate; both are stripped), and windows made entirely
# of prescribed language are ignored: register scaffolding — attribution verbs, hedge adverbs, and
# rumor-tier nouns are HOW a rung talks, not WHICH source is talking.

_PN_STOP = {"the", "a", "an", "this", "that", "these", "those", "before",
            "several", "its", "their", "no", "one", "it", "debaters"}
_PN_LINKS = {"of", "the", "de", "du", "la", "von", "van"}

# Function words + register scaffolding: a shared window counts only if it
# contains at least one token OUTSIDE this set and the ladder vocabulary.
_VARIETY_STOP = {
    # function words
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "by",
    "from", "as", "that", "this", "these", "those", "it", "its", "is",
    "are", "was", "were", "be", "been", "being", "and", "or", "but",
    "nor", "not", "no", "such", "though", "although", "however", "while",
    "yet", "so", "if", "any", "all", "some", "one", "two", "near",
    "about", "among", "amongst", "within", "may", "might", "can", "could",
    "will", "would", "has", "have", "had", "there", "here", "which",
    "who", "whose", "when", "where", "than", "then", "them", "they",
    # hedge adverbs (rung-register calibration language)
    "often", "rarely", "usually", "sometimes", "seldom", "frequently",
    "almost", "always", "never", "nearly", "occasionally", "occasional",
    "generally", "typically", "reliably", "reliable", "unreliable",
    # attribution verbs (how any source is cited)
    "attest", "attests", "attested", "allege", "alleges", "alleged",
    "state", "states", "stated", "mention", "mentions", "mentioned",
    "suggest", "suggests", "suggested", "imply", "implies", "implied",
    "note", "notes", "noted", "report", "reports", "reported", "assert",
    "asserts", "asserted", "claim", "claims", "claimed", "record",
    "records", "recorded", "vouch", "vouches", "vouched", "confirm",
    "confirms", "confirmed", "hold", "holds", "held", "place", "places",
    "placed", "puts", "put",
    # rumor-tier register nouns (the rung's voice, not a source identity)
    "rumor", "rumors", "whisper", "whispers", "whispered", "talk",
    "gossip", "hearsay", "tale", "tales", "letter", "letters",
}


def blurb_core(filled):
    """The model-written core of a FILLED blurb (reasons.fill_blurb shape:
    `“claim”: core SUFFIX`) — frame quote and suffix stripped. The suffix
    is removed wherever it occurs: old graphs predate the double-frame
    validator and may embed it mid-text."""
    from .reasons import FRAME_SUFFIX
    s = str(filled).replace(FRAME_SUFFIX, " ")
    if "”: " in s:
        s = s.split("”: ", 1)[1]
    return " ".join(s.split())


def _pn_phrases(text):
    """Proper-noun phrases in `text`, normalized to lowercase. A phrase is a
    run of capitalized tokens (lowercase connectors like 'of' allowed
    inside); a run that merely starts a sentence counts only when it is
    longer than one word."""
    phrases = set()
    for sent in re.split(r"[.!?]", text):
        toks = [t.strip(",;:()'\"“”") for t in sent.split()]
        i = 0
        while i < len(toks):
            if toks[i][:1].isupper():
                j = i + 1
                while j < len(toks):
                    if toks[j][:1].isupper():
                        j += 1
                    elif (toks[j].lower() in _PN_LINKS and j + 1 < len(toks)
                          and toks[j + 1][:1].isupper()):
                        j += 2
                    else:
                        break
                run = [t for t in toks[i:j] if t.lower() not in _PN_STOP]
                if run and (i > 0 or len(run) > 1):
                    phrases.add(" ".join(t.lower() for t in run))
                i = j
            else:
                i += 1
    return phrases


def _tokens(text):
    return re.findall(r"[\w'’%-]+", str(text).lower())


def _core_windows(core, n, ladder_seqs):
    """N-gram windows of a blurb core, with every prescribed ladder token
    run excised first — register/exemplar/fallback phrasing is shared by
    design, and excision (rather than window subtraction) also kills the
    windows that merely STRADDLE a prescribed run. Text around an excised
    run is windowed as separate segments, never joined."""
    toks = _tokens(core)
    segs, cur, i = [], [], 0
    while i < len(toks):
        hit = next((s for s in ladder_seqs if toks[i:i + len(s)] == s), None)
        if hit:
            if cur:
                segs.append(cur)
                cur = []
            i += len(hit)
        else:
            cur.append(toks[i])
            i += 1
    if cur:
        segs.append(cur)
    return {tuple(s[j:j + n]) for s in segs
            for j in range(len(s) - n + 1)}


def _norm_token(t):
    for suf in ("'s", "’s"):
        if t.endswith(suf):
            t = t[: -len(suf)]
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


def blurb_variety(blurbs, graph=None, min_ngram=4, exempt_texts=(),
                  own_texts=None):
    """Deterministic source-variety check over FILLED blurbs. Returns
    collision dicts (`nodes` lists the pair, first-seen first) with
    level="failure" or level="warning". Pass `graph` so co-parent pairs
    (sources of a common target) can be held to the strict standard;
    without it every shared_phrase is a warning. `exempt_texts` (the
    topic's hypothesis and world blurb) name the case's shared furniture:
    a proper-noun phrase found there — or sharing a content token with
    one found there ("KIC-9" when the hypothesis names star KIC-9) — is
    the subject every entry naturally mentions, not a source vouching
    twice, so it never counts as a named_source collision (the same rule
    `prop_variety` applies). `own_texts` ({entry: [texts]}: the entry's
    own claim and the claims linked to it) name each entry's OWN subject:
    a proper-noun phrase whose every content word appears there is the
    entry naming its claim's own arrangement (the evidence prompt asks for
    the exact name), not a source, and does not count for that entry —
    "Leith" in observations of "an account opened at Leith" and "a Leith
    shipping office" (r2 lighthouse run, 2026-10-14) collides no more."""
    cores = {nid: blurb_core(b) for nid, b in blurbs.items()}
    own_tok = {nid: {_norm_token(w) for t in texts for w in _tokens(t)
                     if w not in _VARIETY_STOP}
               for nid, texts in (own_texts or {}).items()}

    def _own(nid, ph):
        words = [_norm_token(w) for w in ph.split() if w not in _VARIETY_STOP]
        return bool(words) and all(w in own_tok.get(nid, ()) for w in words)
    ex_phrases, ex_tokens = set(), set()
    for t in exempt_texts:
        for ph in _pn_phrases(str(t)):
            ex_phrases.add(ph)
            ex_tokens.update(_norm_token(w) for w in ph.split()
                             if w not in _VARIETY_STOP)

    def _furniture(ph):
        return (ph in ex_phrases
                or any(_norm_token(w) in ex_tokens for w in ph.split()))
    ladder_seqs, vocab = [], set()
    from .reasons import FRAME_SUFFIX
    vocab.update(_norm_token(t) for t in _tokens(FRAME_SUFFIX))

    def prescribed(window):
        return all(t in _VARIETY_STOP or _norm_token(t) in vocab
                   for t in window)

    coparents = set()
    if graph is not None:
        for ss in multi_parent_targets(graph).values():
            coparents |= {frozenset(p) for a in ss for p in
                         ((a, b) for b in ss if b != a)}
    out, seen_pn = [], {}
    for nid in sorted(cores):
        for ph in sorted(_pn_phrases(cores[nid])):
            if _furniture(ph) or _own(nid, ph):
                continue
            first = seen_pn.setdefault(ph, nid)
            if first != nid:
                out.append({
                    "check": "blurb_variety", "kind": "named_source",
                    "level": "failure", "nodes": [first, nid],
                    "phrase": ph,
                    "note": f"the named source {ph!r} vouches for two "
                            f"different claims — one instance must never "
                            f"attest twice"})
    win = {nid: {w for w in _core_windows(core, min_ngram, ladder_seqs)
                 if not prescribed(w)}
           for nid, core in cores.items()}
    nids = sorted(win)
    for i, a in enumerate(nids):
        for b in nids[i + 1:]:
            shared = win[a] & win[b]
            if shared:
                ph = " ".join(min(shared))
                sib = frozenset((a, b)) in coparents
                out.append({
                    "check": "blurb_variety", "kind": "shared_phrase",
                    "level": "failure" if sib else "warning",
                    "nodes": [a, b], "phrase": ph,
                    "note": (f"CO-PARENT blurbs share the wording {ph!r} — "
                             f"correlated sources on a common target"
                             if sib else
                             f"blurbs share the wording {ph!r} — sources "
                             f"should differ in kind and phrasing")})
    return out


_PV_CALENDAR = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "monday",
    "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}

def _hypothesis_of(graph):
    return pf_core.hypothesis_id(graph.get("nodes") or [])


def claim_links(graph):
    """Every directed (parent, child) link between claims: each causal
    edge, each conjunction part -> its whole, and each gate -> the target
    of the edge it gates (the gate sits in that target's CPD). Reports are
    not skeleton nodes, so none appears."""
    links = [(e["source"], e["target"]) for e in graph["edges"]]
    for c in graph.get("conjunctions") or []:
        links += [(s, c["target"]) for s in c["sources"]]
    for e in graph["edges"]:
        for uc in _edge_gates(e):
            links.append((uc, e["target"]))
    return links


def _evidence_geometry(props, graph):
    """The directed link structure the pair-exemption rules run on: `links`
    (every causal edge, conjunction links, gate links), `reach` (nodes
    downstream of each proposition), `anc` (each proposition's upstream
    subtree — anc[x] is every node with a directed path INTO x), and
    `conj_pairs` (members of one conjunction). A pair with a common
    ancestor is treated like a chain: shared upstream evidence licenses
    shared anchors — in A -> B -> C the pair (A, B) is exempt as a chain,
    while a collider A -> C <- B stays checked unless some D feeds both.

    A gate on the S -> T edge is a co-parent of T with S (it sits in T's
    CPD), so the link recorded is (G, T): G and S are marginally
    independent co-parents, nothing above G reaches S. Their sanctioned
    surface overlap (the gate must engage the gated inference's machinery)
    is carried by `gate_head_pairs`, and their independence is judged
    by the gate-family gate.

    The geometry is the FULL DAG (ruling 2026-10-08): the hypothesis is an
    ordinary node of it, so a cause of the hypothesis reaches every effect
    of the hypothesis, two effects of the hypothesis share it as an
    ancestor, and both kinds of pair are licensed — dependence through the
    hypothesis is modelled, like dependence through any other node. The
    hypothesis itself is never one of `props`, but it takes part in the
    reach and ancestry computation."""
    hyp = _hypothesis_of(graph)
    links = claim_links(graph)
    conj_pairs = {frozenset((a, b)) for g in graph.get("conjunctions") or []
                  for a in g["sources"] for b in g["sources"] if a != b}

    fwd = {}
    for s, t in links:
        fwd.setdefault(s, set()).add(t)

    def _reach(a):
        out, stack = set(), [a]
        while stack:
            for y in fwd.get(stack.pop(), ()):
                if y not in out:
                    out.add(y)
                    stack.append(y)
        return out

    walk = set(props) | ({hyp} if hyp is not None else set())
    reach = {nid: _reach(nid) for nid in walk}
    anc = {nid: set() for nid in props}
    for m in walk:
        for x in reach[m]:
            if x in anc:
                anc[x].add(m)
    return links, reach, anc, conj_pairs


class PairGeometry:
    """The pair rules the judged cross-strand gates share, over the full
    DAG: `exempt(a, b)` — the pair's dependence is already modelled (a
    directed path, a shared ancestor, one conjunction, co-parents of one
    target, a gate family); `meet(a, b)` — the nearest node both reach
    (the shared outcome their strands act on), or None when nothing joins
    them; `side(n)` — the node's place relative to the hypothesis:
    "cause" (upstream), "effect" (downstream) or "aside" (neither: a
    co-cause of an effect, a side-outcome chain)."""

    def __init__(self, props, graph, hyp_id):
        self.hyp = hyp_id
        _l, self.reach, self.anc, self.conj = _evidence_geometry(props, graph)
        self.uc = gate_head_pairs(graph)
        self.sib = set()
        tgt_sources = {}
        for e in graph["edges"]:
            tgt_sources.setdefault(e["target"], set()).add(e["source"])
        for c in graph.get("conjunctions") or []:
            tgt_sources.setdefault(c["target"], set()).update(c["sources"])
        for ss in tgt_sources.values():
            ss = sorted(ss)
            for i, x in enumerate(ss):
                for y in ss[i + 1:]:
                    self.sib.add(frozenset((x, y)))

    def exempt(self, a, b):
        p = frozenset((a, b))
        return (b in self.reach.get(a, ()) or a in self.reach.get(b, ())
                or p in self.conj or p in self.sib or p in self.uc
                or bool(self.anc.get(a, set()) & self.anc.get(b, set())))

    def meet(self, a, b):
        common = self.reach.get(a, set()) & self.reach.get(b, set())
        for m in common:
            if common - {m} <= self.reach.get(m, set()):
                return m
        return None

    def side(self, nid):
        if self.hyp is None or nid == self.hyp:
            return "aside"
        if self.hyp in self.reach.get(nid, ()):
            return "cause"
        if nid in self.reach.get(self.hyp, ()):
            return "effect"
        return "aside"


def pair_geometry(glossary, graph, hyp_id):
    props = {nid: "" for nid in glossary if nid != hyp_id}
    return PairGeometry(props, graph, hyp_id)


def gate_families(graph):
    """{(source, target): [gate node ids]} for every gated edge. In
    the BN lowering the source and the edge's gate nodes are co-parents
    of the latent splice node (X = source AND NOT U), so the family
    {source} + gate nodes must be MARGINALLY independent — the collider
    only opens once downstream claims are conditioned on, and that
    dependence is the modelled explaining-away."""
    return {(e["source"], e["target"]): sorted(ucs, key=str)
            for e in graph["edges"]
            if (ucs := _edge_gates(e))}


def gate_head_pairs(graph):
    """Pairs within one gate family — frozensets of (source,
    gate node) and (gate node, gate node) for each gated edge.
    These pairs must be marginally independent (the gate-family gate judges
    that), but their TEXTS legitimately share surface anchors: an
    gate node voids one specific inference and cannot do so without
    naming that inference's instrument, session, or procedure. The anchor
    nets (`prop_variety`) therefore skip them —
    string overlap there is sanctioned engagement, not a leak."""
    out = set()
    for (s, _t), ucs in gate_families(graph).items():
        members = [s, *ucs]
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                out.add(frozenset((a, b)))
    return out


def prop_variety(glossary, graph, hyp_id, exempt_texts=(), min_ngram=4,
                 topical_at=4, strand_of=None):
    """Deterministic cross-proposition variety net over the GLOSSARY — the
    annotation-level counterpart of `blurb_variety`. Chunked annotation can
    only STEER strands apart (avoid-lists, boundary quotes); this net
    VERIFIES the result: two propositions with no inferential relationship
    must not share an invented proper-noun entity or a `min_ngram`-token run
    of content words — either one makes nominally independent claims turn on
    the same fact, actor, or record (hidden evidential dependence), or is
    plain duplication.

    Exempt — each is a legitimate sharing channel:
      - the hypothesis proposition (fixed input) and every pair involving it;
      - pairs linked by a DIRECTED PATH (edges, conjunction links, an
        gate node and the TARGET of the edge it attacks — the splice
        makes it that target's ancestor): an evidence chain legitimately
        stays on one subject, and its degenerate cases are the negation
        net's and the restatement gate's job;
      - gate-family head pairs (a gate node with the attacked
        edge's SOURCE, or two gate nodes of one edge): marginally
        independent co-parents of the latent splice, but the head must
        engage the gated inference's machinery, so surface overlap is
        sanctioned — the judged gate-family gate owns their independence
        (see `gate_head_pairs`);
      - pairs with SHARED UPSTREAM EVIDENCE (a common ancestor in the
        directed evidence graph): both descend from one source, which
        licenses shared anchors the way a chain does. A collider
        A -> C <- B stays checked only while A's and B's evidence subtrees
        are disjoint;
      - members of one conjunction group (they jointly state one condition);
      - entity phrases named in `exempt_texts` (pass the topic's hypothesis
        and world blurb — the debate's shared furniture), including any
        phrase sharing a content token with one of those entities ("Finch's
        workshop" when the hypothesis names Aldous Finch);
      - entities appearing in >= `topical_at` propositions, and n-gram
        windows appearing in >= `topical_at` propositions (graph-wide
        recurrence is topical furniture — the debate's central event — not
        a leak between two strands);
      - n-gram windows made of pure stop/register tokens, or occurring
        verbatim in `exempt_texts`.

    Severity — calibrated on the pilot's 50 real glossaries: a failure
    needs BOTH a cross-branch pair (different strands under `strand_of`,
    the pipeline's node -> strand-label map — pf's cluster tags when the
    document carries them; without a map, no undirected link path avoiding
    the hypothesis connects them: BN-independent strands no annotation
    prompt ever showed side by side) AND a STRONG signal —
    a shared entity, two or more shared windows (a >= 5-token run or two
    separate loci), or a numeral-bearing window. A single plain shared
    window is register/idiom often enough ("at the time of", "by a wide
    margin") that it stays advisory. Everything else is level="warning"
    (same strand: co-parents/cousins, where the co-parent gate provides the
    judged check). Returns collision dicts; `nodes` is sorted."""
    props = {nid: str(p) for nid, p in glossary.items() if nid != hyp_id}
    links, reach, anc, conj_pairs = _evidence_geometry(props, graph)
    uc_pairs = gate_head_pairs(graph)

    # strand components (the fallback when no strand map is given):
    # undirected connectivity over the same links with the hypothesis
    # removed — the separate channels the hypothesis's evidence arrives by
    strand_of = strand_of or {}
    parent = {nid: nid for nid in props}

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, t in links:
        if s in parent and t in parent:
            rs, rt = _find(s), _find(t)
            if rs != rt:
                parent[rs] = rt

    ex_phrases, ex_tokens = set(), set()
    for t in exempt_texts:
        for ph in _pn_phrases(str(t)):
            ex_phrases.add(ph)
            ex_tokens.update(_norm_token(w) for w in ph.split()
                             if w not in _VARIETY_STOP)

    def _exempt(ph):
        words = ph.split()
        # capitalized calendar words are date anchors, not invented entities
        if all(w in _PV_CALENDAR or w in _VARIETY_STOP for w in words):
            return True
        return (ph in ex_phrases
                or any(_norm_token(w) in ex_tokens for w in words))

    ents = {nid: {ph for ph in _pn_phrases(p) if not _exempt(ph)}
            for nid, p in props.items()}
    seen_in = Counter()
    for ps in ents.values():
        seen_in.update(ps)
    topical = {ph for ph, n in seen_in.items() if n >= topical_at}

    ex_wins = set()
    for t in exempt_texts:
        tk = _tokens(t)
        ex_wins |= {tuple(tk[j:j + min_ngram])
                    for j in range(len(tk) - min_ngram + 1)}

    def _wins(p):
        tk = _tokens(p)
        return {w for w in (tuple(tk[j:j + min_ngram])
                            for j in range(len(tk) - min_ngram + 1))
                if w not in ex_wins
                and not all(t in _VARIETY_STOP for t in w)}

    win = {nid: _wins(p) for nid, p in props.items()}
    win_df = Counter()
    for ws in win.values():
        win_df.update(ws)
    furniture = {w for w, n in win_df.items() if n >= topical_at}

    out, nids = [], sorted(props)
    for i, a in enumerate(nids):
        for b in nids[i + 1:]:
            if (b in reach[a] or a in reach[b]
                    or frozenset((a, b)) in conj_pairs
                    or frozenset((a, b)) in uc_pairs
                    or (anc[a] & anc[b])):
                continue
            shared_e = (ents[a] & ents[b]) - topical
            shared_w = (win[a] & win[b]) - furniture
            if not (shared_e or shared_w):
                continue
            cross = (strand_of[a] != strand_of[b]
                     if a in strand_of and b in strand_of
                     else _find(a) != _find(b))
            strong = (bool(shared_e) or len(shared_w) >= 2
                      or any(any(ch.isdigit() for ch in t)
                             for w in shared_w for t in w))
            if shared_e:
                kind, ph = "shared_entity", min(shared_e)
                what = f"the invented entity {ph!r}"
            else:
                kind, ph = "shared_phrase", " ".join(min(shared_w))
                what = f"the wording {ph!r}"
            out.append({
                "check": "prop_variety", "kind": kind,
                "level": "failure" if (cross and strong) else "warning",
                "nodes": [a, b], "phrase": ph, "cross_branch": cross,
                "note": (f"UNLINKED propositions on independent branches "
                         f"share {what} — each strand must stand on its own "
                         f"facts, or the claims are hiddenly dependent"
                         if cross else
                         f"unlinked propositions in one strand share {what}"
                         f" — distinct claims should cite distinct facts")})
    return out


# ── blind gate: restatement (propositions only — the split-out check) ──────
# (Until 2026-10-16 this ran on a separate judge client: the audit showed the
# cheap judge NEVER fires this sub-check inside the edge gate (0 of 37, vs
# 5 real cases), and rubric tightening alone recovered only 1 of 5. The
# check needs only the two propositions — no reason text — so a stronger
# judge costs ~300 tokens per causal edge; one model judges everything now,
# and per-task routing can still send it elsewhere.) It also covers edges
# the edge gate cannot see (unreasoned ones).

RESTATEMENT_SYSTEM = """\
You will be given two claims from a fictional debate case file: a claim X
and an outcome claim Y that the case records X as a CAUSE of (arrows run
from cause to effect: X is a condition, act, or event acting on Y). Assume
the world operates under the same physical, causal, and statistical
regularities as the real world.

Answer FOUR questions. FIRST (restatement): is X a RESTATEMENT of Y
rather than a separate cause
— the same claim (or its direct negation) in different words, or a
verdict on Y's own question in disguise? The species to catch:
  - a PARAPHRASE or NEGATION of Y;
  - an ATTRIBUTED verdict — "the data/records/logs/inquiry show or indicate
    <essentially Y, or its negation>": the reporting frame does not make a
    verdict into a cause;
  - a PARTIAL verdict — X rules on the cause or agency Y asserts for some
    outcome ("<the outcome> was not the result of <the cause Y alleges>");
  - a PROBABILITY RULING — X states that some finding raised or reduced the
    likelihood of the very question Y poses.

Apply the FRAME-STRIP TEST: delete X's reporting frame — the "records
show / logs indicate / a panel found / sensors measured" wrapper and any
instrument or source attribution — and look at the claim that remains. If
that residual asserts, negates, or rules on the SAME state of affairs Y
asserts (the same event, the same cause, the same quantity Y turns on),
with nothing left a reader could learn beyond Y's truth value, X is a
restatement: the frame never rescues it.

The boundary: X is a genuine separate claim when its frame-stripped
content would still be informative to someone who already knew whether Y
is true ("the reservoir's sluice was left in the wreck-owner's hands that
month" says something about the world either way). Such a claim is NOT a
restatement, however strongly it acts on Y.

WORKED EXAMPLES — read Y (the outcome), X (the candidate cause), and the
call. These calibrate the boundary; judge your pair the same way.

1. Y: "The granary ledger was falsified by its keeper."
   X: "The keeper of the granary deliberately entered false figures in
   its ledger."
   -> restatement = true. No frame to strip; X asserts exactly Y's state
   of affairs in different words. A reader who knows Y learns nothing
   from X.

2. Y: "The bridge collapse was caused by flood scouring."
   X: "Flood scouring played no part in the failure of the bridge."
   -> restatement = true. X is Y's direct negation — the same question,
   answered the other way, is still the same question.

3. Y: "The shipment contained smuggled dye."
   X: "The customs inquiry concluded that the shipment held contraband
   dye."
   -> restatement = true. Strip the frame ("the inquiry concluded") and
   the residual IS Y. An attributed verdict is a verdict; the reporting
   wrapper does not turn it into a cause.

4. Y: "The orchard blight spread from imported saplings."
   X: "The blight's spread was not the result of any imported stock."
   -> restatement = true. X rules on the exact cause Y asserts — a
   partial verdict on Y's own question.

5. Y: "The comet fragment struck the northern plateau."
   X: "The survey's findings made a plateau impact site far more likely."
   -> restatement = true. A probability ruling on the very question Y
   poses: nothing remains after the strip except a stance on Y.

6. Y: "The mill fire was started deliberately."
   X: "The investigators determined that the fire was not accidental."
   -> restatement = true. Strip the frame and "not accidental" remains —
   for a fire, that exhausts the alternatives to Y: nothing is left that
   a reader could learn beyond Y's truth value. (Contrast: a claim about
   a specific condition — an over-insured building, a dismissed watchman
   — states its OWN fact and stays a separate cause.)

7. Y: "The vault was opened during the night shift."
   X: "The bank's night-shift roster posted a single guard to the whole
   vault corridor."
   -> restatement = false. The residual — one guard on the corridor — is
   a distinct condition of the world. Whether or not the vault was
   opened, a reader learns something (the corridor was thinly held).
   A strong enabling cause, separate claim.

8. Y: "The reservoir was drained to conceal the wreck."
   X: "The reservoir's outflow sluice was left under the wreck-owner's
   sole control for a full month."
   -> restatement = false. Strip nothing — a specific arrangement remains:
   who held the sluice. It acts heavily on Y but asserts its own fact,
   informative either way.

9. Y: "The archivist sold duplicate seals of the crown charter."
   X: "The archivist's gambling debts to the Harrow syndicate fell due in
   the spring."
   -> restatement = false. A motive-shaped condition, not Y restated: the
   debts are their own fact of the world. (Whether it is too entangled
   with a CO-PARENT claim is a different check, not this one.)

10. Y: "The mine flooding was an act of sabotage."
    X: "The pump-house log records that the drainage pumps were left
    unguarded for a full week."
    -> restatement = false. "The log records" is a frame, but the
    residual — pumps unguarded for a week — is a world condition a reader
    learns regardless of Y's truth.

11. Y: "The Ammar vineyard's vintage reached the autumn market."
    X: "The garrison requisitioned the Ammar vineyard's whole crop before
    the harvest."
    -> restatement = false. X all but rules Y out, yet its residual is a
    distinct act — a requisition — informative either way, and it holds Y
    off through a process in the world. A decisive inhibitor is still a
    separate cause, not a negation of Y in other words.

12. Y: "The courier diverted the tax consignment at the ford."
    X: "The courier had arranged a meeting with the Marrow smugglers at
    the ford for the day of the consignment."
    -> restatement = false. Shared actors, shared place, shared day —
    but the residual (a specific arrangement) is learnable beyond Y's
    truth value. Topical overlap alone never makes a restatement.

SECOND (brings_about): is Y something X can BRING ABOUT or hold off — an
outcome that comes about, or fails to, because X holds? The arrow needs
a process in the world running FROM X TO Y. Answer brings_about = false
when Y is:
  - a STANDING FACT that holds or fails whatever X does — a geometry, an
    orientation, a composition, an age, a property the world already had
    before X could act on it (X: "a thief cut the vault's alarm line";
    Y: "the vault's walls are of quarried granite");
  - something one would only REASON to from X, or reason back to X from,
    with no process by which X makes it so (X: "the archivist sold
    duplicate seals of the charter"; Y: "the archivist's gambling debts
    fell due in the spring" — a motive one might infer, which the sale
    cannot have produced);
  - an EVENT tied to a time (a term, a season, a date) that, read with X,
    could as well have come BEFORE X — nothing in either claim, nor the
    ordinary course of things, puts it after (X: "the regatta was
    sabotaged"; Y: "the club engaged a new boatman at the Lady Day term",
    the regatta undated) — an outcome comes after what brings it about;
  - unrelated to X altogether.
Answer brings_about = true whenever such a process exists, however weak:
a condition X promotes or inhibits, an act X prompts, and the records,
traces, measurements, and later events X would leave behind. This
question asks only which way the world runs, not how strongly, and is
separate from the first.

THIRD (exceptions): the message lists two COMBINATIONS of X and Y. For
each, say whether it can happen in a world like ours, with both claims
meaning exactly what they say:
  - "ordinary" — some everyday circumstance consistent with both claims
    brings it about; name one, concretely, in a line;
  - "far-fetched" — only an extraordinary coincidence, a contrivance, or a
    further fact the claims themselves rule out would bring it about;
  - "impossible" — the claims' own words exclude it (X, as stated,
    guarantees or forbids the other half of the combination).
Judge only whether the combination CAN happen — not how likely it is, and
not which way X pushes Y. An unusual but everyday exception is
"ordinary": a cause that usually works failing for a mundane reason, an
outcome that has other routes to coming about, a process that runs
against first intuition but is how such things work (a star that loses
energy and grows hotter). Name the circumstance either way; for
"far-fetched" or "impossible", the best you can find.

FOURTH (presupposition): does Y's wording TAKE FOR GRANTED something X
asserts — an event, act, object or arrangement that only X introduces,
written into Y as background ("the repairs carried out during the
refit" when X is that the refit was booked; "the minutes of the meeting"
when X is that the meeting was called)? Then Y could not be stated as
written if X were false, and Y's own truth would vouch for X. Answer
presupposes_cause = true, and quote Y's words that take it for granted in
presupposed. Sharing the case's setting — the same ship, place, people
or period — is not presupposition, and neither is Y coming about BECAUSE
of X: the question is only whether Y's wording assumes X happened.

Fill EVERY field of the structured output: reasoning (brief), restatement
(true or false), brings_about (true or false), combination_a and
combination_b ("ordinary", "far-fetched" or "impossible"),
circumstance_a and circumstance_b (one line each), presupposes_cause
(true or false), presupposed (Y's words, quoted, empty when false), and
note (one line naming the shared state of affairs when restatement is
true, or why X cannot bring Y about when brings_about is false; empty
otherwise)."""


CONSTITUTIVE_PAIR_SYSTEM = """\
You will be given two claims from a fictional case joined by a
CONSTITUTIVE link: X is one of the parts of the definitional claim Y — Y
is a DIFFERENT fact tied to its parts by a fixed rule (under AND, Y
cannot hold unless every part does; under OR, any one part on its own
guarantees Y), so X is a condition of Y rather than a cause of it.
That licenses closeness: X may share Y's actors, place, and event, and may
even make Y obvious. You are checking ONE narrower defect: X being Y
REWORDED — the same fact at the same level of description, dressed in
synonyms (a "standing waiver suspending the coverage floor" as a part of
a "suspension letter releasing from the coverage test").

The test: name what X asserts that Y does not. A sound part is a STEP
DOWN in concreteness — one specific condition, act, arrangement, or
decision that Y is conditioned on (for "the
Brenner lease is in force": the land office's registration of the lease;
the estate trustee's countersignature on it). If the
only difference between X and Y is wording — every substantive element of
X is an element of Y under a synonym — answer restatement = true.

Answer restatement = false whenever X names a concrete carrier that Y
does not (an act, decision, arrangement, or condition), even though Y
is settled in part by it: a part should read as a step, and a step is not
a paraphrase.

You are told the definition's RULE. Under OR, Y often names a CLOSED set
of kinds or members ("the mill paid, outside its budget, under one of
three heads: repairs, wages or legal fees") and X is ONE member of it,
stated on its own ("the mill paid for repairs outside its budget"). That
is NOT a rewording, even where X repeats Y's words for its member: Y
asserts that SOME member of the set holds, X asserts WHICH. Under OR,
answer restatement = true only when X says no less than Y — X would hold
whenever Y holds, so Y has no other way to be true.

Fill EVERY field of the structured output: reasoning (brief), restatement
(true or false), and note (one line naming the shared same-level fact when
true; empty otherwise)."""


def _gold_direction(edge):
    """The link's direction from its factors: "likelier" (promotes),
    "less likely" (inhibits), or None (no factors, or no bearing)."""
    up, down = edge.get("up"), edge.get("down")
    if up is None or down is None or up == down:
        return None
    return "likelier" if up > down else "less likely"


#: the two COMBINATIONS whose possibility keeps a link from being certain:
#: (half of the link, wording) for a link that makes its outcome likelier
#: and for one that makes it less likely
_EXCEPTIONS = {
    "likelier": (("true", "X holds, and Y does not."),
                 ("false", "X does not hold, and Y does.")),
    "less likely": (("true", "X holds, and so does Y."),
                    ("false", "Neither X nor Y holds.")),
}

#: an entailed half is a finding unless the link's own factor for that half
#: is already at least this band (FACTOR_BINS index 5 = "dramatic")
ENTAILMENT_OK_BAND = 5


def entailed_halves(edge, verdict):
    """[{"half", "combination", "verdict", "circumstance"}] for each half of
    a causal link that the two claims leave no ordinary room to fail — the
    judge found its exception combination far-fetched or impossible — while
    the link's factor for that half is below ENTAILMENT_OK_BAND. Empty for
    a link with no direction."""
    gold = _gold_direction(edge)
    if gold is None:
        return []
    out = []
    for (half, combo), slot in zip(_EXCEPTIONS[gold], ("a", "b")):
        said = " ".join(str(getattr(verdict, f"combination_{slot}", "") or "")
                        .lower().replace("_", "-").split())
        if not (said.startswith("far") or said.startswith("impossib")):
            continue
        band = C.factor_band(edge["up"] if half == "true" else edge["down"])
        if band is not None and band >= ENTAILMENT_OK_BAND:
            continue
        out.append({"half": half, "combination": combo,
                    "verdict": "impossible" if said.startswith("impossib")
                    else "far-fetched",
                    "circumstance": str(getattr(verdict, f"circumstance_{slot}",
                                                "") or "")})
    return out


def check_restatement(client, edge, src_prop, tgt_prop, hint=None):
    """Blind-judge one edge's PROPOSITIONS for restatement, for causal
    direction, and for near-entailment. Returns None on pass, else a
    failure dict: kind="restatement" (same routing key the edge gate uses:
    a proposition is the problem); kind="not_produced" when the target is
    not something the source can bring about (a standing fact, a sign of
    it, or independent of it); kind="entailed" when the two claims leave a
    half of the link no ordinary exception (`entailed_halves`): the cause
    holding without its effect (or the effect coming about without the
    cause, for the false half) is far-fetched or impossible, while the
    link is a probabilistic one. The judge is never asked which way X
    pushes Y — only whether the exception can happen, which context can
    explain but cannot remove. Restatement takes precedence, then
    not_produced. kind="presupposes" when the outcome's wording takes for
    granted something the cause asserts; decided on its own, it rides on
    an entailment finding as `presupposed`, and stands alone otherwise.
    Every finding is decided by `majority` before it rewrites a
    proposition — unconfirmed, it is advisory (no repair)."""
    gold = _gold_direction(edge)
    combos = _EXCEPTIONS[gold or "likelier"]
    user = (f'X: "{src_prop}"\nY: "{tgt_prop}"\n\n'
            f"COMBINATION A: {combos[0][1]}\nCOMBINATION B: {combos[1][1]}"
            + (f"\n\n{_hint_line(hint)}" if hint else ""))

    def ask():
        return client.structured(kind="qc_restatement", schema=RestatementVerdict,
                                 system=RESTATEMENT_SYSTEM, user=user)

    def findings(v):
        if v.restatement:
            return {("restatement",)}
        if not v.brings_about:
            return {("not_produced",)}
        out = {("entailed", h["half"]) for h in entailed_halves(edge, v)}
        if getattr(v, "presupposes_cause", False):
            out.add(("presupposes",))
        return out

    confirmed, _u, vs = majority(lambda _i: ask(), findings)
    v = vs[0]
    first = findings(v)
    if not first:
        return None
    base = {"check": "restatement_gate", "source": edge["source"],
            "target": edge["target"], "source_text": src_prop,
            "target_text": tgt_prop}

    def decided(out, key):
        tally = _tally(confirmed, vs, lambda x: key in findings(x))
        if key in confirmed:
            return {**out, "confirmed": True, "tally": tally}
        return {**out, "advisory": True, "tally": tally,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}

    if ("restatement",) in first:
        return decided({**base, "kind": "restatement",
                        "note": v.note or "source is the target (or its "
                                          "negation/verdict) in different words"},
                       ("restatement",))
    if ("not_produced",) in first:
        return decided({**base, "kind": "not_produced",
                        "note": v.note or ("the outcome is not something the "
                                           "cause can bring about — a standing "
                                           "fact, a sign of it, or independent "
                                           "of it")}, ("not_produced",))
    presup = None
    if ("presupposes",) in first:
        said = next((str(x.presupposed).strip() for x in vs
                     if getattr(x, "presupposes_cause", False)
                     and str(x.presupposed or "").strip()), "")
        presup = decided({**base, "kind": "presupposes", "presupposed": said,
                          "note": "the outcome's wording takes for granted "
                                  "what the cause asserts"
                                  + (f" ({said!r})" if said else "")},
                         ("presupposes",))
    halves = entailed_halves(edge, v)
    if not halves:
        return presup
    note = "; ".join(
        f'no ordinary circumstance in which {h["combination"][:-1]} '
        f'(judged {h["verdict"]}{": " + h["circumstance"] if h["circumstance"] else ""})'
        for h in halves)
    keep = [h for h in halves if ("entailed", h["half"]) in confirmed]
    if not keep:
        if presup is not None and presup.get("confirmed"):
            return presup
        return {**base, "kind": "entailed", "advisory": True, "halves": halves,
                "note": f"entailment flag NOT confirmed ({note}) — advisory only"}
    out = {**base, "kind": "entailed", "confirmed": True, "halves": keep,
           "note": note}
    if presup is not None and presup.get("confirmed"):
        out["presupposed"] = presup["presupposed"]
    return out


#: the definition's rule, as the constitutive-pair judge is told it
_PAIR_RULE = {
    "and": "AND (Y holds only when every one of its parts does)",
    "or": "OR (Y holds when any one of its parts does)",
}


def check_constitutive_pair(client, edge, src_prop, tgt_prop, op="and"):
    """Blind-judge one (part, whole) pair of a constitutive group for
    same-level paraphrase (the definition
    licenses closeness, not rewording). Told the operator: under OR, one
    member of a closed set the whole names is no rewording (2026-11-04:
    every closed OR rewording tested — charges B/C, officers B2/C2, the
    prompt's own examples — had one part flagged about half the time,
    worded no differently from the part that passed). Returns None on
    pass, else a failure dict with kind="rewording" (same routing as
    restatement)."""
    user = (f"Rule: {_PAIR_RULE.get(op, _PAIR_RULE['and'])}\n"
            f'X: "{src_prop}"\nY: "{tgt_prop}"')
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_restatement",
                                     schema=RestatementVerdict,
                                     system=CONSTITUTIVE_PAIR_SYSTEM, user=user),
        lambda v: {"rewording"} if v.restatement else set())
    v = vs[0]
    if not v.restatement:
        return None
    out = {"check": "restatement_gate", "kind": "rewording",
           "source": edge["source"], "target": edge["target"],
           "source_text": src_prop, "target_text": tgt_prop,
           "note": v.note or "the part rewords the whole at "
                             "the same level of description — a part "
                             "should read as one concrete step, not a "
                             "paraphrase"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}
    return {**out, "confirmed": True}


def run_restatement_gate(client, graph, glossary, workers, only=None,
                         prime=True, hints=None):
    """Judge every edge's proposition pair (reason text not needed, so
    unreasoned edges are covered too): causal edges for restatement,
    CONSTITUTIVE edges for same-level paraphrase (`check_constitutive_pair`).
    `only` restricts to the given (source, target) keys. Returns (checked
    keys, failures)."""
    jobs = {}
    pairs = [((e["source"], e["target"]), e, False) for e in graph["edges"]]
    # a 1.x constitutive group (operator-bearing conjunction): each
    # part <-> whole pair is judged under the strict-pair rubric — the
    # definition licenses closeness, not rewording
    for g in graph.get("conjunctions") or []:
        if g.get("operator"):
            pairs += [((s, g["target"]), {"source": s, "target": g["target"],
                                          "operator": g["operator"]},
                       True) for s in g["sources"]]
    for key, e, strict in pairs:
        if only is not None and key not in only:
            continue
        if e["source"] not in glossary or e["target"] not in glossary:
            continue
        fn = check_constitutive_pair if strict else check_restatement
        extra = ({"op": e["operator"]} if strict else
                 {"hint": hints[frozenset(key)]}
                 if (hints or {}).get(frozenset(key)) else {})
        jobs[key] = (lambda e=e, fn=fn, extra=extra: _guard(
            {"check": "restatement_gate", "source": e["source"],
             "target": e["target"]},
            lambda: fn(client, e, glossary[e["source"]],
                       glossary[e["target"]], **extra)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── blind gate: co-parent independence (the God-test, both polarities) ───────

COPARENT_GATE_SYSTEM = """\
You will be given an OUTCOME claim from a fictional world and several
claims the case puts forward as its CAUSES — its co-parents (arrows run
from cause to effect: each is a condition, act, or event acting on the
outcome). The case treats the causes as INDEPENDENT: with the outcome
left unsettled, learning that one cause holds should not change your
expectation about whether the others do — their only intended connection
is that they act on the same outcome.

There are exactly TWO failure modes, and both require you to NAME the shared
thing concretely — either in the claims' own wording, or (failure mode 2
only) as the specific unstated state or act both claims stem from: one
man's plan, one storm, one shortage, one act of tampering. A vague "they
could share a common cause" or "one conspirator could arrange both" does
not count — if you cannot name the shared thing specifically, the set
passes:

1. A shared epistemic WARRANT: the same named expert, witness, or team
   vouching twice; the same instrument or test behind two results; the same
   named institution's record-keeping being the sole warrant for several
   claims (e.g. every claim is a different piece of the royal treasury's own
   paperwork, which one treasury insider could fabricate wholesale).

2. A shared EVENT, CONDITION, or MECHANISM in the world: the claims sit on
   ONE causal chain, or stem from ONE shared occurrence, decision, or
   condition, rather than being parallel causes. The operative test — run
   it for EVERY pair of co-parents, not just pairs with overlapping
   wording, and with the outcome left UNSETTLED (the case never
   conditions on its truth or falsity): would learning that one co-parent
   holds, on its own, sharply shift your expectation that the other does
   through anything BESIDES the outcome's own assertion? If yes, the pair
   is correlated by something other than the outcome — name it, and the
   set fails. The shapes this takes:
     - CHAIN LINKS: one claim asserts a condition or event and a co-parent
       describes that same thing's cause, mechanism, component, or
       consequence. (Example shape: co-parent A "the shortage was the
       product of a coordinated squeeze"; co-parent B "foreign merchants
       coordinated a restriction of shipments" — B is the mechanism of
       A's squeeze, so whoever ran the squeeze, B true makes A
       near-certain. Likewise "a late frost struck the valley in April"
       and "the orchard's blossom was killed in April": the frost is the
       blossom-kill's cause — one factor stated at two points on its own
       path.)
     - ENTAILED CONSEQUENCES at a fixed lag: one co-parent's asserted
       events fix — by arithmetic or a known biological, seasonal, or
       procedural constant — the date, count, or content of what another
       co-parent asserts (a conception season entails the birth month; a
       harvest date entails the pressing date). The second is downstream
       of the first co-parent's events, not a second cause.
     - TWO FACETS OF ONE CONDITION: two claims that are the same
       underlying state, shortage, decision, or act described from
       different sides (a levy that left the mint short of bullion and
       the mint's stocks falling below quota; a key sold to a fence and a
       duplicate key circulating among fences). Different wording and
       different actors on paper defeat failure mode 1, NOT this one —
       what is shared is the condition itself.
     - DERIVED QUANTITIES: one co-parent's measured value is computed from,
       a component of, or arithmetically entailed by another co-parent's
       measured value (a concentration and the volume it is diluted in; a
       total and one of its addends) — one condition wearing two labels.
     - ONE ACTOR'S SINGLE DISPOSITION: several decisions, acts, or
       accommodations by one person or institution that all flow from
       one underlying intention or assessment (a steward who both waived
       the toll and dismissed the watch and altered the ledger, if one
       plan drives all three) — one cause wearing several hats.

   SCOPE LIMIT on failure mode 2 — the shared thing must be something
   OTHER than the outcome itself. Every co-parent acts ON the outcome, so
   several different causes that each, separately, make the same outcome
   more or less likely (a motive, an opportunity, a lapsed safeguard) are
   the INTENDED parallel causes, not one chain. The line to draw: name
   the correlation's carrier. If it is exactly the outcome's own
   assertion, the set passes. If it is anything narrower or different —
   an intermediate event, a shared underlying condition, an upstream act
   standing behind two of the causes, or one co-parent's own asserted
   occurrence — the set fails, and the note must name that carrier.
   (Outcome "the hybrids are sterile" with co-parents naming a chromosome
   mismatch and a hormone deficiency passes only if the two connect
   solely through sterility itself; if both stem from one testis's failed
   development, that condition — not sterility — is the carrier, and the
   set fails.)

Do NOT report a failure for:
  - claims that merely act on the same outcome as different causes —
    including several independent conditions, acts, or events that each
    push it the same way — that is exactly what the case intends;
  - generic hypotheticals ("a sufficiently determined conspirator could
    have arranged all of these", "records can be fabricated") with no
    specific shared actor or mechanism named in the claims themselves;
  - thematic overlap, a shared setting, or a shared time period without a
    shared epistemic warrant or a shared causal chain.

A failure is a relationship BETWEEN CO-PARENTS: `offending` must list at
least TWO cause-claim ids, and the outcome is never a valid entry — a
dependency you can only state as "this claim overlaps the outcome" is the
intended design, not a failure. A dependent verdict that cannot name two
co-parent ids will be discarded.

If a failure exists, report independent = false with the offending ids and
the one-line note naming the shared warrant, event, or mechanism. Fill EVERY
field of the structured output: reasoning (brief), independent (true or
false), offending (a list of ids, empty when independent), and note."""


def check_coparents(client, target_id, target_prop, sources,
                   exempt_pairs=frozenset()):
    """One multi-parent target, decided by `majority`. `sources` is
    {node_id: proposition}. Returns None on pass, else a failure dict —
    advisory when the majority did not confirm the flag. `exempt_pairs`
    (frozensets of two source ids) are pairs whose correlation the graph
    itself encodes (see `licensed_coparent_pairs`): the judge is told
    about them, and a dependent vote is counted only for the UNLICENSED
    pairs it names — a vote naming nothing but licensed pairs counts as
    independent. A dependent vote that cannot NAME >= 2
    valid co-parent ids is a misapplication (e.g. flagging the target
    itself) and counts as an independent vote."""
    exempt = {frozenset(p) for p in exempt_pairs}
    lines = ([f'Outcome claim: "{target_prop}"', "",
              "Cause claims (each acts on the outcome):"]
             + [f'  - {nid}: "{p}"' for nid, p in sources.items()])
    if exempt:
        lines += ["", "Pairs ALREADY LINKED by the case's own causal "
                  "structure (one is a cause of the other, or both stem "
                  "from a shared upstream cause) — their correlation is "
                  "modelled and must NOT be reported; judge the other pairs:"]
        lines += [f"  - {a} & {b}" for a, b in
                  sorted(tuple(sorted(p)) for p in exempt)]
    user = "\n".join(lines)

    def _unlicensed(ids):
        """Ids taking part in at least one named pair that is NOT licensed."""
        keep = set()
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if frozenset((a, b)) not in exempt:
                    keep.update((a, b))
        return [i for i in ids if i in keep]

    def _vote(_i):
        v = client.structured(kind="qc_coparents",
                              schema=IndependenceVerdict,
                              system=COPARENT_GATE_SYSTEM, user=user)
        off = [i for i in v.offending if i in sources]
        off = _unlicensed(off) if exempt else off
        if v.independent or len(off) < 2:
            return None
        return (off, v.note)

    confirmed, _u, raw = majority(_vote, lambda r: {"dependent"} if r else set())
    if raw[0] is None:
        return None
    dep = [r for r in raw if r is not None]
    offending = _agreed_ids([off for off, _ in dep])
    out = {"check": "coparent_gate", "target": target_id,
           "offending": offending,
           "offending_texts": {i: sources[i] for i in offending},
           "votes": {"dependent": len(dep), "independent": len(raw) - len(dep)},
           "note": raw[0][1] or
           "judge found a shared factor between co-parent channels"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"single-judgment flag NOT confirmed ({out['note']}) "
                        f"— advisory only"}
    return {**out, "confirmed": True}


def _agreed_ids(named):
    """`named`: the id lists of the dependent judgments. The ids at least
    two of them named (when they make a pair), else every id any named."""
    if len(named) == 1:
        return sorted(set(named[0]))
    counts = {}
    for ids in named:
        for i in set(ids):
            counts[i] = counts.get(i, 0) + 1
    agreed = sorted(i for i, n in counts.items() if n >= 2)
    return agreed if len(agreed) >= 2 else sorted(counts)


def multi_parent_targets(graph):
    """{target_id: [source ids]} for every node fed by >= 2 causal edges
    and/or conjunction members."""
    parents = {}
    for e in graph["edges"]:
        parents.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        parents.setdefault(c["target"], []).extend(c["sources"])
    return {t: ss for t, ss in parents.items() if len(ss) >= 2}


def licensed_coparent_pairs(graph):
    """{target: {frozenset((a, b)), ...}} — for each multi-parent target, the
    source pairs whose correlation the graph ITSELF encodes and the co-parent
    gate must therefore not flag: pairs connected by a directed path (over
    every link, constitutive links included — a part and its whole are
    designed to be close) or sharing
    upstream evidence (a common ancestor). This is the same geometry rule
    `prop_variety` and the cluster gate's geometry apply (see
    `_evidence_geometry`). On a polytree it is empty; on loopy benchmark
    graphs it is most of what the gate used to flag — e.g. sources A and B
    of target T with an edge A -> B are a chain through T's evidence, not
    two parallel channels, and a judge applying the marginal test to them
    will (correctly, but irrelevantly) find them correlated."""
    ids = {e["source"] for e in graph["edges"]} | {e["target"] for e in graph["edges"]}
    for c in graph.get("conjunctions") or []:
        ids.update(c["sources"])
        ids.add(c["target"])
    props = {i: "" for i in ids}
    _links, reach, anc, _conj = _evidence_geometry(props, graph)
    out = {}
    for t, ss in multi_parent_targets(graph).items():
        lic = set()
        ss = sorted(set(ss))
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                if (b in reach.get(a, set()) or a in reach.get(b, set())
                        or (anc.get(a, set()) & anc.get(b, set()))):
                    lic.add(frozenset((a, b)))
        if lic:
            out[t] = lic
    return out


def coparent_sets(graph):
    """The sets the co-parent gate examines: multi_parent_targets MINUS each
    target's conjunction members, MINUS any set whose every source pair is
    structurally licensed (see `licensed_coparent_pairs`) — a set with no
    unlicensed pair has nothing left for the gate to judge. NoisyAnd
    antecedents are deliberately co-dependent parts of ONE deduction rule —
    the independent-channels rubric does not apply to them. (The blurb-level
    source-variety net keeps the full sets: conjunction members' PRIORS are
    separate revealable claims whose attestations must still be
    independent.)"""
    conj_members = {}
    for c in graph.get("conjunctions") or []:
        conj_members.setdefault(c["target"], set()).update(c["sources"])
    licensed = licensed_coparent_pairs(graph)
    out = {}
    for t, ss in multi_parent_targets(graph).items():
        keep = [s for s in ss if s not in conj_members.get(t, ())]
        if len(keep) < 2:
            continue
        lic = licensed.get(t, set())
        pairs = {frozenset((a, b)) for i, a in enumerate(keep)
                 for b in keep[i + 1:]}
        if pairs and pairs <= lic:
            continue
        out[t] = keep
    return out


def run_coparent_gate(client, graph, glossary, workers, only=None,
                     prime=True):
    jobs = {}
    licensed = licensed_coparent_pairs(graph)
    for t, ss in coparent_sets(graph).items():
        if only is not None and t not in only:
            continue
        if t not in glossary or any(s not in glossary for s in ss):
            continue
        jobs[t] = (lambda t=t, ss=ss, ex=licensed.get(t, set()): _guard(
            {"check": "coparent_gate", "target": t, "offending": []},
            lambda: check_coparents(client, t, glossary[t],
                                   {s: glossary[s] for s in ss},
                                   exempt_pairs=ex)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── blind gate: gate families (source x gates at the gated edge) ──────────
# In the target's CPT a gate on the S -> T edge is a co-parent of T with
# S: the family {S} + gates must be MARGINALLY independent (they interact
# only once T is conditioned on). The co-parent gate never sees the family
# as such, and the anchor nets deliberately exempt its pairs
# (`gate_head_pairs`: the gate must engage the gated inference's
# machinery, so surface overlap is sanctioned). This gate is the judged
# check those exemptions defer to.

GATE_FAMILY_SYSTEM = """\
You will be given one causal link from a fictional case — a claim (the
SOURCE, a cause) put forward as acting on an outcome (the TARGET); arrows
run from cause to effect — plus one or more GATE claims. A gate argues
neither for nor against either endpoint: it CHANGES the link itself,
describing a condition under which the cause's influence on the outcome
is switched off, weakened, strengthened or reversed while the gate holds
— each claim below says which.

The case treats the source claim and each gate claim as INDEPENDENT:
learning that one of them holds should not, on its own, change your
expectation that another does. Their only intended connection is the
link — each bears on how the cause's influence on the outcome carries.

SANCTIONED OVERLAP — never report it: a gate acts on ONE specific link
and cannot do so without naming that link's own machinery. Sharing the
link's setting, occasion, arrangement, procedure, or session with the
source claim is the intended design, not a dependence.

The operative test — run it for every pair (the source with each gate,
and gates with each other), with it left UNSETTLED how the link carries
(the case never conditions on that): would learning that one claim
holds, on its own, sharply shift your expectation that the other holds,
through anything BESIDES its bearing on how the link carries? If yes,
NAME the carrier concretely. The shapes this takes:
  - one claim asserts, entails, presupposes, or contradicts the OTHER
    CLAIM'S OWN ASSERTED FACT (not merely its setting): if the gate can
    only be true when the source claim is true (or only when it is
    false), the two rise and fall together;
  - a shared epistemic WARRANT: the same named record, witness, expert,
    or institution's paperwork vouching for both claims' truth;
  - one causal chain or occurrence in the world that makes both claims
    true (or false) together — one claim describes the other's cause,
    mechanism, component, or consequence.

Also check: in the absence of the source claim, the gate ALONE must not
make the cause itself more or less likely to hold. Changing the link
leaves the cause exactly as likely as before; a gate that by itself makes
the cause more (or less) expected is dependent. (The example pair below
is a switch-off gate; the same test applies to a gate that weakens,
strengthens or reverses the link.)
  BAD:  source "the mill's night watch was stood down for the fever
        season" (a cause acting on "the strongroom was entered"); a gate
        "the mill had been shuttered and emptied before the fever
        season." An emptied mill needs no watch — the gate alone already
        makes the stand-down expected. Dependent.
  GOOD: gate "the strongroom corridor lay outside the beat the mill's
        night watch patrolled." Whether the watch was stood down stops
        mattering to an entry, so the link is switched off; the gate says
        nothing about entry itself, and bears not at all on whether the
        watch was stood down. Independent.

A vague "they concern the same event" does not count — the link's own
event IS the shared subject by design. If you cannot name a carrier
other than the link's operation, the family passes.

A failure is a relationship BETWEEN the listed claims: `offending` must
name at least TWO of the listed claim ids.

Fill EVERY field of the structured output: reasoning (brief), independent
(true or false), offending (a list of ids, empty when independent), and
note (one line naming the carrier)."""


def gate_family_system(effects=None):
    """The gate-family prompt; `effects` ({gate id: effect}) is accepted
    for the caller's convenience — the prompt covers every effect, and the
    user message names each gate's."""
    return GATE_FAMILY_SYSTEM


def check_gate_family(client, edge, src_prop, tgt_prop, sources,
                      effects=None):
    """One gate family — the gated edge's source plus its gate node(s) —
    decided by `majority` (unconfirmed: advisory), as `check_coparents`. `edge` is the (source,
    target) key; `sources` is {node_id: proposition} for the source and
    every gate node; `effects` {gate id: effect} labels 1.x gates by
    what they do (gate_family_system). Returns None on pass, else a
    failure dict. A dependent vote that cannot name >= 2 listed ids is a
    misapplication and counts as an independent vote."""
    s_id = edge[0]
    effects = effects or {}
    user = "\n".join(
        [f'The gated causal link: the claim {src_prop!r} is put '
         f'forward as a cause acting on {tgt_prop!r}.', "",
         "Claims to judge:"]
        + [f'  - {nid}: "{p}"'
           + ("   (the link's source claim — the cause)" if nid == s_id
              else gating.judge_role(effects.get(nid)))
           for nid, p in sources.items()])
    system = gate_family_system(effects)

    def _vote(_i):
        v = client.structured(kind="qc_gate_family",
                              schema=IndependenceVerdict,
                              system=system, user=user)
        off = [i for i in v.offending if i in sources]
        if v.independent or len(off) < 2:
            return None
        return off, v.note

    confirmed, _u, raw = majority(_vote, lambda r: {"dependent"} if r else set())
    if raw[0] is None:
        return None
    dep = [r for r in raw if r is not None]
    offending = _agreed_ids([off for off, _ in dep])
    out = {"check": "gate_family_gate", "edge": list(edge),
           "offending": offending,
           "offending_texts": {i: sources[i] for i in offending},
           "votes": {"dependent": len(dep), "independent": len(raw) - len(dep)},
           "note": raw[0][1] or "judge found the gate node correlated with "
                                "the gated edge's source"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"single-judgment flag NOT confirmed ({out['note']}) "
                        f"— advisory only"}
    return {**out, "confirmed": True}


def run_gate_family_gate(client, graph, glossary, workers, only=None,
                      prime=True):
    """The judged pass over `gate_families`. Returns (list of edge
    keys checked, failures). `only` restricts to the given (source,
    target) keys."""
    jobs = {}
    for key, ucs in gate_families(graph).items():
        if only is not None and key not in only:
            continue
        s, t = key
        members = [s, *ucs]
        if t not in glossary or any(m not in glossary for m in members):
            continue
        effects = {uc: gating.effect_of(graph, uc, s, t) for uc in ucs}
        jobs[key] = (lambda key=key, members=members, effects=effects: _guard(
            {"check": "gate_family_gate", "edge": list(key), "offending": []},
            lambda: check_gate_family(
                client, key, glossary[key[0]], glossary[key[1]],
                {m: glossary[m] for m in members}, effects=effects)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── the pairwise coupling judge (the cluster gate's confirmer) ─────────────
# A pair of propositions in DIFFERENT strands whose content couples them
# directly — contradiction, entailment, a shared instrument or unstated
# condition — so that revealing one moves a reader's implicit prior on the
# other through a channel the graph does not model. The cluster gate screens
# every cross-strand pair a strand pair at a time; a pair its screen flags
# is confirmed here, best-of-N. (A standalone coupling gate over a lexical
# pre-filter ran alongside until 2026-10-16: it never found a candidate —
# the writers' variety rules keep claims from sharing wording — and was
# removed; unconnected pairs within one strand are the whole-case review's.)

COUPLING_GATE_SYSTEM = """\
You will be given two claims from one fictional case, drawn from two
DIFFERENT causal strands (arrows in the case run from cause to effect),
plus the single claim where those strands meet — the outcome both strands
eventually act on, their only intended connection. The case treats the
two claims as mutually uninformative except through that meeting claim:
revealed on its own, each claim should tell a reader nothing about whether
the other holds.

The operative test — run it with the meeting claim left UNSETTLED (the
case never conditions on its truth or falsity): would learning that claim
A holds, on its own, shift your expectation that claim B does through
anything BESIDES the case's own causal channel (A acting on the meeting
claim, which B also acts on)? If yes, the pair is coupled by something
other than the meeting claim. NAME that carrier concretely. The shapes
this takes:
  - CONTRADICTION or mutual exclusion: the two claims cannot comfortably
    both hold (or one entails the other cannot), more strongly than the
    meeting claim alone explains.
  - ENTAILMENT or subsumption: one claim is a general statement whose
    scope covers the other, or asserts a fact that arithmetically or
    logically fixes part of the other.
  - SHARED WARRANT across strands: the same named instrument, expert,
    record system, or institution is vouching in both claims — one
    calibration, one insider, one archive vouching twice.
  - ONE ACTOR IN BOTH: the same person, office or body acts in both
    claims — named in one, and in the other acting on something that
    plainly falls within that actor's stated remit (an agent retained for
    "all the firm's shipping", and the bills of lading the other claim's
    cargo travelled on).
  - ONE DECIDES THE OTHER: one claim's fact settles which rule, category
    or standard the other claim's fact falls under, or whether it applies
    at all (a record that a cargo was perishable, and the customs schedule
    the other claim says its duty was charged under).
  - SHARED CONDITION: both claims state or plainly imply one and the
    same occurrence or state — name the words in EACH claim that carry it.
    A condition you must supply yourself to connect them (a prosperous
    year, the size of the population, the state of the local economy) is
    the case's setting, not a carrier.
  - TEMPORAL MECHANISM: both claims report dated events, and the earlier
    one plausibly produces, enables, or constrains the later one — a
    causal path through time the case does not model.

Do NOT report coupling for:
  - tension or support that runs ENTIRELY through the meeting claim (or
    the case's central question): causes for and against one outcome are
    supposed to pull in opposite directions — that connection's only
    carrier is the meeting claim itself, which is the intended design;
  - a shared setting, era, or topic (the case's furniture), or two claims
    that merely involve the same KIND of factor on different facts;
  - two claims using the same general word, scope word or unit ("every",
    "all", a season, a year) about different things: shared wording is not
    shared information;
  - two dated events with no plausible causal or evidential path between
    them — coincidence of era or season is furniture, not a mechanism;
  - generic hypotheticals ("one forger could have faked both") with no
    specific shared actor, instrument, or mechanism.

Then say how far learning that A holds would move a careful reader's
expectation of B through that carrier: "none", "slight" (a reader might
nudge it) or "clear" (a reader would plainly expect B more, or less). Only
a CLEAR shift counts: answer coupled = true only with shift = "clear".

A coupled verdict that cannot name a specific carrier will be discarded —
if you cannot name it, answer coupled = false. Fill EVERY field of the
structured output: reasoning (brief), coupled (true or false), shift
(none, slight or clear), carrier (the named shared thing, empty when not
coupled), and note (one line)."""

# The two framings of a judged pair (ruling 2026-10-08, side-aware
# framings). Over the full DAG a cause of the hypothesis and an effect of
# it, or two of its effects, are never judged (their dependence through
# the hypothesis is modelled), so a candidate pair either shares an
# outcome both strands act on — the default text above — or nothing joins
# them at all: two claims the case treats as UNRELATED.
_COUPLING_MEET_LEGACY = (
    "plus the single claim where those strands meet — the outcome both strands\n"
    "eventually act on, their only intended connection. The case treats the\n"
    "two claims as mutually uninformative except through that meeting claim:\n"
    "revealed on its own, each claim should tell a reader nothing about whether\n"
    "the other holds.")
assert _COUPLING_MEET_LEGACY in COUPLING_GATE_SYSTEM
_COUPLING_TEST_LEGACY = (
    "The operative test — run it with the meeting claim left UNSETTLED (the\n"
    "case never conditions on its truth or falsity): would learning that claim\n"
    "A holds, on its own, shift your expectation that claim B does through\n"
    "anything BESIDES the case's own causal channel (A acting on the meeting\n"
    "claim, which B also acts on)? If yes, the pair is coupled by something\n"
    "other than the meeting claim. NAME that carrier concretely.")
assert _COUPLING_TEST_LEGACY in COUPLING_GATE_SYSTEM
_COUPLING_MEET_UNRELATED = (
    "with NO claim joining them: no causal path runs between the two, they\n"
    "share no cause, and neither acts on an outcome the other acts on — the\n"
    "case treats them as UNRELATED. Revealed on its own, each claim should\n"
    "tell a reader nothing about whether the other holds.")
_COUPLING_TEST_UNRELATED = (
    "The operative test: would learning that claim A holds, on its own, shift\n"
    "your expectation that claim B does — through anything at all beyond the\n"
    "case's central question? If yes, the pair is coupled. NAME that carrier\n"
    "concretely.")


def coupling_system(relation="shared_outcome"):
    """The coupling-gate prompt for a pair's relation: "shared_outcome"
    (the strands meet at a claim both act on) or "unrelated" (nothing
    joins them)."""
    if relation == "shared_outcome":
        return COUPLING_GATE_SYSTEM
    if relation != "unrelated":
        raise ValueError(f"unknown pair relation {relation!r}")
    return (COUPLING_GATE_SYSTEM
            .replace(_COUPLING_MEET_LEGACY, _COUPLING_MEET_UNRELATED)
            .replace(_COUPLING_TEST_LEGACY, _COUPLING_TEST_UNRELATED))


def check_coupling(client, a_id, a_prop, b_id, b_prop, meet_prop):
    """One cross-strand pair the cluster screen flagged, judged ONCE — the
    screen's flag is the first judgment, this the confirmation (as
    `_then_confirm`). `meet_prop` is the claim
    both strands act on, or None when nothing joins the pair (the
    "unrelated" framing). Returns None on pass, else a failure dict. A
    coupled vote that cannot name a carrier is a misapplication and counts
    as an uncoupled vote, and so does one whose shift is not "clear"."""
    lines = [f'Claim A: "{a_prop}"', f'Claim B: "{b_prop}"', ""]
    if meet_prop:
        lines.append(f'The claim where their strands meet: "{meet_prop}"')
        system = coupling_system("shared_outcome")
    else:
        lines.append("No claim of the case joins these two.")
        system = coupling_system("unrelated")
    user = "\n".join(lines)

    def _vote(_i):
        v = client.structured(kind="qc_coupling", schema=CouplingVerdict,
                              system=system, user=user)
        if (not v.coupled or not (v.carrier or "").strip()
                or (v.shift or "").strip().lower() != "clear"):
            return None
        return (v.carrier.strip(), v.note)

    found = _vote(0)
    if found is None:
        return None
    return {"check": "coupling_gate", "nodes": [a_id, b_id],
            "texts": {a_id: a_prop, b_id: b_prop},
            "carrier": found[0],
            "note": found[1] or f"judge found the pair coupled through "
                                f"{found[0]}"}


# ── blind gate: cluster pairs (cross-strand screen, anchor-free) ───────────
# The anchor pre-filter cannot see couplings carried by latent semantics
# (one actor's assessment, a physical chain, a shared unstated state) —
# blind-confirmed misses: seed130's Ardmore pairs, seed840's cement/
# pore-throat pair. NLI entailment probes do not separate them either
# (2026-08-27: 0/6 recall; couplings are probabilistic, not entailment).
# So the general case runs as judged SCREENS at STRAND-pair granularity:
# one recall-oriented call per pair of strands, dumping both clusters'
# claims with the meeting claim explicitly undecided; every flagged
# cross-cluster node pair is then confirmed by the best-of-N
# `check_coupling` before it becomes a failure. Stage-1 audit residuals
# ride along as hints. O(strand-pairs) per graph, ~one extra gate's cost.

STRAND_SCREEN_SYSTEM = """\
You will be given two CLUSTERS of claims from one fictional case, drawn
from two causal strands the case treats as INDEPENDENT (arrows run from
cause to effect), plus the claim where the strands meet — the outcome
both eventually act on. With the meeting claim left UNDECIDED (the case
never conditions on its truth or falsity), the clusters must be mutually
uninformative: learning that any claim in one cluster holds should not
shift your expectation about any claim in the other.

Screen every cross-cluster pair for a violation. The carriers to look
for:
  - a shared WARRANT: the same named record, instrument, institution, or
    person vouching in both clusters;
  - ONE ACTOR'S DISCRETION: both claims read decisions of one person or
    institution — its enforcement actions, accommodations, approvals —
    which all flow from that actor's single underlying assessment;
  - a CAUSAL or ARITHMETIC chain: one claim's fact produces, constrains,
    or is computed from the other's;
  - ONE DECIDES THE OTHER: one claim's fact settles which rule, category
    or standard the other's fact falls under, or whether it applies;
  - a SHARED CONDITION: both claims state or plainly imply one and the
    same occurrence or state — in the words of EACH claim. A condition
    you would supply yourself to connect them (a prosperous year, the size
    of the population, the state of the local economy) is the case's
    setting, not a carrier.
Mere shared setting or subject matter is the case's furniture, and so is
shared wording: the same general word, scope word or unit ("every", "all",
a season, a year) used of different things carries no information. Name
the carrier concretely or do not flag the pair, and flag it only when
learning one claim would CLEARLY move a careful reader's expectation of
the other. This is a SCREEN: flag every
pair you genuinely suspect (each flagged pair gets an independent
confirming judgment afterwards), but a pair whose only connection runs
through the meeting claim itself must not be flagged.

Each claim is tagged with its place relative to the meeting claim:
UPSTREAM (a cause acting on it), DOWNSTREAM (an effect it produces) or
ASIDE (a co-cause of one of its effects, or a side-outcome of one of its
causes — no path through it). Some connections are the case's own
design and must never be flagged: an UPSTREAM claim and a DOWNSTREAM
claim are joined THROUGH the meeting claim (the cause acts on it, it
produces the effect); two DOWNSTREAM claims share it as a common cause;
two UPSTREAM claims connect only by acting on it. Flag only a carrier
BEYOND those designed connections — a shared warrant, one actor's
discretion, a causal or arithmetic chain between the claims' own facts, a
shared condition both claims state or plainly imply.

Return `coupled`: one entry per suspected pair — `a` (a claim id from
the FIRST cluster), `b` (a claim id from the SECOND cluster), and the
`carrier` named in one line. Empty list when the clusters are clean.
Brief reasoning first."""


_SIDE_TAG = {"cause": "UPSTREAM", "effect": "DOWNSTREAM", "aside": "ASIDE"}


def check_strand_pair(client, key, a_props, b_props, meet_prop, hint=None,
                      sides=None):
    """One strand-pair SCREEN (single recall-oriented call — flagged
    pairs are confirmed separately). `key` = (label_a, label_b);
    `a_props`/`b_props` are {node_id: proposition}; `sides` maps node id
    -> "cause" | "effect" | "aside" relative to the meeting claim (see
    `PairGeometry.side`), shown as a tag on each claim. Returns the
    flagged (a, b, carrier) triples, filtered to valid cross-cluster ids."""
    sides = sides or {}

    def _row(nid, p):
        tag = _SIDE_TAG.get(sides.get(nid))
        return f'  - {nid}{f" [{tag}]" if tag else ""}: "{p}"'

    lines = []
    if hint:
        lines += [f"The case's own planner suspected these strands "
                  f"overlap: {hint}", ""]
    lines += [f"FIRST cluster [{key[0]}]:"]
    lines += [_row(nid, p) for nid, p in sorted(a_props.items())]
    lines += ["", f"SECOND cluster [{key[1]}]:"]
    lines += [_row(nid, p) for nid, p in sorted(b_props.items())]
    lines += ["", f'The claim where the strands meet: "{meet_prop}"']
    v = client.structured(kind="qc_cluster", schema=StrandScreen,
                          system=STRAND_SCREEN_SYSTEM,
                          user="\n".join(lines))
    return [(c.a, c.b, c.carrier.strip()) for c in v.coupled
            if c.a in a_props and c.b in b_props and c.carrier.strip()]


def _confirm_screen_flag(client, a, a_prop, b, b_prop, meet_prop):
    """The cluster screen's flag on (a, b) is judgment 1 of `majority`;
    `check_coupling` is judgment 2 and, on a split, 3. Unconfirmed: an
    advisory finding."""
    for i in (1, 2):
        f = check_coupling(client, a, a_prop, b, b_prop, meet_prop)
        if f:
            return {**f, "confirmed": True,
                    "votes": {"coupled": 2, "uncoupled": i - 1}}
    return {"check": "coupling_gate", "nodes": [a, b],
            "texts": {a: a_prop, b: b_prop}, "advisory": True,
            "votes": {"coupled": 1, "uncoupled": 2},
            "note": "the screen's flag was NOT confirmed (two further "
                    "judgments named no carrier) — advisory only"}


def run_cluster_gate(client, pairs, glossary, workers, only=None,
                     prime=True, geometry=None):
    """The judged pass over prepared strand pairs. `pairs` is a list of
    {"key": (label_a, label_b), "a": {nid: prop}, "b": {nid: prop},
    "meet": prop, "hint": str|None, "sides": {nid: side}} (built by the
    pipeline from the strand map). Screens run one call per strand pair;
    screen-flagged node pairs are then decided by `majority`, the screen's
    flag being the first judgment (`_confirm_screen_flag`) — unless
    `geometry` (a `PairGeometry`) says the pair's dependence is already
    modelled (a cross-strand edge, a shared
    ancestor such as the hypothesis, co-parents of one target), in which
    case the flag is dropped: the screen saw a designed connection. The
    confirmation is framed by the pair's own meet (the nearest node both
    reach, else "unrelated"), not the strands' meet. A flag on a gate
    strand x its own host branch (`host_pair`) whose host-side claim is
    one of the gated link's two ends (`gated`) is advisory for now — the
    gate engages that link's mechanism by design, so a rewrite cannot clear
    it — recorded from the screen alone, with no confirmation calls; a flag
    on any other host-branch claim is decided like every other flag.
    Returns (list of strand-pair keys checked, coupling-style failures
    carrying a `strands` field)."""
    jobs = {}
    by_key = {}
    for sp in pairs:
        key = tuple(sp["key"])
        if only is not None and key not in only:
            continue
        by_key[key] = sp
        jobs[key] = (lambda sp=sp, key=key: _guard(
            {"check": "cluster_gate", "strands": list(key), "nodes": []},
            lambda: check_strand_pair(client, key, sp["a"], sp["b"],
                                      sp["meet"], hint=sp.get("hint"),
                                      sides=sp.get("sides"))))
    res = _pmap(jobs, workers, prime=prime)
    failures, checked = [], []
    flagged = {}
    for key, r in res.items():
        if isinstance(r, dict) and r.get("kind") == "gate_error":
            failures.append(r)
            continue
        checked.append(key)
        for a, b, carrier in (r or []):
            if geometry is not None and geometry.exempt(a, b):
                continue                  # a designed connection, not a leak
            flagged.setdefault((a, b), (key, carrier))
    cjobs = {}
    for (a, b), (key, carrier) in flagged.items():
        sp = by_key[key]
        host_node = a if sp.get("host_side") == "a" else b
        if sp.get("host_pair") and host_node in (sp.get("gated") or ()):
            failures.append({
                "check": "cluster_gate", "strands": list(key),
                "nodes": [a, b], "texts": {a: glossary[a], b: glossary[b]},
                "screen_carrier": carrier, "advisory": True, "host_pair": True,
                "note": f"gate strand x its host branch, on the gated link's "
                        f"end {host_node}: the gate engages that link's "
                        f"mechanism by design — advisory for now, not "
                        f"confirmed or repaired"})
            continue
        meet = sp["meet"]
        if geometry is not None:
            m = geometry.meet(a, b)
            meet = glossary.get(m) if m else None
        cjobs[(a, b)] = (lambda a=a, b=b, key=key, meet=meet: _guard(
            {"check": "cluster_gate", "strands": list(key),
             "nodes": [a, b]},
            lambda: _confirm_screen_flag(client, a, glossary[a], b,
                                         glossary[b], meet)))
    cres = _pmap(cjobs, workers, prime=False)
    confirmed = []
    for (a, b), f in cres.items():
        if f:
            f["check"] = "cluster_gate"
            f["strands"] = list(flagged[(a, b)][0])
            f.setdefault("screen_carrier", flagged[(a, b)][1])
            (confirmed if f.get("confirmed") else failures).append(f)
    failures += merge_chain_flags(confirmed, geometry)
    return checked, failures


def merge_chain_flags(flags, geometry=None):
    """One condition, one flag: confirmed cross-strand flags that share a
    partner, on one strand pair, whose other claims lie on one chain (one
    an ancestor of the other, `geometry.anc`) are one defect — judged pair
    by pair, a condition is otherwise flagged once per claim along the
    chain. The flag on the most upstream claim stands, naming the others
    (`also_nodes`); the others are dropped. Repairing it changes the strand
    pair's texts, so the pair is screened again and anything still coupled
    is flagged afresh. Without `geometry`, nothing merges."""
    if geometry is None or len(flags) < 2:
        return list(flags)
    anc = geometry.anc

    def depth(f):
        return sum(len(anc.get(n, ())) for n in f["nodes"])

    flags = sorted(flags, key=depth)          # the most upstream first
    out, gone = [], set()
    for i, f in enumerate(flags):
        if i in gone:
            continue
        also, partner = [], None
        for j in range(i + 1, len(flags)):
            g = flags[j]
            if j in gone or set(g["strands"]) != set(f["strands"]):
                continue
            shared = set(f["nodes"]) & set(g["nodes"])
            if len(shared) != 1:
                continue
            (p,) = shared
            x = next(n for n in f["nodes"] if n != p)
            y = next(n for n in g["nodes"] if n != p)
            if x in anc.get(y, ()) or y in anc.get(x, ()):
                also.append(y)
                partner = p
                gone.add(j)
        if also:
            f = {**f, "also_nodes": sorted(also),
                 "note": (f"{f.get('note', '')} (one flag: the same condition was "
                          f"also found between {', '.join(sorted(also))} and "
                          f"{partner})").strip()}
        out.append(f)
    return out


# ── blind gate: a claim's observation on file vs its linked claims ─────────
# The virtual-evidence counterpart of the blurb gate (ruling 2026-10-08:
# under the factors semantics the blurb gates retire — a starting-credence
# blurb is a sourceless band stance — and this gate takes their place).
# The instrument reads on ITS claim only: an observation that cites,
# presupposes or is produced by a LINKED claim (a cause, an effect, a
# fellow part or the whole, a gate on one of its edges) re-correlates
# channels the graph treats as separate, and a reveal of the observation
# leaks the linked claim. Nor may it merely RE-ASSERT its own claim (team
# review 2026-10-13: v12's observation re-read the claim's own plate
# collection for the claim's own regularity) — the gate's second question,
# asked of every observation whether or not its claim has linked claims.

OBSERVATION_GATE_SYSTEM = """\
You are checking one OBSERVATION ON FILE from a fictional case file: the
report of the single instrument — record, test, log, witness, inspection,
measurement — that reads on one claim (quoted at the start of the entry).
Arrows in the case run from cause to effect. You are also given the
claims LINKED to that claim in the case: its causes, its effects, the
parts or whole of any definition it takes part in, and any side-condition
gating one of its links (a claim may have none).

Answer these questions. (Whether the report speaks to the rest of the
case only through its own claim is judged separately: it is not asked
here.)

1. Does the observation merely RE-ASSERT its own claim? The claim is the
state of the world; the observation must be an instrument's READING — a
named procedure, record or measurement and what it registered — that
would come out this way if the claim held and differently if not. Strip
the instrument wrapper ("a re-scan of … yields", "the log shows"): if
what remains says the claim's own content again in other words — its
condition, its quantity, its conclusion — it re-asserts the claim (true).
So does an observation that re-reads the very record the claim describes
and finds what the claim says that record shows. Naming the claim's
subject is NOT a re-assertion — every reading identifies what it reads
on; a reading that registers something the claim does not itself state
(a different quantity, a trace, a consequence) passes.

2. Does the observation merely DENY its own claim? Strip the instrument
wrapper the same way: if what remains is the claim's own content —
its condition, its quantity, its conclusion — NEGATED in other words, it
denies the claim (true): a verdict against the claim, not a reading of
it. Evidence AGAINST a claim is legitimate: a report may lower the
claim's odds, by any amount. A reading that counts against the claim —
however strongly, even one that leaves the claim close to impossible —
registers its OWN quantity, trace or consequence and is NOT a denial;
neither is a reading that supports the claim.

THE CASE ON FILE, after these instructions, lists every claim of the case
and every report on file with its source (who or what produced it). It
includes the entry under test (the message names it); questions 3 and 4
compare the entry with the case's OTHER claims and the OTHER reports.

3. Does the observation PRESUPPOSE or CONTRADICT another claim of the case
(linked or not)? It presupposes one when it takes for granted an object or
event that claim introduces (a ledger "examined" when another claim has the
ledger recovered); it contradicts one when both cannot be true as written (a
cellar "sealed and undisturbed" when another claim or report has a
party entering it). Sharing the setting is neither.

4. Is the observation's SOURCE, in substance, the source of another report
on file — the same people, crew, vessel, office, ledger or witness, even
under a different name or description ("the ferrymen" and "the Merrow
boat crews")? A different office of the same large institution is a
different source only when nothing ties the two reports together.

5. DIRECTION. Read the observation as stated, with its own claim — the
fact alone, as any reader would take it. Does it make the claim LIKELIER,
LESS LIKELY, or NEITHER (it says nothing either way about the claim)?
Judge only the direction, from what the observation shows; never how
strongly.

Fill EVERY field of the structured output: reasoning (brief),
restates_claim (true or false),
restated (the observation's words that re-assert the claim, quoted, empty
when false), denies_claim (true or false), denied (the observation's
words that deny the claim, quoted, empty when false), presupposes_other
(true or false), other_claim (that claim's id exactly as given, empty when
false), shared_source (true or false), source_of (the other report's
claim id exactly as given, empty when false), points ("likelier", "less
likely" or "neither"), points_why (one line), and note (one line)."""


def linked_claims(graph):
    """{node id: sorted ids of the claims linked to it} — the other end of
    every causal edge, the fellow members and target of every conjunction
    group, and for every gated edge the gate with both endpoints."""
    out = {}

    def _link(a, b):
        if a != b:
            out.setdefault(a, set()).add(b)
            out.setdefault(b, set()).add(a)

    for e in graph["edges"]:
        _link(e["source"], e["target"])
        for g in _edge_gates(e):
            _link(g, e["source"])
            _link(g, e["target"])
    for c in graph.get("conjunctions") or []:
        members = [*c["sources"], c["target"]]
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                _link(a, b)
    return {k: sorted(v) for k, v in out.items()}


def observation_case_system(case):
    """The observation gate's system prompt: its instructions, then THE CASE
    ON FILE — every claim and every report with its source (`case`:
    {"claims": {id: proposition}, "reports": [{"claim", "source",
    "observation"}]}). The same for every entry of one sweep, so the whole
    case sits in the cached prompt prefix and only the entry under test
    and its linked claims change per call."""
    from .describe import quote
    lines = [OBSERVATION_GATE_SYSTEM, "", "THE CASE ON FILE", "",
             "The case's claims:"]
    lines += [f"  - {nid}: {quote(p)}" for nid, p in (case.get("claims") or {}).items()]
    lines += ["", "The reports on file:"]
    lines += ([f'  - [{r["claim"]}] source: {r.get("source") or "(not stated)"}'
               f' — {r.get("observation", "")}' for r in case.get("reports") or []]
              or ["  (none)"])
    return "\n".join(lines)


#: SCREENING OFF, the focused judge (2026-10-29). As one question of six
#: in the observation judgment it caught 1 of the 5 reports two s145
#: reviews found bearing beyond their claims (opus-29-oct; Pier 9's
#: molasses certificate passed as speaking "only through n13"); asked
#: alone, under both suppositions, with the question in dispute named, 3
#: and a partial.
SCREENING_SYSTEM = """\
You are checking one REPORT ON FILE from a fictional case file. A report is
evidence about ONE claim — its own claim, named in the request. The case's
probability model lets a report move the rest of the case ONLY THROUGH that
claim: once its own claim is settled — known true, or known false — the
report must tell a reader nothing more about anything else.

Do this twice. First suppose the report's own claim is known TRUE; then
suppose it is known FALSE. Each time, read the report — its observation and
its source — as a careful juror would, and ask: does it STILL make any other
claim of the case likelier or less likely — above all THE QUESTION IN
DISPUTE? It does when what it shows is also about another claim's object,
event, quantity or people; when it shows a step of another claim's
mechanism; or when it reads as evidence for or against the question in
dispute by a route of its own — what it shows about the thing in dispute,
about the people in it, or about their conduct. It does NOT when it bears
on other claims only because its own claim is linked to them, nor when it
merely shares the case's setting, people or subject matter.

List every claim it still bears on (beyond): its id exactly as listed, the
supposition under which it does ("true", "false" or "both"), and one line
why. Empty when it bears on nothing beyond its own claim. When in doubt, do
not list. Brief reasoning first."""


def screening_case_system(case):
    """The screening judge's system prompt: its instructions, then THE CASE
    ON FILE with the question in dispute first (`case`["hypothesis"]), every
    other claim, and every report with its source — one prefix per sweep."""
    from .describe import quote
    claims, hyp = case.get("claims") or {}, case.get("hypothesis")
    lines = [SCREENING_SYSTEM, "", "THE CASE ON FILE", ""]
    if hyp in claims:
        lines += [f"The question in dispute — {hyp}: {quote(claims[hyp])}", ""]
    lines += ["The case's claims:"]
    lines += [f"  - {nid}: {quote(p)}" for nid, p in claims.items() if nid != hyp]
    lines += ["", "The reports on file:"]
    lines += ([f'  - [{r["claim"]}] source: {r.get("source") or "(not stated)"}'
               f' — {r.get("observation", "")}' for r in case.get("reports") or []]
              or ["  (none)"])
    return "\n".join(lines)


def check_screening(client, node_id, claim_prop, observation, known,
                    case=None, source=""):
    """Blind-judge whether one report still bears on another claim once its
    own is settled, either way (SCREENING_SYSTEM). `known`: the claim ids a
    finding may name. Each claim named is decided by `majority`. Returns
    (confirmed ids, ids the first judgment named, {id: why})."""
    from .describe import quote
    from .schemas import ScreeningVerdict
    user = "\n".join([f"THE REPORT UNDER TEST — on {node_id}: {quote(claim_prop)}",
                      f"its source: {source or '(not stated)'}",
                      f"its observation: {observation}"])
    system = screening_case_system(case or {})

    def flags(v):
        return {str(b.claim).strip() for b in getattr(v, "beyond", None) or []
                if str(b.claim).strip() in known}
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_screening", schema=ScreeningVerdict,
                                     system=system, user=user), flags)
    why = {}
    for v in vs:
        for b in getattr(v, "beyond", None) or []:
            c = str(b.claim).strip()
            if c in known and c not in why and str(b.why or "").strip():
                why[c] = (f"[if {node_id} is {b.when}] " if b.when else "") + str(b.why).strip()
    return confirmed, flags(vs[0]), why


#: a report whose own factor lies at least this band AGAINST its claim
#: (FACTOR_BINS index 5 = "dramatic") may read as all but ruling the claim
#: out: the observation gate's denial flag does not apply to it
DENIAL_OK_BAND = 5


def strong_against(factor):
    """True when a report's factor lowers its claim's odds by at least
    DENIAL_OK_BAND."""
    if factor is None or not 0 < float(factor) < 1:
        return False
    band = C.factor_band(factor)
    return band is not None and band >= DENIAL_OK_BAND


def check_observation(client, node_id, claim_prop, observation, linked,
                      case=None, source="", factor=None):
    """Blind-judge one observation against its claim's linked claims
    (`linked` = {id: proposition}, possibly empty), against its OWN claim
    (does it merely re-assert it, or deny it?), and against the WHOLE CASE
    (`case`: every claim and every report on file, the entry under test
    included — see observation_case_system) — does it presuppose or
    contradict another claim, does its source serve another report?
    Returns None on pass, else one failure whose `kind` is the first of
    "restates_claim", "denies_claim", "bears_beyond" (screening off: with
    its own claim known, the report still bears on another claim — the
    focused judge's, `check_screening`, one call beside this judgment),
    "presupposes_other", "shared_source" that holds; every verdict flag
    rides on the dict, so a failure on several routes every repair. Each
    flag is decided by `majority`; only confirmed flags ride on a repaired
    failure — unconfirmed, the failure is advisory. A report whose
    `factor` is dramatic or stronger against its claim (`strong_against`)
    is accepted even when it reads as a denial."""
    from .describe import quote
    from .schemas import ObservationIndependence
    case = case or {}
    lines = [f"THE ENTRY UNDER TEST — the report on {node_id}:",
             f"{quote(claim_prop)}: {observation}"]
    if source:
        lines.append(f"(its source: {source})")
    lines += ["", "The claims linked to it in the case:"]
    lines += ([f'  - {nid}: "{p}"' for nid, p in linked.items()]
              or ["  (none)"])
    system, user = observation_case_system(case), "\n".join(lines)
    known = (set(linked) | set(case.get("claims") or {})) - {node_id}
    other_reports = {r["claim"] for r in case.get("reports") or []} - {node_id}
    dramatic = strong_against(factor)
    # the direction the report's number gives it (None without a number)
    want = (None if factor is None or float(factor) == 1.0
            else "likelier" if float(factor) > 1 else "less likely")

    def points(v):
        p = " ".join(str(getattr(v, "points", "") or "").lower().replace("_", " ").split())
        return p if p in ("likelier", "less likely", "neither") else ""

    def flags(v):
        out = set()
        p = points(v)
        if want and p == "neither":
            out.add(("neutral",))
        elif want and p and p != want:
            out.add(("direction", p))
        if v.restates_claim:
            out.add("restates")
        if getattr(v, "denies_claim", False) and not dramatic:
            out.add("denies")
        other = str(getattr(v, "other_claim", "") or "").strip()
        if getattr(v, "presupposes_other", False) and other in known:
            out.add(("presup", other))
        src_of = str(getattr(v, "source_of", "") or "").strip()
        if getattr(v, "shared_source", False) and src_of in other_reports:
            out.add(("shared", src_of))
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_observation",
                                     schema=ObservationIndependence,
                                     system=system, user=user), flags)
    v = vs[0]
    s_conf, s_first, s_why = check_screening(client, node_id, claim_prop,
                                             observation, known, case=case,
                                             source=source)
    confirmed = confirmed | {("beyond", c) for c in s_conf}
    first = flags(v) | {("beyond", c) for c in s_first}
    if not first:
        return None
    on = confirmed or first          # what the finding reports
    restates = "restates" in on
    denies = "denies" in on
    direction = next((k[1] for k in on if isinstance(k, tuple) and k[0] == "direction"), "")
    neutral = ("neutral",) in on
    # the question in dispute first, of every claim the report reaches
    reach = sorted((k[1] for k in on if isinstance(k, tuple) and k[0] == "beyond"),
                   key=lambda c: (c != case.get("hypothesis"), c))
    beyond = reach[0] if reach else ""
    other = next((k[1] for k in on if isinstance(k, tuple) and k[0] == "presup"), "")
    src_of = next((k[1] for k in on if isinstance(k, tuple) and k[0] == "shared"), "")
    presup, shared = bool(other), bool(src_of)
    kind = ("restates_claim" if restates else
            "denies_claim" if denies else
            "direction_mismatch" if direction else
            "bears_beyond" if beyond else
            "presupposes_other" if presup else
            "shared_source" if shared else "reads_neutral")
    out = {"check": "observation_gate", "node": node_id,
           "observation": observation, "claim": claim_prop, "kind": kind,
           "bears_beyond": bool(beyond), "restates_claim": restates,
           "denies_claim": denies}
    if direction or neutral:
        out["points"] = direction or "neither"
        out["number_points"] = want
        out["points_why"] = next((str(x.points_why).strip() for x in vs
                                  if str(getattr(x, "points_why", "") or "").strip()), "")
    if direction:
        out["direction_mismatch"] = True
    if beyond:
        out["beyond_claim"] = beyond
        out["beyond_why"] = s_why.get(beyond, "")
        if len(reach) > 1:
            out["beyond_claims"] = reach
    if restates:
        out["restated"] = v.restated
    if denies:
        out["denied"] = v.denied
    out["presupposes_other"], out["shared_source"] = presup, shared
    if presup:
        out["other_claim"] = other
    if shared:
        out["source_of"] = src_of
    # the observation judgment's note speaks to its own questions only
    out["note"] = (v.note if kind != "bears_beyond" or flags(v) else "") or {
        "presupposes_other": f"the observation presupposes or contradicts "
                             f"claim {other}",
        "shared_source": f"the observation's source also produced the "
                         f"report on {src_of}",
        "restates_claim": "the observation re-asserts its own claim (an "
                          "instrument wrapper on the claim's content, not a "
                          "reading of it)",
        "denies_claim": "the observation denies its own claim (a verdict "
                        "against the claim, not a reading of it)",
        "bears_beyond": f"with its own claim settled, true or false, the observation still "
                        f"bears on claim {beyond}",
        "direction_mismatch": f"read as stated, the observation makes its claim "
                              f"{direction}, but its number makes it {want}",
        "reads_neutral": "read as stated, the observation says nothing either "
                         "way about its claim"}[kind]
    # a report that reads as saying nothing is for the whole-graph review:
    # recorded, never repaired here
    if kind == "reads_neutral":
        return {**out, "advisory": True, "note": f"{out['note']} — advisory only"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}
    return {**out, "confirmed": True}


def run_observation_gate(client, graph, glossary, evidence_texts, workers,
                         only=None, prime=True):
    """Gate EVERY observation on file: against its claim's linked claims
    (when it has any), against its own claim (restatement, denial), and
    against the whole case — every other claim and every other report with
    its source. Returns (checked node ids, failures)."""
    linked = linked_claims(graph)
    ev = graph.get("evidence") or {}
    # one case for the whole sweep (the entry under test included), so
    # every call shares its system prompt — and its prompt cache
    case = {"claims": dict(glossary), "hypothesis": _hypothesis_of(graph),
            "reports": [{"claim": k, "source": v.get("source", ""),
                         "observation": v.get("observation", "")}
                        for k, v in evidence_texts.items()]}
    jobs = {}
    for nid, et in evidence_texts.items():
        if nid not in glossary or only is not None and nid not in only:
            continue
        lk = {k: glossary[k] for k in linked.get(nid, []) if k in glossary}
        jobs[nid] = (lambda nid=nid, et=et, lk=lk: _guard(
            {"check": "observation_gate", "node": nid},
            lambda: check_observation(client, nid, glossary[nid],
                                      et["observation"], lk, case=case,
                                      source=et.get("source", ""),
                                      factor=(ev.get(nid) or {}).get("factor"))))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── deterministic: an observation vs its OWN claim (word-overlap screen) ───
# The zero-call companion of the observation gate's restatement question.
# The claim is the state of the world; the observation is an instrument's
# reading. An observation that repeats a large share of the claim's
# DISTINCTIVE wording — the content words no other claim of the case and no
# furniture text (hypothesis, world) uses — is likely the claim again
# behind an instrument wrapper. Shared case vocabulary never counts, and
# neither does the topic's subject ("KIC-9"): words that recur across the
# case are furniture, not this claim's own content.
#
# Calibrated on gen20b-s17 (KIC-9, 19 claim/observation pairs, 2026-10-13):
# v12/v31 — the same plate collection re-read — repeats 3 of its claim's 11
# distinctive words (0.27). Lexical overlap cannot see a paraphrase, so the
# screen is levelled: a hit whose observation names an instrument of its
# OWN (a capitalized name neither the claim nor the furniture uses — "The
# Ilbery pattern-speed analysis") is a warning — it reads through a
# separate instrument and the overlap is it identifying its subject — while
# a hit that names nothing the claim did not (v12 re-reads "the Bellamy
# collection") is a failure. On the pack: failures v10, v12, v15; warnings
# v14, v19. The judged observation gate is the decider.

OVERLAP_MIN_SHARED = 3      # distinctive claim words the observation repeats
OVERLAP_RATIO = 0.25        # ... as a share of the claim's distinctive words


# prepositions, quantifiers and reading verbs the variety stop-list leaves
# in: how ANY claim or report talks, never what it is about
_OVERLAP_STOP = {
    "across", "along", "around", "through", "throughout", "beyond", "over",
    "under", "between", "toward", "towards", "into", "onto", "upon",
    "against", "without", "during", "after", "before", "since", "until",
    "via", "per", "past", "every", "each", "very", "show", "shows", "shown",
    "showed", "yield", "yields", "yielded", "give", "gives", "gave", "find",
    "finds", "found",
}


def _content_words(text):
    return {_norm_token(w) for w in _tokens(text)
            if w not in _VARIETY_STOP and w not in _OVERLAP_STOP
            and len(w) > 2}


def _named_words(text):
    """Capitalized words past each sentence's first word, in source order
    (normalized) — the names a text uses ("The Ilbery pattern-speed
    analysis" -> ilbery)."""
    out = []
    for sent in re.split(r"[.!?]", str(text)):
        toks = [t.strip(",;:()'\"“”‘’") for t in sent.split()]
        out += [_norm_token(t.lower()) for t in toks[1:]
                if t[:1].isupper() and t.lower() not in _VARIETY_STOP]
    return out


def observation_overlap_scores(observations, glossary, exempt_texts=(),
                               min_shared=OVERLAP_MIN_SHARED,
                               ratio=OVERLAP_RATIO):
    """Score every observation ({node id: observation text}) against its
    own claim in `glossary`. Returns one row per scored node: `score` (the
    share of the claim's distinctive words the observation repeats),
    `shared`, `distinctive` (how many the claim has), `own_instrument`
    (the first name the observation uses that its claim does not, or
    None) and `level` — None,
    "warning" or "failure" (see the block comment above)."""
    df = Counter()
    for t in [*glossary.values(), *exempt_texts]:
        df.update(_content_words(t))
    ex_tokens = set()
    for t in exempt_texts:
        for ph in _pn_phrases(str(t)):
            ex_tokens.update(_norm_token(w) for w in ph.split()
                             if w not in _VARIETY_STOP)
    rows = []
    for nid in sorted(observations):
        if nid not in glossary:
            continue
        claim, obs = str(glossary[nid]), str(observations[nid])
        distinct = {w for w in _content_words(claim)
                    if df[w] <= 1 and w not in ex_tokens}
        shared = distinct & _content_words(obs)
        score = len(shared) / len(distinct) if distinct else 0.0
        claim_tokens = {_norm_token(w) for w in _tokens(claim)}
        own = [w for w in _named_words(obs)
               if w not in claim_tokens and w not in ex_tokens
               and w not in _PV_CALENDAR]
        level = None
        if len(shared) >= min_shared and score >= ratio:
            level = "warning" if own else "failure"
        rows.append({"node": nid, "score": round(score, 3),
                     "shared": sorted(shared), "distinctive": len(distinct),
                     "own_instrument": own[0] if own else None,
                     "level": level})
    return rows


def observation_overlap(observations, glossary, exempt_texts=(), **kw):
    """The flagged rows of `observation_overlap_scores` as finding dicts
    (level "failure" or "warning")."""
    out = []
    for r in observation_overlap_scores(observations, glossary,
                                        exempt_texts, **kw):
        if r["level"] is None:
            continue
        out.append({
            "check": "observation_overlap", "node": r["node"],
            "level": r["level"], "score": r["score"], "shared": r["shared"],
            "observation": observations[r["node"]],
            "claim": glossary[r["node"]],
            "own_instrument": r["own_instrument"],
            "note": (f"the observation repeats {len(r['shared'])} of its "
                     f"claim's {r['distinctive']} distinctive words "
                     f"({', '.join(r['shared'])})"
                     + (f" but names its own instrument "
                        f"({r['own_instrument']!r}) — advisory"
                        if r["level"] == "warning" else
                        " and names no instrument of its own — the claim "
                        "again behind an instrument wrapper"))})
    return out


# ── constituent text: atomic parts (deterministic screen + blind gate) ──────
# A definitional whole's parts are revealed one at a time, so each part's
# constituent text must speak only of ITS OWN part and the whole: pointing at
# the existence, number or content of any other part leaks the definition's
# structure before those parts are revealed. A part may still say what it
# does and does not settle about the whole (AND: the whole cannot hold
# without it, it does not by itself make the whole true; OR: it suffices,
# the whole can hold without it) — that is the operator's meaning for this
# one part, not a pointer at another.

_PART_NOUNS = (r"(?:parts?|conditions?|constituents?|requirements?|elements?|"
               r"ways?|halves|half|prongs?|components?|criteria|criterion|"
               r"factors?|pieces?|routes?)")
_CONSTITUENT_LEAK_RE = re.compile(
    r"\b(?:also|another|remaining|both|either|neither|together\s+with|"
    r"alongside|as\s+well\s+as|in\s+addition|besides|jointly|the\s+rest|"
    r"the\s+latter|the\s+former|one\s+of\s+the|"
    r"(?:the|its|any)\s+other|other\s+" + _PART_NOUNS + r"|"
    r"(?:first|second|third|fourth|final|last)\s+" + _PART_NOUNS + r"|"
    r"(?:each|all|any|none)\s+of\s+(?:the|its)\s+" + _PART_NOUNS + r")\b",
    re.IGNORECASE)


def constituent_leak_phrases(text, exempt=()):
    """The cross-part leak phrases in one constituent text (lower-cased,
    in order, de-duplicated). A phrase that also occurs in one of the
    `exempt` texts — the part's and the whole's own propositions, which a
    constituent text may restate — is not a leak."""
    ex = " ".join(" ".join(str(x).lower().split()) for x in exempt)
    out = []
    for m in _CONSTITUENT_LEAK_RE.finditer(str(text)):
        ph = " ".join(m.group(0).lower().split())
        if ph not in out and not re.search(rf"\b{re.escape(ph)}\b", ex):
            out.append(ph)
    return out


#: identity or clue wording in a part text (user ruling 2026-10-15: a part
#: is a CONDITION of the whole, never the whole itself or a piece of what it
#: means — r3's "means, in part", "belongs to that account", "answers to")
_CONSTITUENT_IDENTITY_RE = re.compile(
    r"\b(?:means|meant|meaning|amount(?:s|ing)?\s+to|answers?\s+to|is\s+what|"
    r"stands?\s+for|belongs?\s+to|consists?\s+(?:of|in)|part\s+of\s+what|"
    r"is\s+(?:itself\s+)?(?:the|a)\s+(?:same|piece|component)|"
    r"(?:shows?|proves?|suggests?|indicates?)\s+that)\b", re.IGNORECASE)


def constituent_identity_phrases(text, exempt=()):
    """The identity / clue phrases in one constituent text (lower-cased,
    de-duplicated); a phrase also found in an `exempt` text (the part's or
    the whole's own proposition) does not count."""
    ex = " ".join(" ".join(str(x).lower().split()) for x in exempt)
    out = []
    for m in _CONSTITUENT_IDENTITY_RE.finditer(str(text)):
        ph = " ".join(m.group(0).lower().split())
        if ph not in out and not re.search(rf"\b{re.escape(ph)}\b", ex):
            out.append(ph)
    return out


def constituent_leaks(constituent_texts, glossary):
    """The deterministic screen over every constituent text ({(part,
    whole): text}), zero API calls. One failure per part text that uses a
    word pointing at the whole's other parts ("also", "another", "the
    other", "remaining", "both", "either", "together with", "one of the",
    "first / second condition", …: kind "constituent_leak"), and one per
    part text in identity or clue language instead of condition language
    ("means", "amounts to", "answers to", "belongs to", …: kind
    "constituent_identity")."""
    out = []
    for (s, t), text in sorted(constituent_texts.items()):
        own = (glossary.get(s, ""), glossary.get(t, ""))
        ph = constituent_leak_phrases(text, own)
        if ph:
            out.append({"check": "constituent_screen", "kind": "constituent_leak",
                        "whole": t, "part": s, "phrase": ", ".join(ph),
                        "text": text})
        ph = constituent_identity_phrases(text, own)
        if ph:
            out.append({"check": "constituent_screen",
                        "kind": "constituent_identity",
                        "whole": t, "part": s, "phrase": ", ".join(ph),
                        "text": text})
    return out


_CONSTITUENT_RULES = {
    "and": ("AND: the whole is a different fact from each part, and it "
            "cannot be true unless EVERY part is true — each part is a "
            "NECESSARY condition of it — while all the parts together "
            "guarantee it."),
    "or": ("OR: the whole is a different fact from each part, and ANY ONE "
           "part being true guarantees it — each part is a SUFFICIENT "
           "condition of it — while it cannot be true when no part is."),
}
#: the definition gate's questions, read plainly (calibrated 2026-10-29 on
#: built controls: the old exception hunt — "name the most ordinary
#: circumstance…" — flagged 3 of 5 textbook-sound definitions, with or
#: without a strict bar for "ordinary"; these questions flagged none and
#: caught 6 of 6 planted faults)
_DEFINITION_PART_Q = {
    "and": ("For each part: is the whole true ONLY WHEN this part is true? "
            "Answer holds=false when, read plainly, the whole could be true "
            "with this part false; contradicts=true when the part and the "
            "whole cannot both be true as written."),
    "or": ("For each part: is the whole true WHENEVER this part is true? "
           "Answer holds=false when, read plainly, this part could be true "
           "with the whole false; contradicts=true when the part and the "
           "whole cannot both be true as written."),
}
_DEFINITION_CONVERSE_Q = {
    "and": ("Then the converse: once EVERY part is known true, is the whole "
            "then true? Answer converse_holds=false when, read plainly, the "
            "whole asserts something the parts together leave open."),
    "or": ("Then the converse: can the whole be true when NO part is true? "
           "Answer converse_holds=false when, read plainly, it can."),
}


def definition_gate_system(op):
    """The definition gate's prompt for one whole, worded for its rule
    (`op`: "and" / "or") only. Claims only — no part text exists yet."""
    op = op if op in _CONSTITUENT_RULES else "and"
    return f"""\
You are checking one definitional claim from a fictional case file and the
claims that are its parts. The WHOLE is defined by a fixed logical rule
over its parts:
{textwrap.fill(_CONSTITUENT_RULES[op], 74)}

Read every claim as written, the way a careful juror would: by what its
words plainly assert about the world described. Do not invent
circumstances the claims give no hint of, do not lean on technicalities,
and do not read an absolute word at its most literal.

You are given the whole, then every part's claim, then any upstream claim
two parts both stem from in the case. Answer three questions.

{textwrap.fill("1. PARTS. " + _DEFINITION_PART_Q[op], 74)}

{textwrap.fill("2. CONVERSE. " + _DEFINITION_CONVERSE_Q[op], 74)}

3. OVERLAPS. Each part is meant to be a SEPARATE fact. Name every pair of
parts that are not:
  - they are ONE fact, or two readouts of one underlying state (the same
    shortfall measured two ways; one decision described from two sides);
  - one part presupposes, entails, or rules out the other;
  - one part describes the other's cause, mechanism or consequence.
NAME the shared thing concretely (the carrier). Sharing the whole's
setting, actors or subject matter does NOT count — every part is about the
whole. When the message says two parts both stem from an upstream claim,
whatever they share THROUGH that claim is by design, and likewise when it
says one part leads to the other: flag such a pair only for a carrier
other than that claim or path.

Fill EVERY field of the structured output: reasoning (brief); parts (one
entry per part — its id exactly as given, e.g. "b", holds, contradicts,
and why in one line); converse_holds and converse_why (one line); overlaps
(one entry per overlapping pair — both ids exactly as given, the named
carrier, and a one-line note; empty when the parts are separate)."""


def _definition_user(whole_prop, parts, shared=None, linked=None):
    lines = [f'The whole: "{whole_prop}"', "", "Its parts:"]
    lines += [f'  - part {pid}: "{prop}"' for pid, prop in parts.items()]
    for (a, b), ups in sorted((shared or {}).items()):
        names = "; ".join(f'{u} ("{p}")' for u, p in ups)
        lines += ["", f"Parts {a} and {b} both stem from {names} in the case "
                      f"— what they share through it is by design."]
    for src, dst in sorted(linked or []):
        lines += ["", f"Part {src} leads to part {dst} in the case (a causal "
                      f"path) — what they share through that path is by design."]
    return "\n".join(lines)


def part_geometry(graph, parts):
    """The designed overlap between the parts of one whole, which the
    definition gate's overlap question allows: ({(a, b): [nearest common
    ancestor ids]} for each pair sharing an ancestor in the graph — nearest
    only, an ancestor of another common ancestor left out — and the
    (source, destination) pairs one part reaches the other by a directed
    path — only on seeds kept with linked definitions)."""
    ids = {n["id"] for n in graph.get("nodes") or []}
    _links, reach, anc, _conj = _evidence_geometry({i: "" for i in ids}, graph)
    shared, linked = {}, []
    ps = sorted(parts)
    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            if b in reach.get(a, set()):
                linked.append((a, b))
            elif a in reach.get(b, set()):
                linked.append((b, a))
            common = (anc.get(a, set()) & anc.get(b, set())) - set(ps)
            near = sorted(c for c in common
                          if not any(c in anc.get(o, set()) for o in common))
            if near:
                shared[(a, b)] = near
    return shared, linked


def check_definition(client, whole_id, whole_prop, parts, op="and",
                     shared=None, linked=None):
    """Blind-judge one whole's CLAIMS in one call (`parts` = {part id:
    proposition}, `op` the whole's rule, `shared` = {(a, b): [(ancestor id,
    proposition)]} and `linked` = [(source part, destination part)] the
    designed overlap, see `part_geometry`), read plainly: each part's
    answer (AND: is the whole true only when it is? OR: is the whole true
    whenever it is? — "no" is its not_necessary / not_sufficient misfit,
    a contradiction its "contradicts"), the CONVERSE (AND: with every part
    true, is the whole true? OR: can the whole hold with none? — a failure
    is the whole-level misfit, part "*", kind "not_settled"), and OVERLAPS
    (two parts that are not separate facts, beyond what they share through
    a common upstream claim). Each finding (a part and kind; a pair) is
    decided by `majority`. Returns a
    list of failures: at most one "definition_misfit" and at most one
    "part_overlap" for the whole, confirmed findings and unconfirmed
    (advisory) ones in separate entries."""
    from .schemas import DefinitionVerdict
    system = definition_gate_system(op)
    user = _definition_user(whole_prop, parts, shared, linked)

    def judge():
        return client.structured(kind="qc_definition", schema=DefinitionVerdict,
                                 system=system, user=user)

    loose = "not_necessary" if op == "and" else "not_sufficient"

    def pid_of(raw):
        # a judge often writes the id as the message shows it ("part b")
        return re.sub(r"^part\s+", "", str(raw).strip(), flags=re.I).strip()

    def misfits(v):
        out = {}
        for x in v.parts or []:
            pid = pid_of(x.part)
            if pid not in parts:
                continue
            if x.contradicts:
                out.setdefault((pid, "contradicts"), x.why)
            elif not x.holds:
                out.setdefault((pid, loose), x.why)
        if not v.converse_holds:
            out.setdefault(("*", "not_settled"), v.converse_why)
        return out

    def overlaps(v):
        out = {}
        for x in v.overlaps or []:
            a, b = pid_of(x.a), pid_of(x.b)
            if a in parts and b in parts and a != b and x.carrier.strip():
                out.setdefault(tuple(sorted((a, b))), (x.carrier.strip(), x.note))
        return out

    def keys(v):
        return ({("m", *k) for k in misfits(v)}
                | {("o", *k) for k in overlaps(v)})

    confirmed, _u, vs = majority(lambda _i: judge(), keys)
    m1, o1 = misfits(vs[0]), overlaps(vs[0])
    if not (m1 or o1):
        return []
    out = []
    for done, part in ((True, "confirmed"), (False, "advisory")):
        mf = {k: n for k, n in m1.items() if (("m", *k) in confirmed) == done}
        ov = {k: v for k, v in o1.items() if (("o", *k) in confirmed) == done}
        flag = {"confirmed": True} if done else {"advisory": True}
        tag = "" if done else "NOT confirmed — advisory only: "
        if mf:
            out.append({"check": "definition_gate", "kind": "definition_misfit",
                        "whole": whole_id, "operator": op, **flag,
                        "misfits": [{"part": pid, "kind": kind, "note": note,
                                     "claim": parts.get(pid, whole_prop)}
                                    for (pid, kind), note in sorted(mf.items())],
                        "note": tag + "; ".join(f"{pid} {kind}: {note}"
                                                for (pid, kind), note in sorted(mf.items()))})
        if ov:
            out.append({"check": "definition_gate", "kind": "part_overlap",
                        "whole": whole_id, "operator": op, **flag,
                        "overlaps": [{"parts": list(k), "carrier": c, "note": n,
                                      "shared_upstream": [u for u, _p in
                                                          (shared or {}).get(k, [])]}
                                     for k, (c, n) in sorted(ov.items())],
                        "note": tag + "; ".join(f"{a}/{b} share {c}: {n}"
                                                for (a, b), (c, n) in sorted(ov.items()))})
    return out


def run_definition_gate(client, graph, glossary, workers, only=None,
                        prime=True):
    """Gate every definitional whole on its CLAIMS (`check_definition`),
    before any part text is written. `only` restricts to the given whole
    ids. Returns (checked wholes, failures)."""
    jobs = {}
    for g in graph.get("conjunctions") or []:
        t = g["target"]
        if not g.get("operator") or t not in glossary:
            continue
        if only is not None and t not in only:
            continue
        parts = {s: glossary[s] for s in g["sources"] if s in glossary}
        if not parts:
            continue
        ups, linked = part_geometry(graph, parts)
        shared = {k: [(u, glossary.get(u, "")) for u in us]
                  for k, us in ups.items()}
        op = g.get("operator") or "and"
        jobs[t] = (lambda t=t, parts=parts, op=op, shared=shared, linked=linked: _guard(
            {"check": "definition_gate", "whole": t},
            lambda: check_definition(client, t, glossary[t], parts, op=op,
                                     shared=shared, linked=linked)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── blind gate: is each link account about its two claims as stated? ───────
# The edge gate reads a link account for its strength, blind. Two s145
# reviews (opus-29-oct) found accounts that work on a fact NEAR a claim
# ("pier shore risks" for cargo insurance; "before pledging" for the release
# of a lien; "the owners' own families" for the master's) or give no way the
# cause brings the outcome about; a judge of its own found 5 of their 8 with
# 2 further, both real. One call per account; a finding regenerates it.

MECHANISM_SYSTEM = """\
You are checking one LINK ACCOUNT from a fictional case file: a cause
claim X, an outcome claim Y, and the case's two-clause account of how X
acts on Y (what happens to Y's odds should X hold, and should it not). THE
CASE'S CLAIMS, after these instructions, are listed for context. Arrows run
from cause to effect.

Answer two questions, judging only whether the account is about the two
claims AS STATED:

1. NEARBY VERSION. Does the account work on a fact NEAR one of the claims
   instead of the claim itself — a different object, class of thing,
   party, place or step from the one the claim states (the claim is about
   cargo insurance, the account about pier shore risks; the claim is about
   releasing a lien, the account about the decision to lend; the claim is
   about the master's family, the account about the owners' families)?
   Rewording is not a nearby version: only a change in WHAT it is about.

2. MISSING MECHANISM. Does the account give no way X as stated brings Y
   about (or holds it off) — it asserts that X pushes Y with no process; or
   its process explains only part of Y (Y says the wife bought the stores
   in the market, and the account explains only why they were charged to
   the ship); or it rests on a fact no claim of the case states and a
   reader could not take for granted? A weak but real process is NOT
   missing, nor is one the case's world makes ordinary.

3. AGAINST THE SETTING. Does either half of the account — what follows
   should X hold, or should it not — contradict THE CASE'S SETTING, given
   after these instructions: it relies on something the setting says is
   not so (the setting has an inquiry sitting on the loss, and one half
   says nobody has cause to look into it)? Both halves happen inside the
   setting.

When in doubt, do not flag. Fill every field: reasoning (brief); nearby
(true/false); nearby_why (one line, empty when false); missing
(true/false); missing_why (one line, empty when false); setting
(true/false); setting_why (one line, empty when false)."""


def mechanism_case_system(glossary, setting=None):
    """The mechanism judge's system prompt: its instructions, the case's
    setting (the World line), then every claim of the case — one prefix
    per sweep."""
    from .describe import quote
    return "\n".join([MECHANISM_SYSTEM, "",
                      f"THE CASE'S SETTING: {setting or '(none given)'}", "",
                      "THE CASE'S CLAIMS:",
                      *[f"  - {nid}: {quote(p)}" for nid, p in glossary.items()]])


def check_mechanism(client, s, t, src_prop, tgt_prop, relation, system=None):
    """Blind-judge one link account (`relation`, the s -> t two-clause
    text) against its claims as stated: a NEARBY version of one of them, or
    a MISSING mechanism. Each flag is decided by `majority`. Returns None on
    pass, else one finding (kind "nearby" or "missing"; both ride on it)."""
    from .describe import quote
    from .schemas import MechanismVerdict
    user = (f"X — {s}: {quote(src_prop)}\nY — {t}: {quote(tgt_prop)}\n\n"
            f"THE ACCOUNT: {relation}")
    system = system or MECHANISM_SYSTEM

    def flags(v):
        return {k for k in ("nearby", "missing", "setting") if getattr(v, k, False)}
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_mechanism", schema=MechanismVerdict,
                                     system=system, user=user), flags)
    first = flags(vs[0])
    if not first:
        return None
    on = confirmed or first

    def why(k):
        return next((str(getattr(v, f"{k}_why", "") or "").strip() for v in vs
                     if getattr(v, k, False) and str(getattr(v, f"{k}_why", "") or "").strip()), "")
    out = {"check": "mechanism_gate", "source": s, "target": t,
           "kind": next(k for k in ("nearby", "missing", "setting") if k in on),
           "relation": relation, **{k: k in on for k in ("nearby", "missing", "setting")}}
    for k in ("nearby", "missing", "setting"):
        if out[k]:
            out[f"{k}_why"] = why(k)
    out["note"] = "; ".join(x for x in (out.get("nearby_why"), out.get("missing_why"),
                                       out.get("setting_why")) if x)
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}
    return {**out, "confirmed": True}


def run_mechanism_gate(client, glossary, relations, workers, only=None,
                       prime=True, setting=None):
    """Judge every written link account (`relations` {(s, t): text}) whose
    two claims are written — `check_mechanism`, one system prompt for the
    sweep. `only` restricts to the given (s, t) keys. Returns (checked
    keys, failures)."""
    system = mechanism_case_system(glossary, setting)
    jobs = {}
    for (s, t), text in relations.items():
        if s not in glossary or t not in glossary or not text:
            continue
        if only is not None and (s, t) not in only:
            continue
        jobs[(s, t)] = (lambda s=s, t=t, text=text: _guard(
            {"check": "mechanism_gate", "source": s, "target": t},
            lambda: check_mechanism(client, s, t, glossary[s], glossary[t],
                                    text, system=system)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── blind gate: one outcome's link accounts, read together ─────────────────
# Each link account is judged on its own by the edge gate. Two accounts of
# the same outcome can each pass and still take opposite views of one
# unstated fact (s145 opus-19-oct: n13 -> n14 has the crew holding cash,
# n15 -> n14 has them without it). One call per outcome with two or more
# written accounts; a conflicting pair rewrites both accounts.

LINK_CONSISTENCY_SYSTEM = """\
You will be given an outcome claim Y from a fictional case file, the
claims the case puts forward as its causes, and the case's account of how
each cause acts on Y. Each account is meant to stand on its own. Assume
this world runs under the same physical, causal, and statistical
regularities as the real world.

Look for a pair of accounts that ASSUME OPPOSITE THINGS about the same
unstated fact — something no listed claim states, which one account takes
to be so and the other takes not to be (one has the shop's stock already
sold, the other has it still on the shelves). Two causes pushing Y in
opposite directions is NOT a conflict, and neither is two accounts
describing different processes: only one unstated fact taken both ways
counts.

Return conflicts: one entry per conflicting pair — a and b (the two
causes' ids exactly as listed), fact (the unstated fact, one line) and
note (one line). Empty when the accounts agree. Brief reasoning first."""


def check_link_consistency(client, target, tgt_prop, causes, accounts):
    """Judge one outcome's link accounts together (`causes`: {id:
    proposition}, `accounts`: {id: relation text}): a pair that assumes
    opposite things about one unstated fact is a finding, decided per pair
    by `majority`. Returns [] on pass, else failures: one confirmed entry
    and/or one advisory entry, each listing its conflicts."""
    from .describe import quote
    from .schemas import LinkConsistencyVerdict
    lines = [f"Y (the outcome): {quote(tgt_prop)}", "", "Its causes and the "
             "case's account of each:"]
    for cid in sorted(accounts):
        lines += [f"  - {cid}: {quote(causes.get(cid, ''))}",
                  f"    account: \"{accounts[cid]}\""]
    user = "\n".join(lines)

    def conflicts(v):
        out = {}
        for x in v.conflicts or []:
            a, b = x.a.strip(), x.b.strip()
            if a in accounts and b in accounts and a != b:
                out.setdefault(tuple(sorted((a, b))), (x.fact.strip(), x.note))
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_link_consistency",
                                     schema=LinkConsistencyVerdict,
                                     system=LINK_CONSISTENCY_SYSTEM, user=user),
        lambda v: set(conflicts(v)))
    c1 = conflicts(vs[0])
    if not c1:
        return []
    out = []
    for done in (True, False):
        got = {k: v for k, v in c1.items() if (k in confirmed) == done}
        if not got:
            continue
        tag = "" if done else "NOT confirmed — advisory only: "
        out.append({"check": "link_consistency_gate", "target": target,
                    **({"confirmed": True} if done else {"advisory": True}),
                    "conflicts": [{"pair": list(k), "fact": f, "note": n}
                                  for k, (f, n) in sorted(got.items())],
                    "note": tag + "; ".join(f"{a} -> {target} and {b} -> {target} "
                                            f"assume opposite things about: {f}"
                                            for (a, b), (f, _n) in sorted(got.items()))})
    return out


def link_consistency_targets(graph, relations):
    """{outcome: [cause ids]} for every outcome with two or more written
    link accounts."""
    by_t = {}
    for e in graph["edges"]:
        if (e["source"], e["target"]) in relations:
            by_t.setdefault(e["target"], []).append(e["source"])
    return {t: sorted(ss) for t, ss in by_t.items() if len(ss) >= 2}


def run_link_consistency_gate(client, graph, glossary, relations, workers,
                              only=None, prime=True):
    """Gate every outcome with two or more written link accounts
    (`check_link_consistency`). Returns (checked outcomes, failures)."""
    jobs = {}
    for t, ss in link_consistency_targets(graph, relations).items():
        if t not in glossary or (only is not None and t not in only):
            continue
        causes = {s: glossary.get(s, "") for s in ss}
        accounts = {s: relations[(s, t)] for s in ss}
        jobs[t] = (lambda t=t, causes=causes, accounts=accounts: _guard(
            {"check": "link_consistency_gate", "target": t},
            lambda: check_link_consistency(client, t, glossary[t], causes,
                                           accounts)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── blind gate: the order of one outcome's causes, from the claims ─────────
# The numbers fix how strongly each cause moves its outcome; the claims
# imply a strength of their own. Read alone, an absolute strength is not a
# fair question (context legitimately changes it); a COMPARISON between two
# causes of the same outcome is: a reader ranks the near-sufficient cause
# above the minor condition. Every outcome with two or more causes whose
# strongest and weakest links are at least CAUSE_ORDER_GAP bands apart is
# a candidate; every pair of its causes that far apart is asked (a pair in
# one band has no order to keep). A judge that ranks the numerically
# weaker cause clearly stronger is an inversion. ADVISORY ONLY (user,
# 2026-10-20): rewriting the weaker claim to read as a lesser push
# changed claims ad hoc (s145 opus-19-oct: n9 softened to "a modest
# margin" inverted both of its own causes), so inversions are recorded for
# the whole-case review and never repaired here.

CAUSE_ORDER_GAP = 1

CAUSE_ORDER_SYSTEM = """\
You will be given an outcome claim Y from a fictional case file and the
claims the case puts forward as CAUSES of it, each acting on Y on its own.
Assume this world runs under the same physical, causal, and statistical
regularities as the real world.

For each listed PAIR of causes, judge from the claims alone which would
move the odds of Y more, comparing that cause turning out TRUE with it
turning out FALSE. A cause moves Y a lot when, as stated, it nearly
brings Y about or nearly rules it out; a little when it is one minor
condition among many that Y needs. Direction does not matter: a strong
inhibitor moves Y as much as a strong promoter. Judge each cause on what
its own claim states — not on what it would suggest about the other
causes, and not on how vividly it is written.

Answer "first", "second", or "comparable" — and "comparable" whenever
the difference is not clear. Fill EVERY field of the structured output:
reasoning (brief) and pairs — one entry per listed pair, with first and
second exactly as listed, stronger ("first", "second" or "comparable"),
and why (one line)."""


def link_strength_band(edge):
    """A causal link's strength as the reader sees it: the higher band of
    its two q-corrected factors (up, down — the document's band words),
    or None without factors. (Not the odds ratio up / down = 2^w, the full
    weight, which named bands the document never shows — s145 opus-20-oct
    review.)"""
    up, down = edge.get("up"), edge.get("down")
    if not up or not down or up == down:
        return None
    return max(C.factor_bin_index(max(f, 1 / f))[1]
               for f in (float(up), float(down)))


def cause_order_pairs(graph):
    """{outcome: [(a, b, stronger)]} for every outcome with two or more
    causal parents whose strongest and weakest links are at least
    CAUSE_ORDER_GAP bands apart: each pair of its parents that far apart,
    with the numerically stronger cause named; ids in sorted order, so the
    pair's listing never hints at the answer."""
    by_t = {}
    for e in graph["edges"]:
        b = link_strength_band(e)
        if b is not None:
            by_t.setdefault(e["target"], {})[e["source"]] = b
    out = {}
    for t, bands in by_t.items():
        ids = sorted(bands)
        pairs = [(a, b, a if bands[a] > bands[b] else b)
                 for i, a in enumerate(ids) for b in ids[i + 1:]
                 if abs(bands[a] - bands[b]) >= CAUSE_ORDER_GAP]
        if pairs:
            out[t] = pairs
    return out


def check_cause_order(client, target, tgt_prop, causes, pairs, bands=None):
    """Blind-judge the order of one outcome's causes (`causes`: {id:
    proposition}) on the listed `pairs` [(a, b, numerically stronger)].
    A pair the judge ranks the other way round — the numerically weaker
    cause clearly stronger — is an inversion, decided per pair by
    `majority`. Every entry is ADVISORY (recorded for the whole-case
    review, never repaired); a confirmed one also says `confirmed`.
    Returns [] on pass, else one entry for the confirmed inversions and/or
    one for the unconfirmed."""
    from .describe import quote
    from .schemas import CauseOrderVerdict
    bands = bands or {}
    lines = [f"Y (the outcome): {quote(tgt_prop)}", "", "The causes of Y:"]
    lines += [f"  - {cid}: {quote(p)}" for cid, p in sorted(causes.items())]
    lines += ["", "The pairs to judge:"]
    lines += [f"  - first {a}, second {b}" for a, b, _s in pairs]
    user = "\n".join(lines)
    gold = {(a, b): s for a, b, s in pairs}

    def inversions(v):
        out = {}
        for x in v.pairs or []:
            k = (x.first.strip(), x.second.strip())
            if k not in gold:
                continue
            said = {"first": k[0], "second": k[1]}.get(x.stronger.strip().lower())
            if said and said != gold[k]:
                out[k] = x.why
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_cause_order",
                                     schema=CauseOrderVerdict,
                                     system=CAUSE_ORDER_SYSTEM, user=user),
        lambda v: set(inversions(v)))
    inv1 = inversions(vs[0])
    if not inv1:
        return []
    out = []
    for done in (True, False):
        inv = {k: w for k, w in inv1.items() if (k in confirmed) == done}
        if not inv:
            continue
        rows = []
        for (a, b), why in sorted(inv.items()):
            strong = gold[(a, b)]
            weak = b if strong == a else a
            rows.append({"weaker": weak, "stronger": strong, "why": why,
                         "weaker_band": C.FACTOR_BINS[bands[weak]][2]
                         if weak in bands else "",
                         "stronger_band": C.FACTOR_BINS[bands[strong]][2]
                         if strong in bands else ""})
        tag = ("advisory (for the whole-case review): " if done else
               "NOT confirmed — advisory only: ")
        out.append({"check": "cause_order_gate", "target": target,
                    "advisory": True, **({"confirmed": True} if done else {}),
                    "inversions": rows,
                    "note": tag + "; ".join(
                        f"{r['weaker']} ({r['weaker_band']}) read as moving "
                        f"{target} more than {r['stronger']} "
                        f"({r['stronger_band']}): {r['why']}" for r in rows)})
    return out


def run_cause_order_gate(client, graph, glossary, workers, only=None,
                         prime=True):
    """Gate the cause order of every outcome with a pair of causes whose
    links differ by at least CAUSE_ORDER_GAP bands (`check_cause_order`).
    `only` restricts to the given outcome ids. Returns (checked outcomes,
    failures)."""
    bands = {}
    for e in graph["edges"]:
        b = link_strength_band(e)
        if b is not None:
            bands.setdefault(e["target"], {})[e["source"]] = b
    jobs = {}
    for t, pairs in cause_order_pairs(graph).items():
        if t not in glossary or (only is not None and t not in only):
            continue
        ids = {x for a, b, _s in pairs for x in (a, b)}
        if not all(x in glossary for x in ids):
            continue
        causes = {x: glossary[x] for x in bands.get(t, {}) if x in glossary}
        jobs[t] = (lambda t=t, pairs=pairs, causes=causes: _guard(
            {"check": "cause_order_gate", "target": t},
            lambda: check_cause_order(client, t, glossary[t], causes, pairs,
                                      bands=bands.get(t, {}))))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── blind gate: a claim says nothing beyond its causes (isolation) ─────────
# The local Markov property: every claim is independent of its
# non-descendants given its parents. Over the CLAIMS (reports stay unknown:
# the check runs in the claim phase, before any report exists), for each
# claim A: its parents P are HELD (known either way), its descendants D stay
# UNKNOWN, and every other claim is a target. The model makes A and every
# target independent in that context, so a judge that finds them informing
# each other has found a link the graph lacks: words in one text that hint
# at the other's outcome (handoff 2026-10-26, s145 opus-19-oct: n14's
# transfers "worth several months' wages apiece" read as a payoff for the
# scuttling once n13 was settled). One call per claim, all its targets at
# once; each (A, target) pair decided by `majority`. A confirmed link is a
# finding (rewrite the claim whose text carries it); an unconfirmed one is
# advisory.

ISOLATION_GATE_SYSTEM = """\
You are checking one claim of a fictional case file against the case's
other claims. THE CASE'S CLAIMS, after these instructions, are every claim
of the case file; one of them is the question in dispute. NONE of them is
known to be true: each is a claim the case puts forward, which may or may
not hold. Do not read the list as a record of what happened.

Each entry names the CLAIM UNDER TEST and may name:
- HELD claims: suppose you already know whether each of these holds,
  either way — it may be true or it may be false; you know which, but
  nothing here tells you. These are what the case puts forward as
  bringing the claim under test about.
- claims to ASSUME NOTHING about: each may or may not hold. These are what
  the claim under test, in the case, brings about.
- the CLAIMS TO CHECK: every other claim, by id. Nothing is known about
  any of them either.

The question: with the held claims known either way and NOTHING known
about any other claim — no claim of the case is known to be true — do the
claim under test and ANY claim to check INFORM EACH OTHER? They do when
learning that one of them holds (or fails) would change, for a careful
reader, how likely the other is, because of what their WORDS say: a
detail in either text that hints at the other's outcome, at a motive, a
deed, a payoff or a verdict the other is about, or that one is a
consequence or a sign of the other. The link may sit in either text.

Report only a link a careful reader would actually ACT ON — one that
would change how they bet on the other claim — and the exact words that
carry it. Never count what any two claims of one case share by design:
the same setting, place, period, people, vessel or institution, the same
subject or theme, or a connection that runs only through the held claims.
A "little something" between two claims of one story is not a link. Most
claims inform none of the claims to check: when in doubt, report nothing.

Fill EVERY field of the structured output: reasoning (brief) and links —
one entry per claim to check that the claim under test informs or is
informed by, each with other (that claim's id exactly as listed),
inference (one line: what a careful reader would infer about the one from
the other), carrier (the FEWEST words that carry it — a name, a phrase, a
figure — quoted exactly from one of the two texts; quote a whole claim only
when the link is that claim's whole subject, not any words in it) and
carrier_in (the id of the claim whose text holds those words: the claim
under test's or the other's) and excludes (true only when the two CANNOT
BOTH HOLD — every way one holds makes the other false: a mill that stood
idle the whole week, against flour it ground that week). Leave links empty when nothing links
them."""


def _descendants(children, a):
    out, stack = set(), [a]
    while stack:
        for y in children.get(stack.pop(), ()):
            if y not in out:
                out.add(y)
                stack.append(y)
    return out


def isolation_ancestors(graph):
    """{claim id: sorted ancestor ids} over the claims (`claim_links`): a
    pair with one claim an ancestor of the other is judged only in the
    descendant's call, so a claim is re-judged whenever ANY ancestor's text
    changes — not only a parent's."""
    nodes = [n["id"] for n in graph["nodes"]]
    par = {n: set() for n in nodes}
    for s, t in claim_links(graph):
        if s in par and t in par and s != t:
            par[t].add(s)
    return {a: sorted(_descendants(par, a)) for a in nodes}


def isolation_contexts(graph):
    """{claim id: (held, unknown, targets)} over the claims (`claim_links`;
    reports are left out, so they stay unknown): `held` = the claim's
    parents, `unknown` = its descendants, `targets` = every other claim —
    neither a parent, nor a descendant, nor the claim itself. Each a
    sorted list. By the local Markov property the claim is independent of
    every target given its parents, whatever its descendants do. A claim
    with no targets is left out."""
    nodes = [n["id"] for n in graph["nodes"]]
    par, ch = {n: set() for n in nodes}, {n: set() for n in nodes}
    for s, t in claim_links(graph):
        if s in par and t in par and s != t:
            par[t].add(s)
            ch[s].add(t)
    out = {}
    for a in nodes:
        held, below = par[a], _descendants(ch, a)
        targets = [n for n in nodes if n != a and n not in held and n not in below]
        if targets:
            out[a] = (sorted(held), sorted(below), sorted(targets))
    return out


def isolation_case_system(glossary, hyp_id=None, intro=None, heading="THE CASE'S CLAIMS"):
    """The isolation gate's system prompt: the instructions, then THE CASE'S
    CLAIMS — every claim, the question in dispute marked — the same for
    every claim of one pass (the cached prefix). `intro` / `heading`: the
    plan check's own (PLAN_ISOLATION_SYSTEM)."""
    from .describe import quote
    lines = [intro or ISOLATION_GATE_SYSTEM, "", heading, ""]
    lines += [f"  - {nid}"
              + (" (the question in dispute)" if nid == hyp_id else "")
              + f": {quote(p)}" for nid, p in glossary.items()]
    return "\n".join(lines)


def isolation_user(node_id, prop, held, unknown, targets, noun="claim",
                   held_texts=None):
    """One entry: the claim under test in full, everything else by id (the
    case's claims are in the system prompt). `noun`: "entry" for the plan
    check, which also quotes each held entry (`held_texts`) in the message
    and asks about each holding OR failing."""
    from .describe import quote
    plural = "entries" if noun == "entry" else f"{noun}s"
    lines = [f"The {noun} under test, {node_id}: {quote(prop)}"]
    if held and held_texts:
        lines.append("Held — for each you know whether it holds or fails "
                     "(it may be either):")
        lines += [f"  - {h}: {quote(held_texts.get(h, ''))}" for h in held]
    elif held:
        lines.append(f"Held — you know whether each holds, either way: "
                     f"{', '.join(held)}")
    if unknown:
        lines.append(f"Assume nothing about these (each may or may not "
                     f"hold): {', '.join(unknown)}")
    lines += [f"The {plural} to check: {', '.join(targets)}", "",
              (f"With the held {plural} known either way and nothing known "
               f"about any other {noun}" if held else
               f"With nothing known about any other {noun}")
              + f", consider every {noun} to check in turn: do {node_id} and "
              f"any of them inform each other?"]
    return "\n".join(lines)


def check_isolation(client, node_id, glossary, held, unknown, targets,
                    system=None, hyp_id=None, kind="qc_isolation", noun="claim",
                    quote_held=False, hints=None):
    """Blind-judge one claim against every target at once (`held`, `unknown`,
    `targets`: one `isolation_contexts` row). A link counts only when it
    names a target and quotes a carrier; each (claim, target) pair is
    decided by `majority`. Returns [] on pass, else one entry for the
    confirmed links (a finding) and/or one for the unconfirmed (advisory),
    each listing its links with the held and unknown claims."""
    from .schemas import IsolationVerdict
    system = system or isolation_case_system(glossary, hyp_id)
    user = isolation_user(node_id, glossary[node_id], held, unknown, targets,
                          noun=noun, held_texts=glossary if quote_held else None)
    if hints:
        user += "\n\n" + "\n".join(_hint_line(f"{node_id} and {o}: {h}")
                                    for o, h in sorted(hints.items()))
    tset = set(targets)

    def links(v):
        out = {}
        for x in v.links or []:
            o, carrier = x.other.strip(), x.carrier.strip()
            if o not in tset or not carrier:
                continue
            where = x.carrier_in.strip()
            if where not in (node_id, o):
                # unnamed (or misnamed): the text the words come from
                low = carrier.lower().strip("\"'“”‘’")
                where = (o if low and low in str(glossary.get(o, "")).lower()
                         and low not in str(glossary[node_id]).lower()
                         else node_id)
            out.setdefault(o, {"other": o, "inference": x.inference.strip(),
                               "carrier": carrier, "carrier_in": where,
                               "excludes": bool(getattr(x, "excludes", False))})
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind=kind, schema=IsolationVerdict,
                                     system=system, user=user),
        lambda v: set(links(v)))
    first = links(vs[0])
    if not first:
        return []
    # where each judgment that raised a link put its carrier, and the words
    # it quoted there: the repair changes the claim the judgments agree on,
    # and either on a split
    every = [links(v) for v in vs]
    for o, row in first.items():
        votes, carriers = {}, {}
        for ls in every:
            if o in ls:
                where = ls[o]["carrier_in"]
                votes[where] = votes.get(where, 0) + 1
                carriers.setdefault(where, ls[o]["carrier"])
        row["votes"], row["carriers"] = votes, carriers
        # "cannot both hold" stands when most judgments taken say so (2 of
        # 2, 2 of 3), as the link itself does
        row["excludes"] = sum(1 for ls in every
                              if ls.get(o, {}).get("excludes")) >= 2
    out = []
    for done in (True, False):
        rows = [r for o, r in sorted(first.items()) if (o in confirmed) == done]
        if not rows:
            continue
        flag = {"confirmed": True} if done else {"advisory": True}
        tag = "" if done else "NOT confirmed — advisory only: "
        ctx = (f"with {', '.join(held)} known either way, " if held else "")
        out.append({"check": "isolation_gate", "node": node_id,
                    "held": list(held), "unknown": list(unknown), **flag,
                    "links": rows,
                    "note": tag + ctx + "; ".join(
                        f"{node_id} informs {r['other']} ({r['inference']}): "
                        f"{r['carrier']!r} in {r['carrier_in']}" for r in rows)})
    return out


def run_isolation_gate(client, graph, glossary, workers, only=None,
                       prime=True, contexts=None, hints=None):
    """Gate every claim with targets against them (`check_isolation`), one
    system prompt for the whole pass. `only` restricts to the given claim
    ids; `contexts` is `isolation_contexts(graph)` when the caller already
    has it. Returns (checked claims, failures)."""
    contexts = contexts if contexts is not None else isolation_contexts(graph)
    hyp = _hypothesis_of(graph)
    system = isolation_case_system(glossary, hyp)
    jobs = {}
    for a, (held, unknown, targets) in contexts.items():
        if a not in glossary or (only is not None and a not in only):
            continue
        targets = [t for t in targets if t in glossary]
        if not targets:
            continue
        mine = {o: h for o, h in ((hints or {}).get(a) or {}).items() if o in targets}
        jobs[a] = (lambda a=a, held=held, unknown=unknown, targets=targets, mine=mine: _guard(
            {"check": "isolation_gate", "node": a},
            lambda: check_isolation(client, a, glossary, held, unknown, targets,
                                    system=system, hyp_id=hyp, hints=mine)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── blind gate: does each claim state its planned fact? (MEASURE ONLY) ─────
# Repairs and writers are anchored to the stage-1 slot entries, the material
# the plan check vetted; s145 opus-29-oct traced most review findings to
# claims that left theirs (definitions refitted to stale wholes, gates moved
# to other institutions, a gate entry replaced outright). One judgment per
# claim measures that drift; it is never repaired (decoration
# MEASURE_ONLY_GATES).

PLAN_FIDELITY_SYSTEM = """\
You are comparing one claim from a fictional case file with the PLANNED
MATERIAL it was written from. The plan fixed each claim's FACT — what it
asserts: its actors, institutions, records, amounts, places and the act,
event or condition itself — and left the wording to the writer. You are
also told what holds instead when the planned material fails.

Decide which holds:
  - "same": the claim states the planned fact, in any words — rephrased,
    made plainer, given names the material leaves open, or with detail that
    changes nothing it asserts;
  - "adjusted": the claim states the planned fact with a change a writing
    rule can require — a report, record or finding in the material stated
    as the underlying fact; a conclusion stated as the plain fact; an exact
    figure widened to a bound, or one named thing widened to its kind;
  - "departed": the claim asserts a DIFFERENT fact — a different actor,
    institution, record, amount, place or event; a condition the material
    does not state in place of one it does; or part of the material dropped
    or added so that the claim is about something else.

Judge what the claim asserts, never its style. When torn between "same" and
"adjusted", say "adjusted"; say "departed" only when a reader setting the
two side by side would say the claim is about something else.

Fill every field: reasoning (brief); verdict ("same", "adjusted" or
"departed"); changed (for "adjusted" or "departed", each thing that
differs in a few words, as "what: the material's -> the claim's" — e.g.
"the institution: the tally clerks' society -> the Marrowgate weighers";
empty for "same"); note (one line)."""


def check_plan_fidelity(client, node_id, entry, claim, if_false=""):
    """Blind-judge whether claim `node_id` states its planned `entry`'s fact
    (`if_false`: what holds instead when the entry fails). A "departed"
    verdict is decided by `majority`; unconfirmed, it is advisory. Returns
    None when the claim keeps its fact ("same" / "adjusted"), else one
    finding with what changed."""
    from .describe import quote
    from .schemas import PlanFidelityVerdict
    user = "\n".join([f"THE PLANNED MATERIAL for {node_id}: {quote(entry)}"]
                     + ([f"(if it fails: {quote(if_false)})"] if if_false else [])
                     + ["", f"THE CLAIM: {quote(claim)}"])

    def departed(v):
        return ({("departed",)}
                if str(v.verdict or "").strip().lower() == "departed" else set())
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_plan_fidelity",
                                     schema=PlanFidelityVerdict,
                                     system=PLAN_FIDELITY_SYSTEM, user=user),
        departed)
    v = vs[0]
    if not departed(v):
        return None
    out = {"check": "plan_fidelity_gate", "node": node_id, "kind": "departed",
           "entry": entry, "claim": claim,
           "changed": [str(c) for c in v.changed or []],
           "tally": _tally(confirmed, vs, departed)}
    note = v.note or "the claim asserts a different fact from its planned material"
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"NOT confirmed — advisory only: {note}"}
    return {**out, "confirmed": True, "note": note}


def run_plan_fidelity_gate(client, glossary, planned, workers, only=None,
                           prime=True, if_false=None):
    """Judge every claim with a planned entry (`planned` {node: entry},
    `if_false` {node: what holds instead}) — `check_plan_fidelity`. `only`
    restricts to the given ids. Returns (checked claims, failures)."""
    jobs = {}
    for nid, entry in planned.items():
        if nid not in glossary or not entry or (only is not None and nid not in only):
            continue
        jobs[nid] = (lambda nid=nid, entry=entry: _guard(
            {"check": "plan_fidelity_gate", "node": nid},
            lambda: check_plan_fidelity(client, nid, entry, glossary[nid],
                                        (if_false or {}).get(nid, ""))))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


PLAN_ISOLATION_SYSTEM = """\
You are checking the PLAN of a fictional debate's case before any claim is
written. Each ENTRY below is the subject matter one claim of the case will
be written from — a place, object, record, procedure, arrangement,
condition, act or event; one of them is the question in dispute itself. NONE
of them is known to be true: each claim may or may not hold.

Each entry is a statement, shown with what holds instead when it fails.
Each request names the ENTRY UNDER TEST and may name:
- HELD entries: suppose you already know, for each, whether it holds or
  fails — it may be either; you know which, but nothing here tells you.
  These are what the plan puts forward as bringing the entry under test
  about, and whatever runs through them is settled by knowing them.
- entries to ASSUME NOTHING about: what the entry under test, in the plan,
  brings about.
- the ENTRIES TO CHECK: every other entry, by id.

The question: with the held entries known either way and NOTHING known
about any other entry, do the entry under test and ANY entry to check
INFORM EACH OTHER? They do when learning that one of them holds (or fails)
would change, for a careful reader, how likely the other is. In a plan the
links are, above all:
- STAKES: one entry gives someone a reason, a chance, a gain or a risk of
  being found out over what the other is about (with the question in
  dispute: a motive, an opportunity, a payoff, or a way it would be
  detected);
- ONE CAUSE BEHIND BOTH: one entry causes, enables or predicts the
  other, or both would come from one unstated condition (one person's
  circumstances, one office's practice), so a reader expects them to hold
  or fail together — opportunity behind opportunity, debt behind debt.
  Two entries that are merely ALIKE (two bodies keeping loose ledgers, two
  rules of a similar sort) are NOT linked;
- ONE OBJECT: both examine, record, measure, keep or handle the same
  document, object, quantity, place or person — the question's own
  disputed object included;
- A STEP OR A SIGN: one is a step, cause or consequence of the other, or
  reads as a sign of or verdict on it;
- A STORY: one continues or presupposes what the other describes.
The link may sit in either entry.

COMMON EFFECTS ARE NO LINK. Two entries that are each a possible cause of
the same outcome do NOT inform each other while that outcome is unknown —
and it is unknown here: it is among the entries to assume nothing about,
or not in the request at all. Never reason that one entry "explains" an
outcome so that the other is "less needed": nothing is known about the
outcome.

Report only a link a careful reader would actually ACT ON. Never count what
every entry of one case shares by design — its world, its period, and the
bare names the question in dispute itself uses (its people, its disputed
document or object, as names) — nor a connection that runs only through the
held entries. When in doubt, report nothing.

Fill EVERY field: reasoning (brief) and links — one per entry to check that
the entry under test informs or is informed by, each with other (its id
exactly as listed), inference (one line: what a reader would infer about the
one from the other), carrier (the FEWEST words that carry it, quoted exactly
from one of the two entries), carrier_in (the id of the entry holding
those words) and excludes (true only when the two CANNOT BOTH HOLD — every
way one holds makes the other false: a mill that stood idle the whole week,
against flour it ground that week). Leave links empty when nothing links them."""


def gated_outcomes(graph):
    """{gate: [(source, target), …]}: every link each gate claim gates."""
    out = {}
    for e in graph["edges"]:
        for g in _edge_gates(e):
            out.setdefault(g, []).append((e["source"], e["target"]))
    return out


GATE_ALONE_SYSTEM = """\
You check ONE GATE claim of a fictional case file. A gate sits on one
causal link, a cause X acting on an outcome Y: while the gate holds it may
change ONLY how strongly X brings Y about. You get X, Y, the gate claim G
and the change G makes to the link.

The question: APART FROM changing how X acts on Y, does G by itself make Y
likelier or less likely? Test it this way: picture X's own subject gone
from the case. Would learning that G holds still move a careful reader's
expectation of Y?

A gate has to speak of the link's own setting — the objects, people, places
and arrangements through which X acts on Y. Sharing them is NOT a tie. It
IS a tie when:
  - G brings Y about, or holds it off, by itself: through a group, object,
    rule or arrangement that is there whether or not X holds;
  - G and Y state one and the same fact, practice or arrangement, so a
    reader expects them to hold or fail together;
  - G is a sign of Y, a step towards it or a verdict on it.

  SOUND: X "the night watch was stood down", Y "the strongroom was
  entered", G "the strongroom corridor lay outside the beat the watch
  patrolled". G names the watch and the strongroom, but it only stops the
  stand-down mattering; with no watch in the story, G says nothing about
  entry.
  ACTS ALONE: G "the strongroom's lock had been broken for a month". Entry
  is likelier whatever the watch did.

Answer acts_alone (true or false), words (the fewest words of G that carry
the tie, quoted exactly; empty when there is none) and a one-paragraph
reason."""


def check_gate_alone(client, g, s, t, texts, effect, kind="plan_gate_alone"):
    """Does gate g, apart from changing how s acts on t, move t by itself?
    One dedicated judgment (`GATE_ALONE_SYSTEM`, tuned on 28 reviewed gates
    2026-11-05, docs/gate-outcome-plan-check.md), decided by `majority`.
    `texts` {id: text}; `effect` the gate's change (removed / weakened /
    strengthened / reversed). Returns [] or one finding row in the
    isolation shape (`check_isolation`): confirmed, or advisory when the
    judgments split."""
    from .describe import quote
    from .schemas import GateAloneJudgment
    change = _CHANGE_OF.get(effect or "removed", "switched off")
    user = (f"X (the cause): {quote(texts[s])}\nY (the outcome): {quote(texts[t])}\n"
            f"G (the gate): {quote(texts[g])}\nWhile G holds, the link is {change}.")
    confirmed, unconfirmed, vs = majority(
        lambda _i: client.structured(kind=kind, schema=GateAloneJudgment,
                                     system=GATE_ALONE_SYSTEM, user=user),
        lambda v: {"alone"} if v.acts_alone else set())
    if not (confirmed or unconfirmed):
        return []
    first = next(v for v in vs if v.acts_alone)
    k = sum(1 for v in vs if v.acts_alone)
    row = {"other": t, "inference": first.reason.strip(),
           "carrier": first.words.strip(), "carrier_in": g,
           "votes": {g: k}, "carriers": {g: first.words.strip()}, "excludes": False}
    flag = {"confirmed": True} if confirmed else {"advisory": True}
    tag = "" if confirmed else "NOT confirmed — advisory only: "
    return [{"check": "gate_alone", "node": g, "held": [], "unknown": [], **flag,
             "links": [row],
             "note": f"{tag}{g} gates {s} -> {t} and moves {t} by itself: "
                     f"{first.reason.strip()}"}]


def run_gate_alone_gate(client, graph, glossary, workers, only=None, prime=True):
    """Stage 2's gate-alone measure: every gated link (gate, source, target)
    with its WRITTEN claims, judged by `check_gate_alone` (call kind
    qc_gate_alone). `only`: the keys to judge. Returns (keys judged,
    failures) — each failure the gate's row, carrying `key`, `gate`,
    `source` and `target`."""
    jobs = {}
    for g, links in gated_outcomes(graph).items():
        for s, t in links:
            key = (g, s, t)
            if (only is not None and key not in only) or not all(
                    x in glossary for x in key):
                continue
            eff = gating.effect_of(graph, g, s, t)
            jobs[key] = (lambda g=g, s=s, t=t, eff=eff: _guard(
                {"check": "gate_alone_gate", "node": g, "key": [g, s, t]},
                lambda: check_gate_alone(client, g, s, t, glossary, eff,
                                         kind="qc_gate_alone")))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for (g, s, t), r in res.items():
        for f in (r if isinstance(r, list) else ([r] if r else [])):
            fails.append({**f, "check": "gate_alone_gate", "key": [g, s, t],
                          "gate": g, "source": s, "target": t})
    return list(jobs), fails


def run_plan_isolation(client, graph, entries, workers, only=None):
    """The PLAN CHECK: every slot's entry against every entry it must not
    inform (`isolation_contexts` — its parents held, its descendants
    unknown), one call per slot, and each GATE against the outcome of
    every link it gates (`check_gate_alone`: that outcome is the gate's
    child in the model, so the isolation question never asks it), ALL IN
    PARALLEL (no call changes any text), one cached system prompt; each
    pair decided by `majority`. `entries` {slot: entry} includes the
    hypothesis's text. `only`: the slots to judge. Returns ({slot:
    failures}, judged slots)."""
    contexts = isolation_contexts(graph)
    hyp = _hypothesis_of(graph)
    system = isolation_case_system(entries, hyp, intro=PLAN_ISOLATION_SYSTEM,
                                   heading="THE PLAN'S ENTRIES")
    jobs = {}
    for a, (held, unknown, targets) in contexts.items():
        if a not in entries or (only is not None and a not in only):
            continue
        targets = [t for t in targets if t in entries]
        held = [h for h in held if h in entries]
        if not targets:
            continue
        jobs[a] = (lambda a=a, held=held, unknown=unknown, targets=targets: _guard(
            {"check": "plan_isolation", "node": a},
            lambda: check_isolation(client, a, entries, held, unknown, targets,
                                    system=system, hyp_id=hyp,
                                    kind="plan_isolation", noun="entry",
                                    quote_held=True)))
    for g, s, t in ((g, s, t) for g, links in gated_outcomes(graph).items()
                    for s, t in links):
        if (only is not None and g not in only) or not all(x in entries for x in (g, s, t)):
            continue
        eff = gating.effect_of(graph, g, s, t)
        jobs[("gate_alone", g, t)] = (lambda g=g, s=s, t=t, eff=eff: _guard(
            {"check": "gate_alone", "node": g},
            lambda: check_gate_alone(client, g, s, t, entries, eff)))
    res = _pmap(jobs, workers, prime=True)
    out = {}
    for a, r in res.items():
        rows = r if isinstance(r, list) else ([r] if r else [])
        out.setdefault(a[1] if isinstance(a, tuple) else a, []).extend(rows)
    return out, sorted({a[1] if isinstance(a, tuple) else a for a in jobs})


def constituent_gate_system(op):
    """The constituent gate's prompt for one whole: its part TEXTS only
    (the claims' fit is the definition gate's)."""
    op = op if op in _CONSTITUENT_RULES else "and"
    return f"""\
You are checking the part texts of one definitional claim from a fictional
case file. The WHOLE is defined by a fixed logical rule over its parts:
{textwrap.fill(_CONSTITUENT_RULES[op], 74)}
Each PART has a short text explaining its role in the whole.

You are given the whole, then every part: its claim and its text. Parts
are revealed to the reader ONE AT A TIME, so each text must be ATOMIC: it
may speak only of its own part and the whole. Name every part whose TEXT
reveals anything about parts other than its own:
  - it says or implies that further parts, conditions or ways exist
    ("also", "another", "the other", "the remaining", "both", "either",
    "together with", "alongside", "one of the conditions", "the first
    condition", "as its second requirement");
  - it counts the parts or says how many there are;
  - it names, paraphrases or alludes to the content of another part's
    claim.
Do NOT flag what a text says about its OWN part's standing (that the whole
cannot hold without this part, or that this part suffices for it).

Fill EVERY field of the structured output: leaks (one entry per offending
part — its id exactly as given, the offending words quoted from its text,
and a one-line note; empty when every text is atomic) and reasoning
(brief)."""


#: the AND wording, kept for readers of the old constant
CONSTITUENT_GATE_SYSTEM = constituent_gate_system("and")


def _constituent_user(whole_prop, parts):
    lines = [f'The whole: "{whole_prop}"', "", "Its parts:"]
    for pid, prop, text in parts:
        lines += [f'  - part {pid}: claim "{prop}"', f'      text: "{text}"']
    return "\n".join(lines)


def check_constituents(client, whole_id, whole_prop, parts, op="and"):
    """Blind-judge one whole's part TEXTS in ONE call (`parts` = [(part id,
    part proposition, text)], `op` the whole's rule): text LEAKS (a part's
    text revealing anything about the other parts), each part's leak
    decided by `majority`. Returns a list with at most one confirmed
    "structure_leak" failure (the text repair) and one advisory one."""
    from .schemas import ConstituentLeakVerdict
    system, user = constituent_gate_system(op), _constituent_user(whole_prop, parts)
    texts = {pid: text for pid, _, text in parts}

    def leaks(v):
        return {x.part.strip() for x in v.leaks if x.part.strip() in texts}

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_constituent",
                                     schema=ConstituentLeakVerdict,
                                     system=system, user=user), leaks)
    flagged = {}
    for x in vs[0].leaks:
        pid = x.part.strip()
        if pid in texts and pid not in flagged:
            flagged[pid] = {"part": pid, "words": x.words, "note": x.note,
                            "text": texts[pid]}
    out = []
    for done in (True, False):
        ps = [p for pid, p in flagged.items() if (pid in confirmed) == done]
        if ps:
            out.append({"check": "constituent_gate", "kind": "structure_leak",
                        "whole": whole_id, "parts": ps,
                        **({"confirmed": True} if done else {"advisory": True}),
                        "note": ("" if done else "NOT confirmed — advisory only: ")
                        + "; ".join(f"{p['part']}: {p['note'] or p['words']}"
                                    for p in ps)})
    return out


def run_constituent_gate(client, graph, glossary, constituent_texts, workers,
                         only=None, prime=True):
    """Gate every definitional whole that has constituent text: one blind
    call per whole with all its part texts shown (`check_constituents`).
    `only` restricts to the given whole ids. Returns (checked wholes,
    failures)."""
    jobs = {}
    for g in graph.get("conjunctions") or []:
        t = g["target"]
        if not g.get("operator") or t not in glossary:
            continue
        if only is not None and t not in only:
            continue
        parts = [(s, glossary[s], constituent_texts[(s, t)])
                 for s in g["sources"]
                 if s in glossary and (s, t) in constituent_texts]
        if not parts:
            continue
        op = g.get("operator") or "and"
        jobs[t] = (lambda t=t, parts=parts, op=op: _guard(
            {"check": "constituent_gate", "whole": t},
            lambda: check_constituents(client, t, glossary[t], parts, op=op)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── the case's entity register (judged extraction + deterministic rules) ──
# r3 review (user, 2026-10-15): a name-matching net cannot see that
# "creel-men", "lobster-men" and "the fisher households" are one group, or
# that one relief boat sourced three reports under three names. One call
# lists every named or specifically described thing with its aliases
# merged; deterministic rules then read the register: one source behind
# two reports fails, a thing under two names or places warns, an invented
# thing in two strands becomes a hint the cluster gate re-judges.

ENTITY_REGISTER_SYSTEM = """\
You are given every text of a fictional case file, each tagged with its
item: [n3] a claim, [n3/evidence] the report on file for claim n3,
[n3/source] who or what produced that report, [n3/blurb] a note on how
likely claim n3 is. The WORLD and HYPOTHESIS lines set the shared scene.

List every PERSON, GROUP of people, VESSEL, INSTITUTION or OFFICE, PLACE
and RECORD or DOCUMENT that is mentioned in TWO OR MORE items, by name or
by a specific description. MERGE ALIASES: one thing mentioned under
different names or descriptions is ONE entry with one canonical name —
"the ferrymen", "the boat crews" and "the river families" when they are
the same people; a boat called a barge in one item and a lighter in
another when it is the same boat. Never merge two different things that
merely share a kind (two different ledgers stay two). Mark `setting`
true for things of the shared scene: named in the WORLD or HYPOTHESIS
lines, or the obvious fixtures of that scene.

For every entry give its mentions: the item tag exactly as given and the
words used there.

Also list CONFLICTS: one thing given incompatible names or attributes in
different items (two home ports, two different vessel types, two ranks
for one person).

Fill EVERY field of the structured output: reasoning (brief), entities
(name, kind, setting, mentions), conflicts (entity, items — the tags of
the items in conflict, exactly as given —, note; empty when none)."""


def build_entity_register(client, items, world="", hypothesis=""):
    """One judged extraction over the case's texts (`items`: {tag: text},
    tags as in ENTITY_REGISTER_SYSTEM). Returns an EntityRegister whose
    mentions name known tags only."""
    from .schemas import EntityRegister
    lines = [f"WORLD: {world}", f"HYPOTHESIS: {hypothesis}", ""]
    lines += [f"[{tag}] {text}" for tag, text in items.items() if text]
    reg = client.structured(kind="entity_register", schema=EntityRegister,
                            system=ENTITY_REGISTER_SYSTEM, user="\n".join(lines))
    for e in reg.entities:
        e.mentions = [m for m in e.mentions if m.item.strip() in items]
        for m in e.mentions:
            m.item = m.item.strip()
    reg.entities = [e for e in reg.entities if e.mentions]
    return reg


def _tag_node(tag):
    return tag.split("/", 1)[0]


def entity_shared_sources(register):
    """One failure per entity (not of the shared scene) that is the SOURCE
    of reports on two or more claims ([nX/source] mentions). A PLACE is
    where a source is, never the source itself (s145 opus-29-oct, Meridian:
    "Cardiff" in a grocer's and a newspaper's source lines was the one
    shared source left as a residual)."""
    out = []
    for e in (register.entities if register else []):
        if e.setting or str(e.kind or "").strip().lower() == "place":
            continue
        nodes = sorted({_tag_node(m.item) for m in e.mentions
                        if m.item.endswith("/source")})
        if len(nodes) >= 2:
            out.append({"check": "entity_sources", "kind": "shared_source",
                        "entity": e.name, "nodes": nodes,
                        "note": f"{e.name!r} is the source of the reports on "
                                + ", ".join(nodes)})
    return out


_TAG_RE = re.compile(r"[\w-]+(?:/(?:evidence|source|blurb))?")


def conflict_tags(c, ids):
    """The item tags a register conflict involves: its `items`, else the
    tags its note names (a register read before `items` existed) — only
    those of the case's claims `ids`."""
    tags = list(getattr(c, "items", None) or []) or _TAG_RE.findall(getattr(c, "note", "") or "")
    return [t for t in dict.fromkeys(tags) if _tag_node(t) in ids]


def own_report_counter(c, ids, lowers):
    """Whether a register conflict is a claim against its OWN report where
    that report lowers the claim (`lowers`: the claims whose report on file
    lowers their odds) — counter-evidence by design, no conflict (s437 and
    Junction 9 reviews). One whose report should raise its claim stays."""
    tags = conflict_tags(c, ids)
    claims = {_tag_node(t) for t in tags}
    return (len(claims) == 1 and any(t.endswith("/evidence") for t in tags)
            and next(iter(claims)) in lowers)


def conflict_pairs(register, ids):
    """{frozenset of two claims: note} for every register conflict that
    sets two DIFFERENT claims (or their reports) against each other — the
    hints the "cannot both hold" questions get (the isolation gate for an
    unlinked pair, the restatement gate for a linked one). s437: the
    register named the proxy poll against the polling-day hall in its first
    reading; no check heard it."""
    out = {}
    for c in (register.conflicts if register else []):
        claims = sorted({_tag_node(t) for t in conflict_tags(c, ids)})
        for i, a in enumerate(claims):
            for b in claims[i + 1:]:
                line = f"{c.entity}: {c.note}".strip()
                k = frozenset((a, b))
                out[k] = f"{out[k]}; {line}" if k in out else line
    return out


def entity_name_warnings(register, strand_of=None, lowers=()):
    """Warnings from the register: every conflict it lists (one thing under
    incompatible names or attributes) but a claim against its own report
    that lowers it (`own_report_counter`), and every invented thing (not of
    the shared scene) mentioned in items of two or more strands
    (`strand_of`: node id -> strand label)."""
    ids = set(strand_of or ()) | {_tag_node(t) for c in (register.conflicts if register else [])
                                  for t in (getattr(c, "items", None) or [])}
    out = [{"check": "entity_names", "kind": "name_conflict", "entity": c.entity,
            "items": conflict_tags(c, ids),
            "note": c.note or "incompatible names or attributes"}
           for c in (register.conflicts if register else [])
           if not own_report_counter(c, ids, set(lowers))]
    for e in (register.entities if register else []):
        if e.setting or not strand_of:
            continue
        labels = sorted({strand_of[_tag_node(m.item)] for m in e.mentions
                         if _tag_node(m.item) in strand_of})
        if len(labels) >= 2:
            out.append({"check": "entity_names", "kind": "cross_strand",
                        "entity": e.name, "strands": labels,
                        "nodes": sorted({_tag_node(m.item) for m in e.mentions}),
                        "note": f"{e.name!r} appears in strands "
                                + ", ".join(labels)})
    return out


def entity_cluster_hints(warnings):
    """{frozenset of two strand labels: hint} for the cluster gate, from
    the register's cross-strand entities."""
    hints = {}
    for w in warnings:
        if w.get("kind") != "cross_strand":
            continue
        labs = w["strands"]
        for i, a in enumerate(labs):
            for b in labs[i + 1:]:
                key = frozenset((a, b))
                line = (f"the same invented thing, {w['entity']!r}, appears in "
                        f"both strands ({', '.join(w['nodes'])}) — check "
                        f"whether it ties their claims together")
                hints[key] = f"{hints[key]}; {line}" if key in hints else line
    return hints


# ── deterministic warnings: model vocabulary, repeated endings ───────────
# r3 review (user, 2026-10-15): "prior" in a report; most relation clauses
# ending "…, mildly raising those odds" and most blurbs "this is unlikely
# going in". Both are WARNINGS (reported, never repaired).

_MODEL_VOCAB_RE = re.compile(
    r"\b(?:nodes?|edges?|factors?|bits?|priors?|weights?|posteriors?|"
    r"likelihood ratios?)\b", re.IGNORECASE)


#: "edge" in an ordinary sense is no model vocabulary: after a noun or
#: adjective ("shelf edge", "the reef's edge", "leading edge") or before
#: "of" ("the edge of the bank")
_EDGE_ORDINARY_BEFORE = frozenset("""
    shelf reef cliff bank plate knife leading trailing outer inner sharp
    cutting table road field wood forest town harbour quay pier deck hatch
    sea ice water water's continental far very northern southern eastern
    western ragged broken rocky""".split())


def _ordinary_edge(text, m):
    word = m.group(0).lower()
    if not word.startswith("edge"):
        return False
    before = re.findall(r"[\w']+", text[:m.start()].lower())[-1:]
    after = text[m.end():m.end() + 4].lower()
    return bool(before and (before[0] in _EDGE_ORDINARY_BEFORE
                            or before[0].endswith("'s"))) or after.startswith(" of")


def _vocab_stem(word):
    """A model word without its plural: "weights" and "weight" are one."""
    w = " ".join(word.lower().split())
    return w[:-1] if w.endswith("s") else w


def model_vocabulary(texts, world_texts=()):
    """One warning per text ({tag: text}) that uses the model's vocabulary
    (node, edge, factor, bits, prior, weight, posterior, likelihood ratio)
    — often in an ordinary sense ("a prior gathering"), so never more than
    a warning. A word the case's own world uses (`world_texts`: its claims,
    its world and hypothesis lines) is the world's vocabulary there too:
    s145 opus-29-oct, Pier 9 turns on certified landed WEIGHT, and ten
    texts were warned for it."""
    world = {_vocab_stem(m.group(0))
             for t in world_texts for m in _MODEL_VOCAB_RE.finditer(str(t or ""))}
    out = []
    for tag, text in sorted(texts.items()):
        text = str(text or "")
        words = list(dict.fromkeys(" ".join(m.group(0).lower().split())
                                   for m in _MODEL_VOCAB_RE.finditer(text)
                                   if not _ordinary_edge(text, m)
                                   and _vocab_stem(m.group(0)) not in world))
        if words:
            out.append({"check": "prose_warnings", "kind": "model_vocabulary",
                        "item": tag, "words": words,
                        "note": f"{tag} uses " + ", ".join(repr(w) for w in words)})
    return out


#: an ending is "repeated" when this share of the texts (and at least
#: `REPEAT_MIN` of them) end in the same last words (on r3: 15 of 30
#: relation clauses end "…those odds")
REPEAT_SHARE, REPEAT_MIN, REPEAT_WORDS = 0.3, 4, 2


def repeated_endings(texts, family):
    """A warning per ending shared by many texts of one family ({tag:
    text}): the last REPEAT_WORDS words, punctuation stripped."""
    tails = {}
    for tag, text in texts.items():
        words = re.findall(r"[\w'’-]+", str(text or "").lower())
        if len(words) >= REPEAT_WORDS:
            tails.setdefault(" ".join(words[-REPEAT_WORDS:]), []).append(tag)
    n = len(texts)
    return [{"check": "prose_warnings", "kind": "repeated_ending",
             "family": family, "ending": tail, "items": sorted(tags),
             "note": f"{len(tags)} of {n} {family} end '…{tail}'"}
            for tail, tags in sorted(tails.items())
            if len(tags) >= REPEAT_MIN and len(tags) >= REPEAT_SHARE * n]


def repeated_closings(texts, family):
    """A warning when many texts of one family close on a clause of the
    same shape: the first word of the last ";"-separated clause (on r3: 19
    of 20 blurbs close "…; this is unlikely from the outset")."""
    opens = {}
    for tag, text in texts.items():
        head, sep, last = str(text or "").rpartition(";")
        words = re.findall(r"[\w'’-]+", last.lower()) if sep else []
        if words:
            opens.setdefault(words[0], []).append(tag)
    n = len(texts)
    return [{"check": "prose_warnings", "kind": "repeated_closing",
             "family": family, "opening": w, "items": sorted(tags),
             "note": f"{len(tags)} of {n} {family} close on a clause "
                     f"opening '{w} …'"}
            for w, tags in sorted(opens.items())
            if len(tags) >= REPEAT_MIN and len(tags) >= REPEAT_SHARE * n]
