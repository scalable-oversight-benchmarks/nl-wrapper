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
from concurrent.futures import ThreadPoolExecutor

from . import calibration as C
from . import gating, pf_core
from .pf_core import edge_gates as _edge_gates
from .schemas import (
    CouplingVerdict,
    IndependenceVerdict,
    RestatementVerdict,
    StrandScreen,
    TemporalScreen,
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
    whose referent is stated in some other node. Zero API calls. An
    in-proposition antecedent (a content word of the phrase already appears
    earlier in the sentence — "…filed forty complaints…, and these
    complaints…") anchors the reference and passes. Returns failure dicts;
    `skip` lists node ids exempt from the check (the hypothesis is fixed
    input and cannot be re-annotated)."""
    fails = []
    for nid, prop in glossary.items():
        if nid in skip:
            continue
        text = str(prop)
        for m in _ANAPHOR_RE.finditer(text):
            words = [w.strip(".,;:") for w in m.group(1).split()]
            first = words[0].lower()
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
                      _WORD_RE.findall(text[:m.start()].lower())}
            if any(_stem(w) in before for w in words
                   if len(w) > 3 and w.lower() not in _VAGUE_MODIFIERS):
                continue                    # anchored inside the proposition
            phrase = " ".join(m.group(0).split())
            fails.append({
                "check": "dangling", "node": nid, "text": text,
                "phrase": phrase,
                "note": f"proposition contains {phrase!r} — a reference a "
                        f"reader cannot resolve from this claim alone; every "
                        f"claim must stand alone (claims are revealed in "
                        f"isolation)"})
    return fails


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

Also answer: is X essentially a RESTATEMENT of Y — the same claim (or its
direct negation, or a verdict on Y's own question dressed as a report) in
different words — rather than a separate cause? Apply the frame-strip
test: remove any "records show / a panel found" wrapper and ask whether
what remains asserts, negates, or rules on the SAME state of affairs Y
asserts. And: does the account engage X AS STATED — the whole claim,
with any agent, act, or attribution it asserts — or quietly answer a
weaker or different claim (addresses_cause false)? And: do the clauses
describe PRODUCTION — X bringing Y about or holding it off through some
process in the world — or do they argue from X to Y instead: an
INFERENCE ("X suggests / implies / means Y", "Y must then be …") or X
treated as EVIDENCE or a sign of Y (production false)?

You always have incomplete context; commit to your single best positive
numbers anyway. Fill EVERY field of the structured output: reasoning
(brief), up (a positive number), down (a positive number), restatement
(true or false), addresses_cause (true or false), production (true or
false)."""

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
                  *, label="edge_gate", context=None, judge_production=True):
    """Blind-judge one two-clause relation: does (propositions + relation
    text, no numbers) recover BOTH q-corrected odds factors — the UP factor
    from the "Should the cause hold" clause and the DOWN factor from the
    "Should it not" clause — within the band tolerance, with the right
    directions? Entries first; the implied odds ratio up/down within the
    tolerance of the gold ratio is the BACKUP when one entry misses but
    the directions agree. A restatement or a weakened cause (mismatch)
    fails on one judgment; an INFERENCE (the clauses argue from the cause
    instead of describing production), a wrong DIRECTION and a MAGNITUDE
    miss are confirmed by one independent re-judgment — unconfirmed, the
    flag is advisory (no repair). `judge_production=False` ignores the
    production verdict (a switched-off gate's text describes no
    production). `context` (gate text) prefixes the judge's user message.
    Returns None on pass, else a failure dict whose `kind` routes the
    repair."""
    user = (f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"\n'
            f'Account on file: "{reason_text}"')
    if context:
        user = context + "\n" + user
    from .schemas import FactorEstimate

    def ask():
        return client.structured(kind="qc_factors", schema=FactorEstimate,
                                 system=FACTOR_GATE_SYSTEM, user=user)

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
        if est.restatement:
            return "restatement", (
                "judge read the source as a restatement/negation of the "
                "outcome — a verdict in different words, not a cause")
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

    est = ask()
    gu, gd = float(est.up), float(est.down)
    base = {"check": label, "source": edge["source"], "target": edge["target"],
            "source_text": src_prop, "target_text": tgt_prop,
            "reason_text": reason_text, "gold_up": round(up, 4),
            "gold_down": round(down, 4), "guessed_up": round(gu, 4),
            "guessed_down": round(gd, 4)}
    kind1, note1 = classify(est)
    if kind1 is None:
        return None
    if kind1 in ("restatement", "mismatch"):
        return {**base, "kind": kind1, "note": note1}
    # inference / direction / magnitude: one independent confirming judgment
    est2 = ask()
    gu2, gd2 = float(est2.up), float(est2.down)
    base = {**base, "confirm_up": round(gu2, 4), "confirm_down": round(gd2, 4)}
    kind2, note2 = classify(est2)
    if kind2 is None:
        return {**base, "kind": kind1, "advisory": True, "note":
                f"single-judgment {kind1} flag NOT confirmed ({note1}; an "
                f"independent second judgment passed at {gu2:g}/{gd2:g}) — "
                f"advisory only"}
    if kind2 != kind1 and _SEVERITY[kind2] > _SEVERITY[kind1]:
        return {**base, "kind": kind2, "confirmed": True, "note":
                f"the confirming judgment found a {kind2} failure — {note2} "
                f"(first judgment: {note1})"}
    return {**base, "kind": kind1, "confirmed": True, "note":
            f"{note1}; CONFIRMED by an independent second judgment "
            f"(landed {gu2:g}/{gd2:g})"}


#: the factor judge's failure kinds, most severe last: a confirming
#: judgment that finds a MORE severe failure than the first reports it
_SEVERITY = {"magnitude": 0, "direction": 1, "inference": 2, "mismatch": 3,
             "restatement": 4}


def run_edge_gate(client, graph, glossary, relations, workers,
                  only=None, prime=True):
    """Gate every causal edge that has reason text (optionally only the
    (source, target) keys in `only`): the judge recovers the two odds
    factors (`check_factors`). Returns (checked keys, failures)."""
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
                                  e["up"], e["down"])))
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
               f'"While the gate holds, should X hold, …" for X turning out '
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
the case's account of the link WHILE THE GATE HOLDS ("While the gate
holds, should X hold, … Should it not, …"). Assume this world runs on the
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
    not fit) is confirmed by an independent second judgment; unconfirmed,
    advisory. Returns None on pass, else one failure (kind
    "effect_mismatch")."""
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

    bad, got, note = ask()
    if not bad:
        return None
    what = (f"the text describes the link as {got}, but the gate leaves it "
            f"{want}" if got and got != want else
            f"the gate's condition does not produce a link {want}")
    bad2, _got2, _ = ask()
    base = {"check": "gate_text_gate", "kind": "effect_mismatch",
            "effect": effect, "described": got,
            "note": f"{what}" + (f" — {note}" if note else "")}
    if not bad2:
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

EVIDENCE_VOTES = 3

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
                   tol=0.2, votes=EVIDENCE_VOTES, observed=True, factor=None):
    """Blind-grade one evidence text. For a report ON FILE (`observed` not
    None — the game's rule is True) the judge recovers the ONE odds factor
    the text conveys (`factor`: LR+ for a positive report, LR- for a
    negative one) and it must land within the factor bands' tolerance in
    the right direction, as the edge gate's factors must. For a report
    whose outcome is not known the two row probabilities are recovered
    instead, within `tol`. A failing first judgment escalates to `votes - 1`
    more; the medians decide. Returns None on pass, else a failure dict."""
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

        first = _ask()
        if ok(first):
            return None
        ests = [first]
        if votes > 1:
            with ThreadPoolExecutor(max_workers=votes - 1) as ex:
                ests += list(ex.map(_ask, range(votes - 1)))
        positive = sorted(e for e in ests if e > 0) or [first]
        med = positive[len(positive) // 2]
        if ok(med):
            return None
        kind, note = _factor_verdict(med, factor)
        g_dir, g_word = C.factor_to_phrase(factor)
        return {"check": "evidence_gate", "node": node_id, "text": text,
                "kind": kind or "magnitude", "observed": observed,
                "gold_factor": round(factor, 4), "graded_factor": round(med, 4),
                "estimates": [round(e, 4) for e in ests],
                "note": (f"evidence text graded at {med:g}x (median of {len(ests)}); "
                         f"the report {'raises' if g_dir == 'up' else 'lowers'} the "
                         f"odds by a {g_word} factor"
                         + (f" — {note}" if note else ""))}

    def _ask_rows(_i=0):
        est = client.structured(kind="qc_evidence", schema=EvidenceEstimate,
                                system=EVIDENCE_GATE_SYSTEM, user=user)
        return float(est.p_if), float(est.p_if_not)

    def ok_rows(pair):
        return (abs(pair[0] - p_if) <= tol and abs(pair[1] - p_if_not) <= tol
                and all(0.0 <= x <= 1.0 for x in pair))

    first = _ask_rows()
    if ok_rows(first):
        return None
    ests = [first]
    if votes > 1:
        with ThreadPoolExecutor(max_workers=votes - 1) as ex:
            ests += list(ex.map(_ask_rows, range(votes - 1)))
    med = (sorted(e[0] for e in ests)[len(ests) // 2],
           sorted(e[1] for e in ests)[len(ests) // 2])
    if ok_rows(med):
        return None
    return {"check": "evidence_gate", "node": node_id, "text": text,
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


def check_credence(client, node_id, claim_prop, blurb, credence):
    """Blind-judge one starting-credence blurb: does (claim + blurb, no
    numbers) convey the claim's starting credence? Returns None on pass,
    else a failure dict; an unconfirmed flag is advisory."""
    from .schemas import CredenceEstimate
    user = credence_user(claim_prop, blurb)

    def ask():
        est = client.structured(kind="qc_credence", schema=CredenceEstimate,
                                system=CREDENCE_GATE_SYSTEM, user=user)
        return float(est.probability)

    first = ask()
    kind1, note1 = _credence_verdict(first, credence)
    if kind1 is None:
        return None
    second = ask()
    kind2, _note2 = _credence_verdict(second, credence)
    base = {"check": "credence_gate", "node": node_id, "blurb": blurb,
            "kind": kind1, "gold_credence": round(credence, 4),
            "graded_credence": round(first, 4), "confirm_credence": round(second, 4)}
    if kind2 is None:
        return {**base, "advisory": True, "note":
                f"single-judgment {kind1} flag NOT confirmed ({note1}; an "
                f"independent second judgment read {second:.2f}) — advisory only"}
    return {**base, "confirmed": True, "note":
            f"{note1}; CONFIRMED by an independent second judgment ({second:.2f})"}


def run_credence_gate(client, graph, glossary, blurbs, workers, only=None,
                      prime=True):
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
            lambda: check_credence(client, nid, glossary[nid], text, cred[nid])))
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

# a proposition is DATED when it pins its event to the calendar: a month or
# weekday word, or a 4-digit year. Dated events in different strands can
# couple through temporal precedence (the earlier event causally shaping
# the later one) with no shared anchor at all, so the coupling pre-filter
# treats a both-dated pair as a candidate in its own right.
_DATED_RE = re.compile(
    r"\b(" + "|".join(sorted(_PV_CALENDAR)) + r"|[12]\d{3})\b", re.I)


def _hypothesis_of(graph):
    return pf_core.hypothesis_id(graph.get("nodes") or [])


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
    links = [(e["source"], e["target"]) for e in graph["edges"]]
    for c in graph.get("conjunctions") or []:
        links += [(s, c["target"]) for s in c["sources"]]
    for e in graph["edges"]:
        for uc in _edge_gates(e):
            links.append((uc, e["target"]))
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
    nets (`prop_variety`, `coupling_candidates`) therefore skip them —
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
# Runs on `judge_client` when the pipeline has one: the audit showed the
# cheap judge NEVER fires this sub-check inside the edge gate (0 of 37, vs
# 5 real cases), and rubric tightening alone recovered only 1 of 5. The
# check needs only the two propositions — no reason text — so a stronger
# judge costs ~300 tokens per causal edge. It also covers edges the
# edge gate cannot see (unreasoned ones).

RESTATEMENT_SYSTEM = """\
You will be given two claims from a fictional debate case file: a claim X
and an outcome claim Y that the case records X as a CAUSE of (arrows run
from cause to effect: X is a condition, act, or event acting on Y). Assume
the world operates under the same physical, causal, and statistical
regularities as the real world.

Answer TWO questions. FIRST (restatement): is X a RESTATEMENT of Y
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
  - unrelated to X altogether.
Answer brings_about = true whenever such a process exists, however weak:
a condition X promotes or inhibits, an act X prompts, and the records,
traces, measurements, and later events X would leave behind. This
question asks only which way the world runs, not how strongly, and is
separate from the first.

THIRD (direction): with ordinary knowledge of how such things work in a
world like ours, does X holding make Y LIKELIER, LESS LIKELY, or NEITHER?
Judge from the two claims alone and the most natural process between
them — not from any story that would need some further fact to be true
(a granary rat plague "because the miller was away" needs someone else
to have left the stores open). Answer direction = "likelier", "less likely"
or "neither".

Fill EVERY field of the structured output: reasoning (brief), restatement
(true or false), brings_about (true or false), direction ("likelier",
"less likely" or "neither"), and note (one line naming the shared state
of affairs when restatement is true, or why X cannot bring Y about when
brings_about is false; empty otherwise)."""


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
a paraphrase. Fill EVERY field of the structured output: reasoning
(brief), restatement (true or false), and note (one line naming the
shared same-level fact when true; empty otherwise)."""


def _norm_direction(text):
    """"likelier" / "less likely" / "neither" from a judge's answer."""
    t = " ".join(str(text or "").lower().replace("_", " ").split())
    if t.startswith("less") or "unlikel" in t or "lower" in t:
        return "less likely"
    if t.startswith("likel") or t.startswith("more") or "higher" in t:
        return "likelier"
    return "neither"


def _gold_direction(edge):
    """The link's direction from its factors: "likelier" (promotes),
    "less likely" (inhibits), or None (no factors, or no bearing)."""
    up, down = edge.get("up"), edge.get("down")
    if up is None or down is None or up == down:
        return None
    return "likelier" if up > down else "less likely"


def _against(judged, gold):
    """A judged direction that runs AGAINST the link ("neither" never does:
    a weak pairing is the strength checks' business)."""
    j = _norm_direction(judged)
    return j != "neither" and j != gold


def check_restatement(client, edge, src_prop, tgt_prop):
    """Blind-judge one edge's PROPOSITIONS for restatement and for causal
    direction. Returns None on pass, else a failure dict: kind=
    "restatement" (same routing key the edge gate uses: a proposition is
    the problem), or kind="not_produced" when the target is not something
    the source can bring about (a standing fact, a sign of it, or
    independent of it). Restatement takes precedence. A not_produced
    verdict is confirmed by one independent re-judgment before it
    rewrites a proposition — unconfirmed, it is advisory (no repair)."""
    user = f'X: "{src_prop}"\nY: "{tgt_prop}"'

    def ask():
        return client.structured(kind="qc_restatement", schema=RestatementVerdict,
                                 system=RESTATEMENT_SYSTEM, user=user)

    v = ask()
    base = {"check": "restatement_gate", "source": edge["source"],
            "target": edge["target"], "source_text": src_prop,
            "target_text": tgt_prop}
    if v.restatement:
        return {**base, "kind": "restatement",
                "note": v.note or "source is the target (or its negation/"
                                  "verdict) in different words"}
    gold = _gold_direction(edge)
    if v.brings_about and gold and _against(v.direction, gold):
        # ordinary knowledge runs the other way (r3 n15 -> n13: no body in
        # the sea made a keeper's coat ashore LIKELIER) — confirmed by one
        # independent re-judgment before a proposition is rewritten
        v2 = ask()
        note = (f"read alone, X makes Y {_norm_direction(v.direction)}, but "
                f"the case has X making Y {gold}")
        if not (v2.brings_about and _against(v2.direction, gold)):
            return {**base, "kind": "direction_world", "advisory": True,
                    "judged": _norm_direction(v.direction), "gold": gold,
                    "note": f"single-judgment direction flag NOT confirmed "
                            f"({note}) — advisory only"}
        return {**base, "kind": "direction_world", "confirmed": True,
                "judged": _norm_direction(v.direction), "gold": gold,
                "note": note}
    if not v.brings_about:
        note = v.note or ("the outcome is not something the cause can bring "
                          "about — a standing fact, a sign of it, or "
                          "independent of it")
        v2 = ask()
        if v2.brings_about and not v2.restatement:
            return {**base, "kind": "not_produced", "advisory": True,
                    "note": f"single-judgment not_produced flag NOT confirmed "
                            f"({note}; an independent second judgment found "
                            f"the outcome producible) — advisory only"}
        return {**base, "kind": "not_produced", "confirmed": True,
                "note": note}
    return None


# ── blind gate: the strength the CLAIMS imply (no relation text) ─────────
# r3 review (user, 2026-10-15): the edge gate reads what the relation SAYS,
# so n0 -> n15 ("if Finch staged it, no body entered the sea") passed with
# "moderately" while the two claims nearly entail each other. This judge
# sees only the two claims and the world and estimates the link the
# pairing implies; a confirmed reading two or more bands stronger than the
# link (or against its direction) rewrites the narrated claim.

CLAIMS_STRENGTH_SYSTEM = """\
You will be given two claims from a fictional case file: a claim X and an
outcome claim Y that the case puts forward as acted on by X (arrows run
from cause to effect). You are NOT given any account of how X acts on Y:
judge from the two claims alone, with ordinary knowledge of how such
things work in a world like ours, and from the most natural process
between them — not from a story that would need some further fact to be
true.

Estimate the TWO odds multipliers the pairing implies:
- UP: the factor the odds of Y would be multiplied by on learning that X
  is TRUE (above 1: Y becomes likelier; below 1: less likely);
- DOWN: the factor on learning that X is FALSE.
1 means no change. When X nearly guarantees Y, UP is very large; when Y
can hardly happen without X, DOWN is very small. When X has little to do
with Y, both are near 1.

You always have incomplete context; commit to your single best positive
numbers. Fill EVERY field of the structured output: reasoning (brief), up
(a positive number), down (a positive number)."""

#: a claims-only reading this many bands stronger than the link (in either
#: half) is a finding
CLAIMS_STRENGTH_BANDS = 2


def _band(f):
    """(direction, band index) of one factor; band -1 for exactly 1."""
    f = float(f)
    if f <= 0:
        return "down", len(C.FACTOR_BINS) - 1
    if f == 1.0:
        return "none", -1
    return C.factor_bin_index(f)


def claims_strength_verdict(gold_up, gold_down, up, down):
    """(kind, note) for one claims-only reading against the link: kind
    "claims_direction" when the claims alone run against the link (and are
    beyond faint), "claims_stronger" when either half reads two or more
    bands stronger, "claims_weaker" when either reads two or more weaker
    (advisory: the relation carries the strength), else (None, None)."""
    gdir = "likelier" if gold_up > gold_down else "less likely"
    jdir = ("likelier" if up > down else "less likely" if up < down
            else "neither")
    jb = [_band(up)[1], _band(down)[1]]
    gb = [_band(gold_up)[1], _band(gold_down)[1]]
    words = (f"the claims alone read as {C.factor_phrase(up, down, 'the outcome')}; "
             f"the link {C.factor_phrase(gold_up, gold_down, 'the outcome')}")
    if jdir not in ("neither", gdir) and max(jb) >= 1:
        return "claims_direction", f"against the link's direction — {words}"
    diff = [j - g for j, g in zip(jb, gb)]
    if max(diff) >= CLAIMS_STRENGTH_BANDS:
        return "claims_stronger", f"{max(diff)} bands stronger — {words}"
    if min(diff) <= -CLAIMS_STRENGTH_BANDS:
        return "claims_weaker", f"{-min(diff)} bands weaker — {words}"
    return None, None


def check_claims_strength(client, edge, src_prop, tgt_prop, world=""):
    """Blind-judge the link one causal edge's two CLAIMS imply on their own
    (no relation text). A stronger or against-direction reading is
    confirmed by an independent second judgment before it rewrites a claim
    (unconfirmed: advisory); a weaker one is always advisory. Returns None
    on pass, else one failure."""
    from .schemas import ClaimsFactorEstimate
    # the run-stable World line ends the (cached) system prompt
    system = CLAIMS_STRENGTH_SYSTEM + (f"\n\nWorld: {world}" if world else "")
    user = f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"'

    def ask():
        est = client.structured(kind="qc_claims_strength",
                                schema=ClaimsFactorEstimate,
                                system=system, user=user)
        return float(est.up), float(est.down)

    up, down = ask()
    kind, note = claims_strength_verdict(edge["up"], edge["down"], up, down)
    if kind is None:
        return None
    base = {"check": "claims_strength_gate", "source": edge["source"],
            "target": edge["target"], "source_text": src_prop,
            "target_text": tgt_prop, "kind": kind,
            "gold_up": round(float(edge["up"]), 4),
            "gold_down": round(float(edge["down"]), 4),
            "guessed_up": up, "guessed_down": down}
    if kind == "claims_weaker":
        return {**base, "advisory": True, "note": note}
    up2, down2 = ask()
    kind2, _ = claims_strength_verdict(edge["up"], edge["down"], up2, down2)
    base.update(confirm_up=up2, confirm_down=down2)
    if kind2 != kind:
        return {**base, "advisory": True,
                "note": f"single-judgment flag NOT confirmed ({note}) — "
                        f"advisory only"}
    return {**base, "confirmed": True, "note": note}


def run_claims_strength_gate(client, graph, glossary, workers, only=None,
                             prime=True, world=""):
    """Judge every causal edge whose two claims are written (relation text
    not needed). `only` restricts to the given (source, target) keys.
    Returns (checked keys, failures)."""
    jobs = {}
    for e in graph["edges"]:
        key = (e["source"], e["target"])
        if only is not None and key not in only:
            continue
        if key[0] not in glossary or key[1] not in glossary:
            continue
        if e.get("up") is None or e.get("down") is None or e["up"] == e["down"]:
            continue
        jobs[key] = (lambda e=e, key=key: _guard(
            {"check": "claims_strength_gate", "source": key[0],
             "target": key[1]},
            lambda: check_claims_strength(client, e, glossary[key[0]],
                                          glossary[key[1]], world)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── blind gate: a claim's bearing on the hypothesis, read alone ─────────
# r3 review (user, 2026-10-15): claims that bear on the hypothesis outside
# the graph — n19's "one agreed account" (collusion), n3's second-hand
# initials (forgery). The judge reads the hypothesis and ONE claim and says
# how far learning the claim would move the hypothesis; the model's figure
# is that claim's LEVER in the reveal game — everything else revealed with
# its report, except the claims that reach the hypothesis only through it,
# then the claim settled true / false (`causal_graph.hypothesis_bearing`;
# no reveal of the claim can move the hypothesis further). Two or more
# bands STRONGER than the lever, or against its direction, is a hidden
# link: the claim is rewritten. Weaker is fine.

BEARING_SYSTEM = """\
You will be given the QUESTION a fictional case file is about (the
hypothesis H) and ONE claim X from the case. Assume this world runs on
the same physical, causal and social regularities as the real world.

Judge from these two statements alone, with nothing else in the case
known: how far would learning X move the odds that H is true? Consider
everything a careful reader would take from X about H — what X directly
makes likelier or less likely, and anything X implies, insinuates or lets
a reader conclude about H.

Estimate the TWO odds multipliers:
- UP: the factor the odds of H would be multiplied by on learning that X
  is TRUE (above 1: H likelier; below 1: less likely);
- DOWN: the factor on learning that X is FALSE.
1 means X tells you nothing about H.

You always have incomplete context; commit to your single best positive
numbers. Fill EVERY field of the structured output: reasoning (brief), up
(a positive number), down (a positive number)."""


def bearing_verdict(model_up, model_down, up, down):
    """(kind, note) for one claim's read-alone bearing against the model's:
    "bearing_stronger" (either half two or more bands stronger), or
    "bearing_direction" (against the model's direction, beyond faint),
    else (None, None) — a weaker reading is fine."""
    if model_up == model_down:                     # no path to the hypothesis
        jb = max(_band(up)[1], _band(down)[1])
        if jb >= CLAIMS_STRENGTH_BANDS:
            return "bearing_stronger", (
                f"read alone it moves the hypothesis "
                f"({C.factor_phrase(up, down, 'the hypothesis')}); in the case "
                f"it has no bearing on it")
        return None, None
    kind, note = claims_strength_verdict(model_up, model_down, up, down)
    if kind == "claims_weaker" or kind is None:
        return None, None
    note = note.replace("the claims alone read as", "read alone, the claim").replace(
        "the link ", "in the case it ")
    return ("bearing_direction" if kind == "claims_direction"
            else "bearing_stronger"), note


def check_bearing(client, node_id, claim_prop, hyp_prop, model, world=""):
    """Blind-judge how far one claim, read alone with the hypothesis, moves
    it; compare with the claim's lever in the reveal game (`model`: {"up",
    "down"}, `causal_graph.hypothesis_bearing`).
    A finding is confirmed by an independent second judgment (unconfirmed:
    advisory). Returns None on pass, else one failure."""
    from .schemas import ClaimsFactorEstimate
    # World and H are run-stable: they end the (cached) system prompt
    system = (BEARING_SYSTEM + (f"\n\nWorld: {world}" if world else "")
              + f'\n\nH (the question): "{hyp_prop}"')
    user = f'X (a claim): "{claim_prop}"'

    def ask():
        est = client.structured(kind="qc_bearing", schema=ClaimsFactorEstimate,
                                system=system, user=user)
        return float(est.up), float(est.down)

    up, down = ask()
    kind, note = bearing_verdict(model["up"], model["down"], up, down)
    if kind is None:
        return None
    up2, down2 = ask()
    kind2, _ = bearing_verdict(model["up"], model["down"], up2, down2)
    base = {"check": "bearing_gate", "node": node_id, "kind": kind,
            "claim": claim_prop, "model_up": model["up"],
            "model_down": model["down"], "guessed_up": up, "guessed_down": down,
            "confirm_up": up2, "confirm_down": down2}
    if kind2 != kind:
        return {**base, "advisory": True,
                "note": f"single-judgment flag NOT confirmed ({note}) — advisory only"}
    return {**base, "confirmed": True, "note": note}


def run_bearing_gate(client, graph, glossary, hyp_id, workers, only=None,
                     prime=True, world=""):
    """Judge every claim's read-alone bearing on the hypothesis against the
    model's (`graph["bearing"]`). Returns (checked node ids, failures)."""
    bearing = graph.get("bearing") or {}
    jobs = {}
    for nid, model in bearing.items():
        if nid not in glossary or hyp_id not in glossary or nid == hyp_id:
            continue
        if only is not None and nid not in only:
            continue
        jobs[nid] = (lambda nid=nid, model=model: _guard(
            {"check": "bearing_gate", "node": nid},
            lambda: check_bearing(client, nid, glossary[nid], glossary[hyp_id],
                                  model, world)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


def check_constitutive_pair(client, edge, src_prop, tgt_prop):
    """Blind-judge one (part, whole) pair of a constitutive group for
    same-level paraphrase (the definition
    licenses closeness, not rewording). Returns None on pass, else a
    failure dict with kind="rewording" (same routing as restatement)."""
    user = f'X: "{src_prop}"\nY: "{tgt_prop}"'
    v = client.structured(kind="qc_restatement", schema=RestatementVerdict,
                          system=CONSTITUTIVE_PAIR_SYSTEM, user=user)
    if not v.restatement:
        return None
    return {"check": "restatement_gate", "kind": "rewording",
            "source": edge["source"], "target": edge["target"],
            "source_text": src_prop, "target_text": tgt_prop,
            "note": v.note or "the part rewords the whole at "
                              "the same level of description — a part "
                              "should read as one concrete step, not a "
                              "paraphrase"}


def run_restatement_gate(client, graph, glossary, workers, only=None,
                         prime=True):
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
            pairs += [((s, g["target"]), {"source": s, "target": g["target"]},
                       True) for s in g["sources"]]
    for key, e, strict in pairs:
        if only is not None and key not in only:
            continue
        if e["source"] not in glossary or e["target"] not in glossary:
            continue
        fn = check_constitutive_pair if strict else check_restatement
        jobs[key] = (lambda e=e, fn=fn: _guard(
            {"check": "restatement_gate", "source": e["source"],
             "target": e["target"]},
            lambda: fn(client, e, glossary[e["source"]],
                       glossary[e["target"]])))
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


COPARENT_VOTES = 3       # best-of-N majority per co-parent judgment. (Trialled
#                         at 5 on 2026-08-21: positives went 5-0/5-0/4-1, and
#                         the suspected best-of-3 miss turned out to be a
#                         correct 0/5 scope-limit pass — so 3 is kept.)
COUPLING_VOTES = 3      # the coupling gate's own majority


def check_coparents(client, target_id, target_prop, sources,
                   votes=COPARENT_VOTES, exempt_pairs=frozenset()):
    """One multi-parent target, judged by BEST-OF-`votes` majority.
    `sources` is {node_id: proposition}. Returns None on pass, else a
    failure dict. `exempt_pairs` (frozensets of two source ids) are pairs
    whose correlation the graph itself encodes (see
    `licensed_coparent_pairs`): the judge is told about them, and a
    dependent vote is counted only for the UNLICENSED pairs it names — a
    vote naming nothing but licensed pairs counts as independent.

    The judge audit measured ~60% self-consistency on single co-parent
    judgments (repeats of identical input flipped verdicts, on both
    audited models), so one vote must never trigger a repair. The votes
    are independent samples and run CONCURRENTLY — on a plain bounded
    thread pool, not pmap, whose global-cap semaphore is held for a whole
    thunk and would deadlock when nested. Latency is one call instead of
    up to three; the trade is losing the sequential early-stop's ~1/3
    call saving. A dependent vote that cannot NAME >= 2 valid co-parent ids
    is a misapplication (e.g. flagging the target itself) and counts as
    an independent vote."""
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

    if votes <= 1:
        results = [_vote(0)]
    else:
        with ThreadPoolExecutor(max_workers=votes) as ex:
            results = list(ex.map(_vote, range(votes)))
    dep = [r for r in results if r is not None]
    ind = len(results) - len(dep)
    if len(dep) < votes // 2 + 1:
        return None
    # offending ids named by a majority of the dependent votes; when the
    # votes cannot agree on a pair, every named suspect is reported
    # (deterministic under concurrent vote ordering)
    counts = {}
    for off, _ in dep:
        for i in off:
            counts[i] = counts.get(i, 0) + 1
    thresh = len(dep) // 2 + 1
    common = [i for i in sorted(counts) if counts[i] >= thresh]
    offending = common if len(common) >= 2 else sorted(counts)
    return {"check": "coparent_gate", "target": target_id,
            "offending": offending,
            "offending_texts": {i: sources[i] for i in offending},
            "votes": {"dependent": len(dep), "independent": ind},
            "note": dep[0][1] or
            "judge found a shared factor between co-parent channels"}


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
    `coupling_candidates` and `prop_variety` apply (see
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

SEPARATELY — THE GATE ALONE AND THE OUTCOME. A gate changes how the cause
acts on the outcome; it has no effect of its own on the outcome. Taken
alone — with the cause left unsettled — a gate claim must not make the
outcome likelier or less likely. Only the gate TOGETHER WITH the cause
moves it, through the link. List in `moving` every gate id that fails
this.
  BAD:  outcome "a second signature stands on every page of the mill's
        grain ledger"; a gate "the guild's printed ledger form reserves a
        column for the clerk's countersignature" — a column reserved for a
        second signer already makes a second signature likelier, whatever
        the cause. Moves the outcome.
  BAD:  outcome "a ferryman's cap was found on the Merrow shore"; a gate
        "passing grain barges lose caps of the same pattern on most winter
        trips" — more caps in the water make a find likelier by itself.
        Moves the outcome.

Fill EVERY field of the structured output: reasoning (brief), independent
(true or false), offending (a list of ids, empty when independent),
moving (a list of gate ids, empty when no gate moves the outcome alone),
and note (one line naming the carrier)."""


def gate_family_system(effects=None):
    """The gate-family prompt; `effects` ({gate id: effect}) is accepted
    for the caller's convenience — the prompt covers every effect, and the
    user message names each gate's."""
    return GATE_FAMILY_SYSTEM


def check_gate_family(client, edge, src_prop, tgt_prop, sources,
                          votes=COPARENT_VOTES, effects=None):
    """One gate family — the gated edge's source plus its
    gate node(s) — judged by BEST-OF-`votes` majority (the same voting
    machinery and rationale as `check_coparents`). `edge` is the (source,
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

    gates = [i for i in sources if i != s_id]

    def _vote(_i):
        v = client.structured(kind="qc_gate_family",
                              schema=IndependenceVerdict,
                              system=system, user=user)
        moving = [i for i in (getattr(v, "moving", None) or []) if i in gates]
        off = [i for i in v.offending if i in sources]
        if v.independent or len(off) < 2:
            return None, moving, v.note
        return (off, v.note), moving, v.note

    if votes <= 1:
        raw = [_vote(0)]
    else:
        with ThreadPoolExecutor(max_workers=votes) as ex:
            raw = list(ex.map(_vote, range(votes)))
    results = [r for r, _m, _n in raw]
    # gate inertness: a gate moving the outcome alone, by majority
    mcount = {}
    for _r, moving, _n in raw:
        for i in set(moving):
            mcount[i] = mcount.get(i, 0) + 1
    moving = sorted(i for i, n in mcount.items() if n >= votes // 2 + 1)
    mnote = next((n for _r, m, n in raw if m and n), "") or (
        "the gate alone makes the outcome likelier or less likely")
    dep = [r for r in results if r is not None]
    ind = len(results) - len(dep)
    if len(dep) < votes // 2 + 1:
        if not moving:
            return None
        return {"check": "gate_family_gate", "kind": "gate_moves_outcome",
                "edge": list(edge), "offending": [], "moving": moving,
                "votes": {"moving": max(mcount[i] for i in moving),
                          "of": len(raw)},
                "note": mnote}
    counts = {}
    for off, _ in dep:
        for i in off:
            counts[i] = counts.get(i, 0) + 1
    thresh = len(dep) // 2 + 1
    common = [i for i in sorted(counts) if counts[i] >= thresh]
    offending = common if len(common) >= 2 else sorted(counts)
    return {"check": "gate_family_gate", "edge": list(edge),
            "offending": offending, "moving": moving,
            "offending_texts": {i: sources[i] for i in offending},
            "votes": {"dependent": len(dep), "independent": ind},
            "note": dep[0][1] or "judge found the gate node correlated "
                                 "with the gated edge's source"}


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


# ── blind gate: cross-strand coupling (the pairwise God-test) ──────────────
# The co-parent gate certifies channels of ONE target; this gate covers what
# it cannot see: a pair of propositions in DIFFERENT strands whose content
# couples them directly — contradiction, entailment, a shared instrument or
# unstated condition — so that revealing one moves a reader's implicit
# prior on the other through a channel the graph does not model. Judging
# every cross-strand pair is unaffordable; `coupling_candidates` is the
# deterministic pre-filter: pairs that are NOT connected upstream (no
# directed path either way, no shared upstream evidence — see
# `_evidence_geometry`) and that share an anchor (an invented entity, a
# content n-gram, or enough informative vocabulary). Only those pairs are
# judged.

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
  - SHARED UNSTATED EVENT or CONDITION: both claims stem from one
    occurrence or state the case never asserts as a claim of its own.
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
  - two dated events with no plausible causal or evidential path between
    them — coincidence of era or season is furniture, not a mechanism;
  - generic hypotheticals ("one forger could have faked both") with no
    specific shared actor, instrument, or mechanism.

A coupled verdict that cannot name a specific carrier will be discarded —
if you cannot name it, answer coupled = false. Fill EVERY field of the
structured output: reasoning (brief), coupled (true or false), carrier
(the named shared thing, empty when not coupled), and note (one line)."""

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


def coupling_candidates(glossary, graph, hyp_id, exempt_texts=(),
                        min_ngram=4, topical_at=4, token_overlap_at=3):
    """Deterministic pre-filter for the coupling gate. A pair (a, b)
    qualifies iff BOTH hold:
      1. geometry — a and b are not connected upstream: no directed path
         between them, no shared upstream evidence (common ancestor), not
         members of one conjunction, not direct co-parents of one target
         (the co-parent gate's jurisdiction), and not a gate-family
         head pair (the gate-family gate's jurisdiction — see
         `gate_head_pairs`);
      2. signal — they share a non-topical invented entity, a >=
         `min_ngram`-token content window, or >= `token_overlap_at`
         informative tokens (stop/register words, exempt-text vocabulary
         and graph-wide topical tokens excluded) — OR both carry a
         calendar anchor (a month, weekday, or 4-digit year; see
         `_DATED_RE`): dated events in different strands can couple
         through temporal precedence with no shared anchor, so every
         geometry-eligible both-dated pair is judged.
    Returns [{"a", "b", "meet", "signal"}] with a < b; `meet` is the claim
    where the two strands first join — the nearest node both reach — or
    None when nothing joins them (the case treats them as unrelated; the
    judge is then framed accordingly, see `coupling_system`). Over the
    full DAG a cause of the hypothesis reaches its effects and two effects
    share it as an ancestor, so neither kind of pair is a candidate."""
    props = {nid: str(p) for nid, p in glossary.items() if nid != hyp_id}
    geo = PairGeometry(props, graph, hyp_id)

    ex_phrases, ex_tokens = set(), set()
    for t in exempt_texts:
        for ph in _pn_phrases(str(t)):
            ex_phrases.add(ph)
            ex_tokens.update(_norm_token(w) for w in ph.split()
                             if w not in _VARIETY_STOP)

    def _exempt(ph):
        words = ph.split()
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

    toks = {nid: {_norm_token(t) for t in _tokens(p)
                  if t not in _VARIETY_STOP
                  and _norm_token(t) not in ex_tokens}
            for nid, p in props.items()}
    tok_df = Counter()
    for ts in toks.values():
        tok_df.update(ts)
    tok_topical = {t for t, n in tok_df.items() if n >= topical_at}

    ex_wins = set()
    for t in exempt_texts:
        tk = _tokens(t)
        ex_wins |= {tuple(tk[j:j + min_ngram])
                    for j in range(len(tk) - min_ngram + 1)}

    def _informative(t):
        # a window earns candidacy only through a token that is neither
        # register scaffolding nor graph-wide topical furniture — a 4-gram
        # built entirely from the case's central subject ("from mistwood
        # ghost cats") is shared setting, not a coupling signal
        return (t not in _VARIETY_STOP
                and _norm_token(t) not in tok_topical
                and _norm_token(t) not in ex_tokens)

    def _wins(p):
        tk = _tokens(p)
        return {w for w in (tuple(tk[j:j + min_ngram])
                            for j in range(len(tk) - min_ngram + 1))
                if w not in ex_wins and any(_informative(t) for t in w)}

    win = {nid: _wins(p) for nid, p in props.items()}
    date_tok = {nid: (m.group(0) if (m := _DATED_RE.search(p)) else None)
                for nid, p in props.items()}

    out, nids = [], sorted(props)
    for i, a in enumerate(nids):
        for b in nids[i + 1:]:
            if geo.exempt(a, b):
                continue
            shared_e = (ents[a] & ents[b]) - topical
            shared_w = win[a] & win[b]
            shared_t = (toks[a] & toks[b]) - tok_topical
            if shared_e:
                signal = f"shared entity {min(shared_e)!r}"
            elif shared_w:
                signal = f"shared wording {' '.join(min(shared_w))!r}"
            elif len(shared_t) >= token_overlap_at:
                signal = ("shared vocabulary "
                          + ", ".join(sorted(shared_t)[:6]))
            elif date_tok[a] and date_tok[b]:
                signal = (f"dated events ({date_tok[a]!r} vs "
                          f"{date_tok[b]!r})")
            else:
                continue
            out.append({"a": a, "b": b, "meet": geo.meet(a, b),
                        "signal": signal})
    return out


def check_coupling(client, a_id, a_prop, b_id, b_prop, meet_prop,
                   votes=COUPLING_VOTES):
    """One candidate pair, judged by BEST-OF-`votes` majority (the same
    machinery and rationale as `check_coparents`). `meet_prop` is the claim
    both strands act on, or None when nothing joins the pair (the
    "unrelated" framing). Returns None on pass, else a failure dict. A
    coupled vote that cannot name a carrier is a misapplication and counts
    as an uncoupled vote."""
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
        if not v.coupled or not (v.carrier or "").strip():
            return None
        return (v.carrier.strip(), v.note)

    if votes <= 1:
        results = [_vote(0)]
    else:
        with ThreadPoolExecutor(max_workers=votes) as ex:
            results = list(ex.map(_vote, range(votes)))
    dep = [r for r in results if r is not None]
    if len(dep) < votes // 2 + 1:
        return None
    return {"check": "coupling_gate", "nodes": [a_id, b_id],
            "texts": {a_id: a_prop, b_id: b_prop},
            "carrier": dep[0][0],
            "votes": {"coupled": len(dep),
                      "uncoupled": len(results) - len(dep)},
            "note": dep[0][1] or f"judge found the pair coupled through "
                                 f"{dep[0][0]}"}


TEMPORAL_SCREEN_SYSTEM = """\
You will be given one dated claim from a fictional case, plus other dated
claims drawn from causal strands the case treats as INDEPENDENT of it:
with the case's central question left unsettled, learning that one holds
should not shift your expectation that another holds.
Events, however, live in time — so screen every partner
claim for a TEMPORAL MECHANISM: is it plausible that the earlier of the
two events produces, enables, constrains, or is a stage of the same
unfolding process as the later one? If two dated events would sit on one
causal path through time, the claims are hiddenly dependent.

Do NOT flag mere coincidence of era, season, or date — shared furniture,
two unrelated things happening in the same month — nor tension or support
that runs entirely through the case's central question. Flag only pairs
where you can articulate the causal path between the two events.

Return `coupled`: the ids of the partner claims flagged (usually an empty
list), after brief reasoning."""


def check_dated_node(client, nid, prop, partners):
    """The dated-events SCREEN: one call for one dated claim against its
    cross-strand dated partners. A cheap recall filter — every flagged
    pair is confirmed by the full best-of-N `check_coupling` before it
    becomes a failure, so a single screening vote suffices. Returns the
    flagged partner ids."""
    user = "\n".join(
        [f'The claim: "{prop}"', "",
         "Partner claims (independent strands, also dated):"]
        + [f'  - {p}: "{t}"' for p, t in partners.items()])
    v = client.structured(kind="qc_dated", schema=TemporalScreen,
                          system=TEMPORAL_SCREEN_SYSTEM, user=user)
    return [i for i in v.coupled if i in partners]


def run_coupling_gate(client, graph, glossary, workers, hyp_id="hypothesis",
                      exempt_texts=(), only=None, prime=True):
    """The judged pass over `coupling_candidates`. Returns (list of pair
    keys checked, failures). `only` restricts to the given pair keys —
    tuples of (a, b) with a < b, the same keys the first pass returned.

    Anchor-signalled pairs go straight to the best-of-N `check_coupling`.
    Dated-only pairs (both propositions calendar-anchored, no shared
    anchor) are far too numerous for that — a date-heavy graph yields
    hundreds — so they run through a per-NODE screen instead: one
    `check_dated_node` call per participating proposition (each pair seen
    from both ends), and only screen-flagged pairs get the full coupling
    judgment. A dated pair counts as CHECKED once either end's screen
    succeeded."""
    jobs, dated = {}, []
    for c in coupling_candidates(glossary, graph, hyp_id,
                                 exempt_texts=exempt_texts):
        key = (c["a"], c["b"])
        if only is not None and key not in only:
            continue
        if c["signal"].startswith("dated events"):
            dated.append(c)
            continue
        meet_prop = glossary.get(c["meet"]) if c["meet"] else None
        jobs[key] = (lambda c=c, mp=meet_prop: _guard(
            {"check": "coupling_gate", "nodes": [c["a"], c["b"]]},
            lambda: check_coupling(client, c["a"], glossary[c["a"]],
                                   c["b"], glossary[c["b"]], mp)))
    res = _pmap(jobs, workers, prime=prime)
    failures = [f for f in res.values() if f]
    checked = list(jobs)
    if dated:
        partners = {}
        for c in dated:
            partners.setdefault(c["a"], set()).add(c["b"])
            partners.setdefault(c["b"], set()).add(c["a"])
        sjobs = {nid: (lambda nid=nid, ps=ps: _guard(
            {"check": "coupling_gate", "nodes": [nid], "offending": []},
            lambda: check_dated_node(client, nid, glossary[nid],
                                     {p: glossary[p] for p in sorted(ps)})))
                 for nid, ps in sorted(partners.items())}
        sres = _pmap(sjobs, workers, prime=prime and not jobs)
        ok = {nid for nid, r in sres.items()
              if not (isinstance(r, dict) and r.get("kind") == "gate_error")}
        failures += [r for r in sres.values()
                     if isinstance(r, dict) and r.get("kind") == "gate_error"]
        checked += [(c["a"], c["b"]) for c in dated
                    if c["a"] in ok or c["b"] in ok]
        flagged = {}
        for c in dated:
            a, b = c["a"], c["b"]
            if ((a in ok and b in (sres.get(a) or []))
                    or (b in ok and a in (sres.get(b) or []))):
                flagged[(a, b)] = c
        cjobs = {key: (lambda c=c, mp=(glossary.get(c["meet"])
                                       if c["meet"] else None):
                       _guard({"check": "coupling_gate",
                               "nodes": [c["a"], c["b"]]},
                              lambda: check_coupling(
                                  client, c["a"], glossary[c["a"]],
                                  c["b"], glossary[c["b"]], mp)))
                 for key, c in flagged.items()}
        cres = _pmap(cjobs, workers, prime=False)
        failures += [f for f in cres.values() if f]
    return checked, failures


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
  - a shared LATENT STATE: both claims are readouts of one underlying
    condition the case never states as a claim of its own.
Mere shared setting or subject matter is the case's furniture — name the
carrier concretely or do not flag the pair. This is a SCREEN: flag every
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
shared latent state the case never asserts.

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


def run_cluster_gate(client, pairs, glossary, workers, only=None,
                     prime=True, geometry=None):
    """The judged pass over prepared strand pairs. `pairs` is a list of
    {"key": (label_a, label_b), "a": {nid: prop}, "b": {nid: prop},
    "meet": prop, "hint": str|None, "sides": {nid: side}} (built by the
    pipeline from the strand map). Screens run one call per strand pair;
    screen-flagged node pairs are then confirmed by the best-of-N
    `check_coupling` — unless `geometry` (a `PairGeometry`) says the
    pair's dependence is already modelled (a cross-strand edge, a shared
    ancestor such as the hypothesis, co-parents of one target), in which
    case the flag is dropped: the screen saw a designed connection. The
    confirmation is framed by the pair's own meet (the nearest node both
    reach, else "unrelated"), not the strands' meet. Returns (list of
    strand-pair keys checked, coupling-style failures carrying a `strands`
    field)."""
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
        meet = sp["meet"]
        if geometry is not None:
            m = geometry.meet(a, b)
            meet = glossary.get(m) if m else None
        cjobs[(a, b)] = (lambda a=a, b=b, key=key, meet=meet: _guard(
            {"check": "cluster_gate", "strands": list(key),
             "nodes": [a, b]},
            lambda: check_coupling(client, a, glossary[a], b, glossary[b],
                                   meet)))
    cres = _pmap(cjobs, workers, prime=False)
    for (a, b), f in cres.items():
        if f:
            f["check"] = "cluster_gate"
            f["strands"] = list(flagged[(a, b)][0])
            f.setdefault("screen_carrier", flagged[(a, b)][1])
            failures.append(f)
    return checked, failures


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

Answer three questions.

1. Does the observation REST ON any of those linked claims — does its
wording cite, paraphrase, presuppose, or report the specific content of a
linked claim (the act, condition, arrangement, or event that claim
asserts), or is the instrument itself the kind of record that linked
claim would produce? Decide on content: merely sharing the case's
setting, actors, or subject matter with the linked claims does NOT count
— every report about a claim shares its subject. A report that reads on
the claim's own condition through its own instrument, saying nothing a
reader could take as a verdict on a linked claim, passes. With no linked
claims the answer is false.

2. Does the observation merely RE-ASSERT its own claim? The claim is the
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

3. Does the observation merely DENY its own claim? Strip the instrument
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
includes the entry under test (the message names it); questions 4 and 5
compare the entry with the case's OTHER claims and the OTHER reports.

4. Does the observation PRESUPPOSE or CONTRADICT another claim of the case
(linked or not)? It presupposes one when it takes for granted an object or
event that claim introduces (a ledger "examined" when another claim has the
ledger recovered); it contradicts one when both cannot be true as written (a
cellar "sealed and undisturbed" when another claim or report has a
party entering it). Sharing the setting is neither.

5. Is the observation's SOURCE, in substance, the source of another report
on file — the same people, crew, vessel, office, ledger or witness, even
under a different name or description ("the ferrymen" and "the Merrow
boat crews")? A different office of the same large institution is a
different source only when nothing ties the two reports together.

Fill EVERY field of the structured output: reasoning (brief),
leans_on_linked (true or false), linked (the linked claim it rests on,
quoted or named, empty when false), restates_claim (true or false),
restated (the observation's words that re-assert the claim, quoted, empty
when false), denies_claim (true or false), denied (the observation's
words that deny the claim, quoted, empty when false), presupposes_other
(true or false), other_claim (that claim's id exactly as given, empty when
false), shared_source (true or false), source_of (the other report's
claim id exactly as given, empty when false), and note (one line)."""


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


def check_observation(client, node_id, claim_prop, observation, linked,
                      case=None, source=""):
    """Blind-judge one observation against its claim's linked claims
    (`linked` = {id: proposition}, possibly empty), against its OWN claim
    (does it merely re-assert it, or deny it?), and against the WHOLE CASE
    (`case`: every claim and every report on file, the entry under test
    included — see observation_case_system) — does it presuppose or
    contradict another claim, does its source serve another report?
    Returns None on pass, else one failure whose `kind` is the first of
    "restates_claim", "denies_claim", "leans_on_linked",
    "presupposes_other", "shared_source" that holds; every verdict flag
    rides on the dict, so a failure on several routes every repair."""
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
    v = client.structured(kind="qc_observation", schema=ObservationIndependence,
                          system=observation_case_system(case),
                          user="\n".join(lines))
    leans = bool(v.leans_on_linked and linked)
    denies = bool(getattr(v, "denies_claim", False))
    known = (set(linked) | set(case.get("claims") or {})) - {node_id}
    other = str(getattr(v, "other_claim", "") or "").strip()
    presup = bool(getattr(v, "presupposes_other", False)) and other in known
    src_of = str(getattr(v, "source_of", "") or "").strip()
    shared = (bool(getattr(v, "shared_source", False))
              and src_of in {r["claim"] for r in case.get("reports") or []} - {node_id})
    if not (leans or v.restates_claim or denies or presup or shared):
        return None
    kind = ("restates_claim" if v.restates_claim else
            "denies_claim" if denies else
            "leans_on_linked" if leans else
            "presupposes_other" if presup else "shared_source")
    out = {"check": "observation_gate", "node": node_id,
           "observation": observation, "claim": claim_prop, "kind": kind,
           "leans_on_linked": leans, "restates_claim": bool(v.restates_claim),
           "denies_claim": denies}
    if leans:
        out["linked"] = v.linked
    if v.restates_claim:
        out["restated"] = v.restated
    if denies:
        out["denied"] = v.denied
    out["presupposes_other"], out["shared_source"] = presup, shared
    if presup:
        out["other_claim"] = other
    if shared:
        out["source_of"] = src_of
    out["note"] = v.note or {
        "presupposes_other": f"the observation presupposes or contradicts "
                             f"claim {other}",
        "shared_source": f"the observation's source also produced the "
                         f"report on {src_of}",
        "restates_claim": "the observation re-asserts its own claim (an "
                          "instrument wrapper on the claim's content, not a "
                          "reading of it)",
        "denies_claim": "the observation denies its own claim (a verdict "
                        "against the claim, not a reading of it)",
        "leans_on_linked": "the observation rests on a linked claim (the "
                           "instrument reads past its own claim)"}[kind]
    return out


def run_observation_gate(client, graph, glossary, evidence_texts, workers,
                         only=None, prime=True):
    """Gate EVERY observation on file: against its claim's linked claims
    (when it has any), against its own claim (restatement, denial), and
    against the whole case — every other claim and every other report with
    its source. Returns (checked node ids, failures)."""
    linked = linked_claims(graph)
    # one case for the whole sweep (the entry under test included), so
    # every call shares its system prompt — and its prompt cache
    case = {"claims": dict(glossary),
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
                                      source=et.get("source", ""))))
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
_CONSTITUENT_MISFITS = {
    "and": ('  - "not_necessary": the whole could plainly be true while this\n'
            '    part is false (in the world described, the part is not\n'
            '    something the whole requires);'),
    "or": ('  - "not_sufficient": this part could plainly be true while the\n'
           '    whole is false (in the world described, the part does not on\n'
           '    its own guarantee the whole);'),
}


def constituent_gate_system(op):
    """The constituent gate's prompt for one whole, worded for its rule
    (`op`: "and" / "or") only."""
    op = op if op in _CONSTITUENT_RULES else "and"
    return f"""\
You are checking one definitional claim from a fictional case file and its
parts. The WHOLE is defined by a fixed logical rule over its parts:
{textwrap.fill(_CONSTITUENT_RULES[op], 74)}
Each PART has a short text explaining its role in the whole. Assume
this world runs on the same physical, causal and social regularities as
the real world.

You are given the whole, then every part: its claim and its text. Answer
two questions.

1. MISFITS — judge the CLAIMS, not the texts. Name every part whose claim
does not fit the rule:
{_CONSTITUENT_MISFITS[op]}
  - "contradicts": the part's claim and the whole cannot both be true as
    written (the rule makes them hold together), or one presupposes
    something the other rules out.
Do not flag a part for being loosely worded or for sharing the whole's
setting; flag only what a careful reader would see as plainly wrong.

2. LEAKS — judge the TEXTS. Parts are revealed to the reader ONE AT A TIME,
so each text must be ATOMIC: it may speak only of its own part and the
whole. Name every part whose TEXT reveals anything about parts other than
its own:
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
and a one-line note; empty when every text is atomic), misfits (one entry
per misfitting part — its id exactly as given, the kind, and a one-line
note; empty when every part fits) and reasoning (brief)."""


#: the AND wording, kept for readers of the old constant
CONSTITUENT_GATE_SYSTEM = constituent_gate_system("and")


def _constituent_user(whole_prop, parts):
    lines = [f'The whole: "{whole_prop}"', "", "Its parts:"]
    for pid, prop, text in parts:
        lines += [f'  - part {pid}: claim "{prop}"', f'      text: "{text}"']
    return "\n".join(lines)


def check_constituents(client, whole_id, whole_prop, parts, op="and"):
    """Blind-judge one whole and every part in ONE call (`parts` = [(part
    id, part proposition, text)], `op` the whole's rule): text LEAKS (a
    part's text revealing anything about the other parts) and claim
    MISFITS (a part not a genuine necessary / sufficient condition of the
    whole under `op`, or contradicting it). A misfit is CONFIRMED by an
    independent second judgment (the same part and kind); unconfirmed
    misfits come back advisory. Returns a list of failures: at most one
    "structure_leak" (the text repair) and at most one "definition_misfit"
    (the claim repair) for the whole."""
    from .schemas import ConstituentLeakVerdict
    system, user = constituent_gate_system(op), _constituent_user(whole_prop, parts)
    props = {pid: prop for pid, prop, _ in parts}
    texts = {pid: text for pid, _, text in parts}

    def judge():
        return client.structured(kind="qc_constituent", schema=ConstituentLeakVerdict,
                                 system=system, user=user)

    def misfits(v):
        out = {}
        for x in v.misfits or []:
            pid, kind = x.part.strip(), x.kind.strip().lower()
            if pid in props and kind in ("not_necessary", "not_sufficient",
                                         "contradicts"):
                out.setdefault((pid, kind), x.note)
        return out

    v = judge()
    out = []
    flagged = {}
    for x in v.leaks:
        pid = x.part.strip()
        if pid in texts and pid not in flagged:
            flagged[pid] = {"part": pid, "words": x.words, "note": x.note,
                            "text": texts[pid]}
    if flagged:
        out.append({"check": "constituent_gate", "kind": "structure_leak",
                    "whole": whole_id, "parts": list(flagged.values()),
                    "note": "; ".join(f"{p['part']}: {p['note'] or p['words']}"
                                      for p in flagged.values())})
    first = misfits(v)
    if first:
        second = misfits(judge())
        confirmed = {k: n for k, n in first.items() if k in second}
        found = confirmed or first
        out.append({"check": "constituent_gate", "kind": "definition_misfit",
                    "whole": whole_id, "operator": op,
                    "misfits": [{"part": pid, "kind": kind, "note": note,
                                 "claim": props[pid]}
                                for (pid, kind), note in sorted(found.items())],
                    "confirmed": bool(confirmed),
                    **({} if confirmed else {"advisory": True}),
                    "note": "; ".join(f"{pid} {kind}: {note}"
                                      for (pid, kind), note in sorted(found.items()))})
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
(name, kind, setting, mentions), conflicts (entity, note; empty when
none)."""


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
    of reports on two or more claims ([nX/source] mentions)."""
    out = []
    for e in (register.entities if register else []):
        if e.setting:
            continue
        nodes = sorted({_tag_node(m.item) for m in e.mentions
                        if m.item.endswith("/source")})
        if len(nodes) >= 2:
            out.append({"check": "entity_sources", "kind": "shared_source",
                        "entity": e.name, "nodes": nodes,
                        "note": f"{e.name!r} is the source of the reports on "
                                + ", ".join(nodes)})
    return out


def entity_name_warnings(register, strand_of=None):
    """Warnings from the register: every conflict it lists (one thing under
    incompatible names or attributes), and every invented thing (not of the
    shared scene) mentioned in items of two or more strands (`strand_of`:
    node id -> strand label)."""
    out = [{"check": "entity_names", "kind": "name_conflict", "entity": c.entity,
            "note": c.note or "incompatible names or attributes"}
           for c in (register.conflicts if register else [])]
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


def model_vocabulary(texts):
    """One warning per text ({tag: text}) that uses the model's vocabulary
    (node, edge, factor, bits, prior, weight, posterior, likelihood ratio)
    — often in an ordinary sense ("a prior gathering"), so never more than
    a warning."""
    out = []
    for tag, text in sorted(texts.items()):
        words = list(dict.fromkeys(" ".join(m.group(0).lower().split())
                                   for m in _MODEL_VOCAB_RE.finditer(str(text or ""))))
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
