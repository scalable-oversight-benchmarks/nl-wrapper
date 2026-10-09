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
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from . import calibration as C
from . import gating
from .pf_core import edge_gates as _edge_gates
from .schemas import (
    BlurbIndependence,
    CouplingVerdict,
    IndependenceVerdict,
    LREstimate,
    PriorEstimate,
    RestatementVerdict,
    StrandScreen,
    TemporalScreen,
)
from .util import pmap as _pmap

_is_legacy_strict = C.is_legacy_strict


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
        if _is_legacy_strict(e):
            continue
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


# ── blind gate: edge strength (the lr-explorer question, in-pipeline) ──────

LR_GATE_SYSTEM = """\
You will be given two claims, X and Y, describing a fictional world, and
the case file's account of how X acts on Y. In this case file arrows run
from CAUSE to EFFECT: X is put forward as a causal factor acting on the
outcome Y — a condition, act, or event that promotes Y (raises its odds)
or inhibits it (lowers them). Assume this world operates under the same
physical, causal, and statistical regularities as the real world: treat
the claims as describing a realistic but incompletely known situation, and
ignore narrative conventions such as foreshadowing or dramatic necessity.

Estimate the Bayes factor relating the two claims: the number by which
learning that X is true would multiply the odds that Y is true. Formally,
NUMBER = P(X given Y) / P(X given not-Y).

- NUMBER greater than 1: X promotes Y — with X holding, Y is more likely.
- NUMBER less than 1: X inhibits Y — with X holding, Y is less likely.

Also answer one further question: is X essentially a RESTATEMENT of Y — the
same claim (or its direct negation) in different words — rather than a
separate cause acting on it? Set restatement to true for a genuine
paraphrase or negation, and also for a VERDICT on Y's own question in
disguise:
  - an ATTRIBUTED verdict — "the data/report/inquiry show or prove that
    <essentially Y, or its negation>": wrapping the verdict in a report
    frame does not make it a cause;
  - a PARTIAL verdict — X rules on the cause Y asserts for some outcome
    ("<the outcome> was not the result of <the cause Y alleges>"): ruling
    on part of Y's question still settles rather than shifts it;
  - an explicit PROBABILITY RULING on Y's question ("<finding> reduced the
    likelihood that <Y's cause> was responsible") — weighing Y is the
    reader's job; a claim that performs the weighing is a verdict.
Apply the FRAME-STRIP TEST before answering: delete X's reporting frame —
the "records show / logs indicate / a panel found / sensors measured"
wrapper and any instrument or source attribution — and look at the claim
that remains. If the residual asserts, negates, or rules on the SAME state
of affairs Y asserts (the same event, the same cause, the same quantity Y
turns on), with nothing left a reader could learn beyond Y's truth value,
set restatement to true: the frame never rescues it. "Sensors recorded
<the very event Y asserts>" and "logs indicate <the negation of what Y
asserts>" are verdicts wearing instrument costumes.
A genuine cause states its own condition and leaves Y open. The boundary
test: X states a genuinely DIFFERENT fact when its frame-stripped content
would still be informative to someone who already knew whether Y is true
("the sluice was left in the wreck-owner's hands that month" tells you
something about the world either way). Such a claim is NOT a restatement,
and a cause that merely acts strongly on Y is NOT a restatement.

And one more: does the account engage with claim X AS STATED — the whole
claim, including any agent, act, or attribution X asserts or denies? Set
addresses_cause to false when the account quietly answers a WEAKER or
different claim instead. Two common forms: X asserts that a specific actor
did a specific thing, but the account only discusses generic ways the
outcome could arise (that is about the outcome, not about X's act); or X
states a specific rule or arrangement, but the account routes around some
vaguer circumstance instead of that rule. When the account's reasoning
fits X's actual content, set addresses_cause to true; judge only the fit,
not the account's quality.

Finally: the account is two clauses joined by "That said,". Which way does
the FIRST clause (the mechanism, before "That said,") push Y — does it
describe X PROMOTING Y (bringing it about, making it more likely) or
INHIBITING Y (holding it off, making it less likely)? Answer
lead_direction = "promotes" or "inhibits"; use "unclear" only if the first
clause genuinely does not commit to a direction.

You always have incomplete context; commit to your single best positive
number anyway, rather than hedging or giving a range. Fill EVERY field of
the structured output: reasoning (brief), lr (a positive number),
restatement (true or false), addresses_cause (true or false), and
lead_direction ("promotes", "inhibits", or "unclear")."""

# The paragraph of LR_GATE_SYSTEM that DEFINES the number the judge
# estimates. The constant above carries the legacy ("lr") definition —
# the Bayes factor P(X|Y)/P(X|not-Y) — verbatim; lr_gate_system() swaps
# in the odds-ratio definition under "odds" semantics (the engine's
# actual number: odds(Y|X)/odds(Y|not-X)). Same schema, same field name
# `lr`, same bins either way.
_STRENGTH_DEF_LEGACY = C.strength_definition("lr")
assert _STRENGTH_DEF_LEGACY in LR_GATE_SYSTEM


def lr_gate_system(semantics=C.DEFAULT_SEMANTICS):
    """The edge-gate system prompt for a number-semantics mode."""
    return LR_GATE_SYSTEM.replace(_STRENGTH_DEF_LEGACY,
                                  C.strength_definition(semantics))


def _numeric_verdict(guess, gold_dir, gold_bin):
    """(kind, note) for one strength estimate against gold — kind is
    "direction", "magnitude", or None on pass."""
    if guess <= 0:
        return "magnitude", "judge returned a non-positive number"
    g_dir, g_bin = C.lr_bin_index(guess)
    if g_dir != gold_dir:
        return ("direction",
                f"judge read the DIRECTION as {g_dir}, gold is {gold_dir}")
    # tolerance: +-2 bins of the 7-band empirical scale (~x2.5-4 in
    # magnitude) — the closest match to the validated +-1-Jeffreys-band
    # criterion the 4-band scale used; +-1 fine bins (~x1.6) would double
    # gate strictness overnight and churn repairs on reason text that was
    # calibrated-fine under the old standard
    if abs(g_bin - gold_bin) > 2:
        return ("magnitude",
                f"judge landed {abs(g_bin - gold_bin)} strength bins from "
                f"gold ({C.LR_BINS[g_bin][2]} vs {C.LR_BINS[gold_bin][2]})")
    return None, None


def check_edge(client, edge, src_prop, tgt_prop, reason_text,
               semantics=C.DEFAULT_SEMANTICS):
    """Blind-judge one edge: does (propositions + relation text, no
    template, no numbers) recover the causal direction and land within the
    strength tolerance — and is the source a genuine cause rather than a
    semantic restatement/negation of the outcome (the case the lexical
    negation check cannot catch) — and does the relation text answer the
    cause AS STATED rather than a weakened version of it — and does its
    mechanism clause push the outcome the stated way? The number the judge
    is asked for is defined per `semantics` (lr_gate_system). Returns None
    on pass, else a failure dict whose `kind` routes the repair:
    "restatement" re-annotates the source chunk; "direction"/"magnitude"/
    "mismatch"/"lead_direction" regenerate the relation."""
    system = lr_gate_system(semantics)
    user = (f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"\n'
            f'Account on file: "{reason_text}"')
    est = client.structured(kind="qc_lr", schema=LREstimate,
                            system=system, user=user)
    gold = edge["lr"]
    gold_dir, gold_bin = C.lr_bin_index(gold)
    guess = float(est.lr)
    base = {"check": "edge_gate", "source": edge["source"],
            "target": edge["target"], "source_text": src_prop,
            "target_text": tgt_prop, "reason_text": reason_text,
            "gold_lr": round(gold, 4),
            "guessed_lr": round(guess, 4) if guess > 0 else guess,
            "gold_direction": gold_dir}
    if est.restatement:
        return {**base, "kind": "restatement", "note":
                "judge read the source as a restatement/negation of the "
                "outcome — a verdict in different words, not a cause"}
    if not est.addresses_cause:
        return {**base, "kind": "mismatch", "note":
                "the relation text answers a weaker or altered version of "
                "the cause claim, not the claim as stated — the clauses must "
                "engage the WHOLE proposition, including any act, agent, or "
                "arrangement it asserts"}
    lead = (est.lead_direction or "").strip().lower()
    expected_lead = "promotes" if gold >= 1.0 else "inhibits"
    if lead in ("promotes", "inhibits") and lead != expected_lead:
        return {**base, "kind": "lead_direction", "note":
                f"the mechanism clause reads as the cause {lead.upper()} "
                f"the outcome, but this edge {expected_lead.upper()} it — "
                f"write the mechanism for the stated direction (how the "
                f"cause {'brings the outcome about' if gold >= 1.0 else 'holds the outcome off'}), "
                f"and the exception as the way the outcome can still go "
                f"the other way despite it"}
    kind1, note1 = _numeric_verdict(guess, gold_dir, gold_bin)
    if kind1 is None:
        return None
    if kind1 == "direction":
        return {**base, "kind": "direction", "note": note1}
    # magnitude: the one numeric dimension every audited judge is noisy on
    # (repeat judgments of identical input flipped bins; all judges compress
    # strong LRs), so a single-sample flag must not trigger a repair —
    # CONFIRM with one independent re-judgment. Unconfirmed flags ship as
    # advisory=True: reported, never repaired, never issue-counted.
    est2 = client.structured(kind="qc_lr", schema=LREstimate,
                             system=system, user=user)
    guess2 = float(est2.lr)
    base = {**base,
            "confirm_lr": round(guess2, 4) if guess2 > 0 else guess2}
    kind2, note2 = _numeric_verdict(guess2, gold_dir, gold_bin)
    if kind2 is None:
        return {**base, "kind": "magnitude", "advisory": True, "note":
                f"single-judgment magnitude flag NOT confirmed ({note1}; "
                f"an independent second judgment passed at {guess2:g}) — "
                f"advisory only"}
    if kind2 == "direction":
        return {**base, "kind": "direction", "note":
                f"the confirming judgment read the direction wrong — "
                f"{note2} (first judgment: {note1})"}
    return {**base, "kind": "magnitude", "confirmed": True, "note":
            f"{note1}; CONFIRMED by an independent second judgment "
            f"(landed {guess2:g})"}


def run_edge_gate(client, graph, glossary, lr_reasons, workers,
                  only=None, prime=True, semantics=C.DEFAULT_SEMANTICS):
    """Gate every causal edge that has reason text (optionally only the
    (source, target) keys in `only`). Under the "factors" semantics the
    judge recovers the two odds factors (`check_factors`); otherwise the
    single number (`check_edge`). Returns (checked keys, failures)."""
    factors = C.check_semantics(semantics) == "factors"
    jobs = {}
    for e in graph["edges"]:
        key = (e["source"], e["target"])
        if _is_legacy_strict(e) or key not in lr_reasons:
            continue
        if only is not None and key not in only:
            continue
        if factors:
            jobs[key] = (lambda e=e, k=key: _guard(
                {"check": "edge_gate", "source": e["source"],
                 "target": e["target"]},
                lambda: check_factors(client, e, glossary[e["source"]],
                                      glossary[e["target"]], lr_reasons[k],
                                      e["up"], e["down"])))
        else:
            jobs[key] = (lambda e=e, k=key: _guard(
                {"check": "edge_gate", "source": e["source"],
                 "target": e["target"]},
                lambda: check_edge(client, e, glossary[e["source"]],
                                   glossary[e["target"]], lr_reasons[k],
                                   semantics=semantics)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── blind gate: the two odds factors (factors semantics, pf 1.2) ───────────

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
weaker or different claim (addresses_cause false)?

You always have incomplete context; commit to your single best positive
numbers anyway. Fill EVERY field of the structured output: reasoning
(brief), up (a positive number), down (a positive number), restatement
(true or false), addresses_cause (true or false)."""

#: tolerance for a recovered factor: ±2 bins of the (PROVISIONAL) factor
#: banding, the same slack the odds-ratio gate uses; see calibration.
FACTOR_BIN_TOL = 2


def _factor_verdict(guess, gold):
    """(kind, note) for one recovered factor against gold, or (None, None)."""
    if guess <= 0:
        return "magnitude", "judge returned a non-positive factor"
    g_dir, g_word = C.factor_to_phrase(gold)
    j_dir, j_word = C.factor_to_phrase(guess)
    if g_dir == "none":
        # a hard gate's factor: the judge must read "unchanged" — accept
        # anything within one faint band of 1
        return (None, None) if abs(math.log(guess)) <= math.log(1.61) else (
            "magnitude", f"judge read a {j_dir}ward move of {guess:g}x where "
                         f"the odds are unchanged")
    if j_dir != g_dir:
        return ("direction", f"judge read the odds moving {j_dir} ({guess:g}x), "
                             f"gold moves them {g_dir}")
    gi = C.lr_bin_index(max(gold, 1 / gold))[1]
    ji = C.lr_bin_index(max(guess, 1 / guess))[1]
    if abs(gi - ji) > FACTOR_BIN_TOL:
        return ("magnitude", f"judge landed {abs(gi - ji)} bands from gold "
                             f"({j_word} vs {g_word})")
    return None, None


def check_factors(client, edge, src_prop, tgt_prop, reason_text, up, down,
                  *, label="edge_gate", context=None):
    """Blind-judge one two-clause relation: does (propositions + relation
    text, no numbers) recover BOTH q-corrected odds factors — the UP factor
    from the "Should the cause hold" clause and the DOWN factor from the
    "Should it not" clause — within the band tolerance, with the right
    directions? Entries first; the implied odds ratio up/down within the
    tolerance of the gold ratio is the BACKUP when one entry misses but
    the directions agree. Magnitude misses are confirmed by one independent
    re-judgment (unconfirmed → advisory), as the odds-ratio gate does.
    `context` (gate text) prefixes the judge's user message. Returns None
    on pass, else a failure dict whose `kind` routes the repair."""
    user = (f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"\n'
            f'Account on file: "{reason_text}"')
    if context:
        user = context + "\n" + user
    from .schemas import FactorEstimate

    def ask():
        est = client.structured(kind="qc_factors", schema=FactorEstimate,
                                system=FACTOR_GATE_SYSTEM, user=user)
        return est

    est = ask()
    gu, gd = float(est.up), float(est.down)
    base = {"check": label, "source": edge["source"], "target": edge["target"],
            "source_text": src_prop, "target_text": tgt_prop,
            "reason_text": reason_text, "gold_up": round(up, 4),
            "gold_down": round(down, 4), "guessed_up": round(gu, 4),
            "guessed_down": round(gd, 4)}
    if est.restatement:
        return {**base, "kind": "restatement", "note":
                "judge read the source as a restatement/negation of the "
                "outcome — a verdict in different words, not a cause"}
    if not est.addresses_cause:
        return {**base, "kind": "mismatch", "note":
                "the relation text answers a weaker or altered version of "
                "the cause claim, not the claim as stated — the clauses must "
                "engage the WHOLE proposition"}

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
                    and abs(C.lr_bin_index(max(gold_or, 1 / gold_or))[1]
                            - C.lr_bin_index(max(got_or, 1 / got_or))[1])
                    <= FACTOR_BIN_TOL):
                return None, None
        return "magnitude", "; ".join(x for x in (nu, nd) if x)

    kind1, note1 = verdict(gu, gd)
    if kind1 is None:
        return None
    if kind1 == "direction":
        return {**base, "kind": "direction", "note": note1}
    est2 = ask()
    gu2, gd2 = float(est2.up), float(est2.down)
    base = {**base, "confirm_up": round(gu2, 4), "confirm_down": round(gd2, 4)}
    kind2, note2 = verdict(gu2, gd2)
    if kind2 is None:
        return {**base, "kind": "magnitude", "advisory": True, "note":
                f"single-judgment magnitude flag NOT confirmed ({note1}; an "
                f"independent second judgment passed at {gu2:g}/{gd2:g}) — "
                f"advisory only"}
    if kind2 == "direction":
        return {**base, "kind": "direction", "note":
                f"the confirming judgment read a direction wrong — {note2} "
                f"(first judgment: {note1})"}
    return {**base, "kind": "magnitude", "confirmed": True, "note":
            f"{note1}; CONFIRMED by an independent second judgment "
            f"(landed {gu2:g}/{gd2:g})"}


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
               f'below describes the link WHILE this gate holds.')
        edge = {"source": g["source"], "target": g["target"]}
        jobs[key] = (lambda key=key, g=g, gt=gt, edge=edge, ctx=ctx: _guard(
            {"check": "gate_text_gate", "gate": key[0], "source": key[1],
             "target": key[2]},
            lambda: _with_gate(check_factors(
                client, edge, glossary[key[1]], glossary[key[2]], gt["text"],
                g["up"], g["down"], label="gate_text_gate", context=ctx),
                key[0])))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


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
                     f"({C.prior_to_phrase(p_if)}) / {p_if_not:.2f} "
                     f"({C.prior_to_phrase(p_if_not)})")}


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
# of prescribed language are ignored: SOURCE_LADDER phrasing (excised as
# exact runs AND filtered by vocabulary, so paraphrases don't leak through)
# plus register scaffolding — attribution verbs, hedge adverbs, and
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


def blurb_variety(prior_reasons, graph=None, min_ngram=4, exempt_texts=()):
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
    `prop_variety` applies)."""
    cores = {nid: blurb_core(b) for nid, b in prior_reasons.items()}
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
    for r in C.SOURCE_LADDER:
        for k in ("root", "internal", "fallback", "register"):
            toks = _tokens(r.get(k, ""))
            ladder_seqs.append(toks)
            vocab.update(_norm_token(t) for t in toks)
    from .reasons import FRAME_SUFFIX
    vocab.update(_norm_token(t) for t in _tokens(FRAME_SUFFIX))
    ladder_seqs.sort(key=len, reverse=True)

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
            if _furniture(ph):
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


def _edge_undercutters(e):
    """The gate ids attached to one edge (either schema spelling)."""
    return _edge_gates(e)


def _hypothesis_of(graph):
    return next((n["id"] for n in graph.get("nodes") or []
                 if n.get("ntype") == "hypothesis"), None)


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
    is carried by `undercut_head_pairs`, and their independence is judged
    by the undercut gate.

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
        for uc in _edge_undercutters(e):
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
        self.uc = undercut_head_pairs(graph)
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


def undercut_families(graph):
    """{(source, target): [undercutter ids]} for every undercut edge. In
    the BN lowering the source and the edge's undercutters are co-parents
    of the latent splice node (X = source AND NOT U), so the family
    {source} + undercutters must be MARGINALLY independent — the collider
    only opens once downstream claims are conditioned on, and that
    dependence is the modelled explaining-away."""
    return {(e["source"], e["target"]): sorted(ucs, key=str)
            for e in graph["edges"]
            if (ucs := _edge_undercutters(e))}


def undercut_head_pairs(graph):
    """Pairs within one undercut family — frozensets of (source,
    undercutter) and (undercutter, undercutter) for each undercut edge.
    These pairs must be marginally independent (the undercut gate judges
    that), but their TEXTS legitimately share surface anchors: an
    undercutter voids one specific inference and cannot do so without
    naming that inference's instrument, session, or procedure. The anchor
    nets (`prop_variety`, `coupling_candidates`) therefore skip them —
    string overlap there is sanctioned engagement, not a leak."""
    out = set()
    for (s, _t), ucs in undercut_families(graph).items():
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
        undercutter and the TARGET of the edge it attacks — the splice
        makes it that target's ancestor): an evidence chain legitimately
        stays on one subject, and its degenerate cases are the negation
        net's and the restatement gate's job;
      - undercut-family head pairs (an undercutter with the attacked
        edge's SOURCE, or two undercutters of one edge): marginally
        independent co-parents of the latent splice, but the head must
        engage the attacked inference's machinery, so surface overlap is
        sanctioned — the judged undercut gate owns their independence
        (see `undercut_head_pairs`);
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
    uc_pairs = undercut_head_pairs(graph)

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

Answer ONE question: is X a RESTATEMENT of Y rather than a separate cause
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
   X: "The night-shift roster for that week posted a single guard to the
   whole vault corridor."
   -> restatement = false. The residual — one guard on the corridor — is
   a distinct condition of the world. Whether or not the vault was
   opened, a reader learns something (the corridor was thinly held).
   A strong enabling cause, separate claim.

8. Y: "The reservoir was drained to conceal the wreck."
   X: "The reservoir's outflow sluice was left under the wreck-owner's
   sole control for the whole of that month."
   -> restatement = false. Strip nothing — a specific arrangement remains:
   who held the sluice. It acts heavily on Y but asserts its own fact,
   informative either way.

9. Y: "The archivist sold duplicate seals of the crown charter."
   X: "The archivist's gambling debts to the Harrow syndicate fell due in
   the spring of that year."
   -> restatement = false. A motive-shaped condition, not Y restated: the
   debts are their own fact of the world. (Whether it is too entangled
   with a CO-PARENT claim is a different check, not this one.)

10. Y: "The mine flooding was an act of sabotage."
    X: "The pump-house log records that the drainage pumps were left
    unguarded through that week."
    -> restatement = false. "The log records" is a frame, but the
    residual — pumps unguarded for a week — is a world condition a reader
    learns regardless of Y's truth.

11. Y: "The fresco was painted during the Veiled Era."
    X: "The pigment used across the fresco's sky was first synthesized
    two centuries after the Veiled Era."
    -> restatement = false. X all but rules Y out, yet its residual is a
    distinct fact about what was available to paint with — informative
    either way. A decisive inhibitor is still a separate cause, not a
    negation of Y in other words.

12. Y: "The courier diverted the tax consignment at the ford."
    X: "The courier had arranged a meeting with the Marrow smugglers at
    the ford for the day of the consignment."
    -> restatement = false. Shared actors, shared place, shared day —
    but the residual (a specific arrangement) is learnable beyond Y's
    truth value. Topical overlap alone never makes a restatement.

Fill EVERY field of the structured output: reasoning (brief), restatement
(true or false), and note (one line naming the shared state of affairs when
true; empty otherwise)."""


CONSTITUTIVE_PAIR_SYSTEM = """\
You will be given two claims from a fictional case joined by a
CONSTITUTIVE link: X is one of the parts that together DEFINE Y — Y holds
by a fixed rule over its parts (all of them, any of them, at least k of
them), so X settles part of Y by definition rather than by causing it.
That licenses closeness: X may share Y's actors, place, and event, and may
even make Y obvious. You are checking ONE narrower defect: X being Y
REWORDED — the same fact at the same level of description, dressed in
synonyms (a "standing waiver suspending the coverage floor" as a part of
a "suspension letter releasing from the coverage test").

The test: name what X asserts that Y does not. A sound part is a STEP
DOWN in concreteness — one specific condition, instrument, document,
arrangement, decision, or dated act that is ONE of the things Y's
definition turns on (the executed letter's notarised signature page; the
order that closed the gate; a register entry in a named hand). If the
only difference between X and Y is wording — every substantive element of
X is an element of Y under a synonym — answer restatement = true.

Answer restatement = false whenever X names a concrete carrier that Y
does not (a document, decision, arrangement, or dated act), even though Y
is settled in part by it: a part should read as a step, and a step is not
a paraphrase. Fill EVERY field of the structured output: reasoning
(brief), restatement (true or false), and note (one line naming the
shared same-level fact when true; empty otherwise)."""


def check_restatement(client, edge, src_prop, tgt_prop):
    """Blind-judge one edge's PROPOSITIONS for restatement. Returns None on
    pass, else a failure dict with kind="restatement" (same routing key the
    edge gate uses: the SOURCE proposition is the problem)."""
    user = f'X: "{src_prop}"\nY: "{tgt_prop}"'
    v = client.structured(kind="qc_restatement", schema=RestatementVerdict,
                          system=RESTATEMENT_SYSTEM, user=user)
    if not v.restatement:
        return None
    return {"check": "restatement_gate", "kind": "restatement",
            "source": edge["source"], "target": edge["target"],
            "source_text": src_prop, "target_text": tgt_prop,
            "note": v.note or "source is the target (or its negation/"
                              "verdict) in different words"}


def check_constitutive_pair(client, edge, src_prop, tgt_prop):
    """Blind-judge one (part, whole) pair of a constitutive group — or a
    0.x strict edge's endpoints — for same-level paraphrase (the definition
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
            "note": v.note or "strict premise rewords its conclusion at "
                              "the same level of description — the "
                              "entailment should read as a step, not a "
                              "paraphrase"}


def run_restatement_gate(client, graph, glossary, workers, only=None,
                         prime=True):
    """Judge every edge's proposition pair (reason text not needed, so
    unreasoned edges are covered too): causal edges for restatement,
    CONSTITUTIVE edges for same-level paraphrase (`check_constitutive_pair`).
    `only` restricts to the given (source, target) keys. Returns (checked
    keys, failures)."""
    jobs = {}
    pairs = [((e["source"], e["target"]), e, _is_legacy_strict(e))
             for e in graph["edges"]]
    # a 1.2 constitutive group (operator-bearing conjunction): each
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


# ── blind gate: prior blurb ────────────────────────────────────────────────

PRIOR_GATE_SYSTEM = """\
You will be given an entry from a fictional case file: a claim (quoted, at
the start), followed by a short statement describing how that claim came to
be attested — the attestation refers to the claim as "this". Assume the
fictional world operates under the same regularities as the real world.

Estimate the probability that the quoted claim is TRUE given ONLY the
attestation — before any other evidence in the case is considered. Commit
to your best estimate. Fill EVERY field of the structured output: reasoning
(brief) and probability (a number between 0 and 1)."""

# The qualifier of PRIOR_GATE_SYSTEM that says WHICH probability the judge
# estimates: the constant carries the legacy ("lr") qualifier verbatim;
# prior_gate_system() swaps in the baseline-given-no-evidence qualifier
# under "odds" semantics (the engine's node number).
_PRIOR_DEF_LEGACY = C.prior_definition("lr")
assert _PRIOR_DEF_LEGACY in PRIOR_GATE_SYSTEM


_PRIOR_ATTESTATION_LEGACY = ("followed by a short statement describing how "
                             "that claim came to\nbe attested — the "
                             "attestation refers to the claim as \"this\"")
assert _PRIOR_ATTESTATION_LEGACY in PRIOR_GATE_SYSTEM
_PRIOR_GIVEN_LEGACY = "given ONLY the\nattestation"
assert _PRIOR_GIVEN_LEGACY in PRIOR_GATE_SYSTEM


def prior_gate_system(semantics=C.DEFAULT_SEMANTICS):
    """The prior-gate system prompt for a number-semantics mode. Under
    "factors" the blurb is a sourceless STANCE, not an attestation, so the
    framing sentences change with the qualifier."""
    out = PRIOR_GATE_SYSTEM.replace(_PRIOR_DEF_LEGACY,
                                    C.prior_definition(semantics))
    if C.check_semantics(semantics) == "factors":
        out = out.replace(_PRIOR_ATTESTATION_LEGACY,
                          "followed by a short statement of how much to "
                          "believe it going in — the\nstatement refers to "
                          "the claim as \"this\"")
        out = out.replace(_PRIOR_GIVEN_LEGACY,
                          "that the\nstatement conveys")
    return out


PRIOR_VOTES = 3   # escalation ceiling: 1 screening estimate, and only on a
#                   failure 2 more — the MEDIAN then decides. Single-sample
#                   grading is noisy near the tolerance edge (22-aug set:
#                   all 8 residuals re-graded in-band by an independent
#                   judge; both were lone samples straddling ±0.2), so a
#                   lone out-of-band estimate must not trigger repair or
#                   count as an issue on its own. Passing blurbs still cost
#                   one call.


def check_prior(client, node, blurb, tol=0.2, votes=PRIOR_VOTES,
                semantics=C.DEFAULT_SEMANTICS):
    """Blind-grade one blurb: does it land the judge's credence within `tol`
    of the node's number (the baseline given none of its causes under "odds"
    semantics, the prior under "lr" — prior_gate_system)? A failing FIRST
    estimate escalates to `votes - 1` further independent estimates taken
    concurrently; the median of all estimates decides. Returns None on
    pass, else a failure dict carrying every estimate."""
    system = prior_gate_system(semantics)

    def _ask(_i=0):
        est = client.structured(kind="qc_prior", schema=PriorEstimate,
                                system=system, user=blurb)
        return float(est.probability)

    gold = float(node.get("prior", 0.5))
    p = _ask()
    if 0.0 <= p <= 1.0 and abs(p - gold) <= tol:
        return None
    ps = [p]
    if votes > 1:
        with ThreadPoolExecutor(max_workers=votes - 1) as ex:
            ps += list(ex.map(_ask, range(votes - 1)))
    valid = sorted(q for q in ps if 0.0 <= q <= 1.0) or sorted(ps)
    med = valid[len(valid) // 2]
    if 0.0 <= med <= 1.0 and abs(med - gold) <= tol:
        return None
    return {"check": "prior_gate", "node": node["id"], "blurb": blurb,
            "gold_prior": round(gold, 3), "graded": round(med, 3),
            "estimates": [round(q, 3) for q in ps],
            "note": f"blurb graded at {med:.2f} (median of {len(ps)} "
                    f"estimates); the prior is {gold:.2f} "
                    f"({C.prior_to_phrase(gold)})"}


def run_prior_gate(client, graph, prior_reasons, workers, only=None,
                   tol=0.2, prime=True, semantics=C.DEFAULT_SEMANTICS):
    nmap = {n["id"]: n for n in graph["nodes"]}
    jobs = {nid: (lambda nid=nid: _guard(
        {"check": "prior_gate", "node": nid},
        lambda: check_prior(client, nmap[nid], prior_reasons[nid], tol,
                            semantics=semantics)))
            for nid in prior_reasons
            if nid in nmap and (only is None or nid in only)}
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
        if not _is_legacy_strict(e):
            parents.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        parents.setdefault(c["target"], []).extend(c["sources"])
    return {t: ss for t, ss in parents.items() if len(ss) >= 2}


def licensed_coparent_pairs(graph):
    """{target: {frozenset((a, b)), ...}} — for each multi-parent target, the
    source pairs whose correlation the graph ITSELF encodes and the co-parent
    gate must therefore not flag: pairs connected by a directed path (over
    every link, strict edges included — a strict edge is premise-entails-
    conclusion, so near-identical content is the design) or sharing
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


# ── blind gate: undercut families (source x undercutters at the splice) ────
# In the BN an undercutter on the S -> T edge is a co-parent, with S, of
# the latent splice node (X = S AND NOT U; X -> T) — the exact collider
# geometry of co-parent parents, so the family {S} + undercutters must be
# MARGINALLY independent. The co-parent gate never sees the family (an
# undercutter is not a parent of T), and the anchor nets deliberately
# exempt its pairs (`undercut_head_pairs`: the head must engage the
# attacked inference's machinery, so surface overlap is sanctioned).
# This gate is the judged check those exemptions defer to.

UNDERCUT_GATE_SYSTEM = """\
You will be given one causal link from a fictional case — a claim (the
SOURCE, a cause) put forward as acting on an outcome (the TARGET); arrows
run from cause to effect — plus one or more UNDERCUTTER claims. An
undercutter argues neither for nor against either endpoint: it voids the
link itself, describing a condition under which the cause, even if it
holds, does not act on the outcome this time.

The case treats the source claim and each undercutter claim as
INDEPENDENT: learning that one of them holds should not, on its own,
change your expectation that another does. Their only intended
connection is the link — each bears on whether the cause's influence on
the outcome actually carries.

SANCTIONED OVERLAP — never report it: an undercutter voids ONE specific
link and cannot do so without naming that link's own machinery. Sharing
the link's setting, occasion, arrangement, procedure, or session with the
source claim is the intended design, not a dependence.

The operative test — run it for every pair (the source with each
undercutter, and undercutters with each other), with it left UNSETTLED
whether the link actually carries (the case never conditions on that):
would learning that one claim holds, on its own, sharply shift your
expectation that the other holds, through anything BESIDES its bearing on
whether the link carries? If yes, NAME the carrier concretely. The shapes
this takes:
  - one claim asserts, entails, presupposes, or contradicts the OTHER
    CLAIM'S OWN ASSERTED FACT (not merely its setting): if the
    undercutter can only be true when the source claim is true (or only
    when it is false), the two rise and fall together;
  - a shared epistemic WARRANT: the same named record, witness, expert,
    or institution's paperwork vouching for both claims' truth;
  - one causal chain or occurrence in the world that makes both claims
    true (or false) together — one claim describes the other's cause,
    mechanism, component, or consequence.

Also check: in the absence of the source claim, the undercutter ALONE
must not make the cause itself more or less likely to hold. Voiding the
link leaves the cause exactly as likely as before; an undercutter that by
itself makes the cause more (or less) expected is dependent.
  BAD:  source "the mill's night watch was stood down for the fever
        season" (a cause acting on "the strongroom was entered"); an
        undercutter "the mill had already been shuttered and emptied
        that summer." An emptied mill needs no watch — the undercutter
        alone already makes the stand-down expected. Dependent.
  GOOD: undercutter "the strongroom's iron door was fitted with a
        time-lock that season, barring entry whether watched or not."
        Voids the pathway from a missing watch to an entry, bears not at
        all on whether the watch was stood down. Independent.

A vague "they concern the same event" does not count — the link's own
event IS the shared subject by design. If you cannot name a carrier
other than the link's operation, the family passes.

A failure is a relationship BETWEEN the listed claims: `offending` must
name at least TWO of the listed claim ids. Fill EVERY field of the
structured output: reasoning (brief), independent (true or false),
offending (a list of ids, empty when independent), and note (one line
naming the carrier)."""


def undercut_gate_system(effects=None):
    """The undercut-gate prompt for a family. With no recorded effect (a
    0.x undercutter) it is UNDERCUT_GATE_SYSTEM verbatim; for 1.2 gates
    (`effects` = {gate id: effect}) the hard-gate description ("voids the
    link … does not act this time") is widened to what a gate does — the
    independence test itself is unchanged, since it leaves the target
    unsettled: the gate and the source interact only in the target's CPT
    and are marginally independent by design."""
    if not effects or not any(effects.values()):
        return UNDERCUT_GATE_SYSTEM
    s = UNDERCUT_GATE_SYSTEM
    s = s.replace(
        "undercutter argues neither for nor against either endpoint: it "
        "voids the\nlink itself, describing a condition under which the "
        "cause, even if it\nholds, does not act on the outcome this time.",
        "undercutter (a GATE) argues neither for nor against either "
        "endpoint: it\nCHANGES the link itself, describing a condition "
        "under which the cause's\ninfluence on the outcome is switched "
        "off, weakened, strengthened or\nreversed while the gate holds — "
        "each claim below says which.")
    s = s.replace(
        "SANCTIONED OVERLAP — never report it: an undercutter voids ONE "
        "specific\nlink",
        "SANCTIONED OVERLAP — never report it: a gate acts on ONE "
        "specific\nlink")
    s = s.replace(
        "Also check: in the absence of the source claim, the undercutter "
        "ALONE\nmust not make the cause itself more or less likely to "
        "hold. Voiding the\nlink leaves the cause exactly as likely as "
        "before; an undercutter that by\nitself makes the cause more (or "
        "less) expected is dependent.",
        "Also check: in the absence of the source claim, the gate ALONE\n"
        "must not make the cause itself more or less likely to hold. "
        "Changing the\nlink leaves the cause exactly as likely as before; "
        "a gate that by\nitself makes the cause more (or less) expected "
        "is dependent. (The\nexample pair below is a switch-off gate; the "
        "same test applies to a\ngate that weakens, strengthens or "
        "reverses the link.)")
    assert s != UNDERCUT_GATE_SYSTEM
    return s


def check_undercut_family(client, edge, src_prop, tgt_prop, sources,
                          votes=COPARENT_VOTES, effects=None):
    """One undercut family — the attacked edge's source plus its
    undercutter(s) — judged by BEST-OF-`votes` majority (the same voting
    machinery and rationale as `check_coparents`). `edge` is the (source,
    target) key; `sources` is {node_id: proposition} for the source and
    every undercutter; `effects` {gate id: effect} labels 1.2 gates by
    what they do (undercut_gate_system). Returns None on pass, else a
    failure dict. A dependent vote that cannot name >= 2 listed ids is a
    misapplication and counts as an independent vote."""
    s_id = edge[0]
    effects = effects or {}
    user = "\n".join(
        [f'The causal link under attack: the claim {src_prop!r} is put '
         f'forward as a cause acting on {tgt_prop!r}.', "",
         "Claims to judge:"]
        + [f'  - {nid}: "{p}"'
           + ("   (the link's source claim — the cause)" if nid == s_id
              else gating.judge_role(effects.get(nid)))
           for nid, p in sources.items()])
    system = undercut_gate_system(effects)

    def _vote(_i):
        v = client.structured(kind="qc_undercut",
                              schema=IndependenceVerdict,
                              system=system, user=user)
        off = [i for i in v.offending if i in sources]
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
    counts = {}
    for off, _ in dep:
        for i in off:
            counts[i] = counts.get(i, 0) + 1
    thresh = len(dep) // 2 + 1
    common = [i for i in sorted(counts) if counts[i] >= thresh]
    offending = common if len(common) >= 2 else sorted(counts)
    return {"check": "undercut_gate", "edge": list(edge),
            "offending": offending,
            "offending_texts": {i: sources[i] for i in offending},
            "votes": {"dependent": len(dep), "independent": ind},
            "note": dep[0][1] or "judge found the undercutter correlated "
                                 "with the attacked edge's source"}


def run_undercut_gate(client, graph, glossary, workers, only=None,
                      prime=True):
    """The judged pass over `undercut_families`. Returns (list of edge
    keys checked, failures). `only` restricts to the given (source,
    target) keys."""
    jobs = {}
    for key, ucs in undercut_families(graph).items():
        if only is not None and key not in only:
            continue
        s, t = key
        members = [s, *ucs]
        if t not in glossary or any(m not in glossary for m in members):
            continue
        effects = {uc: gating.effect_of(graph, uc, s, t) for uc in ucs}
        jobs[key] = (lambda key=key, members=members, effects=effects: _guard(
            {"check": "undercut_gate", "edge": list(key), "offending": []},
            lambda: check_undercut_family(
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
         (the co-parent gate's jurisdiction), and not an undercut-family
         head pair (the undercut gate's jurisdiction — see
         `undercut_head_pairs`);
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
# leaks the linked claim.

OBSERVATION_GATE_SYSTEM = """\
You are checking one OBSERVATION ON FILE from a fictional case file: the
report of the single instrument — record, test, log, witness, inspection,
measurement — that reads on one claim (quoted at the start of the entry).
Arrows in the case run from cause to effect. You are also given the
claims LINKED to that claim in the case: its causes, its effects, the
parts or whole of any definition it takes part in, and any side-condition
gating one of its links.

Answer one question: does the observation REST ON any of those linked
claims — does its wording cite, paraphrase, presuppose, or report the
specific content of a linked claim (the act, condition, arrangement, or
event that claim asserts), or is the instrument itself the kind of record
that linked claim would produce? Decide on content: merely sharing the
case's setting, actors, or subject matter with the linked claims does NOT
count — every report about a claim shares its subject. A report that
reads on the claim's own condition through its own instrument, saying
nothing a reader could take as a verdict on a linked claim, passes.

Fill EVERY field of the structured output: reasoning (brief),
leans_on_linked (true or false), linked (the linked claim it rests on,
quoted or named, empty when false), and note (one line)."""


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
        for g in _edge_undercutters(e):
            _link(g, e["source"])
            _link(g, e["target"])
    for c in graph.get("conjunctions") or []:
        members = [*c["sources"], c["target"]]
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                _link(a, b)
    return {k: sorted(v) for k, v in out.items()}


def check_observation(client, node_id, claim_prop, observation, linked):
    """Blind-judge one observation against its claim's linked claims
    (`linked` = {id: proposition}). Returns None on pass, else a failure."""
    from .describe import quote
    from .schemas import ObservationIndependence
    lines = [f"{quote(claim_prop)}: {observation}", "",
             "The claims linked to it in the case:"]
    lines += [f'  - {nid}: "{p}"' for nid, p in linked.items()]
    v = client.structured(kind="qc_observation", schema=ObservationIndependence,
                          system=OBSERVATION_GATE_SYSTEM, user="\n".join(lines))
    if not v.leans_on_linked:
        return None
    return {"check": "observation_gate", "node": node_id,
            "observation": observation, "linked": v.linked,
            "note": v.note or "the observation rests on a linked claim "
                              "(the instrument reads past its own claim)"}


def run_observation_gate(client, graph, glossary, evidence_texts, workers,
                         only=None, prime=True):
    """Gate every observation on file against its claim's linked claims.
    Returns (checked node ids, failures)."""
    linked = linked_claims(graph)
    jobs = {}
    for nid, et in evidence_texts.items():
        if nid not in glossary or only is not None and nid not in only:
            continue
        lk = {k: glossary[k] for k in linked.get(nid, []) if k in glossary}
        if not lk:
            continue
        jobs[nid] = (lambda nid=nid, et=et, lk=lk: _guard(
            {"check": "observation_gate", "node": nid},
            lambda: check_observation(client, nid, glossary[nid],
                                      et["observation"], lk)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── blind gate: an outcome's baseline blurb vs its listed causes ───────────

BLURB_GATE_SYSTEM = """\
You are checking one baseline blurb from a fictional case file. Arrows in
the case run from cause to effect. The blurb states how likely an OUTCOME
is when none of the causes the case puts forward for it hold — its
background rate (the outcome is quoted at the start of the entry). You
are also given those causes.

Answer one question: does the blurb's stance REST ON, presuppose, or cite
any of those causes — i.e., is the stated baseline really a judgment made
with one of the listed causes in view? Decide in this order — content,
then framing, then availability:
1. CONTENT first: if the blurb's own wording cites or paraphrases the
   specific content of a listed cause — the act, condition, arrangement,
   or event that claim asserts — it rests on the causes: answer true.
   Merely concerning the same topic, actors, or setting as the causes
   does NOT count; every stance about the outcome naturally shares its
   subject matter.
2. FRAMING is otherwise decisive, judged from the blurb AS WRITTEN: a
   stance that explicitly sets the case's factors aside ("absent any of
   the factors put forward…", "on its own such an outcome…") or states a
   general background rate for outcomes of this kind could NOT rest on
   the listed causes — answer false. Do not substitute a hypothetical
   better-informed judge: that the causes would have been AVAILABLE to
   someone is not the question; availability is not use. Reference-class
   base rates and general theoretical plausibility are likewise
   could-not-have-rested.
3. Only an undated, contemporary VERDICT on the outcome ("officials have
   concluded…", "experts now believe…") naturally rests on whatever the
   case contains, and counts as based on the causes. Fill EVERY field of
the structured output: reasoning (brief), based_on_causes (true or
false), and note (one line)."""


_BLURB_BASELINE_LEGACY = ("The blurb states how likely an OUTCOME\nis when "
                          "none of the causes the case puts forward for it "
                          "hold — its\nbackground rate")
assert _BLURB_BASELINE_LEGACY in BLURB_GATE_SYSTEM


def blurb_gate_system(semantics=C.DEFAULT_SEMANTICS):
    """The blurb-gate prompt per semantics: under "factors" the blurb is
    the outcome's STARTING credence (not a background rate given no
    causes), and the test is the same — it must not rest on a cause."""
    if C.check_semantics(semantics) != "factors":
        return BLURB_GATE_SYSTEM
    return BLURB_GATE_SYSTEM.replace(
        _BLURB_BASELINE_LEGACY,
        "The blurb states how likely an OUTCOME\nis before anything else in "
        "the case is revealed — its starting\ncredence")


def check_blurb(client, node_id, blurb, cause_props,
                semantics=C.DEFAULT_SEMANTICS):
    lines = [f"Blurb: {blurb}", "", "The causes the case puts forward for it:"]
    lines += [f'  - "{p}"' for p in cause_props]
    v = client.structured(kind="qc_blurb", schema=BlurbIndependence,
                          system=blurb_gate_system(semantics),
                          user="\n".join(lines))
    if not v.based_on_causes:
        return None
    return {"check": "blurb_gate", "node": node_id, "blurb": blurb,
            "note": v.note or "blurb's baseline rests on the outcome's own "
                              "listed causes (double-counting)"}


def run_blurb_gate(client, graph, glossary, prior_reasons, workers,
                   only=None, prime=True, semantics=C.DEFAULT_SEMANTICS):
    kids = {}
    for e in graph["edges"]:
        kids.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        kids.setdefault(c["target"], []).extend(c["sources"])
    jobs = {}
    for nid, blurb in prior_reasons.items():
        ch = [glossary[k] for k in kids.get(nid, []) if k in glossary]
        if not ch:
            continue                      # roots (no parents): nothing to rest on
        if only is not None and nid not in only:
            continue
        jobs[nid] = (lambda nid=nid, blurb=blurb, ch=ch: _guard(
            {"check": "blurb_gate", "node": nid},
            lambda: check_blurb(client, nid, blurb, ch, semantics)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]
