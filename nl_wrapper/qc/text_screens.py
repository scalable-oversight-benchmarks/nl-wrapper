"""The zero-call screens over the generated texts: inference language, band
words and necessity words, starting-credence echoes and source variety,
observation overlap, part-text leaks, and the prose warnings (model
vocabulary, repeated endings).

- An empty starting-credence text: the writer falls back to "Going in,
  this <band predicate>." when its blurbs fail validation twice, and a
  model blurb can shrink to the band alone. What is left once the band
  words and the stance vocabulary are removed must be at least
  ECHO_MIN_WORDS words.
- Source variety, the one GLOBAL cross-item constraint on blurbs: one
  source (or same-type source) vouching for several claims re-correlates
  channels the graph treats as independent. Two collision species:
  `named_source` (one proper-noun phrase in two nodes' blurb cores, always a
  failure) and `shared_phrase` (two cores sharing a `min_ngram`-word run: a
  failure for co-parent pairs, a warning elsewhere). Only the model-written
  CORE is compared, and windows made entirely of prescribed language
  (attribution verbs, hedge adverbs, rumor-tier nouns) are ignored.
- Observation overlap (D-20): an observation that repeats a large share of
  its claim's DISTINCTIVE wording (the content words no other claim and no
  furniture text uses) is likely the claim again behind an instrument
  wrapper. A hit whose observation names an instrument of its OWN is a
  warning, else a failure; the judged observation check is the decider.
- The prose warnings (D-26): model vocabulary and repeated endings,
  reported and never repaired.
"""
import re
from collections import Counter

from .. import calibration as C
from .geometry import multi_parent_targets
from .lexical import (
    PV_CALENDAR,
    VARIETY_STOP,
    content_words,
    named_words,
    norm_token,
    pn_phrases,
    word_tokens,
    wordlist,
)

# A relation describes PRODUCTION — how the cause brings the outcome about
# or holds it off. These phrasings argue FROM the cause TO the outcome
# instead (an inference, or the cause read as evidence of the outcome).
# Deliberately conservative: only constructions that are evidential in
# (nearly) every use. Left to the edge check's `production` question:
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


#: True: findings are blocking, routed to a rewrite like the band-word
#: screen; False turns them into warnings only # D-35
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
    from ..reasons import strip_blurb_frame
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


ECHO_MIN_WORDS = 3


_ECHO_STOP = wordlist("echo_stop", frozenset)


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


def blurb_core(filled):
    """The model-written core of a FILLED blurb (reasons.fill_blurb shape:
    `“claim”: core SUFFIX`) — frame quote and suffix stripped. The suffix
    is removed wherever it occurs: old graphs predate the double-frame
    validator and may embed it mid-text."""
    from ..reasons import FRAME_SUFFIX
    s = str(filled).replace(FRAME_SUFFIX, " ")
    if "”: " in s:
        s = s.split("”: ", 1)[1]
    return " ".join(s.split())


def _core_windows(core, n):
    """N-gram windows of a blurb core."""
    toks = word_tokens(core)
    return {tuple(toks[j:j + n]) for j in range(len(toks) - n + 1)}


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
    shipping office" collides no more (D-35)."""
    cores = {nid: blurb_core(b) for nid, b in blurbs.items()}
    own_tok = {nid: {norm_token(w) for t in texts for w in word_tokens(t)
                     if w not in VARIETY_STOP}
               for nid, texts in (own_texts or {}).items()}

    def _own(nid, ph):
        words = [norm_token(w) for w in ph.split() if w not in VARIETY_STOP]
        return bool(words) and all(w in own_tok.get(nid, ()) for w in words)
    ex_phrases, ex_tokens = set(), set()
    for t in exempt_texts:
        for ph in pn_phrases(str(t)):
            ex_phrases.add(ph)
            ex_tokens.update(norm_token(w) for w in ph.split()
                             if w not in VARIETY_STOP)

    def _furniture(ph):
        return (ph in ex_phrases
                or any(norm_token(w) in ex_tokens for w in ph.split()))
    vocab = set()
    from ..reasons import FRAME_SUFFIX
    vocab.update(norm_token(t) for t in word_tokens(FRAME_SUFFIX))

    def prescribed(window):
        return all(t in VARIETY_STOP or norm_token(t) in vocab
                   for t in window)

    coparents = set()
    if graph is not None:
        for ss in multi_parent_targets(graph).values():
            coparents |= {frozenset(p) for a in ss for p in
                         ((a, b) for b in ss if b != a)}
    out, seen_pn = [], {}
    for nid in sorted(cores):
        for ph in sorted(pn_phrases(cores[nid])):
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
    win = {nid: {w for w in _core_windows(core, min_ngram)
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


OVERLAP_MIN_SHARED = 3      # distinctive claim words the observation repeats


OVERLAP_RATIO = 0.25        # ... as a share of the claim's distinctive words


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
        df.update(content_words(t))
    ex_tokens = set()
    for t in exempt_texts:
        for ph in pn_phrases(str(t)):
            ex_tokens.update(norm_token(w) for w in ph.split()
                             if w not in VARIETY_STOP)
    rows = []
    for nid in sorted(observations):
        if nid not in glossary:
            continue
        claim, obs = str(glossary[nid]), str(observations[nid])
        distinct = {w for w in content_words(claim)
                    if df[w] <= 1 and w not in ex_tokens}
        shared = distinct & content_words(obs)
        score = len(shared) / len(distinct) if distinct else 0.0
        claim_tokens = {norm_token(w) for w in word_tokens(claim)}
        own = [w for w in named_words(obs)
               if w not in claim_tokens and w not in ex_tokens
               and w not in PV_CALENDAR]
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


#: identity or clue wording in a part text: a part is a CONDITION of the
#: whole, never the whole itself or a piece of what it means # D-35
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


_MODEL_VOCAB_RE = re.compile(
    r"\b(?:nodes?|edges?|factors?|bits?|priors?|weights?|posteriors?|"
    r"likelihood ratios?)\b", re.IGNORECASE)


#: "edge" in an ordinary sense is no model vocabulary: after a noun or
#: adjective ("shelf edge", "the reef's edge", "leading edge") or before
#: "of" ("the edge of the bank")
_EDGE_ORDINARY_BEFORE = wordlist("edge_ordinary_before", frozenset)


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
    its world and hypothesis lines) is the world's vocabulary there too
    (D-26)."""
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
#: `REPEAT_MIN` of them) end in the same last words # D-26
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
    same shape: the first word of the last ";"-separated clause (D-26)."""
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
