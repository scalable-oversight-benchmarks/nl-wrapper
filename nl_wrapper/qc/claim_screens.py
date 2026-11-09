"""The zero-call screens over claims: negation between linked claims,
verdict-shaped claims, inference built into a claim, dangling references,
and the cross-strand variety net (`prop_variety`)."""
import re
from collections import Counter

from .geometry import evidence_geometry, gate_head_pairs
from .lexical import (
    PV_CALENDAR,
    VARIETY_STOP,
    WORD_RE,
    content_tokens,
    norm_token,
    pn_phrases,
    stem,
    word_tokens,
)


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
        st, s_neg = content_tokens(glossary[s])
        tt, t_neg = content_tokens(glossary[t])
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
# and belongs to the edge check's restatement question. Also exempt: positive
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
        before = {stem(w) for w in
                  WORD_RE.findall((anchor + " " + text[:m.start()]).lower())}
        # a time word anchors at any length ("on the day … that day")
        if any(stem(w) in before for w in words
               if (len(w) > 3 or timed) and w.lower() not in _VAGUE_MODIFIERS):
            continue                        # anchored
        if ((timed or stem(first) in _PERIOD_WORDS)
                and before & _PERIOD_WORDS):
            continue                        # a period is stated: it refers there
        out.append(" ".join(m.group(0).split()))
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
        gate node and the TARGET of the edge it gates — the gate node
        is a parent of that target): an evidence chain legitimately
        stays on one subject, and its degenerate cases are the negation
        net's and the restatement check's job;
      - gate-family head pairs (a gate node with the gated
        edge's SOURCE, or two gate nodes of one edge): marginally
        independent co-parents of the gated edge's target, but the head must
        engage the gated inference's machinery, so surface overlap is
        sanctioned — the judged gate-family check owns their independence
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
      - n-gram windows made of pure stop/register tokens, occurring
        verbatim in `exempt_texts`, or made of stop tokens and the exempt
        texts' own words only (D-133).

    Severity (D-27): a failure
    needs BOTH a cross-branch pair (different strands under `strand_of`,
    the pipeline's node -> strand-label map — pf's cluster tags when the
    document carries them; without a map, no undirected link path avoiding
    the hypothesis connects them: independent strands no annotation
    prompt ever showed side by side) AND a STRONG signal —
    a shared entity, two or more shared windows (a >= 5-token run or two
    separate loci), or a numeral-bearing window. A single plain shared
    window is register/idiom often enough ("at the time of", "by a wide
    margin") that it stays advisory. Everything else is level="warning"
    (same strand: co-parents/cousins, where the co-parent check provides the
    judged check). Returns collision dicts; `nodes` is sorted."""
    props = {nid: str(p) for nid, p in glossary.items() if nid != hyp_id}
    links, reach, anc, conj_pairs = evidence_geometry(props, graph)
    uc_pairs = gate_head_pairs(graph)
    strand_of = strand_of or {}
    component = _strand_components(props, links)
    ents, topical = _pv_entities(props, exempt_texts, topical_at)
    win, furniture = _pv_windows(props, exempt_texts, min_ngram, topical_at)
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
                     else component(a) != component(b))
            out.append(_pv_collision(a, b, shared_e, shared_w, cross))
    return out


def _strand_components(props, links):
    """The strand components (`prop_variety`'s fallback when no strand map
    is given): undirected connectivity over the evidence links with the
    hypothesis removed — the separate channels the hypothesis's evidence
    arrives by. Returns the claim -> component-root function."""
    parent = {nid: nid for nid in props}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, t in links:
        if s in parent and t in parent:
            rs, rt = find(s), find(t)
            if rs != rt:
                parent[rs] = rt
    return find


def _pv_entities(props, exempt_texts, topical_at):
    """({claim: its invented proper-noun entities}, the topical ones): the
    exempt texts' entities, calendar words and entities in `topical_at` or
    more claims are left out."""
    ex_phrases, ex_tokens = set(), set()
    for t in exempt_texts:
        for ph in pn_phrases(str(t)):
            ex_phrases.add(ph)
            ex_tokens.update(norm_token(w) for w in ph.split()
                             if w not in VARIETY_STOP)

    def exempt(ph):
        words = ph.split()
        # capitalized calendar words are date anchors, not invented entities
        if all(w in PV_CALENDAR or w in VARIETY_STOP for w in words):
            return True
        return (ph in ex_phrases
                or any(norm_token(w) in ex_tokens for w in words))

    ents = {nid: {ph for ph in pn_phrases(p) if not exempt(ph)}
            for nid, p in props.items()}
    seen_in = Counter()
    for ps in ents.values():
        seen_in.update(ps)
    return ents, {ph for ph, n in seen_in.items() if n >= topical_at}


def _pv_windows(props, exempt_texts, min_ngram, topical_at):
    """({claim: its `min_ngram`-token windows}, the furniture windows in
    `topical_at` or more claims): windows of the exempt texts, of stop
    words only, and of stop words and the exempt texts' own words only
    ("for the Port Eldin" when the hypothesis names Port Eldin: the
    debate's furniture, D-133) are left out."""
    ex_wins, ex_words = set(), set()
    for t in exempt_texts:
        tk = word_tokens(t)
        ex_words |= {w for w in tk if w not in VARIETY_STOP}
        ex_wins |= {tuple(tk[j:j + min_ngram])
                    for j in range(len(tk) - min_ngram + 1)}

    def wins(p):
        tk = word_tokens(p)
        return {w for w in (tuple(tk[j:j + min_ngram])
                            for j in range(len(tk) - min_ngram + 1))
                if w not in ex_wins
                and not all(t in VARIETY_STOP or t in ex_words for t in w)}

    win = {nid: wins(p) for nid, p in props.items()}
    win_df = Counter()
    for ws in win.values():
        win_df.update(ws)
    return win, {w for w, n in win_df.items() if n >= topical_at}


def _pv_collision(a, b, shared_e, shared_w, cross):
    """One `prop_variety` collision: a failure only for a cross-strand pair
    with a strong signal (a shared entity, two windows, or a numeral)."""
    strong = (bool(shared_e) or len(shared_w) >= 2
              or any(any(ch.isdigit() for ch in t)
                     for w in shared_w for t in w))
    if shared_e:
        kind, ph = "shared_entity", min(shared_e)
        what = f"the invented entity {ph!r}"
    else:
        kind, ph = "shared_phrase", " ".join(min(shared_w))
        what = f"the wording {ph!r}"
    return {
        "check": "prop_variety", "kind": kind,
        "level": "failure" if (cross and strong) else "warning",
        "nodes": [a, b], "phrase": ph, "cross_branch": cross,
        "note": (f"UNLINKED propositions on independent branches "
                 f"share {what} — each strand must stand on its own "
                 f"facts, or the claims are hiddenly dependent"
                 if cross else
                 f"unlinked propositions in one strand share {what}"
                 f" — distinct claims should cite distinct facts")}
