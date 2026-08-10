"""Stage 4 — the BLIND reader, plus scoring-side alignment.

The reader sees ONLY a section's prose: no glossary, no node ids, no numbers.
It DISCOVERS the claims the passage asserts, labels them locally (C1, C2, …),
gives each a baseline likelihood, and states the relations among them. A
separate alignment step maps each discovered claim to a gold node — it uses
the gold propositions, but ONLY for scoring; the reader never sees them. This
is what makes the round trip a real faithfulness test: structure must come
from the text, not from a handed-over claim list.
"""
from . import calibration as C
from .schemas import Alignment, DiscoveredGraph

READER_SYSTEM = """\
You are reconstructing an argument from one passage of a debate. Using ONLY
the passage — no outside knowledge, no guessing what is "probably" meant — do
three things:

  1. CLAIMS. Identify each atomic claim the passage actually states: a
     proposition that can be true or false. Give each a short local label
     (C1, C2, C3, …) and write its text as the passage states it. Include a
     claim ONLY if the passage asserts it; do not add claims you merely infer
     would be relevant.
  2. BASELINE LIKELIHOOD. For each claim, read the likelihood the passage
     gives it ON ITS OWN ("on its own, X is …", "considered alone, X is …",
     "considered in isolation, X is …", "in the absence of other evidence, X
     is …") and map THAT to a phrase from the vocabulary below — independent of how
     strongly the claim supports or attacks anything else. A claim may instead
     state a precise frequency ("about seven in ten") — map it to the matching
     band. If the passage gives a claim no on-its-own likelihood, use "an even
     chance" — never guess higher.

     CERTAINTY IS RARE — the "beyond dispute" band is almost never correct.
     Map a claim to it ONLY when the passage EXPLICITLY marks that claim as
     stipulated / undisputed / taken as given by all parties, using language
     like "beyond dispute", "undisputed", "not in dispute", "both sides
     stipulate / accept", "taken as given", "an established axiom". Absent such
     explicit stipulation wording, do NOT use "beyond dispute".
       In particular, do NOT use "beyond dispute" because a claim is merely:
         - asserted as true, stated as a fact, or "on the record";
         - the framing or topic sentence (e.g. "the question is whether X");
         - strongly supported, well-evidenced, or a firm conclusion;
         - worded confidently ("clearly", "established", "proven", "certain",
           "demonstrates", "confirms").
       A claim being asserted or stated confidently is NOT the same as being
       stipulated — nearly EVERY claim in the passage is asserted, and that
       alone never makes it an axiom. When unsure, the most you may assign is
       "very likely"; reserve "beyond dispute" for explicit stipulation only.
  3. RELATIONS. For every relationship the passage STATES between two claims,
     output a relation referencing their labels:
       - kind "support": the source is evidence FOR the target
       - kind "attack":  the source is evidence AGAINST the target
       - kind "strict":  the source NECESSARILY makes the target true
       - strength: the closest calibration word (omit for "strict"); getting
         the DIRECTION right matters, the exact band does not.
       - undercutter_id: if the passage says some claim U, if true, would VOID
         the inference from S to T (it does NOT support or attack T — it
         disables the link, e.g. "the evidence is inadmissible"), set
         undercutter_id = U's label on the S->T relation, and do NOT also emit
         U as a support/attack relation into T.
  4. CONJUNCTIONS (joint support). When the passage states that a conclusion
     holds only if SEVERAL claims are ALL true — wording like "X holds if A,
     B, and C are all true", "only together do they establish X", "each is
     necessary; if any one fails, the inference collapses" — output ONE entry
     in `conjunctions`: source_ids = the labels of ALL member claims,
     target_id = the conclusion's label, strength = the calibration word if
     one is stated. A joint condition is ONE inference, so do NOT also emit
     pairwise support relations from its members into that conclusion.
     Conversely, several claims that each independently support a conclusion
     are ordinary relations, NOT a conjunction — reserve `conjunctions` for
     explicitly joint, all-members-required wording.

Capture ONLY what the passage states — invent nothing from world knowledge,
omit nothing it asserts. Every relation references labels you assigned above.

CALIBRATION VOCABULARY
%s
""" % C.vocabulary_block()


_COT_READ = (
    "\n\nFirst fill `reasoning` (a private scratchpad, not scored): work through "
    "the passage before answering. (a) List each atomic claim it asserts and the "
    "standalone likelihood it gives that claim. (b) Then, for EVERY pair of "
    "those claims the passage relates, state the relation in words and classify "
    "it: is it SUPPORT, ATTACK, a STRICT/necessary implication, or an UNDERCUT "
    "that voids a link? Do not miss a stated relation, and do not turn a "
    "necessity ('necessarily', 'entails', 'guarantees') into a mere "
    "support/attack. Only then fill `claims` and `relations` to match your "
    "reasoning.")


def extract(client, section_text, *, cot=False):
    """Blind discovery from one section's prose. Returns a DiscoveredGraph
    with locally-labelled claims + relations among those labels. `cot=True`
    (models without adaptive thinking) demands an explicit reasoning pass first."""
    user = (f"PASSAGE:\n{section_text}\n\n"
            f"Identify the claims it states (each with a local label and a "
            f"baseline likelihood) and the relations among them.")
    if cot:
        user += _COT_READ
    return client.structured(kind="extract", schema=DiscoveredGraph,
                             system=READER_SYSTEM, user=user)


ALIGN_SYSTEM = """\
You are matching claims recovered from a story against a reference list of
claims, for scoring only. For EACH discovered claim, decide which reference
claim states the SAME proposition (same meaning; paraphrase is fine) and
output that reference id; if it matches none, output null. Do NOT force a
match — pair two claims only if they genuinely assert the same thing. Several
discovered claims may map to the same reference id (they are duplicates of one
underlying claim)."""


def align_to_gold(client, discovered, glossary):
    """`discovered`: list of (key, text). `glossary`: gold node_id -> prop.
    Returns {key: gold_id or None}. Uses the gold text — SCORING ONLY, never
    shown to the reader."""
    if not discovered:
        return {}
    ref = "\n".join(f"  {nid}: {prop}" for nid, prop in glossary.items())
    dis = "\n".join(f"  {k}: {t}" for k, t in discovered)
    user = (f"REFERENCE CLAIMS (id: proposition):\n{ref}\n\n"
            f"DISCOVERED CLAIMS (key: text):\n{dis}\n\n"
            f"For each discovered key, give the matching reference id, or null.")
    al = client.structured(kind="align", schema=Alignment,
                           system=ALIGN_SYSTEM, user=user)
    valid = set(glossary)
    return {m.discovered_key: (m.gold_id if m.gold_id in valid else None)
            for m in al.matches}


def alignment_stats(extracts, alignment, glossary):
    """(n_discovered, n_matched_gold, undiscovered_gold, invented_keys)."""
    keys = [f"{cid}::{c.label}" for cid, dg in extracts.items()
            for c in dg.claims]
    matched_gold = {alignment.get(k) for k in keys if alignment.get(k)}
    invented = [k for k in keys if not alignment.get(k)]
    undiscovered = sorted(set(glossary) - matched_gold)
    return len(keys), len(matched_gold), undiscovered, invented


def recovered_from(extracts, alignment, glossary, root_id, owner=None):
    """Build a legacy graph from per-chunk DiscoveredGraphs + the discovered->
    gold alignment. Nodes = gold ids some discovered claim aligned to (an
    unmatched gold node is absent → the comparison flags it missing). Edges =
    discovered relations whose BOTH endpoints aligned, relabeled to gold ids
    and deduped (so a boundary claim seen in two chunks collapses to one).

    A node's prior is taken from the chunk that OWNS it (where its baseline is
    actually stated) when available, else from the first chunk that mentioned
    it — `owner` (node_id -> chunk_id) is the gold ownership, used SCORING-SIDE
    only; the reader never sees it. This stops a bare boundary mention (which
    defaults to "an even chance") from overriding the real baseline."""
    from . import pf_core
    owner = owner or {}

    from collections import defaultdict

    def mkprior(phrase):
        try:
            return round(C.phrase_to_prior(phrase), 4)
        except KeyError:
            return 0.5

    def is_axiom_phrase(phrase):
        try:
            return C.phrase_to_prior(phrase) >= 0.9999
        except KeyError:
            return False

    # gold-node priors: take from the OWNING chunk (where the baseline is
    # stated). When the owner emitted several claims for one node (e.g. the
    # reader split a posed question from the assertion), DON'T last-wins
    # overwrite — prefer a non-axiom band, so a framing duplicate that reads as
    # "beyond dispute" can't certify a node that isn't actually stipulated.
    prior_first, text_first, owned = {}, {}, defaultdict(list)
    for cid, dg in extracts.items():
        for c in dg.claims:
            g = alignment.get(f"{cid}::{c.label}")
            if not g:
                continue
            prior_first.setdefault(g, c.likelihood)
            text_first.setdefault(g, c.text)
            if owner.get(g) == cid:
                owned[g].append((c.likelihood, c.text))

    def owner_phrase(g):
        pairs = owned.get(g, [])
        for lk, _ in pairs:                   # prefer a stated, non-axiom band
            if not is_axiom_phrase(lk):
                return lk
        return pairs[0][0] if pairs else None  # all axiom (a real axiom) / none

    def owner_text(g):
        # the reader's own wording for this gold node, so the recovered graph
        # reflects story.md. Take the claim that supplies the chosen prior;
        # else any owner claim, else the first cross-chunk mention.
        pairs = owned.get(g, [])
        for lk, txt in pairs:
            if not is_axiom_phrase(lk):
                return txt
        if pairs:
            return pairs[0][1]
        return text_first.get(g)

    # every discovered claim becomes a node: aligned -> its gold id; unaligned
    # -> a marked INVENTED node (kept visible so spurious nodes are measurable)
    keynode, inv_meta, gold_present, inv_n = {}, {}, set(), 0
    for cid, dg in extracts.items():
        for c in dg.claims:
            key = f"{cid}::{c.label}"
            g = alignment.get(key)
            if g:
                keynode[key] = g
                gold_present.add(g)
            else:
                inv_n += 1
                nid = f"spurious-{inv_n}"
                keynode[key] = nid
                inv_meta[nid] = (c.likelihood, c.text)

    nodes = []
    for nid in sorted(gold_present, key=lambda x: (x != root_id, x)):
        phrase = owner_phrase(nid) or prior_first.get(nid, "an even chance")
        # label = structural id; proposition = the reader's discovered text, so
        # recovered-graph.json matches story.md.
        nodes.append({"id": nid, "x": 0, "y": 0, "label": nid,
                      "ntype": "root" if nid == root_id else "ordinary",
                      "prior": mkprior(phrase),
                      "proposition": owner_text(nid) or nid, "origin": "gold"})
    for nid, (phrase, text) in inv_meta.items():
        nodes.append({"id": nid, "x": 0, "y": 0, "label": nid,
                      "ntype": "ordinary", "prior": mkprior(phrase),
                      "proposition": text, "origin": "invented"})

    edges, seen, n, dangling = [], set(), 0, 0
    for cid, dg in extracts.items():
        for r in dg.relations:
            s = keynode.get(f"{cid}::{r.source_id}")
            t = keynode.get(f"{cid}::{r.target_id}")
            if s is None or t is None:        # references an undefined label
                dangling += 1                 # -> edge with an unattached end
                continue
            if s == t or (s, t) in seen:
                continue
            seen.add((s, t))
            n += 1
            if r.kind == "strict":
                et, lr = "strict", None      # native convention: no sentinel
            else:
                et = "defeas"
                direction = "support" if r.kind == "support" else "attack"
                try:
                    lr = round(C.phrase_to_lr(r.strength or "moderate",
                                              direction), 4)
                except KeyError:
                    lr = 3.0 if direction == "support" else 0.33
            e = {"id": f"e{n}", "source": s, "target": t,
                 "etype": et, "lr": lr, "label": ""}
            uc = keynode.get(f"{cid}::{r.undercutter_id}") \
                if r.undercutter_id else None
            if uc and uc != s and uc != t:
                e["undercutter_id"] = uc
            edges.append(e)

    # conjunctive (joint) inferences the reader discovered: relabel to gold
    # ids and dedupe by (member set, target), mirroring the edge handling
    conjs, cseen = [], set()
    for cid, dg in extracts.items():
        for r in dg.conjunctions:
            srcs = [keynode.get(f"{cid}::{s}") for s in r.source_ids]
            t = keynode.get(f"{cid}::{r.target_id}")
            if t is None or any(s is None for s in srcs):
                dangling += 1                 # references an undefined label
                continue
            srcs = sorted(set(srcs) - {t})
            if len(srcs) < 2:                 # a "joint" pair needs >= 2 members
                continue
            key = (frozenset(srcs), t)
            if key in cseen:
                continue
            cseen.add(key)
            try:
                lr = round(C.phrase_to_lr(r.strength or "moderate",
                                          "support"), 4)
            except KeyError:
                lr = 3.0
            conjs.append({"sources": srcs, "target": t, "lr": lr,
                          "leak": 0.0, "rule": None})

    g = pf_core.assign_types(nodes, edges, conjs)
    if conjs:
        g["conjunctions"] = conjs
    deg = {}
    for e in g["edges"]:
        deg[e["source"]] = deg.get(e["source"], 0) + 1
        deg[e["target"]] = deg.get(e["target"], 0) + 1
        if e.get("undercutter_id"):           # an undercutter IS attached
            deg[e["undercutter_id"]] = deg.get(e["undercutter_id"], 0) + 1
    for c in conjs:                           # conjunction endpoints are attached
        deg[c["target"]] = deg.get(c["target"], 0) + 1
        for s in c["sources"]:
            deg[s] = deg.get(s, 0) + 1
    for nd in g["nodes"]:
        nd["disconnected"] = deg.get(nd["id"], 0) == 0
    g["diagnostics"] = {
        "spurious_nodes": inv_n,
        "dangling_edges": dangling,
        "disconnected_gold": sum(1 for nd in g["nodes"]
                                 if nd["disconnected"]
                                 and nd.get("origin") == "gold"),
        "disconnected_invented": sum(1 for nd in g["nodes"]
                                     if nd["disconnected"]
                                     and nd.get("origin") == "invented"),
    }
    return g
