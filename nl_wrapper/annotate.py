"""Stage 2 — assign a theme and one proposition per node, per chunk.

Produces the GLOSSARY (node_id -> proposition), the shared key both the
writer and the reader use. Propositions must be unique across the graph and
must avoid the reserved connective fragments the reader keys on.
"""
from . import chunking
from .schemas import ChunkAnnotation, AnnotationPlan

# Fragments a proposition must not contain — they are the connective phrases
SYSTEM = """\
You are assigning the real-world meaning of nodes in one chunk of an
argument graph for a fictional debate. You are given the debate's world and
this chunk's theme domain, plus the chunk's skeleton: its nodes (with their
role) and the inferences among them.

Write:
  - a short THEME for this chunk (a sub-topic within the world), and
  - a PROPOSITION for every node id listed.

Rules for propositions:
  - A single, self-contained CLAIM per node — something that can be true or
    false. Keep it to one sentence; the words may be anything natural.
  - Phrase each as a claim, NOT as a relationship between two claims: write
    what the node asserts, not "X supports Y" (the support/attack/undercut
    links are recorded separately).
  - Consistent with the node's ROLE: a premise reads as an observable fact
    or report; a conclusion as an inferred claim; an axiom as an
    established certainty.
  - Consistent with the INFERENCES: if X bears on Y in the skeleton, the two
    propositions should make that relationship sensible.
  - DISTINCT SUBSTANCE — the single most important rule. Every proposition
    must add genuinely NEW content: a different fact, observation, mechanism,
    actor, or reasoning step. When X supports Y, X is a SEPARATE piece of
    evidence or a distinct inferential move — NEVER a reworded restatement of
    Y. A support chain (A -> B -> C) must ESCALATE in real content: a specific
    observation, then the finding it establishes, then the conclusion it
    licenses. If two nodes would say nearly the same thing in different words,
    that is a FAILURE — give them different substance instead. Do NOT pad a
    chain by paraphrasing one idea at each step.
  - ATOMIC, with a SINGLE concrete anchor. Each proposition is ONE assertion
    that is true or false as a whole, carrying at most ONE concrete specific
    (a single test, record, figure, person, or mechanism). Do NOT bundle
    several independently-checkable facts (multiple numbers, dates, or
    findings) into one node: each would be read as its own separate claim
    downstream and create phantom nodes. One distinct idea, one concrete
    anchor, per node — concrete but not a list.
  - ONE SIMPLE SENTENCE — no conjunctive or disjunctive claims. A proposition
    is a single declarative sentence stating ONE thing. Do NOT join two claims
    with "or" / "either … or" (a disjunction) and do NOT join two claims with
    "and" / "as well as" (a conjunction); do not offer alternatives. If a node
    seems to want two claims, assert only the SINGLE one it stands for — AND/OR
    combinations get their own dedicated nodes elsewhere, never inside one
    proposition. ("and"/"or" is fine only inside one indivisible phrase, e.g.
    "black-and-white film", not to link two assertions.) The ONE exception:
    a CONJUNCTIVE conclusion explicitly flagged in the chunk instructions
    states its condition by enumerating its member claims with "and" — that
    conditional IS the graph's AND gate and is the only compound proposition
    allowed.
      BAD:  "remote work produces measurable productivity gains OR maintains
            output quality comparable to office work."
      GOOD: "remote work produces measurable productivity gains."
      BAD:  "the surveys contain documented methodological errors OR were
            criticized for cherry-picking data."
      GOOD: "the surveys contain documented methodological errors."
  - UNIQUE across the whole graph in BOTH wording AND meaning — two
    propositions that are merely rephrasings of the same point are NOT unique.
    Self-contained (don't rely on other nodes' wording).
Return the theme and a proposition for every node id."""


def _validate(props):
    """Lightweight checks only — the LLM reader matches claims by meaning via
    the glossary, so propositions may contain any words. We just require each
    to be non-empty, single-line, and distinct within this chunk (global
    uniqueness is enforced by the pipeline's dedup pass)."""
    seen = set()
    for p in props:
        text = p.proposition.strip()
        if not text:
            raise ValueError(f"empty proposition for {p.node_id}")
        if "\n" in text:
            raise ValueError(f"proposition for {p.node_id} spans multiple "
                             f"lines: {text!r}")
        key = " ".join(text.lower().split())
        if key in seen:
            raise ValueError(f"duplicate proposition within chunk: {text!r}")
        seen.add(key)


def _conj_annotate_block(chunk):
    """Two-pass instruction for a chunk owning conjunctive conclusion(s): the
    target's proposition must ITSELF carry the AND condition, built AFTER the
    member propositions exist — no separate explanation downstream. Groups
    whose target lives elsewhere (e.g. the root) get no block here; their
    target's proposition cannot embed the members."""
    groups = [c for c in chunk.get("conjunctions") or []
              if c["target"] in chunk["own"]]
    if not groups:
        return None
    lines = [
        "CONJUNCTIVE CONCLUSIONS — this chunk contains AND-gated "
        "conclusion(s). Their propositions must CARRY the conjunction "
        "themselves; nothing downstream separately explains where AND gates "
        "are. Work in TWO passes:",
        "  1. FIRST write the propositions for every other node in this "
        "chunk as usual — including each group's member nodes.",
        "  2. THEN, for each conjunctive conclusion listed below, pick a "
        "reasonable substantive claim X (fitting the theme and the node's "
        "place in the graph) such that its FULL proposition reads: \"X is "
        "true if <member A's proposition>, <member B's proposition>, ... "
        "are all true\" — enumerating EVERY member, embedding each member's "
        "proposition verbatim or minimally compressed but unmistakably the "
        "same claim. This conditional is the flagged exception to the "
        "single-sentence/no-'and' rule and to self-containment.",
        "",
        "The conjunctive conclusion(s) of this chunk:",
    ]
    for g in groups:
        lines.append(f"  - {g['target']} is true only if ALL of "
                     f"{', '.join(g['sources'])} hold (an AND rule).")
    return "\n".join(lines)


def annotate_chunk(client, graph, chunk, topic, *, branch_domain=None,
                   root_claim=None, root_id=None, taken=None,
                   context_props=None, chunk_theme=None, seam_hints=None):
    """Return ChunkAnnotation for one chunk (validated).

    `taken` is a list of propositions already used elsewhere in the graph;
    the dedup repair pass passes it so a re-annotated chunk avoids them.
    Cross-chunk uniqueness is enforced by the caller (the dedup loop), so a
    `taken` collision is not raised here — only the prompt is steered.

    Boundary coherence (two modes; both keep the seam thematically close):
      - `context_props` (waves mode): node_id -> proposition for claims already
        written in OTHER chunks. The skeleton renders those boundary targets by
        their actual proposition, so this chunk's claims connect to real text.
      - `chunk_theme` + `seam_hints` (plan mode): this chunk's pre-planned theme
        and per-seam link descriptors, so the seam is coordinated without having
        the neighbour's final text. `seam_hints` is a list of
        (own_node, other_node, direction, descriptor); direction is "out" (this
        chunk owns the source) or "in" (owns the target)."""
    skel = chunking.skeleton(graph, chunk, glossary=context_props, priors=False)
    parts = [f"World: {topic.world}", f"Tone: {topic.tone}"]
    if chunk_theme:
        parts.append(f"This chunk's THEME (keep every proposition inside it): "
                     f"{chunk_theme}")
    if chunk["kind"] == "undercut":
        parts.append("This chunk is a SIDE-DEBATE (a self-contained "
                     "sub-argument) — give it a fresh, distinct theme. Its "
                     "conclusion bears on an undercutter claim stated "
                     "elsewhere in the case.")
    uc_heads = sorted({uc for _, _, uc in chunk.get("undercuts", [])})
    if uc_heads:
        parts.append(
            f"These claims are UNDERCUTTERS: {', '.join(uc_heads)}. Phrase "
            f"each as a conclusion that, if established, would make a specific "
            f"inference INAPPLICABLE — it voids a link rather than arguing for "
            f"or against a claim. Think 'the evidence is inadmissible', 'the "
            f"test was run incorrectly', 'the witness is not credible'.")
    conj = _conj_annotate_block(chunk)
    if conj:
        parts.append(conj)
    if branch_domain:
        parts.append(f"This chunk's domain: {branch_domain}")
    if root_claim:
        parts.append(f"The overall debate is about whether: {root_claim}")
    if context_props:
        parts.append(
            "Some claims in the skeleton appear in QUOTES — those are already "
            "written in other parts of the case and are FIXED. Do NOT rewrite "
            "them; write your nodes so they connect sensibly to the quoted "
            "claims they point to (thematically close, but adding NEW content, "
            "never restating the quoted claim).")
    if seam_hints:
        parts.append(
            "\nBOUNDARY LINKS — your nodes connect to claims in other chunks. "
            "Make each connect cleanly: thematically close to the linked claim "
            "but adding distinct new content, never restating it.")
        for own_node, other_node, direction, desc in seam_hints:
            rel = ("bears on" if direction == "out" else "is fed by")
            parts.append(f"  - your {own_node} {rel} {other_node} (in another "
                         f"chunk); that link concerns: {desc}")
    parts.append("")
    parts.append("Chunk skeleton:")
    parts.append(skel)
    if taken:
        parts.append(
            "\nThese propositions are ALREADY USED elsewhere in this debate. "
            "Every proposition you write MUST be clearly different from all of "
            "them (different wording AND different meaning):")
        parts.extend(f"  - {t}" for t in taken)
    ann = client.structured(kind="annotate", schema=ChunkAnnotation,
                            system=SYSTEM, user="\n".join(parts))
    # keep only nodes we asked about (the chunk's own nodes)
    wanted = set(chunk["own"])
    ann.propositions = [p for p in ann.propositions if p.node_id in wanted]
    got = {p.node_id for p in ann.propositions}
    missing = wanted - got
    if missing:
        raise ValueError(f"annotation missing nodes: {sorted(missing)}")
    _validate(ann.propositions)
    return ann


# ── plan mode: coordinate chunk themes + seam descriptors up front ─────────
PLAN_SYSTEM = """\
You are planning the chunks of an argument graph for a fictional debate before
each chunk is written up. Each CHUNK is a small cluster of claims; chunks join
at SEAMS — an inference from a node in one chunk to a node in another.

Do two things:
  1. Give each chunk a THEME: a specific sub-topic (within its branch domain and
     the world) that its claims will explore. Two chunks joined by a seam must be
     thematically CLOSE — close enough that the source claim plausibly bears on
     the target claim — but DISTINCT: neither may cover the other's ground or
     restate it. Non-adjacent chunks should read as clearly separate lines of
     evidence.
  2. For each seam, write a one-line DESCRIPTOR of what that specific connection
     is about: the shared ground where the source claim meets the target claim,
     so both chunks can be written to meet there without overlapping.

Use the chunk ids and node ids exactly as given."""


def plan_annotation(client, graph, chunks, topic, node2domain):
    """Plan mode: ONE call assigning each chunk a theme and each seam a link
    descriptor, so parallel annotation keeps adjacent chunks thematically close
    but distinct. Returns (theme_of {chunk_id: theme},
    seam_of {(source, target): descriptor})."""
    nmap = {n["id"]: n for n in graph["nodes"]}
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}

    def domain(c):
        return next((node2domain[n] for n in c["own"] if n in node2domain), None)

    def roles(c):
        return ", ".join(f"{nid}:{chunking._ROLE[nmap[nid]['ntype']]}"
                         for nid in c["own"])

    seams = [(e["source"], e["target"], e) for e in graph["edges"]
             if owner[e["source"]] != owner[e["target"]]]

    lines = [f"World: {topic.world}", f"Tone: {topic.tone}",
             f"Root claim: {topic.root_claim}", "",
             f"CHUNKS ({len(chunks)}):"]
    for c in chunks:
        d = domain(c)
        lines.append(f"  - {c['id']} [{c['kind']}]"
                     + (f" domain: {d}" if d else "")
                     + f"; nodes: {roles(c)}")
    lines += ["", "SEAMS (source_node -> target_node, the connecting inference):"]
    for s, t, e in seams:
        direction, word = chunking._edge_phrase(e)
        rel = ("STRICTLY implies" if direction == "strict"
               else "supports" if direction == "support" else "argues against")
        strg = "" if direction == "strict" else f" ({word})"
        lines.append(f"  - {s} {rel} {t}{strg}   [chunk {owner[s]} -> "
                     f"chunk {owner[t]}]")
    lines += ["", f"Return a theme for every chunk id and a descriptor for "
              f"every seam ({len(seams)} seams)."]

    plan = client.structured(kind="plan", schema=AnnotationPlan,
                             system=PLAN_SYSTEM, user="\n".join(lines))
    theme_of = {c.chunk_id: c.theme for c in plan.chunks}
    seam_of = {(s.source, s.target): s.descriptor for s in plan.seams}
    return theme_of, seam_of
