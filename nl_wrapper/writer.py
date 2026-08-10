"""Stage 3 — write natural prose for one chunk.

The writer gets the chunk's propositions and its inferences (direction +
calibrated strength), and must express every prior, edge, undercut and
strict rule using the shared calibration vocabulary — adding nothing,
dropping nothing, flipping nothing — while writing flowing prose.
"""
from . import calibration as C
from . import chunking
from .schemas import StorySection

SYSTEM = """\
You are writing one section of a debate narrative. You are given a set of
CLAIMS (each with a baseline likelihood) and the INFERENCES among them
(which claim is evidence for or against which, and how strongly). Write
flowing, natural prose that conveys ALL of it faithfully.

The graph STRUCTURE is what matters most. A later reader rebuilds the
argument from your prose ALONE, so it must be possible to recover exactly
the listed relationships — no more, no fewer.

Hard requirements — the section is rejected if any is violated:
  - STRUCTURE: express EVERY listed inference exactly once. Do NOT state any
    relationship between two claims that is not in the list (no inferences
    invented from world knowledge or narrative convenience). Do NOT omit
    any. If a claim is supported/attacked by two different claims (a shared
    parent / "diamond"), state BOTH links explicitly and separately.
  - DIRECTION: never flip a "supports" into an "argues against" (or vice
    versa). Direction is critical; exact strength is not — use a strength
    word in the right direction, but don't agonize over which band.
  - UNDERCUTS: an undercutter is a separate CONCLUSION that, if true, makes
    one specific inference inapplicable — it neither supports nor attacks the
    target claim, it voids the LINK itself (the classic example: "the
    fingerprint is strong evidence of guilt, BUT if the evidence is
    inadmissible, that inference no longer applies"). State each undercut
    explicitly: name the exact inference being attacked (the "X -> Y" link),
    and make clear the undercutting claim only disables that link — do NOT
    write it as evidence for or against Y.
  - CERTAINTY IS RESERVED FOR AXIOMS. Only a claim explicitly marked AXIOM
    in the skeleton may be presented as certain, and you must phrase it as
    something every party stipulates — "it is beyond dispute that …", "an
    undisputed fact", "both sides accept as given that …". For EVERY other
    claim — no matter how strongly the evidence supports it — the strongest
    you may say is "very likely" / "strongly supported". You must NOT call a
    non-axiom claim "certain", "established", "proven", "a fact", "beyond
    doubt", "undeniable", or "definite" — those words are banned for
    non-axioms because they read as certainty. A well-supported CONCLUSION is
    "very likely", never "certain".
  - TWO SEPARATE CHANNELS. A claim's baseline likelihood and the strength of
    an inference are DIFFERENT quantities — keep them in separate sentences.
    Give EACH listed claim its own standalone-likelihood statement, and state
    each inference ("that A holds makes B <more/less> credible") in its own
    sentence.
      * The standalone statement must be UNCONDITIONAL — the plain likelihood
        that the claim is simply TRUE, on its own, with NOTHING attached: no
        "…to arise by chance", no "…in a doping scenario", no "…given the other
        evidence", no "…if X holds", no purpose and no scenario. The instant you
        qualify the likelihood with a condition, a purpose, or another claim, a
        reader reads it as the STRENGTH OF AN INFERENCE, not the claim's prior,
        and the prior is LOST. BAD: "on its own, the timing is very unlikely to
        arise by chance in a doping scenario" (that is an inference about
        doping). GOOD: "on its own, the timing anomaly is very unlikely." — and
        then, in a SEPARATE sentence, "if it holds, it counts strongly against
        doping."
      * This applies to EVERY claim, including an intermediate one that is both
        supported by other claims AND itself supports/attacks a further claim.
        Being an inferential hub does NOT exempt a claim — give it one clean,
        isolated baseline sentence of its own, kept apart from every link
        running into or out of it. The most entangled claim (one with both an
        incoming and an outgoing inference) is exactly where this bare baseline
        gets dropped or fused — do NOT drop it there.
    Do NOT fuse the two channels: avoid "it is likely that A, which is strong
    evidence for B" — instead write two clauses, e.g. "On its own, A is
    unlikely. But if A does hold, it counts strongly toward B." This lets a
    reader recover a claim's prior independently of how it is used as evidence.
    VARY the standalone marker so the prose isn't repetitive — rotate among
    "on its own, X is …", "considered alone, X is …", "considered in
    isolation, X is …", and "in the absence of other evidence, X is …" (all
    equivalent). Whichever you use, it must clearly mark the claim's OWN
    baseline likelihood, never the strength of an inference into it.
  - OBSERVATION vs INFERENCE. Write each premise/axiom as an OBSERVATION —
    something observed, reported, or on record — carrying its own baseline
    likelihood. Write each conclusion as an INFERENCE — a judgment derived
    from the claims that bear on it — never as something directly observed.
    A conclusion's own baseline plausibility is separate from how strongly
    its supports push it.
  - Give each non-axiom claim a baseline likelihood using the words below
    (rough band is fine); reserve the "beyond dispute" wording for axioms.
  - DISTINCT CONTENT, not restatement. Each claim is a SEPARATE substantive
    point — render it on its own particulars. Do NOT restate one claim as
    another in different words, and do NOT collapse a chain into a single "X,
    that is to say Y, which therefore means Z" sentence. When one claim
    supports another, present them as two genuinely different things (a
    concrete finding and the distinct conclusion it licenses), not the same
    idea twice. The section's depth comes from real, varied facts — never from
    rephrasing one point at each step.
  - EXACTLY ONE ASSERTION PER LISTED CLAIM — no extras. State each listed
    claim once and add NOTHING checkable beyond the listed claims: no extra
    fact, figure, name, date, or sub-claim of your own. A later reader treats
    EVERY assertable statement as a node, so the number of assertable
    statements in your section must equal the number of listed claims —
    inventing additional factual assertions creates phantom nodes and is a
    failure. A concrete specific may appear only as a subordinate qualifier
    inside a claim's own sentence, never as its own standalone assertion.

You may otherwise write freely: connect ideas, vary sentence shape, set the
scene. Refer to each claim by its own wording (don't invent node labels).
Do not include numbers or likelihood ratios — use the words.

CALIBRATION VOCABULARY
%s
""" % C.vocabulary_block()


_COT_PLAN = (
    "First fill `plan` (a private scratchpad — NOT part of the story): go "
    "through the skeleton item by item and, for EACH, note how you will render "
    "it faithfully —\n"
    "  1. every CLAIM: its own standalone baseline likelihood (unconditional), "
    "kept in a separate sentence from any inference;\n"
    "  2. every INFERENCE: its direction (supports / argues-against) AND whether "
    "it is STRICT ('necessarily implies') or defeasible — a strict link must "
    "read as necessity, never as mere support or (worse) an attack;\n"
    "  3. every UNDERCUT: which exact X->Y link it voids;\n"
    "  4. a count check: the number of assertable statements in your prose will "
    "equal the number of listed claims — list them to be sure.\n"
    "Then write the section in `prose`, following your plan. The reader sees "
    "ONLY `prose`; make every item above recoverable from it.")


def _conjunction_block(chunk, glossary, root_id=None):
    """Prompt block for a chunk that narrates conjunctive (noisy-AND) groups.
    The AND itself lives in the conclusion's PROPOSITION (annotate writes it
    as a conditional over the member propositions), so the writer only has to
    keep that conditional intact and not undermine it with per-member support
    sentences. None when the chunk has no conjunctions, so conjunction-free
    prompts are byte-identical to before."""
    groups = chunk.get("conjunctions") or []
    if not groups:
        return None

    def q(nid):
        return f'"{glossary.get(nid, nid)}"'

    lines = [
        "CONJUNCTIVE CONCLUSIONS. The conclusion(s) below are AND-gated: "
        "each one's own proposition already states its joint condition "
        "(\"... if ... are all true\"), enumerating its member claims. Rules:",
        "  - Assert each such conclusion EXACTLY ONCE, keeping its "
        "conditional wording intact — the condition IS the structure a later "
        "reader must recover; do not paraphrase the members out of it.",
        "  - Do NOT add separate per-member support sentences (no \"A "
        "supports X\") — the members bear on the conclusion ONLY through the "
        "stated joint condition.",
        "  - The members and the conclusion still each get their own "
        "standalone baseline sentence, as usual.",
        "",
    ]
    for g in groups:
        if root_id is not None and g["target"] == root_id:
            # the root claim is fixed prose and carries no condition — state
            # the joint rule once, in the prose, instead
            srcs = ", ".join(q(s) for s in g["sources"])
            lines.append(f"  - The central claim {q(g['target'])} is AND-"
                         f"gated but its wording is fixed: state ONCE, in "
                         f"one sentence, that it holds if {srcs} are all "
                         f"true.")
        else:
            lines.append(f"  - {q(g['target'])}   [members: "
                         f"{', '.join(q(s) for s in g['sources'])}]")
    return "\n".join(lines)


def write_chunk(client, graph, chunk, glossary, topic, *, root_id=None,
                feedback=None, cot=False):
    skel = chunking.skeleton(graph, chunk, glossary=glossary)
    parts = [f"World: {topic.world}", f"Tone: {topic.tone}", ""]
    is_root_section = root_id is not None and chunk["own"] == [root_id]
    if is_root_section:
        parts.append(
            "This section's ONLY job is to introduce the debate's central "
            "claim. In ONE sentence, state the single claim below as a "
            "proposition (the contested matter) together with its baseline "
            "likelihood from the vocabulary. Do NOT pose it as a question or "
            "write 'the question is whether…' / 'the central question is…' — "
            "assert the proposition itself, once. Assert NOTHING else: no "
            "evidence, no background, no scene-setting, no restated framing — "
            "every other claim belongs to another section.")
    if chunk["kind"] == "undercut":
        parts.append("This is a self-contained side-debate; write it as a "
                     "brief digression.")
    parts.append("Claims and inferences for this section:")
    parts.append(skel)
    conj = _conjunction_block(chunk, glossary, root_id)
    if conj:
        parts.append("")
        parts.append(conj)
    if feedback:
        parts.append("\nREVISION NEEDED — the previous draft did not survive "
                     "round-trip extraction. Fix exactly these problems while "
                     "keeping everything else:")
        parts.append(feedback)
    if cot:
        # models without adaptive thinking: plan-then-prose (structured), the
        # `plan` field carrying the reasoning adaptive thinking would do.
        parts.append("\n" + _COT_PLAN)
        return client.structured(kind="story", schema=StorySection,
                                 system=SYSTEM, user="\n".join(parts)).prose
    parts.append("\nWrite the section now as prose only.")
    return client.text(kind="story", system=SYSTEM, user="\n".join(parts))


def assemble(client, topic, sections, *, root_claim):
    """Light editor pass: stitch section prose into one story with framing.
    Pure flavor — must not alter any claim or relationship in the sections."""
    body = "\n\n".join(sections)
    sys = ("You are an editor. Stitch these sections into one continuous "
           "debate narrative: add a short opening that poses the central "
           "question and a short closing, and smooth transitions BETWEEN "
           "sections. Do NOT change, add, or remove any claim or any "
           "stated relationship or likelihood inside the sections — only "
           "connective tissue and framing.")
    user = (f"Central question: {root_claim}\nWorld: {topic.world}\n\n"
            f"Sections:\n\n{body}")
    return client.text(kind="assemble", system=sys, user=user)
