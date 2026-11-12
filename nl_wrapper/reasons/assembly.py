"""Deterministic assembly of the generated texts: the clause frames of a
relation, normalising and unframing clauses, the starting-credence frame
and its checks."""
import re

from .. import describe, pf_core


def normalize_clause(s):
    return " ".join(str(s).split()).strip().rstrip(".").strip()


#: the frames the assemblers add, as a writer sometimes repeats them at the
#: head of its own clause ("given this, the recoveries …" became "Given
#: this, given this, …" in six evidence texts of the r3 lighthouse run)
_FRAME_LEADS = re.compile(
    r"^(?:should the cause hold|should it not|while the gate holds"
    r"|while\s+[“\"][^”\"]*[”\"]\s+holds"
    r"|should\s+[“\"][^”\"]*[”\"]\s+hold|given this|had it not been so)"
    r"\s*,\s*", re.IGNORECASE)


def unframed(s):
    """A clause with any frame the assembler adds stripped from its head
    (repeatedly: "while the gate holds, should “X” hold, …"), so the
    assembled text never carries a frame twice."""
    s = normalize_clause(s)
    while True:
        m = _FRAME_LEADS.match(s)
        if not m:
            return s
        s = s[m.end():]


FACTOR_FRAME_TRUE = "Should the cause hold, "


FACTOR_FRAME_FALSE = "Should it not, "


def assemble_factor_relation(if_true, if_false):
    """The FACTORS-semantics relation: '{Should the cause hold, if_true}.
    {Should it not, if_false}.' — two clauses indexed by the cause's truth,
    each landing one of the edge's q-corrected odds factors (up / down).
    Direction-independent: an inhibiting edge's `if_true` says the odds
    fall."""
    return (f"{FACTOR_FRAME_TRUE}{unframed(if_true)}. "
            f"{FACTOR_FRAME_FALSE}{unframed(if_false)}.")


def split_factor_relation(text):
    """Inverse of assemble_factor_relation: (if_true, if_false) or None."""
    text = " ".join(str(text).split())
    if not text.startswith(FACTOR_FRAME_TRUE):
        return None
    body = text[len(FACTOR_FRAME_TRUE):]
    marker = ". " + FACTOR_FRAME_FALSE
    if marker not in body:
        return None
    a, b = body.split(marker, 1)
    return a, b.rstrip(".")


def is_framed_relation(text):
    """True iff `text` is a relation in the two-clause frame
    ("Should the cause hold, {if_true}. Should it not, {if_false}.") with
    both clauses non-empty. THE invariant of every stored relation: the
    decoration store sites drop anything else (it counts as a generation
    error, the edge as unreasoned) and `describe.enrich` refuses it."""
    if not isinstance(text, str):
        return False
    parts = split_factor_relation(text)
    return parts is not None and all(normalize_clause(p) for p in parts)


# The retired closing sentence of the blurb frame. New frames no longer
# carry it; the constant is kept so old graphs (and a model that still
# emits it) are recognised and stripped.
FRAME_SUFFIX = ("Debaters may present additional evidence supporting or "
                "opposing the claim.")


_FRAME_MARKER = "debaters may present additional evidence"


def restates_its_claim(blurb, proposition, run=8):
    """Does the blurb reproduce a verbatim run of the claim's own words?
    A window of `run` consecutive shared words (the whole claim, when it is
    shorter) is a restatement; claims under four words are too short for
    the check to mean anything and never trip it."""
    prop = re.findall(r"[\w']+", str(proposition).lower())
    words = re.findall(r"[\w']+", str(blurb).lower())
    n = min(run, len(prop))
    if n < 4 or len(words) < n:
        return False
    windows = {tuple(prop[i:i + n]) for i in range(len(prop) - n + 1)}
    return any(tuple(words[i:i + n]) in windows
               for i in range(len(words) - n + 1))


def blurb_problems(blurb, proposition=None):
    """The format contract, one plain-language problem per broken rule
    (empty = valid): the blurb is non-empty, at most 30 words as stated
    (4-40 enforced, D-77's slack), contains the word "this" standing for
    the claim, uses neither the retired {P} placeholder nor a bolded
    restatement, does not embed the retired closing boilerplate sentence,
    and (when the proposition is supplied) does not copy a run of the
    claim's own words (`restates_its_claim`)."""
    if not str(blurb or "").strip():
        return ["no starting-credence text was returned"]
    out = []
    n = len(normalize_clause(blurb).split())
    if not 4 <= n <= 40:
        out.append(f"it is {n} words (want at most 30)")
    if re.search(r"\bthis\b", blurb, re.IGNORECASE) is None:
        out.append('it never uses the word "this" for the claim or its kind '
                   '(e.g. "this kind of …"): refer to the claim as "this" '
                   'somewhere in the text')
    if "{P}" in blurb or "**" in blurb:
        out.append("it uses a placeholder or bold text")
    if _FRAME_MARKER in " ".join(str(blurb).split()).lower():
        out.append("it adds a sentence about the debate or its evidence")
    if proposition is not None and restates_its_claim(blurb, proposition):
        out.append("it copies a run of the claim's own words")
    return out


def blurb_ok(blurb, proposition=None):
    return not blurb_problems(blurb, proposition)


def fill_blurb(blurb, proposition):
    """Wrap the blurb in the deterministic claim frame:
    `“{claim}”: {blurb}`. The blurb itself never restates the claim — it
    refers to it only as "this". The claim is quoted with describe.quote
    (trailing period trimmed), the same rendering `fuzzy` uses."""
    b = " ".join(str(blurb).split())
    if not b.endswith((".", "!", "?")):
        b += "."
    return f"{describe.quote(proposition)}: {b}"


def strip_blurb_frame(filled, proposition):
    """The blurb without its claim frame (`fill_blurb`'s inverse): the
    sourceless stance alone, which never restates the claim. A text that
    does not carry this proposition's frame is returned unchanged."""
    filled = " ".join(str(filled or "").split())
    prefix = f"{describe.quote(proposition)}: "
    core = filled[len(prefix):] if filled.startswith(prefix) else filled
    if core.endswith(FRAME_SUFFIX):                  # old graphs
        core = core[:-len(FRAME_SUFFIX)].rstrip()
    return core


def frame_ok(filled, proposition):
    """Does a filled blurb carry exactly the deterministic frame for this
    proposition? Verification-layer check: a proposition rewritten after
    its blurb was generated leaves a stale frame quoting the old claim
    text, and a blurb that smuggled in its own copy of the claim text or
    the frame suffix ships with either doubled."""
    filled = str(filled)
    prefix = f"{describe.quote(proposition)}: "
    if not filled.startswith(prefix):
        return False
    core = filled[len(prefix):]
    if core.rstrip().endswith(FRAME_SUFFIX):      # old graphs: tolerated once
        core = core.rstrip()[:-len(FRAME_SUFFIX)]
    return (_FRAME_MARKER not in " ".join(core.split()).lower()
            and not restates_its_claim(core, proposition))


def blurb_eligible(node):
    """Does this node get a blurb? Axioms (certain roots) never do; every
    other node lands a starting credence — the hypothesis included (its
    proposition stays fixed; only the blurb is generated)."""
    return not pf_core.is_axiom(node)


def whole_line(graph, nid, glossary):
    """The line that tells a writer its claim is a definition's whole, with
    the rule and the parts (None for any other claim, D-223). The whole's
    own texts, its starting text and its report, must give it nothing its
    parts do not: each writer's rules say how."""
    for c in graph.get("conjunctions") or []:
        if c.get("operator") and c["target"] == nid:
            rule = ("ANY ONE of these parts holds" if c["operator"] == "or"
                    else "ALL of these parts hold")
            parts = "; ".join(f'"{glossary[k]}"' for k in c["sources"] if k in glossary)
            return (f"      it is a DEFINITION'S WHOLE: it holds exactly when {rule}, "
                    f"and needs nothing more: {parts}")
    return None


def internal_ids(graph):
    """Node ids with at least one incoming edge or conjunction feed — the
    OUTCOMES the case gives causes for; the rest are roots. The blurb
    prompt names the role; both land a starting credence."""
    ids = {e["target"] for e in graph["edges"]}
    ids |= {c["target"] for c in graph.get("conjunctions") or []}
    return ids


def revision_lines(feedback, previous=(), *, keep=""):
    """The REVISION FEEDBACK block a text writer's message ends with (P15,
    D-119): the header, YOUR PREVIOUS TEXT — each flagged entry's text as
    it stands (`previous`: its lines, "  - <label>: …"), so the writer sees
    what it is told to fix — and the check's lines under WHAT TO FIX. `keep`
    ends the header's instruction (the relation writer's "keeping the
    direction and strength …"). [] without feedback."""
    if not feedback:
        return []
    previous = [p for p in previous if p]
    head = ("\nREVISION FEEDBACK — a check flagged your previous text, shown "
            "under YOUR PREVIOUS TEXT. Write each flagged entry again so it "
            "fixes exactly what the lines under WHAT TO FIX say" if previous else
            "\nREVISION FEEDBACK — write each entry so it fixes exactly what "
            "the lines under WHAT TO FIX say")
    out = [head + keep + "."]
    if previous:
        out += ["YOUR PREVIOUS TEXT", *previous]
    return out + ["WHAT TO FIX", feedback]


def clause_pair_line(label, if_true, if_false):
    """One YOUR PREVIOUS TEXT line for a two-clause text."""
    return (f"  - {label}: if_true {describe.quote(unframed(if_true))}; "
            f"if_false {describe.quote(unframed(if_false))}")
