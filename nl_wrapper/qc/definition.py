"""The definition checks: a definition's parts must fit its rule read
plainly (AND: the whole only when every part holds; OR: whenever any
does), no two parts one fact; and no part's text may reveal anything about
the other parts (the judged part-text check).

A definitional whole's parts are revealed one at a time, so each part's
text must speak only of ITS OWN part and the whole: pointing at the
existence, number or content of any other part leaks the definition's
structure before those parts are revealed. A part may still say what it
does and does not settle about the whole (AND: the whole cannot hold
without it, it does not by itself make the whole true; OR: it suffices,
the whole can hold without it): that is the operator's meaning for this
one part, not a pointer at another. The deterministic screen for it is
`text_screens.constituent_leaks`.
"""
import re
import textwrap

from .geometry import part_geometry
from .judge import (
    finalize,
    in_setting,
    lead_verdict,
    majority,
    run_jobs,
    split_by_confirmed,
)

_CONSTITUENT_RULES = {
    "and": ("AND: the whole is a different fact from each part, and it "
            "cannot be true unless EVERY part is true — each part is a "
            "NECESSARY condition of it — while all the parts together "
            "guarantee it."),
    "or": ("OR: the whole is a different fact from each part, and ANY ONE "
           "part being true guarantees it — each part is a SUFFICIENT "
           "condition of it — while it cannot be true when no part is."),
}


#: the definition check's questions, read plainly # D-29
_DEFINITION_PART_Q = {
    "and": ("For each part: is the whole true ONLY WHEN this part is true? "
            "Answer holds=false when, read plainly, the whole could be true "
            "with this part false; contradicts=true when the part and the "
            "whole cannot both be true as written;"
            " follows=true when the part is a step taken because the whole holds "
            "(an act, decision or record that follows once the whole is so), "
            "not a condition of it."),
    "or": ("For each part: is the whole true WHENEVER this part is true? "
           "Answer holds=false when, read plainly, this part could be true "
           "with the whole false; contradicts=true when the part and the "
           "whole cannot both be true as written;"
           " follows=true when the part is a step taken because the whole holds "
           "(an act, decision or record that follows once the whole is so), "
           "not a condition of it."),
}


_DEFINITION_CONVERSE_Q = {
    "and": ("Then the converse: once EVERY part is known true, is the whole "
            "then true? Answer converse_holds=false when, read plainly, the "
            "whole asserts something the parts together leave open."),
    "or": ("Then the converse: is the whole false whenever NO part is true? "
           "Answer converse_holds=false when, read plainly, the whole could "
           "be true with no part true."),
}


def definition_check_system(op):
    """The definition check's prompt for one whole, worded for its rule
    (`op`: "and" / "or") only. Claims only — no part text exists yet."""
    op = op if op in _CONSTITUENT_RULES else "and"
    return f"""\
You are checking one definitional claim from a fictional case file and the
claims that are its parts. The WHOLE is defined by a fixed logical rule
over its parts:
{textwrap.fill(_CONSTITUENT_RULES[op], 74)}

Read every claim as written, the way a careful juror would: by what its
words plainly assert about the world described. Do not invent
circumstances the case gives no hint of, do not lean on technicalities,
and do not read an absolute word at its most literal.

THE CASE'S SETTING and THE QUESTION IN DISPUTE follow these instructions.
Assume this world works as the real one does, except for what the setting
says exists or works there. Both belong to the case the claims are read
in. What the setting describes, and the act or state the question in
dispute is about, are circumstances the case itself gives: when one of
them is a way for the whole to be true, or to be false, that does not
run through the parts as the rule requires, the answer it gives counts.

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

Fill EVERY field of the structured output, in this order: parts (one
entry per part — its id exactly as given, holds, contradicts, follows,
and why in one line); converse_holds and converse_why (one line); overlaps (one entry
per overlapping pair — both ids exactly as given, the named carrier, and a
one-line note; empty when the parts are separate); then reasoning
(brief)."""


def _definition_user(whole_prop, parts, shared=None, linked=None):
    lines = [f'The whole: "{whole_prop}"', "", "Its parts:"]
    lines += [f'  - part {pid}: "{prop}"' for pid, prop in parts.items()]
    for (a, b), ups in sorted((shared or {}).items()):
        names = "; ".join(f'{u} ("{p}")' for u, p in ups)
        lines += ["", f"Parts {a} and {b} both stem from {names} in the case "
                      f"— what they share through it is by design."]
    for src, dst, *via in sorted(linked or []):
        mid = via[0] if via else ()
        through = ("; ".join(f'{m} ("{p}")' for m, p in mid) if mid else "")
        lines += ["", (f"Part {src} leads to part {dst} in the case through {through} "
                       f"(a causal path) — what they share through that path is by design."
                       if through else
                       f"Part {src} leads to part {dst} in the case (a causal "
                       f"path) — what they share through that path is by design.")]
    return "\n".join(lines)


def in_case(system, setting=None, hypothesis=None, whole=None):
    """The definition check's instructions with THE CASE'S SETTING and THE
    QUESTION IN DISPUTE after them (D-227): its judge reads the whole and
    its parts in the case they belong to, not alone. Both lines sit at the
    end, so the instructions before them are one cached prefix. A whole
    that IS the question in dispute is marked as that."""
    q = (f'"{hypothesis}"' + (" (it is the whole you are checking)"
                              if hypothesis == whole else "")
         if hypothesis else "(none given)")
    return f"{in_setting(system, setting)}\nTHE QUESTION IN DISPUTE: {q}"


def check_definition(client, whole_id, whole_prop, parts, op="and",
                     shared=None, linked=None, setting=None, hypothesis=None):
    """Blind-judge one whole's CLAIMS in one call (`parts` = {part id:
    proposition}, `op` the whole's rule, `shared` = {(a, b): [(ancestor id,
    proposition)]} and `linked` = [(source part, destination part, [(middle
    claim id, proposition)])] the designed overlap, see `part_geometry`; a
    connector's middle claims are shown with their text, D-137), read
    plainly: each part's
    answer (AND: is the whole true only when it is? OR: is the whole true
    whenever it is? — "no" is its not_necessary / not_sufficient misfit,
    a contradiction its "contradicts"), the CONVERSE (AND: with every part
    true, is the whole true? OR: can the whole hold with none? — a failure
    is the whole-level misfit, part "*", kind "not_settled"), and OVERLAPS
    (two parts that are not separate facts, beyond what they share through
    a common upstream claim). Each finding (a part and kind; a pair) is
    decided by `majority`, with a pass read a second time (D-229). Returns a
    list of failures: at most one "definition_misfit" and at most one
    "part_overlap" for the whole, confirmed findings and unconfirmed
    (advisory) ones in separate entries. `setting` and `hypothesis`: the
    case's setting line and the question in dispute's claim (`in_case`)."""
    from ..schemas import DefinitionVerdict
    system = in_case(definition_check_system(op), setting, hypothesis, whole_prop)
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
            elif x.follows:             # D-146
                out.setdefault((pid, "follows_whole"), x.why)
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

    # a pass is read a second time (D-229): one reading in sixteen of a
    # passed definition flags it, and a passed misfit is the review's
    # critical finding
    confirmed, _u, vs = majority(lambda _i: judge(), keys, reread_pass=True)
    lead = lead_verdict(vs, keys)
    m1, o1 = misfits(lead), overlaps(lead)
    if not (m1 or o1):
        return []
    out = []
    for done in (True, False):          # the confirmed findings first
        mf = sorted((k, n) for k, n in m1.items() if (("m", *k) in confirmed) == done)
        ov = sorted((k, v) for k, v in o1.items() if (("o", *k) in confirmed) == done)
        if mf:
            out.append(finalize(
                {"check": "definition_gate", "kind": "definition_misfit", "whole": whole_id,
                 "operator": op,
                 "misfits": [{"part": pid, "kind": kind, "note": note,
                              "claim": parts.get(pid, whole_prop)}
                             for (pid, kind), note in mf]}, done,
                "; ".join(f"{pid} {kind}: {note}" for (pid, kind), note in mf)))
        if ov:
            out.append(finalize(
                {"check": "definition_gate", "kind": "part_overlap", "whole": whole_id,
                 "operator": op,
                 "overlaps": [{"parts": list(k), "carrier": c, "note": n,
                               "shared_upstream": [u for u, _p in (shared or {}).get(k, [])]}
                              for k, (c, n) in ov]}, done,
                "; ".join(f"{a}/{b} share {c}: {n}" for (a, b), (c, n) in ov)))
    return out


def run_definition_check(client, graph, glossary, workers, only=None,
                        prime=True, setting=None, hypothesis=None):
    """Gate every definitional whole on its CLAIMS (`check_definition`),
    before any part text is written. `only` restricts to the given whole
    ids; `setting` and `hypothesis` are the case's (the judge reads the
    claims in it). Returns (checked wholes, failures)."""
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
        linked = [(a, b, [(m, glossary.get(m, "")) for m in mid]) for a, b, mid in linked]
        op = g.get("operator") or "and"
        jobs[t] = ({"check": "definition_gate", "whole": t},
                   lambda t=t, parts=parts, op=op, shared=shared, linked=linked: check_definition(
                       client, t, glossary[t], parts, op=op, shared=shared, linked=linked,
                       setting=setting, hypothesis=hypothesis))
    return run_jobs(jobs, workers, prime=prime)


def constituent_check_system(op):
    """The constituent check's prompt for one whole: its part TEXTS only
    (the claims' fit is the definition check's)."""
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

Fill EVERY field of the structured output, in this order: leaks (one
entry per offending part — its id exactly as given, the offending words
quoted from its text, and a one-line note; empty when every text is
atomic), then reasoning (brief)."""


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
    from ..schemas import ConstituentLeakVerdict
    system, user = constituent_check_system(op), _constituent_user(whole_prop, parts)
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
    return [finalize({"check": "constituent_gate", "kind": "structure_leak",
                      "whole": whole_id, "parts": ps}, done,
                     "; ".join(f"{p['part']}: {p['note'] or p['words']}" for p in ps))
            for done, ps in split_by_confirmed(list(flagged.values()),
                                               lambda p: p["part"] in confirmed)]


def run_constituent_check(client, graph, glossary, constituent_texts, workers,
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
        jobs[t] = ({"check": "constituent_gate", "whole": t},
                   lambda t=t, parts=parts, op=op: check_constituents(
                       client, t, glossary[t], parts, op=op))
    return run_jobs(jobs, workers, prime=prime)
