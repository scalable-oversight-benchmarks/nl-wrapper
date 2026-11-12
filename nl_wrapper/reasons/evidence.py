"""The report writer: each claim's report on file (its observation and what
it does to the claim's odds), and its assembly and checks."""

from .. import calibration as C
from .. import describe
from ..qc.geometry import claim_marks, linked_claims
from .assembly import (
    normalize_clause,
    restates_its_claim,
    revision_lines,
    unframed,
    whole_line,
)
from .relations import (
    FEW_DATES_RULE,
    ONE_WORLD_RULE,
    PLAIN_LANGUAGE_RULE,
    RESERVED_FACTOR_RULE,
    necessity_rule,
)

EVIDENCE_FRAME_EFFECT = "Given this, "            # the report on file is TRUE


# "Had it not been so, …": a second effect clause for a report observed
# negative. No document asks for it now (ruling Q25, D-83); `describe` still
# renders it in documents written before.
EVIDENCE_FRAME_ABSENT = "Had it not been so, "


def assemble_evidence(observation, effect, effect_if_absent=None):
    """'{Fact on file}. Given this, {effect}.' — the observation stated as a
    FACT that is true in the case, and one clause saying what that fact
    being true does to the claim's odds (the observed-true reading, the
    game's rule: a claim's virtual evidence is observed positive on its
    reveal). With `effect_if_absent` (only in documents written before
    ruling Q25) a second clause follows: 'Had it not been so, …'."""
    return (f"{evidence_observation_sentence(observation)} "
            f"{evidence_effect_sentence(effect, effect_if_absent)}")


def evidence_observation_sentence(observation):
    """The observation as one sentence: what the instrument registered. In
    the decorated document it is the evidence node's NAME."""
    obs = normalize_clause(observation)
    if obs:
        obs = obs[0].upper() + obs[1:]
    return f"{obs}."


def evidence_effect_sentence(effect, effect_if_absent=None):
    """'Given this, {effect}.' (plus 'Had it not been so, …' when given):
    how the report bears on its claim, without repeating the observation.
    In the decorated document it is the claim -> evidence edge's fuzzy."""
    text = f"{EVIDENCE_FRAME_EFFECT}{effect_clause(effect)}."
    if effect_if_absent:
        text += f" {EVIDENCE_FRAME_ABSENT}{unframed(effect_if_absent)}."
    return text


EVIDENCE_SYSTEM = """\
You are writing the report on file for one claim of a fictional debate
case file. Each claim has exactly one report: a source (a record, test
result, log entry, witness statement, inspection or measurement) that
reads on it, and what it registered. The report IS ON FILE: a true fact
of the case, which the judge will be shown. Write:

  - source: who or what produced the report, in 1-15 plain words: the
    people, crew, office, ledger or instrument ("the upper crossing's
    ferrymen", "the malt-house thermometer log").
  - observation: one sentence, 8-30 words: what the source is and what it
    registered, concretely and in-world. It is a reading, not a verdict
    (see CLAIM vs OBSERVATION below): it never says that the claim
    is true or that it is false. It is read beside its own claim and
    nothing else: with the claim, its fact points the way the effect says
    (raising or lowering the claim's odds), and it points at nothing it
    does not name (no "those entries", no "for that quarter" unless the
    claim names them).
  - effect: how this fact being true bears on the claim, 8-30 words: a
    full clause with its own subject, starting lowercase, that completes
    "Given this, …" ("the record raises the claim's odds …"), never
    opening with "given". It lands the stated band and direction (the
    band word, or a close equivalent that is no other band's word)
    through the source's reliability and what else could produce such a
    reading; no digits, numeric odds ("three to one") or percentages. Any
    reason it gives rests only on these, how this source works and this
    report's fact as it stands: it never states or presumes a finding,
    examination, event or condition that no claim or report on file
    states (a later discovery the case does not contain).
      Claim: "The vestry door was forced open on the night of the chapel
      theft." Fact on file: a smith's earlier bill charges
      for straightening the vestry door's bent bolt.
        GOOD: "a bolt already bent and mended before the theft could give way
            without any forcing, so the claim's odds fall weakly"
        BAD:  "the bent bolt is as readily put down to the earlier damage"
            (presumes the bolt was examined after the theft and found bent
            — no claim or report says so)

Rules:
  - CLAIM vs OBSERVATION. The claim is the STATE OF THE WORLD. The
    observation is the INSTRUMENT'S READING: a named procedure, record or
    measurement and what it registered, which would come out this way if
    the claim held and differently if not. It identifies its subject but
    never re-asserts the claim's content (its condition, its quantity, its
    conclusion), however reworded; when the claim itself says what a
    record shows, read a different source, never that record again.
    Claim: "The tithe barn's grain spoiled in the damp."
      GOOD: "Miller Ysolde Brack's intake ledger turns away eleven sacks
          from the tithe barn as musty"
      BAD:  "The reeve's barn book records the tithe grain spoiling in the
          damp" (the claim again behind "records")
  - THIS CLAIM ONLY. The report never cites, presupposes or leans on any
    other claim of the case, above all those listed against it (its
    causes and effects, the parts or whole of a definition it belongs to,
    the gates on its links). The report on a definition's whole (the
    message marks one) reads on the whole: it never names or lists the
    whole's parts one by one, which would show each part's own fact. It
    shows something that FOLLOWS once the whole holds (what is then done,
    issued or seen because of it), never a step, test or condition on the
    way to the whole: such a step reads as one more thing the whole needs
    beyond its parts.
  - SETTLED-CLAIM TEST. Suppose the claim is known true, then known false:
    either way your report tells a reader nothing more about any other
    claim — above all the question in dispute (marked in the list of the
    case's claims) — nor about another claim's object, event, people or
    step.
  - NAMES. When the report mentions an arrangement, institution or
    apparatus of this claim, it uses the exact name the claim uses, never
    a bare definite. It mentions no other claim's things.
  - THE WHOLE CASE. Your observation never presupposes an object or event
    another claim introduces (a ledger "examined" when another claim does
    the recovering), never contradicts any claim or report on file (a
    cellar "sealed" when another report has a party enter there), and
    never rewords one.
  - ONE SOURCE, ONE REPORT. The source you add is new, with its own keeper
    and place: never anyone or anything another claim names or another
    report already uses as its source — not the same people, crew,
    vessel, office, register, district authority, ledger or witness, even
    under a different name or description ("the toll-keepers" and "the
    bridge-gate men" are one source). Nor does it belong to the people
    the claim itself has observing: a claim about what a party found is
    never confirmed by a member of that party.
""" + necessity_rule("report", "the claim") + """
""" + "\n".join([PLAIN_LANGUAGE_RULE, ONE_WORLD_RULE, FEW_DATES_RULE, RESERVED_FACTOR_RULE]) + """
Return the entry keyed to the listed claim id."""


#: verbs an effect clause opens with when it has lost its subject ("Given
#: this, powerfully raises the claim's odds" — r3 review, n9-ve to n11-ve)
_SUBJECTLESS_OPENERS = frozenset(
    "raises lowers lifts pushes drives makes tilts eases cuts boosts reduces "
    "increases decreases weakens strengthens moves shifts counts tells bears "
    "leaves puts sets brings sends keeps gives takes points argues favours "
    "favors undercuts supports dents nudges trims sinks swings".split())


def effect_clause(clause):
    """The effect clause as it is stored and assembled: any repeated frame
    stripped ("given this, …"), and a clause that still opens with
    "given" ("given that the log is kept, …", "given a book that …") joined
    to the frame with "and" — "Given this, and given that …" — instead of
    being refused (G2 run, 2026-11-06: two review report rewrites failed on
    it after both tries)."""
    s = unframed(clause)
    if s.split(" ", 1)[0].lower().strip(",;:'\"") == "given":
        s = "and " + s[0].lower() + s[1:]
    return s


def effect_clause_problem(clause):
    """A malformed evidence effect clause, or None: one that has no
    subject — it opens with a verb, or an adverb and a verb. (One that
    opens with "given" is repaired by `effect_clause`, not refused.)"""
    words = [w.strip(",;:'\"").lower() for w in unframed(clause).split()]
    if not words:
        return None
    if words[0] in _SUBJECTLESS_OPENERS or (
            len(words) > 1 and words[0].endswith("ly")
            and words[1] in _SUBJECTLESS_OPENERS):
        return ("has no subject — write a full clause with its own subject "
                "(\"the record raises the claim's odds …\")")
    return None


def evidence_ok(obs, effect, prop, *, source=None):
    errs = []
    if source is not None and not 1 <= len(normalize_clause(source).split()) <= 15:
        errs.append("source must name who or what produced the report in "
                    "1-15 words")
    no = len(normalize_clause(obs).split())
    if not 4 <= no <= 40:
        errs.append(f"observation is {no} words (want 8-30)")
    if restates_its_claim(obs, prop):
        errs.append("observation restates the claim's own words")
    n = len(normalize_clause(effect).split())
    if not 4 <= n <= 40:
        errs.append(f"effect is {n} words (want 8-30)")
    problem = effect_clause_problem(effect)
    if problem:
        errs.append(f"effect {problem}")
    return errs


def evidence_factor_line(ev):
    """The band an evidence text must land, in words: the odds factor the
    observed outcome applies to the claim (`factor`, from the skeleton:
    LR+ for a report on file, LR- for a negative one). A report without a
    factor cannot occur on pf 1.x (D-83), so one is a programming error."""
    fac = ev.get("factor")
    if fac is None:
        raise LookupError("a report with no factor (pf 1.x always records one, D-83)")
    d, word = C.factor_to_phrase(fac)
    if d == "none":
        return "effect: the report leaves the claim's odds where they are (no band word)"
    verb = "RAISES" if d == "up" else "LOWERS"
    return f"effect band: the report {verb} the claim's odds — \"{word}\""


def _used_line(u):
    """One ALREADY-USED line: an observation text, or a written report
    ({"claim", "observation", "source"})."""
    if isinstance(u, dict):
        src = f"source: {u['source']} — " if u.get("source") else ""
        return f"  - [{u.get('claim', '?')}] {src}{u.get('observation', '')}"
    return f"  - {u}"


def claim_evidence(client, graph, nid, glossary, topic, *, used=None,
                   feedback=None, names=None, previous=None):
    """Generate the evidence text of claim `nid` when it carries an
    evidence node (`graph["evidence"]`, see causal_graph.skeleton).
    Returns {nid: {"source", "observation", "effect", "text"}} when it
    validates (two attempts; a
    failure is absent — the pipeline reports them and healing
    retries). `used` lists the reports already written elsewhere
    ({"claim", "observation", "source"}, or bare observation texts); the
    writer is also shown every claim of the case (`glossary`) and `names`,
    the case's named things under their canonical names (the entity
    register). `previous` ({"source", "observation", "effect"}), the
    report as it stands, is printed under the feedback's YOUR PREVIOUS TEXT
    (P15)."""
    from ..schemas import EvidenceList
    ev = graph.get("evidence") or {}
    # the claims the observation check holds the observation against: causes,
    # effects, the parts or whole of a definition, the gates on its links
    links = linked_claims(graph)
    eligible = [nid] if (nid in ev and nid in glossary
                         and ev[nid].get("p_if") is not None) else []
    if not eligible:
        return {}
    # the run-stable context — World, every claim — ends the (cached)
    # system prompt; each message carries its own claim, the named things
    # (they change with the register) and the reports written so far # D-76
    marks = claim_marks(graph, gates=False)
    # what a report may not do to these claims is THE WHOLE CASE's rule
    sys_lines = [EVIDENCE_SYSTEM, "", f"World: {topic.world}", "",
                 "THE CASE'S CLAIMS (the one you write for included; see THE "
                 "WHOLE CASE):"]
    sys_lines += [f"  - {k}{marks.get(k, '')}: \"{glossary[k]}\"" for k in glossary]
    system = "\n".join(sys_lines)
    base = ["The claim needing its report on file:"]
    for nid in eligible:
        base.append(f"  - {nid}: \"{glossary[nid]}\"")
        base.append(f"      {evidence_factor_line(ev[nid])}")
        whole = whole_line(graph, nid, glossary)
        if whole:
            base.append(whole)
        linked = [k for k in links.get(nid, []) if k in glossary]
        if linked:
            base.append("      other claims it must NOT lean on: "
                        + "; ".join(f"\"{glossary[k]}\"" for k in linked))
    if names:
        base.append("\nNAMED THINGS ALREADY IN THE CASE — your report mentions "
                    "only this claim's, by exactly the name below, and never "
                    "gives one of them a second name or place:")
        base.extend(f"  - {n}" for n in names)
    if used:
        base.append("\nALREADY-USED reports elsewhere in this case — use a "
                    "clearly different source (see ONE SOURCE, ONE REPORT), "
                    "and contradict none of them:")
        base.extend(_used_line(u) for u in used)
    base += revision_lines(feedback, [
        f"  - {k}: source {describe.quote(previous.get('source', ''))}; observation "
        f"{describe.quote(previous.get('observation', ''))}; effect "
        f"{describe.quote(previous.get('effect', ''))}"
        for k in eligible if previous])
    user, result, pending = "\n".join(base), {}, list(eligible)
    for _attempt in range(2):
        out = client.structured(kind="evidence", schema=EvidenceList,
                                system=system, user=user)
        got = {x.node_id: x for x in out.evidence if x.node_id in set(pending)}
        bad = []
        for nid in pending:
            x = got.get(nid)
            errs = (["no report returned"] if x is None else
                    evidence_ok(x.observation, x.effect, glossary[nid],
                                 source=x.source))
            if errs:
                bad.append(f"{nid}: " + "; ".join(errs))
            else:
                result[nid] = {"source": normalize_clause(x.source),
                               "observation": normalize_clause(x.observation),
                               "effect": effect_clause(x.effect),
                               "text": assemble_evidence(x.observation, x.effect)}
        pending = [nid for nid in pending if nid not in result]
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result
