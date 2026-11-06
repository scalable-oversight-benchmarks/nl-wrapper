"""The report writer: each claim's report on file (its observation and what
it does to the claim's odds), and its assembly and checks."""

from .. import calibration as C
from ..qc.geometry import linked_claims
from .assembly import normalize_clause, restates_its_claim, unframed
from .relations import ONE_WORLD_RULE, PLAIN_LANGUAGE_RULE, RESERVED_FACTOR_RULE

EVIDENCE_FRAME_EFFECT = "Given this, "            # the report on file is TRUE


EVIDENCE_FRAME_ABSENT = "Had it not been so, "     # the report came back negative


def assemble_evidence(observation, effect, effect_if_absent=None):
    """'{Fact on file}. Given this, {effect}.' — the observation stated as a
    FACT that is true in the case, and one clause saying what that fact
    being true does to the claim's odds (the observed-true reading, the
    game's rule: a claim's virtual evidence is observed positive on its
    reveal). With `effect_if_absent` (a report observed NEGATIVE, or one
    not yet observed) a second clause follows: 'Had it not been so, …'."""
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
    text = f"{EVIDENCE_FRAME_EFFECT}{unframed(effect)}."
    if effect_if_absent:
        text += f" {EVIDENCE_FRAME_ABSENT}{unframed(effect_if_absent)}."
    return text


EVIDENCE_SYSTEM = """\
You are writing the OBSERVATION ON FILE for one claim of a fictional
debate case file. Every claim has exactly ONE instrument that
reads on it — a record, test result, log entry, witness statement,
inspection, or measurement — and its report IS ON FILE: a fact of the case,
true, that the judge will be shown. For the listed claim write:

  - source: who or what produced the record, in plain words — the people,
    crew, office, ledger or instrument ("the Merrow ferrymen", "the
    customs launch's crew", "the harbour master's tide gauge").

  - observation: ONE sentence stating the fact — what the instrument is and
    what it reported, concretely and in-world, as something that IS the
    case ("A locksmith's inspection of the Varden office desk found fresh
    scratches on its drawer lock"). It is a REPORT, not a verdict: it never
    says the claim is true or that it is false, and it never restates the
    claim's own words.
  - effect: how this fact being true bears on the claim — completes
    "Given this, …"; it lands the stated odds factor: the band word (or a
    close equivalent that is no other band's word) and the direction (the
    claim's odds RISE for a report that supports it, FALL for one that
    counts against it), conveyed
    through the instrument's reliability and what else could produce such a
    report. Any reason it gives rests ONLY on this report's fact as it
    stands, how this instrument works and what else could produce its
    reading — it never states or presumes a finding, examination, event or
    condition that no claim or report on file states (a later discovery
    the case does not contain).
      Claim: "The Harrow Mill strongroom door was forced open on the night
      of the theft." Fact on file: a smith's bill from a month before
      charges for straightening that door's bent bolt.
        GOOD: "a bolt already bent and mended a month before could give way
            without any forcing, so the claim's odds fall weakly"
        BAD:  "the bent bolt is as readily put down to the earlier damage"
            (presumes the bolt was examined after the theft and found bent
            — no claim or report says so)
  - effect_if_absent: ONLY when asked for a claim (its report was not
    found, or is not yet known): what the report NOT being on file would
    have done to the claim's odds — completes "Had it not been so, …".
    Otherwise leave it empty.

Rules:
  - CLAIM vs OBSERVATION. The claim is the STATE OF THE WORLD — what is
    the case. The observation is the INSTRUMENT'S READING — a named
    procedure, record or measurement, and what it registered — which
    would come out this way if the claim held and differently if not. It
    identifies its subject but never re-asserts the claim's content (its
    condition, its quantity, its conclusion), however reworded; when the
    claim itself says what a record shows, read a DIFFERENT instrument,
    never that record again.
    Claim: "The Harrow Mill waterwheel stood jammed for the whole of the
    autumn quarter."
      GOOD: "The Harrow millpond's gauge-post chalk marks climb week after
          week through the autumn quarter, with no drawdown"
      BAD:  "The miller's day-book records the waterwheel standing jammed
          on every day of the autumn quarter" (the claim again behind
          "records")
  - The instrument reads on THIS claim only. It must not cite, presuppose,
    or lean on any OTHER claim of the case — in particular none of the
    claims listed against it (its causes and effects, the parts or whole
    of a definition it belongs to, the gates on its links) — and must not
    be an instrument another claim's observation already uses (see
    ALREADY-USED): one source never attests twice.
  - THE WHOLE CASE. You are shown every claim of the case and every
    report already on file. Your observation must not presuppose an
    object or event another claim introduces (a ledger "examined" when
    another claim does the recovering), must not contradict any claim or
    report (a cellar "sealed" when another report has a party enter
    there), and must not reword one.
  - ONE SOURCE, ONE REPORT. Never use as your source anyone or anything
    already serving as the source of another report — the same people,
    crew, vessel, office, ledger or witness, even under a different name
    or description ("the ferrymen" and "the Merrow boat crews" are one
    source). And the witness of a claim must never belong to the people
    the claim itself has observing: a claim about what a party found is
    never confirmed by a member of that party.
  - 8-30 words per effect clause, starting lowercase; the observation is
    8-30 words.
  - Convey the size through the band word; no digits, odds, or
    percentages.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_FACTOR_RULE + """
  - Name any arrangement, institution, or apparatus of THIS claim (or of
    a claim linked to it) with the exact name that claim uses — never a
    bare definite. The instrument you add is new: give it its own keeper
    and place, and never reuse an office, register, district authority or
    person that another claim or another claim's observation names.
Return the entry keyed to the listed node id."""


#: verbs an effect clause opens with when it has lost its subject ("Given
#: this, powerfully raises the claim's odds" — r3 review, n9-ve to n11-ve)
_SUBJECTLESS_OPENERS = frozenset(
    "raises lowers lifts pushes drives makes tilts eases cuts boosts reduces "
    "increases decreases weakens strengthens moves shifts counts tells bears "
    "leaves puts sets brings sends keeps gives takes points argues favours "
    "favors undercuts supports dents nudges trims sinks swings".split())


def effect_clause_problem(clause):
    """A malformed evidence effect clause, or None: one that opens with
    "given" (the frame "Given this, …" is added for you), or that has no
    subject — it opens with a verb, or an adverb and a verb."""
    words = [w.strip(",;:'\"").lower() for w in unframed(clause).split()]
    if not words:
        return None
    if words[0] == "given":
        return ('starts with "given" — the frame "Given this, …" is added for '
                'you; open with the subject')
    if words[0] in _SUBJECTLESS_OPENERS or (
            len(words) > 1 and words[0].endswith("ly")
            and words[1] in _SUBJECTLESS_OPENERS):
        return ("has no subject — write a full clause with its own subject "
                "(\"the record raises the claim's odds …\")")
    return None


def _evidence_ok(obs, effect, prop, effect_if_absent=None, *, want_absent=False,
                 source=None):
    errs = []
    if source is not None and not 1 <= len(normalize_clause(source).split()) <= 15:
        errs.append("source must name who or what produced the record in "
                    "1-15 words")
    no = len(normalize_clause(obs).split())
    if not 4 <= no <= 40:
        errs.append(f"observation is {no} words (want 8-30)")
    if restates_its_claim(obs, prop):
        errs.append("observation restates the claim's own words")
    clauses = [("effect", effect)]
    if want_absent:
        clauses.append(("effect_if_absent", effect_if_absent or ""))
    for label, clause in clauses:
        n = len(normalize_clause(clause).split())
        if not 4 <= n <= 40:
            errs.append(f"{label} is {n} words (want 8-30)")
        problem = effect_clause_problem(clause)
        if problem:
            errs.append(f"{label} {problem}")
    return errs


def evidence_factor_line(ev):
    """The number an evidence text must land, in words: the odds factor the
    observed outcome applies to the claim (`factor`, from the skeleton:
    LR+ for a report on file, LR- for a negative one), or — for a report
    whose outcome is not yet known — both outcomes' factors."""
    fac = ev.get("factor")
    if fac is not None:
        d, word = C.factor_to_phrase(fac)
        verb = {"up": "RAISES", "down": "LOWERS"}.get(d, "leaves unchanged")
        return f"effect band: the report {verb} the claim's odds — \"{word}\""
    p1, p0 = ev.get("p_if"), ev.get("p_if_not")
    if p1 is None or p0 is None:
        return "effect band: unknown"
    lr_plus = p1 / p0 if p0 else float("inf")
    lr_minus = (1 - p1) / (1 - p0) if p0 < 1 else float("inf")
    d1, w1 = C.factor_to_phrase(lr_plus)
    d2, w2 = C.factor_to_phrase(lr_minus)
    return (f"effect band (report found): {'RAISES' if d1 == 'up' else 'LOWERS'} the "
            f"odds, \"{w1}\"; effect_if_absent band (report not found): "
            f"{'RAISES' if d2 == 'up' else 'LOWERS'} the odds, \"{w2}\"")


def _used_line(u):
    """One ALREADY-USED line: an observation text, or a written report
    ({"claim", "observation", "source"})."""
    if isinstance(u, dict):
        src = f"source: {u['source']} — " if u.get("source") else ""
        return f"  - [{u.get('claim', '?')}] {src}{u.get('observation', '')}"
    return f"  - {u}"


def claim_evidence(client, graph, nid, glossary, topic, *, used=None,
                   feedback=None, names=None):
    """Generate the evidence text of claim `nid` when it carries an
    evidence node (`graph["evidence"]`, see causal_graph.skeleton).
    Returns {nid: {"source", "observation", "effect",
    "effect_if_absent", "text"}} when it validates (two attempts; a
    failure is absent — the pipeline reports them and healing
    retries). `used` lists the reports already written elsewhere
    ({"claim", "observation", "source"}, or bare observation texts); the
    writer is also shown every claim of the case (`glossary`) and `names`,
    the case's named things under their canonical names (the entity
    register)."""
    from ..schemas import EvidenceList
    ev = graph.get("evidence") or {}
    # the claims the observation check holds the observation against: causes,
    # effects, the parts or whole of a definition, the gates on its links
    links = linked_claims(graph)
    eligible = [nid] if (nid in ev and nid in glossary
                         and ev[nid].get("p_if") is not None) else []
    if not eligible:
        return {}
    # the run-stable context — World, every claim, the named things — ends
    # the (cached) system prompt; each message carries only its own claims
    # and the reports written so far
    sys_lines = [EVIDENCE_SYSTEM, "", f"World: {topic.world}", "",
                 "THE CASE'S CLAIMS (the ones you write for included) — "
                 "never presuppose, contradict or reword any claim other than "
                 "the one a report reads on:"]
    sys_lines += [f"  - {k}: \"{glossary[k]}\"" for k in glossary]
    if names:
        sys_lines += ["", "NAMED THINGS ALREADY IN THE CASE — when you mention "
                          "one of them, use exactly this name; never give one "
                          "of them a second name or place:"]
        sys_lines += [f"  - {n}" for n in names]
    system = "\n".join(sys_lines)
    base = ["The claim needing its observation on file:"]
    want_absent = {nid: ev[nid].get("factor") is None for nid in eligible}
    for nid in eligible:
        base.append(f"  - {nid}: \"{glossary[nid]}\"")
        base.append(f"      {evidence_factor_line(ev[nid])}")
        if want_absent[nid]:
            base.append("      (this claim's report outcome is not yet known: "
                        "write effect_if_absent as well)")
        linked = [k for k in links.get(nid, []) if k in glossary]
        if linked:
            base.append("      other claims it must NOT lean on: "
                        + "; ".join(f"\"{glossary[k]}\"" for k in linked))
    if used:
        base.append("\nALREADY-USED reports elsewhere in this case — use a "
                    "clearly different instrument and SOURCE (never the same "
                    "people, crew, vessel, office or ledger under another "
                    "name), and contradict none of them:")
        base.extend(_used_line(u) for u in used)
    if feedback:
        base.append("\nREVISION FEEDBACK — a quality check flagged your "
                    "previous entries as follows; fix exactly this:\n"
                    + feedback)
    user, result, pending = "\n".join(base), {}, list(eligible)
    for _attempt in range(2):
        out = client.structured(kind="evidence", schema=EvidenceList,
                                system=system, user=user)
        got = {x.node_id: x for x in out.evidence if x.node_id in set(pending)}
        bad = []
        for nid in pending:
            x = got.get(nid)
            errs = (["missing entry"] if x is None else
                    _evidence_ok(x.observation, x.effect, glossary[nid],
                                 x.effect_if_absent, want_absent=want_absent[nid],
                                 source=x.source))
            if errs:
                bad.append(f"{nid}: " + "; ".join(errs))
            else:
                absent = unframed(x.effect_if_absent) if want_absent[nid] else ""
                result[nid] = {"source": normalize_clause(x.source),
                               "observation": normalize_clause(x.observation),
                               "effect": unframed(x.effect),
                               "effect_if_absent": absent,
                               "text": assemble_evidence(x.observation, x.effect,
                                                         absent or None)}
        pending = [nid for nid in pending if nid not in result]
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result
