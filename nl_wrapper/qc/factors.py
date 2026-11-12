"""The judged checks of a text's numbers: a link's two odds factors (the
edge check), a gate text's factors and claimed effect, a report's factor
(the evidence check), a claim's starting credence.

A starting credence: a blurb carries a claim's starting credence in words
(reasons.CREDENCE_SYSTEM: the band word or a close equivalent, as a
sourceless stance). The judge reads the claim and the blurb, no numbers,
and states the one probability it conveys. The credence bands are few and
wide, so the pass rule is the gold's own band, or within CREDENCE_TOL of
the exact number (slack at a band edge: 0.62 read as 0.58 passes).
"""
import math

from .. import calibration as C
from ..pf_core import edge_gates as _edge_gates
from .geometry import claim_list, claim_marks
from .judge import advisory, in_setting, majority, run_jobs, tally_note

_FACTOR_CHECK_BODY = """\
You will be given two claims, X and Y, describing a fictional world, and
the case file's account of how X acts on Y. Arrows run from CAUSE to
EFFECT: X is put forward as a causal factor acting on the outcome Y.
THE CASE'S SETTING follows these instructions. Assume this world works as
the real one does, except for what the setting says exists or works
there; ignore narrative conventions.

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

You always have incomplete context; commit to your single best positive
numbers anyway."""

#: the factor judge's closing: the gate-text check's fields (no reliance
#: question there), and the edge check's (J-24, J-25: answer first,
#: reasoning last, one closing at the end of the composed prompt)
_FACTOR_FIELDS = """

Fill EVERY field of the structured output, in this order: up (a positive
number), down (a positive number), then reasoning (brief)."""

_EDGE_FIELDS = """

Fill EVERY field of the structured output, in this order: up (a positive
number), down (a positive number), relies_on (a list of claim ids, empty
when none), relied_words, then reasoning (brief)."""

FACTOR_CHECK_SYSTEM = _FACTOR_CHECK_BODY + _FACTOR_FIELDS


EDGE_RELIANCE_RULES = """

ONE MORE QUESTION (other claims). THE CASE'S CLAIMS, after these
instructions, list every claim of the case file. Take X as settled (known
true, or known false): does the account then make how Y moves depend on
any OTHER claim? The case adds up each cause's effect on its own, so with
X settled no other claim's truth may change what the account says X's
truth does to Y. An account fails when its process runs through a thing,
event, quantity or arrangement another claim asserts (another claim's
sluice, its loan, its witness); when X is only the opportunity or the
means and the process needs an act another claim states (someone
opening, sending, paying); or when it only works if another claim holds,
whichever claim that is (a cause of X, another cause of Y, the question
in dispute, any other). X's and Y's own content and the case's shared
setting (the same ship, port, people or period) never count, nor does a
gate on this link (marked in the list): it changes how the link works by
design. In relies_on, list each such claim's id exactly as listed; in
relied_words, quote the account's words that take them in; leave both
empty when, with X settled, nothing else matters. This question does not
change UP or DOWN: estimate those from the account as written."""


def edge_case_system(glossary, marks=None, setting=None):
    """The edge check's system prompt: the factor instructions, the reliance
    question, the closing, then THE CASE'S CLAIMS — every claim (`marks`:
    `geometry.claim_marks`, the question in dispute and the gates), the
    same for every edge of one pass, so the list sits in the cached
    prefix."""
    lines = [_FACTOR_CHECK_BODY + EDGE_RELIANCE_RULES + _EDGE_FIELDS, "",
             f"THE CASE'S SETTING: {setting or '(none given)'}", "",
             "THE CASE'S CLAIMS", ""]
    lines += claim_list(glossary, marks)
    return "\n".join(lines)


#: tolerance for a recovered factor: ±1 bin of the (PROVISIONAL) factor
#: banding (see calibration), for every factor check — the edge check's
#: entries, its implied-odds-ratio backup and magnitude confirm, the
#: gate-text check, and the evidence check on a report on file # D-32
FACTOR_BIN_TOL = 1


def factor_verdict(guess, gold):
    """(kind, note) for one recovered factor against gold, or (None, None)."""
    if guess <= 0:
        return "magnitude", "judge returned a non-positive factor"
    g_dir, g_word = C.factor_to_phrase(gold)
    j_dir, j_word = C.factor_to_phrase(guess)
    if g_dir == "none":
        # a hard gate's factor: the judge must read "unchanged" — accept
        # anything within the faint band of 1
        faint_top = C.FACTOR_BINS[0][1]
        return (None, None) if abs(math.log(guess)) <= math.log(faint_top) else (
            "magnitude", f"judge read a {j_dir}ward move of {guess:g}x where "
                         f"the odds are unchanged")
    if j_dir != g_dir:
        return ("direction", f"judge read the odds moving {j_dir} ({guess:g}x), "
                             f"gold moves them {g_dir}")
    gi = C.factor_bin_index(max(gold, 1 / gold))[1]
    ji = C.factor_bin_index(max(guess, 1 / guess))[1]
    if abs(gi - ji) > FACTOR_BIN_TOL:
        return ("magnitude", f"judge landed {abs(gi - ji)} bands from gold "
                             f"({j_word} vs {g_word})")
    return None, None


def _pair_verdict(u, d, up, down):
    """(kind, note) of a guessed factor pair (`u`, `d`) against the gold
    (`up`, `down`): entries first, the implied odds ratio as the backup;
    (None, None) on a pass."""
    ku, nu = factor_verdict(u, up)
    kd, nd = factor_verdict(d, down)
    if ku == "direction" or kd == "direction":
        return "direction", "; ".join(x for x in (nu, nd) if x)
    if ku is None and kd is None:
        return None, None
    # BACKUP: the implied odds ratio within tolerance of the gold ratio
    if u > 0 and d > 0 and up != down:
        gold_or, got_or = up / down, u / d
        if ((gold_or > 1) == (got_or > 1)
                and abs(C.factor_bin_index(max(gold_or, 1 / gold_or))[1]
                        - C.factor_bin_index(max(got_or, 1 / got_or))[1])
                <= FACTOR_BIN_TOL):
            return None, None
    return "magnitude", "; ".join(x for x in (nu, nd) if x)


def _classify_factors(est, up, down):
    """(kind, note) of one factor judgment's first failure, or (None, None).
    Whether the account is about the cause as stated, and describes
    production rather than an inference, is the mechanism judge's
    question (ruling P21): the factor judge is read for its numbers."""
    return _pair_verdict(float(est.up), float(est.down), up, down)


def check_factors(client, edge, src_prop, tgt_prop, reason_text, up, down,
                  *, label="edge_gate", context=None, case_claims=None,
                  own_gates=(), marks=None, setting=None):
    """Blind-judge one two-clause relation: does (propositions + relation
    text, no numbers) recover BOTH q-corrected odds factors — the UP factor
    from the "Should the cause hold" clause and the DOWN factor from the
    "Should it not" clause — within the band tolerance, with the right
    directions? Entries first; the implied odds ratio up/down within the
    tolerance of the gold ratio is the BACKUP when one entry misses but
    the directions agree. A wrong DIRECTION and a MAGNITUDE miss are
    decided by `majority` (a restatement is the restatement check's
    question; a nearby version of a claim or a missing process the
    mechanism check's) — unconfirmed, the flag is advisory (no repair).
    `context` (gate text) prefixes the judge's user message.
    `case_claims` ({id: proposition}, the edge check; `marks` their marks,
    `geometry.claim_marks`) adds the reliance question: with the cause
    settled true or false, does the account make the outcome's movement
    depend on ANY other claim (the cause's own causes included — given
    the cause, the model adds each cause's effect on its own)? The prompt
    is the same for every edge of a pass, so it caches. A reliance flag is
    decided by `majority` on its own (per claim named) and rides on the
    failure as `relies_on`; alone, its kind is "relies_on". The link's
    `own_gates` are never "another claim": a gate is about the link's
    mechanism by design, and the relation text describes the link with
    the gate off. Returns None on pass, else a failure dict whose `kind`
    routes the repair."""
    user = (f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"\n'
            f'Account on file: "{reason_text}"')
    if context:
        user = context + "\n" + user
    from ..schemas import FactorEstimate, GateFactorEstimate

    system, schema = ((edge_case_system(case_claims, marks, setting), FactorEstimate)
                      if case_claims
                      else (in_setting(FACTOR_CHECK_SYSTEM, setting), GateFactorEstimate))
    others = (set(case_claims or ()) - {edge["source"], edge["target"]}
              - set(own_gates or ()))

    def ask():
        return client.structured(kind="qc_factors", schema=schema,
                                 system=system, user=user)

    def relied(est):
        """The other claims this judgment says the account relies on."""
        said = getattr(est, "relies_on", None) or []
        return sorted({str(r).strip() for r in said} & others)

    def classify(est):
        return _classify_factors(est, up, down)

    def flags(est):
        out = {"fail"} if classify(est)[0] else set()
        out |= {("relies", r) for r in relied(est)}
        return out

    confirmed, _u, ests = majority(lambda _i: ask(), flags)
    est = ests[0]
    first = flags(est)
    if not first:
        return None
    kind1, note1 = classify(est)
    rel_ok = sorted(k[1] for k in confirmed if isinstance(k, tuple))
    if relied(est):
        words = str(getattr(est, "relied_words", "") or "").strip()
        rel_note = (f"the account's mechanism relies on what claim(s) "
                    f"{', '.join(relied(est))} state" + (f" ({words!r})" if words else ""))
        if kind1 is None:
            kind1, note1 = "relies_on", rel_note
    base = {"check": label, "source": edge["source"], "target": edge["target"],
            "source_text": src_prop, "target_text": tgt_prop,
            "reason_text": reason_text, "gold_up": round(up, 4),
            "gold_down": round(down, 4),
            "guessed_up": round(float(est.up), 4),
            "guessed_down": round(float(est.down), 4),
            "judgments": [[round(float(e.up), 4), round(float(e.down), 4)]
                          for e in ests]}
    if len(ests) > 1:
        base["confirm_up"] = round(float(ests[1].up), 4)
        base["confirm_down"] = round(float(ests[1].down), 4)
    if rel_ok:
        base["relies_on"] = rel_ok
        base["relied_words"] = next(
            (str(e.relied_words).strip() for e in ests
             if set(relied(e)) & set(rel_ok) and str(e.relied_words or "").strip()), "")
    tally = tally_note(ests, lambda e: flags(e))
    if not confirmed:
        return advisory({**base, "kind": kind1}, f"{kind1} flag ({note1}; flagged by {tally})")
    if "fail" not in confirmed:          # only the reliance is confirmed
        return {**base, "kind": "relies_on", "confirmed": True,
                "note": f"the account's mechanism relies on what claim(s) "
                        f"{', '.join(rel_ok)} state; CONFIRMED ({tally})"}
    # the most severe failure any flagging judgment found
    kind, note = max((classify(e) for e in ests if classify(e)[0]),
                     key=lambda kn: _SEVERITY[kn[0]])
    return {**base, "kind": kind, "confirmed": True,
            "note": f"{note}; CONFIRMED ({tally})"}


#: the factor judge's failure kinds, most severe last: a confirming
#: judgment that finds a MORE severe failure than the first reports it
_SEVERITY = {"magnitude": 0, "direction": 1}


def run_edge_check(client, graph, glossary, relations, workers,
                  only=None, prime=True, setting=None):
    """Gate every causal edge that has reason text (optionally only the
    (source, target) keys in `only`): the judge recovers the two odds
    factors (`check_factors`) and says whether, with the cause settled, the
    account still depends on another claim — every claim of the case rides
    in the shared system prompt. Returns (checked keys, failures)."""
    marks = claim_marks(graph)
    jobs = {}
    for e in graph["edges"]:
        key = (e["source"], e["target"])
        if key not in relations:
            continue
        if only is not None and key not in only:
            continue
        jobs[key] = ({"check": "edge_gate", "source": e["source"], "target": e["target"]},
                     lambda e=e, k=key: check_factors(
                         client, e, glossary[e["source"]], glossary[e["target"]], relations[k],
                         e["up"], e["down"], case_claims=glossary, own_gates=_edge_gates(e),
                         marks=marks, setting=setting))
    return run_jobs(jobs, workers, prime=prime)


def run_gate_text_check(client, graph, glossary, gate_texts, workers,
                       only=None, prime=True, setting=None):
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
               f'below describes the link WHILE this gate holds. It reads '
               f'"While “<the gate>” holds, should X hold, …" for X turning out '
               f'TRUE and "Should it not, …" for X turning out FALSE.')
        edge = {"source": g["source"], "target": g["target"]}
        ungated = next((e for e in graph.get("edges") or []
                        if e["source"] == g["source"] and e["target"] == g["target"]),
                       None)
        normal = (C.factor_phrase(ungated["up"], ungated["down"], "the outcome")
                  if ungated is not None and ungated.get("up") is not None
                  else "acts on the outcome")

        def job(key=key, g=g, gt=gt, edge=edge, ctx=ctx, normal=normal):
            out = [_with_gate(check_factors(
                client, edge, glossary[key[1]], glossary[key[2]], gt["text"],
                g["up"], g["down"], label="gate_text_gate", context=ctx,
                setting=setting), key[0])]
            # the change the text describes must be the gate's effect, by a
            # mechanism the gate claim produces (r3's n4: a switch-off
            # mechanism for a REVERSED link)
            eff = check_gate_effect(client, glossary[key[0]], glossary[key[1]],
                                    glossary[key[2]], normal, gt["text"],
                                    g.get("effect"), setting=setting)
            if eff is not None:
                out.append({**eff, "gate": key[0], "source": key[1],
                            "target": key[2]})
            return [f for f in out if f]

        jobs[key] = ({"check": "gate_text_gate", "gate": key[0], "source": key[1],
                      "target": key[2]}, job)
    return run_jobs(jobs, workers, prime=prime)


GATE_EFFECT_SYSTEM = """\
You will be given one causal link from a fictional case file — a cause X
acting on an outcome Y — how the link works normally, a GATE claim, and
the case's account of the link WHILE THE GATE HOLDS ("While “<the gate
claim>” holds, should X hold, … Should it not, …"). THE CASE'S SETTING
follows these instructions. Assume this world works as the real one does,
except for what the setting says exists or works there.

Answer two questions.

1. CHANGE: compared with the link's normal working, which change does the
account describe while the gate holds?
  - "switched off": X no longer makes any difference to Y;
  - "weakened": X still pushes Y the same way, but less;
  - "strengthened": X pushes Y the same way, but more;
  - "reversed": X now pushes Y the OTHER way;
  - "no different": the link works exactly as it normally does.

2. MECHANISM: does the gate claim's condition, as the account describes
it, actually produce that change — and are both clauses consistent with
the gate claim itself (neither one contradicting what the gate says)? A
condition that only stops X mattering produces a switch-off, not a
reversal; a delay produces a weakening, not a cancellation.

Fill EVERY field of the structured output, in this order: change (one of
the five, as written above), mechanism_fits (true or false), note (one
line), then reasoning (brief)."""


#: the gate effects pf records, in the change question's words
CHANGE_OF = {"removed": "switched off", "weakened": "weakened",
              "strengthened": "strengthened", "reversed": "reversed"}


def _norm_change(text):
    """The change a verdict names (`GateEffectVerdict.change` is already one
    of the five labels; anything else reads as no answer)."""
    t = " ".join(str(text or "").lower().replace("_", " ").replace("-", " ").split())
    return t if t in (*CHANGE_OF.values(), "no different") else ""


def check_gate_effect(client, gate_prop, src_prop, tgt_prop, normal, text, effect,
                      setting=None):
    """Judge whether a gate text describes its gate's effect, through a
    mechanism the gate claim produces. A mismatch (or a mechanism that does
    not fit) is decided by `majority`; unconfirmed, advisory. Returns None
    on pass, else one failure (kind "effect_mismatch")."""
    from ..schemas import GateEffectVerdict
    want = CHANGE_OF.get(effect or "removed", "switched off")
    user = (f'X (the cause): "{src_prop}"\nY (the outcome): "{tgt_prop}"\n'
            f"Normally, the cause {normal}.\n"
            f'Gate: "{gate_prop}"\nAccount while the gate holds: "{text}"')

    def ask():
        v = client.structured(kind="qc_gate_effect", schema=GateEffectVerdict,
                              system=in_setting(GATE_EFFECT_SYSTEM, setting), user=user)
        got = _norm_change(v.change)
        bad = (got and got != want) or not v.mechanism_fits
        return bad, got, v.note

    confirmed, _u, vs = majority(lambda _i: ask(),
                                 lambda r: {"bad"} if r[0] else set())
    bad, got, note = vs[0]
    if not bad:
        return None
    what = (f"the text describes the link as {got}, but the gate leaves it "
            f"{want}" if got and got != want else
            f"the gate's condition does not produce a link {want}")
    base = {"check": "gate_text_gate", "kind": "effect_mismatch",
            "effect": effect, "described": got,
            "note": f"{what}" + (f" — {note}" if note else "")}
    if not confirmed:
        return advisory(base, base["note"])
    return {**base, "confirmed": True}


def _with_gate(fail, gate):
    if fail is not None:
        fail["gate"] = gate
    return fail


EVIDENCE_FACTOR_CHECK_SYSTEM = """\
You will be given a claim from a fictional case file (quoted), then its
REPORT on file: a FACT about it — what some record, test, witness, log, or
instrument reported; this report is true — followed by a sentence,
"Given this, …", saying how that fact bears on the claim. THE CASE'S
SETTING follows these instructions. Assume this world works as the real
one does, except for what the setting says exists or works there.

Estimate the ONE odds multiplier the report conveys: the factor the claim's
odds are multiplied by given this report. Above 1 means the report raises
the claim's odds, below 1 that it lowers them, 1 means it bears not at all.
Weigh the instrument's reliability and what else could produce such a
report. Commit to your best estimate. Fill EVERY field of the structured
output, in this order: factor (a positive number), then reasoning
(brief)."""


def check_evidence(client, node_id, claim_prop, text, factor, observed=True, setting=None):
    """Blind-grade one evidence text: the judge recovers the ONE odds factor
    the text conveys (`factor`: LR+ for a positive report, LR- for a
    negative one), and it must land within the factor bands' tolerance in
    the right direction, as the edge check's factors must. Decided by
    `majority` (a pass costs one call); the graded value is the median of
    the judgments that missed. Returns None on pass, else a failure dict
    (advisory when not confirmed). D-33."""
    from ..describe import quote
    from ..schemas import EvidenceFactorEstimate
    user = f"Claim: {quote(claim_prop)}\nReport on file: {text}"

    def _ask(_i=0):
        est = client.structured(kind="qc_evidence", schema=EvidenceFactorEstimate,
                                system=in_setting(EVIDENCE_FACTOR_CHECK_SYSTEM, setting),
                                user=user)
        return float(est.factor)

    def ok(f):
        return f > 0 and factor_verdict(f, factor) == (None, None)

    confirmed, _u, ests = majority(_ask,
                                   lambda f: set() if ok(f) else {"miss"})
    if ok(ests[0]):
        return None
    misses = sorted(e for e in ests if not ok(e) and e > 0) or [ests[0]]
    med = misses[len(misses) // 2]
    kind, note = factor_verdict(med, factor)
    g_dir, g_word = C.factor_to_phrase(factor)
    out = {"check": "evidence_gate", "node": node_id, "text": text,
           "kind": kind or "magnitude", "observed": observed,
           "gold_factor": kept(factor), "graded_factor": kept(med),
           "estimates": [kept(e) for e in ests],
           "note": (f"evidence text graded at {med:g}x ({len(misses)} of "
                    f"{len(ests)} judgments off); the report "
                    f"{'raises' if g_dir == 'up' else 'lowers'} the odds by "
                    f"a {g_word} factor" + (f" — {note}" if note else ""))}
    if not confirmed:
        return advisory(out, out["note"])
    return {**out, "confirmed": True}


_CREDENCE_CHECK_BODY = """\
You will be given a claim (quoted) describing a fictional world, and the
case's starting-credence text for it: how far the claim should be
believed before anything else in the case is revealed. THE CASE'S SETTING
follows these instructions. Assume this world works as the real one does,
except for what the setting says exists or works there; ignore narrative
conventions.

Estimate the ONE probability the text conveys: how likely the claim is
to be true, before any other evidence in the case is revealed. Read the
strength the text itself states — do not substitute your own view of
the claim. 0 means it cannot be true, 1 that it is beyond dispute.

You always have incomplete context; commit to your single best estimate."""

_CREDENCE_FIELDS = """

Fill EVERY field of the structured output, in this order: probability (a
number between 0 and 1), then reasoning (brief)."""

_CREDENCE_CASE_FIELDS = """

Fill EVERY field of the structured output, in this order: probability (a
number between 0 and 1), grounds, grounds_claim (empty unless grounds is
"claim"), grounds_words, then reasoning (brief)."""

CREDENCE_CHECK_SYSTEM = _CREDENCE_CHECK_BODY + _CREDENCE_FIELDS


#: a decoded credence passes within this distance of the exact number, even
#: across a band edge
CREDENCE_TOL = 0.10


CREDENCE_CASE_RULES = """

ONE MORE QUESTION (grounds). THE CASE, after these instructions, gives the
case's setting and every claim of the case file. A starting-credence
text must rest on how often claims of this kind hold in a world like
this one — the setting included. Does it instead rest on ANOTHER claim's
content (what one of the other listed claims states), or on a fact of
this case that neither the setting nor any claim states (an event, a
condition, a finding, an attitude or a person it introduces)? Answer
grounds: "general" when it rests on general knowledge and the setting
only, "claim" when it leans on another claim (that claim's id exactly as
listed in grounds_claim), "invented" when it introduces a fact of the
case nobody states; quote the text's words in grounds_words. Estimate
the probability from the text as written, as before."""


def credence_case_system(glossary, setting=None, marks=None):
    """The credence check's system prompt with the grounds question: the
    instructions, the closing, then THE CASE — its setting and every claim
    (`marks`: `geometry.claim_marks`) — the same for every claim of one
    pass (the cached prefix)."""
    lines = [_CREDENCE_CHECK_BODY + CREDENCE_CASE_RULES + _CREDENCE_CASE_FIELDS,
             "", "THE CASE", ""]
    lines += [f"THE CASE'S SETTING: {setting or '(none given)'}", ""]
    lines += ["The case's claims:"]
    lines += claim_list(glossary, marks)
    return "\n".join(lines)


def credence_user(claim_prop, blurb):
    from ..describe import quote
    return f'Claim: {quote(claim_prop)}\nStarting credence on file: "{blurb}"'


#: the edges of the "an even chance" band (calibration.CREDENCE_BINS): a
#: credence read on the other side of it is a "direction" miss
_EVEN_CHANCE = next((lo, hi) for lo, hi, word, *_ in C.CREDENCE_BINS
                    if word == "an even chance")


def credence_verdict(guess, gold):
    """(kind, note) for one decoded credence against gold, or (None, None):
    the gold's band, or within CREDENCE_TOL of it; reading the claim on the
    wrong side of an even chance is a "direction" miss."""
    if not 0.0 <= guess <= 1.0:
        return "magnitude", f"judge returned {guess:g}, not a probability"
    gb, jb = C.credence_to_phrase(gold), C.credence_to_phrase(guess)
    if gb == jb or abs(guess - gold) <= CREDENCE_TOL:
        return None, None
    lo, hi = _EVEN_CHANCE
    if (gold >= hi and guess < lo) or (gold <= lo and guess > hi):
        return "direction", (f"judge read the claim as {jb} ({guess:.2f}); its "
                             f"starting credence is {gb}")
    return "magnitude", f"judge read the claim as {jb} ({guess:.2f}), not {gb}"


def check_credence(client, node_id, claim_prop, blurb, credence,
                   case_claims=None, setting=None, marks=None):
    """Blind-judge one starting-credence blurb: does (claim + blurb, no
    numbers) convey the claim's starting credence? With `case_claims`
    ({id: proposition}) and `setting` the judge also says what the blurb
    rests on: leaning on another claim's content, or inventing a fact of
    the case, is a finding of its own (`leans_on` / `invented`), decided
    by `majority` apart from the credence miss. Returns None on pass, else
    a failure dict; an unconfirmed flag is advisory."""
    from ..schemas import CredenceEstimate
    user = credence_user(claim_prop, blurb)
    system = (credence_case_system(case_claims, setting, marks) if case_claims
              else in_setting(CREDENCE_CHECK_SYSTEM, setting))
    others = set(case_claims or ()) - {node_id}

    def ask():
        return client.structured(kind="qc_credence", schema=CredenceEstimate,
                                 system=system, user=user)

    def miss(est):
        return credence_verdict(float(est.probability), credence)[0] is not None

    def grounds(est):
        g = str(getattr(est, "grounds", "general") or "general").strip().lower()
        c = str(getattr(est, "grounds_claim", "") or "").strip()
        if g == "claim" and c in others:
            return ("claim", c)
        if g == "invented" and case_claims:
            return ("invented",)
        return None

    def flags(est):
        out = {"miss"} if miss(est) else set()
        if grounds(est):
            out.add(grounds(est))
        return out

    confirmed, _u, ests = majority(lambda _i: ask(), flags)
    if not flags(ests[0]):
        return None
    gs = [float(e.probability) for e in ests]
    first = gs[0]
    kind1, note1 = credence_verdict(first, credence)
    reads = ", ".join(f"{g:.2f}" for g in gs)
    base = {"check": "credence_gate", "node": node_id, "blurb": blurb,
            "kind": kind1 or "grounds", "gold_credence": round(credence, 4),
            "graded_credence": round(first, 4),
            "judgments": [round(g, 4) for g in gs]}
    if len(gs) > 1:
        base["confirm_credence"] = round(gs[1], 4)
    words = next((str(e.grounds_words).strip() for e in ests
                  if grounds(e) and str(e.grounds_words or "").strip()), "")
    leans = sorted(k[1] for k in confirmed if isinstance(k, tuple) and k[0] == "claim")
    if leans:
        base["leans_on"] = leans
    if ("invented",) in confirmed:
        base["invented"] = True
    if words and (leans or base.get("invented")):
        base["grounds_words"] = words
    tally = tally_note(ests, flags)
    if not confirmed:
        what = note1 or f"the blurb rests on {grounds(ests[0])}"
        return advisory(base, f"{base['kind']} flag ({what}; judgments read {reads}, {tally})")
    if "miss" not in confirmed:
        base["kind"] = "grounds"
        return {**base, "confirmed": True, "note":
                "the blurb rests on " + ("another claim's content ("
                                         + ", ".join(leans) + ")" if leans
                                         else "a fact of the case nobody states")
                + (f" ({words!r})" if words else "") + f"; CONFIRMED ({tally})"}
    base["credence_miss"] = True
    return {**base, "confirmed": True, "note":
            f"{note1}; CONFIRMED ({tally}; judgments read {reads})"}


def run_credence_check(client, graph, glossary, blurbs, workers, only=None,
                      prime=True, setting=None):
    """Gate every claim's starting-credence blurb (`blurbs`: {node id: the
    framed blurb}); the judge sees the claim and the blurb without its
    frame. Axioms carry no blurb. Returns (checked node ids, failures)."""
    from ..reasons import strip_blurb_frame
    cred = {n["id"]: n.get("credence") for n in graph["nodes"]}
    marks = claim_marks(graph, gates=False)
    jobs = {}
    for nid, filled in blurbs.items():
        if nid not in glossary or cred.get(nid) is None or not filled:
            continue
        if only is not None and nid not in only:
            continue
        text = strip_blurb_frame(filled, glossary[nid])
        jobs[nid] = ({"check": "credence_gate", "node": nid},
                     lambda nid=nid, text=text: check_credence(
                         client, nid, glossary[nid], text, cred[nid], case_claims=glossary,
                         setting=setting, marks=marks))
    return run_jobs(jobs, workers, prime=prime)


def kept(x):
    """A factor as the record keeps it: four decimals, or four significant
    digits when it is too small for that (a report's factor of 0.000007
    was recorded as 0.0, and the repair that read it divided by zero)."""
    x = float(x)
    return round(x, 4) if x == 0 or abs(x) >= 0.01 else float(f"{x:.4g}")


def run_evidence_check(client, graph, glossary, evidence_texts, workers,
                      only=None, prime=True, setting=None):
    ev = graph.get("evidence") or {}
    jobs = {}
    for nid, et in evidence_texts.items():
        if (nid not in ev or nid not in glossary or ev[nid].get("p_if") is None
                or ev[nid].get("factor") is None):
            continue
        if only is not None and nid not in only:
            continue
        jobs[nid] = ({"check": "evidence_gate", "node": nid},
                     lambda nid=nid, et=et: check_evidence(
                         client, nid, glossary[nid], et["text"], ev[nid]["factor"],
                         observed=ev[nid].get("observed"), setting=setting))
    return run_jobs(jobs, workers, prime=prime)
