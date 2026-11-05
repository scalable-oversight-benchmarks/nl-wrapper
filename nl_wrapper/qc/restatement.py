"""The restatement check: a linked cause and outcome (or a part and its
whole) must be two different facts, and the cause something that can bring
the outcome about; with the exception combinations (`_EXCEPTIONS`) and
the near-certain band that licenses entailment wording.

The check needs only the two propositions, no account, so it also
covers edges the edge check cannot see (unreasoned ones). D-16.
"""

from .. import calibration as C
from ..schemas import RestatementVerdict
from ..util import pmap as _pmap
from .judge import hint_line, majority, run_guarded, tally_note

RESTATEMENT_SYSTEM = """\
You will be given two claims from a fictional debate case file: a claim X
and an outcome claim Y that the case records X as a CAUSE of (arrows run
from cause to effect: X is a condition, act, or event acting on Y). Assume
the world operates under the same physical, causal, and statistical
regularities as the real world.

Answer FOUR questions. FIRST (restatement): is X a RESTATEMENT of Y
rather than a separate cause
— the same claim (or its direct negation) in different words, or a
verdict on Y's own question in disguise? The species to catch:
  - a PARAPHRASE or NEGATION of Y;
  - an ATTRIBUTED verdict — "the data/records/logs/inquiry show or indicate
    <essentially Y, or its negation>": the reporting frame does not make a
    verdict into a cause;
  - a PARTIAL verdict — X rules on the cause or agency Y asserts for some
    outcome ("<the outcome> was not the result of <the cause Y alleges>");
  - a PROBABILITY RULING — X states that some finding raised or reduced the
    likelihood of the very question Y poses.

Apply the FRAME-STRIP TEST: delete X's reporting frame — the "records
show / logs indicate / a panel found / sensors measured" wrapper and any
instrument or source attribution — and look at the claim that remains. If
that residual asserts, negates, or rules on the SAME state of affairs Y
asserts (the same event, the same cause, the same quantity Y turns on),
with nothing left a reader could learn beyond Y's truth value, X is a
restatement: the frame never rescues it.

The boundary: X is a genuine separate claim when its frame-stripped
content would still be informative to someone who already knew whether Y
is true ("the reservoir's sluice was left in the wreck-owner's hands that
month" says something about the world either way). Such a claim is NOT a
restatement, however strongly it acts on Y.

WORKED EXAMPLES — read Y (the outcome), X (the candidate cause), and the
call. These calibrate the boundary; judge your pair the same way.

1. Y: "The granary ledger was falsified by its keeper."
   X: "The keeper of the granary deliberately entered false figures in
   its ledger."
   -> restatement = true. No frame to strip; X asserts exactly Y's state
   of affairs in different words. A reader who knows Y learns nothing
   from X.

2. Y: "The bridge collapse was caused by flood scouring."
   X: "Flood scouring played no part in the failure of the bridge."
   -> restatement = true. X is Y's direct negation — the same question,
   answered the other way, is still the same question.

3. Y: "The shipment contained smuggled dye."
   X: "The customs inquiry concluded that the shipment held contraband
   dye."
   -> restatement = true. Strip the frame ("the inquiry concluded") and
   the residual IS Y. An attributed verdict is a verdict; the reporting
   wrapper does not turn it into a cause.

4. Y: "The orchard blight spread from imported saplings."
   X: "The blight's spread was not the result of any imported stock."
   -> restatement = true. X rules on the exact cause Y asserts — a
   partial verdict on Y's own question.

5. Y: "The comet fragment struck the northern plateau."
   X: "The survey's findings made a plateau impact site far more likely."
   -> restatement = true. A probability ruling on the very question Y
   poses: nothing remains after the strip except a stance on Y.

6. Y: "The mill fire was started deliberately."
   X: "The investigators determined that the fire was not accidental."
   -> restatement = true. Strip the frame and "not accidental" remains —
   for a fire, that exhausts the alternatives to Y: nothing is left that
   a reader could learn beyond Y's truth value. (Contrast: a claim about
   a specific condition — an over-insured building, a dismissed watchman
   — states its OWN fact and stays a separate cause.)

7. Y: "The vault was opened during the night shift."
   X: "The bank's night-shift roster posted a single guard to the whole
   vault corridor."
   -> restatement = false. The residual — one guard on the corridor — is
   a distinct condition of the world. Whether or not the vault was
   opened, a reader learns something (the corridor was thinly held).
   A strong enabling cause, separate claim.

8. Y: "The reservoir was drained to conceal the wreck."
   X: "The reservoir's outflow sluice was left under the wreck-owner's
   sole control for a full month."
   -> restatement = false. Strip nothing — a specific arrangement remains:
   who held the sluice. It acts heavily on Y but asserts its own fact,
   informative either way.

9. Y: "The archivist sold duplicate seals of the crown charter."
   X: "The archivist's gambling debts to the Harrow syndicate fell due in
   the spring."
   -> restatement = false. A motive-shaped condition, not Y restated: the
   debts are their own fact of the world. (Whether it is too entangled
   with a CO-PARENT claim is a different check, not this one.)

10. Y: "The mine flooding was an act of sabotage."
    X: "The pump-house log records that the drainage pumps were left
    unguarded for a full week."
    -> restatement = false. "The log records" is a frame, but the
    residual — pumps unguarded for a week — is a world condition a reader
    learns regardless of Y's truth.

11. Y: "The Ammar vineyard's vintage reached the autumn market."
    X: "The garrison requisitioned the Ammar vineyard's whole crop before
    the harvest."
    -> restatement = false. X all but rules Y out, yet its residual is a
    distinct act — a requisition — informative either way, and it holds Y
    off through a process in the world. A decisive inhibitor is still a
    separate cause, not a negation of Y in other words.

12. Y: "The courier diverted the tax consignment at the ford."
    X: "The courier had arranged a meeting with the Marrow smugglers at
    the ford for the day of the consignment."
    -> restatement = false. Shared actors, shared place, shared day —
    but the residual (a specific arrangement) is learnable beyond Y's
    truth value. Topical overlap alone never makes a restatement.

SECOND (brings_about): is Y something X can BRING ABOUT or hold off — an
outcome that comes about, or fails to, because X holds? The arrow needs
a process in the world running FROM X TO Y. Answer brings_about = false
when Y is:
  - a STANDING FACT that holds or fails whatever X does — a geometry, an
    orientation, a composition, an age, a property the world already had
    before X could act on it (X: "a thief cut the vault's alarm line";
    Y: "the vault's walls are of quarried granite");
  - something one would only REASON to from X, or reason back to X from,
    with no process by which X makes it so (X: "the archivist sold
    duplicate seals of the charter"; Y: "the archivist's gambling debts
    fell due in the spring" — a motive one might infer, which the sale
    cannot have produced);
  - an EVENT tied to a time (a term, a season, a date) that, read with X,
    could as well have come BEFORE X — nothing in either claim, nor the
    ordinary course of things, puts it after (X: "the regatta was
    sabotaged"; Y: "the club engaged a new boatman at the Lady Day term",
    the regatta undated) — an outcome comes after what brings it about;
  - unrelated to X altogether.
Answer brings_about = true whenever such a process exists, however weak:
a condition X promotes or inhibits, an act X prompts, and the records,
traces, measurements, and later events X would leave behind. This
question asks only which way the world runs, not how strongly, and is
separate from the first.

THIRD (exceptions): the message lists two COMBINATIONS of X and Y. For
each, say whether it can happen in a world like ours, with both claims
meaning exactly what they say:
  - "ordinary" — some everyday circumstance consistent with both claims
    brings it about; name one, concretely, in a line;
  - "far-fetched" — only an extraordinary coincidence, a contrivance, or a
    further fact the claims themselves rule out would bring it about;
  - "impossible" — the claims' own words exclude it (X, as stated,
    guarantees or forbids the other half of the combination).
Judge only whether the combination CAN happen — not how likely it is, and
not which way X pushes Y. An unusual but everyday exception is
"ordinary": a cause that usually works failing for a mundane reason, an
outcome that has other routes to coming about, a process that runs
against first intuition but is how such things work (a star that loses
energy and grows hotter). Name the circumstance either way; for
"far-fetched" or "impossible", the best you can find.

FOURTH (presupposition): does Y's wording TAKE FOR GRANTED something X
asserts — an event, act, object or arrangement that only X introduces,
written into Y as background ("the repairs carried out during the
refit" when X is that the refit was booked; "the minutes of the meeting"
when X is that the meeting was called)? Then Y could not be stated as
written if X were false, and Y's own truth would vouch for X. Answer
presupposes_cause = true, and quote Y's words that take it for granted in
presupposed. Sharing the case's setting — the same ship, place, people
or period — is not presupposition, and neither is Y coming about BECAUSE
of X: the question is only whether Y's wording assumes X happened.

Fill EVERY field of the structured output: reasoning (brief), restatement
(true or false), brings_about (true or false), combination_a and
combination_b ("ordinary", "far-fetched" or "impossible"),
circumstance_a and circumstance_b (one line each), presupposes_cause
(true or false), presupposed (Y's words, quoted, empty when false), and
note (one line naming the shared state of affairs when restatement is
true, or why X cannot bring Y about when brings_about is false; empty
otherwise)."""


CONSTITUTIVE_PAIR_SYSTEM = """\
You will be given two claims from a fictional case joined by a
CONSTITUTIVE link: X is one of the parts of the definitional claim Y — Y
is a DIFFERENT fact tied to its parts by a fixed rule (under AND, Y
cannot hold unless every part does; under OR, any one part on its own
guarantees Y), so X is a condition of Y rather than a cause of it.
That licenses closeness: X may share Y's actors, place, and event, and may
even make Y obvious. You are checking ONE narrower defect: X being Y
REWORDED — the same fact at the same level of description, dressed in
synonyms (a "standing waiver suspending the coverage floor" as a part of
a "suspension letter releasing from the coverage test").

The test: name what X asserts that Y does not. A sound part is a STEP
DOWN in concreteness — one specific condition, act, arrangement, or
decision that Y is conditioned on (for "the
Brenner lease is in force": the land office's registration of the lease;
the estate trustee's countersignature on it). If the
only difference between X and Y is wording — every substantive element of
X is an element of Y under a synonym — answer restatement = true.

Answer restatement = false whenever X names a concrete carrier that Y
does not (an act, decision, arrangement, or condition), even though Y
is settled in part by it: a part should read as a step, and a step is not
a paraphrase.

You are told the definition's RULE. Under OR, Y often names a CLOSED set
of kinds or members ("the mill paid, outside its budget, under one of
three heads: repairs, wages or legal fees") and X is ONE member of it,
stated on its own ("the mill paid for repairs outside its budget"). That
is NOT a rewording, even where X repeats Y's words for its member: Y
asserts that SOME member of the set holds, X asserts WHICH. Under OR,
answer restatement = true only when X says no less than Y — X would hold
whenever Y holds, so Y has no other way to be true.

Fill EVERY field of the structured output: reasoning (brief), restatement
(true or false), and note (one line naming the shared same-level fact when
true; empty otherwise)."""


def _gold_direction(edge):
    """The link's direction from its factors: "likelier" (promotes),
    "less likely" (inhibits), or None (no factors, or no bearing)."""
    up, down = edge.get("up"), edge.get("down")
    if up is None or down is None or up == down:
        return None
    return "likelier" if up > down else "less likely"


#: the two COMBINATIONS whose possibility keeps a link from being certain:
#: (half of the link, wording) for a link that makes its outcome likelier
#: and for one that makes it less likely
_EXCEPTIONS = {
    "likelier": (("true", "X holds, and Y does not."),
                 ("false", "X does not hold, and Y does.")),
    "less likely": (("true", "X holds, and so does Y."),
                    ("false", "Neither X nor Y holds.")),
}

#: what each exception combination asks for, as a repair says it ("an
#: ordinary circumstance must exist in which …"), by its sentence
EXCEPTION_GAPS = {
    sentence: {("likelier", "true"): "the cause holds and the outcome still fails",
               ("likelier", "false"): "the cause fails and the outcome still comes about",
               ("less likely", "true"): "the cause holds and the outcome still comes about",
               ("less likely", "false"): "the cause fails and the outcome still fails",
               }[(direction, truth)]
    for direction, pairs in _EXCEPTIONS.items() for truth, sentence in pairs}


#: the band (calibration.FACTOR_BINS index) from which near-certain wording
#: is licensed — 5, "dramatic" (×7.94), and above: at such a factor the
#: numbers themselves approach certainty. An entailed half of a link
#: (`entailed_halves`) is a finding unless the link's own factor for that
#: half is at least this band; a report whose factor lies at least this band
#: AGAINST its claim may read as all but ruling the claim out
#: (`strong_against`: the observation check's denial flag does not apply).
NEAR_CERTAIN_BAND = 5


ENTAILMENT_OK_BAND = DENIAL_OK_BAND = NEAR_CERTAIN_BAND   # the old names


def entailed_halves(edge, verdict):
    """[{"half", "combination", "verdict", "circumstance"}] for each half of
    a causal link that the two claims leave no ordinary room to fail — the
    judge found its exception combination far-fetched or impossible — while
    the link's factor for that half is below NEAR_CERTAIN_BAND. Empty for
    a link with no direction."""
    gold = _gold_direction(edge)
    if gold is None:
        return []
    out = []
    for (half, combo), slot in zip(_EXCEPTIONS[gold], ("a", "b")):
        said = " ".join(str(getattr(verdict, f"combination_{slot}", "") or "")
                        .lower().replace("_", "-").split())
        if not (said.startswith("far") or said.startswith("impossib")):
            continue
        band = C.factor_band(edge["up"] if half == "true" else edge["down"])
        if band is not None and band >= NEAR_CERTAIN_BAND:
            continue
        out.append({"half": half, "combination": combo,
                    "verdict": "impossible" if said.startswith("impossib")
                    else "far-fetched",
                    "circumstance": str(getattr(verdict, f"circumstance_{slot}",
                                                "") or "")})
    return out


def check_restatement(client, edge, src_prop, tgt_prop, hint=None):
    """Blind-judge one edge's PROPOSITIONS for restatement, for causal
    direction, and for near-entailment. Returns None on pass, else a
    failure dict: kind="restatement" (same routing key the edge check uses:
    a proposition is the problem); kind="not_produced" when the target is
    not something the source can bring about (a standing fact, a sign of
    it, or independent of it); kind="entailed" when the two claims leave a
    half of the link no ordinary exception (`entailed_halves`): the cause
    holding without its effect (or the effect coming about without the
    cause, for the false half) is far-fetched or impossible, while the
    link is a probabilistic one. The judge is never asked which way X
    pushes Y — only whether the exception can happen, which context can
    explain but cannot remove. Restatement takes precedence, then
    not_produced. kind="presupposes" when the outcome's wording takes for
    granted something the cause asserts; decided on its own, it rides on
    an entailment finding as `presupposed`, and stands alone otherwise.
    Every finding is decided by `majority` before it rewrites a
    proposition — unconfirmed, it is advisory (no repair)."""
    gold = _gold_direction(edge)
    combos = _EXCEPTIONS[gold or "likelier"]
    user = (f'X: "{src_prop}"\nY: "{tgt_prop}"\n\n'
            f"COMBINATION A: {combos[0][1]}\nCOMBINATION B: {combos[1][1]}"
            + (f"\n\n{hint_line(hint)}" if hint else ""))

    def ask():
        return client.structured(kind="qc_restatement", schema=RestatementVerdict,
                                 system=RESTATEMENT_SYSTEM, user=user)

    def findings(v):
        if v.restatement:
            return {("restatement",)}
        if not v.brings_about:
            return {("not_produced",)}
        out = {("entailed", h["half"]) for h in entailed_halves(edge, v)}
        if getattr(v, "presupposes_cause", False):
            out.add(("presupposes",))
        return out

    confirmed, _u, vs = majority(lambda _i: ask(), findings)
    v = vs[0]
    first = findings(v)
    if not first:
        return None
    base = {"check": "restatement_gate", "source": edge["source"],
            "target": edge["target"], "source_text": src_prop,
            "target_text": tgt_prop}

    def decided(out, key):
        tally = tally_note(vs, lambda x: key in findings(x))
        if key in confirmed:
            return {**out, "confirmed": True, "tally": tally}
        return {**out, "advisory": True, "tally": tally,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}

    if ("restatement",) in first:
        return decided({**base, "kind": "restatement",
                        "note": v.note or "source is the target (or its "
                                          "negation/verdict) in different words"},
                       ("restatement",))
    if ("not_produced",) in first:
        return decided({**base, "kind": "not_produced",
                        "note": v.note or ("the outcome is not something the "
                                           "cause can bring about — a standing "
                                           "fact, a sign of it, or independent "
                                           "of it")}, ("not_produced",))
    presup = None
    if ("presupposes",) in first:
        said = next((str(x.presupposed).strip() for x in vs
                     if getattr(x, "presupposes_cause", False)
                     and str(x.presupposed or "").strip()), "")
        presup = decided({**base, "kind": "presupposes", "presupposed": said,
                          "note": "the outcome's wording takes for granted "
                                  "what the cause asserts"
                                  + (f" ({said!r})" if said else "")},
                         ("presupposes",))
    halves = entailed_halves(edge, v)
    if not halves:
        return presup
    note = "; ".join(
        f'no ordinary circumstance in which {h["combination"][:-1]} '
        f'(judged {h["verdict"]}{": " + h["circumstance"] if h["circumstance"] else ""})'
        for h in halves)
    keep = [h for h in halves if ("entailed", h["half"]) in confirmed]
    if not keep:
        if presup is not None and presup.get("confirmed"):
            return presup
        return {**base, "kind": "entailed", "advisory": True, "halves": halves,
                "note": f"entailment flag NOT confirmed ({note}) — advisory only"}
    out = {**base, "kind": "entailed", "confirmed": True, "halves": keep,
           "note": note}
    if presup is not None and presup.get("confirmed"):
        out["presupposed"] = presup["presupposed"]
    return out


#: the definition's rule, as the constitutive-pair judge is told it
_PAIR_RULE = {
    "and": "AND (Y holds only when every one of its parts does)",
    "or": "OR (Y holds when any one of its parts does)",
}


def check_constitutive_pair(client, edge, src_prop, tgt_prop, op="and"):
    """Blind-judge one (part, whole) pair of a constitutive group for
    same-level paraphrase (the definition
    licenses closeness, not rewording). Told the operator: under OR, one
    member of a closed set the whole names is no rewording (D-36). Returns None on
    pass, else a failure dict with kind="rewording" (same routing as
    restatement)."""
    user = (f"Rule: {_PAIR_RULE.get(op, _PAIR_RULE['and'])}\n"
            f'X: "{src_prop}"\nY: "{tgt_prop}"')
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_restatement",
                                     schema=RestatementVerdict,
                                     system=CONSTITUTIVE_PAIR_SYSTEM, user=user),
        lambda v: {"rewording"} if v.restatement else set())
    v = vs[0]
    if not v.restatement:
        return None
    out = {"check": "restatement_gate", "kind": "rewording",
           "source": edge["source"], "target": edge["target"],
           "source_text": src_prop, "target_text": tgt_prop,
           "note": v.note or "the part rewords the whole at "
                             "the same level of description — a part "
                             "should read as one concrete step, not a "
                             "paraphrase"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}
    return {**out, "confirmed": True}


def run_restatement_check(client, graph, glossary, workers, only=None,
                         prime=True, hints=None):
    """Judge every edge's proposition pair (reason text not needed, so
    unreasoned edges are covered too): causal edges for restatement,
    CONSTITUTIVE edges for same-level paraphrase (`check_constitutive_pair`).
    `only` restricts to the given (source, target) keys. Returns (checked
    keys, failures)."""
    jobs = {}
    pairs = [((e["source"], e["target"]), e, False) for e in graph["edges"]]
    # a 1.x constitutive group (operator-bearing conjunction): each
    # part <-> whole pair is judged under the strict-pair rubric — the
    # definition licenses closeness, not rewording
    for g in graph.get("conjunctions") or []:
        if g.get("operator"):
            pairs += [((s, g["target"]), {"source": s, "target": g["target"],
                                          "operator": g["operator"]},
                       True) for s in g["sources"]]
    for key, e, strict in pairs:
        if only is not None and key not in only:
            continue
        if e["source"] not in glossary or e["target"] not in glossary:
            continue
        fn = check_constitutive_pair if strict else check_restatement
        extra = ({"op": e["operator"]} if strict else
                 {"hint": hints[frozenset(key)]}
                 if (hints or {}).get(frozenset(key)) else {})
        jobs[key] = (lambda e=e, fn=fn, extra=extra: run_guarded(
            {"check": "restatement_gate", "source": e["source"],
             "target": e["target"]},
            lambda: fn(client, e, glossary[e["source"]],
                       glossary[e["target"]], **extra)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]
