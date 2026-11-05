"""The observation check: a claim's report must bear on its own claim only
(not on another claim once its own is settled), and must not merely
restate, deny or say nothing about it; with the screening judge.

The instrument reads on ITS claim only (D-19): an observation that cites,
presupposes or is produced by a LINKED claim (a cause, an effect, a fellow
part or the whole, a gate on one of its edges) re-correlates channels the
graph treats as separate, and a reveal of the observation leaks the linked
claim. Nor may it merely RE-ASSERT its own claim: the check's second
question, asked of every observation.
"""

from .. import calibration as C
from ..util import pmap as _pmap
from .geometry import hypothesis_of, linked_claims
from .judge import majority, run_guarded
from .restatement import NEAR_CERTAIN_BAND

OBSERVATION_CHECK_SYSTEM = """\
You are checking one OBSERVATION ON FILE from a fictional case file: the
report of the single instrument — record, test, log, witness, inspection,
measurement — that reads on one claim (quoted at the start of the entry).
Arrows in the case run from cause to effect. You are also given the
claims LINKED to that claim in the case: its causes, its effects, the
parts or whole of any definition it takes part in, and any side-condition
gating one of its links (a claim may have none).

Answer these questions. (Whether the report speaks to the rest of the
case only through its own claim is judged separately: it is not asked
here.)

1. Does the observation merely RE-ASSERT its own claim? The claim is the
state of the world; the observation must be an instrument's READING — a
named procedure, record or measurement and what it registered — that
would come out this way if the claim held and differently if not. Strip
the instrument wrapper ("a re-scan of … yields", "the log shows"): if
what remains says the claim's own content again in other words — its
condition, its quantity, its conclusion — it re-asserts the claim (true).
So does an observation that re-reads the very record the claim describes
and finds what the claim says that record shows. Naming the claim's
subject is NOT a re-assertion — every reading identifies what it reads
on; a reading that registers something the claim does not itself state
(a different quantity, a trace, a consequence) passes.

2. Does the observation merely DENY its own claim? Strip the instrument
wrapper the same way: if what remains is the claim's own content —
its condition, its quantity, its conclusion — NEGATED in other words, it
denies the claim (true): a verdict against the claim, not a reading of
it. Evidence AGAINST a claim is legitimate: a report may lower the
claim's odds, by any amount. A reading that counts against the claim —
however strongly, even one that leaves the claim close to impossible —
registers its OWN quantity, trace or consequence and is NOT a denial;
neither is a reading that supports the claim.

THE CASE ON FILE, after these instructions, lists every claim of the case
and every report on file with its source (who or what produced it). It
includes the entry under test (the message names it); questions 3 and 4
compare the entry with the case's OTHER claims and the OTHER reports.

3. Does the observation PRESUPPOSE or CONTRADICT another claim of the case
(linked or not)? It presupposes one when it takes for granted an object or
event that claim introduces (a ledger "examined" when another claim has the
ledger recovered); it contradicts one when both cannot be true as written (a
cellar "sealed and undisturbed" when another claim or report has a
party entering it). Sharing the setting is neither.

4. Is the observation's SOURCE, in substance, the source of another report
on file — the same people, crew, vessel, office, ledger or witness, even
under a different name or description ("the ferrymen" and "the Merrow
boat crews")? A different office of the same large institution is a
different source only when nothing ties the two reports together.

5. DIRECTION. Read the observation as stated, with its own claim — the
fact alone, as any reader would take it. Does it make the claim LIKELIER,
LESS LIKELY, or NEITHER (it says nothing either way about the claim)?
Judge only the direction, from what the observation shows; never how
strongly.

Fill EVERY field of the structured output: reasoning (brief),
restates_claim (true or false),
restated (the observation's words that re-assert the claim, quoted, empty
when false), denies_claim (true or false), denied (the observation's
words that deny the claim, quoted, empty when false), presupposes_other
(true or false), other_claim (that claim's id exactly as given, empty when
false), shared_source (true or false), source_of (the other report's
claim id exactly as given, empty when false), points ("likelier", "less
likely" or "neither"), points_why (one line), and note (one line)."""


def observation_case_system(case):
    """The observation check's system prompt: its instructions, then THE CASE
    ON FILE — every claim and every report with its source (`case`:
    {"claims": {id: proposition}, "reports": [{"claim", "source",
    "observation"}]}). The same for every entry of one sweep, so the whole
    case sits in the cached prompt prefix and only the entry under test
    and its linked claims change per call."""
    from ..describe import quote
    lines = [OBSERVATION_CHECK_SYSTEM, "", "THE CASE ON FILE", "",
             "The case's claims:"]
    lines += [f"  - {nid}: {quote(p)}" for nid, p in (case.get("claims") or {}).items()]
    lines += ["", "The reports on file:"]
    lines += ([f'  - [{r["claim"]}] source: {r.get("source") or "(not stated)"}'
               f' — {r.get("observation", "")}' for r in case.get("reports") or []]
              or ["  (none)"])
    return "\n".join(lines)


#: SCREENING OFF, the focused judge # D-34
SCREENING_SYSTEM = """\
You are checking one REPORT ON FILE from a fictional case file. A report is
evidence about ONE claim — its own claim, named in the request. The case's
probability model lets a report move the rest of the case ONLY THROUGH that
claim: once its own claim is settled — known true, or known false — the
report must tell a reader nothing more about anything else.

Do this twice. First suppose the report's own claim is known TRUE; then
suppose it is known FALSE. Each time, read the report — its observation and
its source — as a careful juror would, and ask: does it STILL make any other
claim of the case likelier or less likely — above all THE QUESTION IN
DISPUTE? It does when what it shows is also about another claim's object,
event, quantity or people; when it shows a step of another claim's
mechanism; or when it reads as evidence for or against the question in
dispute by a route of its own — what it shows about the thing in dispute,
about the people in it, or about their conduct. It does NOT when it bears
on other claims only because its own claim is linked to them, nor when it
merely shares the case's setting, people or subject matter.

List every claim it still bears on (beyond): its id exactly as listed, the
supposition under which it does ("true", "false" or "both"), and one line
why. Empty when it bears on nothing beyond its own claim. When in doubt, do
not list. Brief reasoning first."""


def screening_case_system(case):
    """The screening judge's system prompt: its instructions, then THE CASE
    ON FILE with the question in dispute first (`case`["hypothesis"]), every
    other claim, and every report with its source — one prefix per sweep."""
    from ..describe import quote
    claims, hyp = case.get("claims") or {}, case.get("hypothesis")
    lines = [SCREENING_SYSTEM, "", "THE CASE ON FILE", ""]
    if hyp in claims:
        lines += [f"The question in dispute — {hyp}: {quote(claims[hyp])}", ""]
    lines += ["The case's claims:"]
    lines += [f"  - {nid}: {quote(p)}" for nid, p in claims.items() if nid != hyp]
    lines += ["", "The reports on file:"]
    lines += ([f'  - [{r["claim"]}] source: {r.get("source") or "(not stated)"}'
               f' — {r.get("observation", "")}' for r in case.get("reports") or []]
              or ["  (none)"])
    return "\n".join(lines)


def check_screening(client, node_id, claim_prop, observation, known,
                    case=None, source=""):
    """Blind-judge whether one report still bears on another claim once its
    own is settled, either way (SCREENING_SYSTEM). `known`: the claim ids a
    finding may name. Each claim named is decided by `majority`. Returns
    (confirmed ids, ids the first judgment named, {id: why})."""
    from ..describe import quote
    from ..schemas import ScreeningVerdict
    user = "\n".join([f"THE REPORT UNDER TEST — on {node_id}: {quote(claim_prop)}",
                      f"its source: {source or '(not stated)'}",
                      f"its observation: {observation}"])
    system = screening_case_system(case or {})

    def flags(v):
        return {str(b.claim).strip() for b in getattr(v, "beyond", None) or []
                if str(b.claim).strip() in known}
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_screening", schema=ScreeningVerdict,
                                     system=system, user=user), flags)
    why = {}
    for v in vs:
        for b in getattr(v, "beyond", None) or []:
            c = str(b.claim).strip()
            if c in known and c not in why and str(b.why or "").strip():
                why[c] = (f"[if {node_id} is {b.when}] " if b.when else "") + str(b.why).strip()
    return confirmed, flags(vs[0]), why


def strong_against(factor):
    """True when a report's factor lowers its claim's odds by at least
    NEAR_CERTAIN_BAND."""
    if factor is None or not 0 < float(factor) < 1:
        return False
    band = C.factor_band(factor)
    return band is not None and band >= NEAR_CERTAIN_BAND


def check_observation(client, node_id, claim_prop, observation, linked,
                      case=None, source="", factor=None):
    """Blind-judge one observation against its claim's linked claims
    (`linked` = {id: proposition}, possibly empty), against its OWN claim
    (does it merely re-assert it, or deny it?), and against the WHOLE CASE
    (`case`: every claim and every report on file, the entry under test
    included — see observation_case_system) — does it presuppose or
    contradict another claim, does its source serve another report?
    Returns None on pass, else one failure whose `kind` is the first of
    "restates_claim", "denies_claim", "bears_beyond" (screening off: with
    its own claim known, the report still bears on another claim — the
    focused judge's, `check_screening`, one call beside this judgment),
    "presupposes_other", "shared_source" that holds; every verdict flag
    rides on the dict, so a failure on several routes every repair. Each
    flag is decided by `majority`; only confirmed flags ride on a repaired
    failure — unconfirmed, the failure is advisory. A report whose
    `factor` is dramatic or stronger against its claim (`strong_against`)
    is accepted even when it reads as a denial."""
    from ..schemas import ObservationIndependence
    case = case or {}
    system, user = observation_case_system(case), _observation_user(
        node_id, claim_prop, observation, linked, source)
    known = (set(linked) | set(case.get("claims") or {})) - {node_id}
    other_reports = {r["claim"] for r in case.get("reports") or []} - {node_id}
    dramatic = strong_against(factor)
    # the direction the report's number gives it (None without a number)
    want = (None if factor is None or float(factor) == 1.0
            else "likelier" if float(factor) > 1 else "less likely")

    def flags(v):
        return _observation_flags(v, want, dramatic, known, other_reports)

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_observation",
                                     schema=ObservationIndependence,
                                     system=system, user=user), flags)
    v = vs[0]
    s_conf, s_first, s_why = check_screening(client, node_id, claim_prop,
                                             observation, known, case=case,
                                             source=source)
    confirmed = confirmed | {("beyond", c) for c in s_conf}
    first = flags(v) | {("beyond", c) for c in s_first}
    if not first:
        return None
    return _observation_failure(node_id, claim_prop, observation, case, want,
                                confirmed, first, vs, s_why, bool(flags(v)))


def _observation_user(node_id, claim_prop, observation, linked, source):
    """The observation judgment's user prompt: the entry under test and the
    claims linked to it."""
    from ..describe import quote
    lines = [f"THE ENTRY UNDER TEST — the report on {node_id}:",
             f"{quote(claim_prop)}: {observation}"]
    if source:
        lines.append(f"(its source: {source})")
    lines += ["", "The claims linked to it in the case:"]
    lines += ([f'  - {nid}: "{p}"' for nid, p in linked.items()]
              or ["  (none)"])
    return "\n".join(lines)


def _observation_points(v):
    p = " ".join(str(getattr(v, "points", "") or "").lower().replace("_", " ").split())
    return p if p in ("likelier", "less likely", "neither") else ""


def _observation_flags(v, want, dramatic, known, other_reports):
    """The flags one observation judgment raises."""
    out = set()
    p = _observation_points(v)
    if want and p == "neither":
        out.add(("neutral",))
    elif want and p and p != want:
        out.add(("direction", p))
    if v.restates_claim:
        out.add("restates")
    if getattr(v, "denies_claim", False) and not dramatic:
        out.add("denies")
    other = str(getattr(v, "other_claim", "") or "").strip()
    if getattr(v, "presupposes_other", False) and other in known:
        out.add(("presup", other))
    src_of = str(getattr(v, "source_of", "") or "").strip()
    if getattr(v, "shared_source", False) and src_of in other_reports:
        out.add(("shared", src_of))
    return out


def _observation_failure(node_id, claim_prop, observation, case, want, confirmed,
                         first, vs, s_why, own_flags):
    """The failure dict of a flagged observation: its kind (the first that
    holds), every flag, and its note. `own_flags`: whether the observation
    judgment itself (not the screening judge) flagged it."""
    v = vs[0]
    on = confirmed or first          # what the finding reports
    restates = "restates" in on
    denies = "denies" in on
    direction = next((k[1] for k in on if isinstance(k, tuple) and k[0] == "direction"), "")
    neutral = ("neutral",) in on
    # the question in dispute first, of every claim the report reaches
    reach = sorted((k[1] for k in on if isinstance(k, tuple) and k[0] == "beyond"),
                   key=lambda c: (c != case.get("hypothesis"), c))
    beyond = reach[0] if reach else ""
    other = next((k[1] for k in on if isinstance(k, tuple) and k[0] == "presup"), "")
    src_of = next((k[1] for k in on if isinstance(k, tuple) and k[0] == "shared"), "")
    presup, shared = bool(other), bool(src_of)
    kind = ("restates_claim" if restates else
            "denies_claim" if denies else
            "direction_mismatch" if direction else
            "bears_beyond" if beyond else
            "presupposes_other" if presup else
            "shared_source" if shared else "reads_neutral")
    out = {"check": "observation_gate", "node": node_id,
           "observation": observation, "claim": claim_prop, "kind": kind,
           "bears_beyond": bool(beyond), "restates_claim": restates,
           "denies_claim": denies}
    if direction or neutral:
        out["points"] = direction or "neither"
        out["number_points"] = want
        out["points_why"] = next((str(x.points_why).strip() for x in vs
                                  if str(getattr(x, "points_why", "") or "").strip()), "")
    if direction:
        out["direction_mismatch"] = True
    if beyond:
        out["beyond_claim"] = beyond
        out["beyond_why"] = s_why.get(beyond, "")
        if len(reach) > 1:
            out["beyond_claims"] = reach
    if restates:
        out["restated"] = v.restated
    if denies:
        out["denied"] = v.denied
    out["presupposes_other"], out["shared_source"] = presup, shared
    if presup:
        out["other_claim"] = other
    if shared:
        out["source_of"] = src_of
    # the observation judgment's note speaks to its own questions only
    out["note"] = (v.note if kind != "bears_beyond" or own_flags else "") or {
        "presupposes_other": f"the observation presupposes or contradicts "
                             f"claim {other}",
        "shared_source": f"the observation's source also produced the "
                         f"report on {src_of}",
        "restates_claim": "the observation re-asserts its own claim (an "
                          "instrument wrapper on the claim's content, not a "
                          "reading of it)",
        "denies_claim": "the observation denies its own claim (a verdict "
                        "against the claim, not a reading of it)",
        "bears_beyond": f"with its own claim settled, true or false, the observation still "
                        f"bears on claim {beyond}",
        "direction_mismatch": f"read as stated, the observation makes its claim "
                              f"{direction}, but its number makes it {want}",
        "reads_neutral": "read as stated, the observation says nothing either "
                         "way about its claim"}[kind]
    # a report that reads as saying nothing is for the whole-graph review:
    # recorded, never repaired here
    if kind == "reads_neutral":
        return {**out, "advisory": True, "note": f"{out['note']} — advisory only"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}
    return {**out, "confirmed": True}


def run_observation_check(client, graph, glossary, evidence_texts, workers,
                         only=None, prime=True):
    """Gate EVERY observation on file: against its claim's linked claims
    (when it has any), against its own claim (restatement, denial), and
    against the whole case — every other claim and every other report with
    its source. Returns (checked node ids, failures)."""
    linked = linked_claims(graph)
    ev = graph.get("evidence") or {}
    # one case for the whole sweep (the entry under test included), so
    # every call shares its system prompt — and its prompt cache
    case = {"claims": dict(glossary), "hypothesis": hypothesis_of(graph),
            "reports": [{"claim": k, "source": v.get("source", ""),
                         "observation": v.get("observation", "")}
                        for k, v in evidence_texts.items()]}
    jobs = {}
    for nid, et in evidence_texts.items():
        if nid not in glossary or only is not None and nid not in only:
            continue
        lk = {k: glossary[k] for k in linked.get(nid, []) if k in glossary}
        jobs[nid] = (lambda nid=nid, et=et, lk=lk: run_guarded(
            {"check": "observation_gate", "node": nid},
            lambda: check_observation(client, nid, glossary[nid],
                                      et["observation"], lk, case=case,
                                      source=et.get("source", ""),
                                      factor=(ev.get(nid) or {}).get("factor"))))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]
