"""Decoration QC — deterministic validators + blind LLM gates.

Primitives only: stage 2 (`decoration`) runs the checks and their repair
rounds; everything here either checks text
deterministically or asks one blind judge question per item, with all gold
numbers hidden from the judge. Every check returns None on pass or a
JSON-serializable failure dict; batch runners fan out over a thread pool and
return the failure list (plus counts).

Gates are the deliberate seam for the deferred generate -> blind-guess ->
revise iteration: each is exactly the loop's inner measurement.
"""
import re
import textwrap

from .. import calibration as C
from .. import gating
from ..util import pmap as _pmap
from .claim_screens import (  # noqa: F401  (the package's API)
    _ANAPHOR_RE,
    _CLAIM_INFERENCE_RE,
    _PERIOD_WORDS,
    _PREPS,
    _PRONOUN_NEXT,
    _THAT_TIME_RE,
    _VAGUE_MODIFIERS,
    _VERDICT_RE,
    _dangling_phrases,
    claim_inference,
    dangling_observations,
    dangling_refs,
    negation_pairs,
    prop_variety,
    verdict_shaped,
)
from .entity import (  # noqa: F401  (the package's API)
    _TAG_RE,
    ENTITY_REGISTER_SYSTEM,
    _tag_node,
    build_entity_register,
    conflict_pairs,
    conflict_tags,
    entity_cluster_hints,
    entity_name_warnings,
    entity_shared_sources,
    own_report_counter,
)
from .factors import (  # noqa: F401  (the package's API)
    _EVEN_CHANCE,
    _SEVERITY,
    CHANGE_OF,
    CREDENCE_CASE_RULES,
    CREDENCE_GATE_SYSTEM,
    CREDENCE_TOL,
    EDGE_RELIANCE_RULES,
    EVIDENCE_FACTOR_GATE_SYSTEM,
    FACTOR_BIN_TOL,
    FACTOR_GATE_SYSTEM,
    GATE_EFFECT_SYSTEM,
    _credence_verdict,
    _factor_verdict,
    _norm_change,
    _with_gate,
    check_credence,
    check_evidence,
    check_factors,
    check_gate_effect,
    credence_case_system,
    credence_user,
    credence_verdict,
    edge_case_system,
    factor_verdict,
    run_credence_gate,
    run_edge_gate,
    run_evidence_gate,
    run_gate_text_gate,
)
from .geometry import (  # noqa: F401  (the package's API)
    CAUSE_ORDER_GAP,
    PairGeometry,
    _descendants,
    cause_order_pairs,
    claim_links,
    coparent_sets,
    evidence_geometry,
    gate_families,
    gate_head_pairs,
    gated_outcomes,
    hypothesis_of,
    isolation_ancestors,
    isolation_contexts,
    licensed_coparent_pairs,
    link_consistency_targets,
    link_strength_band,
    linked_claims,
    multi_parent_targets,
    pair_geometry,
    part_geometry,
)
from .independence import (  # noqa: F401  (the package's API)
    _COUPLING_FRAMES,
    _COUPLING_MEET_SHARED,
    _COUPLING_MEET_UNRELATED,
    _COUPLING_TEST_SHARED,
    _COUPLING_TEST_UNRELATED,
    _SIDE_TAG,
    COPARENT_GATE_SYSTEM,
    COUPLING_GATE_SYSTEM,
    GATE_FAMILY_SYSTEM,
    STRAND_SCREEN_SYSTEM,
    _agreed_ids,
    _confirm_screen_flag,
    check_coparents,
    check_coupling,
    check_gate_family,
    check_strand_pair,
    coupling_system,
    gate_family_system,
    merge_chain_flags,
    run_cluster_gate,
    run_coparent_gate,
    run_gate_family_gate,
)
from .judge import (  # noqa: F401  (the package's API)
    _guard,
    _tally,
    hint_line,
    majority,
    run_guarded,
    tally_note,
)
from .lexical import (  # noqa: F401  (the package's API)
    _NEGATORS,
    _PN_LINKS,
    _PN_STOP,
    OVERLAP_STOP,
    PV_CALENDAR,
    VARIETY_STOP,
    WORD_RE,
    content_tokens,
    content_words,
    named_words,
    norm_token,
    pn_phrases,
    stem,
    word_tokens,
    wordlist,
)
from .restatement import (  # noqa: F401  (the package's API)
    _EXCEPTIONS,
    _PAIR_RULE,
    CONSTITUTIVE_PAIR_SYSTEM,
    DENIAL_OK_BAND,
    ENTAILMENT_OK_BAND,
    NEAR_CERTAIN_BAND,
    RESTATEMENT_SYSTEM,
    _gold_direction,
    check_constitutive_pair,
    check_restatement,
    entailed_halves,
    run_restatement_gate,
)
from .text_screens import (  # noqa: F401  (the package's API)
    _CONSTITUENT_IDENTITY_RE,
    _CONSTITUENT_LEAK_RE,
    _ECHO_STOP,
    _EDGE_ORDINARY_BEFORE,
    _INFERENCE_RE,
    _MODEL_VOCAB_RE,
    _NECESSITY_RE,
    _PART_NOUNS,
    ECHO_MIN_WORDS,
    INFERENCE_PHRASES,
    NECESSITY_MAX_BAND,
    OVERLAP_MIN_SHARED,
    OVERLAP_RATIO,
    REPEAT_MIN,
    REPEAT_SHARE,
    REPEAT_WORDS,
    _band_clauses,
    _band_fail,
    _core_windows,
    _ordinary_edge,
    _vocab_stem,
    band_word_screen,
    blurb_core,
    blurb_echoes,
    blurb_variety,
    constituent_identity_phrases,
    constituent_leak_phrases,
    constituent_leaks,
    inference_language,
    inference_phrases,
    model_vocabulary,
    necessity_phrases,
    necessity_screen,
    observation_overlap,
    observation_overlap_scores,
    repeated_closings,
    repeated_endings,
)

# ── deterministic: negation / restatement between linked claims ────────────


# ── deterministic: verdict-shaped propositions (causal denials) ────────────


# ── deterministic: dangling references — every claim must stand alone ──────


# ── deterministic: inference language in relation clauses ─────────────────


# ── deterministic: reserved band words ─────────────────────────────────────


# ── blind gate: the two odds factors (factors semantics, pf 1.x) ───────────

# ── the judgment rule every check follows (user, 2026-10-16) ─────────────
# One judgment; if it flags, a second; if both flag, the finding is
# CONFIRMED (2 calls); if they split, a third decides. A pass costs one
# call, and no single judgment ever repairs anything: an unconfirmed
# finding is reported as advisory.


# ── blind gate: evidence text (the report's odds factor) ───────────────────


# ── blind gate: a blurb's starting credence ───────────────────────────────
# A blurb carries a claim's STARTING CREDENCE in words (reasons.CREDENCE_SYSTEM:
# the band word or a close equivalent, as a sourceless stance). The judge
# reads the claim and the blurb — no numbers — and states the one
# probability it conveys. The credence bands are few and wide, so the pass
# rule is the gold's own band, or within CREDENCE_TOL of the exact number
# (slack at a band edge: 0.62 read as 0.58 passes). A flag is confirmed by
# one independent re-judgment before any repair; unconfirmed, advisory.


# ── deterministic: a starting-credence text that only states its band ──────
# The writer falls back to "Going in, this <band predicate>." when its
# blurbs fail validation twice; a model blurb can also shrink to the band
# alone ("very unlikely, starting out"). Either way the reader gets no
# reason the claim starts where it does. What is left once the band words
# and the stance vocabulary are removed must be at least ECHO_MIN_WORDS
# words.


# ── deterministic: blurb source-variety net ────────────────────────────────
# Source variety is the one GLOBAL cross-item constraint on blurbs: a single
# source (or same-type source) vouching for several claims re-correlates
# channels the graph treats as independent. Until now it was enforced by
# prompt trust + the serial used-list alone — never verified. This net is
# the verification: zero API calls, two collision species:
#   * named_source — the same proper-noun phrase (a named person, guild,
#     registry, place) appears in two different nodes' blurb cores; always
#     level="failure" (one instance must never attest twice);
#   * shared_phrase — two cores share a >= `min_ngram`-word run of content
#     wording; level="failure" for CO-PARENT pairs (sources of a common
#     target — the BN-critical scope), level="warning" elsewhere.
# Only the model-written CORE is compared (the frame quotes the claim and
# carries fixed boilerplate; both are stripped), and windows made entirely
# of prescribed language are ignored: register scaffolding — attribution verbs, hedge adverbs, and
# rumor-tier nouns are HOW a rung talks, not WHICH source is talking.


# ── blind gate: restatement (propositions only — the split-out check) ──────
# (Until 2026-10-16 this ran on a separate judge client: the audit showed the
# cheap judge NEVER fires this sub-check inside the edge gate (0 of 37, vs
# 5 real cases), and rubric tightening alone recovered only 1 of 5. The
# check needs only the two propositions — no reason text — so a stronger
# judge costs ~300 tokens per causal edge; one model judges everything now,
# and per-task routing can still send it elsewhere.) It also covers edges
# the edge gate cannot see (unreasoned ones).


# ── blind gate: co-parent independence (the God-test, both polarities) ───────


# ── blind gate: gate families (source x gates at the gated edge) ──────────
# In the target's CPT a gate on the S -> T edge is a co-parent of T with
# S: the family {S} + gates must be MARGINALLY independent (they interact
# only once T is conditioned on). The co-parent gate never sees the family
# as such, and the anchor nets deliberately exempt its pairs
# (`gate_head_pairs`: the gate must engage the gated inference's
# machinery, so surface overlap is sanctioned). This gate is the judged
# check those exemptions defer to.


# ── the pairwise coupling judge (the cluster gate's confirmer) ─────────────
# A pair of propositions in DIFFERENT strands whose content couples them
# directly — contradiction, entailment, a shared instrument or unstated
# condition — so that revealing one moves a reader's implicit prior on the
# other through a channel the graph does not model. The cluster gate screens
# every cross-strand pair a strand pair at a time; a pair its screen flags
# is confirmed here, best-of-N. (A standalone coupling gate over a lexical
# pre-filter ran alongside until 2026-10-16: it never found a candidate —
# the writers' variety rules keep claims from sharing wording — and was
# removed; unconnected pairs within one strand are the whole-case review's.)


# ── blind gate: cluster pairs (cross-strand screen, anchor-free) ───────────
# The anchor pre-filter cannot see couplings carried by latent semantics
# (one actor's assessment, a physical chain, a shared unstated state) —
# blind-confirmed misses: seed130's Ardmore pairs, seed840's cement/
# pore-throat pair. NLI entailment probes do not separate them either
# (2026-08-27: 0/6 recall; couplings are probabilistic, not entailment).
# So the general case runs as judged SCREENS at STRAND-pair granularity:
# one recall-oriented call per pair of strands, dumping both clusters'
# claims with the meeting claim explicitly undecided; every flagged
# cross-cluster node pair is then confirmed by the best-of-N
# `check_coupling` before it becomes a failure. Stage-1 audit residuals
# ride along as hints. O(strand-pairs) per graph, ~one extra gate's cost.


# ── blind gate: a claim's observation on file vs its linked claims ─────────
# The virtual-evidence counterpart of the blurb gate (ruling 2026-10-08:
# under the factors semantics the blurb gates retire — a starting-credence
# blurb is a sourceless band stance — and this gate takes their place).
# The instrument reads on ITS claim only: an observation that cites,
# presupposes or is produced by a LINKED claim (a cause, an effect, a
# fellow part or the whole, a gate on one of its edges) re-correlates
# channels the graph treats as separate, and a reveal of the observation
# leaks the linked claim. Nor may it merely RE-ASSERT its own claim (team
# review 2026-10-13: v12's observation re-read the claim's own plate
# collection for the claim's own regularity) — the gate's second question,
# asked of every observation whether or not its claim has linked claims.

OBSERVATION_GATE_SYSTEM = """\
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
    """The observation gate's system prompt: its instructions, then THE CASE
    ON FILE — every claim and every report with its source (`case`:
    {"claims": {id: proposition}, "reports": [{"claim", "source",
    "observation"}]}). The same for every entry of one sweep, so the whole
    case sits in the cached prompt prefix and only the entry under test
    and its linked claims change per call."""
    from ..describe import quote
    lines = [OBSERVATION_GATE_SYSTEM, "", "THE CASE ON FILE", "",
             "The case's claims:"]
    lines += [f"  - {nid}: {quote(p)}" for nid, p in (case.get("claims") or {}).items()]
    lines += ["", "The reports on file:"]
    lines += ([f'  - [{r["claim"]}] source: {r.get("source") or "(not stated)"}'
               f' — {r.get("observation", "")}' for r in case.get("reports") or []]
              or ["  (none)"])
    return "\n".join(lines)


#: SCREENING OFF, the focused judge (2026-10-29). As one question of six
#: in the observation judgment it caught 1 of the 5 reports two s145
#: reviews found bearing beyond their claims (opus-29-oct; Pier 9's
#: molasses certificate passed as speaking "only through n13"); asked
#: alone, under both suppositions, with the question in dispute named, 3
#: and a partial.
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
    from ..describe import quote
    from ..schemas import ObservationIndependence
    case = case or {}
    lines = [f"THE ENTRY UNDER TEST — the report on {node_id}:",
             f"{quote(claim_prop)}: {observation}"]
    if source:
        lines.append(f"(its source: {source})")
    lines += ["", "The claims linked to it in the case:"]
    lines += ([f'  - {nid}: "{p}"' for nid, p in linked.items()]
              or ["  (none)"])
    system, user = observation_case_system(case), "\n".join(lines)
    known = (set(linked) | set(case.get("claims") or {})) - {node_id}
    other_reports = {r["claim"] for r in case.get("reports") or []} - {node_id}
    dramatic = strong_against(factor)
    # the direction the report's number gives it (None without a number)
    want = (None if factor is None or float(factor) == 1.0
            else "likelier" if float(factor) > 1 else "less likely")

    def points(v):
        p = " ".join(str(getattr(v, "points", "") or "").lower().replace("_", " ").split())
        return p if p in ("likelier", "less likely", "neither") else ""

    def flags(v):
        out = set()
        p = points(v)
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
    out["note"] = (v.note if kind != "bears_beyond" or flags(v) else "") or {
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


def run_observation_gate(client, graph, glossary, evidence_texts, workers,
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


# ── deterministic: an observation vs its OWN claim (word-overlap screen) ───
# The zero-call companion of the observation gate's restatement question.
# The claim is the state of the world; the observation is an instrument's
# reading. An observation that repeats a large share of the claim's
# DISTINCTIVE wording — the content words no other claim of the case and no
# furniture text (hypothesis, world) uses — is likely the claim again
# behind an instrument wrapper. Shared case vocabulary never counts, and
# neither does the topic's subject ("KIC-9"): words that recur across the
# case are furniture, not this claim's own content.
#
# Calibrated on gen20b-s17 (KIC-9, 19 claim/observation pairs, 2026-10-13):
# v12/v31 — the same plate collection re-read — repeats 3 of its claim's 11
# distinctive words (0.27). Lexical overlap cannot see a paraphrase, so the
# screen is levelled: a hit whose observation names an instrument of its
# OWN (a capitalized name neither the claim nor the furniture uses — "The
# Ilbery pattern-speed analysis") is a warning — it reads through a
# separate instrument and the overlap is it identifying its subject — while
# a hit that names nothing the claim did not (v12 re-reads "the Bellamy
# collection") is a failure. On the pack: failures v10, v12, v15; warnings
# v14, v19. The judged observation gate is the decider.


# ── constituent text: atomic parts (deterministic screen + blind gate) ──────
# A definitional whole's parts are revealed one at a time, so each part's
# constituent text must speak only of ITS OWN part and the whole: pointing at
# the existence, number or content of any other part leaks the definition's
# structure before those parts are revealed. A part may still say what it
# does and does not settle about the whole (AND: the whole cannot hold
# without it, it does not by itself make the whole true; OR: it suffices,
# the whole can hold without it) — that is the operator's meaning for this
# one part, not a pointer at another.


_CONSTITUENT_RULES = {
    "and": ("AND: the whole is a different fact from each part, and it "
            "cannot be true unless EVERY part is true — each part is a "
            "NECESSARY condition of it — while all the parts together "
            "guarantee it."),
    "or": ("OR: the whole is a different fact from each part, and ANY ONE "
           "part being true guarantees it — each part is a SUFFICIENT "
           "condition of it — while it cannot be true when no part is."),
}
#: the definition gate's questions, read plainly (calibrated 2026-10-29 on
#: built controls: the old exception hunt — "name the most ordinary
#: circumstance…" — flagged 3 of 5 textbook-sound definitions, with or
#: without a strict bar for "ordinary"; these questions flagged none and
#: caught 6 of 6 planted faults)
_DEFINITION_PART_Q = {
    "and": ("For each part: is the whole true ONLY WHEN this part is true? "
            "Answer holds=false when, read plainly, the whole could be true "
            "with this part false; contradicts=true when the part and the "
            "whole cannot both be true as written."),
    "or": ("For each part: is the whole true WHENEVER this part is true? "
           "Answer holds=false when, read plainly, this part could be true "
           "with the whole false; contradicts=true when the part and the "
           "whole cannot both be true as written."),
}
_DEFINITION_CONVERSE_Q = {
    "and": ("Then the converse: once EVERY part is known true, is the whole "
            "then true? Answer converse_holds=false when, read plainly, the "
            "whole asserts something the parts together leave open."),
    "or": ("Then the converse: can the whole be true when NO part is true? "
           "Answer converse_holds=false when, read plainly, it can."),
}


def definition_gate_system(op):
    """The definition gate's prompt for one whole, worded for its rule
    (`op`: "and" / "or") only. Claims only — no part text exists yet."""
    op = op if op in _CONSTITUENT_RULES else "and"
    return f"""\
You are checking one definitional claim from a fictional case file and the
claims that are its parts. The WHOLE is defined by a fixed logical rule
over its parts:
{textwrap.fill(_CONSTITUENT_RULES[op], 74)}

Read every claim as written, the way a careful juror would: by what its
words plainly assert about the world described. Do not invent
circumstances the claims give no hint of, do not lean on technicalities,
and do not read an absolute word at its most literal.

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

Fill EVERY field of the structured output: reasoning (brief); parts (one
entry per part — its id exactly as given, e.g. "b", holds, contradicts,
and why in one line); converse_holds and converse_why (one line); overlaps
(one entry per overlapping pair — both ids exactly as given, the named
carrier, and a one-line note; empty when the parts are separate)."""


def _definition_user(whole_prop, parts, shared=None, linked=None):
    lines = [f'The whole: "{whole_prop}"', "", "Its parts:"]
    lines += [f'  - part {pid}: "{prop}"' for pid, prop in parts.items()]
    for (a, b), ups in sorted((shared or {}).items()):
        names = "; ".join(f'{u} ("{p}")' for u, p in ups)
        lines += ["", f"Parts {a} and {b} both stem from {names} in the case "
                      f"— what they share through it is by design."]
    for src, dst in sorted(linked or []):
        lines += ["", f"Part {src} leads to part {dst} in the case (a causal "
                      f"path) — what they share through that path is by design."]
    return "\n".join(lines)


def check_definition(client, whole_id, whole_prop, parts, op="and",
                     shared=None, linked=None):
    """Blind-judge one whole's CLAIMS in one call (`parts` = {part id:
    proposition}, `op` the whole's rule, `shared` = {(a, b): [(ancestor id,
    proposition)]} and `linked` = [(source part, destination part)] the
    designed overlap, see `part_geometry`), read plainly: each part's
    answer (AND: is the whole true only when it is? OR: is the whole true
    whenever it is? — "no" is its not_necessary / not_sufficient misfit,
    a contradiction its "contradicts"), the CONVERSE (AND: with every part
    true, is the whole true? OR: can the whole hold with none? — a failure
    is the whole-level misfit, part "*", kind "not_settled"), and OVERLAPS
    (two parts that are not separate facts, beyond what they share through
    a common upstream claim). Each finding (a part and kind; a pair) is
    decided by `majority`. Returns a
    list of failures: at most one "definition_misfit" and at most one
    "part_overlap" for the whole, confirmed findings and unconfirmed
    (advisory) ones in separate entries."""
    from ..schemas import DefinitionVerdict
    system = definition_gate_system(op)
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

    confirmed, _u, vs = majority(lambda _i: judge(), keys)
    m1, o1 = misfits(vs[0]), overlaps(vs[0])
    if not (m1 or o1):
        return []
    out = []
    for done, part in ((True, "confirmed"), (False, "advisory")):
        mf = {k: n for k, n in m1.items() if (("m", *k) in confirmed) == done}
        ov = {k: v for k, v in o1.items() if (("o", *k) in confirmed) == done}
        flag = {"confirmed": True} if done else {"advisory": True}
        tag = "" if done else "NOT confirmed — advisory only: "
        if mf:
            out.append({"check": "definition_gate", "kind": "definition_misfit",
                        "whole": whole_id, "operator": op, **flag,
                        "misfits": [{"part": pid, "kind": kind, "note": note,
                                     "claim": parts.get(pid, whole_prop)}
                                    for (pid, kind), note in sorted(mf.items())],
                        "note": tag + "; ".join(f"{pid} {kind}: {note}"
                                                for (pid, kind), note in sorted(mf.items()))})
        if ov:
            out.append({"check": "definition_gate", "kind": "part_overlap",
                        "whole": whole_id, "operator": op, **flag,
                        "overlaps": [{"parts": list(k), "carrier": c, "note": n,
                                      "shared_upstream": [u for u, _p in
                                                          (shared or {}).get(k, [])]}
                                     for k, (c, n) in sorted(ov.items())],
                        "note": tag + "; ".join(f"{a}/{b} share {c}: {n}"
                                                for (a, b), (c, n) in sorted(ov.items()))})
    return out


def run_definition_gate(client, graph, glossary, workers, only=None,
                        prime=True):
    """Gate every definitional whole on its CLAIMS (`check_definition`),
    before any part text is written. `only` restricts to the given whole
    ids. Returns (checked wholes, failures)."""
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
        op = g.get("operator") or "and"
        jobs[t] = (lambda t=t, parts=parts, op=op, shared=shared, linked=linked: run_guarded(
            {"check": "definition_gate", "whole": t},
            lambda: check_definition(client, t, glossary[t], parts, op=op,
                                     shared=shared, linked=linked)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── blind gate: is each link account about its two claims as stated? ───────
# The edge gate reads a link account for its strength, blind. Two s145
# reviews (opus-29-oct) found accounts that work on a fact NEAR a claim
# ("pier shore risks" for cargo insurance; "before pledging" for the release
# of a lien; "the owners' own families" for the master's) or give no way the
# cause brings the outcome about; a judge of its own found 5 of their 8 with
# 2 further, both real. One call per account; a finding regenerates it.

MECHANISM_SYSTEM = """\
You are checking one LINK ACCOUNT from a fictional case file: a cause
claim X, an outcome claim Y, and the case's two-clause account of how X
acts on Y (what happens to Y's odds should X hold, and should it not). THE
CASE'S CLAIMS, after these instructions, are listed for context. Arrows run
from cause to effect.

Answer three questions: the first two judge only whether the account is
about the two claims AS STATED, the third whether it stays inside the
case's setting.

1. NEARBY VERSION. Does the account work on a fact NEAR one of the claims
   instead of the claim itself — a different object, class of thing,
   party, place or step from the one the claim states (the claim is about
   cargo insurance, the account about pier shore risks; the claim is about
   releasing a lien, the account about the decision to lend; the claim is
   about the master's family, the account about the owners' families)?
   Rewording is not a nearby version: only a change in WHAT it is about.

2. MISSING MECHANISM. Does the account give no way X as stated brings Y
   about (or holds it off) — it asserts that X pushes Y with no process; or
   its process explains only part of Y (Y says the wife bought the stores
   in the market, and the account explains only why they were charged to
   the ship); or it rests on a fact no claim of the case states and a
   reader could not take for granted? A weak but real process is NOT
   missing, nor is one the case's world makes ordinary.

3. AGAINST THE SETTING. Does either half of the account — what follows
   should X hold, or should it not — contradict THE CASE'S SETTING, given
   after these instructions: it relies on something the setting says is
   not so (the setting has an inquiry sitting on the loss, and one half
   says nobody has cause to look into it)? Both halves happen inside the
   setting.

When in doubt, do not flag. Fill every field: reasoning (brief); nearby
(true/false); nearby_why (one line, empty when false); missing
(true/false); missing_why (one line, empty when false); setting
(true/false); setting_why (one line, empty when false)."""


def mechanism_case_system(glossary, setting=None):
    """The mechanism judge's system prompt: its instructions, the case's
    setting (the World line), then every claim of the case — one prefix
    per sweep."""
    from ..describe import quote
    return "\n".join([MECHANISM_SYSTEM, "",
                      f"THE CASE'S SETTING: {setting or '(none given)'}", "",
                      "THE CASE'S CLAIMS:",
                      *[f"  - {nid}: {quote(p)}" for nid, p in glossary.items()]])


def check_mechanism(client, s, t, src_prop, tgt_prop, relation, system=None):
    """Blind-judge one link account (`relation`, the s -> t two-clause
    text) against its claims as stated: a NEARBY version of one of them, or
    a MISSING mechanism. Each flag is decided by `majority`. Returns None on
    pass, else one finding (kind "nearby" or "missing"; both ride on it)."""
    from ..describe import quote
    from ..schemas import MechanismVerdict
    user = (f"X — {s}: {quote(src_prop)}\nY — {t}: {quote(tgt_prop)}\n\n"
            f"THE ACCOUNT: {relation}")
    system = system or MECHANISM_SYSTEM

    def flags(v):
        return {k for k in ("nearby", "missing", "setting") if getattr(v, k, False)}
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_mechanism", schema=MechanismVerdict,
                                     system=system, user=user), flags)
    first = flags(vs[0])
    if not first:
        return None
    on = confirmed or first

    def why(k):
        return next((str(getattr(v, f"{k}_why", "") or "").strip() for v in vs
                     if getattr(v, k, False) and str(getattr(v, f"{k}_why", "") or "").strip()), "")
    out = {"check": "mechanism_gate", "source": s, "target": t,
           "kind": next(k for k in ("nearby", "missing", "setting") if k in on),
           "relation": relation, **{k: k in on for k in ("nearby", "missing", "setting")}}
    for k in ("nearby", "missing", "setting"):
        if out[k]:
            out[f"{k}_why"] = why(k)
    out["note"] = "; ".join(x for x in (out.get("nearby_why"), out.get("missing_why"),
                                       out.get("setting_why")) if x)
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}
    return {**out, "confirmed": True}


def run_mechanism_gate(client, glossary, relations, workers, only=None,
                       prime=True, setting=None):
    """Judge every written link account (`relations` {(s, t): text}) whose
    two claims are written — `check_mechanism`, one system prompt for the
    sweep. `only` restricts to the given (s, t) keys. Returns (checked
    keys, failures)."""
    system = mechanism_case_system(glossary, setting)
    jobs = {}
    for (s, t), text in relations.items():
        if s not in glossary or t not in glossary or not text:
            continue
        if only is not None and (s, t) not in only:
            continue
        jobs[(s, t)] = (lambda s=s, t=t, text=text: run_guarded(
            {"check": "mechanism_gate", "source": s, "target": t},
            lambda: check_mechanism(client, s, t, glossary[s], glossary[t],
                                    text, system=system)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# ── blind gate: one outcome's link accounts, read together ─────────────────
# Each link account is judged on its own by the edge gate. Two accounts of
# the same outcome can each pass and still take opposite views of one
# unstated fact (s145 opus-19-oct: n13 -> n14 has the crew holding cash,
# n15 -> n14 has them without it). One call per outcome with two or more
# written accounts; a conflicting pair rewrites both accounts.

LINK_CONSISTENCY_SYSTEM = """\
You will be given an outcome claim Y from a fictional case file, the
claims the case puts forward as its causes, and the case's account of how
each cause acts on Y. Each account is meant to stand on its own. Assume
this world runs under the same physical, causal, and statistical
regularities as the real world.

Look for a pair of accounts that ASSUME OPPOSITE THINGS about the same
unstated fact — something no listed claim states, which one account takes
to be so and the other takes not to be (one has the shop's stock already
sold, the other has it still on the shelves). Two causes pushing Y in
opposite directions is NOT a conflict, and neither is two accounts
describing different processes: only one unstated fact taken both ways
counts.

Return conflicts: one entry per conflicting pair — a and b (the two
causes' ids exactly as listed), fact (the unstated fact, one line) and
note (one line). Empty when the accounts agree. Brief reasoning first."""


def check_link_consistency(client, target, tgt_prop, causes, accounts):
    """Judge one outcome's link accounts together (`causes`: {id:
    proposition}, `accounts`: {id: relation text}): a pair that assumes
    opposite things about one unstated fact is a finding, decided per pair
    by `majority`. Returns [] on pass, else failures: one confirmed entry
    and/or one advisory entry, each listing its conflicts."""
    from ..describe import quote
    from ..schemas import LinkConsistencyVerdict
    lines = [f"Y (the outcome): {quote(tgt_prop)}", "", "Its causes and the "
             "case's account of each:"]
    for cid in sorted(accounts):
        lines += [f"  - {cid}: {quote(causes.get(cid, ''))}",
                  f"    account: \"{accounts[cid]}\""]
    user = "\n".join(lines)

    def conflicts(v):
        out = {}
        for x in v.conflicts or []:
            a, b = x.a.strip(), x.b.strip()
            if a in accounts and b in accounts and a != b:
                out.setdefault(tuple(sorted((a, b))), (x.fact.strip(), x.note))
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_link_consistency",
                                     schema=LinkConsistencyVerdict,
                                     system=LINK_CONSISTENCY_SYSTEM, user=user),
        lambda v: set(conflicts(v)))
    c1 = conflicts(vs[0])
    if not c1:
        return []
    out = []
    for done in (True, False):
        got = {k: v for k, v in c1.items() if (k in confirmed) == done}
        if not got:
            continue
        tag = "" if done else "NOT confirmed — advisory only: "
        out.append({"check": "link_consistency_gate", "target": target,
                    **({"confirmed": True} if done else {"advisory": True}),
                    "conflicts": [{"pair": list(k), "fact": f, "note": n}
                                  for k, (f, n) in sorted(got.items())],
                    "note": tag + "; ".join(f"{a} -> {target} and {b} -> {target} "
                                            f"assume opposite things about: {f}"
                                            for (a, b), (f, _n) in sorted(got.items()))})
    return out


def run_link_consistency_gate(client, graph, glossary, relations, workers,
                              only=None, prime=True):
    """Gate every outcome with two or more written link accounts
    (`check_link_consistency`). Returns (checked outcomes, failures)."""
    jobs = {}
    for t, ss in link_consistency_targets(graph, relations).items():
        if t not in glossary or (only is not None and t not in only):
            continue
        causes = {s: glossary.get(s, "") for s in ss}
        accounts = {s: relations[(s, t)] for s in ss}
        jobs[t] = (lambda t=t, causes=causes, accounts=accounts: run_guarded(
            {"check": "link_consistency_gate", "target": t},
            lambda: check_link_consistency(client, t, glossary[t], causes,
                                           accounts)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── blind gate: the order of one outcome's causes, from the claims ─────────
# The numbers fix how strongly each cause moves its outcome; the claims
# imply a strength of their own. Read alone, an absolute strength is not a
# fair question (context legitimately changes it); a COMPARISON between two
# causes of the same outcome is: a reader ranks the near-sufficient cause
# above the minor condition. Every outcome with two or more causes whose
# strongest and weakest links are at least CAUSE_ORDER_GAP bands apart is
# a candidate; every pair of its causes that far apart is asked (a pair in
# one band has no order to keep). A judge that ranks the numerically
# weaker cause clearly stronger is an inversion. ADVISORY ONLY (user,
# 2026-10-20): rewriting the weaker claim to read as a lesser push
# changed claims ad hoc (s145 opus-19-oct: n9 softened to "a modest
# margin" inverted both of its own causes), so inversions are recorded for
# the whole-case review and never repaired here.


CAUSE_ORDER_SYSTEM = """\
You will be given an outcome claim Y from a fictional case file and the
claims the case puts forward as CAUSES of it, each acting on Y on its own.
Assume this world runs under the same physical, causal, and statistical
regularities as the real world.

For each listed PAIR of causes, judge from the claims alone which would
move the odds of Y more, comparing that cause turning out TRUE with it
turning out FALSE. A cause moves Y a lot when, as stated, it nearly
brings Y about or nearly rules it out; a little when it is one minor
condition among many that Y needs. Direction does not matter: a strong
inhibitor moves Y as much as a strong promoter. Judge each cause on what
its own claim states — not on what it would suggest about the other
causes, and not on how vividly it is written.

Answer "first", "second", or "comparable" — and "comparable" whenever
the difference is not clear. Fill EVERY field of the structured output:
reasoning (brief) and pairs — one entry per listed pair, with first and
second exactly as listed, stronger ("first", "second" or "comparable"),
and why (one line)."""


def check_cause_order(client, target, tgt_prop, causes, pairs, bands=None):
    """Blind-judge the order of one outcome's causes (`causes`: {id:
    proposition}) on the listed `pairs` [(a, b, numerically stronger)].
    A pair the judge ranks the other way round — the numerically weaker
    cause clearly stronger — is an inversion, decided per pair by
    `majority`. Every entry is ADVISORY (recorded for the whole-case
    review, never repaired); a confirmed one also says `confirmed`.
    Returns [] on pass, else one entry for the confirmed inversions and/or
    one for the unconfirmed."""
    from ..describe import quote
    from ..schemas import CauseOrderVerdict
    bands = bands or {}
    lines = [f"Y (the outcome): {quote(tgt_prop)}", "", "The causes of Y:"]
    lines += [f"  - {cid}: {quote(p)}" for cid, p in sorted(causes.items())]
    lines += ["", "The pairs to judge:"]
    lines += [f"  - first {a}, second {b}" for a, b, _s in pairs]
    user = "\n".join(lines)
    gold = {(a, b): s for a, b, s in pairs}

    def inversions(v):
        out = {}
        for x in v.pairs or []:
            k = (x.first.strip(), x.second.strip())
            if k not in gold:
                continue
            said = {"first": k[0], "second": k[1]}.get(x.stronger.strip().lower())
            if said and said != gold[k]:
                out[k] = x.why
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_cause_order",
                                     schema=CauseOrderVerdict,
                                     system=CAUSE_ORDER_SYSTEM, user=user),
        lambda v: set(inversions(v)))
    inv1 = inversions(vs[0])
    if not inv1:
        return []
    out = []
    for done in (True, False):
        inv = {k: w for k, w in inv1.items() if (k in confirmed) == done}
        if not inv:
            continue
        rows = []
        for (a, b), why in sorted(inv.items()):
            strong = gold[(a, b)]
            weak = b if strong == a else a
            rows.append({"weaker": weak, "stronger": strong, "why": why,
                         "weaker_band": C.FACTOR_BINS[bands[weak]][2]
                         if weak in bands else "",
                         "stronger_band": C.FACTOR_BINS[bands[strong]][2]
                         if strong in bands else ""})
        tag = ("advisory (for the whole-case review): " if done else
               "NOT confirmed — advisory only: ")
        out.append({"check": "cause_order_gate", "target": target,
                    "advisory": True, **({"confirmed": True} if done else {}),
                    "inversions": rows,
                    "note": tag + "; ".join(
                        f"{r['weaker']} ({r['weaker_band']}) read as moving "
                        f"{target} more than {r['stronger']} "
                        f"({r['stronger_band']}): {r['why']}" for r in rows)})
    return out


def run_cause_order_gate(client, graph, glossary, workers, only=None,
                         prime=True):
    """Gate the cause order of every outcome with a pair of causes whose
    links differ by at least CAUSE_ORDER_GAP bands (`check_cause_order`).
    `only` restricts to the given outcome ids. Returns (checked outcomes,
    failures)."""
    bands = {}
    for e in graph["edges"]:
        b = link_strength_band(e)
        if b is not None:
            bands.setdefault(e["target"], {})[e["source"]] = b
    jobs = {}
    for t, pairs in cause_order_pairs(graph).items():
        if t not in glossary or (only is not None and t not in only):
            continue
        ids = {x for a, b, _s in pairs for x in (a, b)}
        if not all(x in glossary for x in ids):
            continue
        causes = {x: glossary[x] for x in bands.get(t, {}) if x in glossary}
        jobs[t] = (lambda t=t, pairs=pairs, causes=causes: run_guarded(
            {"check": "cause_order_gate", "target": t},
            lambda: check_cause_order(client, t, glossary[t], causes, pairs,
                                      bands=bands.get(t, {}))))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── blind gate: a claim says nothing beyond its causes (isolation) ─────────
# The local Markov property: every claim is independent of its
# non-descendants given its parents. Over the CLAIMS (reports stay unknown:
# the check runs in the claim phase, before any report exists), for each
# claim A: its parents P are HELD (known either way), its descendants D stay
# UNKNOWN, and every other claim is a target. The model makes A and every
# target independent in that context, so a judge that finds them informing
# each other has found a link the graph lacks: words in one text that hint
# at the other's outcome (handoff 2026-10-26, s145 opus-19-oct: n14's
# transfers "worth several months' wages apiece" read as a payoff for the
# scuttling once n13 was settled). One call per claim, all its targets at
# once; each (A, target) pair decided by `majority`. A confirmed link is a
# finding (rewrite the claim whose text carries it); an unconfirmed one is
# advisory.

ISOLATION_GATE_SYSTEM = """\
You are checking one claim of a fictional case file against the case's
other claims. THE CASE'S CLAIMS, after these instructions, are every claim
of the case file; one of them is the question in dispute. NONE of them is
known to be true: each is a claim the case puts forward, which may or may
not hold. Do not read the list as a record of what happened.

Each entry names the CLAIM UNDER TEST and may name:
- HELD claims: suppose you already know whether each of these holds,
  either way — it may be true or it may be false; you know which, but
  nothing here tells you. These are what the case puts forward as
  bringing the claim under test about.
- claims to ASSUME NOTHING about: each may or may not hold. These are what
  the claim under test, in the case, brings about.
- the CLAIMS TO CHECK: every other claim, by id. Nothing is known about
  any of them either.

The question: with the held claims known either way and NOTHING known
about any other claim — no claim of the case is known to be true — do the
claim under test and ANY claim to check INFORM EACH OTHER? They do when
learning that one of them holds (or fails) would change, for a careful
reader, how likely the other is, because of what their WORDS say: a
detail in either text that hints at the other's outcome, at a motive, a
deed, a payoff or a verdict the other is about, or that one is a
consequence or a sign of the other. The link may sit in either text.

Report only a link a careful reader would actually ACT ON — one that
would change how they bet on the other claim — and the exact words that
carry it. Never count what any two claims of one case share by design:
the same setting, place, period, people, vessel or institution, the same
subject or theme, or a connection that runs only through the held claims.
A "little something" between two claims of one story is not a link. Most
claims inform none of the claims to check: when in doubt, report nothing.

Fill EVERY field of the structured output: reasoning (brief) and links —
one entry per claim to check that the claim under test informs or is
informed by, each with other (that claim's id exactly as listed),
inference (one line: what a careful reader would infer about the one from
the other), carrier (the FEWEST words that carry it — a name, a phrase, a
figure — quoted exactly from one of the two texts; quote a whole claim only
when the link is that claim's whole subject, not any words in it) and
carrier_in (the id of the claim whose text holds those words: the claim
under test's or the other's) and excludes (true only when the two CANNOT
BOTH HOLD — every way one holds makes the other false: a mill that stood
idle the whole week, against flour it ground that week). Leave links empty when nothing links
them."""


def isolation_case_system(glossary, hyp_id=None, intro=None, heading="THE CASE'S CLAIMS"):
    """The isolation gate's system prompt: the instructions, then THE CASE'S
    CLAIMS — every claim, the question in dispute marked — the same for
    every claim of one pass (the cached prefix). `intro` / `heading`: the
    plan check's own (PLAN_ISOLATION_SYSTEM)."""
    from ..describe import quote
    lines = [intro or ISOLATION_GATE_SYSTEM, "", heading, ""]
    lines += [f"  - {nid}"
              + (" (the question in dispute)" if nid == hyp_id else "")
              + f": {quote(p)}" for nid, p in glossary.items()]
    return "\n".join(lines)


def isolation_user(node_id, prop, held, unknown, targets, noun="claim",
                   held_texts=None):
    """One entry: the claim under test in full, everything else by id (the
    case's claims are in the system prompt). `noun`: "entry" for the plan
    check, which also quotes each held entry (`held_texts`) in the message
    and asks about each holding OR failing."""
    from ..describe import quote
    plural = "entries" if noun == "entry" else f"{noun}s"
    lines = [f"The {noun} under test, {node_id}: {quote(prop)}"]
    if held and held_texts:
        lines.append("Held — for each you know whether it holds or fails "
                     "(it may be either):")
        lines += [f"  - {h}: {quote(held_texts.get(h, ''))}" for h in held]
    elif held:
        lines.append(f"Held — you know whether each holds, either way: "
                     f"{', '.join(held)}")
    if unknown:
        lines.append(f"Assume nothing about these (each may or may not "
                     f"hold): {', '.join(unknown)}")
    lines += [f"The {plural} to check: {', '.join(targets)}", "",
              (f"With the held {plural} known either way and nothing known "
               f"about any other {noun}" if held else
               f"With nothing known about any other {noun}")
              + f", consider every {noun} to check in turn: do {node_id} and "
              f"any of them inform each other?"]
    return "\n".join(lines)


def check_isolation(client, node_id, glossary, held, unknown, targets,
                    system=None, hyp_id=None, kind="qc_isolation", noun="claim",
                    quote_held=False, hints=None):
    """Blind-judge one claim against every target at once (`held`, `unknown`,
    `targets`: one `isolation_contexts` row). A link counts only when it
    names a target and quotes a carrier; each (claim, target) pair is
    decided by `majority`. Returns [] on pass, else one entry for the
    confirmed links (a finding) and/or one for the unconfirmed (advisory),
    each listing its links with the held and unknown claims."""
    from ..schemas import IsolationVerdict
    system = system or isolation_case_system(glossary, hyp_id)
    user = isolation_user(node_id, glossary[node_id], held, unknown, targets,
                          noun=noun, held_texts=glossary if quote_held else None)
    if hints:
        user += "\n\n" + "\n".join(hint_line(f"{node_id} and {o}: {h}")
                                    for o, h in sorted(hints.items()))
    tset = set(targets)

    def links(v):
        out = {}
        for x in v.links or []:
            o, carrier = x.other.strip(), x.carrier.strip()
            if o not in tset or not carrier:
                continue
            where = x.carrier_in.strip()
            if where not in (node_id, o):
                # unnamed (or misnamed): the text the words come from
                low = carrier.lower().strip("\"'“”‘’")
                where = (o if low and low in str(glossary.get(o, "")).lower()
                         and low not in str(glossary[node_id]).lower()
                         else node_id)
            out.setdefault(o, {"other": o, "inference": x.inference.strip(),
                               "carrier": carrier, "carrier_in": where,
                               "excludes": bool(getattr(x, "excludes", False))})
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind=kind, schema=IsolationVerdict,
                                     system=system, user=user),
        lambda v: set(links(v)))
    first = links(vs[0])
    if not first:
        return []
    # where each judgment that raised a link put its carrier, and the words
    # it quoted there: the repair changes the claim the judgments agree on,
    # and either on a split
    every = [links(v) for v in vs]
    for o, row in first.items():
        votes, carriers = {}, {}
        for ls in every:
            if o in ls:
                where = ls[o]["carrier_in"]
                votes[where] = votes.get(where, 0) + 1
                carriers.setdefault(where, ls[o]["carrier"])
        row["votes"], row["carriers"] = votes, carriers
        # "cannot both hold" stands when most judgments taken say so (2 of
        # 2, 2 of 3), as the link itself does. Its own split is not broken:
        # a link confirmed 2 of 2 whose two "excludes" votes split reads "no
        # exclusion" — the safe side, since an exclusion is what triggers the
        # claim phase's one repair round for this measure-only check
        row["excludes"] = sum(1 for ls in every
                              if ls.get(o, {}).get("excludes")) >= 2
    out = []
    for done in (True, False):
        rows = [r for o, r in sorted(first.items()) if (o in confirmed) == done]
        if not rows:
            continue
        flag = {"confirmed": True} if done else {"advisory": True}
        tag = "" if done else "NOT confirmed — advisory only: "
        ctx = (f"with {', '.join(held)} known either way, " if held else "")
        out.append({"check": "isolation_gate", "node": node_id,
                    "held": list(held), "unknown": list(unknown), **flag,
                    "links": rows,
                    "note": tag + ctx + "; ".join(
                        f"{node_id} informs {r['other']} ({r['inference']}): "
                        f"{r['carrier']!r} in {r['carrier_in']}" for r in rows)})
    return out


def run_isolation_gate(client, graph, glossary, workers, only=None,
                       prime=True, contexts=None, hints=None):
    """Gate every claim with targets against them (`check_isolation`), one
    system prompt for the whole pass. `only` restricts to the given claim
    ids; `contexts` is `isolation_contexts(graph)` when the caller already
    has it. Returns (checked claims, failures)."""
    contexts = contexts if contexts is not None else isolation_contexts(graph)
    hyp = hypothesis_of(graph)
    system = isolation_case_system(glossary, hyp)
    jobs = {}
    for a, (held, unknown, targets) in contexts.items():
        if a not in glossary or (only is not None and a not in only):
            continue
        targets = [t for t in targets if t in glossary]
        if not targets:
            continue
        mine = {o: h for o, h in ((hints or {}).get(a) or {}).items() if o in targets}
        jobs[a] = (lambda a=a, held=held, unknown=unknown, targets=targets, mine=mine: run_guarded(
            {"check": "isolation_gate", "node": a},
            lambda: check_isolation(client, a, glossary, held, unknown, targets,
                                    system=system, hyp_id=hyp, hints=mine)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


PLAN_ISOLATION_SYSTEM = """\
You are checking the PLAN of a fictional debate's case before any claim is
written. Each ENTRY below is the subject matter one claim of the case will
be written from — a place, object, record, procedure, arrangement,
condition, act or event; one of them is the question in dispute itself. NONE
of them is known to be true: each claim may or may not hold.

Each entry is a statement, shown with what holds instead when it fails.
Each request names the ENTRY UNDER TEST and may name:
- HELD entries: suppose you already know, for each, whether it holds or
  fails — it may be either; you know which, but nothing here tells you.
  These are what the plan puts forward as bringing the entry under test
  about, and whatever runs through them is settled by knowing them.
- entries to ASSUME NOTHING about: what the entry under test, in the plan,
  brings about.
- the ENTRIES TO CHECK: every other entry, by id.

The question: with the held entries known either way and NOTHING known
about any other entry, do the entry under test and ANY entry to check
INFORM EACH OTHER? They do when learning that one of them holds (or fails)
would change, for a careful reader, how likely the other is. In a plan the
links are, above all:
- STAKES: one entry gives someone a reason, a chance, a gain or a risk of
  being found out over what the other is about (with the question in
  dispute: a motive, an opportunity, a payoff, or a way it would be
  detected);
- ONE CAUSE BEHIND BOTH: one entry causes, enables or predicts the
  other, or both would come from one unstated condition (one person's
  circumstances, one office's practice), so a reader expects them to hold
  or fail together — opportunity behind opportunity, debt behind debt.
  Two entries that are merely ALIKE (two bodies keeping loose ledgers, two
  rules of a similar sort) are NOT linked;
- ONE OBJECT: both examine, record, measure, keep or handle the same
  document, object, quantity, place or person — the question's own
  disputed object included;
- A STEP OR A SIGN: one is a step, cause or consequence of the other, or
  reads as a sign of or verdict on it;
- A STORY: one continues or presupposes what the other describes.
The link may sit in either entry.

COMMON EFFECTS ARE NO LINK. Two entries that are each a possible cause of
the same outcome do NOT inform each other while that outcome is unknown —
and it is unknown here: it is among the entries to assume nothing about,
or not in the request at all. Never reason that one entry "explains" an
outcome so that the other is "less needed": nothing is known about the
outcome.

Report only a link a careful reader would actually ACT ON. Never count what
every entry of one case shares by design — its world, its period, and the
bare names the question in dispute itself uses (its people, its disputed
document or object, as names) — nor a connection that runs only through the
held entries. When in doubt, report nothing.

Fill EVERY field: reasoning (brief) and links — one per entry to check that
the entry under test informs or is informed by, each with other (its id
exactly as listed), inference (one line: what a reader would infer about the
one from the other), carrier (the FEWEST words that carry it, quoted exactly
from one of the two entries), carrier_in (the id of the entry holding
those words) and excludes (true only when the two CANNOT BOTH HOLD — every
way one holds makes the other false: a mill that stood idle the whole week,
against flour it ground that week). Leave links empty when nothing links them."""


GATE_ALONE_SYSTEM = """\
You check ONE GATE claim of a fictional case file. A gate sits on one
causal link, a cause X acting on an outcome Y: while the gate holds it may
change ONLY how strongly X brings Y about. You get X, Y, the gate claim G
and the change G makes to the link.

The question: APART FROM changing how X acts on Y, does G by itself make Y
likelier or less likely? Test it this way: picture X's own subject gone
from the case. Would learning that G holds still move a careful reader's
expectation of Y?

A gate has to speak of the link's own setting — the objects, people, places
and arrangements through which X acts on Y. Sharing them is NOT a tie. It
IS a tie when:
  - G brings Y about, or holds it off, by itself: through a group, object,
    rule or arrangement that is there whether or not X holds;
  - G and Y state one and the same fact, practice or arrangement, so a
    reader expects them to hold or fail together;
  - G is a sign of Y, a step towards it or a verdict on it.

  SOUND: X "the night watch was stood down", Y "the strongroom was
  entered", G "the strongroom corridor lay outside the beat the watch
  patrolled". G names the watch and the strongroom, but it only stops the
  stand-down mattering; with no watch in the story, G says nothing about
  entry.
  ACTS ALONE: G "the strongroom's lock had been broken for a month". Entry
  is likelier whatever the watch did.

Answer acts_alone (true or false), words (the fewest words of G that carry
the tie, quoted exactly; empty when there is none) and a one-paragraph
reason."""


def check_gate_alone(client, g, s, t, texts, effect, kind="plan_gate_alone"):
    """Does gate g, apart from changing how s acts on t, move t by itself?
    One dedicated judgment (`GATE_ALONE_SYSTEM`, tuned on 28 reviewed gates
    2026-11-05, docs/gate-outcome-plan-check.md), decided by `majority`.
    `texts` {id: text}; `effect` the gate's change (removed / weakened /
    strengthened / reversed). Returns [] or one finding row in the
    isolation shape (`check_isolation`): confirmed, or advisory when the
    judgments split."""
    from ..describe import quote
    from ..schemas import GateAloneJudgment
    change = CHANGE_OF.get(effect or "removed", "switched off")
    user = (f"X (the cause): {quote(texts[s])}\nY (the outcome): {quote(texts[t])}\n"
            f"G (the gate): {quote(texts[g])}\nWhile G holds, the link is {change}.")
    confirmed, unconfirmed, vs = majority(
        lambda _i: client.structured(kind=kind, schema=GateAloneJudgment,
                                     system=GATE_ALONE_SYSTEM, user=user),
        lambda v: {"alone"} if v.acts_alone else set())
    if not (confirmed or unconfirmed):
        return []
    first = next(v for v in vs if v.acts_alone)
    k = sum(1 for v in vs if v.acts_alone)
    row = {"other": t, "inference": first.reason.strip(),
           "carrier": first.words.strip(), "carrier_in": g,
           "votes": {g: k}, "carriers": {g: first.words.strip()}, "excludes": False}
    flag = {"confirmed": True} if confirmed else {"advisory": True}
    tag = "" if confirmed else "NOT confirmed — advisory only: "
    return [{"check": "gate_alone", "node": g, "held": [], "unknown": [], **flag,
             "links": [row],
             "note": f"{tag}{g} gates {s} -> {t} and moves {t} by itself: "
                     f"{first.reason.strip()}"}]


def run_gate_alone_gate(client, graph, glossary, workers, only=None, prime=True):
    """Stage 2's gate-alone measure: every gated link (gate, source, target)
    with its WRITTEN claims, judged by `check_gate_alone` (call kind
    qc_gate_alone). `only`: the keys to judge. Returns (keys judged,
    failures) — each failure the gate's row, carrying `key`, `gate`,
    `source` and `target`."""
    jobs = {}
    for g, links in gated_outcomes(graph).items():
        for s, t in links:
            key = (g, s, t)
            if (only is not None and key not in only) or not all(
                    x in glossary for x in key):
                continue
            eff = gating.effect_of(graph, g, s, t)
            jobs[key] = (lambda g=g, s=s, t=t, eff=eff: run_guarded(
                {"check": "gate_alone_gate", "node": g, "key": [g, s, t]},
                lambda: check_gate_alone(client, g, s, t, glossary, eff,
                                         kind="qc_gate_alone")))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for (g, s, t), r in res.items():
        for f in (r if isinstance(r, list) else ([r] if r else [])):
            fails.append({**f, "check": "gate_alone_gate", "key": [g, s, t],
                          "gate": g, "source": s, "target": t})
    return list(jobs), fails


def run_plan_isolation(client, graph, entries, workers, only=None):
    """The PLAN CHECK: every slot's entry against every entry it must not
    inform (`isolation_contexts` — its parents held, its descendants
    unknown), one call per slot, and each GATE against the outcome of
    every link it gates (`check_gate_alone`: that outcome is the gate's
    child in the model, so the isolation question never asks it), ALL IN
    PARALLEL (no call changes any text), one cached system prompt; each
    pair decided by `majority`. `entries` {slot: entry} includes the
    hypothesis's text. `only`: the slots to judge. Returns ({slot:
    failures}, judged slots)."""
    contexts = isolation_contexts(graph)
    hyp = hypothesis_of(graph)
    system = isolation_case_system(entries, hyp, intro=PLAN_ISOLATION_SYSTEM,
                                   heading="THE PLAN'S ENTRIES")
    jobs = {}
    for a, (held, unknown, targets) in contexts.items():
        if a not in entries or (only is not None and a not in only):
            continue
        targets = [t for t in targets if t in entries]
        held = [h for h in held if h in entries]
        if not targets:
            continue
        jobs[a] = (lambda a=a, held=held, unknown=unknown, targets=targets: run_guarded(
            {"check": "plan_isolation", "node": a},
            lambda: check_isolation(client, a, entries, held, unknown, targets,
                                    system=system, hyp_id=hyp,
                                    kind="plan_isolation", noun="entry",
                                    quote_held=True)))
    for g, s, t in ((g, s, t) for g, links in gated_outcomes(graph).items()
                    for s, t in links):
        if (only is not None and g not in only) or not all(x in entries for x in (g, s, t)):
            continue
        eff = gating.effect_of(graph, g, s, t)
        jobs[("gate_alone", g, t)] = (lambda g=g, s=s, t=t, eff=eff: run_guarded(
            {"check": "gate_alone", "node": g},
            lambda: check_gate_alone(client, g, s, t, entries, eff)))
    res = _pmap(jobs, workers, prime=True)
    out = {}
    for a, r in res.items():
        rows = r if isinstance(r, list) else ([r] if r else [])
        out.setdefault(a[1] if isinstance(a, tuple) else a, []).extend(rows)
    return out, sorted({a[1] if isinstance(a, tuple) else a for a in jobs})


def constituent_gate_system(op):
    """The constituent gate's prompt for one whole: its part TEXTS only
    (the claims' fit is the definition gate's)."""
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

Fill EVERY field of the structured output: leaks (one entry per offending
part — its id exactly as given, the offending words quoted from its text,
and a one-line note; empty when every text is atomic) and reasoning
(brief)."""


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
    system, user = constituent_gate_system(op), _constituent_user(whole_prop, parts)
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
    out = []
    for done in (True, False):
        ps = [p for pid, p in flagged.items() if (pid in confirmed) == done]
        if ps:
            out.append({"check": "constituent_gate", "kind": "structure_leak",
                        "whole": whole_id, "parts": ps,
                        **({"confirmed": True} if done else {"advisory": True}),
                        "note": ("" if done else "NOT confirmed — advisory only: ")
                        + "; ".join(f"{p['part']}: {p['note'] or p['words']}"
                                    for p in ps)})
    return out


def run_constituent_gate(client, graph, glossary, constituent_texts, workers,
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
        jobs[t] = (lambda t=t, parts=parts, op=op: run_guarded(
            {"check": "constituent_gate", "whole": t},
            lambda: check_constituents(client, t, glossary[t], parts, op=op)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


# ── the case's entity register (judged extraction + deterministic rules) ──
# r3 review (user, 2026-10-15): a name-matching net cannot see that
# "creel-men", "lobster-men" and "the fisher households" are one group, or
# that one relief boat sourced three reports under three names. One call
# lists every named or specifically described thing with its aliases
# merged; deterministic rules then read the register: one source behind
# two reports fails, a thing under two names or places warns, an invented
# thing in two strands becomes a hint the cluster gate re-judges.


# ── deterministic warnings: model vocabulary, repeated endings ───────────
# r3 review (user, 2026-10-15): "prior" in a report; most relation clauses
# ending "…, mildly raising those odds" and most blurbs "this is unlikely
# going in". Both are WARNINGS (reported, never repaired).


