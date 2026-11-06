"""The independence checks: co-parent causes (the God-test, both
polarities), gate families (a gated link's cause against its gates), and
the cluster check (a recall-tuned screen of each strand pair, its flags
confirmed by the pairwise coupling judge).

Gate families: in the target's CPT a gate on the S -> T edge is a
co-parent of T with S, so the family {S} + gates must be MARGINALLY
independent (they interact only once T is conditioned on). The co-parent
check never sees the family as such, and the anchor nets exempt its pairs
(`gate_head_pairs`: the gate must engage the gated inference's machinery,
so surface overlap is sanctioned); this check is the judged one those
exemptions defer to.

The coupling judge: a pair of claims in DIFFERENT strands whose content
couples them directly (contradiction, entailment, a shared instrument or
unstated condition), so that revealing one moves a reader's prior on the
other through a channel the graph does not model. The cluster check
screens every cross-strand pair a strand pair at a time (D-18); a pair its
screen flags is confirmed by the coupling judge (no standalone coupling
check: D-17). O(strand-pairs) per graph.
"""

from .. import errors, gating
from ..schemas import CouplingVerdict, IndependenceVerdict, StrandScreen
from ..util import pmap as _pmap
from .geometry import coparent_sets, gate_families, licensed_coparent_pairs
from .judge import majority, run_guarded

COPARENT_CHECK_SYSTEM = """\
You will be given an OUTCOME claim from a fictional world and several
claims the case puts forward as its CAUSES — its co-parents (arrows run
from cause to effect: each is a condition, act, or event acting on the
outcome). The case treats the causes as INDEPENDENT: with the outcome
left unsettled, learning that one cause holds should not change your
expectation about whether the others do — their only intended connection
is that they act on the same outcome.

There are exactly TWO failure modes, and both require you to NAME the shared
thing concretely — either in the claims' own wording, or (failure mode 2
only) as the specific unstated state or act both claims stem from: one
man's plan, one storm, one shortage, one act of tampering. A vague "they
could share a common cause" or "one conspirator could arrange both" does
not count — if you cannot name the shared thing specifically, the set
passes:

1. A shared epistemic WARRANT: the same named expert, witness, or team
   vouching twice; the same instrument or test behind two results; the same
   named institution's record-keeping being the sole warrant for several
   claims (e.g. every claim is a different piece of the royal treasury's own
   paperwork, which one treasury insider could fabricate wholesale).

2. A shared EVENT, CONDITION, or MECHANISM in the world: the claims sit on
   ONE causal chain, or stem from ONE shared occurrence, decision, or
   condition, rather than being parallel causes. The operative test — run
   it for EVERY pair of co-parents, not just pairs with overlapping
   wording, and with the outcome left UNSETTLED (the case never
   conditions on its truth or falsity): would learning that one co-parent
   holds, on its own, sharply shift your expectation that the other does
   through anything BESIDES the outcome's own assertion? If yes, the pair
   is correlated by something other than the outcome — name it, and the
   set fails. The shapes this takes:
     - CHAIN LINKS: one claim asserts a condition or event and a co-parent
       describes that same thing's cause, mechanism, component, or
       consequence. (Example shape: co-parent A "the shortage was the
       product of a coordinated squeeze"; co-parent B "foreign merchants
       coordinated a restriction of shipments" — B is the mechanism of
       A's squeeze, so whoever ran the squeeze, B true makes A
       near-certain. Likewise "a late frost struck the valley in April"
       and "the orchard's blossom was killed in April": the frost is the
       blossom-kill's cause — one factor stated at two points on its own
       path.)
     - ENTAILED CONSEQUENCES at a fixed lag: one co-parent's asserted
       events fix — by arithmetic or a known biological, seasonal, or
       procedural constant — the date, count, or content of what another
       co-parent asserts (a conception season entails the birth month; a
       harvest date entails the pressing date). The second is downstream
       of the first co-parent's events, not a second cause.
     - TWO FACETS OF ONE CONDITION: two claims that are the same
       underlying state, shortage, decision, or act described from
       different sides (a levy that left the mint short of bullion and
       the mint's stocks falling below quota; a key sold to a fence and a
       duplicate key circulating among fences). Different wording and
       different actors on paper defeat failure mode 1, NOT this one —
       what is shared is the condition itself.
     - DERIVED QUANTITIES: one co-parent's measured value is computed from,
       a component of, or arithmetically entailed by another co-parent's
       measured value (a concentration and the volume it is diluted in; a
       total and one of its addends) — one condition wearing two labels.
     - ONE ACTOR'S SINGLE DISPOSITION: several decisions, acts, or
       accommodations by one person or institution that all flow from
       one underlying intention or assessment (a steward who both waived
       the toll and dismissed the watch and altered the ledger, if one
       plan drives all three) — one cause wearing several hats.

   SCOPE LIMIT on failure mode 2 — the shared thing must be something
   OTHER than the outcome itself. Every co-parent acts ON the outcome, so
   several different causes that each, separately, make the same outcome
   more or less likely (a motive, an opportunity, a lapsed safeguard) are
   the INTENDED parallel causes, not one chain. The line to draw: name
   the correlation's carrier. If it is exactly the outcome's own
   assertion, the set passes. If it is anything narrower or different —
   an intermediate event, a shared underlying condition, an upstream act
   standing behind two of the causes, or one co-parent's own asserted
   occurrence — the set fails, and the note must name that carrier.
   (Outcome "the hybrids are sterile" with co-parents naming a chromosome
   mismatch and a hormone deficiency passes only if the two connect
   solely through sterility itself; if both stem from one testis's failed
   development, that condition — not sterility — is the carrier, and the
   set fails.)

Do NOT report a failure for:
  - claims that merely act on the same outcome as different causes —
    including several independent conditions, acts, or events that each
    push it the same way — that is exactly what the case intends;
  - generic hypotheticals ("a sufficiently determined conspirator could
    have arranged all of these", "records can be fabricated") with no
    specific shared actor or mechanism named in the claims themselves;
  - thematic overlap, a shared setting, or a shared time period without a
    shared epistemic warrant or a shared causal chain.

A failure is a relationship BETWEEN CO-PARENTS: `offending` must list at
least TWO cause-claim ids, and the outcome is never a valid entry — a
dependency you can only state as "this claim overlaps the outcome" is the
intended design, not a failure. A dependent verdict that cannot name two
co-parent ids will be discarded.

If a failure exists, report independent = false with the offending ids and
the one-line note naming the shared warrant, event, or mechanism. Fill EVERY
field of the structured output: reasoning (brief), independent (true or
false), offending (a list of ids, empty when independent), and note."""


def check_coparents(client, target_id, target_prop, sources,
                   exempt_pairs=frozenset()):
    """One multi-parent target, decided by `majority`. `sources` is
    {node_id: proposition}. Returns None on pass, else a failure dict —
    advisory when the majority did not confirm the flag. `exempt_pairs`
    (frozensets of two source ids) are pairs whose correlation the graph
    itself encodes (see `licensed_coparent_pairs`): the judge is told
    about them, and a dependent vote is counted only for the UNLICENSED
    pairs it names — a vote naming nothing but licensed pairs counts as
    independent. A dependent vote that cannot NAME >= 2
    valid co-parent ids is a misapplication (e.g. flagging the target
    itself) and counts as an independent vote."""
    exempt = {frozenset(p) for p in exempt_pairs}
    lines = ([f'Outcome claim: "{target_prop}"', "",
              "Cause claims (each acts on the outcome):"]
             + [f'  - {nid}: "{p}"' for nid, p in sources.items()])
    if exempt:
        lines += ["", "Pairs ALREADY LINKED by the case's own causal "
                  "structure (one is a cause of the other, or both stem "
                  "from a shared upstream cause) — their correlation is "
                  "modelled and must NOT be reported; judge the other pairs:"]
        lines += [f"  - {a} & {b}" for a, b in
                  sorted(tuple(sorted(p)) for p in exempt)]
    user = "\n".join(lines)

    def _unlicensed(ids):
        """Ids taking part in at least one named pair that is NOT licensed."""
        keep = set()
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if frozenset((a, b)) not in exempt:
                    keep.update((a, b))
        return [i for i in ids if i in keep]

    def _vote(_i):
        v = client.structured(kind="qc_coparents",
                              schema=IndependenceVerdict,
                              system=COPARENT_CHECK_SYSTEM, user=user)
        off = [i for i in v.offending if i in sources]
        off = _unlicensed(off) if exempt else off
        if v.independent or len(off) < 2:
            return None
        return (off, v.note)

    confirmed, _u, raw = majority(_vote, lambda r: {"dependent"} if r else set())
    if raw[0] is None:
        return None
    dep = [r for r in raw if r is not None]
    offending = _agreed_ids([off for off, _ in dep])
    out = {"check": "coparent_gate", "target": target_id,
           "offending": offending,
           "offending_texts": {i: sources[i] for i in offending},
           "votes": {"dependent": len(dep), "independent": len(raw) - len(dep)},
           "note": raw[0][1] or
           "judge found a shared factor between co-parent channels"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"single-judgment flag NOT confirmed ({out['note']}) "
                        f"— advisory only"}
    return {**out, "confirmed": True}


def _agreed_ids(named):
    """`named`: the id lists of the dependent judgments. The ids at least
    two of them named (when they make a pair), else every id any named."""
    if len(named) == 1:
        return sorted(set(named[0]))
    counts = {}
    for ids in named:
        for i in set(ids):
            counts[i] = counts.get(i, 0) + 1
    agreed = sorted(i for i, n in counts.items() if n >= 2)
    return agreed if len(agreed) >= 2 else sorted(counts)


def run_coparent_check(client, graph, glossary, workers, only=None,
                     prime=True):
    jobs = {}
    licensed = licensed_coparent_pairs(graph)
    for t, ss in coparent_sets(graph).items():
        if only is not None and t not in only:
            continue
        if t not in glossary or any(s not in glossary for s in ss):
            continue
        jobs[t] = (lambda t=t, ss=ss, ex=licensed.get(t, set()): run_guarded(
            {"check": "coparent_gate", "target": t, "offending": []},
            lambda: check_coparents(client, t, glossary[t],
                                   {s: glossary[s] for s in ss},
                                   exempt_pairs=ex)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


GATE_FAMILY_SYSTEM = """\
You will be given one causal link from a fictional case — a claim (the
SOURCE, a cause) put forward as acting on an outcome (the TARGET); arrows
run from cause to effect — plus one or more GATE claims. A gate argues
neither for nor against either endpoint: it CHANGES the link itself,
describing a condition under which the cause's influence on the outcome
is switched off, weakened, strengthened or reversed while the gate holds
— each claim below says which.

The case treats the source claim and each gate claim as INDEPENDENT:
learning that one of them holds should not, on its own, change your
expectation that another does. Their only intended connection is the
link — each bears on how the cause's influence on the outcome carries.

SANCTIONED OVERLAP — never report it: a gate acts on ONE specific link
and cannot do so without naming that link's own machinery. Sharing the
link's setting, occasion, arrangement, procedure, or session with the
source claim is the intended design, not a dependence.

The operative test — run it for every pair (the source with each gate,
and gates with each other), with it left UNSETTLED how the link carries
(the case never conditions on that): would learning that one claim
holds, on its own, sharply shift your expectation that the other holds,
through anything BESIDES its bearing on how the link carries? If yes,
NAME the carrier concretely. The shapes this takes:
  - one claim asserts, entails, presupposes, or contradicts the OTHER
    CLAIM'S OWN ASSERTED FACT (not merely its setting): if the gate can
    only be true when the source claim is true (or only when it is
    false), the two rise and fall together;
  - a shared epistemic WARRANT: the same named record, witness, expert,
    or institution's paperwork vouching for both claims' truth;
  - one causal chain or occurrence in the world that makes both claims
    true (or false) together — one claim describes the other's cause,
    mechanism, component, or consequence.

Also check: in the absence of the source claim, the gate ALONE must not
make the cause itself more or less likely to hold. Changing the link
leaves the cause exactly as likely as before; a gate that by itself makes
the cause more (or less) expected is dependent. (The example pair below
is a switch-off gate; the same test applies to a gate that weakens,
strengthens or reverses the link.)
  BAD:  source "the mill's night watch was stood down for the fever
        season" (a cause acting on "the strongroom was entered"); a gate
        "the mill had been shuttered and emptied before the fever
        season." An emptied mill needs no watch — the gate alone already
        makes the stand-down expected. Dependent.
  GOOD: gate "the strongroom corridor lay outside the beat the mill's
        night watch patrolled." Whether the watch was stood down stops
        mattering to an entry, so the link is switched off; the gate says
        nothing about entry itself, and bears not at all on whether the
        watch was stood down. Independent.

A vague "they concern the same event" does not count — the link's own
event IS the shared subject by design. If you cannot name a carrier
other than the link's operation, the family passes.

A failure is a relationship BETWEEN the listed claims: `offending` must
name at least TWO of the listed claim ids.

Fill EVERY field of the structured output: reasoning (brief), independent
(true or false), offending (a list of ids, empty when independent), and
note (one line naming the carrier)."""


def gate_family_system():
    """The gate-family prompt: it covers every effect; the user message
    names each gate's."""
    return GATE_FAMILY_SYSTEM


def check_gate_family(client, edge, src_prop, tgt_prop, sources,
                      effects=None):
    """One gate family — the gated edge's source plus its gate node(s) —
    decided by `majority` (unconfirmed: advisory), as `check_coparents`. `edge` is the (source,
    target) key; `sources` is {node_id: proposition} for the source and
    every gate node; `effects` {gate id: effect} labels 1.x gates by
    what they do (gate_family_system). Returns None on pass, else a
    failure dict. A dependent vote that cannot name >= 2 listed ids is a
    misapplication and counts as an independent vote."""
    s_id = edge[0]
    effects = effects or {}
    user = "\n".join(
        [f'The gated causal link: the claim {src_prop!r} is put '
         f'forward as a cause acting on {tgt_prop!r}.', "",
         "Claims to judge:"]
        + [f'  - {nid}: "{p}"'
           + ("   (the link's source claim — the cause)" if nid == s_id
              else gating.judge_role(effects.get(nid)))
           for nid, p in sources.items()])
    system = gate_family_system()

    def _vote(_i):
        v = client.structured(kind="qc_gate_family",
                              schema=IndependenceVerdict,
                              system=system, user=user)
        off = [i for i in v.offending if i in sources]
        if v.independent or len(off) < 2:
            return None
        return off, v.note

    confirmed, _u, raw = majority(_vote, lambda r: {"dependent"} if r else set())
    if raw[0] is None:
        return None
    dep = [r for r in raw if r is not None]
    offending = _agreed_ids([off for off, _ in dep])
    out = {"check": "gate_family_gate", "edge": list(edge),
           "offending": offending,
           "offending_texts": {i: sources[i] for i in offending},
           "votes": {"dependent": len(dep), "independent": len(raw) - len(dep)},
           "note": raw[0][1] or "judge found the gate node correlated with "
                                "the gated edge's source"}
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"single-judgment flag NOT confirmed ({out['note']}) "
                        f"— advisory only"}
    return {**out, "confirmed": True}


def run_gate_family_check(client, graph, glossary, workers, only=None,
                      prime=True):
    """The judged pass over `gate_families`. Returns (list of edge
    keys checked, failures). `only` restricts to the given (source,
    target) keys."""
    jobs = {}
    for key, ucs in gate_families(graph).items():
        if only is not None and key not in only:
            continue
        s, t = key
        members = [s, *ucs]
        if t not in glossary or any(m not in glossary for m in members):
            continue
        effects = {uc: gating.effect_of(graph, uc, s, t) for uc in ucs}
        jobs[key] = (lambda key=key, members=members, effects=effects: run_guarded(
            {"check": "gate_family_gate", "edge": list(key), "offending": []},
            lambda: check_gate_family(
                client, key, glossary[key[0]], glossary[key[1]],
                {m: glossary[m] for m in members}, effects=effects)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


# The two framings of a judged pair (D-28). Over the full DAG a cause of
# the hypothesis and an effect of it, or two of its effects, are never
# judged (their dependence through the hypothesis is modelled), so a
# candidate pair either shares an outcome both strands act on, or nothing
# joins them at all: two claims the case treats as UNRELATED. Each framing is the pair's relation to
# the case (`_COUPLING_MEET_*`) and the operative test (`_COUPLING_TEST_*`).
_COUPLING_MEET_SHARED = (
    "plus the single claim where those strands meet — the outcome both strands\n"
    "eventually act on, their only intended connection. The case treats the\n"
    "two claims as mutually uninformative except through that meeting claim:\n"
    "revealed on its own, each claim should tell a reader nothing about whether\n"
    "the other holds.")


_COUPLING_TEST_SHARED = (
    "The operative test — run it with the meeting claim left UNSETTLED (the\n"
    "case never conditions on its truth or falsity): would learning that claim\n"
    "A holds, on its own, shift your expectation that claim B does through\n"
    "anything BESIDES the case's own causal channel (A acting on the meeting\n"
    "claim, which B also acts on)? If yes, the pair is coupled by something\n"
    "other than the meeting claim. NAME that carrier concretely.")


_COUPLING_MEET_UNRELATED = (
    "with NO claim joining them: no causal path runs between the two, they\n"
    "share no cause, and neither acts on an outcome the other acts on — the\n"
    "case treats them as UNRELATED. Revealed on its own, each claim should\n"
    "tell a reader nothing about whether the other holds.")


_COUPLING_TEST_UNRELATED = (
    "The operative test: would learning that claim A holds, on its own, shift\n"
    "your expectation that claim B does — through anything at all beyond the\n"
    "case's central question? If yes, the pair is coupled. NAME that carrier\n"
    "concretely.")


_COUPLING_FRAMES = {
    "shared_outcome": (_COUPLING_MEET_SHARED, _COUPLING_TEST_SHARED),
    "unrelated": (_COUPLING_MEET_UNRELATED, _COUPLING_TEST_UNRELATED)}


def coupling_system(relation="shared_outcome"):
    """The coupling check's prompt for a pair's relation: "shared_outcome"
    (the strands meet at a claim both act on) or "unrelated" (nothing
    joins them)."""
    if relation not in _COUPLING_FRAMES:
        raise ValueError(f"unknown pair relation {relation!r}")
    meet, test = _COUPLING_FRAMES[relation]
    return ("You will be given two claims from one fictional case, drawn from two\n"
            "DIFFERENT causal strands (arrows in the case run from cause to effect),\n"
            + meet + "\n\n" + test + """ The shapes
this takes:
  - CONTRADICTION or mutual exclusion: the two claims cannot comfortably
    both hold (or one entails the other cannot), more strongly than the
    meeting claim alone explains.
  - ENTAILMENT or subsumption: one claim is a general statement whose
    scope covers the other, or asserts a fact that arithmetically or
    logically fixes part of the other.
  - SHARED WARRANT across strands: the same named instrument, expert,
    record system, or institution is vouching in both claims — one
    calibration, one insider, one archive vouching twice.
  - ONE ACTOR IN BOTH: the same person, office or body acts in both
    claims — named in one, and in the other acting on something that
    plainly falls within that actor's stated remit (an agent retained for
    "all the firm's shipping", and the bills of lading the other claim's
    cargo travelled on).
  - ONE DECIDES THE OTHER: one claim's fact settles which rule, category
    or standard the other claim's fact falls under, or whether it applies
    at all (a record that a cargo was perishable, and the customs schedule
    the other claim says its duty was charged under).
  - SHARED CONDITION: both claims state or plainly imply one and the
    same occurrence or state — name the words in EACH claim that carry it.
    A condition you must supply yourself to connect them (a prosperous
    year, the size of the population, the state of the local economy) is
    the case's setting, not a carrier.
  - TEMPORAL MECHANISM: both claims report dated events, and the earlier
    one plausibly produces, enables, or constrains the later one — a
    causal path through time the case does not model.

Do NOT report coupling for:
  - tension or support that runs ENTIRELY through the meeting claim (or
    the case's central question): causes for and against one outcome are
    supposed to pull in opposite directions — that connection's only
    carrier is the meeting claim itself, which is the intended design;
  - a shared setting, era, or topic (the case's furniture), or two claims
    that merely involve the same KIND of factor on different facts;
  - two claims using the same general word, scope word or unit ("every",
    "all", a season, a year) about different things: shared wording is not
    shared information;
  - two dated events with no plausible causal or evidential path between
    them — coincidence of era or season is furniture, not a mechanism;
  - generic hypotheticals ("one forger could have faked both") with no
    specific shared actor, instrument, or mechanism.

Then say how far learning that A holds would move a careful reader's
expectation of B through that carrier: "none", "slight" (a reader might
nudge it) or "clear" (a reader would plainly expect B more, or less). Only
a CLEAR shift counts: answer coupled = true only with shift = "clear".

A coupled verdict that cannot name a specific carrier will be discarded —
if you cannot name it, answer coupled = false. Fill EVERY field of the
structured output: reasoning (brief), coupled (true or false), shift
(none, slight or clear), carrier (the named shared thing, empty when not
coupled), and note (one line).""")


COUPLING_CHECK_SYSTEM = coupling_system("shared_outcome")


def check_coupling(client, a_id, a_prop, b_id, b_prop, meet_prop):
    """One cross-strand pair the cluster screen flagged, judged ONCE — the
    screen's flag is the first judgment, this the confirmation
    (`_confirm_screen_flag`). `meet_prop` is the claim
    both strands act on, or None when nothing joins the pair (the
    "unrelated" framing). Returns None on pass, else a failure dict. A
    coupled vote that cannot name a carrier is a misapplication and counts
    as an uncoupled vote, and so does one whose shift is not "clear"."""
    lines = [f'Claim A: "{a_prop}"', f'Claim B: "{b_prop}"', ""]
    if meet_prop:
        lines.append(f'The claim where their strands meet: "{meet_prop}"')
        system = coupling_system("shared_outcome")
    else:
        lines.append("No claim of the case joins these two.")
        system = coupling_system("unrelated")
    user = "\n".join(lines)

    def _vote(_i):
        v = client.structured(kind="qc_coupling", schema=CouplingVerdict,
                              system=system, user=user)
        if (not v.coupled or not (v.carrier or "").strip()
                or (v.shift or "").strip().lower() != "clear"):
            return None
        return (v.carrier.strip(), v.note)

    found = _vote(0)
    if found is None:
        return None
    return {"check": "coupling_gate", "nodes": [a_id, b_id],
            "texts": {a_id: a_prop, b_id: b_prop},
            "carrier": found[0],
            "note": found[1] or f"judge found the pair coupled through "
                                f"{found[0]}"}


STRAND_SCREEN_SYSTEM = """\
You will be given two CLUSTERS of claims from one fictional case, drawn
from two causal strands the case treats as INDEPENDENT (arrows run from
cause to effect), plus the claim where the strands meet — the outcome
both eventually act on. With the meeting claim left UNDECIDED (the case
never conditions on its truth or falsity), the clusters must be mutually
uninformative: learning that any claim in one cluster holds should not
shift your expectation about any claim in the other.

Screen every cross-cluster pair for a violation. The carriers to look
for:
  - a shared WARRANT: the same named record, instrument, institution, or
    person vouching in both clusters;
  - ONE ACTOR'S DISCRETION: both claims read decisions of one person or
    institution — its enforcement actions, accommodations, approvals —
    which all flow from that actor's single underlying assessment;
  - a CAUSAL or ARITHMETIC chain: one claim's fact produces, constrains,
    or is computed from the other's;
  - ONE DECIDES THE OTHER: one claim's fact settles which rule, category
    or standard the other's fact falls under, or whether it applies;
  - a SHARED CONDITION: both claims state or plainly imply one and the
    same occurrence or state — in the words of EACH claim. A condition
    you would supply yourself to connect them (a prosperous year, the size
    of the population, the state of the local economy) is the case's
    setting, not a carrier.
Mere shared setting or subject matter is the case's furniture, and so is
shared wording: the same general word, scope word or unit ("every", "all",
a season, a year) used of different things carries no information. Name
the carrier concretely or do not flag the pair, and flag it only when
learning one claim would CLEARLY move a careful reader's expectation of
the other. This is a SCREEN: flag every
pair you genuinely suspect (each flagged pair gets an independent
confirming judgment afterwards), but a pair whose only connection runs
through the meeting claim itself must not be flagged.

Each claim is tagged with its place relative to the meeting claim:
UPSTREAM (a cause acting on it), DOWNSTREAM (an effect it produces) or
ASIDE (a co-cause of one of its effects, or a side-outcome of one of its
causes — no path through it). Some connections are the case's own
design and must never be flagged: an UPSTREAM claim and a DOWNSTREAM
claim are joined THROUGH the meeting claim (the cause acts on it, it
produces the effect); two DOWNSTREAM claims share it as a common cause;
two UPSTREAM claims connect only by acting on it. Flag only a carrier
BEYOND those designed connections — a shared warrant, one actor's
discretion, a causal or arithmetic chain between the claims' own facts, a
shared condition both claims state or plainly imply.

Return `coupled`: one entry per suspected pair — `a` (a claim id from
the FIRST cluster), `b` (a claim id from the SECOND cluster), and the
`carrier` named in one line. Empty list when the clusters are clean.
Brief reasoning first."""


_SIDE_TAG = {"cause": "UPSTREAM", "effect": "DOWNSTREAM", "aside": "ASIDE"}


def check_strand_pair(client, key, a_props, b_props, meet_prop, hint=None,
                      sides=None):
    """One strand-pair SCREEN (single recall-oriented call — flagged
    pairs are confirmed separately). `key` = (label_a, label_b);
    `a_props`/`b_props` are {node_id: proposition}; `sides` maps node id
    -> "cause" | "effect" | "aside" relative to the meeting claim (see
    `PairGeometry.side`), shown as a tag on each claim. Returns the
    flagged (a, b, carrier) triples, filtered to valid cross-cluster ids."""
    sides = sides or {}

    def _row(nid, p):
        tag = _SIDE_TAG.get(sides.get(nid))
        return f'  - {nid}{f" [{tag}]" if tag else ""}: "{p}"'

    lines = []
    if hint:
        lines += [f"The case's own planner suspected these strands "
                  f"overlap: {hint}", ""]
    lines += [f"FIRST cluster [{key[0]}]:"]
    lines += [_row(nid, p) for nid, p in sorted(a_props.items())]
    lines += ["", f"SECOND cluster [{key[1]}]:"]
    lines += [_row(nid, p) for nid, p in sorted(b_props.items())]
    lines += ["", f'The claim where the strands meet: "{meet_prop}"']
    v = client.structured(kind="qc_cluster", schema=StrandScreen,
                          system=STRAND_SCREEN_SYSTEM,
                          user="\n".join(lines))
    return [(c.a, c.b, c.carrier.strip()) for c in v.coupled
            if c.a in a_props and c.b in b_props and c.carrier.strip()]


def _confirm_screen_flag(client, a, a_prop, b, b_prop, meet_prop):
    """The cluster screen's flag on (a, b) is judgment 1 of `majority`;
    `check_coupling` is judgment 2 and, on a split, 3. Unconfirmed: an
    advisory finding."""
    for i in (1, 2):
        f = check_coupling(client, a, a_prop, b, b_prop, meet_prop)
        if f:
            return {**f, "confirmed": True,
                    "votes": {"coupled": 2, "uncoupled": i - 1}}
    return {"check": "coupling_gate", "nodes": [a, b],
            "texts": {a: a_prop, b: b_prop}, "advisory": True,
            "votes": {"coupled": 1, "uncoupled": 2},
            "note": "the screen's flag was NOT confirmed (two further "
                    "judgments named no carrier) — advisory only"}


def run_cluster_check(client, pairs, glossary, workers, only=None,
                     prime=True, geometry=None):
    """The judged pass over prepared strand pairs. `pairs` is a list of
    {"key": (label_a, label_b), "a": {nid: prop}, "b": {nid: prop},
    "meet": prop, "hint": str|None, "sides": {nid: side}} (built by the
    pipeline from the strand map). Screens run one call per strand pair;
    screen-flagged node pairs are then decided by `majority`, the screen's
    flag being the first judgment (`_confirm_screen_flag`) — unless
    `geometry` (a `PairGeometry`) says the pair's dependence is already
    modelled (a cross-strand edge, a shared
    ancestor such as the hypothesis, co-parents of one target), in which
    case the flag is dropped: the screen saw a designed connection. The
    confirmation is framed by the pair's own meet (the nearest node both
    reach, else "unrelated"), not the strands' meet. A flag on a gate
    strand x its own host branch (`host_pair`) whose host-side claim is
    one of the gated link's two ends (`gated`) is recorded from the screen
    alone, never confirmed or repaired: the gate engages that link's
    mechanism by design, so a rewrite cannot clear it, and the pair is
    owned by the gate-family check (gate against cause) and the gate-alone
    check (gate against outcome); a flag
    on any other host-branch claim is decided like every other flag.
    Returns (list of strand-pair keys checked, coupling-style failures
    carrying a `strands` field)."""
    jobs = {}
    by_key = {}
    for sp in pairs:
        key = tuple(sp["key"])
        if only is not None and key not in only:
            continue
        by_key[key] = sp
        jobs[key] = (lambda sp=sp, key=key: run_guarded(
            {"check": "cluster_gate", "strands": list(key), "nodes": []},
            lambda: check_strand_pair(client, key, sp["a"], sp["b"],
                                      sp["meet"], hint=sp.get("hint"),
                                      sides=sp.get("sides"))))
    res = _pmap(jobs, workers, prime=prime)
    failures, checked = [], []
    flagged = {}
    for key, r in res.items():
        if errors.no_verdict(r):
            if r.get("kind") == "gate_error":
                failures.append(r)
            continue
        checked.append(key)
        for a, b, carrier in (r or []):
            if geometry is not None and geometry.exempt(a, b):
                continue                  # a designed connection, not a leak
            flagged.setdefault((a, b), (key, carrier))
    cjobs = {}
    for (a, b), (key, carrier) in flagged.items():
        sp = by_key[key]
        host_node = a if sp.get("host_side") == "a" else b
        if sp.get("host_pair") and host_node in (sp.get("gated") or ()):
            failures.append({
                "check": "cluster_gate", "strands": list(key),
                "nodes": [a, b], "texts": {a: glossary[a], b: glossary[b]},
                "screen_carrier": carrier, "advisory": True, "host_pair": True,
                "note": f"gate strand x its host branch, on the gated link's "
                        f"end {host_node}: the gate engages that link's "
                        f"mechanism by design — owned by the gate-family and "
                        f"gate-alone checks, not confirmed or repaired"})
            continue
        meet = sp["meet"]
        if geometry is not None:
            m = geometry.meet(a, b)
            meet = glossary.get(m) if m else None
        cjobs[(a, b)] = (lambda a=a, b=b, key=key, meet=meet: run_guarded(
            {"check": "cluster_gate", "strands": list(key),
             "nodes": [a, b]},
            lambda: _confirm_screen_flag(client, a, glossary[a], b,
                                         glossary[b], meet)))
    cres = _pmap(cjobs, workers, prime=False)
    confirmed = []
    for (a, b), f in cres.items():
        if f:
            f["check"] = "cluster_gate"
            f["strands"] = list(flagged[(a, b)][0])
            f.setdefault("screen_carrier", flagged[(a, b)][1])
            (confirmed if f.get("confirmed") else failures).append(f)
    failures += merge_chain_flags(confirmed, geometry)
    return checked, failures


def merge_chain_flags(flags, geometry=None):
    """One condition, one flag: confirmed cross-strand flags that share a
    partner, on one strand pair, whose other claims lie on one chain (one
    an ancestor of the other, `geometry.anc`) are one defect — judged pair
    by pair, a condition is otherwise flagged once per claim along the
    chain. The flag on the most upstream claim stands, naming the others
    (`also_nodes`); the others are dropped. Repairing it changes the strand
    pair's texts, so the pair is screened again and anything still coupled
    is flagged afresh. Without `geometry`, nothing merges."""
    if geometry is None or len(flags) < 2:
        return list(flags)
    anc = geometry.anc

    def depth(f):
        return sum(len(anc.get(n, ())) for n in f["nodes"])

    flags = sorted(flags, key=depth)          # the most upstream first
    out, gone = [], set()
    for i, f in enumerate(flags):
        if i in gone:
            continue
        also, partner = [], None
        for j in range(i + 1, len(flags)):
            g = flags[j]
            if j in gone or set(g["strands"]) != set(f["strands"]):
                continue
            shared = set(f["nodes"]) & set(g["nodes"])
            if len(shared) != 1:
                continue
            (p,) = shared
            x = next(n for n in f["nodes"] if n != p)
            y = next(n for n in g["nodes"] if n != p)
            if x in anc.get(y, ()) or y in anc.get(x, ()):
                also.append(y)
                partner = p
                gone.add(j)
        if also:
            f = {**f, "also_nodes": sorted(also),
                 "note": (f"{f.get('note', '')} (one flag: the same condition was "
                          f"also found between {', '.join(sorted(also))} and "
                          f"{partner})").strip()}
        out.append(f)
    return out
