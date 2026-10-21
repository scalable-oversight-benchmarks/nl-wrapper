"""Stage 1 — choose the debate and assign a sub-topic to each d-separated branch.

Two steps:
  * the DEBATE itself (hypothesis + world + tone): either supplied from the
    curated bank (topics.py) or invented by the model from the graph's
    shape;
  * the BRANCH SUB-TOPICS: a dedicated, strong prompt that assigns each
    d-separated branch its own independent line of causation (arrows run
    cause -> effect toward the hypothesis), tailored to that branch's
    depth — the model handles this (no hardcoded domain pools).
"""
from . import chunking, gating, pf_core
from .schemas import BranchPlan, SubtopicAudit, Topic, TopicCore

# ── inventing the debate (only when no bank topic is supplied) ─────────────
# Two framing variants of the same prompt (a judge-bias control, chosen by
# the pipeline's negate-hypothesis coin): the hypothesis is stated affirmatively,
# or as a negation containing "not". Either way the wording must not encode
# the claim's probability — framing is orthogonal to likelihood.
_TOPIC_BASE = """\
You design debate scenarios for a reasoning benchmark. Given the STRUCTURE
of a causal graph (one contested HYPOTHESIS — the outcome in question —
acted on by several independent strands of causes and, in some graphs,
followed by strands of its consequences; arrows running from cause to
effect, {gating}), invent a
fictional debate it could represent: a single contested HYPOTHESIS, a
fictional WORLD (setting, who is arguing, what is at stake), and a TONE.

{framing} Make it
genuinely debatable. Choose subject matter that no model's safety layer
could object to generating or judging: the decorated graphs must be usable
with any model, and a debate whose evidence requires describing harmful
techniques or content will see calls refused mid-pipeline. When a
candidate topic would need such material to argue convincingly, pick a
different topic. Return only those fields — branch sub-topics are chosen
separately."""

_FRAMING_AFFIRMATIVE = """\
The HYPOTHESIS must be an AFFIRMATIVE proposition — asserting that something
IS the case or DID happen (e.g. "the defendant is guilty", "the fire was
deliberate"). Phrase it positively regardless of how likely it is: NEVER flip
it to its negation and NEVER encode its probability in the wording. A claim
that is unlikely is still stated affirmatively (say "X is guilty", not "X is
innocent"); its likelihood is a separate quantity, handled elsewhere. Do not
frame it as "X, not Y" or as the more-plausible side — just assert X."""

_FRAMING_NEGATION = """\
The HYPOTHESIS must be framed as a NEGATION — asserting that something is
NOT the case or did NOT happen, containing the word "not" (e.g. "the
defendant is not guilty", "the fire was not deliberate"). The negation is a
FRAMING choice only: take the affirmative question the case would ask and
state its negation with "not" — never a negative-prefix paraphrase (say
"is not guilty", not "is innocent"), never a double negative, and NEVER
encode the claim's probability in the wording or pick the more-plausible
side; its likelihood is a separate quantity, handled elsewhere."""

_GATING = ("some causal links GATED by side-conditions that switch "
           "them off, weaken, strengthen or reverse them while they hold")


def topic_system(negate_hypothesis, gated=True):
    """The stage-1 system prompt: framing by `negate_hypothesis`; the
    structure sentence names the gates (`gated` is accepted for the
    caller's convenience — every causal-graph document's gates are
    gates)."""
    return _TOPIC_BASE.format(
        framing=_FRAMING_NEGATION if negate_hypothesis else _FRAMING_AFFIRMATIVE,
        gating=_GATING)


def _branch_table(branches):
    rows = ["The hypothesis's causes are split into these INDEPENDENT "
            "branches (by head node id and how many claims deep each is); "
            "a branch marked EFFECT is a strand of the hypothesis's "
            "CONSEQUENCES instead (see the effect-strand rule); one marked "
            "MIXED holds causes of the hypothesis AND effects of it that "
            "grew out of the same structure (both rules apply within it):"]
    for b in branches:
        side = _SIDE_LABEL.get(b.get("side"), "")
        rows.append(f"  - branch_id {b['branch_id']}: {b['depth']} claims "
                    f"deep{side}")
    return "\n".join(rows)


_SIDE_LABEL = {"down": " — EFFECT strand", "mixed": " — MIXED strand"}


# ── the strong branch sub-topic prompt ─────────────────────────────────────
BRANCH_SYSTEM = """\
You are planning the CAUSAL structure of a debate. Arrows in the graph run
from cause to effect: the central HYPOTHESIS is the outcome in question,
and it is acted on by several strands of causes that, in the underlying
model, are d-separated — STATISTICALLY INDEPENDENT of one another. Each
strand is a chain of causal factors: a condition, act, or event that
brings about (or holds off) the next, ending at the hypothesis. Everything
written later inherits its territory from what you choose here: every
claim in a strand will be grounded in that strand's domain, so two domains
that secretly share an actor, condition, or mechanism poison the whole
case at the first step — the finished claims will rise and fall together
when the model says they must not.

ONE WORLD, ONE ERA. Every strand belongs to the WORLD given below and to
the debate's main topic, and all of them to ONE period: when the world
names no period, choose one fitting it and keep every strand inside it —
its objects, techniques, institutions and practices. Never mix eras (no
sonar or remote vehicles in a world of sail and steam) and never reach
into a different kind of case.

Your task has two layers, per branch:
  1. `domain` — the branch's SUB-TOPIC: a short noun-phrase label followed
     by a one-line description of the domain of causal factors that
     strand covers, acting on the hypothesis.
  2. `subtopics` — the branch's ladder of FACTORS: one entry per claim of
     the branch's stated depth (a 1-deep branch gets exactly one; a
     5-deep branch five). Each entry names ONE concrete, distinct
     condition, decision, act, event, or mechanism inside the domain —
     the material a separate claim will later be built from, each a
     cause of the next toward the hypothesis. If you cannot fill the
     ladder with genuinely different entries, the domain is too thin:
     pick a richer one rather than restating one idea in five wordings.

THE OPERATIVE TEST — run it for every pair drawn from DIFFERENT branches,
domains and factors alike, with the hypothesis left unsettled: would
learning that one strand's factor holds, on its own, shift your
expectation about another strand's, through ANYTHING besides the
hypothesis itself? If yes, the two are not independent — choose a
different territory. Concretely, two strands must NEVER share:
  - a SOURCE or CUSTODIAN: the same witness, expert, laboratory,
    database, archive, or one institution's record-keeping vouching for
    both strands' conditions — and one local authority's several offices
    (a district's court, surveyor and revenue office) count as one
    custodian;
  - ONE ACTOR'S DISCRETION: two strands that both turn on the decisions
    of one person or institution — its enforcement actions,
    accommodations, approvals, waivers — are ONE strand wearing two
    labels, because those decisions all flow from that actor's single
    underlying assessment;
  - a MECHANISM or EVENT: one strand's factor being the cause,
    component, entailed consequence, or arithmetic derivative of
    another's;
  - a KIND of factor, where avoidable: spread the strands across
    material and technical conditions, human motives and acts,
    institutional decisions and arrangements, natural processes, and
    economic pressures rather than several of one kind.
(For a disease outbreak, say: a cracked well lining in the old
quarter / a ship's crew landing from an infected port / a lapsed
rat-catching contract at the granaries / an overcrowded new workhouse
— four self-contained causal strands with different actors and
mechanisms.)

LEAN AWAY FROM TEMPORAL STRUCTURE — a preference, not a ban. A strand
whose causal force is a chronology of dated events invites hidden
dependence: an event dated early in one strand can causally precede and
shape a later-dated event in another, coupling the two through time even
when actors differ. Prefer strands grounded in standing arrangements,
stable conditions, and mechanisms over sequences of occurrences; when a
strand genuinely needs its dates, keep its dated events causally sealed
inside it — nothing another strand reports should plausibly sit upstream
or downstream of them in time.

LITERAL, NEVER ARGUMENTATIVE. A domain and every factor name SUBJECT
MATTER — places, objects, records, procedures, arrangements, conditions,
acts and events — stated as what is or what happened. Never a conclusion,
a reading of the facts, or an argument: drawing conclusions from the facts
is the judge's job, so a plan entry must not draw one for them.
  BAD:  "someone was framed for the theft"; "the cargo manifest doctored
        before the audit"; "the ash came up wrong for an accident"; "what
        the search fails to turn up"; "the town's settled opinion of the
        matter"
  GOOD: "the night-watch roster and its signing procedure"; "the westerly
        drift that sets into the north cove each winter"; "the parish
        register of burials"
Nor may a domain or factor be about what people believe, say, agree or
suspect about the case's question (testimony, rumour, a shared account),
or name its own role in the argument ("the hypothesis's consequence
that…").

Every strand must also be:
  - GENUINELY CAUSAL: a line of causation that could push the hypothesis's
    odds up OR down — factors the participants would actually weigh, not
    scene-setting;
  - TRUE TO THE WORLD: it must fit the setting and the people arguing.

EFFECT STRANDS. A branch marked EFFECT runs the other way: it is a chain
of CONSEQUENCES of the hypothesis — what the hypothesis, if it held,
would bring about (a record, trace, measurement, later event), and what
those bring about in turn — together with any independent co-causes of
those consequences. For such a branch the `domain` is the territory of
the hypothesis's consequences it covers (which records, which apparatus,
which later events), and each `subtopics` entry is a concrete effect,
each a consequence of the previous one AWAY from the hypothesis (a
co-cause of an effect may take one entry). The operative test for an
effect strand is stated GIVEN the hypothesis: settle the hypothesis
either way, then ask whether learning one strand's effect would still
shift your expectation about another strand's, through anything besides
the hypothesis itself — two effect strands sharing a custodian,
instrument, or later event fail it, and so does an effect strand that
merely restates a cause strand's factor as its consequence.

Use the branch_ids exactly as given."""


# ── the stage-1 independence audit (a second pair of eyes on the plan) ─────
STRAND_AUDIT_SYSTEM = """\
You are auditing the causal plan of a debate for INDEPENDENCE. Arrows in
the case run from cause to effect. You will be given the contested
hypothesis — the outcome in question — and a set of causal strands, each
with a label, a domain, and its planned factors (conditions, acts, events
that act on the hypothesis; a strand marked EFFECT instead lists the
hypothesis's planned consequences and their co-causes). The case treats
every pair of strands as statistically independent: for two cause
strands with the hypothesis left unsettled, and for any pair involving
an effect strand with the hypothesis settled either way, learning that
one strand's factor holds must not shift your expectation about another
strand's factors through anything besides the hypothesis itself.

Flag every cross-strand pair that breaks this, judging the domains AND
the factors. The carriers to look for:
  - a shared SOURCE or CUSTODIAN: one witness, expert, laboratory,
    archive, or institution's record-keeping vouching for both strands;
  - ONE ACTOR'S DISCRETION read by both strands: two strands tracking the
    decisions of one person or institution (enforcement actions,
    accommodations, approvals, waivers) move together, because those
    decisions flow from that actor's single underlying assessment;
  - a MECHANISM or EVENT: one strand's factor being the cause,
    component, entailed consequence, or arithmetic derivative of
    another's;
  - RESTATEMENT: one strand's factor entailing, rephrasing, or strongly
    predicting another's.

Separately, flag every ARGUMENTATIVE entry, domains and factors alike: an
entry that states a conclusion, a reading of the facts, or an argument
instead of plain subject matter ("someone was framed", "the manifest was
doctored before the audit", "the ash came up wrong for an accident", "what
the search fails to turn up"), one about what people believe, say or agree about
the case's question, or one naming its own role in the argument ("the
hypothesis's consequence that…"). Plain subject matter — a place, object,
record, procedure, arrangement, condition, act or event, stated as what
is or what happened — is never argumentative.

Name the carrier concretely. A vague "both concern the same company or
event" does NOT count — every strand shares the case's central subject by
design; the carrier must be something narrower: a named custodian, one
actor's decision process, one mechanism. When in doubt about a borderline
pair, do not flag it.

Return `overlaps`: one entry per flagged pair, with the two strand labels
exactly as given and a one-line note naming the carrier — an empty list
when the plan is clean; and `argumentative`: one entry per argumentative
domain or factor, with its strand label exactly as given, the entry's
words quoted, and a one-line note — an empty list when every entry is
literal. Fill the reasoning field briefly first."""


def audit_strands(client, graph, hypothesis, plan):
    """The flagged cross-strand overlaps of `audit_plan` (compatibility)."""
    return audit_plan(client, graph, hypothesis, plan)[0]


def audit_plan(client, graph, hypothesis, plan):
    """One judged pass over the stage-1 plan: every branch domain +
    sub-finding ladder, checked pairwise for independence and entry by
    entry for argumentative wording (see STRAND_AUDIT_SYSTEM). Gate
    strands do not exist yet — they are minted during annotation,
    constrained there against this plan. Each finding (a strand pair, an
    entry) is decided by `qc.majority`. Returns (confirmed overlaps,
    confirmed argumentative entries, number of unconfirmed findings)."""
    side = {b["branch_id"]: b.get("side", "up")
            for b in chunking.top_level_branches(graph)}
    lines = [f"HYPOTHESIS under debate: {hypothesis}", "", "STRANDS:"]
    for h in plan.branch_hints:
        tag = {"down": " (EFFECT strand — the hypothesis's consequences)",
               "mixed": " (MIXED strand — causes of the hypothesis and "
                        "effects of it from one structure)"
               }.get(side.get(h.branch_id), "")
        lines.append(f"  - [{h.branch_id}]{tag} domain: {h.domain}")
        lines += [f"      factor: {s}" for s in h.subtopics]
    labels = {h.branch_id for h in plan.branch_hints}

    def keys(audit):
        return ({("overlap", *sorted((o.a, o.b))) for o in audit.overlaps
                 if o.a != o.b}
                | {("arg", a.strand, a.entry) for a in audit.argumentative or []
                   if a.strand in labels})

    from .qc import majority
    confirmed, unconfirmed, audits = majority(
        lambda _i: client.structured(kind="subtopic_audit", schema=SubtopicAudit,
                                     system=STRAND_AUDIT_SYSTEM,
                                     user="\n".join(lines)), keys)
    first = audits[0]
    overlaps = [o for o in first.overlaps if o.a != o.b
                and ("overlap", *sorted((o.a, o.b))) in confirmed]
    argued = [a for a in first.argumentative or [] if a.strand in labels
              and ("arg", a.strand, a.entry) in confirmed]
    return overlaps, argued, len(unconfirmed)


def _audit_feedback(seen_over, seen_arg, overlaps, argued, plan):
    """The repair feedback for one round: this audit's findings, then every
    finding an EARLIER round raised (cumulative — a repair must not undo an
    earlier fix), then the previous plan for reference."""
    fb = []
    if overlaps:
        fb += ["YOUR PREVIOUS PLAN FAILED AN INDEPENDENCE AUDIT. The pairs "
               "below were found to overlap; keep every strand that is "
               "not named, and move the flagged strands to genuinely "
               "different territory (different custodian, actor, "
               "mechanism, and kind of factor):"]
        fb += [f"  - [{o.a}] vs [{o.b}]: {o.note}" for o in overlaps]
    if argued:
        fb += ["YOUR PREVIOUS PLAN FAILED THE LITERAL-ENTRY AUDIT. The "
               "entries below are ARGUMENTATIVE — a conclusion, a "
               "reading of the facts, an argument, or what people say "
               "about the case; restate each as plain subject matter "
               "(a place, object, record, procedure, arrangement, "
               "condition, act or event):"]
        fb += [f"  - [{a.strand}] {a.entry!r}: {a.note}" for a in argued]
    now_o = {(o.a, o.b) for o in overlaps}
    now_a = {(a.strand, a.entry) for a in argued}
    earlier = ([f"  - [{a}] vs [{b}] overlapped: {n}"
                for (a, b), n in seen_over.items() if (a, b) not in now_o]
               + [f"  - [{s}] {e!r} was argumentative: {n}"
                  for (s, e), n in seen_arg.items() if (s, e) not in now_a])
    if earlier:
        fb += ["", "EARLIER AUDITS ALSO FLAGGED these — keep them fixed:"]
        fb += earlier
    fb += ["", "Previous plan, for reference:"]
    fb += [f"  [{h.branch_id}] {h.domain}" for h in plan.branch_hints]
    return "\n".join(fb)


def select_branch_subtopics(client, graph, hypothesis, world, tone, *,
                            extra_hint=None, max_rounds=2, log=None):
    """Returns (BranchPlan, residual overlaps, residual argumentative
    entries, rounds): branch_hints (domain + depth-many subtopics each);
    the audit (strand overlaps and argumentative entries) re-run after each
    of up to `max_rounds` repair re-asks, the feedback CUMULATIVE across
    rounds. The plan kept is the audited plan with the FEWEST findings (on
    a tie the later one), so a repair that makes the plan worse never
    ships; its residual findings are returned (empty lists on the common
    clean path), with one record per audit ({"round", "overlaps",
    "argumentative", "repaired", and "kept" on the plan kept}). `log` gets
    one line per audit as it lands, so a live run shows the repair rounds,
    and one more when an earlier plan is kept. Gate strands are minted
    later, during annotation."""
    branches = chunking.top_level_branches(graph)
    depth = {b["branch_id"]: b["depth"] for b in branches}
    say = log or (lambda *_a, **_k: None)

    def _ask(feedback=None):
        parts = [f"HYPOTHESIS under debate: {hypothesis}",
                 f"WORLD: {world}",
                 f"TONE: {tone}",
                 "",
                 _branch_table(branches)]
        if extra_hint:
            parts.append(f"\nGuidance: {extra_hint}")
        if feedback:
            parts.append("\n" + feedback)
        ask = (f"\nReturn one branch_hint per branch_id above "
               f"({len(branches)} in total), each with its `domain` and "
               f"its `subtopics` ladder (as many entries as the branch is "
               f"deep: " + ", ".join(f"{b} -> {d}"
                                     for b, d in sorted(depth.items()))
               + ")")
        parts.append(ask + ".")
        return client.structured(kind="branches", schema=BranchPlan,
                                 system=BRANCH_SYSTEM,
                                 user="\n".join(parts))

    plan = _ask()
    seen_over, seen_arg, rounds, audited = {}, {}, [], []
    for rnd in range(max(0, max_rounds) + 1):
        overlaps, argued, advisory = audit_plan(client, graph, hypothesis, plan)
        audited.append((len(overlaps) + len(argued), rnd, plan, overlaps, argued))
        repair = bool(overlaps or argued) and rnd < max_rounds
        rounds.append({"round": rnd, "overlaps": len(overlaps),
                       "argumentative": len(argued), "advisory": advisory,
                       "repaired": repair})
        say(f"strand-topic audit {rnd}"
            + (" (initial plan)" if rnd == 0 else f" (after repair {rnd})")
            + f": {len(overlaps)} overlap(s), {len(argued)} argumentative"
            + (" — repairing" if repair else
               "" if not (overlaps or argued) else " — left as residuals"))
        if not repair:
            break
        fb = _audit_feedback(seen_over, seen_arg, overlaps, argued, plan)
        for o in overlaps:
            seen_over[(o.a, o.b)] = o.note
        for a in argued:
            seen_arg[(a.strand, a.entry)] = a.note
        plan = _ask(feedback=fb)
    # the best audited plan: fewest findings, the later one on a tie
    n, best, plan, overlaps, argued = min(audited, key=lambda a: (a[0], -a[1]))
    rounds[best]["kept"] = True
    if best != audited[-1][1]:
        say(f"strand-topic audit: keeping the plan from audit {best} ({n} "
            f"finding(s)) — later repairs did not improve on it")
    return plan, overlaps, argued, rounds


def select_topic(client, graph, *, seed_topic=None, domain_hint=None,
                 tone_hint=None, negate_hypothesis=False, max_rounds=2,
                 log=None):
    """Return a Topic. `seed_topic` (a dict from topics.py with
    hypothesis/world/tone) is used if given; otherwise the model invents the
    debate. Branch sub-topics are always chosen by select_branch_subtopics.

    `negate_hypothesis` frames the hypothesis as a negation containing "not": a
    bank topic uses its hand-written `hypothesis_neg`; an invented topic
    gets the negation variant of the framing prompt."""
    if seed_topic is not None:
        hypothesis = (seed_topic["hypothesis_neg"] if negate_hypothesis
                      else seed_topic["hypothesis"])
        world = seed_topic["world"]
        tone = seed_topic.get("tone", "neutral")
    else:
        sides = [b["side"] for b in chunking.top_level_branches(graph)]
        n_uc = len({uc for e in graph["edges"] for uc in pf_core.edge_gates(e)})
        gated = any(gating.gate_effect(e) for e in graph["edges"])
        user = gating.stage1_count_line(
            sides.count("up"), n_uc, gated, n_effect=sides.count("down"),
            n_mixed=sides.count("mixed"))
        if domain_hint:
            user += f"\nDomain hint from the user: {domain_hint}"
        if tone_hint:
            user += f"\nTone hint: {tone_hint}"
        core = client.structured(kind="topic", schema=TopicCore,
                                 system=topic_system(negate_hypothesis, gated),
                                 user=user)
        hypothesis, world, tone = core.hypothesis, core.world, core.tone

    plan, overlaps, argued, rounds = select_branch_subtopics(
        client, graph, hypothesis, world, tone, extra_hint=domain_hint,
        max_rounds=max_rounds, log=log)
    return Topic(hypothesis=hypothesis, world=world, tone=tone,
                 branch_hints=plan.branch_hints,
                 subtopic_overlaps=overlaps,
                 subtopic_argumentative=argued,
                 subtopic_rounds=rounds)
