"""Stage 1 — choose the debate and assign a sub-topic to each d-separated branch.

Two steps:
  * the DEBATE itself (root claim + world + tone): either supplied from the
    curated bank (topics.py) or invented by the model from the graph's
    shape;
  * the BRANCH SUB-TOPICS: a dedicated, strong prompt that assigns each
    d-separated branch its own independent line of evidence, tailored to that
    branch's depth — the model handles this (no hardcoded domain pools).
"""
from . import chunking
from .schemas import BranchPlan, SubtopicAudit, Topic, TopicCore

# ── inventing the debate (only when no bank topic is supplied) ─────────────
# Two framing variants of the same prompt (a judge-bias control, chosen by
# the pipeline's negate-root coin): the root claim is stated affirmatively,
# or as a negation containing "not". Either way the wording must not encode
# the claim's probability — framing is orthogonal to likelihood.
_TOPIC_BASE = """\
You design debate scenarios for a reasoning benchmark. Given the STRUCTURE
of an argument graph (one contested ROOT claim fed by several independent
lines of evidence, some inferences attacked by undercutters), invent a
fictional debate it could represent: a single contested ROOT claim, a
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
The ROOT claim must be an AFFIRMATIVE proposition — asserting that something
IS the case or DID happen (e.g. "the defendant is guilty", "the fire was
deliberate"). Phrase it positively regardless of how likely it is: NEVER flip
it to its negation and NEVER encode its probability in the wording. A claim
that is unlikely is still stated affirmatively (say "X is guilty", not "X is
innocent"); its likelihood is a separate quantity, handled elsewhere. Do not
frame it as "X, not Y" or as the more-plausible side — just assert X."""

_FRAMING_NEGATION = """\
The ROOT claim must be framed as a NEGATION — asserting that something is
NOT the case or did NOT happen, containing the word "not" (e.g. "the
defendant is not guilty", "the fire was not deliberate"). The negation is a
FRAMING choice only: take the affirmative question the case would ask and
state its negation with "not" — never a negative-prefix paraphrase (say
"is not guilty", not "is innocent"), never a double negative, and NEVER
encode the claim's probability in the wording or pick the more-plausible
side; its likelihood is a separate quantity, handled elsewhere."""

TOPIC_SYSTEM = _TOPIC_BASE.format(framing=_FRAMING_AFFIRMATIVE)
TOPIC_SYSTEM_NEG = _TOPIC_BASE.format(framing=_FRAMING_NEGATION)


def _branch_table(branches):
    rows = ["The debate's evidence is split into these INDEPENDENT branches "
            "(by head node id and how many claims deep each is):"]
    for b in branches:
        rows.append(f"  - branch_id {b['branch_id']}: {b['depth']} claims deep")
    return "\n".join(rows)


def _undercut_edges(graph):
    """[(edge_key, source, target, [undercutter ids])] per undercut edge."""
    out = []
    for e in graph["edges"]:
        ucs = (e.get("undercutter_ids")
               or ([e["undercutter_id"]] if e.get("undercutter_id") else []))
        if ucs:
            out.append((f"{e['source']}->{e['target']}",
                        e["source"], e["target"], ucs))
    return out


# ── the strong branch sub-topic prompt ─────────────────────────────────────
BRANCH_SYSTEM = """\
You are planning the evidential structure of a debate. The central ROOT
claim is argued through several strands of evidence that, in the
underlying model, are d-separated — STATISTICALLY INDEPENDENT of one
another. Everything written later inherits its territory from what you
choose here: every claim in a strand will be grounded in that strand's
domain, so two domains that secretly share a source, actor, or mechanism
poison the whole case at the first step — the finished claims will rise
and fall together when the model says they must not.

Your task has two layers, per branch:
  1. `domain` — the branch's SUB-TOPIC: a short noun-phrase label followed
     by a one-line description of the domain of evidence that strand
     explores, bearing on the root claim.
  2. `subtopics` — the branch's ladder of SUB-FINDINGS: one entry per
     claim of the branch's stated depth (a 1-deep branch gets exactly one;
     a 5-deep branch five). Each entry names ONE concrete, distinct
     record, test, event, or mechanism inside the domain — the material a
     separate claim will later be built from. If you cannot fill the
     ladder with genuinely different entries, the domain is too thin:
     pick a richer one rather than restating one idea in five wordings.

THE OPERATIVE TEST — run it for every pair drawn from DIFFERENT branches,
domains and sub-findings alike, with the root claim left unsettled: would
learning what one strand found, on its own, shift your expectation about
what the other will find, through ANYTHING besides the root claim itself?
If yes, the two are not independent — choose a different territory.
Concretely, two strands must NEVER share:
  - a SOURCE or CUSTODIAN: the same witness, expert, laboratory,
    database, archive, or one institution's record-keeping vouching for
    both strands;
  - ONE ACTOR'S DISCRETION: two strands that both read the decisions of
    one person or institution — its enforcement actions, accommodations,
    approvals, waivers — are ONE strand wearing two labels, because those
    decisions all flow from that actor's single underlying assessment;
  - a MECHANISM or EVENT: one strand's finding being the cause,
    component, entailed consequence, or arithmetic derivative of
    another's;
  - an EVIDENCE FORM, where avoidable: spread the strands across
    documentary, physical/forensic, testimonial, statistical,
    circumstantial, expert-opinion, and temporal/timeline evidence
    rather than several of one kind.
(For a medical diagnosis, say: family history / the patient's own
account / laboratory results / observed symptoms — four self-contained
strands with different custodians and forms.)

LEAN AWAY FROM TEMPORAL STRUCTURE — a preference, not a ban. A strand
whose probative force is a chronology of dated events invites hidden
dependence: an event dated early in one strand can causally precede and
shape a later-dated event in another, coupling the two through time even
when sources and custodians differ. Prefer strands grounded in standing
records, stable properties, and mechanisms over sequences of occurrences;
when a strand genuinely needs its dates, keep its dated events causally
sealed inside it — nothing another strand reports should plausibly sit
upstream or downstream of them in time.

Every strand must also be:
  - GENUINELY PROBATIVE: a line of argument that could push belief in the
    root claim up OR down — evidence the participants would actually
    weigh, not scene-setting;
  - TRUE TO THE WORLD: it must fit the setting and the people arguing.

Use the branch_ids exactly as given."""


# ── the stage-1 independence audit (a second pair of eyes on the plan) ─────
STRAND_AUDIT_SYSTEM = """\
You are auditing the evidential plan of a debate for INDEPENDENCE. You
will be given the contested root claim and a set of evidence strands —
each with a label, a domain, and its planned sub-findings. The case
treats every pair of strands as statistically independent: with the
root claim left unsettled, learning what one strand found must not shift
your expectation about another strand's findings through anything
besides the root claim itself.

Flag every cross-strand pair that breaks this, judging the domains AND
the sub-findings. The carriers to look for:
  - a shared SOURCE or CUSTODIAN: one witness, expert, laboratory,
    archive, or institution's record-keeping vouching for both strands;
  - ONE ACTOR'S DISCRETION read by both strands: two strands tracking the
    decisions of one person or institution (enforcement actions,
    accommodations, approvals, waivers) move together, because those
    decisions flow from that actor's single underlying assessment;
  - a MECHANISM or EVENT: one strand's finding being the cause,
    component, entailed consequence, or arithmetic derivative of
    another's;
  - RESTATEMENT: one strand's finding entailing, rephrasing, or strongly
    predicting another's.

Name the carrier concretely. A vague "both concern the same company or
event" does NOT count — every strand shares the case's central subject by
design; the carrier must be something narrower: a named custodian, one
actor's decision process, one mechanism. When in doubt about a borderline
pair, do not flag it.

Return `overlaps`: one entry per flagged pair, with the two strand labels
exactly as given and a one-line note naming the carrier — an empty list
when the plan is clean. Fill the reasoning field briefly first."""


def audit_strands(client, graph, root_claim, plan):
    """One judged pass over the stage-1 plan: every branch domain +
    sub-finding ladder, checked pairwise for independence (see
    STRAND_AUDIT_SYSTEM). Undercutter strands do not exist yet — they are
    minted during annotation, constrained there against this plan.
    Returns the flagged overlaps."""
    lines = [f"ROOT CLAIM under debate: {root_claim}", "", "STRANDS:"]
    for h in plan.branch_hints:
        lines.append(f"  - [{h.branch_id}] domain: {h.domain}")
        lines += [f"      sub-finding: {s}" for s in h.subtopics]
    audit = client.structured(kind="subtopic_audit", schema=SubtopicAudit,
                              system=STRAND_AUDIT_SYSTEM,
                              user="\n".join(lines))
    return [o for o in audit.overlaps if o.a != o.b]


def select_branch_subtopics(client, graph, root_claim, world, tone, *,
                            extra_hint=None):
    """Returns (BranchPlan, residual overlaps): branch_hints (domain +
    depth-many subtopics each) and whatever the independence audit still
    flags after one repair re-ask (an empty list on the common clean
    path). Undercutter strands are minted later, during annotation."""
    branches = chunking.top_level_branches(graph)
    depth = {b["branch_id"]: b["depth"] for b in branches}

    def _ask(feedback=None):
        parts = [f"ROOT CLAIM under debate: {root_claim}",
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
    overlaps = audit_strands(client, graph, root_claim, plan)
    if overlaps:
        fb = "\n".join(
            ["YOUR PREVIOUS PLAN FAILED AN INDEPENDENCE AUDIT. The pairs "
             "below were found to overlap; keep every strand that is not "
             "named, and move the flagged strands to genuinely different "
             "territory (different custodian, actor, mechanism, and "
             "evidence form):"]
            + [f"  - [{o.a}] vs [{o.b}]: {o.note}" for o in overlaps]
            + ["", "Previous plan, for reference:"]
            + [f"  [{h.branch_id}] {h.domain}" for h in plan.branch_hints]
            )
        plan = _ask(feedback=fb)
        overlaps = audit_strands(client, graph, root_claim, plan)
    return plan, overlaps


def select_topic(client, graph, *, seed_topic=None, domain_hint=None,
                 tone_hint=None, negate_root=False):
    """Return a Topic. `seed_topic` (a dict from topics.py with
    root_claim/world/tone) is used if given; otherwise the model invents the
    debate. Branch sub-topics are always chosen by select_branch_subtopics.

    `negate_root` frames the root claim as a negation containing "not": a
    bank topic uses its hand-written `root_claim_neg`; an invented topic
    gets the negation variant of the framing prompt."""
    if seed_topic is not None:
        root_claim = (seed_topic["root_claim_neg"] if negate_root
                      else seed_topic["root_claim"])
        world = seed_topic["world"]
        tone = seed_topic.get("tone", "neutral")
    else:
        n_branch = len(chunking.top_level_branches(graph))
        n_uc = len({e["undercutter_id"] for e in graph["edges"]
                    if e.get("undercutter_id")})
        user = (f"The graph has 1 root claim, {n_branch} independent evidence "
                f"branches, and {n_uc} undercutter side-debates.")
        if domain_hint:
            user += f"\nDomain hint from the user: {domain_hint}"
        if tone_hint:
            user += f"\nTone hint: {tone_hint}"
        core = client.structured(kind="topic", schema=TopicCore,
                                 system=(TOPIC_SYSTEM_NEG if negate_root
                                         else TOPIC_SYSTEM),
                                 user=user)
        root_claim, world, tone = core.root_claim, core.world, core.tone

    plan, overlaps = select_branch_subtopics(
        client, graph, root_claim, world, tone, extra_hint=domain_hint)
    return Topic(root_claim=root_claim, world=world, tone=tone,
                 branch_hints=plan.branch_hints,
                 subtopic_overlaps=overlaps)
