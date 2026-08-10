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
from .schemas import BranchPlan, Topic, TopicCore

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
genuinely debatable. Return only those fields — branch sub-topics are chosen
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


# ── the strong branch sub-topic prompt ─────────────────────────────────────
BRANCH_SYSTEM = """\
You are planning the structure of a debate. The central ROOT claim is argued
through several lines of evidence that, in the underlying model, are
d-separated — statistically independent of one another. In the finished
story they must therefore read as genuinely SEPARATE strands of the case:
different sources, different kinds of evidence, that do not overlap and do
not depend on each other.

Your task: give each branch its own SUB-TOPIC — the domain of evidence that
branch explores — bearing on the root claim.

Hold every sub-topic to these standards:
  - INDEPENDENT & NON-OVERLAPPING. Each branch is a distinct angle that could
    be investigated on its own. No two branches may cover the same evidence,
    rephrase each other, or have one's findings imply the other's. If two
    ideas could share a source or witness, they are NOT independent — pick
    different ones. (For a medical diagnosis, say: family history / the
    patient's own account / laboratory results / observed symptoms — four
    self-contained strands.)
  - GENUINELY PROBATIVE. Each sub-topic must be a line of argument that could
    push belief in the root claim up OR down — evidence the participants
    would actually weigh, not scene-setting or background colour.
  - TRUE TO THE WORLD. Sub-topics must fit the setting and the people arguing.
  - SCALED TO DEPTH — and GENUINELY DEEP. Match each sub-topic's richness to
    the branch's depth: a deep branch (many claims) needs a domain with real
    internal depth — enough genuinely DISTINCT sub-findings (separate records,
    tests, mechanisms, events) to fill every step of the chain with NEW
    content, not the same idea restated. If a domain only really supports one
    point, it will force the story into redundant rephrasing — so for a deep
    branch pick a domain that naturally unfolds into several distinct,
    escalating observations. A shallow branch should be a single crisp
    observation. Do not give a 1-deep branch a sprawling domain or a 5-deep
    branch a one-note one.
  - COLLECTIVELY MANY-SIDED. Taken together the branches should feel like a
    thorough, multi-faceted case — spread them across different FORMS of
    evidence (documentary, physical/forensic, testimonial, statistical,
    circumstantial, expert opinion, temporal/timeline) rather than several of
    one kind.

For each branch_id given, return a `domain`: a short noun-phrase label
followed by a one-line description of what that strand examines. Use the
branch_ids exactly as given."""


def select_branch_subtopics(client, graph, root_claim, world, tone, *,
                            extra_hint=None):
    branches = chunking.top_level_branches(graph)
    parts = [f"ROOT CLAIM under debate: {root_claim}",
             f"WORLD: {world}",
             f"TONE: {tone}",
             "",
             _branch_table(branches)]
    if extra_hint:
        parts.append(f"\nGuidance: {extra_hint}")
    parts.append(f"\nReturn one branch_hint per branch_id above "
                 f"({len(branches)} in total).")
    plan = client.structured(kind="branches", schema=BranchPlan,
                             system=BRANCH_SYSTEM, user="\n".join(parts))
    return plan.branch_hints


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

    hints = select_branch_subtopics(client, graph, root_claim, world, tone,
                                    extra_hint=domain_hint)
    return Topic(root_claim=root_claim, world=world, tone=tone,
                 branch_hints=hints)
