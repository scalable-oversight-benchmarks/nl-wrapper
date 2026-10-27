"""Stage 1 — choose the debate and plan the case as a whole.

Two steps:
  * the DEBATE itself (hypothesis + world + tone): either supplied from the
    curated bank (topics.py) or invented by the model from the graph's
    shape;
  * the PLAN: one call writes every strand's territory and one entry per
    slot — gate strands included — against the graph's slot sketch
    (slots.sketch); the plan check (per-slot isolation calls in parallel
    beside one holistic audit) feeds whole-plan rewrites; findings still
    open become per-slot notes for the claim writer.
"""
from . import chunking, gating, pf_core, slots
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
different topic. Return only those fields — the case's strands are
planned separately."""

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


# ── the holistic stage-1 plan (2026-10-27) ─────────────────────────────────
# One call writes the whole plan against the graph's SLOT SKETCH
# (slots.sketch): every strand's territory and one entry per slot, gate
# strands included. The PLAN CHECK then judges it — one isolation call per
# slot (qc.run_plan_isolation, all in parallel) beside one holistic audit
# of the plan's shape — and one call REPLANS the whole plan with the full
# previous plan and every finding in view. Up to the planning round cap;
# the plan with the fewest findings is kept; what is still open becomes
# per-slot PLAN NOTES for the claim writer.

BRANCH_SYSTEM = """\
You are planning a debate's case AS A WHOLE, before any claim is written.
The case is a CAUSAL graph: arrows run from cause to effect, the
HYPOTHESIS is the outcome in question, and its causes and consequences are
grouped into STRANDS that the case's underlying probability model treats as
STATISTICALLY INDEPENDENT of one another except through the hypothesis.
You are given every SLOT of the case — one per claim — by strand, with
how each is linked: what brings it about, what it brings about,
definitions, gates, and what it must tell a reader NOTHING about once its
own causes are known. Everything written later grows from your plan: a
claim is written in its slot's realm, so two entries that share an actor,
object, record or mechanism the sketch does not draw will become claims
that rise and fall together when the probability model says they must
not.

Your task:
  1. For every strand, a `domain` — its TERRITORY: a short noun-phrase
     label and a one-line description of the subject matter its slots draw
     on.
  2. For every slot of the strand, an `entry` — the subject matter its
     claim will be written from: one concrete place, object, record,
     procedure, arrangement, condition, act or event, in one line.
  3. For every GATE STRAND, its `gate_domain` (territory) and its slots'
     entries, the same way.

ONE WORLD, ONE ERA. Every strand belongs to the WORLD given below and to
the debate's main topic, and all of them to ONE period: when the world
names no period, choose one fitting it and keep every strand inside it —
its objects, techniques, institutions and practices. Never mix eras (no
sonar or remote vehicles in a world of sail and steam) and never reach
into a different kind of case.

THE SKETCH'S INDEPENDENCE IS THE PLAN'S JOB. For each slot, "tells nothing
about X" means: once its causes are known either way, learning that its
claim holds must not change a reader's expectation about X's claim — no
shared person, office, object, record, instrument or event, and no cause or
consequence relation the sketch does not draw. Strands meet ONLY at the
hypothesis (a gate strand also meets the one link it gates): two strands
must never share a source or custodian (one local
authority's several offices count as one), ONE ACTOR'S DISCRETION (two
strands turning on one person's or institution's decisions are one strand
wearing two labels), a mechanism or event, or — where avoidable — a kind of
factor (spread strands across material and technical conditions, human
motives and acts, institutional arrangements, natural processes and
economic pressures).

BUILD ALONG THE LINKS, NOT A STORY. An entry may build on the slots the
sketch links it to — its causes and its effects — and on no other. Never
narrate a strand as one sequence ("the bill taken to answer that call",
"the tissues taken off those same leaves"): a slot the sketch does not link
must not need, name or point at another's subject.

SEPARATE CHANNELS. The causes of one slot come from DIFFERENT objects,
actors or institutions; two effects of one slot are separate consequences
reached through separate channels — different records, apparatus, people.

ONE OBJECT IS ONE STATE. Successive states or readings of one object, body
or system (one ship's trim, ballast, roll and discharge; one book's paper,
ink and binding) inform each other whatever the sketch says. An effect
strand spreads across different records, apparatus, people and later
events; slots that must be independent never read one object. This holds
for the QUESTION'S OWN OBJECT too — the disputed document, quantity, sum,
body or site: it is the case's centre, not a strand's territory. No strand
is built from readings of it; where the hypothesis brings several slots
about, each reads a DIFFERENT instrument, record or person, and at most one
reads the disputed object itself.

THROUGH THE PARENT, THROUGH THE CHILD. A slot the sketch reaches through
another bears on the hypothesis only through it. Downstream: an effect's
entry is a consequence of its own causes, never a free-standing finding
that reads as a verdict on the hypothesis. Upstream: a cause two or more
steps from the hypothesis is a DIFFERENT KIND of factor from the slot it
brings about — rules that shape who keeps a book, not a second form of
opportunity; a lender's terms that drive the payments, not another sign of
debt — so that once its child is known it says nothing more.

MOTIVE, OPPORTUNITY AND PAYOFF ARE CAUSES' MATERIAL. Whatever gives
someone a reason, a chance or a gain to bring the hypothesis about belongs
ONLY to the cause slots that bring the hypothesis about directly. Slots
further up shape those slots without carrying motive, opportunity or payoff
of their own; effect slots and gate strands carry none — a gate on a
payment's link is about how the payment is reckoned, never about what a
false figure would gain.

GATES. A gate strand is about HOW its link operates — a condition under
which the cause acts differently on the outcome, as the sketch says
(switched off, weakened, strengthened or reversed) — drawn through a
channel separate from every strand: procedural, technical or third-party
conditions; never another state of an object a strand is about, never a
discretionary act by an actor any strand reads. It may name the gated link's
own arrangements, institutions or apparatus with the names the link's ends
use, and it argues neither for nor against either end.

LEAN AWAY FROM TEMPORAL STRUCTURE — a preference, not a ban. Prefer
standing arrangements, stable conditions and mechanisms over chronologies
of dated events; a dated event in one strand must not plausibly sit up- or
downstream of another strand's.

LITERAL, NEVER ARGUMENTATIVE. Territories and entries name SUBJECT MATTER
— places, objects, records, procedures, arrangements, conditions, acts and
events — stated as what is or what happened, never a conclusion, a reading
of the facts or an argument ("someone was framed", "the manifest doctored
before the audit", "the ash came up wrong for an accident"), never what
people believe, say or agree about the question, never the entry's own role
in the argument.

ENTRIES ARE MATERIAL, NOT CLAIMS. The claim writer turns each entry into a
claim under its own rules; keep each entry to one line of subject matter.

EFFECT strands run away from the hypothesis: each entry is a consequence
its causes bring about (a record, trace, measurement, later event), or an
independent co-cause of one.

Use the strand labels and slot ids exactly as given: every slot gets
exactly one entry."""


STRAND_AUDIT_SYSTEM = """\
You are auditing the PLAN of a debate's case as a whole, before any claim
is written. You are given the question in dispute, the case's SLOTS by
strand (how each is linked) and the plan: each strand's territory and one
entry per slot, gate strands included. Whether two entries inform each
other is checked elsewhere, entry by entry; your job is the plan's SHAPE:

1. ARGUMENTATIVE entries: a territory or entry that states a conclusion, a
   reading of the facts or an argument instead of plain subject matter
   ("someone was framed", "the manifest was doctored before the audit",
   "the ash came up wrong for an accident", "what the search fails to turn
   up"), one about what people believe, say or agree about the question in
   dispute, or one naming its own role in the argument. Plain subject
   matter — a place, object, record, procedure, arrangement, condition, act
   or event, stated as what is or what happened — is never argumentative.
2. ONE-OBJECT strands: a strand whose entries are successive states or
   readings of ONE object, body or system (one ship's trim, ballast, roll
   and discharge; one book's paper, ink and binding) — the question's own
   disputed document, quantity or body included — so its slots cannot hold
   or fail independently where the sketch says they must.
3. CROSS-REFERENCES: an entry that points at another slot's subject ("that
   call", "those same leaves", "to answer it", a person or thing another
   slot introduced) when the sketch does not link the two slots.

When in doubt, do not flag. Fill every field: reasoning (brief);
argumentative (strand label exactly as given, the entry's words quoted, a
one-line note); one_object (where = the strand label, note naming the
object); cross_refs (where = the slot id, other = the slot it points at,
note quoting the words) — empty lists when the plan is clean."""


def plan_lines(plan, sk):
    """The plan as the audit and the replan read it: every strand's
    territory, then its slots' entries, in sketch order."""
    ent = slots.entries_of(plan)
    doms = {h.branch_id: h.domain for h in plan.branch_hints}
    doms.update({slots.gate_strand_label(g.edge): g.gate_domain
                 for g in plan.gate_strands or []})
    lines = []
    for s in sk["strands"] + sk["gates"]:
        lines.append(f"  [{s['label']}] {doms.get(s['label'], '(no territory)')}")
        lines += [f"      {n}: {ent.get(n, '(no entry)')}" for n in s["slots"]]
    return lines


def _plan_error(plan, sk):
    """What a plan is missing against the sketch, or None."""
    labels = {h.branch_id for h in plan.branch_hints}
    edges = {g.edge for g in plan.gate_strands or []}
    ent = slots.entries_of(plan)
    miss = [s["label"] for s in sk["strands"] if s["label"] not in labels]
    miss += [g["edge"] for g in sk["gates"] if g["edge"] not in edges]
    slots_missing = [n for s in sk["strands"] + sk["gates"] for n in s["slots"]
                     if not ent.get(n, "").strip()]
    if not miss and not slots_missing:
        return None
    return ("the plan must cover every strand and slot exactly as given; "
            + (f"missing strands: {', '.join(miss)}; " if miss else "")
            + (f"slots without an entry: {', '.join(slots_missing)}"
               if slots_missing else ""))


def _finish(plan):
    """The unkeyed `subtopics` mirror of each strand's entries (readers of
    pre-slot plans)."""
    for h in plan.branch_hints:
        h.subtopics = [e.entry for e in h.slots]
    return plan


def _ask_plan(client, sk, hypothesis, world, tone, extra_hint=None,
              feedback=None):
    """One planner call. The first plan is kind "branches" (high effort);
    a REPLAN — `feedback` holding the full previous plan and the plan
    check's findings — is kind "branches_replan": the same system prompt
    and sketch, at the client's default effort, so fixing named findings
    does not reason for as long as writing the plan."""
    kind = "branches_replan" if feedback else "branches"
    parts = [f"HYPOTHESIS under debate: {hypothesis}", f"WORLD: {world}",
             f"TONE: {tone}", "", *slots.sketch_lines(sk)]
    if extra_hint:
        parts.append(f"\nGuidance: {extra_hint}")
    if feedback:
        parts.append("\n" + feedback)
    parts.append("\nReturn `branch_hints` — one per strand above, keyed by "
                 "its label as `branch_id`, each with its `domain` and one "
                 "`slots` entry per slot (node_id, entry) — and "
                 "`gate_strands` — one per GATE STRAND, keyed by its link "
                 "as `edge` (\"source->target\"), each with its "
                 "`gate_domain` and its `slots`.")
    user = "\n".join(parts)
    plan, err = None, None
    for _attempt in range(2):
        plan = client.structured(kind=kind, schema=BranchPlan,
                                 system=BRANCH_SYSTEM, user=user)
        err = _plan_error(plan, sk)
        if err is None:
            break
        user += f"\n\nYOUR PREVIOUS PLAN was incomplete: {err}. Return the full plan."
    return _finish(plan)


def either_majority(judge, flags):
    """Two judgments, always (in parallel); a finding both raise is
    confirmed, one only one of them raises goes to a third judgment, which
    decides. Unlike `qc.majority` a finding the FIRST judgment missed is
    still in play: a shape problem (a one-object strand) one reading misses
    is often the one the other names. Returns (confirmed, unconfirmed,
    verdicts)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as ex:
        v1, v2 = ex.map(judge, (0, 1))
    f1, f2 = set(flags(v1)), set(flags(v2))
    confirmed, split, verdicts = f1 & f2, f1 ^ f2, [v1, v2]
    if split:
        v3 = judge(2)
        verdicts.append(v3)
        confirmed |= split & set(flags(v3))
    return confirmed, (f1 | f2) - confirmed, verdicts


def audit_plan(client, sk, hypothesis, plan):
    """The holistic audit of the plan's SHAPE (STRAND_AUDIT_SYSTEM):
    argumentative entries, one-object strands, cross-references. Each
    finding either of two judgments raises is decided by `either_majority`.
    Returns (argumentative, one_object, cross_refs, number of unconfirmed
    findings)."""
    user = "\n".join([f"QUESTION IN DISPUTE: {hypothesis}", "",
                      *slots.sketch_lines(sk), "", "THE PLAN:",
                      *plan_lines(plan, sk)])
    labels = {s["label"] for s in sk["strands"] + sk["gates"]}
    ids = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}

    def keys(a):
        return ({("arg", x.strand, x.entry) for x in a.argumentative or []
                 if x.strand in labels or x.strand in ids}
                | {("obj", x.where) for x in a.one_object or [] if x.where in labels}
                | {("xref", x.where, x.other) for x in a.cross_refs or []
                   if x.where in ids and x.other in ids})

    confirmed, unconfirmed, audits = either_majority(
        lambda _i: client.structured(kind="subtopic_audit", schema=SubtopicAudit,
                                     system=STRAND_AUDIT_SYSTEM, user=user), keys)
    # each confirmed finding as the first judgment that raised it worded it
    seen, arg, obj, xref = set(), [], [], []
    for a in audits:
        for x in a.argumentative or []:
            k = ("arg", x.strand, x.entry)
            if k in confirmed and k not in seen:
                seen.add(k)
                arg.append(x)
        for x in a.one_object or []:
            k = ("obj", x.where)
            if k in confirmed and k not in seen:
                seen.add(k)
                obj.append(x)
        for x in a.cross_refs or []:
            k = ("xref", x.where, x.other)
            if k in confirmed and k not in seen:
                seen.add(k)
                xref.append(x)
    return arg, obj, xref, len(unconfirmed)


def check_plan(client, graph, sk, hypothesis, plan, judged, workers=8,
               say=None, label="plan check"):
    """One PLAN CHECK: the per-slot isolation calls (every slot whose entry,
    or an ancestor's, changed since it was last judged clean — all in
    parallel) beside the holistic audit. `judged` {slot: fingerprint of the
    entries it was judged clean against} is updated; `say` gets a line when
    the check starts. Returns {"pairs": {pair: finding}, "argumentative",
    "one_object", "cross_refs", "unconfirmed", "judged_slots"}."""
    from concurrent.futures import ThreadPoolExecutor

    from . import qc as qc_checks
    ent = slots.entries_of(plan, hypothesis, sk["hyp"])
    anc = qc_checks.isolation_ancestors(graph)

    def fp(a):
        return (ent.get(a), tuple(ent.get(x) for x in anc.get(a, ())))
    only = {a for a in ent if judged.get(a) != fp(a)}
    if say:
        say(f"{label} started: {len(only)} slot(s) to judge in parallel, "
            f"the plan's shape audited beside them")
    with ThreadPoolExecutor(max_workers=2) as ex:
        iso = ex.submit(qc_checks.run_plan_isolation, client, graph, ent,
                        workers, only)
        aud = ex.submit(audit_plan, client, sk, hypothesis, plan)
        (fails, ran), (argued, one_obj, xrefs, unconf) = iso.result(), aud.result()
    pairs = {}
    for a in ran:
        rows = fails.get(a, [])
        if any(f.get("kind") == "gate_error" for f in rows):
            continue                          # no verdict: judged again next time
        found = [f for f in rows if f.get("confirmed")]
        unconf += sum(len(f.get("links") or []) for f in rows if f.get("advisory"))
        if not found:
            judged[a] = fp(a)
            continue
        judged.pop(a, None)
        for f in found:
            for x in f["links"]:
                key = tuple(sorted((a, x["other"])))
                pairs.setdefault(key, {"node": a, "held": f.get("held") or [],
                                       **x})
    return {"pairs": pairs, "argumentative": argued, "one_object": one_obj,
            "cross_refs": xrefs, "unconfirmed": unconf, "judged_slots": len(ran)}


def _count(findings):
    return (len(findings["pairs"]) + len(findings["argumentative"])
            + len(findings["one_object"]) + len(findings["cross_refs"]))


def finding_lines(findings, sk):
    """{slot id, or "[strand label]": [lines]} — each finding phrased
    against the sketch's requirement, attached to every slot it names (a
    strand-level finding under its bracketed label: a strand's label is
    also its head slot's id)."""
    out = {}

    def name(n):
        return "the hypothesis" if n == sk["hyp"] else n
    for (a, b), f in findings["pairs"].items():
        u, o = f["node"], f["other"]
        held = [h for h in f.get("held") or []]
        need = (f"with {', '.join(name(h) for h in held)} known either way, "
                f"{name(u)} must tell a reader nothing about {name(o)}"
                if held else
                f"{name(u)} and {name(o)} must tell a reader nothing about "
                f"each other")
        line = (f"{name(a)} / {name(b)}: {need} — the entries do: "
                f"{f.get('inference', '')} (carried by {f.get('carrier', '')!r} "
                f"in {name(f.get('carrier_in', u))})")
        for n in (a, b):
            if n != sk["hyp"]:
                out.setdefault(n, []).append(line)
    for x in findings["argumentative"]:
        out.setdefault(f"[{x.strand}]", []).append(
            f"[{x.strand}] {x.entry!r} is argumentative: {x.note}")
    for x in findings["one_object"]:
        out.setdefault(f"[{x.where}]", []).append(
            f"[{x.where}] reads as successive states of one object: {x.note}")
    for x in findings["cross_refs"]:
        out.setdefault(x.where, []).append(
            f"{x.where} points at {x.other}, which the sketch does not link "
            f"to it: {x.note}")
    return out


def _plan_feedback(findings, earlier, plan, sk):
    """The replan's feedback: the complete previous plan, this check's
    findings, and every earlier round's (cumulative — a replan must not undo
    an earlier fix)."""
    now = sorted({ln for lines in finding_lines(findings, sk).values()
                  for ln in lines})
    old = [ln for ln in earlier if ln not in now]
    fb = ["YOUR PREVIOUS PLAN, in full:", *plan_lines(plan, sk), "",
          "THE PLAN CHECK FOUND these problems. Fix each by changing the "
          "territories and entries it names — whatever the fix needs — and "
          "keep every other territory and entry unless a fix forces a "
          "change:"]
    fb += [f"  - {ln}" for ln in now]
    if old:
        fb += ["", "EARLIER CHECKS ALSO FOUND these — keep them fixed:"]
        fb += [f"  - {ln}" for ln in old]
    return "\n".join(fb)


def select_branch_subtopics(client, graph, hypothesis, world, tone, *,
                            extra_hint=None, max_rounds=3, log=None,
                            workers=8):
    """Returns (BranchPlan, findings still open, rounds): the holistic plan
    (every strand and gate strand, one entry per slot), checked after each
    writing — per-slot isolation calls in parallel beside one holistic
    audit — and rewritten as a whole up to `max_rounds` times with the
    previous plan and every finding (cumulative) in view. The plan kept is
    the checked plan with the FEWEST findings (the later on a tie); its open
    findings are returned (`finding_lines` makes them per-slot notes). One
    record per check: {"round", "pairs", "argumentative", "one_object",
    "cross_refs", "judged_slots", "repaired", and "kept" on the plan kept}."""
    sk = slots.sketch(graph)
    say = log or (lambda *_a, **_k: None)
    import time

    def written(plan, kind, t0):
        n = len(slots.entries_of(plan))
        say(f"plan written ({kind}): {n} slot entr(ies) across "
            f"{len(plan.branch_hints)} strand(s) and "
            f"{len(plan.gate_strands or [])} gate strand(s) in "
            f"{time.monotonic() - t0:.0f} s")

    say("planning the case: one call writes every strand, gate strand and "
        "slot entry")
    t0 = time.monotonic()
    plan = _ask_plan(client, sk, hypothesis, world, tone, extra_hint)
    written(plan, "first plan", t0)
    judged, earlier, rounds, checked = {}, [], [], []
    for rnd in range(max(0, max_rounds) + 1):
        found = check_plan(client, graph, sk, hypothesis, plan, judged, workers,
                           say=say, label=f"plan check {rnd}")
        n = _count(found)
        checked.append((n, rnd, plan, found))
        repair = bool(n) and rnd < max_rounds
        rounds.append({"round": rnd, "pairs": len(found["pairs"]),
                       "argumentative": len(found["argumentative"]),
                       "one_object": len(found["one_object"]),
                       "cross_refs": len(found["cross_refs"]),
                       "unconfirmed": found["unconfirmed"],
                       "judged_slots": found["judged_slots"],
                       "repaired": repair})
        say(f"plan check {rnd}" + (" (initial plan)" if rnd == 0
                                   else f" (after replan {rnd})")
            + f": {found['judged_slots']} slot(s) judged — "
            f"{len(found['pairs'])} linked pair(s), "
            f"{len(found['argumentative'])} argumentative, "
            f"{len(found['one_object'])} one-object strand(s), "
            f"{len(found['cross_refs'])} cross-reference(s)"
            + (" — replanning" if repair else
               "" if not n else " — left as plan notes"))
        if not repair:
            break
        fb = _plan_feedback(found, earlier, plan, sk)
        now = {ln for lines in finding_lines(found, sk).values() for ln in lines}
        say(f"replan {rnd + 1} started: {n} finding(s) from this check"
            + (f" and {len(set(earlier) - now)} from earlier checks"
               if set(earlier) - now else "")
            + ", with the full plan in view")
        earlier = sorted(set(earlier) | now)
        t0 = time.monotonic()
        plan = _ask_plan(client, sk, hypothesis, world, tone, extra_hint,
                         feedback=fb)
        written(plan, f"replan {rnd + 1}", t0)
    n, best, plan, found = min(checked, key=lambda c: (c[0], -c[1]))
    rounds[best]["kept"] = True
    if best != checked[-1][1]:
        say(f"plan check: keeping the plan from check {best} ({n} finding(s)) "
            f"— later replans did not improve on it")
    return plan, found, rounds


def select_topic(client, graph, *, seed_topic=None, domain_hint=None,
                 tone_hint=None, negate_hypothesis=False, max_rounds=3,
                 log=None, workers=8):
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

    plan, found, rounds = select_branch_subtopics(
        client, graph, hypothesis, world, tone, extra_hint=domain_hint,
        max_rounds=max_rounds, log=log, workers=workers)
    sk = slots.sketch(graph)
    ids = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}
    lines = finding_lines(found, sk)
    notes = {k: list(v) for k, v in lines.items() if k in ids}
    # a strand-level note (one-object, argumentative) reaches every slot of
    # that strand
    for s in sk["strands"] + sk["gates"]:
        for ln in lines.get(f"[{s['label']}]", []):
            for n in s["slots"]:
                notes.setdefault(n, []).append(ln)
    return Topic(hypothesis=hypothesis, world=world, tone=tone,
                 branch_hints=plan.branch_hints,
                 gate_hints=list(plan.gate_strands or []),
                 subtopic_argumentative=list(found["argumentative"]),
                 subtopic_rounds=rounds, slot_notes=notes)
