"""Stage 1 — choose the debate and plan the case as a whole.

Two steps:
  * the DEBATE itself (hypothesis + world + tone): either supplied from the
    curated bank (topics.py) or invented by the model from the graph's
    shape;
  * the PLAN: one call writes one entry per slot — gate strands included
    — against the graph's slot sketch (slots.sketch); a shape audit of
    each strand, then the plan check (per-slot isolation calls in parallel
    beside an audit of the entries' wording) feed replans of the slots
    found wanting; findings still open become per-slot notes for the
    claim writer.
"""
import re

from . import chunking, gating, pf_core, slots
from .schemas import BranchPlan, BranchReplan, EntryAudit, ShapeAudit, Topic, TopicCore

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
# (slots.sketch): one entry per slot, gate strands included — no strand
# territory (retired 2026-10-27: it pulled a strand's slots toward one
# object). The shape audit and the PLAN CHECK then judge it — one isolation
# call per slot (qc.run_plan_isolation, all in parallel) beside an audit of
# the entries' wording — and REPLANS rewrite the slots found wanting, with
# the full previous plan in view. Up to the planning round cap; the plan
# with the fewest findings is kept; what is still open becomes per-slot
# PLAN NOTES for the claim writer.

BRANCH_SYSTEM = """\
You are planning a debate's case AS A WHOLE, before any claim is written.
The case is a CAUSAL graph: arrows run from cause to effect, the
HYPOTHESIS is the outcome in question, and its causes and consequences are
grouped into STRANDS that the case's underlying probability model treats as
STATISTICALLY INDEPENDENT of one another except through the hypothesis.
You are given every SLOT of the case — one per claim — by strand, with
how each is linked: what brings it about, what it brings about,
definitions, gates, what it must tell a reader NOTHING about once its own
causes are known, and its ROLE — what it may carry. Everything written later grows from your plan: a
claim is written in its slot's realm, so two entries that share an actor,
object, record or mechanism the sketch does not draw will become claims
that rise and fall together when the probability model says they must
not.

Your task: for every slot of every strand and every GATE STRAND, an
`entry` — the statement its claim will be written from: one concrete
condition, act or event, in one line — and its `if_false`: in one line,
what holds instead when the entry fails.

THE TEST — every entry must pass the test the plan check applies to it,
slot by slot. Suppose a reader knows, either way, whether each claim the
slot's line says brings it about (or holds it off) holds, and knows nothing
else. Would learning that THIS slot's claim holds change how that reader
bets on the hypothesis, on any slot the line says it "tells nothing about", or on any
slot of another strand? Then the entry fails. On earlier plans entries
failed it in these ways, above all:
  - STAKES IN THE WRONG SLOT: it gives someone a reason, a chance, a gain
    or a risk of being found out over the hypothesis, and its ROLE does not
    allow it. MOTIVE, OPPORTUNITY AND PAYOFF ARE CAUSES' MATERIAL: only a
    slot that acts on the hypothesis DIRECTLY may carry them — a remote
    berth, a missing checker, a lodged duplicate or a duty charge anywhere
    else fails. A reason or a chance for what a slot brings about (why an
    owner sold, why a master took to the boats) is that link's own material,
    no stake over the hypothesis. That includes a PART OF A DEFINITION: the hypothesis hangs
    on the whole, so a part that carries a share of the stake still moves
    the bet when the whole fails — each part is neutral on its own, and the
    stake appears only in their combination.
  - THE SAME KIND BEHIND THE SAME KIND (THROUGH THE PARENT, THROUGH THE
    CHILD): an upstream slot repeats the kind of factor of the slot it acts
    through — opportunity behind opportunity, debt behind debt — instead of
    being a DIFFERENT KIND of factor that shapes it (staffing rules that
    decide who keeps a book; a lender's terms that drive the payments).
    Downstream, an effect is a consequence of its own causes, never a fresh
    sign of the hypothesis.
  - ONE OBJECT, SEVERAL SLOTS: it reads the same document, object,
    quantity, place or person as a slot it must tell nothing about —
    successive states or readings of one thing (a ship's trim, ballast and
    roll; a book's paper, ink and custody) always inform each other. That
    includes the QUESTION'S OWN OBJECT — the disputed document, act, sum or
    body AND what it records or describes (its figures, the goods and
    quantities in it): at most one consequence slot reads it, and no other
    slot reads it again; the slots downstream of that one may follow from
    what it reads.
  - A CHECK ON THE ACT: a consequence or a slot off every path is a way the
    act would be checked or caught — an audit, a recount, a survey, a call-in,
    a settlement that sets figures against each other — or says whether it
    was caught. A check that stood waiting reads as a reason not to act, and
    being caught varies with the watch kept (an opportunity in another
    slot): either way it tells about the hypothesis, or that slot, by a route
    the sketch does not draw. A risk of being found out is a DIRECT cause's
    material, as a deterrent; a consequence says what the act led to in the
    world.
  - A TRACE OF THE METHOD: a consequence records HOW the act was done — an
    erasure, a hand, a tool, a route — and so varies with whatever made
    that method possible (an opportunity in another slot), telling about
    that slot even once the hypothesis is known. A consequence records what
    the act led to, not how it was done.
  - A BROKEN LINK: to stay clear of other slots the entry drifts away from
    its own causes or effects — something its causes would not bring about,
    or that would not act on its effects. That fails as surely as a leak:
    the claim written from it cannot read as caused by what the sketch says
    causes it.
  - A STORY ACROSS SLOTS: it continues what another slot started ("the bill
    taken to answer that call", "the tissues taken off those same leaves")
    where the sketch draws no link between them.

EACH SLOT'S ROLE IS BINDING. The ROLE at the end of each slot's line says
what that slot may carry and through which slots it reaches the hypothesis;
write the entry to it.

EVERY ENTRY IS A STATEMENT THAT CAN HOLD OR FAIL. THE TEST asks what a
reader expects when a slot's claim holds and when it fails, so an entry
must say one definite thing that may or may not be so — "the boathouse
stood unlocked through the night", not a topic ("the boathouse and its
keeping"), a body of rules ("the club's rules for its boats"), "the state
of" something, or "X and its Y". Its `if_false` says what holds instead
when it fails — "the boathouse was locked through that night" — plainly,
as another statement of the same thing, not a reason or a consequence.

A WORKED EXAMPLE — a different case, written to pass THE TEST at every
slot. Learn its shape, not its subject.
  Hypothesis: "The Corran club's racing four was sabotaged on the eve of
  the spring regatta."
  [m] CAUSE strand
    m (acts on the hypothesis DIRECTLY): "The rival Westmere club's coach
      had been dismissed by the Corran club the season before." If it
      fails: "The Westmere coach had never been dismissed by Corran." The
      motive sits here, in a direct cause — a grudge, which says nothing
      about how the regatta would go.
  [k] CAUSE strand
    k (acts on the hypothesis DIRECTLY): "The town council's riverside boat
      park had no night watch on the eve of the regatta." If it fails: "A
      night watch kept the riverside boat park on the eve of the regatta."
      The opportunity, in a direct cause of its own strand — an
      arrangement no saboteur could have made, sharing no person, body,
      rule or record with m or with the regatta's own arrangements below.
    r (reaches the hypothesis ONLY through k): "The county assizes sitting
      that week called the town's watchmen to serve as jurors." If it
      fails: "The county assizes that week called none of the town's
      watchmen to the jury." A DIFFERENT KIND of factor from the watch — a
      court's summons, not the watch's own funding or keeping — and it
      reaches only the watchmen: no crew, nobody else on the riverside. It
      shapes whether k holds, and once k is known it adds nothing: it
      neither widens the opportunity nor says who could have used it.
  [x] EFFECT strand
    x (a CONSEQUENCE of the hypothesis): "The Corran four was scratched
      from its opening heat." If it fails: "The Corran four started its
      opening heat." The one consequence that reads the disputed boat —
      and it says what the sabotage led to, not how it was done, so once
      the hypothesis is known it says nothing about the watch or the
      grudge.
    c (on NO path; a cause of x): "A gale on regatta morning closed the
      upper river, where the Corran club launches, until noon." If it
      fails: "The upper river stayed open that morning." Another way to a
      scratching, and one nobody could foresee on the eve: it says nothing
      about sabotage, or about anyone's reason for it, until x is known.
    z (bears on the hypothesis ONLY through x): "The opening heat was
      re-drawn among the remaining crews." If it fails: "The opening heat
      ran as drawn." A consequence of x in the regatta's draw, never a
      fresh sign of sabotage.
  [x->z/gate] GATE STRAND
    g (a gate that switches the link x -> z off): "The regatta's rules let
      a heat run one crew short rather than be re-drawn." If it fails: "The
      rules required a heat that lost a crew to be re-drawn." Procedural:
      it changes whether a scratching leads to a re-draw, names only the
      link's own arrangement, and bears on neither end nor on the
      hypothesis.
  Every slot passes THE TEST: stakes only in m and k; r adds nothing once
  k is known; no person, record, rule, place or object shared by
  slots that must stay apart; no co-cause anyone could have planned
  around; nothing one slot starts and an unlinked slot continues.

A STRAND IS NOT A THEME. A strand is the slots its links join, not a
subject they share. Slots the sketch keeps independent draw on DIFFERENT
people, offices, objects and records — never several slots on one theme
(custody, records, opportunity, one quantity) seen from different sides.
Linked slots share only what the link between them needs.

ONE WORLD, ONE ERA. Every strand belongs to the WORLD given below and to
the debate's main topic, and all of them to ONE period: when the world
names no period, choose one fitting it and keep every strand inside it —
its objects, techniques, institutions and practices. Never mix eras (no
sonar or remote vehicles in a world of sail and steam) and never reach
into a different kind of case.

STRANDS MEET ONLY AT THE HYPOTHESIS (a gate strand also meets the one link
it gates). Two strands never share a source or custodian (one local
authority's several offices count as one), ONE ACTOR'S DISCRETION (two
strands turning on one person's or institution's decisions are one strand
wearing two labels), a mechanism or event, or — where avoidable — a kind of
factor (spread strands across material and technical conditions, human
motives and acts, institutional arrangements, natural processes and
economic pressures).

SEPARATE CHANNELS. The causes of one slot come from DIFFERENT objects,
actors or institutions; two effects of one slot are separate consequences
reached through separate channels — different records, apparatus, people.

EVERY LINK IS REAL, AND RUNS ONE WAY. Each link the sketch draws is a
mechanism the entries carry: an entry is something its causes would
plausibly bring about, and a cause is something that would plausibly act on
its effects. A link marked HELD OFF / HOLDS OFF runs against its target:
the cause makes the target LESS likely — a check that prevents it, a
consequence the hypothesis rules out — so write both ends to read that way,
never as a cause that brings its target about, and as a juror in this case
would read them: a consequence the hypothesis holds off must not read as a
sign of it (a ledger burned soon after a disputed audit reads as a
cover-up). A link moves likelihood, never certainty: a cause makes its
target likelier or less likely, never certain or impossible, so linked
entries can always both hold, or both fail — a target held off stays
possible while its cause holds. And an entry never takes a linked entry's
fact for granted ("the boat park's night watchman" when its cause is that
the council posts one): it still reads as possible were that entry to
fail.

ONE TENSE. Write every entry in the hypothesis's tense: when it tells of a
past event, standing arrangements are told in the past too ("the council
kept its business with one agent", not "keeps").

GATES. A gate strand is about HOW its link operates — a condition under
which the cause acts differently on the outcome, as the sketch says
(switched off, weakened, strengthened or reversed) — drawn through a
channel separate from every strand: procedural, technical or third-party
conditions; never another state of an object a strand is about, never a
discretionary act by an actor any strand reads, and never a check on the
documents or the people the strands are about. It may name the gated
link's own arrangements, institutions or apparatus with the names the
link's ends use, and it argues neither for nor against either end. Nor may
it make the link's SOURCE likelier or less likely: a rule, custom or
requirement that presupposes the source's condition, or would bring it
about, tells about it (an approval needed before a procedure changes says
something about whether it changed; a law requiring a register entry says
something about the custom it regulates). A gate holds or fails whatever
the source does.

LITERAL, NEVER ARGUMENTATIVE. Entries name SUBJECT MATTER
— places, objects, records, procedures, arrangements, conditions, acts and
events — stated as what is or what happened, never a conclusion, a reading
of the facts or an argument ("someone was framed", "the manifest doctored
before the audit", "the ash came up wrong for an accident"), never what
people believe, say or agree about the question, never the entry's own role
in the argument.

LEAN AWAY FROM TEMPORAL STRUCTURE — a preference, not a ban. Prefer
standing arrangements, stable conditions and mechanisms over chronologies
of dated events; a dated event in one strand must not plausibly sit up- or
downstream of another strand's.

ENTRIES ARE MATERIAL, NOT CLAIMS. The claim writer turns each entry into a
claim under its own rules; keep each entry to one line.
EFFECT strands run away from the hypothesis: each entry is a consequence
its causes bring about (a record, trace, measurement, later event), or an
independent co-cause of one.

BEFORE YOU RETURN, go slot by slot: read its line and its ROLE, check that
every link it names is a real mechanism running the way the line says, put
THE TEST to its entry against the hypothesis and against every slot it must
tell nothing about, and rewrite every entry that fails.

Use the strand labels and slot ids exactly as given: every slot gets
exactly one entry."""


_AUDIT_HEAD = """\
You are auditing the PLAN of a debate's case, before any claim is written.
You are given the question in dispute, the case's SLOTS by strand (how each
is linked) and the plan: one entry per slot, by strand, gate strands
included. Whether two entries inform each other is checked elsewhere,
entry by entry."""

SHAPE_AUDIT_SYSTEM = _AUDIT_HEAD + """ So is each entry's wording. Your job
is each STRAND AS A WHOLE — ONE-OBJECT strands: a strand whose entries are
successive states or readings of ONE object, body or system (one ship's
trim, ballast, roll and discharge; one book's paper, ink and binding) — the
question's own disputed document, quantity or body included — so its slots
cannot hold or fail independently where the sketch says they must. Flag a
strand only when slots the sketch keeps APART (one's line says it "tells
nothing about" the other) read that one object. A cause and the effect it
brings about may concern one arrangement — that is the link between them,
not a one-object strand.

When in doubt, do not flag. Fill every field: reasoning (brief);
one_object (where = the strand label, note naming the object) — an empty
list when every strand is sound."""

ENTRY_AUDIT_SYSTEM = _AUDIT_HEAD + """ So is each strand as a whole. Your
job is each ENTRY and each LINK the sketch draws:

1. CROSS-REFERENCES: an entry that points at another slot's subject ("that
   call", "those same leaves", "to answer it", a person or thing another
   slot introduced) when the sketch does not link the two slots.
2. BROKEN LINKS: a link the sketch draws that the two entries do not carry
   — an entry its causes would not plausibly bring about, a cause that
   would not plausibly act on its effect, a definition whose entry is not
   what its parts together make, a gate that does not change how its link
   operates, or a gate that acts on its link's outcome by itself (a rule,
   limit or requirement the outcome must meet whatever brings it about —
   where = the gate, other = that outcome). A link marked HELD OFF / HOLDS OFF makes its target LESS
   likely: one whose entries read the other way (the cause making the
   target more likely) is broken too — read as a juror in this case
   would: a consequence the question in dispute holds off that reads as a
   sign of it (a ledger burned soon after a disputed audit reads as a
   cover-up) is broken. So is a link whose entries cannot both hold (the
   cause rules its target out): a link makes its target likelier or less
   likely, never certain or impossible. Judge only the links the sketch
   draws, each in the direction it gives; a weak but real mechanism is not
   broken.
3. BORROWED FACTS: an entry that takes for granted what a LINKED slot's
   entry asserts — it names that slot's person, object or arrangement as
   given ("the boat park's night watchman" when the slot it is linked to
   says the council posts one) — so it cannot read as possible were that
   entry to fail.

When in doubt, do not flag. Fill every field: reasoning (brief);
cross_refs (where = the slot id,
other = the slot it points at, note quoting the words); broken_links (where
= the slot whose entry should change for the link to hold, other = the slot
at the link's other end, note naming the missing mechanism); borrowed
(where = the slot whose entry takes the fact for granted, other = the
linked slot whose fact it is, note quoting the words) — empty lists when
every entry is clean."""


def plan_lines(plan, sk):
    """The plan as the audits and the replan read it: each strand's label,
    then its slots' entries, in sketch order."""
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    lines = []
    for s in sk["strands"] + sk["gates"]:
        lines.append(f"  [{s['label']}]")
        for n in s["slots"]:
            lines.append(f"      {n}: {ent.get(n, '(no entry)')}")
            if alt.get(n):
                lines.append(f"          if it fails: {alt[n]}")
    return lines


def _plan_error(plan, sk):
    """What a plan is missing against the sketch, or None."""
    labels = {h.branch_id for h in plan.branch_hints}
    edges = {g.edge for g in plan.gate_strands or []}
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    miss = [s["label"] for s in sk["strands"] if s["label"] not in labels]
    miss += [g["edge"] for g in sk["gates"] if g["edge"] not in edges]
    slots_missing = [n for s in sk["strands"] + sk["gates"] for n in s["slots"]
                     if not ent.get(n, "").strip() or not alt.get(n, "").strip()]
    if not miss and not slots_missing:
        return None
    return ("the plan must cover every strand and slot exactly as given; "
            + (f"missing strands: {', '.join(miss)}; " if miss else "")
            + (f"slots without an entry or an if_false: "
               f"{', '.join(slots_missing)}" if slots_missing else ""))


def _finish(plan):
    """The unkeyed `subtopics` mirror of each strand's entries (readers of
    pre-slot plans)."""
    for h in plan.branch_hints:
        h.subtopics = [e.entry for e in h.slots]
    return plan


def _ask_plan(client, sk, hypothesis, world, tone, extra_hint=None,
              feedback=None, previous=None, allowed=None, edit=frozenset()):
    """One planner call. The first plan is kind "branches" (default effort) and
    covers every strand and slot. A REPLAN — `feedback` holding the full
    previous plan and the findings, each assigned to one slot — is kind
    "branches_replan" (the same system prompt and sketch, at the client's
    default effort) and returns ONLY the slots `allowed` names: they are
    merged onto `previous`, and every other entry is kept as written,
    whatever the model returns (`merge_replan`). The slots in `edit` (a
    subset of `allowed`) are EDITED IN PLACE: the replan returns passage
    edits for them (`BranchReplan.edits`, applied by `apply_edits`), never
    a new entry.

    Every answer is judged SLOT BY SLOT (`_slots_ok`): each slot it got
    right is kept, and only the slots it got wrong — without an entry or an
    if_false, a named slot returned unchanged, an edit that does not apply —
    are asked for again, once, in a call that shows the plan as it now
    stands and names just those slots; a re-ask never throws away the good
    output (user, 2026-10-30). Still wrong after it: a slot to rewrite keeps
    its previous entry; a slot to edit falls back to a whole entry an answer
    gave, else stays as it was; a first plan's slot is left without one."""
    kind = "branches_replan" if feedback else "branches"
    edit = set(edit or ()) & set(allowed or ())
    whole = set(allowed or ()) - edit
    parts = [f"HYPOTHESIS under debate: {hypothesis}", f"WORLD: {world}",
             f"TONE: {tone}", "", *slots.sketch_lines(sk)]
    if extra_hint:
        parts.append(f"\nGuidance: {extra_hint}")
    if feedback:
        parts.append("\n" + feedback)
    if allowed is None:
        parts.append("\nReturn `branch_hints` — one per strand above, keyed by "
                     "its label as `branch_id`, each with one `slots` entry "
                     "per slot (node_id, entry, if_false) — and "
                     "`gate_strands` — one per GATE STRAND, keyed by its link "
                     "as `edge` (\"source->target\"), each with its `slots`.")
    else:
        parts.append("\nReturn `branch_hints` only for the strands holding a "
                     "slot named above to be rewritten — each keyed by its "
                     "label as `branch_id`, with ONLY those slots — and "
                     "`gate_strands` the same way, keyed by `edge`"
                     + (". Return `edits` for every slot marked EDIT IN PLACE "
                        "(node_id, old — a passage of its current entry copied "
                        "verbatim, long enough to occur only once — new — the "
                        "words that stand in its place — and if_false, empty "
                        "unless the edit changes what holds instead); give no "
                        "new entry for those slots." if edit else
                        "; leave `edits` empty." if allowed is not None else "."))
    user = "\n".join(parts)
    first = allowed is None
    schema = BranchPlan if first else BranchReplan
    want = (set(allowed) if not first else
            {n for st in sk["strands"] + sk["gates"] for n in st["slots"]})
    # the plan as it stands: the previous plan for a replan, an empty one
    # (every strand and slot, no entries) for a first plan
    base = previous if not first else _skeleton(sk)
    answers, todo, prompt = [], set(want), user
    for _attempt in range(2):
        ans = client.structured(kind=kind, schema=schema, system=BRANCH_SYSTEM,
                                user=prompt)
        answers.append(ans)
        good = _slots_ok(ans, todo, edit & todo, previous, first)
        base = apply_edits(merge_replan(base, ans, sk, good - edit),
                           getattr(ans, "edits", None) or [], good & edit)
        if first:
            _carry_strand_fields(base, ans)
        todo -= good
        if not todo:
            break
        prompt = (user + "\n\nYOUR ANSWER WAS KEPT for every slot it got right; "
                  "THE PLAN AS IT NOW STANDS:\n" + "\n".join(plan_lines(base, sk))
                  + f"\n\nThese slots still need an answer — "
                  f"{_slots_error(ans, todo, edit, previous, first)}. Return ONLY "
                  f"these slots: {', '.join(sorted(todo, key=slots._nat))}"
                  + (" — `edits` for the ones marked EDIT IN PLACE, a new entry "
                     "for the others" if todo & edit else "") + ".")
    # a slot to edit whose edits never applied falls back to a whole entry
    # an answer gave (the latest), else stays as it was
    for n in sorted(todo & edit, key=slots._nat):
        for ans in reversed(answers):
            if slots.entries_of(ans).get(n, "").strip():
                base = merge_replan(base, ans, sk, {n})
                break
    return _finish(base)


def _skeleton(sk):
    """An empty plan: every strand and gate strand of the sketch, every
    slot without an entry — what a first plan's answers are merged into."""
    from .schemas import BranchHint, GateHint, SlotEntry
    return BranchPlan(
        branch_hints=[BranchHint(branch_id=st["label"],
                                 slots=[SlotEntry(node_id=n, entry="", if_false="")
                                        for n in st["slots"]])
                      for st in sk["strands"]],
        gate_strands=[GateHint(edge=g["edge"],
                               slots=[SlotEntry(node_id=n, entry="", if_false="")
                                      for n in g["slots"]])
                      for g in sk["gates"]])


def _carry_strand_fields(base, ans):
    """A first plan's strand-level fields an answer gave (the retired
    territories, read from old answers), onto the merged plan."""
    dom = {h.branch_id: h.domain for h in ans.branch_hints if h.domain}
    gdom = {g.edge: g.gate_domain for g in ans.gate_strands or [] if g.gate_domain}
    for h in base.branch_hints:
        h.domain = h.domain or dom.get(h.branch_id, "")
    for g in base.gate_strands or []:
        g.gate_domain = g.gate_domain or gdom.get(g.edge, "")


def _slots_ok(ans, todo, edit, previous, first):
    """The slots of `todo` this answer got right: a slot to edit (in
    `edit`) whose edits all apply; any other slot with an entry and an
    if_false — and, in a replan, an entry that changed."""
    ent, alt = slots.entries_of(ans), slots.if_false_of(ans)
    old = slots.entries_of(previous) if previous is not None else {}
    ok = _edits_ok(ans, edit, previous) if edit else set()
    for n in todo - edit:
        if not ent.get(n, "").strip() or not alt.get(n, "").strip():
            continue
        if not first and n in old and _norm(ent[n]).lower() == _norm(old[n]).lower():
            continue
        ok.add(n)
    return ok


def _slots_error(ans, bad, edit, previous, first):
    """What an answer got wrong about the slots in `bad`, in one line."""
    ent, alt = slots.entries_of(ans), slots.if_false_of(ans)
    whole = sorted(bad - edit, key=slots._nat)
    miss = [n for n in whole if not ent.get(n, "").strip() or not alt.get(n, "").strip()]
    same = [n for n in whole if n not in miss]
    errs = []
    if miss:
        errs.append((f"slots without an entry or an if_false: " if first else
                     f"slots named for a rewrite without an entry or an if_false: ")
                    + ", ".join(miss))
    if same:
        errs.append(f"slots returned unchanged: {', '.join(same)} — every slot "
                    f"named above must get a NEW entry")
    if bad & edit:
        errs.append(_edit_error(ans, bad & edit, previous))
    return "; ".join(errs)


def _norm(s):
    return " ".join(str(s or "").split())


def _edits_ok(plan, edit, previous):
    """The slots of `edit` whose edits all apply to their current entry
    (each `old` found in it) and change it."""
    cur = slots.entries_of(previous) if previous is not None else {}
    by = {}
    for e in getattr(plan, "edits", None) or []:
        by.setdefault(e.node_id.strip(), []).append(e)
    ok = set()
    for n in edit:
        es = by.get(n) or []
        if es and all(_norm(e.old) and _norm(e.old) in _norm(cur.get(n, ""))
                      and _norm(e.new) != _norm(e.old) for e in es):
            ok.add(n)
    return ok


def _edit_error(plan, edit, previous):
    """What a replan got wrong about the slots to edit in place — an edit
    missing, quoting a passage not in the entry, or changing nothing — or
    None."""
    bad = sorted(set(edit) - _edits_ok(plan, edit, previous), key=slots._nat)
    return (f"slots to EDIT IN PLACE without an edit that applies: "
            f"{', '.join(bad)} — each needs `edits` whose `old` is copied "
            f"verbatim from its current entry and whose `new` differs"
            if bad else None)


def apply_edits(plan, edits, edit):
    """`plan` with each slot of `edit` changed by its passage edits, in
    order: `old` (matched verbatim, else ignoring spacing) replaced once by
    `new`; a non-empty `if_false` replaces the slot's if_false."""
    out = plan.model_copy(deep=True)
    by = {}
    for e in edits:
        if e.node_id.strip() in edit:
            by.setdefault(e.node_id.strip(), []).append(e)
    for h in list(out.branch_hints) + list(out.gate_strands or []):
        for s in h.slots:
            for e in by.get(s.node_id, []):
                if e.old and e.old in s.entry:
                    s.entry = s.entry.replace(e.old, e.new, 1)
                elif _norm(e.old) and _norm(e.old) in _norm(s.entry):
                    s.entry = _norm(s.entry).replace(_norm(e.old), _norm(e.new), 1)
                if _norm(e.if_false):
                    s.if_false = e.if_false
    return out


def _replan_error(plan, slot_ids, previous=None):
    """What a replan got wrong about its named slots — left without an
    entry or an if_false, or (against `previous`) returned unchanged — or
    None. A slot is named because it must change: replay 8's shape replan
    handed back four of the six slots it was told to rewrite, word for
    word (2026-10-28)."""
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    miss = sorted((n for n in slot_ids
                   if not ent.get(n, "").strip() or not alt.get(n, "").strip()),
                  key=slots._nat)
    old = slots.entries_of(previous) if previous is not None else {}

    def same(a, b):
        return " ".join(a.lower().split()) == " ".join(b.lower().split())
    kept = sorted((n for n in slot_ids if n not in miss and n in old
                   and same(ent[n], old[n])), key=slots._nat)
    errs = ([f"slots named for a rewrite without an entry or an if_false: "
             f"{', '.join(miss)}"] if miss else []) + \
           ([f"slots returned unchanged: {', '.join(kept)} — every slot named "
             f"above must get a NEW entry" ] if kept else [])
    return "; ".join(errs) or None


def merge_replan(previous, replan, sk, slot_ids):
    """The previous plan with ONLY the named slots' entries taken from the
    replan — every other entry exactly as it was."""
    new, new_alt = slots.entries_of(replan), slots.if_false_of(replan)
    out = previous.model_copy(deep=True)
    for h in list(out.branch_hints) + list(out.gate_strands or []):
        for e in h.slots:
            if e.node_id in slot_ids and new.get(e.node_id, "").strip():
                e.entry = new[e.node_id]
                e.if_false = new_alt.get(e.node_id, e.if_false)
    return out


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


def plain_label(s, known):
    """A strand label or slot id as a judgment wrote it — bare, bracketed,
    or followed by more words ("[k] CAUSE strand") — reduced to the label
    when one of `known` can be read off it; else unchanged."""
    s = str(s or "").strip()
    if s in known:
        return s
    m = re.match(r"\[([^\]]+)\]", s)
    head = (m.group(1) if m else s.split(maxsplit=1)[0] if s else "").strip()
    return head if head in known else s


def kept_apart(sk, members):
    """Whether any two of `members` are slots the sketch keeps apart: one
    of them must tell nothing about the other (it is among its isolation
    targets)."""
    ms = set(members)
    return any(ms & (set(sk["contexts"].get(n, ([], [], []))[2]) - {n})
               for n in ms)


def audit_plan(client, sk, hypothesis, plan, scope="entries"):
    """One holistic audit of the plan. `scope` "shape" (SHAPE_AUDIT_SYSTEM,
    the shape phase): one-object strands — the finding about a strand as a
    whole, kept only for a strand with two slots the sketch keeps apart
    (`kept_apart`). "entries" (ENTRY_AUDIT_SYSTEM, beside every slot check):
    cross-references and broken links — each about one slot; a broken link
    the sketch does not draw is dropped. Neither audit asks for
    argumentative entries any more (2026-10-28: none raised in eight slot
    checks; the planner's LITERAL rule and the claim screens stand), so
    that list is always empty. Each finding either of two
    judgments raises is decided by `either_majority`. Returns
    (argumentative, one_object, cross_refs, number of unconfirmed findings,
    broken_links) — the lists the other scope asks for empty."""
    user = "\n".join([f"QUESTION IN DISPUTE: {hypothesis}", "",
                      *slots.sketch_lines(sk), "", "THE PLAN:",
                      *plan_lines(plan, sk)])
    labels = {s["label"] for s in sk["strands"] + sk["gates"]}
    ids = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}
    shape = scope == "shape"
    schema, system = ((ShapeAudit, SHAPE_AUDIT_SYSTEM) if shape
                      else (EntryAudit, ENTRY_AUDIT_SYSTEM))

    def drawn(x):                 # a broken link the sketch draws
        return (not shape and x.where in ids and x.other != x.where
                and (x.other in sk["parents"].get(x.where, ())
                     or x.other in sk["children"].get(x.where, ())))

    def keys(a):
        return ({("obj", x.where) for x in getattr(a, "one_object", None) or []
                   if shape and x.where in apart}
                | {("xref", x.where, x.other)
                   for x in getattr(a, "cross_refs", None) or []
                   if not shape and x.where in ids and x.other in ids}
                | {("link", x.where, x.other)
                   for x in getattr(a, "broken_links", None) or [] if drawn(x)}
                | {("borrow", x.where, x.other)
                   for x in getattr(a, "borrowed", None) or [] if drawn(x)})

    known = labels | ids | {sk["hyp"]}
    # a one-object strand needs two slots the sketch keeps apart: a strand
    # that is one cause and the effect it brings about has none (the Corran
    # example's [k], 2026-10-28: r -> k flagged as "one watch roster")
    apart = {s["label"] for s in sk["strands"] + sk["gates"]
             if kept_apart(sk, s["slots"])}

    def judge(_i):
        a = client.structured(kind="subtopic_audit", schema=schema,
                              system=system, user=user)
        # a judgment often names a strand the way the plan shows it,
        # bracketed or with more words after it (Corran example,
        # 2026-10-27: 5 of 7 one-object flags were dropped as unknown
        # labels)
        for x in ((getattr(a, "one_object", None) or [])
                  + (getattr(a, "cross_refs", None) or [])
                  + (getattr(a, "broken_links", None) or [])
                  + (getattr(a, "borrowed", None) or [])):
            x.where, x.other = plain_label(x.where, known), plain_label(x.other, known)
        for x in getattr(a, "borrowed", None) or []:
            x.kind = "borrowed"
        for x in ((getattr(a, "broken_links", None) or [])
                  + (getattr(a, "borrowed", None) or [])):
            if x.where == sk["hyp"]:      # the hypothesis is fixed: its end changes
                x.where, x.other = x.other, x.where
        return a
    confirmed, unconfirmed, audits = either_majority(judge, keys)
    # each confirmed finding as the first judgment that raised it worded it
    seen, arg, obj, xref, links = set(), [], [], [], []
    for a in audits:
        for x in getattr(a, "one_object", None) or []:
            k = ("obj", x.where)
            if k in confirmed and k not in seen:
                seen.add(k)
                obj.append(x)
        for x in getattr(a, "cross_refs", None) or []:
            k = ("xref", x.where, x.other)
            if k in confirmed and k not in seen:
                seen.add(k)
                xref.append(x)
        for x in ((getattr(a, "broken_links", None) or [])
                  + (getattr(a, "borrowed", None) or [])):
            k = ("borrow" if x.kind == "borrowed" else "link", x.where, x.other)
            if k in confirmed and k not in seen:
                seen.add(k)
                links.append(x)
    return arg, obj, xref, len(unconfirmed), links


def check_plan(client, graph, sk, hypothesis, plan, judged, workers=8,
               say=None, label="plan check"):
    """One PLAN CHECK, slot-level only: the per-slot isolation calls (every
    slot whose entry, or an ancestor's, changed since it was last judged
    clean — all in parallel) beside the ENTRY audit (`audit_plan` scope
    "entries"). `judged` {slot: fingerprint of the entries it was judged
    clean against} is updated; `say` gets a line when the check starts.
    Returns {"pairs": {pair: finding}, "argumentative", "one_object" (always
    empty: a strand's shape is the shape phase's), "cross_refs",
    "broken_links", "unconfirmed", "judged_slots", "flagged_in" (the slots
    whose own call raised a confirmed link), "definitions" (the hypothesis's
    own definition, `check_hyp_definition`; empty for any other graph)}.
    (A check of EVERY definition ran here on 2026-10-29 and was removed the
    same day: on the Pier 9 run it never settled a definition in three
    replans and drew the replans away from the independence findings stage
    1 exists for; other definitions are the claim phase's definition gate's.
    The hypothesis's own definition is checked here because the claim phase
    can never repair it whole: the hypothesis is fixed.)"""
    from concurrent.futures import ThreadPoolExecutor

    from . import qc as qc_checks
    ent = slots.check_texts(plan, hypothesis, sk["hyp"])
    anc = qc_checks.isolation_ancestors(graph)

    def fp(a):
        return (ent.get(a), tuple(ent.get(x) for x in anc.get(a, ())))
    only = {a for a in ent if judged.get(a) != fp(a)}
    hd = slots.hyp_definition(sk)
    if say:
        say(f"{label} started: {len(only)} slot(s) to judge in parallel, "
            f"the entries' wording audited beside them"
            + (", and the hypothesis's definition" if hd else ""))
    with ThreadPoolExecutor(max_workers=3) as ex:
        iso = ex.submit(qc_checks.run_plan_isolation, client, graph, ent,
                        workers, only)
        aud = ex.submit(audit_plan, client, sk, hypothesis, plan, "entries")
        # a definition is judged on the plain entries (the claims to be)
        dfn = (ex.submit(check_hyp_definition, client, graph, sk,
                         {**slots.entries_of(plan), sk["hyp"]: hypothesis}, judged)
               if hd else None)
        (fails, ran), (argued, one_obj, xrefs, unconf, links) = \
            iso.result(), aud.result()
        defs, def_unconf = dfn.result() if dfn else ([], 0)
    unconf += def_unconf
    pairs, flagged_in = {}, set()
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
        flagged_in.add(a)
        for f in found:
            for x in f["links"]:
                key = tuple(sorted((a, x["other"])))
                pairs.setdefault(key, {"node": a, "held": f.get("held") or [],
                                       **x})
    return {"pairs": pairs, "argumentative": argued, "one_object": one_obj,
            "cross_refs": xrefs, "broken_links": links, "definitions": defs,
            "unconfirmed": unconf, "judged_slots": len(ran),
            "flagged_in": flagged_in}


#: the `judged` key of the hypothesis's definition (slot keys are bare ids)
HYP_DEF_KEY = "def:hypothesis"


def check_hyp_definition(client, graph, sk, ent, judged):
    """The claim phase's definition judge (`qc.check_definition`, read
    plainly) on the hypothesis's OWN definition, as its PLANNED entries
    stand — only when the hypothesis is a definition's whole
    (`slots.hyp_definition`). The hypothesis is fixed, so the claim phase
    can only move the parts: the parts must fit it before any claim is
    written. Judged again only when an entry changed since it was judged
    clean (`judged[HYP_DEF_KEY]`). Returns (confirmed findings — the
    judge's misfit / overlap dicts —, unconfirmed flags)."""
    from . import qc as qc_checks
    hd = slots.hyp_definition(sk)
    if not hd:
        return [], 0
    op, parts = hd
    w = sk["hyp"]
    if not all(p in ent for p in parts):
        return [], 0
    fp = (ent[w], tuple(ent[p] for p in parts))
    if judged.get(HYP_DEF_KEY) == fp:
        return [], 0
    texts = {p: ent[p] for p in parts}
    ups, linked = qc_checks.part_geometry(graph, texts)
    shared = {k: [(u, ent.get(u, "")) for u in us] for k, us in ups.items()}
    r = qc_checks._guard({"check": "definition_gate", "whole": w},
                         lambda: qc_checks.check_definition(
                             client, w, ent[w], texts, op=op or "and",
                             shared=shared, linked=linked))
    rows = r if isinstance(r, list) else ([r] if r else [])
    if any(f.get("kind") == "gate_error" for f in rows):
        return [], 0                        # no verdict: judged again next time
    mine = [f for f in rows if f.get("confirmed")]
    unconf = sum(len(f.get("misfits") or []) + len(f.get("overlaps") or [])
                 for f in rows if f.get("advisory"))
    if mine:
        judged.pop(HYP_DEF_KEY, None)
    else:
        judged[HYP_DEF_KEY] = fp
    return mine, unconf


#: what each misfit means, as a replan line says it
_DEF_MISFIT = {
    "not_necessary": "the hypothesis could hold while this part fails — under "
                     "AND every part is a condition it cannot hold without",
    "not_sufficient": "this part could hold while the hypothesis fails — under "
                      "OR every part on its own guarantees it",
    "contradicts": "the part and the hypothesis cannot both hold as written",
    "not_settled": "the parts together leave the hypothesis open",
}


def _def_items(findings):
    """[(history key, flat item)] for every finding on the hypothesis's
    definition: one per misfit ({"part", "kind", "note"}; part "*" when the
    parts together do not settle it) and one per overlap ({"parts",
    "carrier", "note"})."""
    out = []
    for f in findings.get("definitions") or ():
        for m in f.get("misfits") or ():
            out.append((("def", m["part"], m["kind"]),
                        {"part": m["part"], "kind": m["kind"], "note": m.get("note", "")}))
        for o in f.get("overlaps") or ():
            a, b = o["parts"][:2]
            out.append((("defo", a, b),
                        {"parts": [a, b], "carrier": o.get("carrier", ""),
                         "note": o.get("note", "")}))
    return out


def _def_line(sk, x):
    """A finding on the hypothesis's definition, phrased against its rule."""
    op, parts = slots.hyp_definition(sk)
    rule = ("each part is a condition the hypothesis cannot hold without — the "
            "condition it needs (a bound, a kind), never one particular way of "
            "meeting it — and all of them together settle it" if op == "and" else
            "each part on its own guarantees the hypothesis, and it cannot hold "
            "when no part does")
    head = (f"the hypothesis is defined over {', '.join(parts)} ({op.upper()}) "
            f"in the sketch")
    if "parts" in x:
        a, b = x["parts"]
        return (f"{head}, and its parts {a} and {b} are not separate facts: they "
                f"share {x['carrier']!r} ({x['note']}) — each part holds or fails "
                f"independently of the others")
    who = "the parts together" if x["part"] == "*" else f"part {x['part']}"
    return (f"{head}, and the entries do not fit its rule — {who}: "
            f"{_DEF_MISFIT.get(x['kind'], x['kind'])} ({x['note']}). {rule}")


def _n_links(findings, borrowed):
    """How many of a check's broken links are borrowed facts (or are not)."""
    return sum((getattr(x, "kind", "") == "borrowed") == borrowed
               for x in findings.get("broken_links") or ())


def _count(findings):
    return (len(findings["pairs"]) + len(findings["argumentative"])
            + len(findings["one_object"]) + len(findings["cross_refs"])
            + len(findings.get("broken_links") or ())
            + len(_def_items(findings)))


def _hyp_pairs(findings, sk):
    """How many of a check's linked pairs have the hypothesis in them."""
    return sum(sk["hyp"] in k for k in findings["pairs"])


def _weight(findings, sk):
    """A check's findings for choosing the plan to keep: a pair with the
    hypothesis counts double — those are the links that matter most — and
    so do a pair of entries that cannot both hold (an incoherent case) and a
    misfit of the hypothesis's own definition."""
    return (_count(findings) + _hyp_pairs(findings, sk) + len(_def_items(findings))
            + sum(1 for f in findings["pairs"].values() if f.get("excludes")))


def _link_line(sk, x):
    """A broken link, phrased against the sketch: which way it runs, and
    what the entries miss — or, kind "borrowed", the fact an entry takes
    for granted from the slot it is linked to."""
    def name(n):
        return "the hypothesis" if n == sk["hyp"] else n
    a, b = x.where, x.other
    if getattr(x, "kind", "") == "borrowed":
        return (f"{name(a)}'s entry takes for granted what {name(b)}'s asserts: "
                f"{x.note} — {name(a)}'s entry must still read as possible were "
                f"{name(b)}'s to fail; write it so it does not presuppose it")
    s, t = (b, a) if b in sk["parents"].get(a, ()) else (a, b)
    how = ("is a part of" if s in sk["defs"].get(t, ("", []))[1] else
           "gates the link into" if any(s in ucs for (_g, tt), ucs
                                        in sk["gated"].items() if tt == t) else
           "holds off" if (s, t) in sk.get("off", ()) else "brings about")
    return (f"{name(s)} {how} {name(t)} in the sketch, but the entries carry no "
            f"such link: {x.note} — {name(a)}'s entry must change so the link "
            f"holds, in that direction")


def _pair_line(sk, a, b, f):
    def name(n):
        return "the hypothesis" if n == sk["hyp"] else n
    u, o = f["node"], f["other"]
    held = list(f.get("held") or [])
    need = (f"with {', '.join(name(h) for h in held)} known either way, "
            f"{name(u)} must tell a reader nothing about {name(o)}"
            if held else
            f"{name(u)} and {name(o)} must tell a reader nothing about "
            f"each other")
    return (f"{name(a)} / {name(b)}: {need} — the entries "
            + ("CANNOT BOTH HOLD, though the case lets both hold: "
               if f.get("excludes") else "do: ")
            + f"{f.get('inference', '')} (carried by {f.get('carrier', '')!r} "
            f"in {name(f.get('carrier_in', u))})")


def finding_lines(findings, sk, plan=None):
    """{slot id, or "[strand label]": [lines]} — each finding phrased
    against the sketch's requirement, attached to every slot it names (a
    strand-level finding under its bracketed label: a strand's label is
    also its head slot's id). The claim writer's plan notes: the writer
    sees no other slot's entry, so a pair's note on one slot quotes the
    partner's planned material (from `plan`)."""
    ent = slots.entries_of(plan) if plan is not None else {}
    out = {}
    for (a, b), f in findings["pairs"].items():
        line = _pair_line(sk, a, b, f)
        for n, o in ((a, b), (b, a)):
            if n != sk["hyp"]:
                out.setdefault(n, []).append(
                    line + (f" — {o}'s planned material: {ent[o]!r}"
                            if ent.get(o) else ""))
    for x in findings["argumentative"]:
        # an entry's finding goes to its slot (the strand, with no plan)
        slot = argument_slot(x, sk, plan) if plan is not None else None
        out.setdefault(slot or f"[{x.strand}]", []).append(
            f"[{x.strand}] {x.entry!r} is argumentative: {x.note}")
    for x in findings["one_object"]:
        out.setdefault(f"[{x.where}]", []).append(
            f"[{x.where}] reads as successive states of one object: {x.note}")
    for x in findings["cross_refs"]:
        out.setdefault(x.where, []).append(
            f"{x.where} points at {x.other}, which the sketch does not link "
            f"to it: {x.note}")
    for x in findings.get("broken_links") or []:
        out.setdefault(x.where, []).append(_link_line(sk, x))
    for _k, x in _def_items(findings):
        named = x["parts"] if "parts" in x else (
            list(slots.hyp_definition(sk)[1]) if x["part"] == "*" else [x["part"]])
        for n in named:
            out.setdefault(n, []).append(_def_line(sk, x))
    return out


#: how many replans may change a slot for one pair before it is left as a
#: plan note (2 until 2026-10-28)
PAIR_TRIES = 3
#: a slot KEPT while it sits in at least this many of a check's pairs is a
#: hub: every slot changed for one of its pairs is warned off its subject
HUB_PAIRS = 3
#: the `tried` key of the hypothesis's definition: its parts are replanned
#: for it at most PAIR_TRIES times, then it is left as a plan note
DEF_TRIED = ("def", "hypothesis")


def _finding_keys(findings):
    """{key: line} for every finding — a pair by its two slots, an audit
    finding by what it names — the identity the history and the per-pair
    tries are kept under."""
    out = {}
    for (a, b), f in findings["pairs"].items():
        out[("pair", a, b)] = f
    for x in findings["argumentative"]:
        out[("arg", x.strand, x.entry)] = x
    for x in findings["one_object"]:
        out[("obj", x.where)] = x
    for x in findings["cross_refs"]:
        out[("xref", x.where, x.other)] = x
    for x in findings.get("broken_links") or []:
        kind = "borrow" if getattr(x, "kind", "") == "borrowed" else "link"
        out[(kind, x.where, x.other)] = x
    for k, x in _def_items(findings):
        out[k] = x
    return out


def carrier_slot(f, pair, hyp):
    """The slot of `pair` most of the judgments put the link's carrier in
    (`votes`); None on a split or with no votes. A pair with the hypothesis
    has one slot a replan can change, whatever the votes."""
    if hyp in pair:
        return pair[1] if pair[0] == hyp else pair[0]
    votes = {n: v for n, v in (f.get("votes") or {}).items() if n in pair}
    top = [n for n, v in votes.items() if v == max(votes.values())]
    return top[0] if len(top) == 1 else None


def argument_slot(x, sk, plan):
    """The slot an argumentative finding is about — the one whose entry it
    quotes, else the slot it names — or None (it quotes no entry: there is
    nothing else in the plan for it to be about)."""
    members = {s["label"]: s["slots"] for s in sk["strands"] + sk["gates"]}
    ent = slots.entries_of(plan)
    quoted = str(x.entry).strip().lower()
    hit = next((n for n in members.get(x.strand, [x.strand])
                if quoted and (quoted in ent.get(n, "").lower()
                               or ent.get(n, "").lower() in quoted)), None)
    # a strand's label is also its head slot's id: read it as the strand
    return hit or (x.strand if x.strand in ent and x.strand not in members
                   else None)


def assign_changes(findings, sk, plan, tried=None):
    """Each finding of a slot check assigned to the ONE slot a replan may
    change for it. Returns {"by_slot": {slot: [lines]}, "pairs": {pair key:
    slot}, "exhausted": [pair keys], "hubs": {slot: {hub: pairs}}}.

    A pair goes to the slot the judgments put its CARRIER in
    (`carrier_slot`) — the words that make the link — every check afresh,
    so a link still carried by the slot rewritten for it goes back to that
    slot. Only pairs whose votes split (or are missing) are COVERED:
    repeatedly the slot already being changed, else the one in the most of
    them, takes all it sits in; ties go to a slot flagged in its own call,
    then the slot fewer slots depend on, then the later id. A pair a slot
    was changed for PAIR_TRIES times (`tried` {pair key: [slots changed]})
    is EXHAUSTED — no longer replanned, a plan note for its claims. A slot
    KEPT while in HUB_PAIRS or more pairs is a hub: `hubs` names it under
    each slot changed for one of its pairs. An argumentative entry goes to
    its slot (`argument_slot`), a cross-reference to the pointing slot.
    Each pair's line says its attempt: the first changes only the words
    quoted as carrying the link; a later one may change the subject.
    `edit`: the slots whose every finding is a link on its first attempt
    with the words carrying it in that slot — edited in place (passage
    edits), never rewritten whole."""
    hyp, ctx, tried = sk["hyp"], sk["contexts"], tried or {}
    own = findings.get("flagged_in") or set()
    by_slot, chosen, exhausted = {}, {}, []
    edit_ok = {}           # slot -> every finding so far is a first-attempt link here

    def below(n):
        return len(ctx.get(n, ([], [], []))[1])
    split = []
    for (a, b), f in findings["pairs"].items():
        key = ("pair", a, b)
        if len(tried.get(key, [])) >= PAIR_TRIES:
            exhausted.append(key)
        elif (c := carrier_slot(f, (a, b), hyp)) is not None:
            chosen[key] = c
        else:
            split.append(key)
    while split:
        count = {}
        for key in split:
            for n in key[1:]:
                count[n] = count.get(n, 0) + 1
        busy = set(chosen.values())
        pick = min(count, key=lambda n: (n not in busy, -count[n], n not in own,
                                         below(n), -slots._nat(n)[0]))
        for key in [k for k in split if pick in k[1:]]:
            chosen[key] = pick
            split.remove(key)
    for key, pick in chosen.items():
        a, b = key[1:]
        f = findings["pairs"][(a, b)]
        if pick in (f.get("carriers") or {}):
            # quote the words a judgment found in the slot that changes
            f = {**f, "carrier": f["carriers"][pick], "carrier_in": pick}
        done = tried.get(key, [])
        tries = f" — attempt {len(done) + 1} of {PAIR_TRIES}: "
        # the FIRST attempt changes only the words carrying the link (when
        # they are in this slot); a later one may change the subject — the
        # claim phase's passage edit, escalated by the same per-pair count
        edit_ok[pick] = edit_ok.get(pick, True) and not done and f.get("carrier_in") == pick
        if not done:
            again = tries + ("change only the words quoted as carrying it, "
                             "keeping this entry's subject"
                             if f.get("carrier_in") == pick else
                             "the words carrying it are not in this entry: "
                             "write it so it carries no such link")
        else:
            again = tries + ("this slot was rewritten for this pair before and "
                             "still carries the link" if pick == done[-1] else
                             "the other slot was rewritten for this pair "
                             "before; the link is now carried here") + (
                "; you may change this entry's subject")
        by_slot.setdefault(pick, []).append(_pair_line(sk, a, b, f) + again)
    for x in findings["argumentative"]:
        slot = argument_slot(x, sk, plan)
        if slot is not None:
            by_slot.setdefault(slot, []).append(
                f"[{x.strand}] {x.entry!r} is argumentative: {x.note}")
            edit_ok[slot] = False
    for x in findings["cross_refs"]:
        by_slot.setdefault(x.where, []).append(
            f"{x.where} points at {x.other}, which the sketch does not link "
            f"to it: {x.note}")
        edit_ok[x.where] = False
    for x in findings.get("broken_links") or []:
        by_slot.setdefault(x.where, []).append(_link_line(sk, x))
        edit_ok[x.where] = False
    # the hypothesis's definition: its parts are rewritten TOGETHER for any
    # finding on it (one part rewritten alone opens a loophole with the rest;
    # the hypothesis itself is fixed), until DEF_TRIES replans have tried
    defs = _def_items(findings)
    if defs and len(tried.get(DEF_TRIED, [])) < PAIR_TRIES:
        for n in slots.hyp_definition(sk)[1]:
            by_slot.setdefault(n, []).extend(_def_line(sk, x) for _k, x in defs)
            edit_ok[n] = False
        chosen_def = list(slots.hyp_definition(sk)[1])
    else:
        chosen_def = []
        if defs:
            exhausted.append(DEF_TRIED)
    sits = {}
    for a, b in findings["pairs"]:
        for n in (a, b):
            sits[n] = sits.get(n, 0) + 1
    hubs = {}
    for key, pick in chosen.items():
        for h in key[1:]:
            if (h not in (pick, hyp) and h not in by_slot
                    and sits[h] >= HUB_PAIRS):
                hubs.setdefault(pick, {})[h] = sits[h]
    return {"by_slot": by_slot, "pairs": chosen, "exhausted": exhausted,
            "hubs": hubs, "edit": {n for n, ok in edit_ok.items() if ok and n in by_slot},
            "definition": chosen_def}


def _why(sk, key, f, n):
    """Why a finding cost slot `n` its entry, in a few words — what the
    history shows (the full requirement is in the slot's line)."""
    def name(x):
        return "the hypothesis" if x == sk["hyp"] else x
    if key[0] == "pair":
        other = key[2] if n == key[1] else key[1]
        return f"read as linked to {name(other)}: {_clip(f.get('inference', ''))}"
    if key[0] == "link":
        return f"its link with {name(key[2])} did not hold: {_clip(f.note)}"
    if key[0] == "borrow":
        return f"it took {name(key[2])}'s fact for granted: {_clip(f.note)}"
    if key[0] == "xref":
        return f"pointed at {name(key[2])}: {_clip(f.note)}"
    if key[0] == "obj":
        return f"its strand read as one object: {_clip(f.note)}"
    if key[0] in ("def", "defo"):
        return f"the hypothesis's definition did not fit: {_clip(f['note'])}"
    return f"argumentative: {_clip(f.note)}"


def _clip(s, n=160):
    """`s` cut at a word boundary to about `n` characters."""
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


#: the screening tag: a slot that holds this one as a cause and passes its
#: check now — rewriting a cause it rests on is how it starts to leak (s145
#: r11: ~40% of the pairs replans created)
CLEAN_TAG = "clean now — it rests on yours: keep what yours says that it rests on"


def _links_line(sk, plan, n, rewritten, clean=frozenset()):
    """The entries `n` is linked to, by kind and direction, as they stand:
    a linked slot this same replan rewrites is named, not quoted (its entry
    is about to change); one that holds `n` as a cause (an effect, or a
    whole it is a part of) and is in `clean` — it passes its check now —
    carries CLEAN_TAG."""
    hyp, par, ch, off = sk["hyp"], sk["parents"], sk["children"], sk.get("off", set())
    ent = slots.entries_of(plan)

    def show(xs, below=False):
        out = []
        for x in sorted(xs, key=slots._nat):
            tag = (f"; {CLEAN_TAG}" if below and x in clean
                   and x not in rewritten else "")
            if x == hyp:
                out.append(f"the hypothesis ({tag[2:]})" if tag else "the hypothesis")
            elif x in rewritten:
                out.append(f"{x} (also being rewritten)")
            else:
                out.append(f"{x} ({ent.get(x, '')!r}{tag})")
        return "; ".join(out)
    parts = set(sk["defs"].get(n, ("", []))[1])
    wholes = {w for w, (_o, ps) in sk["defs"].items() if n in ps}
    gate_of = {(s, t) for (s, t), ucs in sk["gated"].items() if n in ucs}
    gated_in = {g for (_s, t), ucs in sk["gated"].items() if t == n for g in ucs}
    causes = set(par.get(n, ())) - parts - gated_in
    effects = set(ch.get(n, ())) - wholes - {t for _s, t in gate_of}
    bits = []
    if parts:
        bits.append(f"made of its parts {show(parts)}")
    if wholes:
        bits.append(f"a part of {show(wholes, True)}")
    for s, tt in sorted(gate_of):
        bits.append(f"gates the link {s} -> {tt}: {show([s, tt])}")
    if causes - {c for c in causes if (c, n) in off}:
        bits.append(f"brought about by {show({c for c in causes if (c, n) not in off})}")
    if {c for c in causes if (c, n) in off}:
        bits.append(f"held off by {show({c for c in causes if (c, n) in off})}")
    if {e for e in effects if (n, e) not in off}:
        bits.append(f"brings about {show({e for e in effects if (n, e) not in off}, True)}")
    if {e for e in effects if (n, e) in off}:
        bits.append(f"holds off {show({e for e in effects if (n, e) in off}, True)}")
    if gated_in:
        bits.append(f"its link from a cause is gated by {show(gated_in)}")
    return "    its links: " + "; ".join(bits) if bits else ""


def remember(history, findings, sk, plan, rnd):
    """Add this check's findings to every slot they name: {slot: [{"round",
    "key", "line", "entry"}]} — the entry as it stood when found, so a later
    rewrite of the slot sees what wording failed."""
    ent = slots.entries_of(plan)
    keyed = _finding_keys(findings)
    members = {s["label"]: s["slots"] for s in sk["strands"] + sk["gates"]}
    for key, f in keyed.items():
        if key[0] == "pair":
            names, line = key[1:], _pair_line(sk, key[1], key[2], f)
        elif key[0] == "arg":
            names = members.get(key[1], [key[1]])
            line = f"[{key[1]}] {key[2]!r} is argumentative: {f.note}"
        elif key[0] == "obj":
            names = members.get(key[1], [])
            line = f"[{key[1]}] reads as successive states of one object: {f.note}"
        elif key[0] in ("link", "borrow"):
            names, line = [key[1]], _link_line(sk, f)
        elif key[0] in ("def", "defo"):
            # every part is rewritten for it, so every part remembers it
            names, line = list(slots.hyp_definition(sk)[1]), _def_line(sk, f)
        else:
            names = [key[1]]
            line = (f"{key[1]} points at {key[2]}, which the sketch does not "
                    f"link to it: {f.note}")
        for n in names:
            if n != sk["hyp"]:
                history.setdefault(n, []).append(
                    {"round": rnd, "key": key, "line": line,
                     "why": _why(sk, key, f, n), "entry": ent.get(n, "")})


def rejected_lessons(found, plan, inc_found, inc_plan, sk, rnd):
    """{slot: [history records]} — what a REJECTED plan (`plan`, its check's
    `found`) teaches the next replan, which starts again from the incumbent
    (`inc_plan`, `inc_found`). Only lessons whose other end still exists in
    the incumbent: a NEW pair between a slot the rejected plan rewrote and
    one it left as it is (the rewritten slot's entry linked to it), and a
    new pair between two slots it left as they are, judged in a slot whose
    cause it rewrote (that rewrite unscreened it — the lesson goes to the
    cause). A pair between two rewritten slots refers to entries that no
    longer exist anywhere and is dropped. Each record carries the entry the
    rejected plan wrote and "rejected": True."""
    new_ent, inc_ent = slots.entries_of(plan), slots.entries_of(inc_plan)
    rewritten = {n for n in new_ent if new_ent[n] != inc_ent.get(n)}

    def name(x):
        return "the hypothesis" if x == sk["hyp"] else x
    out = {}
    for (a, b), f in found["pairs"].items():
        if (a, b) in inc_found["pairs"]:
            continue
        touched = {a, b} & rewritten
        why = _clip(f.get("inference", ""), 120)
        if len(touched) == 1:
            n = next(iter(touched))
            u = b if n == a else a
            out.setdefault(n, []).append(f"read as linked to {name(u)}: {why}")
        elif not touched:
            d = f.get("node")
            x = b if d == a else a
            for p in sorted(set(sk["ancestors"].get(d, ())) & rewritten, key=slots._nat):
                out.setdefault(p, []).append(
                    f"with it, {name(d)} became linked to {name(x)}: {why}")
    return {n: [{"round": rnd, "key": ("rejected", n, rnd, i), "line": w, "why": w,
                 "entry": new_ent.get(n, ""), "rejected": True}
                for i, w in enumerate(ws)]
            for n, ws in out.items()}


def _shape_feedback(one_obj, plan, sk):
    """(feedback, slot ids, strand labels) for a SHAPE replan: the complete
    previous plan and the shape audit's one-object strands; each strand
    named is rethought as a whole — every one of its slots — and nothing
    else changes."""
    notes = {}
    for x in one_obj:
        notes.setdefault(x.where, []).append(
            f"reads as successive states of one object: {x.note}")
    fb = ["YOUR PREVIOUS PLAN, in full:", *plan_lines(plan, sk), "",
          "THE PLAN'S SHAPE was audited before any slot was checked, and these "
          "strands need rethinking AS A WHOLE. For each, write a NEW entry "
          "(with its if_false) for EVERY one of its slots — none may come "
          "back as it stands: the entries you would keep are what the strand "
          "converged on. A strand's slots are separate links, so each entry "
          "is a different KIND of thing reached through its own channel — a "
          "person's act, an institution's decision, a physical condition, a "
          "market or legal consequence — never another record, reading, "
          "measurement or account of the object the audit names, nor of the "
          "question's own object (at most one consequence slot reads it). A "
          "consequence slot says what its causes bring about in the world, "
          "not how the same fact shows up in another register. Every other "
          "strand, gate strand and entry is kept exactly as written, whatever "
          "you return."]
    for label in sorted(notes, key=slots._nat):
        fb += ["", f"[{label}]",
               *[f"    - {ln}" for ln in notes[label]], "    its slots:",
               *[f"  {slots.slot_line(sk, n)}" for n in _strand_slots(sk, label)]]
    fb += ["", "Each new entry must still play its slot's ROLE, keep every "
               "link its line names real in the direction the line gives, and "
               "pass THE TEST against the hypothesis and EVERY slot its line "
               "lists — the slots of the strands you keep as much as its own "
               "strand's."]
    return ("\n".join(fb),
            {n for label in notes for n in _strand_slots(sk, label)}, set(notes))


def _plan_feedback(findings, plan, sk, tried=None, history=None, rnd=0):
    """(feedback, slot ids, assignment) for a slot replan: the complete
    previous plan; this check's slot-level findings, EACH ASSIGNED TO ONE
    SLOT by `assign_changes` — the only slots the replan may rewrite;
    under each of them its ROLE (its full line is in the sketch above), the
    entries it is linked to as they stand (a linked slot rewritten in the
    same replan named, not quoted), a WATCH line for every kept hub it was
    paired with, and its earlier entries — each once, with why it was
    replaced (records about its current entry are stale and left out). A
    strand's shape is the shape phase's (`_shape_feedback`)."""
    asg = assign_changes(findings, sk, plan, tried)
    by_slot = asg["by_slot"]
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    # every slot whose own check raised nothing passes it now
    clean = (set(ent) | {sk["hyp"]}) - set(findings.get("flagged_in") or ())
    fb = ["YOUR PREVIOUS PLAN, in full:", *plan_lines(plan, sk), "",
          "THE PLAN CHECK FOUND these problems, each assigned to ONE slot. "
          "Rewrite ONLY the slots named here; every other entry is kept "
          "exactly as written, whatever you return — so "
          "fix each problem inside the slot it is assigned to. For each "
          "slot: its ROLE (its full line is in THE CASE'S SLOTS above), its "
          "current entry, the entries it is linked to as they stand (one "
          "marked \"also being rewritten\" changes in this replan too: keep "
          "the link with what you write for it), what the check found, and "
          "the entries it had before. A link WITH THE HYPOTHESIS matters most: "
          "the slots holding one come first, and within a slot it is listed "
          "first. A slot marked EDIT IN PLACE is changed only by passage "
          "edits — the words that carry its links replaced, every other word "
          "kept; every other named slot gets a new entry."]
    # a pair with the hypothesis first: its slots open the list, its lines
    # open the slot's block
    with_hyp = {s for k, s in asg["pairs"].items() if sk["hyp"] in k[1:]}

    def first(ln):
        return not (ln.startswith("the hypothesis / ") or " / the hypothesis:" in ln)
    for n in sorted(by_slot, key=lambda x: (x not in with_hyp, slots._nat(x))):
        links = _links_line(sk, plan, n, set(by_slot), clean)
        fb += ["", f"  {n} — ROLE: {slots.role(sk, n)}",
               f"    current entry: {ent.get(n, '')!r}",
               f"    if it fails: {alt.get(n, '')!r}",
               *([links] if links else [])]
        fb += [f"    - {'[WITH THE HYPOTHESIS] ' if not first(ln) else ''}{ln}"
               for ln in sorted(by_slot[n], key=first)]
        if n in asg["edit"]:
            fb.append("    EDIT IN PLACE: return `edits` for this slot — each "
                      "replaces ONE passage of its current entry, copied "
                      "verbatim, with the words that stand in its place; "
                      "replace only the words quoted as carrying its links "
                      "(and the fewest around them that must change with "
                      "them); every other word stays.")
        for h, k in sorted(asg["hubs"].get(n, {}).items()):
            fb.append(f"    WATCH {h}: it sits in {k} of this check's linked "
                      f"pairs and is KEPT as written — its subject "
                      f"({ent.get(h, '')!r}) is one several slots keep "
                      f"reaching for. Write this slot so it neither names, "
                      f"nor describes, nor depends on anything in it.")
        # the entries this slot had before — and ones a rejected replan
        # tried — each once with why it went; a record about the CURRENT
        # entry is stale (this check's findings say what holds now)
        gone = {}
        for r in (history or {}).get(n, []):
            if r["entry"] and r["entry"] != ent.get(n):
                g = gone.setdefault(r["entry"], [r["round"], [], False])
                g[1].append(r.get("why") or r["line"])
                g[2] = g[2] or bool(r.get("rejected"))
        if gone:
            fb.append("    ITS EARLIER ENTRIES, replaced — do not bring one back "
                      "or reach for the same thing in other words:")
            for e, (r0, whys, rej) in sorted(gone.items(), key=lambda kv: kv[1][0]):
                fb.append(f"      - check {r0}"
                          + (" (tried in a replan that was rejected)" if rej else "")
                          + f": {e!r} — " + "; ".join(dict.fromkeys(whys)))
    fb += ["", "Write each named slot an entry that passes THE TEST against the "
               "hypothesis and EVERY slot its line lists — not only the slot "
               "named in its finding. For a link on its FIRST attempt, change "
               "only the words the finding quotes as carrying it, keeping the "
               "entry's subject; on a later attempt, or for a "
               "finding that is not a link, write the entry anew as far as it "
               "needs — a different subject if need be. Either way do not reach "
               "for the same thing in other words, nor back to an earlier "
               "entry; the entry still plays the slot's ROLE and keeps every "
               "link its line names real, in the direction the line gives — "
               "never cut off from its own causes or effects — and still covers "
               "what the slots marked \"clean now\" rest on: a slot that holds "
               "it as a cause stays clean only so."]
    if asg.get("definition"):
        op, parts = slots.hyp_definition(sk)
        fb += ["", f"THE HYPOTHESIS'S DEFINITION did not fit, so its parts "
                   f"{', '.join(parts)} are rewritten TOGETHER here — write them "
                   f"as one set, from the hypothesis's own words, so that "
                   + ("together they settle it and it cannot hold without any "
                      "one of them" if op == "and" else
                      "any one of them makes it true and it cannot hold with "
                      "none of them")
                   + ". The hypothesis's text is fixed: only its parts move. "
                     "Each part still keeps every link its line names real and "
                     "passes THE TEST against every slot its line lists."]
    return "\n".join(fb), set(by_slot), asg


def _strand_slots(sk, label):
    return next((s["slots"] for s in sk["strands"] + sk["gates"]
                 if s["label"] == label), [])


# ── stage 1's working state, saved after every step (crash survival) ──────

def _key_dump(k):
    return list(k) if isinstance(k, tuple) else k


def _key_load(k):
    return tuple(k) if isinstance(k, list) else k


def _found_dump(f):
    return {"pairs": [[a, b, info] for (a, b), info in f["pairs"].items()],
            "argumentative": [x.model_dump() for x in f["argumentative"]],
            "one_object": [x.model_dump() for x in f["one_object"]],
            "cross_refs": [x.model_dump() for x in f["cross_refs"]],
            "broken_links": [x.model_dump() for x in f.get("broken_links") or []],
            "definitions": list(f.get("definitions") or []),
            "unconfirmed": f.get("unconfirmed", 0),
            "judged_slots": f.get("judged_slots", 0),
            "flagged_in": sorted(f.get("flagged_in") or ())}


def _found_load(d):
    from .schemas import ArgumentativeEntry, PlanFlag
    return {"pairs": {(a, b): info for a, b, info in d["pairs"]},
            "argumentative": [ArgumentativeEntry(**x) for x in d["argumentative"]],
            "one_object": [PlanFlag(**x) for x in d["one_object"]],
            "cross_refs": [PlanFlag(**x) for x in d["cross_refs"]],
            "broken_links": [PlanFlag(**x) for x in d.get("broken_links") or []],
            "definitions": list(d.get("definitions") or []),
            "unconfirmed": d["unconfirmed"], "judged_slots": d["judged_slots"],
            "flagged_in": set(d["flagged_in"])}


class PlanState:
    """Stage 1's working state — the debate itself, the current plan, the
    shape phase, each slot check's findings and fingerprints, the per-pair
    tries and per-slot history, the round records — written to `path`
    (atomically) after every step, so a run that dies mid-stage-1 resumes
    at the step it stopped in instead of planning afresh. `key` ties the
    state to its graph (its hypothesis and slots); a state for another
    graph, or `resume` False, starts fresh. `path` None keeps it in memory
    only."""
    VERSION = 1

    def __init__(self, path=None, key=None, resume=False):
        self.path, self.key = path, key
        self.d = None
        if resume and path:
            import json
            from pathlib import Path
            try:
                d = json.loads(Path(path).read_text())
            except (OSError, ValueError):
                d = None
            if d and d.get("version") == self.VERSION and d.get("key") == key:
                self.d = d
        self.resumed = self.d is not None
        if self.d is None:
            self.d = {"version": self.VERSION, "key": key, "core": None,
                      "plan": None, "shape": None, "judged": {}, "tried": [],
                      "history": {}, "rounds": [], "checked": [],
                      "next": {"rnd": 0, "do": "check"}}

    @staticmethod
    def graph_key(graph):
        sk = slots.sketch(graph)
        return {"hypothesis": sk["hyp"],
                "slots": sorted((n for s in sk["strands"] + sk["gates"]
                                 for n in s["slots"]), key=slots._nat)}

    def save(self):
        if not self.path:
            return
        import json
        import os
        from pathlib import Path
        tmp = f"{self.path}.tmp"
        Path(tmp).write_text(json.dumps(self.d))
        os.replace(tmp, str(self.path))

    # the pieces the loop works with, in their live shapes
    def judged(self):
        return {a: (v[0], tuple(v[1])) for a, v in self.d["judged"].items()}

    def tried(self):
        return {_key_load(k): list(v) for k, v in self.d["tried"]}

    def history(self):
        return {n: [{**r, "key": _key_load(r["key"])} for r in rows]
                for n, rows in self.d["history"].items()}

    def keep(self, judged=None, tried=None, history=None):
        if judged is not None:
            self.d["judged"] = {a: [fp[0], list(fp[1])] for a, fp in judged.items()}
        if tried is not None:
            self.d["tried"] = [[_key_dump(k), v] for k, v in tried.items()]
        if history is not None:
            self.d["history"] = {n: [{**r, "key": _key_dump(r["key"])}
                                     for r in rows]
                                 for n, rows in history.items()}


def select_branch_subtopics(client, graph, hypothesis, world, tone, *,
                            extra_hint=None, max_rounds=3, log=None,
                            workers=8, state=None):
    """Returns (BranchPlan, findings still open, rounds): the holistic plan
    (every strand and gate strand, one entry per slot), repaired in two
    separate phases. SHAPE FIRST: the shape audit (`audit_plan` scope
    "shape") judges each strand as a whole — a strand whose entries read one
    object — and a strand it flags is rethought by one shape replan (all
    its slots), audited once more; what is left is a plan note. Then the
    SLOT rounds, which never see a strand's shape: each check runs the
    per-slot isolation calls in parallel beside the entry audit
    (argumentative entries, cross-references), and up to `max_rounds`
    replans follow. Each replan starts from the INCUMBENT — the best plan
    checked so far (the fewest findings, a pair with the hypothesis counting
    double, the later on a tie): a check that does not improve on it is
    rejected, and only its lessons travel (`rejected_lessons`), so the
    incumbent never gets worse. A replan sees the whole incumbent plan, its
    findings each assigned to ONE slot (the slot carrying the link; a cover
    only on split votes), and under each assigned slot every finding it was
    part of before; only those slots change. The plan kept is the
    incumbent; its open
    findings, with the shape phase's, are returned (`finding_lines` makes
    them per-slot notes). One record per slot check: {"round", "pairs",
    "argumentative", "one_object" (0), "cross_refs", "judged_slots",
    "repaired", "incumbent" (the check the next replan starts from),
    "shape" on check 0 ({"one_object", "reshaped", "strands", "left"}),
    and "kept" on the plan kept}.

    `state` (a `PlanState`) is saved after every step — the first plan, the
    shape check, the shape replan and its re-check, each slot check and
    each replan — and a resumed one skips every step it already holds."""
    sk = slots.sketch(graph)
    say = log or (lambda *_a, **_k: None)
    st = state or PlanState()
    d = st.d
    import time

    def written(plan, kind, t0):
        n = len(slots.entries_of(plan))
        say(f"plan written ({kind}): {n} slot entr(ies) across "
            f"{len(plan.branch_hints)} strand(s) and "
            f"{len(plan.gate_strands or [])} gate strand(s) in "
            f"{time.monotonic() - t0:.0f} s")

    def keep_plan(plan):
        d["plan"] = plan.model_dump()
        st.save()

    if d["plan"] is None:
        say("planning the case: one call writes every strand, gate strand and "
            "slot entry")
        t0 = time.monotonic()
        plan = _ask_plan(client, sk, hypothesis, world, tone, extra_hint)
        written(plan, "first plan", t0)
        keep_plan(plan)
    else:
        plan = BranchPlan(**d["plan"])
        say(f"resumed stage 1 from its saved state: "
            f"{len(d['checked'])} slot check(s) done, next "
            f"{d['next']['do']} {d['next']['rnd']}")

    # SHAPE FIRST: the shape audit alone; a strand it finds wrong as a whole
    # is rethought (every slot) before any slot is judged, and the reshaped
    # plan audited once more — what is left is a plan note
    def shape_check(label):
        say(f"{label} started: each strand audited as a whole")
        _a, one_obj, _x, _u, _l = audit_plan(client, sk, hypothesis, plan, "shape")
        say(f"{label}: {len(one_obj)} one-object strand(s)")
        return one_obj

    from .schemas import PlanFlag
    if d["shape"] is None:
        shape = shape_check("shape check")
        d["shape"] = {"stage": "checked" if shape else "done",
                      "found": [x.model_dump() for x in shape],
                      "shaped": {"one_object": len(shape), "reshaped": bool(shape)}}
        st.save()
    sh = d["shape"]
    shape = [PlanFlag(**x) for x in sh["found"]]
    if sh["stage"] == "checked":
        fb, allowed, strands = _shape_feedback(shape, plan, sk)
        sh["shaped"]["strands"] = sorted(strands, key=slots._nat)
        say(f"shape replan started: {len(strands)} strand(s) rethought — "
            f"{len(allowed)} slot(s); every other entry kept")
        t0 = time.monotonic()
        plan = _ask_plan(client, sk, hypothesis, world, tone, extra_hint,
                         feedback=fb, previous=plan, allowed=allowed)
        written(plan, "shape replan", t0)
        sh["stage"] = "reshaped"
        keep_plan(plan)
    if sh["stage"] == "reshaped":
        shape = shape_check("shape re-check")
        sh.update(stage="done", found=[x.model_dump() for x in shape])
        sh["shaped"]["left"] = len(shape)
        st.save()
    shaped = sh["shaped"]

    judged, tried, history = st.judged(), st.tried(), st.history()
    rounds = d["rounds"]
    checked = [(n, r, BranchPlan(**pl), _found_load(f))
               for n, r, pl, f in d["checked"]]
    nxt = d["next"]
    by_round = {c[1]: c for c in checked}

    def rank(c):
        return (_weight(c[3], sk), -c[1])
    while nxt["do"] != "end":
        rnd = nxt["rnd"]
        if nxt["do"] == "check":
            found = check_plan(client, graph, sk, hypothesis, plan, judged,
                               workers, say=say, label=f"plan check {rnd}")
            n = _count(found)
            checked.append((n, rnd, plan, found))
            by_round[rnd] = checked[-1]
            # the INCUMBENT: the best plan checked so far — a check that does
            # not improve on it is rejected; only its lessons travel
            inc = nxt.get("inc")
            verdict = ""
            if inc is None or rank(checked[-1]) < rank(by_round[inc]):
                if inc is not None:
                    verdict = f" — better than check {inc}: the next replan builds on it"
                nxt["inc"] = rnd
            else:
                _n0, _r0, pl0, f0 = by_round[inc]
                for slot, recs in rejected_lessons(found, plan, f0, pl0, sk, rnd).items():
                    history.setdefault(slot, []).extend(recs)
                verdict = (f" — no better than check {inc}: rejected, its lessons "
                           f"kept; the next replan starts from check {inc}")
            repair = bool(n) and rnd < max_rounds
            rounds.append({"round": rnd, "pairs": len(found["pairs"]),
                           "argumentative": len(found["argumentative"]),
                           "one_object": len(found["one_object"]),
                           "cross_refs": len(found["cross_refs"]),
                           "broken_links": _n_links(found, False),
                           "borrowed": _n_links(found, True),
                           **({"definition_misfits": len(_def_items(found))}
                              if slots.hyp_definition(sk) else {}),
                           "unconfirmed": found["unconfirmed"],
                           "judged_slots": found["judged_slots"],
                           "repaired": repair, "incumbent": nxt["inc"],
                           **({"shape": shaped} if rnd == 0 else {})})
            say(f"plan check {rnd}" + (" (initial plan)" if rnd == 0
                                       else f" (after replan {rnd})")
                + f": {found['judged_slots']} slot(s) judged — "
                f"{len(found['pairs'])} linked pair(s), "
                f"{len(found['argumentative'])} argumentative entr(ies), "
                f"{len(found['cross_refs'])} cross-reference(s), "
                f"{_n_links(found, False)} broken link(s), "
                f"{_n_links(found, True)} borrowed fact(s)"
                + (f", {len(_def_items(found))} misfit(s) of the hypothesis's "
                   f"definition" if slots.hyp_definition(sk) else "")
                + verdict
                + (" — replanning" if repair else
                   "" if not n else " — left as plan notes"))
            d["checked"].append([n, rnd, plan.model_dump(), _found_dump(found)])
            nxt["do"] = "replan" if repair else "end"
            st.keep(judged=judged, history=history)
            st.save()
            continue
        # a replan of the slots the INCUMBENT's findings are assigned to,
        # starting from the incumbent's plan
        inc = nxt.get("inc", rnd)
        n, _r, plan, found = by_round[inc]
        fb, allowed, asg = _plan_feedback(found, plan, sk, tried, history, rnd)
        if inc not in nxt.setdefault("remembered", []):
            remember(history, found, sk, plan, inc)
            nxt["remembered"].append(inc)
        if not allowed:
            rounds[-1]["repaired"] = False
            say(f"replan {rnd + 1} skipped: every open finding has had its "
                f"tries — left as plan notes")
            nxt["do"] = "end"
            st.save()
            break
        for key, slot in asg["pairs"].items():
            tried.setdefault(key, []).append(slot)
        if asg.get("definition"):
            tried.setdefault(DEF_TRIED, []).append(rnd)
        say(f"replan {rnd + 1} started: {n} finding(s), assigned to "
            f"{len(allowed)} slot(s)"
            + (f" ({len(asg['edit'])} edited in place)" if asg.get("edit") else "")
            + (f"; {len(asg['exhausted'])} pair(s) out of tries, left as "
               f"plan notes" if asg["exhausted"] else "")
            + " — every other entry kept")
        rounds[-1]["changed_slots"] = sorted(allowed, key=slots._nat)
        rounds[-1]["edited_slots"] = sorted(asg.get("edit") or (), key=slots._nat)
        rounds[-1]["exhausted"] = len(asg["exhausted"])
        t0 = time.monotonic()
        plan = _ask_plan(client, sk, hypothesis, world, tone, extra_hint,
                         feedback=fb, previous=plan, allowed=allowed,
                         edit=asg.get("edit") or ())
        written(plan, f"replan {rnd + 1}", t0)
        nxt.update(rnd=rnd + 1, do="check")
        st.keep(tried=tried, history=history)
        keep_plan(plan)
    # the plan kept: the incumbent — the fewest findings, a pair with the
    # hypothesis counting double (those links matter most), the later on a tie
    n, best, plan, found = min(checked, key=rank)
    rounds[best]["kept"] = True
    if best != checked[-1][1]:
        say(f"plan check: keeping the plan from check {best} ({n} finding(s), "
            f"{_hyp_pairs(found, sk)} with the hypothesis) — later replans did "
            f"not improve on it")
    # what the shape phase left open travels with the slot findings as notes
    found = {**found, "one_object": shape}
    return plan, found, rounds


def select_topic(client, graph, *, seed_topic=None, domain_hint=None,
                 tone_hint=None, negate_hypothesis=False, max_rounds=3,
                 log=None, workers=8, state_path=None, resume=False):
    """Return a Topic. `seed_topic` (a dict from topics.py with
    hypothesis/world/tone) is used if given; otherwise the model invents the
    debate. Branch sub-topics are always chosen by select_branch_subtopics.

    `negate_hypothesis` frames the hypothesis as a negation containing "not": a
    bank topic uses its hand-written `hypothesis_neg`; an invented topic
    gets the negation variant of the framing prompt.

    `state_path`: where stage 1 saves its working state after every step
    (`PlanState`); with `resume`, a saved state for this graph is picked up
    where it stopped — the debate itself included, so an invented
    hypothesis survives a crash."""
    st = PlanState(state_path, PlanState.graph_key(graph), resume)
    core = st.d["core"]
    if core is not None:
        hypothesis, world, tone = core["hypothesis"], core["world"], core["tone"]
    elif seed_topic is not None:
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
        hd = slots.hyp_definition(slots.sketch(graph))
        if hd:
            user += (f"\nThe HYPOTHESIS is a DEFINITION over {len(hd[1])} parts "
                     f"({hd[0].upper()}): choose one that is exactly "
                     + (f"the combination of {len(hd[1])} separate conditions, true "
                        f"only when all of them hold (a term defined by its "
                        f"elements)" if hd[0] == "and" else
                        f"what any one of {len(hd[1])} separate ways would make "
                        f"true, and false when none holds"))
        if domain_hint:
            user += f"\nDomain hint from the user: {domain_hint}"
        if tone_hint:
            user += f"\nTone hint: {tone_hint}"
        made = client.structured(kind="topic", schema=TopicCore,
                                 system=topic_system(negate_hypothesis, gated),
                                 user=user)
        hypothesis, world, tone = made.hypothesis, made.world, made.tone
    if core is None:
        st.d["core"] = {"hypothesis": hypothesis, "world": world, "tone": tone,
                        "negate_hypothesis": bool(negate_hypothesis)}
        st.save()

    plan, found, rounds = select_branch_subtopics(
        client, graph, hypothesis, world, tone, extra_hint=domain_hint,
        max_rounds=max_rounds, log=log, workers=workers, state=st)
    sk = slots.sketch(graph)
    ids = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}
    lines = finding_lines(found, sk, plan)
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
