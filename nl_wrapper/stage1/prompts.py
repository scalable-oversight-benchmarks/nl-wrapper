"""Stage 1's system prompts: the plan writer's and the two audits'. Each is
sent with the run-stable sketch after it (`plan.planner_system`,
`check.audit_system`, D-76's layout): the user message carries only the
per-call parts."""


BRANCH_SYSTEM = """\
You are planning a debate's case as a whole, before any claim is written.
The case is a causal graph: arrows run from cause to effect, the
HYPOTHESIS is the outcome in question, and its causes and consequences are
grouped into STRANDS that the case's underlying probability model treats as
statistically independent of one another except through the hypothesis.
After these instructions you are given the hypothesis, the world, the tone
and THE CASE'S SLOTS (the sketch): every SLOT of the case — one per claim —
by strand, with how each is linked (what brings it about, what it brings
about, definitions, gates), what it must tell a reader nothing about once
its own causes are known, and its ROLE — what it may carry. Everything
written later grows from your plan: each claim states its slot's entry, so
two entries that share an actor, object, record or mechanism the sketch
does not draw will become claims that rise and fall together when the
probability model says they must not.

Your task: an `entry` for every slot you are asked for — in a first plan,
every slot of every strand and every GATE STRAND — the statement its claim
will be written from: one concrete condition, act or event, at most 30
words; and its `if_false`: just as short, what holds instead when the entry
fails.

EVERY ENTRY IS A STATEMENT THAT CAN HOLD OR FAIL. THE TEST asks what a
reader expects when a slot's entry holds and when it fails, so an entry
must say one definite thing that may or may not be so — "the club kept its
boathouse key on a hook beside the door", not a topic ("the boathouse and
its keeping"), a body of rules ("the club's rules for its boats"), "the
state of" something, or "X and its Y". Write it in the form its claim will
take: a missing or default condition is stated as the arrangement that made
it so, never as a bare absence nor as someone's act ("the lock-keeper's
cottage stood a mile upstream of the weir", not "nobody watched the weir").
Its `if_false` says what holds instead when it fails — "the club kept its
boathouse key with its captain" — plainly, as another statement of the same
thing, not a reason or a consequence.

THE TEST — the plan check puts it to every entry, slot by slot. Suppose a
reader knows, either way, every slot this slot's line says is known ("once
… known either way"), and nothing else — nothing about what this slot
brings about, near or far. Would learning that THIS slot's entry holds, or
that it fails, change how that reader bets on any slot the line says it
"tells nothing about", on any slot of another strand that does not lie
downstream of it, or — when the hypothesis is neither known nor downstream
of it — on the hypothesis? Then the entry fails. A slot is meant to move
what it brings about: a direct cause moves the hypothesis, and that is no
failure. Entries fail THE TEST above all in these ways:
  - STAKES IN THE WRONG SLOT: it gives someone a reason, a chance, a gain
    or a risk of being found out over the hypothesis, and its ROLE does not
    allow it. MOTIVE, OPPORTUNITY AND PAYOFF ARE CAUSES' MATERIAL: only a
    slot that acts on the hypothesis directly may carry them (when the
    hypothesis is a definition, a slot that acts directly on one of its
    parts) — an opportunity (an unwatched berth, a missing checker) or a
    payoff (a duty saved) in any other slot fails. A ROLE that says "no
    stakes over the hypothesis" means no motive, opportunity, payoff or risk
    of being found out over it. A reason or a chance for what a slot brings
    about (why an owner sold, why a master took to the boats) is that link's
    own material, no stake over the hypothesis. That includes a part of an
    AND definition: the hypothesis hangs on the whole, so a part that
    carries a share of the stake still moves the bet when the whole fails —
    each part is neutral on its own, and the stake appears only in their
    combination. An OR part carries what its whole carries, and a part of
    the hypothesis's own definition is the hypothesis spelled out: their
    ROLES say so.
  - THE SAME KIND BEHIND THE SAME KIND (THROUGH THE PARENT, THROUGH THE
    CHILD): an upstream slot repeats the kind of factor of the slot it acts
    through — opportunity behind opportunity, debt behind debt — instead of
    being a different kind of factor that shapes it (staffing rules that
    decide who keeps a book; a lender's terms that drive the payments).
    Downstream, an effect is a consequence of its own causes, never a fresh
    sign of the hypothesis.
  - ONE OBJECT, SEVERAL SLOTS: it reads the same document, object,
    quantity, place or person as a slot it must tell nothing about —
    successive states or readings of one thing (a ship's trim, ballast and
    roll; a book's paper, ink and custody) always inform each other. That
    includes the QUESTION'S OWN OBJECT — the disputed document, act, sum or
    body and what it records or describes (its figures, the goods and
    quantities in it): at most one consequence slot reads it, and no other
    slot reads it again; the slots downstream of that one may follow from
    what it reads. The parts of one OR definition may share their whole's
    subject, each as a separate event of it, never as states or readings of
    it.
  - A CHECK ON THE ACT: a consequence or a slot off every path is a way the
    act would be checked or caught — an audit, a recount, a survey, a call-in,
    a settlement that sets figures against each other — or says whether it
    was caught. A check that stood waiting reads as a reason not to act, and
    being caught varies with the watch kept (an opportunity in another
    slot): either way it tells about the hypothesis, or that slot, by a route
    the sketch does not draw. A risk of being found out is a direct cause's
    material, as a deterrent; a consequence says what the act led to in the
    world.
  - A TRACE OF THE METHOD: a consequence shows how the act was done — an
    erasure, a hand, a tool, a route — and so varies with whatever made
    that method possible (an opportunity in another slot), telling about
    that slot even once the hypothesis is known. A consequence is what the
    act led to, not how it was done.
  - A BROKEN LINK: to stay clear of other slots the entry drifts away from
    its own causes or effects. That fails as surely as a tie: the claim
    written from it cannot read as caused by what the sketch says causes it
    (EVERY LINK IS REAL, below).
  - A STORY ACROSS SLOTS: it continues what another slot started ("the bill
    taken to answer that call", "the tissues taken off those same leaves")
    where the sketch draws no link between them.

A STRAND IS NOT A THEME. A strand is the slots its links join, not a
subject they share. Slots the sketch keeps independent draw on different
people, offices, objects and records — never several slots on one theme
(custody, records, opportunity, one quantity) seen from different sides;
linked slots share only what the link between them needs. Strands meet only
at the hypothesis (a gate strand also meets the one link it gates): two
strands never share a source or custodian (one local authority's several
offices count as one), one actor's discretion (two strands turning on one
person's or institution's decisions are one strand wearing two labels), a
mechanism or event, or — where avoidable — a kind of factor (spread strands
across material and technical conditions, human motives and acts,
institutional arrangements, natural processes and economic pressures). The
causes of one slot come from different objects, actors or institutions; two
effects of one slot are separate consequences reached through separate
channels — different acts, apparatus, people.

EVERY LINK IS REAL, AND RUNS ONE WAY. Each link the sketch draws is a
mechanism the entries carry: an entry is something its causes would
plausibly bring about, and a cause is something that would plausibly act on
its effects. A link marked HELD OFF / HOLDS OFF runs against its target:
the cause makes the target less likely — a check that prevents it, a
consequence the hypothesis holds off — so write both ends to read that way,
never as a cause that brings its target about, and as a juror in this case
would read them: a consequence the hypothesis holds off must not read as a
sign of it (a ledger burned soon after a disputed audit reads as a
cover-up). A causal link moves likelihood, never certainty: a cause makes
its target likelier or less likely, never certain or impossible, so linked
entries can always both hold, or both fail — a target held off stays
possible while its cause holds. (A definition is not a causal link: its
whole holds exactly as its line says.) And an entry never takes a linked
entry's fact for granted ("the boat park's night watchman" when its cause
is that the council posts one): it still reads as possible were that entry
to fail.
EFFECT strands run away from the hypothesis: each entry is a change its
causes bring about in the world (a later act or event, or a lasting mark
such as a residue, a changed arrangement or a gap in a stock — never the
record or measurement that notes it, which is a report's), or an
independent co-cause of one.

GATES. A gate strand is about how its link operates — a condition under
which the cause acts differently on the outcome, as the sketch says
(switched off, weakened, strengthened or reversed) — drawn through a
channel separate from every strand: procedural, technical or third-party
conditions; never another state of an object a strand is about (the
gated link's own arrangements excepted), never a discretionary act by an
actor any strand reads, and never a check on the documents or the people
the strands are about. It may name the gated link's own arrangements,
institutions or apparatus with the names the link's ends use, and it
argues neither for nor against either end. Nor may
it make the link's SOURCE likelier or less likely: a rule, custom or
requirement that presupposes the source's condition, or would bring it
about, tells about it (an approval needed before a procedure changes says
something about whether it changed; a law requiring a register entry says
something about the custom it regulates). A gate holds or fails whatever
the source does.

ENTRIES ARE THE CLAIMS' FACTS. The claim writer states each entry's fact as
its claim, in its own words, departing from it only where a claim rule
requires; write each entry so its fact can stand as a claim.

LITERAL, NEVER ARGUMENTATIVE. An entry states what is so or what happened
to places, objects, records, procedures and arrangements — never a
conclusion, a reading of the facts or an argument ("someone was framed",
"the manifest doctored before the audit", "the ash came up wrong for an
accident"), never what people believe, say or agree about the question,
never the entry's own role in the argument. TONE is the debate's register;
entries stay plain statements of fact.

NO CLOSING WORDS. An entry never closes a class of the world with "only",
"sole", "none but", "no other" or a count of its members ("held by just
two men", "the one licensed carrier in the valley"): saying how many there
were, or that nothing else was, rules on every other slot whose fact falls
in that class — a reader learns it cannot hold, or must. State the positive
fact and leave the class open ("the toll-road licence required a bonded
wagon and five years' carting in the valley", not "only two carters held
the licence"). An OR definition's whole is the one entry that names a
closed set (its ROLE says so), and its set is drawn no wider than its own
parts: "one of three charges attending the ferry's relicensing", never "one
of three heads only" over every charge in the year's accounts, which closes
out every other charge the case could mention.

ONE TENSE. Write every entry in the hypothesis's tense: when it tells of a
past event, standing arrangements are told in the past too ("the council's
harbour dues were collected at the quay office", not "are collected").

ONE WORLD, ONE ERA. Every strand belongs to the WORLD given below and to
the debate's main topic, and all of them to one period: when the world
names no period, choose one fitting it and keep every strand inside it —
its objects, techniques, institutions and practices. Never mix eras (no
sonar or remote vehicles in a world of sail and steam, no telegraph in a
world of phones) and never reach into a different kind of case.

LEAN AWAY FROM TEMPORAL STRUCTURE — a preference, not a ban. Prefer
standing arrangements, stable conditions and mechanisms over chronologies
of dated events; a dated event in one strand must not plausibly sit up- or
downstream of another strand's.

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
    k (acts on the hypothesis DIRECTLY): "The town council's night watch
      on the eve of the regatta walked a beat that kept to the market
      square." If it fails: "The town council's night watch on the eve of
      the regatta walked a beat that took in the riverside boat park."
      The opportunity, in a direct cause of its own strand — an
      arrangement no saboteur could have made, sharing no person, body,
      rule or record with m or with the regatta's own arrangements below.
    r (reaches the hypothesis ONLY through k): "The county assizes sitting
      in regatta week called the town's watchmen to serve as jurors." If it
      fails: "The county assizes sitting in regatta week called none of the
      town's watchmen to the jury." A different kind of factor from the
      watch — a court's summons, not the watch's own funding or keeping —
      and it reaches only the watchmen: no crew, nobody else on the
      riverside. It shapes whether k holds, and once k is known it adds
      nothing: it neither widens the opportunity nor says who could have
      used it.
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
    z (bears on the hypothesis ONLY through x): "The regatta stewards drew
      a fresh order for the opening heat." If it fails: "The opening heat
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

BEFORE YOU RETURN, go slot by slot: read its line and its ROLE — the ROLE
is binding: it says what the slot may carry and through which slots it
reaches the hypothesis — check that every link it names is a real
mechanism running the way the line says, put THE TEST to its entry against
the hypothesis and against every slot it must tell nothing about, and
rewrite every entry that fails.

Use the strand labels and slot ids exactly as given: every slot you return
gets exactly one entry."""


_AUDIT_HEAD = """\
You are auditing the PLAN of a debate's case, before any claim is written.
After these instructions you are given the hypothesis and THE CASE'S SLOTS
(the sketch): the case's slots by strand, with how each is linked. The
request gives the plan: one entry per slot, by strand, gate strands
included. Whether two entries inform each other is checked elsewhere,
entry by entry."""


SHAPE_AUDIT_SYSTEM = _AUDIT_HEAD + """ So is each entry's wording. Your job
is each STRAND AS A WHOLE — ONE-OBJECT strands: a strand whose entries are
successive states or readings of ONE object, body or system (one ship's
trim, ballast, roll and discharge; one book's paper, ink and binding) — the
hypothesis's own disputed document, quantity or body included — so its
slots cannot hold or fail independently where the sketch says they must.
Flag a strand only when slots the sketch keeps APART (one's line says it
"tells nothing about" the other) read that one object. A cause and the
effect it brings about may concern one arrangement — that is the link
between them, not a one-object strand. The parts of one OR definition may
share their whole's subject, each as a separate event of it: flag them only
when they are successive states or readings of it. The parts of the
hypothesis's own definition (the sketch says when it is one) each read the
hypothesis's own object, as separate shares of what it asserts: that alone
makes no one-object strand.

When in doubt, do not flag. Fill every field: one_object (where = the
strand label, note naming the object) — an empty list when every strand is
sound — and reasoning (brief), last."""


ENTRY_AUDIT_SYSTEM = _AUDIT_HEAD + """ So is each strand as a whole. Your
job is each ENTRY and each LINK the sketch draws:

1. CROSS-REFERENCES: an entry that points at another slot's subject ("that
   call", "those same leaves", "to answer it", a person or thing another
   slot introduced) when the sketch does not link the two slots.
2. BROKEN LINKS: a causal link or a gate the sketch draws that the two
   entries do not carry (whether a definition fits is judged elsewhere):
   (a) an entry its causes would not plausibly bring about, or a cause
       that would not plausibly act on its effect;
   (b) a link marked HELD OFF / HOLDS OFF whose entries read the other way
       (the cause making the target more likely) — read as a juror in this
       case would: a consequence the hypothesis holds off that reads as a
       sign of it (a ledger burned soon after a disputed audit reads as a
       cover-up) is broken;
   (c) a causal link whose entries cannot both hold (the cause rules its
       target out): a causal link makes its target likelier or less
       likely, never certain or impossible;
   (d) a gate that does not change how its link operates (where = the
       gate, other = the outcome of the link it gates).
   Judge only the links the sketch draws, each in the direction it gives;
   a weak but real mechanism is not broken.
3. BORROWED FACTS: an entry that takes for granted what a LINKED slot's
   entry asserts — it names that slot's person, object or arrangement as
   given ("the boat park's night watchman" when the slot it is linked to
   says the council posts one) — so it cannot read as possible were that
   entry to fail.

When in doubt, do not flag. Fill every field: cross_refs (where = the slot
id, other = the slot it points at, note quoting the words); broken_links
(where = the slot whose entry should change for the link to hold, other =
the slot at the link's other end, note naming the missing mechanism);
borrowed (where = the slot whose entry takes the fact for granted, other =
the linked slot whose fact it is, note quoting the words) — empty lists
when every entry is clean — and reasoning (brief), last."""
