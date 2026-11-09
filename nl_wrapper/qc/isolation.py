"""The isolation checks: a claim says nothing beyond its causes about the
claims the graph leaves unconnected to it (stage 2's isolation check,
stage 1's per-slot plan isolation), and a gate acts only on how its link's
cause acts, never on the outcome alone (gate alone).

Isolation is the local Markov property (D-24): every claim is independent
of its non-descendants given its parents. Over the CLAIMS (reports stay
unknown: the check runs in the claim phase, before any report exists), for
each claim A: its parents are HELD (known either way), its descendants stay
UNKNOWN, and every other claim is a target. A judge that finds A and a
target informing each other has found a link the graph lacks. One call per
claim, all its targets at once; each (A, target) pair decided by
`majority`. A confirmed link is a finding (rewrite the claim whose text
carries it); an unconfirmed one is advisory.
"""

from .. import gating
from ..util import natural_key
from .factors import CHANGE_OF
from .geometry import claim_list, claim_marks, gated_outcomes, hypothesis_of, isolation_contexts
from .judge import (
    as_rows,
    finalize,
    hint_line,
    majority,
    run_guarded_jobs,
    run_jobs,
    split_by_confirmed,
)

ISOLATION_CHECK_SYSTEM = """\
You are checking one claim of a fictional case file against the case's
other claims. THE CASE'S CLAIMS, after these instructions, are every claim
of the case file; one of them is the question in dispute. NONE of them is
known to be true: each is a claim the case puts forward, which may or may
not hold. Do not read the list as a record of what happened.

Each request names the CLAIM UNDER TEST and may name:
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
A GATE claim (marked in the list with the link it changes) may name the
objects, people and arrangements of that link's two claims: a gate acts
through its link's own machinery by design, so sharing them is not a
link. A "little something" between two claims of one story is not a
link. Most claims inform none of the claims to check: when in doubt,
report nothing.

A request may end with a NOTE from an earlier reading of the whole case
about one pair: it is a lead, not a verdict. Judge the pair yourself.

Fill EVERY field of the structured output, in this order:
- links: one entry per claim to check that the claim under test informs
  or is informed by, each with
  - other: that claim's id exactly as listed;
  - inference: one line, what a careful reader would infer about the one
    from the other;
  - carrier: the FEWEST words that carry it — a name, a phrase, a figure —
    quoted exactly from one of the two texts; quote a whole claim only
    when the link is that claim's whole subject, not any words in it;
  - carrier_in: the id of the claim whose text holds those words (the
    claim under test's or the other's);
  - excludes: true only when the two CANNOT BOTH HOLD — every way one
    holds makes the other false (a mill that stood idle the whole week,
    against flour it ground that week).
  Leave links empty when nothing links them.
- reasoning (brief), last."""


def isolation_case_system(glossary, hyp_id=None, intro=None, heading="THE CASE'S CLAIMS",
                          marks=None):
    """The isolation check's system prompt: the instructions, then THE CASE'S
    CLAIMS — every claim, the question in dispute marked (and, with
    `marks` = `geometry.claim_marks`, each gate with its link) — the same
    for every claim of one pass (the cached prefix). `intro` / `heading`:
    the plan check's own (PLAN_ISOLATION_SYSTEM)."""
    marks = dict(marks or {})
    if hyp_id is not None:
        marks[hyp_id] = " (the question in dispute)"
    lines = [intro or ISOLATION_CHECK_SYSTEM, "", heading, ""]
    lines += claim_list(glossary, marks)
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
                    quote_held=False, hints=None, gate_notes=()):
    """Blind-judge one claim against every target at once (`held`, `unknown`,
    `targets`: one `isolation_contexts` row). A link counts only when it
    names a target and quotes a carrier; each (claim, target) pair is
    decided by `majority`. Returns [] on pass, else one entry for the
    confirmed links (a finding) and/or one for the unconfirmed (advisory),
    each listing its links with the held and unknown claims. `gate_notes`:
    lines appended to the request (the plan check's `plan_gate_note`)."""
    from ..schemas import IsolationVerdict
    system = system or isolation_case_system(glossary, hyp_id)
    user = isolation_user(node_id, glossary[node_id], held, unknown, targets,
                          noun=noun, held_texts=glossary if quote_held else None)
    if gate_notes:
        user += "\n\n" + "\n".join(gate_notes)
    if hints:
        user += "\n\n" + "\n".join(hint_line(h, (node_id, o))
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
                               "excludes": x.excludes})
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
    ctx = (f"with {', '.join(held)} known either way, " if held else "")
    return [finalize({"check": "isolation_gate", "node": node_id, "held": list(held),
                      "unknown": list(unknown), "links": rows}, done,
                     ctx + "; ".join(f"{node_id} informs {r['other']} ({r['inference']}): "
                                     f"{r['carrier']!r} in {r['carrier_in']}" for r in rows))
            for done, rows in split_by_confirmed(
                [r for _o, r in sorted(first.items())], lambda r: r["other"] in confirmed)]


def run_isolation_check(client, graph, glossary, workers, only=None,
                       prime=True, contexts=None, hints=None):
    """Gate every claim with targets against them (`check_isolation`), one
    system prompt for the whole pass. `only` restricts to the given claim
    ids; `contexts` is `isolation_contexts(graph)` when the caller already
    has it. Returns (checked claims, failures)."""
    contexts = contexts if contexts is not None else isolation_contexts(graph)
    hyp = hypothesis_of(graph)
    system = isolation_case_system(glossary, hyp, marks=claim_marks(graph))
    jobs = {}
    for a, (held, unknown, targets) in contexts.items():
        if a not in glossary or (only is not None and a not in only):
            continue
        targets = [t for t in targets if t in glossary]
        if not targets:
            continue
        mine = {o: h for o, h in ((hints or {}).get(a) or {}).items() if o in targets}
        jobs[a] = ({"check": "isolation_gate", "node": a},
                   lambda a=a, held=held, unknown=unknown, targets=targets, mine=mine:
                   check_isolation(client, a, glossary, held, unknown, targets,
                                   system=system, hyp_id=hyp, hints=mine))
    return run_jobs(jobs, workers, prime=prime)


def hyp_tie_pairs(graph, contexts=None):
    """{claim: its held causes} for every claim the isolation contexts test
    against the question in dispute: a claim neither cause nor descendant
    of it (D-167)."""
    contexts = contexts if contexts is not None else isolation_contexts(graph)
    hyp = hypothesis_of(graph)
    return {a: held for a, (held, _u, targets) in contexts.items()
            if hyp is not None and a != hyp and hyp in targets}


def run_hyp_tie_check(client, graph, glossary, workers, only=None, prime=True,
                      pairs=None):
    """Each claim against the question in dispute, its own causes held
    (`check_isolation` with one target, call kind qc_hyp_tie, D-167). The
    judge reads only the claim, its causes and the hypothesis, so a claim is
    judged again only when one of those changes. Returns (checked claims,
    failures)."""
    hyp = hypothesis_of(graph)
    pairs = pairs if pairs is not None else hyp_tie_pairs(graph)
    jobs = {}
    for a, held in pairs.items():
        if (only is not None and a not in only) or a not in glossary or hyp not in glossary:
            continue
        held = [h for h in held if h in glossary]
        mine = {n: glossary[n] for n in (a, *held, hyp)}
        system = isolation_case_system(mine, hyp)
        jobs[a] = ({"check": "hyp_tie_gate", "node": a},
                   lambda a=a, held=held, mine=mine, system=system: [
                       {**f, "check": "hyp_tie_gate"} for f in check_isolation(
                           client, a, mine, held, [], [hyp], system=system, hyp_id=hyp,
                           kind="qc_hyp_tie")])
    return run_jobs(jobs, workers, prime=prime)


PLAN_ISOLATION_SYSTEM = """\
You are checking the PLAN of a fictional debate's case before any claim is
written. Each ENTRY below is the statement one claim of the case will be
written from — a condition, act or event that may hold or fail; one of them
is the question in dispute itself. NONE of them is known to be true: each
claim may or may not hold. Each entry is shown with what holds instead
when it fails.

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
would change, for a careful reader, how likely the other is: the two are
TIED. In a plan the ties are, above all:
- STAKES: one entry gives someone a reason, a chance, a gain or a risk of
  being found out over what the other is about (with the question in
  dispute: a motive, an opportunity, a payoff, or a way it would be
  detected);
- ONE CAUSE BEHIND BOTH: both would come from one unstated condition (one
  person's circumstances, one office's practice), so a reader expects them
  to hold or fail together — or one entry widens the same kind of factor
  the held entries already give (opportunity behind opportunity, debt
  behind debt). Two entries that are merely ALIKE (two bodies keeping loose
  ledgers, two rules of a similar sort) are NOT tied;
- ONE OBJECT: both examine, record, measure, keep or handle the same
  document, object, quantity, place or person — the question's own
  disputed object included (naming the question's own people or disputed
  object is no tie; two entries that each examine, record or handle it
  are);
- A STEP OR A SIGN: one causes, enables or predicts the other, is a step
  or a consequence of it, or reads as a sign of or verdict on it;
- A STORY: one continues or presupposes what the other describes.
The tie may sit in either entry. A request may end with a GATE or a
DEFINITION line about pairs it names: it says what those two may share.

COMMON EFFECTS ARE NO TIE. Two entries that are each a possible cause of
the same outcome do NOT inform each other while that outcome is unknown —
and it is unknown here: it is among the entries to assume nothing about,
or not in the request at all. Never reason that one entry "explains" an
outcome so that the other is "less needed": nothing is known about the
outcome.

Report only a tie a careful reader would actually ACT ON. Never count what
every entry of one case shares by design — its world, its period, and the
bare names the question in dispute itself uses (its people, as names) —
nor a connection that runs only through the held entries. When in doubt,
report nothing.

Fill EVERY field: links — one per entry to check that the entry under
test is tied to, each with other (its id exactly as listed), inference
(one line: what a reader would infer about the one from the other),
carrier (the FEWEST words that carry it, quoted exactly from one of the two
entries), carrier_in (the id of the entry holding those words) and
excludes (true only when the two CANNOT BOTH HOLD — every way one holds
makes the other false: a mill that stood idle the whole week, against flour
it ground that week); leave links empty when nothing ties them — and
reasoning (brief), last."""


GATE_ALONE_SYSTEM = """\
You check ONE GATE of a fictional case file. A gate sits on one causal
link, a cause X acting on an outcome Y: while the gate holds it may
change ONLY how X acts on Y (switch the link off, weaken, strengthen or
reverse it). You get X, Y, the gate G and the change G makes to the link.
Each of X, Y and G is a claim, or a planned entry shown with what holds
instead when it fails, in brackets.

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
  entered", G "the strongroom corridor lay outside the beat the night
  watch patrolled". G names the watch and the strongroom, but it only stops
  the stand-down mattering; with no watch in the story, G says nothing
  about entry.
  ACTS ALONE: G "the strongroom's lock had been broken for a month". Entry
  is likelier whatever the watch did.

Answer acts_alone (true or false), words (the fewest words of G that carry
the tie, quoted exactly; empty when there is none) and a one-paragraph
reason."""


def check_gate_alone(client, g, s, t, texts, effect, kind="plan_gate_alone"):
    """Does gate g, apart from changing how s acts on t, move t by itself?
    One dedicated judgment (`GATE_ALONE_SYSTEM`, D-30), decided by `majority`.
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
    return [finalize({"check": "gate_alone", "node": g, "held": [], "unknown": [],
                      "links": [row]}, bool(confirmed),
                     f"{g} gates {s} -> {t} and moves {t} by itself: {first.reason.strip()}")]


def run_gate_alone_check(client, graph, glossary, workers, only=None, prime=True):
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
            jobs[key] = ({"check": "gate_alone_gate", "node": g, "key": [g, s, t]},
                         lambda g=g, s=s, t=t, eff=eff: check_gate_alone(
                             client, g, s, t, glossary, eff, kind="qc_gate_alone"))
    res = run_guarded_jobs(jobs, workers, prime=prime)
    fails = []
    for (g, s, t), r in res.items():
        for f in as_rows(r):
            fails.append({**f, "check": "gate_alone_gate", "key": [g, s, t],
                          "gate": g, "source": s, "target": t})
    return list(jobs), fails


GATE_STRAND_SYSTEM = """\
You check the strand of ONE GATE of a fictional case file. A gate G sits on
one causal link, a cause X acting on an outcome Y: while G holds it changes
ONLY how X acts on Y. G's strand is the other claims that bear on G, its
causes and their own causes. They are meant to reach the link ONLY THROUGH
G: once G is known, they add nothing more about it.

You get X, Y, G, the change G makes to the link while it holds, and the
other claims of G's strand.

The question, for each strand claim M: with G known either way, holding
or not, does M have any additional influence on the gated link? That is,
does learning M still change how a careful reader expects X to act on Y,
or make Y likelier or less likely, beyond what knowing G already tells
them? What M does to the link by making G likelier or less likely is G's
work, never a finding. M influences the link of its own when its wording
speaks to how X acts on Y, to X's or Y's own arrangements, or to Y
itself. Naming the link's setting (its people, places, institutions) is
no influence by itself.

When in doubt, do not flag. Fill every field: claims, one entry per listed
strand claim, with claim (its id exactly as listed), adds (true or false),
words (the fewest words of M that carry the influence, quoted exactly;
empty when none) and why (one line); then reasoning (brief)."""


def gate_strand_claims(graph, g):
    """The claims of gate `g`'s strand other than `g` (its side-debate,
    `pf_core.gate_cluster`; a gate nested in it has a strand of its own)."""
    from .. import pf_core
    return sorted(set(pf_core.gate_cluster(graph, g)) - {g}, key=natural_key)


def check_gate_strand(client, g, s, t, texts, strand, effect):
    """With gate g known either way, does any claim of its strand still bear on the
    link s -> t by itself (D-151)? Decided per claim by `majority`. Returns
    [] or one row per confirmed or unconfirmed group, in the isolation
    shape: each link names the strand claim (`carrier_in`) and its words."""
    from ..describe import quote
    from ..schemas import GateStrandVerdict
    change = CHANGE_OF.get(effect or "removed", "switched off")
    user = "\n".join([f"X (the cause) — {s}: {quote(texts[s])}",
                      f"Y (the outcome) — {t}: {quote(texts[t])}",
                      f"G (the gate) — {g}: {quote(texts[g])}",
                      f"While G holds, the link is {change}.", "", "G's strand:",
                      *(f"  - {m}: {quote(texts[m])}" for m in strand)])

    def adds(v):
        return {x.claim.strip(): x for x in v.claims or []
                if x.claim.strip() in strand and x.adds}
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_gate_strand", schema=GateStrandVerdict,
                                     system=GATE_STRAND_SYSTEM, user=user),
        lambda v: set(adds(v)))
    first = adds(vs[0])
    out = []
    for done in (True, False):
        rows = [{"other": t, "inference": x.why.strip(), "carrier": x.words.strip(),
                 "carrier_in": m, "excludes": False}
                for m, x in sorted(first.items()) if (m in confirmed) == done]
        if rows:
            out.append(finalize(
                {"check": "gate_strand", "node": rows[0]["carrier_in"], "held": [g],
                 "unknown": [], "links": rows}, done,
                "; ".join(f"with {g} known either way, {r['carrier_in']} still bears "
                          f"on {s} -> {t}: {r['inference']}" for r in rows)))
    return out


def run_gate_strand_check(client, graph, glossary, workers, only=None, prime=True):
    """Every gated link (gate, source, target) whose gate has a strand of
    claims beyond itself, judged by `check_gate_strand` (call kind
    qc_gate_strand). Returns (keys judged, failures), each failure
    carrying `key`, `gate`, `source` and `target`."""
    jobs = {}
    for g, links in gated_outcomes(graph).items():
        strand = [m for m in gate_strand_claims(graph, g) if m in glossary]
        if not strand:
            continue
        for s, t in links:
            key = (g, s, t)
            if (only is not None and key not in only) or not all(x in glossary for x in key):
                continue
            eff = gating.effect_of(graph, g, s, t)
            jobs[key] = ({"check": "gate_strand_gate", "node": g, "key": [g, s, t]},
                         lambda g=g, s=s, t=t, eff=eff, strand=strand: check_gate_strand(
                             client, g, s, t, glossary, strand, eff))
    res = run_guarded_jobs(jobs, workers, prime=prime)
    fails = []
    for (g, s, t), r in res.items():
        for f in as_rows(r):
            fails.append({**f, "check": "gate_strand_gate", "key": [g, s, t],
                          "gate": g, "source": s, "target": t})
    return list(jobs), fails


def plan_gate_note(a, targets, graph):
    """The plan check's per-request lines for a gate and an end of the link
    it gates, when the request holds such a pair (P2, D-44): a gate names
    its link's own arrangements with the names the link's ends use. Per
    request, so the system prompt stays the cached prefix."""
    out = []
    for g, links in sorted(gated_outcomes(graph).items()):
        for s, t in links:
            ends = [x for x in (s, t) if (a == g and x in targets)
                    or (x == a and g in targets)]
            if ends:
                out.append(f"GATE: {g} is a gate on the link {s} -> {t}. It may name "
                           f"that link's own arrangements, institutions or apparatus "
                           f"with the names {s} and {t} use: sharing those names with "
                           f"{' or '.join(ends)} is no tie by itself. A gate that "
                           f"makes {s} likelier or less likely still is one.")
    return out


def plan_definition_note(a, targets, graph):
    """The plan check's per-request line for two parts of the question in
    dispute's own definition (G9 P6, D-06): the parts are the question
    spelled out, so each reads its own object, as one separate share of
    what it asserts — no tie by itself; a stake or a story between them
    still is one. Per request, so the system prompt stays the cached
    prefix."""
    hyp = hypothesis_of(graph)
    parts = next((list(c["sources"]) for c in graph.get("conjunctions") or []
                  if c.get("target") == hyp and c.get("operator")), [])
    others = [p for p in parts if p != a and p in targets]
    if a not in parts or not others:
        return []
    return [f"DEFINITION: {a} and {' and '.join(others)} are parts of the "
            f"question in dispute's own definition, the question spelled out: "
            f"each reads the question's own object, as one separate share of "
            f"what it asserts, and reading that object is no tie between "
            f"them by itself. A stake, a story or a step between them still "
            f"is one."]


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
        notes = plan_gate_note(a, targets, graph) + plan_definition_note(a, targets, graph)
        jobs[a] = ({"check": "plan_isolation", "node": a},
                   lambda a=a, held=held, unknown=unknown, targets=targets, notes=notes:
                   check_isolation(client, a, entries, held, unknown, targets,
                                   system=system, hyp_id=hyp, kind="plan_isolation",
                                   noun="entry", quote_held=True, gate_notes=notes))
    for g, s, t in ((g, s, t) for g, links in gated_outcomes(graph).items()
                    for s, t in links):
        if (only is not None and g not in only) or not all(x in entries for x in (g, s, t)):
            continue
        eff = gating.effect_of(graph, g, s, t)
        # keyed by the LINK: one gate may gate two links into one outcome
        # (ruling Q28), and each is judged
        jobs[("gate_alone", g, s, t)] = ({"check": "gate_alone", "node": g},
                                         lambda g=g, s=s, t=t, eff=eff: check_gate_alone(
                                             client, g, s, t, entries, eff))
    res = run_guarded_jobs(jobs, workers, prime=True)
    out = {}
    for a, r in res.items():
        rows = as_rows(r)
        out.setdefault(a[1] if isinstance(a, tuple) else a, []).extend(rows)
    return out, sorted({a[1] if isinstance(a, tuple) else a for a in jobs})
