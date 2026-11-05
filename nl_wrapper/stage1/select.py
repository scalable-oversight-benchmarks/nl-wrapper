"""Stage 1: choose the debate and plan the case as a whole.

Two steps:
  * the DEBATE itself (hypothesis + world + tone): a bank topic (`topics`),
    or a saved stage-1 state's (D-01);
  * the PLAN: one call writes the whole plan against the graph's SLOT
    SKETCH (`slots.sketch`): one entry per slot, gate strands included, and
    no strand territory (D-04). The shape audit and the PLAN CHECK then
    judge it (`check`): one isolation call per slot (qc.run_plan_isolation,
    all in parallel) beside an audit of the entries' wording. REPLANS
    (`replan`, `plan`) rewrite the slots found wanting, with the full
    previous plan in view. Up to the planning round cap; the plan with the
    fewest findings is kept; what is still open becomes per-slot PLAN NOTES
    for the claim writer.
"""
import json
import random
import time
from pathlib import Path

from ..handover import Stage1Result
from ..schemas import BranchPlan, PlanFlag, Topic
from ..util import trunc as _trunc
from . import slots, topics
from .check import audit_plan, check_plan
from .findings import count_findings, def_items, finding_lines, hyp_pairs, n_links, weight
from .plan import ask_plan
from .replan import DEF_TRIED, plan_feedback, rejected_lessons, remember, shape_feedback
from .state import PlanState, found_dump, found_load


def select_branch_subtopics(client, graph, hypothesis, world, tone, *,
                            max_rounds=3, log=None,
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
    run = _PlanRun(client, graph, hypothesis, world, tone, max_rounds=max_rounds,
                   say=log or (lambda *_a, **_k: None), state=state or PlanState(),
                   workers=workers)
    run.first_plan()
    shape, shaped = run.shape_phase()
    run.start_rounds(shaped)
    while run.nxt["do"] != "end":
        if run.nxt["do"] == "check":
            run.check()
        elif not run.replan():
            break
    return run.kept(shape)


class _PlanRun:
    """One run of stage 1's plan loop (`select_branch_subtopics`): its
    inputs, its saved state (`PlanState`) and the plan in hand. Each method
    is one step of the loop."""

    def __init__(self, client, graph, hypothesis, world, tone, *, max_rounds, say,
                 state, workers):
        self.client, self.graph, self.workers = client, graph, workers
        self.hypothesis, self.world, self.tone = hypothesis, world, tone
        self.max_rounds, self.say = max_rounds, say
        self.sk = slots.sketch(graph)
        self.st, self.d = state, state.d
        self.plan = None

    def written(self, plan, kind, t0):
        n = len(slots.entries_of(plan))
        self.say(f"plan written ({kind}): {n} slot entr(ies) across "
                 f"{len(plan.branch_hints)} strand(s) and "
                 f"{len(plan.gate_strands or [])} gate strand(s) in "
                 f"{time.monotonic() - t0:.0f} s")

    def keep_plan(self, plan):
        self.d["plan"] = plan.model_dump()
        self.st.save()

    def ask(self, **kw):
        return ask_plan(self.client, self.sk, self.hypothesis, self.world, self.tone, **kw)

    def first_plan(self):
        """The first plan, or the saved one of a resumed run."""
        d = self.d
        if d["plan"] is None:
            self.say("planning the case: one call writes every strand, gate strand and "
                     "slot entry")
            t0 = time.monotonic()
            self.plan = self.ask()
            self.written(self.plan, "first plan", t0)
            self.keep_plan(self.plan)
        else:
            self.plan = BranchPlan(**d["plan"])
            self.say(f"resumed stage 1 from its saved state: "
                     f"{len(d['checked'])} slot check(s) done, next "
                     f"{d['next']['do']} {d['next']['rnd']}")

    def shape_check(self, label):
        self.say(f"{label} started: each strand audited as a whole")
        _a, one_obj, _x, _u, _l = audit_plan(self.client, self.sk, self.hypothesis,
                                             self.plan, "shape")
        self.say(f"{label}: {len(one_obj)} one-object strand(s)")
        return one_obj

    def shape_phase(self):
        """SHAPE FIRST: the shape audit alone; a strand it finds wrong as a
        whole is rethought (every slot) before any slot is judged, and the
        reshaped plan audited once more — what is left is a plan note.
        Returns (the one-object flags left, the shape record)."""
        d, st = self.d, self.st
        if d["shape"] is None:
            shape = self.shape_check("shape check")
            d["shape"] = {"stage": "checked" if shape else "done",
                          "found": [x.model_dump() for x in shape],
                          "shaped": {"one_object": len(shape), "reshaped": bool(shape)}}
            st.save()
        sh = d["shape"]
        shape = [PlanFlag(**x) for x in sh["found"]]
        if sh["stage"] == "checked":
            fb, allowed, strands = shape_feedback(shape, self.plan, self.sk)
            sh["shaped"]["strands"] = sorted(strands, key=slots.natural_key)
            self.say(f"shape replan started: {len(strands)} strand(s) rethought — "
                     f"{len(allowed)} slot(s); every other entry kept")
            t0 = time.monotonic()
            self.plan = self.ask(feedback=fb, previous=self.plan, allowed=allowed)
            self.written(self.plan, "shape replan", t0)
            sh["stage"] = "reshaped"
            self.keep_plan(self.plan)
        if sh["stage"] == "reshaped":
            shape = self.shape_check("shape re-check")
            sh.update(stage="done", found=[x.model_dump() for x in shape])
            sh["shaped"]["left"] = len(shape)
            st.save()
        return shape, sh["shaped"]

    def start_rounds(self, shaped):
        """The slot rounds' state, from the saved state."""
        st, d = self.st, self.d
        self.shaped = shaped
        self.judged, self.tried, self.history = st.judged(), st.tried(), st.history()
        self.rounds = d["rounds"]
        self.checked = [(n, r, BranchPlan(**pl), found_load(f))
                        for n, r, pl, f in d["checked"]]
        self.nxt = d["next"]
        self.by_round = {c[1]: c for c in self.checked}

    def rank(self, c):
        return (weight(c[3], self.sk), -c[1])

    def check(self):
        """One slot check of the plan in hand: the findings, the incumbent,
        the round's record, and whether a replan follows."""
        sk, nxt, say = self.sk, self.nxt, self.say
        rnd, plan = nxt["rnd"], self.plan
        found = check_plan(self.client, self.graph, sk, self.hypothesis, plan, self.judged,
                           self.workers, say=say, label=f"plan check {rnd}")
        n = count_findings(found)
        self.checked.append((n, rnd, plan, found))
        self.by_round[rnd] = self.checked[-1]
        # the INCUMBENT: the best plan checked so far — a check that does
        # not improve on it is rejected; only its lessons travel
        inc = nxt.get("inc")
        verdict = ""
        if inc is None or self.rank(self.checked[-1]) < self.rank(self.by_round[inc]):
            if inc is not None:
                verdict = f" — better than check {inc}: the next replan builds on it"
            nxt["inc"] = rnd
        else:
            _n0, _r0, pl0, f0 = self.by_round[inc]
            for slot, recs in rejected_lessons(found, plan, f0, pl0, sk, rnd).items():
                self.history.setdefault(slot, []).extend(recs)
            verdict = (f" — no better than check {inc}: rejected, its lessons "
                       f"kept; the next replan starts from check {inc}")
        repair = bool(n) and rnd < self.max_rounds
        self.rounds.append(self.round_record(rnd, found, repair))
        say(f"plan check {rnd}" + (" (initial plan)" if rnd == 0
                                   else f" (after replan {rnd})")
            + f": {found['judged_slots']} slot(s) judged — "
            f"{len(found['pairs'])} linked pair(s), "
            f"{len(found['argumentative'])} argumentative entr(ies), "
            f"{len(found['cross_refs'])} cross-reference(s), "
            f"{n_links(found, False)} broken link(s), "
            f"{n_links(found, True)} borrowed fact(s)"
            + (f", {len(def_items(found))} misfit(s) of the hypothesis's "
               f"definition" if slots.hyp_definition(sk) else "")
            + verdict
            + (" — replanning" if repair else
               "" if not n else " — left as plan notes"))
        self.d["checked"].append([n, rnd, plan.model_dump(), found_dump(found)])
        nxt["do"] = "replan" if repair else "end"
        self.st.keep(judged=self.judged, history=self.history)
        self.st.save()
        if self.st.on_point:
            self.st.on_point("stage1.check0" if rnd == 0 else f"stage1.replan{rnd}")

    def round_record(self, rnd, found, repair):
        """One slot check's record (`select_branch_subtopics`' rounds)."""
        return {"round": rnd, "pairs": len(found["pairs"]),
                "argumentative": len(found["argumentative"]),
                "one_object": len(found["one_object"]),
                "cross_refs": len(found["cross_refs"]),
                "broken_links": n_links(found, False),
                "borrowed": n_links(found, True),
                **({"definition_misfits": len(def_items(found))}
                   if slots.hyp_definition(self.sk) else {}),
                "unconfirmed": found["unconfirmed"],
                "judged_slots": found["judged_slots"],
                "repaired": repair, "incumbent": self.nxt["inc"],
                **({"shape": self.shaped} if rnd == 0 else {})}

    def replan(self):
        """A replan of the slots the INCUMBENT's findings are assigned to,
        starting from the incumbent's plan. False when no finding has a try
        left (the loop ends)."""
        nxt, say, rounds = self.nxt, self.say, self.rounds
        tried, history = self.tried, self.history
        rnd = nxt["rnd"]
        inc = nxt.get("inc", rnd)
        n, _r, plan, found = self.by_round[inc]
        fb, allowed, asg = plan_feedback(found, plan, self.sk, tried, history, rnd)
        if inc not in nxt.setdefault("remembered", []):
            remember(history, found, self.sk, plan, inc)
            nxt["remembered"].append(inc)
        if not allowed:
            rounds[-1]["repaired"] = False
            say(f"replan {rnd + 1} skipped: every open finding has had its "
                f"tries — left as plan notes")
            nxt["do"] = "end"
            self.st.save()
            return False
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
        rounds[-1]["changed_slots"] = sorted(allowed, key=slots.natural_key)
        rounds[-1]["edited_slots"] = sorted(asg.get("edit") or (), key=slots.natural_key)
        rounds[-1]["exhausted"] = len(asg["exhausted"])
        t0 = time.monotonic()
        self.plan = self.ask(feedback=fb, previous=plan, allowed=allowed,
                             edit=asg.get("edit") or ())
        self.written(self.plan, f"replan {rnd + 1}", t0)
        nxt.update(rnd=rnd + 1, do="check")
        self.st.keep(tried=tried, history=history)
        self.keep_plan(self.plan)
        return True

    def kept(self, shape):
        """(plan, findings, rounds) of the plan kept: the incumbent — the
        fewest findings, a pair with the hypothesis counting double (those
        links matter most), the later on a tie. What the shape phase left
        open travels with the slot findings as notes."""
        n, best, plan, found = min(self.checked, key=self.rank)
        self.rounds[best]["kept"] = True
        if best != self.checked[-1][1]:
            self.say(f"plan check: keeping the plan from check {best} ({n} finding(s), "
                     f"{hyp_pairs(found, self.sk)} with the hypothesis) — later replans did "
                     f"not improve on it")
        found = {**found, "one_object": shape}
        return plan, found, self.rounds


#: stage 1's default cap on replans of the plan (pipeline.QC_ROUNDS_DEFAULT)
PLANNING_ROUNDS = 3


def saved_framing(state_path, graph):
    """The hypothesis framing (negated or not) a saved stage-1 state of
    `graph` chose, or None when there is no such state."""
    core = PlanState(state_path, PlanState.graph_key(graph), resume=True).d["core"]
    return None if core is None else core["negate_hypothesis"]


def select_topic(client, graph, *, seed_topic=None, negate_hypothesis=False,
                 max_rounds=3, log=None, workers=8, state_path=None, resume=False,
                 on_point=None):
    """Return a Topic for the bank topic `seed_topic` (a topics.py entry:
    hypothesis, hypothesis_neg, world, tone), or for the debate a saved
    stage-1 state holds; with neither, a ValueError before any call
    (invented topics were retired on 2026-11-05).

    `negate_hypothesis` takes the bank topic's hand-written `hypothesis_neg`.

    `state_path`: where stage 1 saves its working state after every step
    (`PlanState`); with `resume`, a saved state for this graph is picked up
    where it stopped, the debate included. `on_point` is called with each
    stage-1 point's name once its state is saved (`PlanState.on_point`)."""
    st = PlanState(state_path, PlanState.graph_key(graph), resume)
    st.on_point = on_point
    core = st.d["core"]
    if core is not None:
        hypothesis, world, tone = core["hypothesis"], core["world"], core["tone"]
    elif seed_topic is not None:
        hypothesis = (seed_topic["hypothesis_neg"] if negate_hypothesis
                      else seed_topic["hypothesis"])
        world = seed_topic["world"]
        tone = seed_topic.get("tone", "neutral")
    else:
        raise ValueError("stage 1 needs a bank topic (topics.TOPICS) or a saved "
                         "stage-1 state to resume; invented topics were retired")
    if core is None:
        st.d["core"] = {"hypothesis": hypothesis, "world": world, "tone": tone,
                        "negate_hypothesis": bool(negate_hypothesis)}
        st.save()

    plan, found, rounds = select_branch_subtopics(
        client, graph, hypothesis, world, tone,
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
                 gate_strands=list(plan.gate_strands or []),
                 subtopic_argumentative=list(found["argumentative"]),
                 subtopic_rounds=rounds, slot_notes=notes)


def _topic_framing(topic, given=None):
    """Whether a given topic's hypothesis is the negation framing: a bank
    topic's own wording decides; else `given`; else whether it says
    "not"."""
    for t in topics.TOPICS:
        if topic.hypothesis == t.get("hypothesis_neg"):
            return True
        if topic.hypothesis == t.get("hypothesis"):
            return False
    if given is not None:
        return bool(given)
    return " not " in f" {topic.hypothesis.lower()} "


def _check_topic_fits(topic, graph):
    """A given topic must plan exactly this graph's slots (raises
    ValueError otherwise): a plan for another graph would leave claims
    without material, or plan claims that are not there."""
    sk = slots.sketch(graph)
    want = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}
    have = set(slots.entries_of(topic))
    if have != want:
        raise ValueError(
            "the topic does not fit this graph: "
            + (f"no planned entry for {', '.join(sorted(want - have, key=slots.natural_key))}"
               if want - have else "")
            + ("; " if want - have and have - want else "")
            + (f"entries for slots it does not have: "
               f"{', '.join(sorted(have - want, key=slots.natural_key))}"
               if have - want else ""))


def read_topic_file(path):
    """A `Topic` from a JSON file: a topic itself (a stage-1 replay's
    topic.json) or a decoration checkpoint holding one."""
    data = json.loads(Path(path).read_text())
    if "topic" in data and "hypothesis" not in data:
        data = data["topic"]
    return Topic(**data)


def _framing(graph, ck, topic, negate_hypothesis, resume, state_path):
    """The hypothesis framing (a judge-bias control). None flips a 50/50
    coin: deterministic when the caller has seeded the module RNG (--seed)
    or passes an explicit bool per graph (make_benchmark). A resumed run
    keeps the checkpointed framing (or stage 1's saved one); a given topic
    carries its own."""
    if ck is not None:
        negate_hypothesis = ck["negate_hypothesis"]
    elif topic is not None:
        negate_hypothesis = _topic_framing(topic, negate_hypothesis)
    elif resume and state_path and (
            saved := saved_framing(state_path, graph)) is not None:
        negate_hypothesis = saved
    elif negate_hypothesis is None:
        negate_hypothesis = random.random() < 0.5
    return bool(negate_hypothesis)


def run_stage1(client, graph, hyp_id, *, ck=None, seed_topic=None, topic=None,
               negate_hypothesis=None, resume=False, state_path=None,
               planning_rounds=PLANNING_ROUNDS, concurrency=8, log=print,
               on_point=None):
    """Stage 1: the topic and its strand plan, as a `Stage1Result` — from
    the checkpoint `ck` when it holds one, a given `topic` (stage 1
    skipped), or `stage1.select.select_topic` (a bank topic, or a saved
    stage-1 state resumed)."""
    negate_hypothesis = _framing(graph, ck, topic, negate_hypothesis, resume,
                                 state_path)
    _setctx = getattr(client, "set_context", lambda *_: None)
    _setctx("topic")
    if ck is not None:
        topic = Topic(**ck["topic"])
        source = f"resumed from checkpoint (stage {ck['stage']!r})"
    elif topic is not None:
        _check_topic_fits(topic, graph)
        source = "given topic (stage 1 skipped)"
    else:
        topic = select_topic(client, graph,
                                          seed_topic=seed_topic,
                                          negate_hypothesis=negate_hypothesis,
                                          max_rounds=planning_rounds,
                                          log=lambda m: log(f"    {m}"),
                                          workers=concurrency,
                                          state_path=state_path, resume=resume,
                                          on_point=on_point)
        source = "bank topic" if seed_topic else "resumed stage-1 state"
    return Stage1Result(topic=topic, negate_hypothesis=negate_hypothesis,
                        hyp_id=hyp_id, state_path=state_path, source=source)


def stage1_lines(graph, s1):
    """The stage-1 report: the graph, the debate, the strand plan and what
    the plan check did."""
    topic = s1.topic
    return [
        f"graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges",
        f"source: {s1.source}",
        f"hypothesis framing: {'negation' if s1.negate_hypothesis else 'affirmative'}",
        f"hypothesis: {_trunc(topic.hypothesis, 120)}",
        f"world: {_trunc(topic.world, 110)}",
        f"tone:  {topic.tone}",
        "strand plan:",
        *(line for h in topic.branch_hints
          for line in (f"  [{h.branch_id}]",
                       *(f"    {e.node_id}: {_trunc(e.entry, 72)}"
                         for e in h.slots),
                       *(f"    - {_trunc(s, 76)}"
                         for s in h.subtopics if not h.slots))),
        *(line for g in topic.gate_strands
          for line in (f"  [{g.edge}/gate]",
                       *(f"    {e.node_id}: {_trunc(e.entry, 72)}"
                         for e in g.slots))),
        *(["plan check: " + " → ".join(
            f"{r.get('pairs', r.get('overlaps', 0))} pair(s)/"
            f"{r.get('argumentative', 0)} argumentative/"
            f"{r.get('one_object', 0)} one-object/"
            f"{r.get('cross_refs', 0)} cross-ref(s)/"
            f"{r.get('broken_links', 0)} broken link(s)"
            for r in topic.subtopic_rounds)
           + f" ({sum(r['repaired'] for r in topic.subtopic_rounds)} replan(s))"]
          if topic.subtopic_rounds else []),
        *([f"plan notes for the claim writer: "
           f"{sum(len(v) for v in topic.slot_notes.values())} on "
           f"{len(topic.slot_notes)} slot(s)"]
          if topic.slot_notes else ["plan notes: none"]),
    ]
