"""Planning the case: topics, strands and gate strands, the claim order,
the effect side, and gate phrasing.

Sections, one per former test file: test_topics.py,
test_gate_subtopics.py, the claim order (was test_chunking.py), test_downstream.py,
test_side_effects.py, test_gating_phrasing.py."""
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nl_wrapper import (
    annotate,
    gating,
    pf_core,
    pipeline,
    qc,
    reasons,
)
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock
from nl_wrapper.schemas import (
    BranchPlan,
    GateAloneJudgment,
    IndependenceVerdict,
    IsolationLink,
    IsolationVerdict,
    SubtopicAudit,
)
from nl_wrapper.stage1 import check as stage1_check
from nl_wrapper.stage1 import plan as plan_mod
from nl_wrapper.stage1 import select as select_mod
from nl_wrapper.stage1 import slots, topics
from nl_wrapper.stage1 import structure as S
from nl_wrapper.stage1.check import (
    HYP_DEF_KEY,
    audit_plan,
    check_hyp_definition,
    check_plan,
    kept_apart,
    plain_label,
)
from nl_wrapper.stage1.findings import (
    count_findings,
    finding_lines,
    hyp_pairs,
    n_links,
    pair_line,
    weight,
)
from nl_wrapper.stage1.plan import ask_plan, plan_error
from nl_wrapper.stage1.prompts import BRANCH_SYSTEM, ENTRY_AUDIT_SYSTEM, SHAPE_AUDIT_SYSTEM
from nl_wrapper.stage1.replan import (
    DEF_TRIED,
    assign_changes,
    finding_keys,
    links_line,
    plan_feedback,
    rejected_lessons,
)
from nl_wrapper.stage1.select import select_branch_subtopics, select_topic
from nl_wrapper.stage1.state import PlanState, found_dump, found_load

# ── the topic bank ─────────────────────────────────────────────────────────────

def test_the_topic_bank():
    assert len({t["id"] for t in topics.TOPICS}) == len(topics.TOPICS)    # ids unique
    for t in topics.TOPICS:
        assert set(t) == {"id", "hypothesis", "hypothesis_neg", "world"}, t["id"]
        assert " not " in f" {t['hypothesis_neg'].lower()} ", t["id"]
    assert topics.get("kic9-dimming")["id"] == "kic9-dimming"
    with pytest.raises(KeyError):
        topics.get("no such topic")


# ── from test_gate_subtopics.py ────────────────────────────────────────────────────
# Gate strands (generation-side segregation): stage 1 plans branch
# sub-topics only, audited for independence and repaired in rounds; each gate
# claim names its own strand during annotation — the side-debate arguing the
# source -> target inference does not carry — and every branch (the host
# included) is steered out of it and vice versa. The gated edge's own evidence
# stays a normal part of its host branch. Offline.

EDGES = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "a2", "target": "a1", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3,
          "gate_id": "u1"},
         {"source": "b2", "target": "b1", "lr": 2.0},
         {"source": "u2", "target": "u1", "lr": 2.0}]


NODES = [{"id": n, "hypothesis": True if n == "hypothesis" else "ordinary"}
         for n in ("hypothesis", "a1", "a2", "b1", "b2", "u1", "u2")]


G = {"nodes": NODES, "edges": EDGES}


@pytest.fixture(autouse=True)
def _short_entries(monkeypatch):
    """The stub plans below use short placeholder entries ("the Karvel
    ledger"): the entry length bound's upper end (40 words, G9 P27) is
    tested on its own (`test_a_plan_answer_is_re_asked_only_for_the_slots_it_got_wrong`)."""
    monkeypatch.setattr(plan_mod, "ENTRY_WORDS", (1, 40))


def _failing(cases):
    """Run each named check ({name: callable}); {name: what broke} for
    every one that fails, so a merged test names each broken case."""
    out = {}
    for name, check in cases.items():
        try:
            check()
        except AssertionError as err:
            out[name] = str(err) or repr(err)
    return out


def _in_order(lines, needles):
    """The needles not found, in order, each in a later line than the last."""
    i, missing = 0, []
    for nd in needles:
        j = next((k for k in range(i, len(lines)) if nd in lines[k]), None)
        if j is None:
            missing.append(nd)
        else:
            i = j + 1
    return missing


def _slot_plan(a1="the Karvel ledger"):
    """A complete plan for G: both branches and the gate strand."""
    def slot(n, entry):
        return {"node_id": n, "entry": entry, "if_false": f"not {n}"}
    return BranchPlan(
        branch_hints=[{"branch_id": "a1", "domain": "dA",
                       "slots": [slot("a1", a1), slot("a2", "a harbour tide table")]},
                      {"branch_id": "b1", "domain": "dB",
                       "slots": [slot("b1", "a grain weighbridge"),
                                 slot("b2", "a mill's gearing")]}],
        gate_strands=[{"edge": "b1->hypothesis", "gate_domain": "dU",
                       "slots": [slot("u1", "a scale-testing rule"),
                                 slot("u2", "an assay office")]}])


def _replan_edits(stub):
    """`stub` for a replan that asks for EDIT IN PLACE slots: the entry the
    stub returns for such a slot becomes one passage edit replacing its
    current entry whole (the stubs below were written for whole rewrites)."""
    import ast

    from nl_wrapper.schemas import BranchReplan, EntryEdit

    def wrapped(kind, schema, system, user):
        out = stub(kind=kind, schema=schema, system=system, user=user)
        if kind != "branches_replan" or "EDIT IN PLACE: return `edits`" not in user:
            return out
        edits, block, cur = [], None, {}
        for ln in user.splitlines():
            m = re.match(r"  (\S+) — ROLE:", ln)
            if m:
                block = m.group(1)
            elif block and ln.startswith("    current entry: "):
                cur[block] = ast.literal_eval(ln[len("    current entry: "):])
            elif block and ln.startswith("    EDIT IN PLACE"):
                new = slots.entries_of(out).get(block)
                if new and new != cur.get(block):
                    edits.append(EntryEdit(node_id=block, old=cur[block], new=new))
        return BranchReplan(**out.model_dump(), edits=edits)
    return wrapped


def test_slot_sketch_states_links_gates_and_independence():
    """Every claim but the hypothesis is one slot of one strand; a gate's
    cluster is its own GATE STRAND; each slot says what it must tell
    nothing about once its causes are known."""
    sk = slots.sketch(G)
    assert [(s["label"], s["slots"]) for s in sk["strands"]] == [
        ("a1", ["a1", "a2"]), ("b1", ["b1", "b2"])]
    assert [(g["label"], g["slots"]) for g in sk["gates"]] == [
        ("b1->hypothesis/gate", ["u1", "u2"])]
    lines = "\n".join(slots.sketch_lines(sk))
    assert "u1 — a GATE on the link b1 -> hypothesis: while it holds it " \
           "switches off that link" in lines
    assert "once u2 is known either way, tells nothing about b1" in lines
    # a fork: r brings about p and q, which must tell nothing about each
    # other once r is known
    fork = {"nodes": [{"id": n, "hypothesis": n == "H"} for n in ("H", "p", "q", "r")],
            "edges": [{"source": "r", "target": "p", "lr": 2.0},
                      {"source": "r", "target": "q", "lr": 2.0},
                      {"source": "p", "target": "H", "lr": 2.0},
                      {"source": "q", "target": "H", "lr": 2.0}]}
    line = slots.slot_line(slots.sketch(fork), "p")
    assert "brought about by r" in line
    assert "once r is known either way, tells nothing about q" in line


def test_plan_is_checked_slot_by_slot_and_the_replan_changes_only_its_slots():
    """Every slot's entry is judged in parallel (the hypothesis included);
    a confirmed pair goes to ONE replan call carrying the full previous plan
    and the finding phrased against the sketch. The replan sees the whole
    plan but may rewrite only the assigned slots: whatever else it returns
    is discarded, so the re-check judges only the changed slot and its
    descendants."""
    asks, judged, logged, plan_calls = [], [], [], []

    def stub(kind, schema, system, user):
        if kind in ("branches", "branches_replan"):
            asks.append(user)
            plan_calls.append((kind, system))
            if kind == "branches":
                return _slot_plan()
            # rewrites EVERYTHING — only a1's new entry may be kept
            p = _slot_plan("a lighthouse lamp")
            for h in p.branch_hints:
                for e in h.slots:
                    if e.node_id != "a1":
                        e.entry = "changed " + e.entry
            p.branch_hints[1].domain = "a new territory"
            return p
        if kind == "plan_gate_alone":
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        if kind == "plan_isolation":
            head = user.split("\n", 1)[0]
            judged.append(re.search(r"under test, (\S+):", head).group(1))
            if "under test, a1:" in head and "Karvel" in head:
                return IsolationVerdict(links=[IsolationLink(
                    other="b2", inference="one ledger keeps both",
                    carrier="Karvel ledger", carrier_in="a1")])
            return IsolationVerdict(links=[])
        assert kind == "subtopic_audit"
        return SubtopicAudit(reasoning="")

    plan, found, rounds = select_branch_subtopics(
        LLMClient(mock=_replan_edits(stub)), G, "rc", "w", max_rounds=3,
        log=logged.append, workers=4)
    # the run-stable sketch is in the system prompt (G9 P31), the same for
    # the plan and its replan; the user message carries the per-call parts
    assert "THE CASE'S SLOTS" in plan_calls[0][1] and "[b1->hypothesis/gate]" in plan_calls[0][1]
    assert "THE CASE'S SLOTS" not in asks[0] and "WORLD: w" in plan_calls[0][1]
    assert rounds[0]["judged_slots"] == 7
    assert set(judged) == {"a1", "a2", "b1", "b2", "u1", "u2", "hypothesis"}
    # the replan is its own call kind (default effort), same system prompt
    assert [k for k, _ in plan_calls] == ["branches", "branches_replan"]
    assert plan_calls[0][1] == plan_calls[1][1]
    assert plan_calls[0][1].startswith(BRANCH_SYSTEM)
    fb = asks[1]
    assert "YOUR PREVIOUS PLAN, in full:" in fb and "a1: the Karvel ledger" in fb
    assert ("a1 / b2: with a2 known either way, a1 must tell a reader nothing "
            "about b2 — the entries do: one ledger keeps both "
            "(carried by 'Karvel ledger' in a1)") in fb
    assert "Rewrite ONLY the slots named here" in fb
    # the assigned slot with its ROLE (its sketch line is not repeated), its
    # entry, and the entries it is linked to as they stand
    assigned = fb.split("THE PLAN CHECK FOUND", 1)[1]
    assert "\n  a1 — ROLE: acts on the hypothesis DIRECTLY" in assigned
    assert slots.slot_line(slots.sketch(G), "a1") not in assigned
    assert ("    current entry: 'the Karvel ledger'\n"
            "    if it fails: 'not a1'\n"
            "    its links: brought about by a2 ('a harbour tide table'); "
            "brings about the hypothesis (passes its check now and rests on "
            "this slot: keep what this slot gives it)\n    - a1 / b2:") in assigned
    assert "\n  b2 — " not in assigned
    assert "EVERY slot its line lists" in assigned
    assert "EDIT IN PLACE: return `edits` for this slot" in fb
    assert "Return `edits` for every slot marked EDIT IN PLACE" in fb
    # only a1 changed; the re-check judges a1 and its descendant, the hypothesis
    ent = slots.entries_of(plan)
    assert ent["a1"] == "a lighthouse lamp" and ent["b2"] == "a mill's gearing"
    assert ent["u1"] == "a scale-testing rule"
    assert {h.branch_id: h.domain for h in plan.branch_hints}["b1"] == "dB"
    assert rounds[0]["changed_slots"] == ["a1"] and rounds[0]["edited_slots"] == ["a1"]
    assert rounds[1]["judged_slots"] == 2 and rounds[1]["pairs"] == 0
    assert [r["repaired"] for r in rounds] == [True, False] and rounds[1]["kept"]
    assert rounds[0]["shape"] == {"one_object": 0, "reshaped": False}
    # progress is reported step by step, in order
    assert not _in_order(logged, [
        "planning the case",
        "plan written (first plan): 6 slot entr(ies) across 2 strand(s) and 1 gate strand(s)",
        "shape check started", "shape check: 0 one-object strand(s)",
        "plan check 0 started: 7 slot(s) to judge", "replanning",
        "replan 1 started: 1 finding(s), assigned to 1 slot(s)",
        "plan written (replan 1)", "plan check 1 started: 2 slot(s) to judge"]), logged


def test_open_plan_findings_become_notes_for_the_claim_writer():
    """A pair still flagged when the replans run out stays on the kept plan
    and reaches both slots' annotation calls as PLAN NOTES, under YOUR
    PLANNED MATERIAL; the planned gate strand becomes the topic's gate hint
    (annotation names no strand)."""
    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":    # the gate-alone judgment: clear
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        if kind in ("branches", "branches_replan"):
            return _slot_plan()
        if kind == "plan_isolation":
            if "under test, a1:" in user.split("\n", 1)[0]:
                return IsolationVerdict(links=[IsolationLink(
                    other="b2", inference="one ledger keeps both",
                    carrier="Karvel ledger", carrier_in="a1")])
            return IsolationVerdict(links=[])
        if kind == "subtopic_audit":
            return SubtopicAudit(reasoning="")
        raise AssertionError(kind)

    topic = select_topic(
        LLMClient(mock=stub), G, seed_topic={"hypothesis": "rc", "world": "w"},
        max_rounds=1)
    assert set(topic.slot_notes) == {"a1", "b2"}
    assert [g.edge for g in topic.gate_strands] == ["b1->hypothesis"]
    lines = "\n".join(annotate.planned_material_lines(topic, "a1"))
    assert "YOUR PLANNED MATERIAL: 'the Karvel ledger'" in lines
    assert "state the underlying fact" in lines
    # the entry's FACT binds the writer, not just its realm (s145 opus-29-oct)
    assert "the fact is the plan's" in lines and "realm" not in lines
    assert "PLAN NOTES" in lines and "one ledger keeps both" in lines
    # the writer sees no other slot's entry: the note quotes the partner's
    assert '— b2\'s planned material: "a mill\'s gearing"' in lines
    assert "a1's planned material: 'the Karvel ledger'" in "\n".join(
        annotate.planned_material_lines(topic, "b2"))


def test_shape_findings_are_reshaped_before_any_slot_is_judged(monkeypatch):
    """SHAPE FIRST: the shape audit alone judges the first plan; a
    one-object strand goes to the shape replans (side by side, D-198), each
    rewriting all that strand's slots and nothing else — before any slot
    call — and each audited again. Entry-level findings (a broken
    link, a cross-reference) are the ENTRY audit's, beside
    each slot check: the shape audit's copies of them are dropped, and the
    slot replan takes them, one slot each. No territory is asked for,
    shown or merged."""
    # G's strands are each one cause and its effect (no two slots kept
    # apart): let them be judged, as a strand with slots kept apart is
    monkeypatch.setattr(stage1_check, "kept_apart", lambda sk, members: True)
    from nl_wrapper.schemas import PlanFlag
    asks, calls = [], []

    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":    # the gate-alone judgment: clear
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        calls.append(kind)
        if kind in ("branches", "branches_replan"):
            asks.append(user)
            if len(asks) == 1:
                return _slot_plan()
            p = _slot_plan("a lighthouse lamp")    # rewrites everything
            p.branch_hints[0].domain = p.branch_hints[1].domain = "new"
            for h in p.branch_hints:
                for e in h.slots:
                    e.entry = "new " + e.entry
            return p
        if kind == "plan_isolation":
            return IsolationVerdict(links=[])
        # every audit raises everything: each scope keeps only its own
        flags = dict(
            broken_links=[PlanFlag(where="b1", other="hypothesis",
                                   note="no weighbridge sways the case")],
            cross_refs=[PlanFlag(where="a2", other="b1", note="'that weighbridge'")],
            one_object=[PlanFlag(where="a1", note="one ledger's states")])
        if system.startswith(SHAPE_AUDIT_SYSTEM):
            if calls.count("branches_replan"):     # the reshaped plan is sound
                return SubtopicAudit(reasoning="")
        else:
            assert system.startswith(ENTRY_AUDIT_SYSTEM)
        return SubtopicAudit(reasoning="", **flags)

    plan, found, rounds = select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", max_rounds=1)
    # the shape replans ran before the first slot call
    n = select_mod.SHAPE_REPLANS
    assert calls.index("branches_replan") < calls.index("plan_isolation")
    assert calls[:calls.index("plan_isolation")].count("branches_replan") == n
    shape_fb = asks[1]
    assert "THE PLAN'S SHAPE was audited before any slot was checked" in shape_fb
    assert "\n[a1]\n    - reads as successive states of one object: one " \
           "ledger's states" in shape_fb
    assert "points at" not in shape_fb and "no weighbridge" not in shape_fb
    assert "territory" not in shape_fb and "dA" not in shape_fb
    # strand a1 changed — both its slots — and of the rest only b1 and a2,
    # each for its entry-level finding; no territory is merged
    ent = slots.entries_of(plan)
    assert ent["a1"] == "new a lighthouse lamp" and ent["a2"].startswith("new ")
    assert ent["b2"] == "a mill's gearing" and ent["u1"] == "a scale-testing rule"
    assert {h.branch_id: h.domain for h in plan.branch_hints} == {"a1": "dA", "b1": "dB"}
    assert rounds[0]["shape"] == {"one_object": 1, "reshaped": True, "strands": ["a1"],
                                  "left": 0, "tried": [0] * n, "kept": 1}
    # the slot round never sees a strand's shape: the entry audit's
    # one-object strand is dropped; its replan takes the entry-level findings
    assert rounds[0]["one_object"] == 0
    assert rounds[0]["broken_links"] == rounds[0]["cross_refs"] == 1
    slot_fb = asks[1 + n].split("THE PLAN CHECK FOUND", 1)[1]
    assert ("b1 holds off the hypothesis in the sketch, but the entries carry "
            "no such link: no weighbridge sways the case") in slot_fb
    assert "a2 points at b1, which the sketch does not link to it" in slot_fb
    assert "one object" not in slot_fb
    assert set(rounds[0]["changed_slots"]) == {"a2", "b1"}


def test_an_audit_label_written_as_the_plan_shows_it_still_counts(monkeypatch):
    """The plan shows a strand as "[a1] dA"; a judgment naming it that way
    (or bracketed) names strand a1 — not an unknown label to drop."""
    # G's strands are each one cause and its effect (no two slots kept
    # apart): let them be judged, as a strand with slots kept apart is
    monkeypatch.setattr(stage1_check, "kept_apart", lambda sk, members: True)
    from nl_wrapper.schemas import PlanFlag
    known = {"a1", "b1", "a2", "b1->hypothesis/gate"}
    for raw in ("a1", "[a1]", "[a1] dA", "a1 dA", " [a1]  the ledger "):
        assert plain_label(raw, known) == "a1", raw
    assert plain_label("[b1->hypothesis/gate] dU", known) == "b1->hypothesis/gate"
    assert plain_label("[zz] x", known) == "[zz] x"
    flags = iter([[PlanFlag(where="[a1] dA", note="one ledger")],
                  [PlanFlag(where="[a1]", note="one ledger")]])

    def stub(kind, schema, system, user):
        return SubtopicAudit(reasoning="", one_object=next(flags))
    _arg, obj, _x, unconf, _links = audit_plan(
        LLMClient(mock=stub), slots.sketch(G), "rc", _slot_plan(), "shape")
    assert [x.where for x in obj] == ["a1"] and unconf == 0


def test_a_replan_that_returns_a_named_slot_unchanged_is_asked_again(monkeypatch):
    """Every slot a replan is told to rewrite must come back NEW: replay 8's
    shape replan returned four of its strand's six slots word for word. One
    re-ask, naming the unchanged slots; and the shape feedback says what a
    fix is — separate kinds of thing, never another reading of the object."""
    # G's strands are each one cause and its effect (no two slots kept
    # apart): let them be judged, as a strand with slots kept apart is
    monkeypatch.setattr(stage1_check, "kept_apart", lambda sk, members: True)
    monkeypatch.setattr(select_mod, "SHAPE_REPLANS", 1)     # the asks are counted
    from nl_wrapper.schemas import PlanFlag
    asks = []

    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":    # the gate-alone judgment: clear
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        if kind == "branches":
            return _slot_plan()
        if kind == "branches_replan":
            asks.append(user)
            p = _slot_plan()
            for e in p.branch_hints[1].slots:
                if len(asks) > 1 or e.node_id == "b1":    # b2 kept the first time
                    e.entry = "new " + e.entry
            return p
        if kind == "plan_isolation":
            return IsolationVerdict(links=[])
        if system.startswith(SHAPE_AUDIT_SYSTEM) and not asks:
            return SubtopicAudit(reasoning="", one_object=[
                PlanFlag(where="b1", note="one mill's states")])
        return SubtopicAudit(reasoning="")

    plan, _f, _r = select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", max_rounds=0)
    assert len(asks) == 2
    assert "slots returned unchanged: b2 — every slot named above must get a NEW entry" in asks[1]
    assert slots.entries_of(plan)["b2"] == "new a mill's gearing"
    assert "none may come back as it stands" in asks[0]
    assert "never another record, reading, measurement or account" in " ".join(asks[0].split())


def test_stage_1_resumes_at_the_step_it_stopped_in(tmp_path):
    """Stage 1 saves its state after every step: a run that dies in the
    first replan resumes there — no first plan, no shape check, no check 0
    again — and the resumed replan sees the same findings; the re-check
    judges only the slots the replan changed (check 0's fingerprints were
    kept). A state for another graph, or no resume, starts fresh."""
    path = str(tmp_path / "stage1_state.json")

    def stub(dies):
        calls = []

        def answer(kind, schema, system, user):
            calls.append((kind, system))
            if kind == "branches":
                return _slot_plan()
            if kind == "branches_replan":
                if dies:
                    raise RuntimeError("session ended")
                return _slot_plan("a lighthouse lamp")
            if kind == "plan_gate_alone":
                return GateAloneJudgment(acts_alone=False, words="", reason="r")
            if kind == "plan_isolation":
                head = user.split("\n", 1)[0]
                if "under test, a1:" in head and "Karvel" in head:
                    return IsolationVerdict(links=[IsolationLink(
                        other="b2", inference="one ledger keeps both",
                        carrier="Karvel ledger", carrier_in="a1")])
                return IsolationVerdict(links=[])
            return SubtopicAudit(reasoning="")
        return answer, calls

    seed = {"hypothesis": "rc", "hypothesis_neg": "not rc", "world": "w"}
    dying, _c1 = stub(True)
    with pytest.raises(RuntimeError):
        select_topic(LLMClient(mock=_replan_edits(dying)), G, seed_topic=seed, max_rounds=2,
                        state_path=path)
    saved = json.loads(Path(path).read_text())
    assert saved["next"] == {"rnd": 0, "do": "replan", "inc": 0} and len(saved["checked"]) == 1
    assert saved["core"]["hypothesis"] == "rc" and saved["shape"]["stage"] == "done"

    answer, calls = stub(False)
    topic = select_topic(LLMClient(mock=_replan_edits(answer)), G, seed_topic=seed,
                            max_rounds=2, state_path=path, resume=True)
    kinds = [k for k, _s in calls]
    assert "branches" not in kinds and kinds.count("branches_replan") == 1
    assert not any(s.startswith(SHAPE_AUDIT_SYSTEM) for _k, s in calls)
    assert kinds.count("plan_isolation") == 2      # a1 and the hypothesis only
    assert [r["round"] for r in topic.subtopic_rounds] == [0, 1]
    assert topic.subtopic_rounds[0]["changed_slots"] == ["a1"]
    assert slots.entries_of(topic)["a1"] == "a lighthouse lamp"
    # no resume, or a state for another graph: stage 1 starts fresh
    fresh, calls = stub(False)
    select_topic(LLMClient(mock=_replan_edits(fresh)), G, seed_topic=seed, max_rounds=2,
                    state_path=path)
    assert [k for k, _s in calls].count("branches") == 1
    other = {**G, "nodes": [*G["nodes"], {"id": "z9", "credence": 0.5}],
             "edges": [*G["edges"], {"source": "z9", "target": "a1", "lr": 2.0}]}
    assert PlanState(path, PlanState.graph_key(other), resume=True).resumed is False


def test_a_one_object_strand_needs_two_slots_kept_apart():
    """A strand that is one cause and the effect it brings about keeps no
    two slots apart, so it cannot be a one-object strand: the Corran
    example's [k] (r -> k) was confirmed as "one watch roster" (2026-10-28)
    and is now dropped; a strand with slots the sketch keeps apart is still
    judged."""
    from nl_wrapper.schemas import PlanFlag
    g = {"nodes": [{"id": n, "hypothesis": n == "H"}
                   for n in ("H", "r", "k", "x", "c", "z")],
         "edges": [{"source": "r", "target": "k", "lr": 2.0},
                   {"source": "k", "target": "H", "lr": 2.0},
                   {"source": "H", "target": "x", "lr": 2.0},
                   {"source": "c", "target": "x", "lr": 2.0},
                   {"source": "x", "target": "z", "lr": 2.0}]}
    sk = slots.sketch(g)
    labels = {s["label"]: s["slots"] for s in sk["strands"]}
    assert not kept_apart(sk, labels["k"])
    assert kept_apart(sk, labels["x"])        # z tells nothing about c
    plan = BranchPlan(branch_hints=[
        {"branch_id": s["label"],
         "slots": [{"node_id": n, "entry": f"e {n}", "if_false": f"not {n}"}
                   for n in s["slots"]]} for s in sk["strands"]])

    def stub(kind, schema, system, user):
        return SubtopicAudit(reasoning="", one_object=[
            PlanFlag(where="k", note="one watch roster"),
            PlanFlag(where="x", note="one start list")])
    _a, obj, _x, _u, _l = audit_plan(
        LLMClient(mock=stub), sk, "rc", plan, "shape")
    assert [x.where for x in obj] == ["x"]


def test_a_shape_finding_the_reshape_leaves_open_is_a_plan_note(monkeypatch):
    """One round of shape replans only: a strand every one of them leaves
    flagged is not reshaped again, nor touched by a slot round — it reaches
    the claim writers as a plan note beside the slot findings, and the run
    says none cleared it (D-198)."""
    # G's strands are each one cause and its effect (no two slots kept
    # apart): let them be judged, as a strand with slots kept apart is
    monkeypatch.setattr(stage1_check, "kept_apart", lambda sk, members: True)
    from nl_wrapper.schemas import PlanFlag
    calls = []

    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":    # the gate-alone judgment: clear
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        calls.append(kind)
        if kind == "branches":
            return _slot_plan()
        if kind == "branches_replan":                    # rewrites b1's strand
            p = _slot_plan()
            for e in p.branch_hints[1].slots:
                e.entry = "new " + e.entry
            return p
        if kind == "plan_isolation":
            return IsolationVerdict(links=[])
        if system.startswith(SHAPE_AUDIT_SYSTEM):
            return SubtopicAudit(reasoning="", one_object=[
                PlanFlag(where="b1", note="one mill's states")])
        return SubtopicAudit(reasoning="")

    said = []
    _p, found, rounds = select_branch_subtopics(
        LLMClient(mock=_replan_edits(stub)), G, "rc", "w", max_rounds=2, log=said.append)
    n = select_mod.SHAPE_REPLANS
    assert calls.count("branches_replan") == n          # the shape replans only
    assert rounds[0]["shape"]["left"] == 1 and rounds[0]["one_object"] == 0
    assert rounds[0]["shape"]["tried"] == [1] * n and rounds[0]["shape"]["kept"] == 1
    assert any("NONE cleared it: 1 left as plan notes" in str(x) for x in said)
    assert [r["repaired"] for r in rounds] == [False]
    assert finding_lines(found, slots.sketch(G)) == {
        "[b1]": ["[b1] reads as successive states of one object: one mill's states"]}


def test_the_shape_replan_kept_is_the_one_that_leaves_the_fewest_flags(monkeypatch):
    """D-198: the shape replans are made side by side and each is audited
    again; the one that leaves the fewest one-object strands is the plan,
    whichever came back first. One replan failing leaves the others."""
    monkeypatch.setattr(stage1_check, "kept_apart", lambda sk, members: True)
    from nl_wrapper.schemas import PlanFlag
    lock, made = threading.Lock(), []
    flag = PlanFlag(where="b1", note="one mill's states")

    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        if kind == "branches":
            return _slot_plan()
        if kind == "branches_replan":
            with lock:
                made.append(kind)
                take = len(made)
            if take == 2:
                raise RuntimeError("timed out")
            p = _slot_plan()
            for e in p.branch_hints[1].slots:
                e.entry = f"take {take} " + e.entry
            return p
        if kind == "plan_isolation":
            return IsolationVerdict(links=[])
        if system.startswith(SHAPE_AUDIT_SYSTEM):        # only take 3 clears it
            return SubtopicAudit(reasoning="", one_object=[] if "take 3" in user else [flag])
        return SubtopicAudit(reasoning="")

    said = []
    plan, found, rounds = select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", max_rounds=0, log=said.append)
    assert slots.entries_of(plan)["b1"].startswith("take 3 ")
    shape = rounds[0]["shape"]
    assert shape["left"] == 0 and sorted(shape["tried"]) == [0, 1] and shape["kept"] in (1, 2, 3)
    assert not finding_lines(found, slots.sketch(G))
    assert not any("NONE cleared it" in str(x) for x in said)


def test_claim_writers_see_only_their_own_planned_material():
    """No strand map and no territory (user, 2026-10-27): each claim call
    carries its own slot entry — no other slot's entry, no strand domain —
    and the ids of its strand-mates (the only claims it may share an
    invented name with). Every claim, the gate claim included, is one
    ordinary `annotate_edges` call: stage 1 plans every gate strand, and a
    topic from before that (`plan_gates=False`) just leaves the gate claim
    without planned material — nothing names a strand mid-run."""
    graph = json.loads((Path(__file__).resolve().parent.parent /
                        "examples" / "example-graph.json").read_text())
    base = oracle_mock(graph)
    prompts, kinds = {}, set()
    lock = threading.Lock()

    def stub(kind, schema, system, user):
        kinds.add(kind)
        if kind == "annotate_edges":
            nid = user.rsplit("proposition for ", 1)[1].split()[0]
            with lock:
                prompts.setdefault(nid, (system, user))
        return base(kind=kind, schema=schema, system=system, user=user)

    pipeline.run(LLMClient(mock=stub), graph, log=lambda *a, **k: None,
                 qc=False, seed_topic=MOCK_TOPIC)
    assert not any(k.startswith("annotate_edges_") for k in kinds)
    assert len(prompts) == len(graph["nodes"]) - 1
    for nid, (system, user) in prompts.items():
        assert "STRAND MAP" not in system + user, nid
        assert "NAME THE GATE STRAND" not in user, nid
        # no territory: the mock's strand and gate-strand domains
        assert not re.search(r"(gate )?domain node-", system + user), nid
        assert set(re.findall(r"sub (node-\d+)", system + user)) <= {nid}, nid
    u1 = prompts["node-1"][1]
    assert ("YOUR PLANNED MATERIAL: 'sub node-1 as planned' (when the claim is false, "
            "instead: 'not sub node-1'") in u1
    assert "YOUR STRAND'S OTHER CLAIMS: node-2, node-3, node-4 — " in u1
    # the gate claim node-5: its planned material, and its gate cluster as
    # strand-mates
    u5 = prompts["node-5"][1]
    assert "YOUR PLANNED MATERIAL: 'sub node-5 as planned'" in u5
    assert "YOUR STRAND'S OTHER CLAIMS:" in u5
    # G9 P2: a gate may share names with the two ends of its link
    assert "and the cause and outcome of the link you gate (" in u5
    assert "the link you gate" not in u1
    # a topic whose stage 1 planned no gate strand: the gate claim has no
    # planned material, its gate cluster is still its strand-mates
    old = select_topic(LLMClient(mock=oracle_mock(graph, plan_gates=False)), graph,
                       seed_topic=MOCK_TOPIC)
    lines = "\n".join(annotate.strand_lines(graph, "node-5", old))
    assert "YOUR PLANNED MATERIAL" not in lines
    assert "YOUR STRAND'S OTHER CLAIMS:" in lines
    assert "and the cause and outcome of the link you gate (" in lines


# ── the claim order (structure.claim_order) ─────────────────────────────────
# Offline checks of the order the claims are written in (no API).

def _hyp(nid="hypothesis"):
    return {"id": nid, "hypothesis": True, "credence": 0.5}


def _node(nid):
    return {"id": nid, "credence": 0.5}


def _e(s, t, lr=3.0, gate_node=None):
    d = {"id": f"e{s}{t}", "source": s, "target": t, "lr": lr}
    if gate_node:
        d["gate_id"] = gate_node
    return d


def check_order(graph):
    """Every claim once, the hypothesis first, every `write_after`
    dependency before its claim. Returns the order."""
    order = S.claim_order(graph)
    assert sorted(order) == sorted(n["id"] for n in graph["nodes"])
    assert order[0] == pf_core.hypothesis_id(graph["nodes"])
    pos = {n: i for i, n in enumerate(order)}
    for n, deps in S.write_after(graph).items():
        for d in deps:
            assert pos[d] < pos[n], (d, n)
    return order


# ── from test_downstream.py ────────────────────────────────────────────────────────
# Effect cones below the hypothesis: geometry (pf_core), the claim order,
# hypothesis-outward ordering across both sides, the effect-side
# annotation calls (incoming edges written at the effect), decoration
# ownership by narrator, the gate geometry with the hypothesis as a cut
# vertex, and a mock end-to-end run. Offline.

EX = Path(__file__).resolve().parent.parent / "examples"


GRAPH = json.loads((EX / "example-graph-downstream.json").read_text())


UP_ONLY = json.loads((EX / "example-graph.json").read_text())


HYP = "hypothesis"


DOWN = {"node-20", "node-21", "node-24", "node-25", "node-27"}


CO_CAUSES = {"node-22", "node-26"}          # roots feeding effects


UC_DOWN = "node-23"                          # gates hypothesis -> node-20


def _recording(kinds, prompts=None, graph=GRAPH):
    base = oracle_mock(graph)

    def stub(kind, schema, system, user):
        kinds.append(kind)
        if prompts is not None:
            prompts.append((kind, system, user))
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def test_the_claim_order_on_every_graph():
    """Every graph: every claim once, the hypothesis first, every
    `write_after` dependency first (`check_order`), and
    - strands: two cause strands, then the effect strand; each from the
      hypothesis outward (an outcome before its causes on the cause side);
    - gates: a gate claim after the narrator of the link it gates (the
      link's source on the cause side), nested gates included, its strand
      right after the strand it gates;
    - definitions: on the cause side the whole before its parts (each part
      written to fit the whole it defines); on the effect side the parts
      before the whole (a joint effect after its causes);
    - both sides: the whole cause side before the effect strands, in id
      order (ruling Q5: `util.natural_key`, the prompts' order)."""
    def strands():
        nodes = [_hyp("H")] + [_node(x) for x in ["X0", "X1", "X2", "Y0", "Y1", "E0", "E1"]]
        edges = [_e("X0", "H"), _e("X1", "X0"), _e("X2", "X1"),
                 _e("Y0", "H"), _e("Y1", "Y0"), _e("H", "E0"), _e("E0", "E1")]
        order = check_order({"nodes": nodes, "edges": edges})
        assert order == ["H", "X0", "X1", "X2", "Y0", "Y1", "E0", "E1"]

    def gates(graph):
        order = check_order(graph)
        pos = {n: i for i, n in enumerate(order)}
        _keys, strand_of = S.claim_strands(graph)
        gated = [e for e in graph["edges"] if e.get("gate_id")]
        assert gated
        for e in gated:
            assert pos[e["source"]] < pos[e["gate_id"]], e
            host = strand_of[e["source"]]
            assert strand_of[e["gate_id"]][:len(host)] == host, e   # right after its host

    nested = {"nodes": [_hyp("hypothesis")] + [_node(x) for x in
                                               ["s", "t", "u1", "u1a", "u2", "u2a"]],
              "edges": [_e("t", "hypothesis"), _e("s", "t", gate_node="u1"),
                        _e("u1a", "u1", gate_node="u2"), _e("u2a", "u2")]}

    def definitions():
        nodes = [_hyp("H")] + [_node(x) for x in ["t", "a", "b", "w", "p", "q"]]
        graph = {"nodes": nodes,
                 "edges": [_e("t", "H"), _e("H", "p"), _e("H", "q")],
                 "conjunctions": [
                     {"sources": ["a", "b"], "target": "t", "operator": "and", "leak": 0.0},
                     {"sources": ["p", "q"], "target": "w", "operator": "or", "leak": 0.0}]}
        pos = {n: i for i, n in enumerate(check_order(graph))}
        assert pos["t"] < pos["a"] and pos["t"] < pos["b"]
        assert pos["p"] < pos["w"] and pos["q"] < pos["w"]

    def both_sides():
        order = check_order(GRAPH)
        pos = {n: i for i, n in enumerate(order)}
        up = [n for n in order[1:] if n not in DOWN | CO_CAUSES | {UC_DOWN}]
        assert max(pos[n] for n in up) < min(pos[n] for n in DOWN)
        assert pos["node-20"] < pos[UC_DOWN]      # the gate of hypothesis -> node-20
        bs = S.top_level_branches(GRAPH)
        sides = [(b["branch_id"], b["side"]) for b in bs]
        assert sides == [("node-1", "up"), ("node-6", "up"), ("node-9", "up"),
                         ("node-14", "up"), ("node-20", "down"), ("node-24", "down")]
        d = {b["branch_id"]: b for b in bs}
        assert d["node-20"]["cone"] == {"node-20", "node-21", "node-22"}
        assert d["node-24"]["depth"] == 4

    assert not (broken := _failing({
        "strand by strand": strands,
        "gates, example graph": lambda: gates(UP_ONLY),
        "gates, nested": lambda: gates(nested),
        "definitions": definitions,
        "both sides once": both_sides})), broken


@pytest.fixture(scope="module")
def downstream_run():
    """One oracle run on the downstream fixture, shared by the tests that
    read it: (result, call kinds, (kind, system, user) prompts)."""
    kinds, prompts = [], []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(plan_mod, "ENTRY_WORDS", (1, 40))
        res = pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                           log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    return res, kinds, prompts


def test_effect_call_writes_incoming_edges_against_fixed_causes(downstream_run):
    """Causes are annotated before effects (parents first on the effect
    side), and each effect's call writes its incoming edges."""
    _res, _kinds, prompts = downstream_run
    ann = [(k, u) for k, _, u in prompts if k == "annotate_edges"]
    calls = [re.search(r"proposition for (\S+)\s+ONLY", u).group(1)
             for _, u in ann]
    # the order: every cause-side claim before any effect, parents first
    assert sorted(calls) == sorted(n["id"] for n in GRAPH["nodes"]
                                   if n["id"] != HYP)
    first_down = min(calls.index(n) for n in DOWN)
    last_up = max(i for i, n in enumerate(calls)
                  if n not in DOWN | CO_CAUSES | {UC_DOWN})
    assert last_up < first_down
    pos = {n: i for i, n in enumerate(calls)}
    assert pos["node-20"] < pos["node-21"] and pos["node-22"] < pos["node-21"]
    assert pos["node-26"] < pos["node-24"] < pos["node-25"] < pos["node-27"]
    assert pos["node-20"] < pos[UC_DOWN]

    def call(nid):
        return next(u for _, u in ann if f"proposition for {nid} ONLY" in u)

    # an effect writes its incoming edges, from every cause
    tail = call("node-21").split("YOUR EDGES", 1)[1]
    pairs = set(re.findall(r"edge \S+ \[(\S+) -> (\S+)\]", tail))
    assert pairs == {("node-20", "node-21"), ("node-22", "node-21")}
    # the head effect writes hypothesis -> node-20; the gate claim is
    # written after both ends exist, from its planned material, in an
    # ordinary call (no strand to name: stage 1 planned it)
    u20 = call("node-20")
    assert "[hypothesis -> node-20]" in u20.split("YOUR EDGES", 1)[1]
    u23 = call("node-23")
    assert '- node-20: "' in u23                  # both ends already written
    assert "YOUR PLANNED MATERIAL: 'sub node-23 as planned'" in u23
    assert "NAME THE GATE STRAND" not in u23 and "gate_domains" not in u23
    # a co-cause root: its edge into the effect is written at the effect
    assert "YOUR EDGES" not in call("node-22")


def test_every_edge_is_seeded_and_owned_by_its_narrator(downstream_run):
    res, kinds, _prompts = downstream_run
    n_def = len(GRAPH["edges"])
    assert sum("relation_reason" in e for e in res["gold"]["edges"]) == n_def
    assert kinds.count("edge_reasons") == 0          # all seeded
    assert set(res["glossary"]) == {n["id"] for n in GRAPH["nodes"]}
    # the oracle run is clean on the downstream fixture
    fin = res["qc"]["final"]
    assert fin["unreasoned_edges"] == []
    for key in ("dangling", "prop_variety"):
        assert fin[key] == [], key
    # every claim, the hypothesis included, lands a starting-credence blurb
    nodes = {n["id"]: n for n in res["gold"]["nodes"]}
    assert all("credence_reason" in nodes[n] for n in ("node-21", "node-22", HYP))
    # step-3 ownership: a claim's call writes the edges it narrates
    topic = SimpleNamespace(world="w")
    out = reasons.claim_relations(
        LLMClient(mock=oracle_mock(GRAPH)), GRAPH, "node-20",
        res["glossary"], topic)
    assert set(out) == {(HYP, "node-20")}
    out = reasons.claim_relations(
        LLMClient(mock=oracle_mock(GRAPH)), GRAPH, "node-21",
        res["glossary"], topic)
    assert set(out) == {("node-20", "node-21"), ("node-22", "node-21")}


def test_dependence_through_the_hypothesis_is_modelled_for_the_variety_nets():
    """Full-DAG geometry (ruling 2026-10-08): two effects of the hypothesis
    share it as an ancestor, and a cause of the hypothesis reaches its
    effects — a shared invented entity between such a pair is licensed
    (their dependence runs through the hypothesis, which the graph
    models), not a cross-strand leak. Two causes in different strands
    still fail."""
    gl = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}
    gl["node-20"] = "the Karvel Ledger recorded a forty-mark payment"
    gl["node-24"] = "an audit of the Karvel Ledger found three missing pages"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert not any(set(f["nodes"]) == {"node-20", "node-24"} for f in fails), fails
    gl["node-24"] = "claim node-24 holds"
    gl["node-1"] = "the Karvel Ledger lists the guild's arrears"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert not any(set(f["nodes"]) == {"node-1", "node-20"} for f in fails), fails
    # a chain on the effect side is exempt as before
    gl["node-1"] = "claim node-1 holds"
    gl["node-21"] = "the Karvel Ledger's missing pages were burned"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert not any(set(f["nodes"]) == {"node-20", "node-21"} for f in fails)
    # two causes of the hypothesis in different strands: still a failure
    gl["node-21"] = "claim node-21 holds"
    gl["node-20"] = "claim node-20 holds"
    causes = sorted({e["source"] for e in GRAPH["edges"] if e["target"] == HYP})
    strands = S.top_level_branches(GRAPH)
    by_strand = {}
    for b in strands:
        for h in b["heads"]:
            by_strand.setdefault(b["branch_id"], []).append(h)
    picks = [hs[0] for hs in by_strand.values() if hs[0] in causes][:2]
    assert len(picks) == 2, by_strand
    gl[picks[0]] = "the Karvel Ledger recorded a forty-mark payment"
    gl[picks[1]] = "an audit of the Karvel Ledger found three missing pages"
    fails = [f for f in qc.prop_variety(gl, GRAPH, HYP)
             if f["level"] == "failure"]
    assert any(set(f["nodes"]) == set(picks) for f in fails), (picks, fails)


def test_coparent_gate_never_rewrites_the_hypothesis():
    """node-24 has causes {hypothesis, node-26}: when the judge names the
    hypothesis as an offending co-parent, the repair goes to node-26."""
    base = oracle_mock(GRAPH)
    state, repairs = {"n": 0}, []

    def stub(kind, schema, system, user):
        if kind == "qc_coparents" and "node-26" in user and HYP in user:
            state["n"] += 1
            if state["n"] <= 3:                  # the three first votes
                return IndependenceVerdict(
                    independent=False, offending=[HYP, "node-26"],
                    note="both rest on the harbor ledger")
        if kind == "annotate_repair":
            repairs.append(re.search(r"proposition for (\S+)\s+ONLY",
                                     user).group(1))
        if kind == "annotate_edit":           # a co-parent finding: passage edit
            repairs.append(re.search(r"PASSAGE EDIT — the proposition for "
                                     r"(\S+) currently", user).group(1))
            edits.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    edits = []
    res = pipeline.run(LLMClient(mock=stub), GRAPH, log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    rep = res["qc"]["pass-1"]["coparent_gate"]
    assert rep["failures"] and rep["failures"][0]["target"] == "node-24"
    assert repairs == ["node-26"]
    # G9 P16: a stage-2 passage edit carries the review's narrower anchor
    # (D-64), never the whole rewrite's "go back to it" (D-43)
    assert "leave the rest of your claim as written" in edits[0]
    assert "go back to it" not in edits[0]
    assert res["glossary"][HYP] == "claim hypothesis holds"
    assert rep["remaining"] == []


# ── from test_side_effects.py ──────────────────────────────────────────────────────
# Side effects: outcomes hanging off cause-side claims that are effects of
# neither the hypothesis nor a gate node (pf 1.3's generator grows them
# freely — the first generated graph crashed the old chunker with an unowned
# node). They are effect-side nodes, in their own cone grown away from the
# cause they hang off, narrated at their own call, in the strand of that
# cause. Hand-made skeleton; no probability-flow needed.

def _graph():
    """H <- A <- R;  A -> S <- W (S: a side effect of A, W its co-cause
    root);  S -> S2 (a deeper side effect);  H -> E;  B -> H."""
    def node(i, role=None):
        n = {"id": i, "credence": 0.5, "desc": ""}
        if role == "hypothesis":
            n["hypothesis"] = True
        return n

    def edge(i, s, t, lr=4.0):
        return {"id": f"e{i}", "source": s, "target": t, "lr": lr, "up": 2.0, "down": 0.5}

    nodes = [node("H", "hypothesis"), node("A", "conclusion"), node("R"),
             node("S", "conclusion"), node("W"), node("S2", "conclusion"),
             node("E", "conclusion"), node("B")]
    edges = [edge(1, "A", "H"), edge(2, "R", "A"), edge(3, "A", "S"),
             edge(4, "W", "S"), edge(5, "S", "S2"), edge(6, "H", "E"),
             edge(7, "B", "H")]
    return {"nodes": nodes, "edges": edges, "conjunctions": []}


def test_effect_side_geometry():
    """Effects, narrators, effect cones and d-separated child groups on the
    downstream fixture; a node that is both an ancestor of the hypothesis
    and a co-cause of an effect stays on the cause side; side effects are
    effect-side nodes in their cause's strand."""
    assert not (broken := _failing({
        "downstream fixture": _downstream_geometry,
        "an upstream co-cause stays on the cause side": _upstream_co_cause,
        "side effects": _side_effect_geometry})), broken


def _downstream_geometry():
    down = pf_core.downstream_ids(GRAPH["nodes"], GRAPH["edges"])
    assert down == DOWN                       # co-causes are NOT effects
    narr = S.narrators(GRAPH)
    for e in GRAPH["edges"]:
        k = (e["source"], e["target"])
        if e["target"] in DOWN:
            assert narr[k] == e["target"], k  # written at the effect
        else:
            assert narr[k] == e["source"], k  # written at the cause
    assert HYP not in narr.values()           # never a narrator
    # the cause-only fixture is untouched: every edge source-narrated
    assert all(v == k[0] for k, v in S.narrators(UP_ONLY).items())
    assert pf_core.downstream_ids(UP_ONLY["nodes"], UP_ONLY["edges"]) == set()
    edges, all_ids = GRAPH["edges"], {n["id"] for n in GRAPH["nodes"]}
    a = pf_core.downstream_cone("node-20", edges, all_ids, HYP)
    b = pf_core.downstream_cone("node-24", edges, all_ids, HYP)
    assert a == {"node-20", "node-21", "node-22"}
    assert b == {"node-24", "node-25", "node-26", "node-27"}
    assert HYP not in a | b and not (a & b)
    groups = pf_core.d_separated_child_groups(GRAPH["nodes"], edges, HYP)
    assert sorted(map(sorted, groups)) == [["node-20"], ["node-24"]]


def _upstream_co_cause():
    """Its edge into the effect is narrated by the effect, it is not part
    of the effect cone, and the effect is written after it."""
    g = {"nodes": [{"id": "hypothesis", "hypothesis": True, "credence": 0.4},
                   {"id": "a", "credence": 0.4}, {"id": "e", "credence": 0.4}],
         "edges": [{"id": "e1", "source": "a", "target": "hypothesis", "lr": 3.0},
                   {"id": "e2", "source": "hypothesis", "target": "e", "lr": 4.0},
                   {"id": "e3", "source": "a", "target": "e", "lr": 2.0}]}
    assert S.narrators(g) == {("a", "hypothesis"): "a", ("hypothesis", "e"): "e",
                              ("a", "e"): "e"}
    assert pf_core.downstream_cone("e", g["edges"], {"hypothesis", "a", "e"}, HYP) == {"e"}
    order = check_order(g)
    assert order.index("e") > order.index("a")


def _side_effect_geometry():
    g = _graph()
    assert pf_core.cause_core(g) == {"H", "A", "R", "B"}
    assert pf_core.side_effects(g) == {"S", "S2"}          # W is a co-cause root
    assert pf_core.effect_side(g) == {"E", "S", "S2"}
    ((anchor, cone),) = pf_core.side_effect_cones(g)
    assert anchor == "A" and cone == {"S", "S2", "W"}
    narr = S.narrators(g)
    assert narr[("A", "S")] == "S" and narr[("W", "S")] == "S"   # narrated at the effect
    assert narr[("S", "S2")] == "S2" and narr[("A", "H")] == "A"
    # the claim order covers every node (the first generated graph crashed
    # the old chunker here); a side effect is written against its cause
    order = check_order(g)
    assert order.index("A") < order.index("S") < order.index("S2")
    branches = S.top_level_branches(g)
    a_branch = next(b for b in branches if "A" in b["cone"])
    assert {"S", "S2", "W"} <= a_branch["cone"]      # the strand of the cause


# ── from test_gating_phrasing.py ───────────────────────────────────────────────────
# Effect-aware gate phrasing (nl_wrapper.gating): a gate node is written
# for what its gate DOES (switch off / damp / amplify / reverse the link).
# Hand-made skeletons; no probability-flow needed.

def _skeleton(with_gates=True):
    """H ← A gated by G1 (removed); H ← C gated by G2 (strengthened), G2
    also a cause of H; H → E gated by G3 (reversed)."""
    def node(i, role=None):
        n = {"id": i, "credence": 0.5, "desc": ""}
        if role == "hypothesis":
            n["hypothesis"] = True
        return n

    def edge(i, s, t, lr, gate_node=None, effect=None):
        e = {"id": f"e{i}", "source": s, "target": t, "lr": lr, "up": 2.0, "down": 0.5}
        if gate_node:
            e["gate_id"] = gate_node
            if with_gates:
                e["gate"] = {"node": gate_node, "up": 1.0, "down": 1.0,
                             "effect": effect}
        return e

    nodes = [node("H", "hypothesis"), node("A"), node("G1"), node("C"),
             node("G2"), node("E", "conclusion"), node("G3")]
    edges = [edge(1, "A", "H", 8.0, "G1", "removed"),
             edge(2, "C", "H", 4.0, "G2", "strengthened"),
             edge(3, "G2", "H", 1.5),
             edge(4, "H", "E", 6.0, "G3", "reversed")]
    g = {"nodes": nodes, "edges": edges, "conjunctions": []}
    if with_gates:
        g["schema"] = "causal-graph"
    return g


def _lines(graph, nid, case=None):
    geo = annotate.Geometry(graph)
    return "\n".join(annotate.neighbourhood_lines(
        graph, nid, case or {"H": 1, "A": 1, "C": 1, "E": 1}, geo))


GATE_COMMON = ("speaks only to HOW the cause's influence",
               "disjoint from the main case except for the link it gates")


NEIGHBOURHOOD_CASES = [
    ("G1", "gate", ["it GATES edge e1 [A -> H] (while it holds it switches off", "SWITCHES"]),
    ("G2", "gate", ["it GATES edge e2 [C -> H] (while it holds it strengthens", "AMPLIFIES",
                    # a gate with its own weight is also a plain cause
                    "it is a CAUSE of H (edge e3"]),
    ("G3", "gate", ["it GATES edge e4 [H -> E] (while it holds it reverses", "REVERSES"]),
    # the endpoints see the gate by its effect (E writes H -> E)
    ("A", "main", ["the edge e1 [A -> H] is GATED by G1: a separate claim that "
                   "switches off this link while it holds"]),
    ("E", "main", ["is GATED by G3: a separate claim that reverses this link"]),
]


def test_every_claims_neighbourhood_lines_follow_the_gate_effect():
    wrong = {}
    for nid, kind, wants in NEIGHBOURHOOD_CASES:
        text = _lines(_skeleton(), nid)
        bad = [f"missing {w!r}" for w in wants if w not in text]
        if kind == "gate":
            if "voids" in text:                  # no hard-gate-only wording
                bad.append("says 'voids'")
            bad += [f"missing {c!r}" for c in GATE_COMMON if c not in text]
        if bad:
            wrong[nid] = bad
    assert not wrong, wrong


def test_gating_helpers_follow_the_effect():
    g = _skeleton()
    assert gating.effect_of(g, "G2", "C", "H") == "strengthened"
    assert gating.effect_of(g, "G2") == "strengthened"
    assert gating.effect_of(g, "nobody") is None
    assert gating.gate_effect({"gate": {"effect": "bogus"}}) == "removed"
    assert gating.judge_role("reversed") == "   (gate — reverses the link while it holds)"
    rep = gating.repair_line("G3", "H", "E", "shares a witness", "reversed")
    # the change in the gate prompts' words, never pf's effect name (MSG-15)
    assert "gates the link H -> E (while it holds it reverses the link)" in rep
    cause = gating.repair_line("H", "H", "E", "shares a witness", "reversed", others=["G3"])
    assert cause.startswith("- your claim H, the cause of the gated link H -> E")
    assert "G3" in cause and "gates" not in cause      # MSG-24
    assert "it must still reverse the link" in rep and "remove what ties it" in rep


def test_audit_confirms_what_either_judgment_raises(monkeypatch):
    """The holistic audit always takes two judgments: a one-object strand
    only the SECOND names still goes to a third judgment, which confirms
    it (qc.majority would have dropped it: only its first judgment's
    findings are in play)."""
    # G's strands are each one cause and its effect (no two slots kept
    # apart): let them be judged, as a strand with slots kept apart is
    monkeypatch.setattr(stage1_check, "kept_apart", lambda sk, members: True)
    from nl_wrapper.schemas import PlanFlag
    asks, n = [], {"audit": 0}

    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":    # the gate-alone judgment: clear
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        if kind in ("branches", "branches_replan"):
            asks.append(user)
            return _slot_plan()
        if kind == "plan_isolation":
            return IsolationVerdict(links=[])
        n["audit"] += 1
        if n["audit"] in (2, 3):             # the second and the third judgment
            return SubtopicAudit(reasoning="", one_object=[
                PlanFlag(where="a1", note="one ledger read three ways")])
        return SubtopicAudit(reasoning="")

    # the first two judgments run in parallel: whichever lands second, one
    # raises the strand, the other does not, and the third confirms it
    _p, found, rounds = select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", max_rounds=1, workers=1)
    assert rounds[0]["shape"]["one_object"] == 1
    assert "reads as successive states of one object: one ledger read three ways" in asks[1]


def test_the_planner_and_audit_prompts_carry_the_rules_plan_findings_taught():
    """Each rule a plan finding taught stays in the planner's or an audit's
    prompt:
    - Pier 9's first plan check (20 pairs): chains of one kind of factor,
      strands built on the question's own object, payoff carried by
      effects and gates; replay 8's semantic read (2026-10-28);
    - s437 review: a held-off link written as ruling its target out (C2),
      a held-off consequence read as a sign of the hypothesis (C1),
      present-tense standing arrangements beside past events;
    - G9 S1-16: the short stakes clause in a ROLE, said in full here;
    - Corran (2026-10-28): a cause and its effect may concern one
      arrangement, so such a strand is no one-object strand."""
    sysp, audit, shape = (" ".join(x.split()) for x in (
        BRANCH_SYSTEM, ENTRY_AUDIT_SYSTEM, SHAPE_AUDIT_SYSTEM))
    rules = {
        "planner": (sysp, [
            "STAKES IN THE WRONG SLOT", "MOTIVE, OPPORTUNITY AND PAYOFF ARE CAUSES' MATERIAL",
            "THROUGH THE PARENT, THROUGH THE CHILD", "a different kind of factor",
            "ONE OBJECT, SEVERAL SLOTS", "QUESTION'S OWN OBJECT", "A STORY ACROSS SLOTS",
            "the ROLE is binding", "A STRAND IS NOT A THEME", "BEFORE YOU RETURN",
            "a part of an AND definition", "A TRACE OF THE METHOD", "A BROKEN LINK",
            "EVERY LINK IS REAL, AND RUNS ONE WAY", "what it records or describes",
            "the slots downstream of that one", "Nor may it make the link's SOURCE likelier",
            "A CHECK ON THE ACT", "no stake over the hypothesis",
            "A causal link moves likelihood, never certainty",
            "A definition is not a causal link", "as a juror in this case",
            "never takes a linked entry's fact for granted", "ONE TENSE",
            'A ROLE that says "no stakes over the hypothesis" means no motive, '
            "opportunity, payoff or risk of being found out over it",
            "A reason or a chance for what a slot brings about"]),
        "entry audit": (audit, ["as a juror in this case",
                                "cannot both hold (the cause rules its target out)"]),
        "shape audit": (shape, ["A cause and the effect it brings about may concern "
                                "one arrangement"])}
    missing = {p: gone for p, (text, must) in rules.items()
               if (gone := [r for r in must if r not in text])}
    assert not missing, missing
    # the plan check's own test leads, with the failure modes it found
    assert sysp.index("THE TEST") < sysp.index("ONE WORLD, ONE ERA")
    # no territory: retired 2026-10-27 (it pulled a strand toward one object)
    assert "territor" not in sysp.lower() and "domain" not in sysp


def test_every_slot_role_and_sketch_line_says_what_it_may_carry():
    """The sketch says at each slot what it may carry (one row per rule):
    - roles: only a direct cause of the hypothesis may carry stakes; an
      upstream cause is a different kind of factor reaching it through
      named slots; a consequence is never a fresh sign; a slot on no path
      bears on it in no way;
    - held off (Pier 9: hypothesis -> n4, n19 -> n13 and n15 -> n14, all
      planned as if they brought it about): a link whose factor is below 1
      says HELD OFF / HOLDS OFF on both ends;
    - side effects: a slot sharing a cause with the hypothesis bears on it
      through that cause (the old ROLE said "in no way"); the stakes
      clause is short (G9 S1-16);
    - definitions (Pier 9's n2 and n5; r10 plans 2026-10-29; 2026-11-04):
      an AND part NEUTRAL on its own, an OR part one interchangeable route,
      the condition the whole needs, never one way of meeting it; the
      whole one level up, closed over exactly its parts;
    - an OR part may share its whole's subject as a separate event (G9 P5,
      R-4); an AND part keeps "a different institution";
    - a definitional hypothesis (gen-416 r1, 2026-11-02): its parts are
      the hypothesis spelled out, never neutral; another definition's
      parts keep the neutral role;
    - a gate (D-30, G9 S1-11; Pier 9's n11): it tells nothing about its
      link's source, and reaches the hypothesis through the target, through
      how the gated cause acts on it, or not at all below it."""
    def graph(nodes, edges, conj=()):
        return {"nodes": [{"id": n, "hypothesis": n == "H"} for n in nodes],
                "edges": [{"source": s, "target": t, "lr": lr, **({"gate_id": gt} if gt else {})}
                          for s, t, lr, gt in edges],
                "conjunctions": [{"target": w, "sources": ps, "operator": op}
                                 for w, ps, op in conj]}

    def defn(op):
        return slots.sketch(graph("Hwpq", [("w", "H", 2.0, None)], [("w", ["p", "q"], op)]))

    import check_plan_example as tool
    roles = slots.sketch(graph("Hduefc", [("u", "d", 2.0, None), ("d", "H", 2.0, None),
                                          ("H", "e", 2.0, None), ("e", "f", 2.0, None),
                                          ("c", "e", 2.0, None)]))
    held = slots.sketch(graph("Haecf", [("a", "H", 0.5, None), ("H", "e", 0.5, None),
                                        ("c", "e", 2.0, None), ("H", "f", 2.0, None)]))
    side = slots.sketch(graph("Hsexc", [("s", "H", 2.0, None), ("s", "e", 2.0, None),
                                        ("H", "x", 2.0, None), ("c", "x", 2.0, None)]))
    and_, or_ = defn("and"), defn("or")
    hyp_and, hyp_or = slots.sketch(_hyp_def_graph()), slots.sketch(_hyp_def_graph("or"))
    up = slots.sketch(graph("Hstq", [("s", "t", 2.0, "q"), ("t", "H", 2.0, None)]))
    plain = slots.sketch(G)

    def head(sk):
        return "\n".join(slots.sketch_lines(sk))

    rows = [   # (case, text, starts with, must contain, must not contain)
        ("direct cause", slots.role(roles, "d"), "acts on the hypothesis DIRECTLY", [], []),
        ("direct cause's line", slots.slot_line(roles, "d"), None,
         ["ROLE: acts on the hypothesis DIRECTLY"], []),
        ("upstream cause", slots.role(roles, "u"),
         "reaches the hypothesis ONLY through d: a DIFFERENT KIND of factor",
         ["itself carrying no stakes over the hypothesis"], []),
        ("consequence", slots.role(roles, "e"), "a CONSEQUENCE of the hypothesis", [], []),
        ("later consequence", slots.role(roles, "f"),
         "bears on the hypothesis ONLY through e", [], []),
        ("no path", slots.role(roles, "c"), "on NO path to or from the hypothesis", [], []),
        ("held-off consequence's line", slots.slot_line(held, "e"), None,
         ["brought about by c; HELD OFF by the hypothesis (made less likely by it)",
          "ROLE: a CONSEQUENCE the hypothesis HOLDS OFF: something it makes LESS likely"], []),
        ("holding-off cause's line", slots.slot_line(held, "a"), None,
         ["HOLDS OFF the hypothesis (makes it less likely)"], []),
        ("holding-off cause", slots.role(held, "a"), None,
         ["acts on the hypothesis DIRECTLY, HOLDING IT OFF"], []),
        ("plain consequence", slots.role(held, "f"),
         "a CONSEQUENCE of the hypothesis: something it brings about", [], []),
        ("side effect", slots.role(side, "e"),
         "a SIDE EFFECT of s: it shares a cause with the hypothesis and bears on it "
         "ONLY through s", [], []),
        ("off every path", slots.role(side, "c"),
         "on NO path to or from the hypothesis: it bears on the hypothesis in no way",
         ["no stakes over the hypothesis"], []),
        ("AND part", slots.role(and_, "p"),
         "a condition of w, NEUTRAL on its own: what w carries appears only when q also holds",
         ["while w fails it says nothing about the hypothesis",
          "never q's reason or consequence",
          "a bound where it needs a quantity, a kind where it needs a kind",
          "never one particular way of meeting it", "no further condition w does not need",
          "different institution"], []),
        ("AND whole", slots.role(and_, "w"), "acts on the hypothesis DIRECTLY",
         ["a DEFINITION over p and q (AND): ONE fact one level up from them",
          "nor a wider umbrella", "nothing it asserts is left open"], []),
        ("OR part", slots.role(or_, "p"), None,
         ["one of the interchangeable ways w can hold",
          "which part made w hold must not matter", "on its own it guarantees w",
          "its own one kind",
          "a separate event from q's: it may share w's own subject (the one ferry, "
          "the one fund), never as a state or reading of that subject",
          "about the rest of the case it tells exactly what w tells"],
         ["different institution"]),
        ("OR whole", slots.role(or_, "w"), None,
         ["(OR): ONE fact one level up",
          "CLOSED set of named kinds whose members are exactly p and q"], []),
        ("hypothesis's AND part", slots.role(hyp_and, "p"),
         "one of the CONDITIONS THAT TOGETHER ARE the hypothesis: it holds exactly when "
         "every one of p and q does",
         ["NOT a neutral condition", "never q's reason or consequence nor one of them again"],
         ["NEUTRAL on its own"]),
        ("hypothesis's part's line", slots.slot_line(hyp_and, "p"), None,
         ["a part of THE HYPOTHESIS's definition (the hypothesis cannot hold without it)"], []),
        ("another definition's part", slots.role(hyp_and, "r"),
         "a condition of w, NEUTRAL on its own", [], []),
        ("definitional hypothesis's sketch", head(hyp_and), None,
         ["THE HYPOTHESIS IS A DEFINITION: it holds exactly when every one of p and q hold.",
          "The rule that a definition's part is neutral on its own does not apply to them"],
         []),
        ("hypothesis's OR part", slots.role(hyp_or, "p"),
         "one of the WAYS THE HYPOTHESIS HOLDS", [], []),
        ("OR hypothesis's sketch", head(hyp_or), None, ["at least one of p or q holds"], []),
        ("plain hypothesis's sketch", head(plain), None, [],
         ["THE HYPOTHESIS IS A DEFINITION"]),
        ("gate upstream", slots.role(up, "q"),
         "a gate: a condition on how its link operates, drawn from something its source "
         "is not about",
         ["it tells nothing about s (it neither presupposes, regulates nor rests on what s "
          "is about), and, apart from changing how s acts on t, nothing about t: picture "
          "s's subject gone from the case, and q must not move t",
          "it reaches the hypothesis ONLY through t"], []),
        ("gate on a link into the hypothesis", slots.role(plain, "u1"), None,
         ["ONLY through how b1 acts on it",
          "apart from changing how b1 acts on the hypothesis, nothing about the hypothesis"],
         []),
        ("gate's cause", slots.role(plain, "u2"), None, ["ONLY through u1"], []),
        ("gate below the hypothesis", slots.role(slots.sketch(tool.EXAMPLE_GRAPH), "g"),
         None, ["it bears on the hypothesis in no way"], []),
    ]
    wrong = {}
    for case, text, start, musts, nots in rows:
        bad = [f"does not start {start!r}"] if start and not text.startswith(start) else []
        bad += [f"missing {m!r}" for m in musts if m not in text]
        bad += [f"has {m!r}" for m in nots if m in text]
        if bad:
            wrong[case] = bad
    assert not wrong, wrong
    # the structure behind the lines: the held-off links (a skeleton edge
    # reads its factor when the cause holds) and the definitional hypothesis
    assert held["off"] == {("a", "H"), ("H", "e")}
    assert slots.holds_off({"up": 0.64, "down": 1.57}) and not slots.holds_off({"up": 2.0})
    assert slots.hyp_definition(hyp_and) == ("and", ["p", "q"])
    assert slots.hyp_definition(plain) is None


def _hyp_def_graph(op="and"):
    """The hypothesis H defined over p and q, p with a cause c, H with an
    effect e — and a second definition w over r and s acting on e."""
    return {"nodes": [{"id": n, "hypothesis": n == "H"}
                      for n in ("H", "p", "q", "c", "e", "w", "r", "s")],
            "edges": [{"source": "c", "target": "p", "lr": 2.0},
                      {"source": "H", "target": "e", "lr": 2.0},
                      {"source": "w", "target": "e", "lr": 2.0}],
            "conjunctions": [{"target": "H", "sources": ["p", "q"], "operator": op},
                             {"target": "w", "sources": ["r", "s"], "operator": "and"}]}


def test_a_definitional_hypothesis_leaves_its_parts_causes_the_stakes():
    """G9 S1-03: a definitional hypothesis's parts are its only parents, and
    they carry no stakes; the slot that acts directly on a part is the
    case's direct cause, the one that may carry them. G9 P6 (D-06): the
    parts each read the hypothesis's own object — the sketch says they are
    the one exception to the one-reader rule, and the plan check's request
    for one part says so about the others (a stake or a story between them
    still is a tie)."""
    g = _hyp_def_graph()
    sk = slots.sketch(g)
    c = slots.role(sk, "c")
    assert c.startswith("acts on the hypothesis's definition DIRECTLY, through p — "
                        "one of the only slots that may carry a motive")
    assert "no stakes over the hypothesis" in slots.role(sk, "p")
    head = " ".join("\n".join(slots.sketch_lines(sk)).split())
    assert ("they are the one exception to the rule above: each reads the "
            "hypothesis's own object, as one separate share of what it asserts") in head
    note = qc.isolation.plan_definition_note("p", ["q", "c"], g)
    assert len(note) == 1 and note[0].startswith("DEFINITION: p and q are parts")
    assert "A stake, a story or a step between them still is one." in note[0]
    assert qc.isolation.plan_definition_note("c", ["q"], g) == []
    assert qc.isolation.plan_definition_note("p", ["c"], g) == []
    assert qc.isolation.plan_definition_note("a1", ["a2"], G) == []
    # the request carries it; the system prompt stays the cached prefix
    asked = {}

    def stub(kind, schema, system, user):
        asked.setdefault(user.split("\n", 1)[0], (system, user))
        return IsolationVerdict(links=[])
    ent = {n: f"entry {n}" for n in ("p", "q", "c", "e", "w", "r", "s")}
    qc.run_plan_isolation(LLMClient(mock=stub), g, {**ent, "H": "the hypothesis"}, 2)
    (sp, up), = [v for k, v in asked.items() if "under test, p:" in k]
    assert "DEFINITION: p and q" in up and "DEFINITION:" not in sp


def test_the_entry_audit_keeps_only_links_the_sketch_draws():
    """The entry audit's link findings, each confirmed by both judgments:
    - a broken link (replay 8: n13 'notes made out at the shed office' is
      no consequence of the forgery) goes to the slot that must change —
      never the hypothesis — phrased with the link's direction; a link the
      sketch does not draw is dropped;
    - a borrowed fact (s437 review M1: n9 named "the corps' paid
      staff-sergeant", the fact of its cause n10) goes to the borrowing
      slot as a broken link of kind "borrowed", kept apart from a broken
      link on the same pair; one between unlinked slots is dropped;
    - G9 P25 (R-7): no definition is judged (D-09): a broken link between
      a part and its whole is dropped; G9 S1-26: a gate's broken link named
      against its link's source is the link into the outcome."""
    from nl_wrapper.schemas import PlanFlag

    def audit(sk, plan, **flags):
        def stub(kind, schema, system, user):
            assert system.startswith(ENTRY_AUDIT_SYSTEM)
            return SubtopicAudit(reasoning="", **{k: [x.model_copy() for x in v]
                                                  for k, v in flags.items()})
        _a, _o, _x, unconf, links = audit_plan(LLMClient(mock=stub), sk, "rc", plan, "entries")
        return links, unconf

    sk, plan = slots.sketch(G), _slot_plan()

    def broken():
        links, unconf = audit(sk, plan, broken_links=[
            PlanFlag(where="hypothesis", other="a1", note="a ledger leads to no motive"),
            PlanFlag(where="a2", other="b2", note="not linked at all")])
        assert [(x.where, x.other) for x in links] == [("a1", "hypothesis")] and unconf == 0
        found = _found(broken_links=links)
        line = assign_changes(found, sk, plan)["by_slot"]["a1"][0]
        assert line.startswith("a1 brings about the hypothesis in the sketch, but the entries "
                               "carry no such link: a ledger leads to no motive")
        assert "a1's entry must change so the link holds" in line
        assert count_findings(found) == 1
        assert finding_lines(found, sk, plan) == {"a1": [line]}

    def borrowed():
        links, _u = audit(sk, plan, borrowed=[
            PlanFlag(where="a1", other="a2", note="'the tide table's keeper'"),
            PlanFlag(where="a1", other="b2", note="not linked")])
        assert [(x.where, x.other, x.kind) for x in links] == [("a1", "a2", "borrowed")]
        found = _found(broken_links=links)
        assert ("borrow", "a1", "a2") in finding_keys(found)
        line = assign_changes(found, sk, plan)["by_slot"]["a1"][0]
        assert line.startswith("a1's entry takes for granted what a2's asserts")
        assert "must still read as possible were a2's to fail" in line
        assert n_links(found, True) == 1 and n_links(found, False) == 0

    def definition():
        g = {"nodes": [{"id": n, "hypothesis": n == "H"} for n in ("H", "w", "p", "q")],
             "edges": [{"source": "w", "target": "H", "lr": 2.0}],
             "conjunctions": [{"target": "w", "sources": ["p", "q"], "operator": "and"}]}
        dsk = slots.sketch(g)
        dplan = BranchPlan(branch_hints=[{"branch_id": s["label"], "slots": [
            {"node_id": n, "entry": f"e {n}", "if_false": f"not {n}"} for n in s["slots"]]}
            for s in dsk["strands"]])
        links, _u = audit(dsk, dplan, broken_links=[
            PlanFlag(where="p", other="w", note="not what the parts make"),
            PlanFlag(where="w", other="H", note="no such mechanism")])
        assert [(x.where, x.other) for x in links] == [("w", "H")]

    def gate():
        links, _u = audit(sk, plan, broken_links=[
            PlanFlag(where="u1", other="b1", note="changes nothing")])
        assert [(x.where, x.other) for x in links] == [("u1", "hypothesis")]

    def opposed():
        # D-165: two causes of one entry assuming opposite things about an
        # unstated fact; a pair with no outcome in common is dropped
        kids = sk["children"]
        a, b = next((a, b) for a in sorted(kids) for b in sorted(kids)
                    if a < b and set(kids[a]) & set(kids[b]))
        lone = next(x for x in sorted(kids) if not set(kids[x]) & set(kids[a]) and x != a)
        links, _u = audit(sk, plan, opposed=[
            PlanFlag(where=a, other=b, note="the stock sold or still shelved"),
            PlanFlag(where=a, other=lone, note="no outcome in common")])
        assert [(x.where, x.other, x.kind) for x in links] == [(a, b, "opposed")]
        found = _found(broken_links=links)
        line = assign_changes(found, sk, plan)["by_slot"][a][0]
        assert "assume opposite things about something no entry states" in line

    assert not (bad := _failing({"broken link": broken, "borrowed fact": borrowed,
                                 "opposed assumptions": opposed,
                                 "part and whole": definition, "gate": gate})), bad


def test_a_plan_answer_is_re_asked_only_for_the_slots_it_got_wrong():
    """A plan answer keeps every slot it got right and is asked once more,
    naming only the slots it got wrong:
    - G9 P27 (R-10): an entry over the length bound (4-40, D-77's slack) is
      asked again, per slot (D-10); still out of bounds after the re-ask,
      the latest entry is kept;
    - a first plan that leaves out a strand: the re-ask asks only for the
      missing slots, and the plan covers the sketch;
    - a replan that leaves out an assigned slot is asked for it again;
    - (user, 2026-10-30) a replan answer that gets one named slot wrong is
      not thrown away: the re-ask shows the plan as it now stands and asks
      ONLY for that slot — what it says about the other slots is ignored."""
    sk = slots.sketch(G)

    def asking(*answers):
        seq, users = iter(answers), []

        def stub(kind, schema, system, user):
            users.append(user)
            return next(seq)
        return LLMClient(mock=stub), users

    def length():
        long = " ".join(["word"] * 45)
        client, users = asking(_slot_plan(long), _slot_plan("the Karvel ledger was kept"))
        out = ask_plan(client, sk, "rc", "w")
        assert len(users) == 2 and "a1 (45 words)" in users[1]
        assert "at most 30 words. Return ONLY these slots: a1." in users[1]
        assert slots.entries_of(out)["a1"] == "the Karvel ledger was kept"
        client, users = asking(_slot_plan(long), _slot_plan(long))
        out = ask_plan(client, sk, "rc", "w")
        assert len(users) == 2 and slots.entries_of(out)["a1"] == long

    def missing_strand():
        full = _slot_plan()
        partial = BranchPlan(branch_hints=[h for h in full.branch_hints
                                           if h.branch_id == "a1"],
                             gate_strands=full.gate_strands)
        client, users = asking(partial, full)
        plan = ask_plan(client, sk, "rc", "w")
        assert plan_error(plan, sk) is None
        assert "Return ONLY these slots: b1, b2." in users[1]
        assert "slots without an entry or an if_false: b1, b2" in users[1]
        assert slots.entries_of(plan)["a1"] == "the Karvel ledger"

    def missing_assigned():
        client, users = asking(
            BranchPlan(branch_hints=[]),                    # the assigned slot missing
            BranchPlan(branch_hints=[{"branch_id": "a1", "slots": [
                {"node_id": "a1", "entry": "a tide gauge", "if_false": "no tide gauge"}]}]))
        plan = ask_plan(client, sk, "rc", "w", feedback="fb", previous=_slot_plan(),
                        allowed={"a1"})
        assert len(users) == 2
        assert "slots named for a rewrite without an entry or an if_false: a1" in users[1]
        assert slots.entries_of(plan)["a1"] == "a tide gauge"

    def keeps_the_right_ones():
        client, users = asking(
            BranchPlan(branch_hints=[{"branch_id": "a1", "slots": [
                {"node_id": "a1", "entry": "a harbour bell", "if_false": "no bell"}]}]),
            BranchPlan(branch_hints=[
                {"branch_id": "a1", "slots": [{"node_id": "a1", "entry": "SHOULD NOT LAND",
                                               "if_false": "x"}]},
                {"branch_id": "b1", "slots": [{"node_id": "b2", "entry": "a ferry timetable",
                                               "if_false": "no timetable"}]}]))
        plan = ask_plan(client, sk, "rc", "w", feedback="fb", previous=_slot_plan(),
                        allowed={"a1", "b2"})
        ent = slots.entries_of(plan)
        assert ent["a1"] == "a harbour bell" and ent["b2"] == "a ferry timetable"
        assert ent["b1"] == "a grain weighbridge"                 # never named: kept
        retry = users[1].split("YOUR ANSWER WAS KEPT", 1)[1]
        assert "Return ONLY these slots: b2." in retry
        assert "slots named for a rewrite without an entry or an if_false: b2" in retry
        assert "a harbour bell" in retry                          # the plan as it now stands

    assert not (bad := _failing({
        "entry length (P27)": length, "first plan missing a strand": missing_strand,
        "replan missing an assigned slot": missing_assigned,
        "replan keeps the slots it got right": keeps_the_right_ones})), bad


def test_stage1_judges_the_hypothesiss_definition_only_when_it_is_one(monkeypatch):
    """The claim phase can never rewrite the hypothesis, so a definitional
    hypothesis's parts must fit it in stage 1: the definition judge runs on
    the planned entries (again only when one changed); a misfit rewrites
    EVERY part together, never edited in place, weighs like a pair with the
    hypothesis, and is replanned PAIR_TRIES times before it is left as a
    plan note. Any other definition is not judged here."""
    from nl_wrapper import qc as qc_checks
    calls = []

    def fake(client, w, whole, texts, op="and", shared=None, linked=None, hypothesis=None,
             setting=None):
        assert hypothesis == whole      # here the whole IS the question in dispute
        calls.append((w, dict(texts)))
        return [{"check": "definition_gate", "whole": w, "confirmed": True,
                 "misfits": [{"part": "*", "kind": "not_settled", "note": "theft left open"}]}]
    monkeypatch.setattr(qc_checks, "check_definition", fake)
    g = _hyp_def_graph()
    sk = slots.sketch(g)
    ent = {"H": "the folio was stolen", "p": "it was shelved", "q": "it is gone",
           "c": "c", "e": "e", "w": "w", "r": "r", "s": "s"}
    judged = {}
    found, unconf = check_hyp_definition(None, g, sk, ent, judged)
    assert [w for w, _t in calls] == ["H"] and len(found) == 1 and unconf == 0
    assert HYP_DEF_KEY not in judged
    # a clean verdict is remembered: unchanged entries are not judged again
    monkeypatch.setattr(qc_checks, "check_definition", lambda *a, **k: [])
    assert check_hyp_definition(None, g, sk, ent, judged) == ([], 0)
    assert HYP_DEF_KEY in judged
    monkeypatch.setattr(qc_checks, "check_definition", lambda *a, **k: 1 / 0)
    assert check_hyp_definition(None, g, sk, ent, judged) == ([], 0)
    # never for a hypothesis that is no definition
    assert check_hyp_definition(None, G, slots.sketch(G), ent, {}) == ([], 0)

    f = _found(definitions=found)
    assert count_findings(f) == 1 and weight(f, sk) == 2
    asg = assign_changes(f, sk, None)
    assert set(asg["by_slot"]) == {"p", "q"} and asg["definition"] == ["p", "q"]
    assert not asg["edit"]
    assert "the parts together: the parts together leave the hypothesis open " \
           "(theft left open)" in asg["by_slot"]["p"][0]
    notes = finding_lines(f, sk)
    assert set(notes) == {"p", "q"}
    spent = {DEF_TRIED: [0, 1, 2]}
    asg = assign_changes(f, sk, None, spent)
    assert not asg["by_slot"] and DEF_TRIED in asg["exhausted"]
    back = found_load(found_dump(
        {**f, "broken_links": [], "unconfirmed": 0, "judged_slots": 0, "flagged_in": set()}))
    assert back["definitions"] == found


def _pair(a, b, node, other, carrier_in, votes=None, held=()):
    return {(a, b): {"node": node, "other": other, "held": list(held),
                     "inference": "i", "carrier": "w", "carrier_in": carrier_in,
                     **({"votes": votes} if votes is not None else {})}}


def _found(**parts):
    return {"pairs": {}, "argumentative": [], "one_object": [], "cross_refs": [],
            **parts}


def test_each_pair_goes_to_the_slot_that_must_change():
    """Who changes for a tied pair:
    - the carrier: the slot most judgments put its carrier in, even when
      the other slot sits in more pairs (Pier 9 replay 6: the cover sent
      n13 / n15 to n13 with the carrier in n15); the hub b1, kept, is named
      in a WATCH line under each slot changed for one of its pairs, and a
      pair quotes the carrier words a judgment found in the slot that
      changes;
    - the cover: with the votes split (or missing) a slot already being
      changed for a carrier takes it, else the slot in the most split
      pairs, else the slot flagged in its own call;
    - a gate and the outcome it gates: the gate, whatever the votes, its
      line saying what the gate may and may not do."""
    sk, plan = slots.sketch(G), _slot_plan()

    def carrier():
        hub = {**_pair("a1", "b1", "a1", "b1", "a1", {"a1": 2}),
               **_pair("a2", "b1", "a2", "b1", "a2", {"a2": 2, "b1": 1}),
               **_pair("b1", "u2", "u2", "b1", "u2", {"u2": 2})}
        hub[("a1", "b1")]["carriers"] = {"a1": "the Karvel ledger"}
        asg = assign_changes(_found(pairs=hub), sk, plan)
        assert asg["pairs"] == {("pair", "a1", "b1"): "a1", ("pair", "a2", "b1"): "a2",
                                ("pair", "b1", "u2"): "u2"}
        assert "'the Karvel ledger' in a1" in asg["by_slot"]["a1"][0]
        assert asg["hubs"] == {s: {"b1": 3} for s in ("a1", "a2", "u2")}
        fb, allowed, _ = plan_feedback(_found(pairs=hub), plan, sk)
        assert allowed == {"a1", "a2", "u2"}
        assert fb.count("WATCH b1: it sits in 3 of this check's tied pairs") == 3

    def cover():
        split = {**_pair("a1", "b2", "a1", "b2", "a1", {"a1": 1, "b2": 1}),
                 **_pair("a2", "b2", "a2", "b2", "a2", {})}
        asg = assign_changes(_found(pairs=split), sk, plan)
        assert set(asg["pairs"].values()) == {"b2"}
        one = _pair("a1", "b2", "a1", "b2", "a1", {"a1": 1, "b2": 1})
        asg = assign_changes(_found(pairs=one, flagged_in={"b2"}), sk, plan)
        assert asg["pairs"] == {("pair", "a1", "b2"): "b2"}
        busy = {**one, **_pair("a1", "u2", "u2", "a1", "a1", {"a1": 2})}
        asg = assign_changes(_found(pairs=busy, flagged_in={"b2"}), sk, plan)
        assert asg["pairs"][("pair", "a1", "b2")] == "a1"

    def gate():
        gsk, gplan = slots.sketch(GATE_G), _gate_plan()
        asg = assign_changes(_found(pairs=_pair("g", "t", "g", "t", "t", {"t": 2})),
                             gsk, gplan)
        assert asg["pairs"] == {("pair", "g", "t"): "g"}
        line = asg["by_slot"]["g"][0]
        assert "g GATES the link s -> t" in line and "apart from that" in line
        assert "the words carrying it are not in this entry" in line

    assert not (bad := _failing({"carrier votes": carrier, "split votes": cover,
                                 "gate and its outcome": gate})), bad


def test_ties_with_the_hypothesis_come_first_and_ties_that_matter_more_count_double():
    """Links with the hypothesis matter most, at no extra rewrite: in the
    replan their slots come first and their lines open the slot's block,
    marked; and the plan kept counts a pair with the hypothesis twice, as
    it does two entries that cannot both hold (whose line says so)."""
    excl = {("a1", "b2"): {"node": "a1", "other": "b2", "held": [], "inference": "i",
                           "carrier": "w", "carrier_in": "a1", "excludes": True}}
    assert weight(_found(pairs=excl), slots.sketch(G)) == 2, "cannot both hold"
    assert "CANNOT BOTH HOLD" in pair_line(slots.sketch(G), "a1", "b2", excl[("a1", "b2")])
    sk, plan = slots.sketch(G), _slot_plan()
    pairs = {**_pair("a1", "b2", "a1", "b2", "a1", {"a1": 2}),
             **_pair("b1", "hypothesis", "hypothesis", "b1", "b1", {"b1": 2}),
             **_pair("a1", "hypothesis", "hypothesis", "a1", "a1", {"a1": 2})}
    fb, _allowed, _g = plan_feedback(_found(pairs=pairs), plan, sk)
    body = fb.split("THE PLAN CHECK FOUND", 1)[1]
    assert "A TIE WITH THE HYPOTHESIS matters most" in body
    assert body.index("\n  a1 — ROLE") < body.index("\n  b1 — ROLE")
    a1 = body.split("\n  a1 — ROLE", 1)[1].split("\n  b1 — ROLE", 1)[0]
    lines = [ln for ln in a1.split("\n") if ln.startswith("    - ")]
    assert lines[0].startswith("    - [WITH THE HYPOTHESIS] a1 / the hypothesis:")
    assert lines[1].startswith("    - a1 / b2:")
    # b1 sorts after a1 by id, but a slot holding a pair with the hypothesis
    # comes before one that holds none
    only_b = {**_pair("a2", "b2", "a2", "b2", "a2", {"a2": 2}),
              **_pair("b1", "hypothesis", "hypothesis", "b1", "b1", {"b1": 2})}
    fb2, _a, _g = plan_feedback(_found(pairs=only_b), plan, sk)
    assert fb2.index("\n  b1 — ROLE") < fb2.index("\n  a2 — ROLE")
    # weight: two plain pairs tie with one pair with the hypothesis
    one_h = _found(pairs=_pair("a1", "hypothesis", "hypothesis", "a1", "a1"))
    two = _found(pairs={**_pair("a1", "b2", "a1", "b2", "a1"),
                        **_pair("a2", "b1", "a2", "b1", "a2")})
    assert weight(one_h, sk) == weight(two, sk) == 2
    assert hyp_pairs(one_h, sk) == 1


def test_a_pairs_attempts_are_counted_and_its_first_changes_only_the_carrier_words():
    """No alternation: a pair whose carrier the judges again put in the
    slot rewritten for it is assigned that slot again (attempt 2 of 3);
    after three changes the pair is exhausted, a plan note. A pair with the
    hypothesis always changes its other slot. Attempt 1 changes only the
    words quoted as carrying it, edited in place, when they are in this
    slot; a later attempt may change the subject."""
    sk, plan = slots.sketch(G), _slot_plan()
    one = _pair("a1", "b2", "a1", "b2", "a1", {"a1": 2})
    key = ("pair", "a1", "b2")
    asg = assign_changes(_found(pairs=one), sk, plan, {key: ["a1"]})
    assert asg["pairs"] == {key: "a1"}
    line = asg["by_slot"]["a1"][0]
    assert "attempt 2 of 3: this slot was rewritten for this pair before" in line
    assert "you may change this entry's subject" in line
    assert asg["edit"] == set()                         # a later attempt: not in place
    moved = _pair("a1", "b2", "a1", "b2", "b2", {"b2": 2})
    asg = assign_changes(_found(pairs=moved), sk, plan, {key: ["a1"]})
    assert "the other slot was rewritten" in asg["by_slot"]["b2"][0]
    asg = assign_changes(_found(pairs=one), sk, plan, {key: ["a1", "b2"]})
    assert asg["pairs"] == {key: "a1"}
    assert "attempt 3 of 3: the other slot was rewritten" in asg["by_slot"]["a1"][0]
    asg = assign_changes(_found(pairs=one), sk, plan,
                                      {key: ["a1", "b2", "a1"]})
    assert asg["pairs"] == {} and asg["exhausted"] == [key]
    hp = _pair("a2", "hypothesis", "hypothesis", "a2", "hypothesis", {"hypothesis": 2})
    hkey = ("pair", "a2", "hypothesis")
    for done, want in (([], {hkey: "a2"}), (["a2"], {hkey: "a2"}),
                       (["a2", "a2"], {hkey: "a2"}), (["a2", "a2", "a2"], {})):
        asg = assign_changes(_found(pairs=hp), sk, plan, {hkey: done})
        assert asg["pairs"] == want, done
    # the first attempt: only the carrier words, edited in place
    asg = assign_changes(_found(pairs=one), sk, plan, {})
    assert "attempt 1 of 3: change only the words quoted as carrying it" in asg["by_slot"]["a1"][0]
    assert asg["edit"] == {"a1"}
    far = _pair("a1", "b2", "a1", "b2", "b2", {"a1": 2})
    asg = assign_changes(_found(pairs=far), sk, plan, {})
    assert "the words carrying it are not in this entry" in asg["by_slot"]["a1"][0]
    assert asg["edit"] == set()
    from nl_wrapper.schemas import PlanFlag
    mixed = {**_found(pairs=one), "broken_links": [PlanFlag(where="a1", other="a2", note="n")]}
    assert assign_changes(mixed, sk, plan, {})["edit"] == set()
    fb, _al, _g = plan_feedback(_found(pairs=one), plan, sk, {}, {}, 1)
    assert "For a tie on its FIRST attempt, change only the words" in fb
    assert "the fix is a different subject" not in fb


def _three_plans(lamp_links):
    """Three replans in a row: a1 is the Karvel ledger (tied to b2), then a
    lighthouse lamp (tied by `lamp_links`), then a tide gauge (clean).
    Returns (asks, rounds, plan)."""
    asks = []

    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":    # the gate-alone judgment: clear
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        if kind in ("branches", "branches_replan"):
            asks.append(user)
            return _slot_plan(["the Karvel ledger", "a lighthouse lamp",
                               "a tide gauge"][min(len(asks) - 1, 2)])
        if kind == "plan_isolation":
            head = user.split("\n", 1)[0]
            if "under test, a1:" in head and "Karvel" in head:
                return IsolationVerdict(links=[IsolationLink(
                    other="b2", inference="one ledger", carrier="Karvel ledger",
                    carrier_in="a1")])
            if "under test, a1:" in head and "lighthouse" in head:
                return IsolationVerdict(links=lamp_links)
            return IsolationVerdict(links=[])
        return SubtopicAudit(reasoning="")

    plan, _f, rounds = select_branch_subtopics(
        LLMClient(mock=_replan_edits(stub)), G, "rc", "w", max_rounds=2)
    return asks, rounds, plan


def test_a_later_replan_sees_earlier_entries_and_starts_from_the_incumbent():
    """Rewritten again: check 0 flags a1 / b2 and a1 is rewritten; check 1
    flags a NEW pair a1 / b1 and a1 is rewritten again: its block shows the
    entry a1 had then, once, with why it was replaced — no requirement
    boilerplate and no fixed / still-open label (history is kept per pair,
    so "still open" had meant "the same pair is flagged again, with another
    entry"). A record about the slot's CURRENT entry is stale and left out.

    The incumbent: when check 1 is worse than check 0, it is rejected, its
    lesson goes into the history, and replan 2 is written from check 0's
    plan, not check 1's; the plan kept is the incumbent."""
    asks, _rounds, _plan = _three_plans([IsolationLink(
        other="b1", inference="one lamp", carrier="lighthouse lamp", carrier_in="a1")])
    second = asks[2].split("THE PLAN CHECK FOUND", 1)[1]
    assert "  a1 — ROLE:" in second and "a1 / b1:" in second
    assert "ITS EARLIER ENTRIES, replaced — do not bring one back" in second
    assert "      - 'the Karvel ledger' — read as tied to b2: one ledger" in second
    assert "fixed" not in second and "still open" not in second
    # a record about the entry the slot still has is not history
    sk, plan = slots.sketch(G), _slot_plan("a lighthouse lamp")
    found = _found(pairs=_pair("a1", "b1", "a1", "b1", "a1", {"a1": 2}))
    stale = {"a1": [{"round": 0, "key": ("pair", "a1", "b2"), "line": "x",
                     "why": "read as linked to b2: one lamp",
                     "entry": "a lighthouse lamp"}]}
    fb, _a, _g = plan_feedback(found, plan, sk, {}, stale, 1)
    assert "ITS EARLIER ENTRIES" not in fb
    # a worse check 1: replan 2 starts from check 0's plan
    asks, rounds, plan = _three_plans([
        IsolationLink(other="b1", inference="one lamp", carrier="lamp", carrier_in="a1"),
        IsolationLink(other="b2", inference="one lamp again", carrier="lamp",
                      carrier_in="a1")])
    assert [r["incumbent"] for r in rounds] == [0, 0, 2]
    third = asks[2]
    assert "a1: the Karvel ledger" in third.split("THE PLAN CHECK FOUND", 1)[0]
    assert "tried in a replan that was rejected: 'a lighthouse lamp'" in third
    assert slots.entries_of(plan)["a1"] == "a tide gauge" and rounds[2]["kept"]


def test_a_slots_links_line_names_what_is_rewritten_and_marks_what_is_clean():
    """The links line quotes the entries a slot is linked to as they stand —
    but one this same replan rewrites is about to change, so it is named,
    not quoted (a stale entry would be shown as fixed). A slot that holds
    the rewritten one as a cause and passes its check now is marked; one
    flagged in its own call, or rewritten too, is not."""
    sk, plan = slots.sketch(G), _slot_plan()
    line = links_line(sk, plan, "a2", {"a2"}, {"a1", "hypothesis"})
    assert "brings about a1 ('the Karvel ledger'; passes its check now" in line
    assert "passes its check" not in links_line(sk, plan, "a2", {"a2"}, {"hypothesis"})
    assert "passes its check" not in links_line(sk, plan, "a2", {"a2", "a1"}, {"a1"})
    both = {**_pair("a1", "b2", "a1", "b2", "a1", {"a1": 2}),
            **_pair("a2", "b1", "a2", "b1", "a2", {"a2": 2})}
    fb, allowed, _g = plan_feedback(_found(pairs=both), plan, sk)
    assert allowed == {"a1", "a2"}
    assert "its links: brought about by a2 (also being rewritten); brings about " \
           "the hypothesis" in fb
    assert "its links: brings about a1 (also being rewritten)" in fb
    assert "a harbour tide table')" not in fb.split("THE PLAN CHECK FOUND", 1)[1]


def test_a_slot_edited_in_place_takes_only_its_edits():
    """A slot marked EDIT IN PLACE changes only by passage edits: the quoted
    passage replaced, every other word kept (another entry the replan
    returns for it is ignored); an edit whose passage is not in the entry
    is asked for again; still failing, the slot falls back to a whole entry
    the replan gave, else stays as it was."""
    from nl_wrapper.schemas import BranchReplan, EntryEdit
    sk, prev = slots.sketch(G), _slot_plan()     # a1: "the Karvel ledger"
    good = EntryEdit(node_id="a1", old="Karvel ledger", new="Hessle tide book")
    bad = EntryEdit(node_id="a1", old="not in the entry", new="x")
    whole = [{"branch_id": "a1", "slots": [{"node_id": "a1", "entry": "a tide gauge",
                                             "if_false": "no gauge"}]}]

    def ask(*answers):
        seq, users = iter(answers), []

        def stub(kind, schema, system, user):
            users.append(user)
            return next(seq)
        plan = ask_plan(LLMClient(mock=stub), sk, "rc", "w",
                                      feedback="fb", previous=prev, allowed={"a1"},
                                      edit={"a1"})
        return slots.entries_of(plan)["a1"], users
    a1, users = ask(BranchReplan(branch_hints=whole, edits=[good]))
    assert a1 == "the Hessle tide book" and len(users) == 1
    assert "Return `edits` for every slot marked EDIT IN PLACE" in users[0]
    a1, users = ask(BranchReplan(branch_hints=[], edits=[bad]),
                    BranchReplan(branch_hints=[], edits=[good]))
    assert a1 == "the Hessle tide book" and "without an edit that applies: a1" in users[1]
    a1, _u = ask(BranchReplan(branch_hints=[], edits=[bad]),
                 BranchReplan(branch_hints=whole, edits=[bad]))
    assert a1 == "a tide gauge"                         # falls back to the whole entry
    a1, _u = ask(BranchReplan(branch_hints=[], edits=[]), BranchReplan(branch_hints=[]))
    assert a1 == "the Karvel ledger"                    # stays as it was



def test_slot_check_quotes_held_entries_with_both_sides():
    """The plan check reads every entry with what holds when it fails, and
    its message quotes each held entry and asks about it holding OR
    failing (the claim gate keeps its ids-only message)."""
    plan = _slot_plan()
    ent = slots.check_texts(plan, "rc", "hypothesis")
    assert ent["a1"] == "the Karvel ledger [if it fails: not a1]"
    assert ent["hypothesis"] == "rc"
    user = qc.isolation_user("a1", ent["a1"], ["a2"], ["hypothesis"], ["b1", "b2"],
                             noun="entry", held_texts=ent)
    assert "Held — for each you know whether it holds or fails" in user
    assert "  - a2: “a harbour tide table [if it fails: not a2]”" in user
    assert "The entries to check: b1, b2" in user and "entrys" not in user
    assert "Held — you know whether each holds, either way: a2" in qc.isolation_user(
        "a1", "A", ["a2"], [], ["b1"])
    # the narrowed link type: likeness alone is no link; and two causes of
    # one unknown outcome are no link either (no explaining away)


def test_the_plan_check_example_tool_reads_the_prompts_example():
    """tools/check_plan_example.py lays the prompt's worked example on its
    graph: every slot of the graph has the prompt's entry and if_false, and
    an offline (mock) check of it raises nothing."""
    import check_plan_example as tool
    _g, sk, hyp, plan = tool.example_plan()
    assert hyp.startswith("The Corran club's racing four was sabotaged")
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    assert set(ent) == {"m", "r", "k", "x", "c", "z", "g"}
    assert ent["k"].startswith("The town council's night watch")
    assert all(alt[n] for n in ent)
    assert all(not h.domain for h in plan.branch_hints)       # no territories
    assert tool.main(["--mock", "--runs", "1"]) == 0
    # a prompt whose example lacks a slot of the graph is refused
    with pytest.raises(ValueError, match="slots"):
        tool.example_plan(BRANCH_SYSTEM.replace(' z (bears', ' (bears'))


# ── replans that converge (2026-10-29) ─────────────────────────────────────
# s145 replays r8–r11: each replan built on the PREVIOUS plan even when that
# plan was worse, rewrote whole entries ("a different subject"), and ~40% of
# its new pairs came from rewriting a cause a clean slot rested on. Now each
# replan starts from the incumbent (the best plan checked so far), a pair's
# first attempt changes only its carrier words, and clean slots below a
# rewritten cause are marked.

def test_a_rejected_plan_teaches_only_what_still_exists_in_the_incumbent():
    """A new pair between a rewritten slot and an unchanged one is a lesson
    for the rewritten slot; a new pair between two unchanged slots under a
    rewritten cause is a lesson for that cause; a pair between two
    rewritten slots, or one the incumbent already had, teaches nothing."""
    sk = slots.sketch(G)
    inc = _slot_plan()
    rej = BranchPlan(branch_hints=[
        {"branch_id": "a1", "slots": [{"node_id": "a1", "entry": "the Karvel ledger"},
                                      {"node_id": "a2", "entry": "a new tide clock"}]},
        {"branch_id": "b1", "slots": [{"node_id": "b1", "entry": "a new weighbridge"},
                                      {"node_id": "b2", "entry": "a new mill"}]}],
        gate_strands=inc.gate_strands)
    inc_found = _found(pairs=_pair("a1", "u1", "a1", "u1", "a1"))
    found = _found(pairs={**_pair("a2", "u2", "a2", "u2", "a2"),      # rewritten / unchanged
                          **_pair("b1", "b2", "b1", "b2", "b1"),      # both rewritten
                          **_pair("a1", "u2", "a1", "u2", "a1"),      # both unchanged, a2 above a1
                          **_pair("a1", "u1", "a1", "u1", "a1")})     # the incumbent's own
    les = rejected_lessons(found, rej, inc_found, inc, sk, 2)
    assert set(les) == {"a2"}
    whys = [r["why"] for r in les["a2"]]
    assert "read as tied to u2: i" in whys
    assert "with it, a1 became tied to u2: i" in whys
    assert all(r["rejected"] and r["entry"] == "a new tide clock" and r["round"] == 2
               for r in les["a2"])
    # shown under the slot, marked, beside its other earlier entries
    asg_found = _found(pairs=_pair("a2", "u1", "a2", "u1", "a2", {"a2": 2}))
    fb, _al, _g = plan_feedback(asg_found, inc, sk, {}, les, 3)
    assert "- tried in a replan that was rejected: 'a new tide clock' — " in fb


# ── a gate against the outcome of the link it gates (docs/gate-outcome-plan-
# check.md): the plan check asks it, the replan changes the gate ───────────────

GATE_G = {"nodes": [{"id": n, "hypothesis": n == "H"} for n in ("H", "t", "s", "g", "x")],
          "edges": [{"source": "t", "target": "H", "lr": 2.0},
                    {"source": "s", "target": "t", "lr": 3.0, "gate_id": "g"},
                    {"source": "x", "target": "H", "lr": 2.0}]}


def _gate_plan(t="relay renewals booked to headquarters gangs"):
    def slot(n, entry):
        return {"node_id": n, "entry": entry, "if_false": f"not {n}"}
    return BranchPlan(
        branch_hints=[{"branch_id": "t", "domain": "dT",
                       "slots": [slot("t", t), slot("s", "a frozen district account")]},
                      {"branch_id": "x", "domain": "dX", "slots": [slot("x", "a tide table")]}],
        gate_strands=[{"edge": "s->t", "gate_domain": "dG",
                       "slots": [slot("g", "linemen posted by headquarters")]}])


def test_the_plan_check_asks_a_gate_about_the_outcome_it_gates():
    """The plan check judges each gate against the outcome of the link it
    gates in a call of its own (`qc.check_gate_alone`); a confirmed tie is a
    pair finding on the gate, quoting the gate's words. The isolation calls
    are unchanged (the outcome stays among the gate's unknowns)."""
    assert "t" in qc.isolation_contexts(GATE_G)["g"][1]
    calls = {}

    def stub(kind, schema, system, user):
        calls.setdefault(kind, []).append(user)
        if kind == "plan_gate_alone":
            return GateAloneJudgment(acts_alone=True, words="posted by headquarters",
                                     reason="both turn on headquarters control")
        return IsolationVerdict(reasoning="r", links=[])

    ent = slots.check_texts(_gate_plan(), "the hypothesis", "H")
    fails, ran = qc.run_plan_isolation(LLMClient(mock=stub), GATE_G, ent, 2)
    assert "g" in ran
    (row,) = [f for f in fails["g"] if f["check"] == "gate_alone"]
    assert row["confirmed"] and row["links"][0]["other"] == "t"
    assert row["links"][0]["carrier"] == "posted by headquarters"
    assert row["links"][0]["carrier_in"] == "g"
    asked = calls["plan_gate_alone"][0]
    assert "G (the gate): “linemen posted by headquarters [if it fails: not g]”" in asked
    assert "While G holds, the link is" in asked and len(calls["plan_gate_alone"]) == 2
    assert not any("While G holds" in u for u in calls["plan_isolation"])
    # G9 P2: the gate's own isolation request says it may share its link's
    # names with the link's source, which it is checked against
    (g_req,) = [u for u in calls["plan_isolation"] if "under test, g:" in u]
    assert "g is a gate on the link s -> t" in g_req and "with s is no tie" in g_req
    assert "A gate that makes s likelier or less likely still is one" in g_req
    # a gate the judge clears raises nothing
    clear = LLMClient(mock=lambda kind, schema, system, user: (
        GateAloneJudgment(acts_alone=False, words="", reason="only through s")
        if kind == "plan_gate_alone" else IsolationVerdict(reasoning="r", links=[])))
    fails, _ = qc.run_plan_isolation(clear, GATE_G, ent, 2, only={"g"})
    assert fails.get("g") == []


def test_a_gate_on_two_links_into_one_outcome_is_judged_against_each():
    """pf lets one gate modulate two links into one outcome; the plan check
    judges the gate once per LINK (cleanup E12, ruling Q28), not once per
    outcome."""
    graph = {"nodes": [{"id": n, "hypothesis": n == "H"} for n in ("H", "t", "s", "u", "g")],
             "edges": [{"source": "t", "target": "H", "lr": 2.0},
                       {"source": "s", "target": "t", "lr": 3.0, "gate_id": "g"},
                       {"source": "u", "target": "t", "lr": 3.0, "gate_id": "g"}]}
    asked = []

    def stub(kind, schema, system, user):
        if kind == "plan_gate_alone":
            asked.append(user)
            return GateAloneJudgment(acts_alone=False, words="", reason="r")
        return IsolationVerdict(reasoning="r", links=[])

    def slot(n, entry):
        return {"node_id": n, "entry": entry, "if_false": f"not {n}"}
    plan = BranchPlan(
        branch_hints=[{"branch_id": "t", "domain": "dT",
                       "slots": [slot("t", "relay renewals booked"),
                                 slot("s", "a frozen district account"),
                                 slot("u", "a tide table")]}],
        gate_strands=[{"edge": "s->t", "gate_domain": "dG",
                       "slots": [slot("g", "linemen posted by headquarters")]}])
    ent = slots.check_texts(plan, "the hypothesis", "H")
    fails, ran = qc.run_plan_isolation(LLMClient(mock=stub), graph, ent, 2, only={"g"})
    assert ran == ["g"] and fails["g"] == []
    # a clearing first vote settles a link (`majority`): one call per link
    assert len(asked) == 2
    assert sum("a frozen district account" in u for u in asked) == 1
    assert sum("a tide table" in u for u in asked) == 1


def test_a_replanned_gated_outcome_re_judges_its_gate():
    """A gate's plan-check fingerprint holds its gated outcomes' entries: a
    replan of the outcome re-judges the gate; other slots keep theirs."""
    sk = slots.sketch(GATE_G)
    judged_nodes = []
    base = oracle_mock(GATE_G)

    def stub(kind, schema, system, user):
        if kind == "plan_isolation":
            judged_nodes.append(re.search(r"The entry under test, (\S+):", user).group(1))
            return IsolationVerdict(reasoning="r", links=[])
        return base(kind=kind, schema=schema, system=system, user=user)

    client, judged = LLMClient(mock=stub), {}
    check_plan(client, GATE_G, sk, "the hypothesis", _gate_plan(), judged)
    assert set(judged_nodes) >= {"g", "x"} and len(judged["g"]) == 3
    judged_nodes.clear()
    check_plan(client, GATE_G, sk, "the hypothesis",
                            _gate_plan(t="relay renewals done by district gangs"), judged)
    assert "g" in judged_nodes and "x" not in judged_nodes


def test_a_gates_plan_check_fingerprint_survives_a_resume(tmp_path):
    st = PlanState(str(tmp_path / "s.json"), "k", resume=False)
    judged = {"g": ("e", ("a",), ("t entry",)), "x": ("e2", ())}
    st.keep(judged=judged)
    st.save()
    again = PlanState(str(tmp_path / "s.json"), "k", resume=True)
    assert again.judged() == judged


def test_a_gate_strand_is_its_tagged_component_side_effects_included():
    """pf tags each gate's component "<cluster>.<i>" (closed by
    construction): the gate's strand is every claim with its tag — here n6,
    an effect of the gate's cause n5 but not of the gate, which the
    untagged walk misses — and a nested gate (tag "0.0.0") is its own
    strand."""
    def node(i, tag, hyp=False):
        return {"id": i, "cluster": tag, "credence": 0.5, **({"hypothesis": True} if hyp else {})}
    g = {"nodes": [node("H", "", True), node("a", "0"), node("b", "0"), node("g", "0.0"),
                   node("c", "0.0"), node("d", "0.0"), node("u", "0.0.0")],
         "edges": [{"source": "a", "target": "H", "lr": 2.0},
                   {"source": "b", "target": "a", "lr": 2.0, "gate_id": "g"},
                   {"source": "c", "target": "g", "lr": 2.0},
                   {"source": "c", "target": "d", "lr": 2.0, "gate_id": "u"}]}
    assert S.gate_cluster(g, "g") == {"g", "c", "d"}
    assert S.gate_cluster(g, "u") == {"u"}
    sk = slots.sketch(g)
    rows = {r["label"]: r["slots"] for r in sk["gates"]}
    assert rows == {"b->a/gate": ["c", "d", "g"], "c->d/gate": ["u"]}
    covered = [n for s in sk["strands"] + sk["gates"] for n in s["slots"]]
    assert sorted(covered) == ["a", "b", "c", "d", "g", "u"]
    order = check_order(g)
    assert order.index("b") < order.index("g") and order.index("c") < order.index("u")


def test_part_roles_name_the_links_between_parts_and_nested_gates_get_both_rules():
    """D-135: a part the case links to another part of its definition
    (directly, or through other claims) is told the link is the case's own,
    never forbidden to be that part's reason or consequence (benchmark-1
    v2.2 mediation-1080). D-136: a gate nested in another gate's strand gets
    that strand's rule as well as the gate rule (v2.1 anchor-recent-1008)."""
    from nl_wrapper import causal_graph as cg
    from nl_wrapper.stage1 import slots

    def roles(name):
        path = Path(__file__).resolve().parent.parent / "examples" / name
        sk = slots.sketch(cg.skeleton(cg.load(path.read_text())))
        return lambda n: slots.slot_line(sk, n).split("ROLE:", 1)[1]
    defs = roles("connected-definitions-20.causal-graph.json")
    wrong = {}
    want = {"n4": ["its link with n11 is the case's own (n11 acts on n4)",
                   "beyond the links the case draws to and from it"],
            "n5": ["its link with n17 is the case's own (n5 acts on n17 through n3)",
                   "never n1's reason or consequence"],
            "n1": ["never n5 or n17's reason or consequence"]}
    for n, bits in want.items():
        missing = [b for b in bits if b not in defs(n)]
        if missing:
            wrong[n] = missing
    if "never n11" in defs("n4") or "n17's reason or consequence;" in defs("n5"):
        wrong["forbidden link"] = defs("n4")
    gates = roles("nested-gates-deep-20.causal-graph.json")
    for n, outer in (("n12", "n6"), ("n15", "n12")):
        if f"it sits inside the gate strand of {outer}" not in gates(n):
            wrong[n] = gates(n)[:200]
    if "it sits inside" in gates("n6"):
        wrong["n6"] = "an outermost gate sits inside no strand"
    assert not wrong, wrong
