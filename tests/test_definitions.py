"""Definitional structures, claims and stage-1 plans (phase A of the r3
review plan, 2026-10-15): AND / OR wholes are DIFFERENT facts whose parts
are necessary (AND) or sufficient (OR) conditions; graphs whose
definitions cannot be written are filtered at generation and warned at
decoration; the constituent gate judges the claims against the rule; part
texts use condition language; claims presuppose no other claim's objects
and report no opinions; stage-1 plans name subject matter, never
arguments."""
import sys
from pathlib import Path

import pytest

from nl_wrapper import annotate, pf_core, qc, reasons, topic_select
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import _route_definition
from nl_wrapper.schemas import (
    ArgumentativeEntry,
    BranchPlan,
    ConstituentMisfit,
    DefinitionVerdict,
    PartOverlap,
    SubtopicAudit,
)

ROOT = Path(__file__).resolve().parent.parent
SEED142 = ROOT / "runs" / "gen20-s142" / "gen-142.causal-graph.json"


# ── the definition filter ──────────────────────────────────────────────────

def _graph(conj, edges=()):
    ids = {"H", "a", "b", "c", "w"}
    return {"nodes": [{"id": i, "hypothesis": i == "H"} for i in sorted(ids)],
            "edges": [{"source": s, "target": t} for s, t in edges],
            "conjunctions": [conj]}


def test_definition_problems():
    clean = _graph({"target": "w", "sources": ["a", "b"], "operator": "and"},
                   edges=[("a", "H"), ("w", "H")])
    assert pf_core.definition_problems(clean) == []
    hyp = _graph({"target": "w", "sources": ["H", "a"], "operator": "or"})
    assert [p["kind"] for p in pf_core.definition_problems(hyp)] == ["hypothesis_part"]
    linked = _graph({"target": "w", "sources": ["a", "b", "c"], "operator": "or"},
                    edges=[("a", "c"), ("c", "b")])
    probs = pf_core.definition_problems(linked)
    assert {tuple(p["parts"]) for p in probs} == {("a", "c"), ("c", "b"), ("a", "b")}
    no_op = _graph({"target": "w", "sources": ["H", "a"]})          # a noisy join
    assert pf_core.definition_problems(no_op) == []


def _pf():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")


def test_generator_skips_unwritable_definitions(tmp_path):
    _pf()
    sys.path.insert(0, str(ROOT / "tools"))
    import generate_cg
    spec = generate_cg.make_spec("medium", {
        "structures": [{"n": 1, "m": 1, "size": 7}, {"n": 2, "m": 0, "size": 5},
                       {"n": 0, "m": 2, "size": 7}],
        "definitional_leak_range": [0.0, 0.0], "gate_prob": 0.4,
        "gate_size_range": [1, 3]})
    logs = []
    assert generate_cg.generate_documents([142], spec, tmp_path / "f",
                                          log=logs.append) == []
    assert "definitions:" in logs[0] and "n18" in logs[0]
    (path,) = generate_cg.generate_documents([142], spec, tmp_path / "k",
                                             log=logs.append,
                                             filter_definitions=False)
    assert generate_cg.definition_filter(path.read_text())


def test_decoration_warns_and_records_unwritable_definitions():
    _pf()
    if not SEED142.is_file():
        pytest.skip("the seed-142 input is a local run file")
    from nl_wrapper import pipeline
    doc = SEED142.read_text()
    logs = []
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, qc=False,
                       log=lambda *a, **k: logs.append(" ".join(map(str, a))))
    warns = res["qc"]["input_warnings"]
    assert any("hypothesis n0 is a part of the definitional claim n18" in w
               for w in warns)
    assert any(line.startswith("WARNING (input)") for line in logs)


# ── annotation: per-operator definitional lines ────────────────────────────

def test_effect_side_or_whole_is_told_its_own_rule():
    """Regression (r3): an effect-side OR whole was told 'ALL of them'."""
    _pf()
    if not SEED142.is_file():
        pytest.skip("the seed-142 input is a local run file")
    from nl_wrapper import pipeline
    doc = SEED142.read_text()
    base = pipeline.oracle_mock(doc)
    lines = []

    def stub(kind, schema, system, user):
        if kind.startswith("annotate"):
            lines.extend(ln.strip() for ln in user.splitlines()
                         if "definitional claim" in ln.lower()
                         or "JOINT effect" in ln)
        return base(kind=kind, schema=schema, system=system, user=user)

    pipeline.run(LLMClient(mock=stub), doc, qc=False, log=lambda *a, **k: None)
    whole18 = next(ln for ln in lines
                   if ln.startswith("- it is a DEFINITIONAL claim over n0 (written above), n13"))
    assert "AT LEAST ONE" in whole18 and "SUFFICIENT" in whole18
    assert not any("JOINT effect" in ln for ln in lines)
    assert not any("MEANS" in ln for ln in lines)
    parts = [ln for ln in lines if "CONSTITUENT of the definitional claim" in ln]
    assert any("NECESSARY condition" in ln for ln in parts)      # n2 = AND
    assert any("SUFFICIENT condition" in ln for ln in parts)     # n18 = OR


def test_part_roles_are_conditions():
    assert "NECESSARY condition" in annotate._part_role("and")
    assert "SUFFICIENT condition" in annotate._part_role("or")


# ── the constituent writer and gate, per operator ──────────────────────────

def test_writer_and_gate_prompts_carry_only_their_operator():
    for op, own, other in (("and", "NECESSARY", "SUFFICIENT"),
                           ("or", "SUFFICIENT", "NECESSARY")):
        w = reasons.constituent_system(op)
        assert own in w and other not in w and "CONDITION LANGUAGE" in w
        g = qc.definition_gate_system(op)
        assert own in g and other not in g
        assert ("not_necessary" in g) == (op == "and")
        assert ("not_sufficient" in g) == (op == "or")
        c = qc.constituent_gate_system(op)       # the texts' gate: leaks only
        assert "ATOMIC" in c and "not_necessary" not in c and "OVERLAPS" not in c
    assert "LEAK" in reasons.constituent_system("and", 0.01)
    assert "LEAK" not in reasons.constituent_system("and", 0.0)


PARTS = {"b": "The waiver was signed", "c": "The levee held"}


def _verdicts(*calls, seen=None):
    """Each call: (misfits, overlaps)."""
    seq = iter(calls)

    def stub(kind, schema, system, user):
        assert kind == "qc_definition"
        if seen is not None:
            seen.append(user)
        m, o = next(seq)
        return DefinitionVerdict(misfits=m, overlaps=o)
    return stub


def test_confirmed_misfit_blocks_and_unconfirmed_is_advisory():
    m = ConstituentMisfit(part="b", kind="not_necessary", note="loose")
    (f,) = qc.check_definition(LLMClient(mock=_verdicts(([m], []), ([m], []))), "w",
                               "The claim", PARTS, op="and")
    assert f["kind"] == "definition_misfit" and f["confirmed"]
    assert not f.get("advisory") and f["misfits"][0]["part"] == "b"
    (f,) = qc.check_definition(LLMClient(mock=_verdicts(([m], []), ([], []),
                                                        ([], []))), "w",
                               "The claim", PARTS, op="and")
    assert f.get("advisory") is True
    bad = ConstituentMisfit(part="zz", kind="not_necessary")
    odd = ConstituentMisfit(part="b", kind="vague")
    assert qc.check_definition(LLMClient(mock=_verdicts(([bad, odd], []))), "w",
                               "The claim", PARTS) == []


def test_overlapping_parts_are_confirmed_and_need_a_named_carrier():
    o = PartOverlap(a="c", b="b", carrier="one cargo shortfall", note="two readouts")
    (f,) = qc.check_definition(LLMClient(mock=_verdicts(([], [o]), ([], [o]))), "w",
                               "The claim", PARTS)
    assert f["kind"] == "part_overlap" and f["confirmed"]
    assert f["overlaps"][0]["parts"] == ["b", "c"]
    assert f["overlaps"][0]["carrier"] == "one cargo shortfall"
    blank = PartOverlap(a="b", b="c", carrier=" ")
    assert qc.check_definition(LLMClient(mock=_verdicts(([], [blank]))), "w",
                               "The claim", PARTS) == []


def test_designed_overlap_is_named_to_the_judge():
    """Two parts that stem from one upstream claim may share it: the judge
    is told so, and flags only a carrier beyond it."""
    graph = {"nodes": [{"id": i} for i in ("u", "b", "c", "w")],
             "edges": [{"source": "u", "target": "b"}, {"source": "u", "target": "c"}],
             "conjunctions": [{"target": "w", "sources": ["b", "c"], "operator": "and"}]}
    shared, linked = qc.part_geometry(graph, ["b", "c"])
    assert shared == {("b", "c"): ["u"]} and linked == []
    seen = []
    gl = {"u": "A storm struck the coast", **PARTS, "w": "The claim"}
    qc.run_definition_gate(LLMClient(mock=_verdicts(([], []), seen=seen)), graph, gl,
                           workers=1, prime=False)
    assert 'Parts b and c both stem from u ("A storm struck the coast")' in seen[0]
    flat = " ".join(qc.definition_gate_system("and").split())
    assert "flag such a pair only for a carrier other than that claim" in flat
    # parts with no shared ancestor get no allowance
    bare = {**graph, "edges": []}
    assert qc.part_geometry(bare, ["b", "c"]) == ({}, [])


class _D:
    owner = {"b": "c1", "c": "c1", "w": "c1"}
    glossary = {"b": "The waiver was signed", "c": "The levee held", "w": "The claim stood"}

    @staticmethod
    def nrole(s, t):
        return (s, t, "the whole it is a part of")

    @staticmethod
    def repair_pick(nodes):
        return sorted(nodes)[-1]

    @staticmethod
    def terr(nid):
        return ""


def test_misfit_routes_to_a_claim_rewrite_per_part():
    f = {"kind": "definition_misfit", "whole": "w", "operator": "or",
         "misfits": [{"part": "b", "kind": "not_sufficient", "note": "loose",
                      "claim": "The waiver was signed"}]}
    ((key, kind, line),) = _route_definition(_D, f)
    assert key == ("prop", "b") and kind == "definition:b:not_sufficient"
    assert "sufficient condition" in line and "two different facts" in line


def test_overlap_rewrites_the_later_part_keeping_the_designed_share():
    f = {"kind": "part_overlap", "whole": "w", "operator": "and",
         "overlaps": [{"parts": ["b", "c"], "carrier": "one shortfall", "note": "n",
                       "shared_upstream": ["u"]}]}
    ((key, kind, line),) = _route_definition(_D, f)
    assert key == ("prop", "c") and kind == "overlap:b"
    assert "change only that shared thing" in line and "through u is by design" in line


def test_identity_wording_is_screened():
    """r3's part texts: 'means, in part', 'belongs to that account',
    'answers to', 'without alone amounting to it'."""
    texts = {("n0", "n2"): "That the burner was found dry means, in part, that he feigned it.",
             ("n1", "n2"): ("The vacant berth belongs to that account, without "
                            "alone amounting to it."),
             ("n15", "n18"): "That alone answers to the coat lying folded.",
             ("n13", "n18"): "A find from the wrack on its own guarantees the folded coat."}
    hits = {(f["part"], f["kind"]): f["phrase"] for f in qc.constituent_leaks(texts, {})}
    assert hits[("n0", "constituent_identity")] == "means"
    assert hits[("n1", "constituent_identity")] == "belongs to, amounting to"
    assert hits[("n15", "constituent_identity")] == "answers to"
    assert not any(p == "n13" for p, _ in hits)
    # a phrase from the claims themselves is the claim's own wording
    assert qc.constituent_identity_phrases(
        "It stands for the parish.", ["The levy stands for the parish"]) == []


# ── claims: presupposition and opinion ─────────────────────────────────────

def test_annotation_rules_forbid_presupposition_and_opinion_claims():
    rules = annotate.SYSTEM_RULES
    assert "Never PRESUPPOSE an object or event that another claim introduces" in rules
    assert "ANY combination of the case's claims" in rules
    assert "BELIEVE, SAY, AGREE, SUSPECT" in rules


# ── stage 1: literal strands ───────────────────────────────────────────────

EDGES = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3}]
G = {"nodes": [{"id": n, "hypothesis": n == "hypothesis"}
               for n in ("hypothesis", "a1", "b1")], "edges": EDGES}


def _plan():
    return BranchPlan(branch_hints=[
        {"branch_id": "a1", "domain": "dA", "subtopics": ["sA1"]},
        {"branch_id": "b1", "domain": "dB", "subtopics": ["sB1"]}])


def test_argumentative_entries_trigger_one_literal_repair():
    calls = {"branches": [], "audits": 0}

    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            calls["audits"] += 1
            # the first plan's audit flags it twice (confirmed); the
            # repaired plan's audit is clean
            argued = ([ArgumentativeEntry(strand="b1", entry="the log made up in advance",
                                          note="a conclusion")]
                      if calls["audits"] <= 2 else [])
            return SubtopicAudit(reasoning="", overlaps=[], argumentative=argued)
        calls["branches"].append((system, user))
        return _plan()

    plan, overlaps, argued, _rounds = topic_select.select_branch_subtopics(
        LLMClient(mock=stub), G, "rc", "w", "t")
    assert overlaps == [] and argued == [] and calls["audits"] == 3
    system, fb = calls["branches"][1]
    assert "LITERAL, NEVER ARGUMENTATIVE" in system
    assert "LITERAL-ENTRY AUDIT" in fb and "'the log made up in advance'" in fb
    assert "INDEPENDENCE AUDIT" not in fb


def test_argumentative_residuals_reach_the_topic_and_unknown_strands_drop():
    def stub(kind, schema, system, user):
        if kind == "subtopic_audit":
            return SubtopicAudit(reasoning="", overlaps=[], argumentative=[
                ArgumentativeEntry(strand="a1", entry="someone was framed"),
                ArgumentativeEntry(strand="zz", entry="x")])
        if kind == "topic":
            raise AssertionError("bank topic expected")
        return _plan()

    topic = topic_select.select_topic(
        LLMClient(mock=stub), G,
        seed_topic={"hypothesis": "rc", "world": "w", "tone": "t"})
    assert [a.strand for a in topic.subtopic_argumentative] == ["a1"]
    assert "subject matter" in topic_select.STRAND_AUDIT_SYSTEM
