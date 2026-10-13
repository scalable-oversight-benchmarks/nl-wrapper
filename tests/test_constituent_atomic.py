"""Constituent text is ATOMIC (a part's text speaks of its own part and the
whole only — never of the other parts), definitions are AND / OR only, and
the gate template names the gate by its claim, never its id.

Covers: the deterministic leak screen, the AND / OR templates, the one-call-
per-whole generator, the judged constituent gate and its routes (main pass
and healing) to constituent regeneration, the refusal of a counted
definition at decoration, and the gate template's proposition / back-
reference."""
import re
from pathlib import Path

import pytest

from nl_wrapper import describe as D
from nl_wrapper import pipeline, qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import (
    ChunkConstituentTexts,
    ConstituentLeak,
    ConstituentLeakVerdict,
    ConstituentText,
)

NOLOG = {"log": lambda *_: None}
TWELVE = Path("/Users/chatrik/Claude/probability-flow/examples/twelve-angry-men.json")

# every leak word the user named, plus the review case from a decorated pack
LEAKY = {
    "The claim also requires, as its other condition, that the circumstellar "
    "solids occupy one plane.": {"also", "its other"},
    "Another requirement is that the levee holds.": {"another"},
    "The other condition is a signed waiver.": {"the other"},
    "With the remaining parts, the waiver settles the claim.": {"remaining"},
    "Both the waiver and the levee must hold.": {"both"},
    "Either the waiver or a court order would do.": {"either"},
    "Together with the levee, the waiver makes the claim true.": {"together with"},
    "The waiver is one of the conditions the claim requires.": {"one of the"},
    "As the first condition, the waiver must be signed.": {"first condition"},
    "The waiver is the second requirement of the claim.": {"second requirement"},
}
CLEAN = [
    "The claim cannot hold without the signed waiver, and the waiver does "
    "not by itself make it true.",
    "A signed waiver is enough for the claim, which can hold without it.",
    "Without the signed waiver the claim fails; the waiver alone does not "
    "settle it.",
]
# the leak words a template must never contain (whole-word, case-insensitive)
LEAK_WORDS = ("also", "another", "the other", "other", "remaining", "both",
              "either", "together with", "one of the", "first", "second",
              "alongside", "rest")


# ── the deterministic screen ───────────────────────────────────────────────

@pytest.mark.parametrize("text", LEAKY)
def test_leak_words_are_flagged(text):
    gl = {"p": "The signed waiver is on file", "w": "The claim is settled"}
    (fail,) = qc.constituent_leaks({("p", "w"): text}, gl)
    assert fail["part"] == "p" and fail["whole"] == "w"
    assert set(fail["phrase"].split(", ")) == LEAKY[text]


@pytest.mark.parametrize("text", CLEAN)
def test_clean_text_passes_the_screen(text):
    gl = {"p": "The signed waiver is on file", "w": "The claim is settled"}
    assert qc.constituent_leaks({("p", "w"): text}, gl) == []


def test_screen_exempts_words_the_propositions_themselves_use():
    # "both" restated from the part's own claim points at no other part
    gl = {"p": "Both banks of the river flooded", "w": "The valley was flooded"}
    text = "The valley cannot count as flooded unless both banks flooded."
    assert qc.constituent_leaks({("p", "w"): text}, gl) == []
    gl["p"] = "The east bank flooded"
    assert qc.constituent_leaks({("p", "w"): text}, gl)


# ── the templates: AND / OR only, atomic ───────────────────────────────────

S, T = D.quote("The signed waiver is on file"), D.quote("The claim is settled")


@pytest.mark.parametrize("op", D.DEFINITION_OPERATORS)
@pytest.mark.parametrize("leak", (0.0, 0.01))
def test_constituent_template_is_atomic(op, leak):
    text = D.constituent_template(op, S, T, leak)
    bare = text.replace(S, "").replace(T, "")
    for w in LEAK_WORDS:
        assert not re.search(rf"\b{w}\b", bare, re.I), (w, text)
    assert qc.constituent_leak_phrases(text) == []
    assert not re.search(r"\d", text)


def test_constituent_template_wording():
    assert D.constituent_template("and", S, T) == (
        f"{S} is required for {T}: that claim cannot hold without it, and it "
        f"does not by itself make that claim true.")
    assert D.constituent_template("or", S, T) == (
        f"{S} is sufficient for {T}: if it holds, so does that claim, which "
        f"can still hold without it.")
    assert D.constituent_template("and", S, T, 0.01).endswith(
        " Rarely, that claim holds regardless.")


def test_constituent_template_names_the_whole_once():
    for op in ("and", "or"):
        for leak in (0.0, 0.01):
            text = D.constituent_template(op, S, T, leak)
            assert text.count(T) == 1 and text.count(S) == 1, (op, leak, text)


def test_counted_operators_are_gone_from_every_prompt():
    from nl_wrapper import annotate
    for text in (reasons.CONSTITUENT_SYSTEM, annotate._conj_rule("and"),
                 annotate._conj_rule("or"), annotate._part_role("and"),
                 annotate._part_role("or")):
        assert not re.search(r"at_least|at_most|exactly k|COUNT", text), text


# ── the generator: one call per whole, the atomic prompt ───────────────────

class _Topic:
    world, tone = "a river town", "neutral"


def test_constituent_generation_is_one_call_per_whole():
    graph = {"conjunctions": [
        {"target": "w1", "sources": ["a", "b"], "operator": "and"},
        {"target": "w2", "sources": ["b", "c"], "operator": "or"}]}
    gl = {k: f"claim {k}" for k in ("w1", "w2", "a", "b", "c")}
    calls = []

    def stub(kind, schema, system, user):
        calls.append((system, user))
        t = re.search(r"The whole (\S+):", user).group(1)
        ps = re.findall(r"- part (\S+):", user)
        return ChunkConstituentTexts(constituents=[ConstituentText(
            source=s, target=t, text=f"the whole {t} needs part {s} here")
            for s in ps])

    out = reasons.constituent_texts_chunk(
        LLMClient(mock=stub), graph, {"own": ["w1", "w2"]}, gl, _Topic())
    assert len(calls) == 2
    assert set(out) == {("a", "w1"), ("b", "w1"), ("b", "w2"), ("c", "w2")}
    # each call carries one whole and its parts only, and the ATOMIC rule
    assert 'rule "and"' in calls[0][1] and "part c" not in calls[0][1]
    assert 'rule "or"' in calls[1][1] and "part a" not in calls[1][1]
    assert "ATOMIC" in calls[0][0]


# ── the judged check: one call per whole, routes to regeneration ───────────

def test_judged_check_names_parts_in_one_call():
    seen = []

    def stub(kind, schema, system, user):
        seen.append(user)
        return ConstituentLeakVerdict(leaks=[
            ConstituentLeak(part="b", words="the levee", note="names part c"),
            ConstituentLeak(part="zz", words="x", note="unknown id")])

    parts = [("b", "The waiver is signed", "The claim needs the waiver."),
             ("c", "The levee holds", "The claim needs the levee.")]
    f = qc.check_constituents(LLMClient(mock=stub), "w", "The claim", parts)
    assert len(seen) == 1
    assert "The claim needs the waiver." in seen[0]
    assert "The claim needs the levee." in seen[0]
    assert f["kind"] == "structure_leak" and f["whole"] == "w"
    assert [p["part"] for p in f["parts"]] == ["b"]      # unknown ids dropped


def _fixture():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids
    g = build()
    return g.to_json(), ids(g)


class _Counting:
    def __init__(self, base, override):
        self.base, self.override, self.users = base, override, {}

    def __call__(self, kind, schema, system, user):
        self.users.setdefault(kind, []).append(user)
        out = self.override(kind, user)
        return out if out is not None else self.base(
            kind=kind, schema=schema, system=system, user=user)


def test_screen_routes_a_leaky_part_to_constituent_regeneration():
    doc, i = _fixture()
    first = {"n": 0}

    def override(kind, user):
        if kind == "constituent_texts" and first["n"] == 0:
            first["n"] += 1
            return ChunkConstituentTexts(constituents=[
                ConstituentText(source=i["C"], target=i["B"],
                                text="the whole also needs its other condition here"),
                ConstituentText(source=i["D"], target=i["B"],
                                text="the whole cannot hold unless this part holds here")])
        return None

    stub = _Counting(pipeline.oracle_mock(doc), override)
    res = pipeline.run(LLMClient(mock=stub), doc, qc=True, **NOLOG)
    p1 = res["qc"]["pass-1"]["constituent_screen"]
    assert [f["part"] for f in p1["failures"]] == [i["C"]]
    assert p1["remaining"] == []
    # regenerated per whole, the leak quoted back
    (regen,) = stub.users["constituent_texts"][1:]
    assert "REVISION FEEDBACK" in regen and "'also, its other'" in regen
    assert res["qc"]["final"]["issues"] == 0
    parts = res["gold"]["conjunctions"][0]["parts"]
    assert all(not qc.constituent_leak_phrases(p["reason"]) for p in parts.values())


def test_judged_gate_routes_to_constituent_regeneration():
    doc, i = _fixture()
    n = {"judge": 0}

    def override(kind, user):
        # the judge reads a leak the screen cannot see, once
        if kind == "qc_constituent":
            n["judge"] += 1
            if n["judge"] == 1:
                return ConstituentLeakVerdict(leaks=[ConstituentLeak(
                    part=i["D"], words="the part", note="alludes to the C part")])
        return None

    stub = _Counting(pipeline.oracle_mock(doc), override)
    res = pipeline.run(LLMClient(mock=stub), doc, qc=True, **NOLOG)
    gate = res["qc"]["pass-1"]["constituent_gate"]
    assert gate["failures"] and gate["failures"][0]["whole"] == i["B"]
    assert gate["remaining"] == []
    regen = stub.users["constituent_texts"][-1]
    assert "alludes to the C part" in regen and f"part {i['D']}" in regen
    assert res["qc"]["final"]["issues"] == 0
    assert res["qc"]["final"]["coverage"]["constituent_gate"] == {
        "items": 1, "unjudged_final": []}


def test_healing_routes_a_constituent_residual():
    doc, i = _fixture()
    n = {"judge": 0}

    def override(kind, user):
        # main gate, its recheck and verify:1 all flag the whole: the
        # residual must reach a healing round, which regenerates it
        if kind == "qc_constituent":
            n["judge"] += 1
            if n["judge"] <= 3:
                return ConstituentLeakVerdict(leaks=[ConstituentLeak(
                    part=i["C"], words="as well", note="points at a sibling")])
        return None

    stub = _Counting(pipeline.oracle_mock(doc), override)
    res = pipeline.run(LLMClient(mock=stub), doc, qc=True, qc_rounds=3, **NOLOG)
    q = res["qc"]
    assert q["pass-1"]["constituent_gate"]["remaining"]
    heal = q["pass-2"]["healing"]
    assert heal["constituent_regen_wholes"] == [i["B"]], heal
    assert q["final"]["constituent_gate"]["remaining"] == []
    assert q["final"]["issues"] == 0


# ── the refusal: AND / OR definitions only, at decoration ──────────────────

def _never(kind, schema, system, user):
    raise AssertionError(f"no call may be made before the refusal ({kind})")


def test_counted_definition_is_refused_at_decoration():
    pytest.importorskip("probability_flow")
    if not TWELVE.exists():
        pytest.skip("pf's twelve-angry-men example not present")
    from nl_wrapper import causal_graph
    text = TWELVE.read_text()
    loaded = causal_graph.load(text)           # loading still works
    assert loaded.node("v9").operator == "exactly"
    with pytest.raises(ValueError, match=r"node v9 uses the 'exactly' operator"):
        pipeline.run(LLMClient(mock=_never), text, **NOLOG)


def test_counted_skeleton_conjunction_is_refused():
    graph = {"nodes": [{"id": "h", "hypothesis": True}, {"id": "a"}, {"id": "b"}],
             "edges": [],
             "conjunctions": [{"target": "h", "sources": ["a", "b"],
                               "operator": "at_least", "k": 1}]}
    with pytest.raises(ValueError, match=r"node h uses the 'at_least' operator"):
        pipeline.run(LLMClient(mock=_never), graph, **NOLOG)


# ── the gate template: the gate's claim, never its id ──────────────────────

GP, SP, TP = "The pumps are running", "The levee is breached", "The lower town floods"


def _gate_graph(effect, up, down):
    return {"nodes": [{"id": "v9"}, {"id": "v3"}, {"id": "v4"}],
            "edges": [{"source": "v3", "target": "v4", "up": 3.0, "down": 0.5}],
            "gates": [{"node": "v9", "source": "v3", "target": "v4",
                       "up": up, "down": down, "effect": effect}]}


GL = {"v9": GP, "v3": SP, "v4": TP}
CASES = {"reversed": (0.5, 2.0), "removed": (1.0, 1.0)}


@pytest.mark.parametrize("effect", CASES)
def test_gate_template_names_the_gate_by_its_claim(effect):
    gold = D.enrich(_gate_graph(effect, *CASES[effect]), GL)
    (g,) = gold["gates"]
    assert g["gate_template"].startswith(f"While {D.quote(GP)} holds, ")
    assert "v9" not in g["gate_template"] and "v9" not in g["fuzzy"]
    if effect == "removed":
        assert g["gate_template"] == (
            f"While {D.quote(GP)} holds, the odds of {D.quote(TP)} are "
            f"unchanged whether or not {D.quote(SP)} holds.")


@pytest.mark.parametrize("effect", CASES)
@pytest.mark.parametrize("mentions", (False, True))
def test_composed_gate_text_refers_back_when_the_reason_states_the_gate(effect, mentions):
    reason = ("Should the cause hold, with the pumps running the breach drains "
              "away. Should it not, nothing changes."
              if not mentions else
              "Should the cause hold, since the PUMPS ARE RUNNING, the breach "
              "drains away. Should it not, nothing changes.")
    key = ("v9", "v3", "v4")
    gold = D.enrich(_gate_graph(effect, *CASES[effect]), GL,
                    gate_texts={key: {"text": reason}})
    (g,) = gold["gates"]
    # the stored template always uses the claim
    assert g["gate_template"].startswith(f"While {D.quote(GP)} holds")
    tail = g["fuzzy"].split(" Overall, ", 1)[1]
    if mentions:
        assert tail.startswith("while the gate holds, ")
        assert D.quote(GP) not in g["fuzzy"]
    else:
        assert tail.startswith(f"while {D.quote(GP)} holds, ")
    assert "v9" not in g["fuzzy"]
