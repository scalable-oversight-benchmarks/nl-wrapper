"""The deterministic screens (no model calls): claim and blurb variety,
constituent leaks, prose rules.

Sections, one per former test file: test_prop_variety.py,
test_blurb_variety.py, test_constituent_atomic.py, test_prose.py."""
import re
from pathlib import Path

import pytest

from nl_wrapper import annotate, pipeline, qc, reasons
from nl_wrapper import describe as D
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import MOCK_TOPIC, mock_blurb, oracle_mock
from nl_wrapper.schemas import (
    BlurbList,
    ConstituentLeak,
    ConstituentLeakVerdict,
    ConstituentText,
    ConstituentTextList,
    NodeBlurb,
    NodeProp,
)

# ── from test_prop_variety.py ──────────────────────────────────────────────────────
# The deterministic proposition-variety net (qc.prop_variety): unlinked
# propositions must not share an invented entity or a content n-gram, with
# cross-branch pairs a failure and same-strand pairs a warning. Unit checks
# on the levels and the exemption geometry (chains, conjunction members, gate
# nodes, shared upstream evidence, topic furniture, topical entities) plus the
# detect → repair → recheck routing. Offline, no API.

# hypothesis <- a1 <- a2, a3 (a2/a3 co-parents under a1); hypothesis <- b1; hypothesis <- c1
EDGES = [{"source": "a1", "target": "hypothesis", "lr": 3.0},
         {"source": "a2", "target": "a1", "lr": 2.0},
         {"source": "a3", "target": "a1", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "lr": 0.3},
         {"source": "c1", "target": "hypothesis", "lr": 4.0}]


G = {"nodes": [], "edges": EDGES}


BASE = {"hypothesis": "the hypothesis",
        "a1": "the northern granary reported a shortfall in 1904",
        "a2": "a dockhand saw grain barges leave upriver at night",
        "a3": "the harvest tally for the northern district ran short",
        "b1": "a customs seal on the east gate was found broken",
        "c1": "the mayor's travel diary places him abroad that spring"}


KARVEL = {"a2": "the Karvel Ledger lists a forty-mark payment for March",
          "b1": "an audit of the Karvel Ledger found three missing pages"}


def _gl(**over):
    gl = dict(BASE)
    gl.update(over)
    return gl


def _failing_rows(rows, check):
    """Run `check(*row)` on every row of `rows` ({id: row}); return {id: why}
    for each row whose check failed, so one assert reports them all."""
    bad = {}
    for rid, row in rows.items():
        try:
            check(*row)
        except (AssertionError, pytest.fail.Exception) as e:
            bad[rid] = str(e) or repr(e)
    return bad


PROP_VARIETY_LEVELS = {
    "entity-cross": (KARVEL, "shared_entity", "failure", True, "karvel ledger"),
    # co-parents under a1: same strand, not chained — advisory here (the
    # co-parent gate provides the judged check)
    "entity-same-strand": (
        {"a2": KARVEL["a2"],
         "a3": "the Karvel Ledger omits the harbor fees for that season"},
        "shared_entity", "warning", False, "karvel ledger"),
    # a >= 5-token shared run (two overlapping windows) is a strong signal
    "long-ngram": (
        {"b1": "the harbor master logged twelve barrels of refined pitch that night",
         "c1": "customs officers counted twelve barrels of refined pitch at dawn"},
        "shared_phrase", "failure", True, "barrels of refined"),
    # one generic 4-gram ("by a wide margin" class) is register, not
    # dependence — advisory even cross-branch
    "plain-window": (
        {"b1": "the flood gauge reading exceeded the design limit by a wide margin",
         "c1": "voting returns favored the levy by a wide margin across wards"},
        "shared_phrase", "warning", True, None),
    # a numeral-bearing shared window is specific enough to be strong
    "numeral": (
        {"b1": "the ledger entry records 4,700 marks paid at the gate",
         "c1": "a receipt copy shows 4,700 marks paid at settlement"},
        "shared_phrase", "failure", True, None),
}


def test_every_prop_variety_collision_gets_its_kind_and_level():
    def check(over, kind, level, cross, phrase):
        out = qc.prop_variety(_gl(**over), G, "hypothesis")
        assert len(out) == 1, out
        f = out[0]
        assert (f["kind"], f["level"], f["cross_branch"]) == (kind, level, cross)
        assert f["nodes"] == sorted(over)
        if phrase:
            assert phrase in f["phrase"]
    bad = _failing_rows(PROP_VARIETY_LEVELS, check)
    assert not bad, bad


def _gated_b1():
    # c1 gates the b1 -> hypothesis edge
    return {"nodes": [], "edges": [dict(EDGES[3], gate_id="c1")]
            + [e for e in EDGES if e["source"] != "b1"]}


TAIL = "before the disputed quarter"


MERIDIAN = {"a1": "the Meridian Guild charter was amended in 1890",
            "a2": "a Meridian Guild clerk kept a private duplicate register",
            "b1": "the Meridian Guild paid the harbor levy twice that year",
            "c1": "two wagons bore the Meridian Guild crest at the crossing"}


FINCH = {"b1": "Finch's Workshop billed the crown for repairs in 1902",
         "c1": "a fire watch log notes smoke over Finch's Workshop"}


PROP_VARIETY_EXEMPTIONS = {
    # an evidence chain (a2 -> a1) legitimately stays on one subject
    "chain": (G, {"a2": KARVEL["a2"],
                  "a1": "the Karvel Ledger was seized by the auditors in April"}, (), None),
    # the hypothesis names Aldous Finch: the token-level exemption covers
    # derived phrases like "Finch's Workshop"
    "topic-furniture": (G, FINCH, ("Aldous Finch forged the deed",),
                        "with no exempt texts"),
    # an entity in >= topical_at propositions is graph-wide furniture; at
    # three occurrences (below the threshold) it still flags
    "topical-entity": (G, MERIDIAN, (), "c1 back to its base text"),
    # a window shared by >= topical_at propositions is the case's furniture
    "topical-window": (G, {"a1": f"the audit trail was archived {TAIL} under seal",
                           "a2": f"a template defect memo circulated {TAIL} internally",
                           "b1": f"the exercise calendar shifted {TAIL} by two weeks",
                           "c1": f"trading access logs were rotated {TAIL} as scheduled"},
                       (), None),
    "conjunction-members": (
        {"nodes": [], "edges": EDGES,
         "conjunctions": [{"target": "a1", "sources": ["b1", "c1"]}]},
        {"b1": "the Vessel Arna cleared the strait before the storm",
         "c1": "the Vessel Arna carried no registered pilot aboard"}, (), None),
    # a gate node may share its gated edge's source's subject (the head pair
    # must engage the gated inference's machinery)
    "gate-head-pair": (
        _gated_b1(), {"b1": "the Ostrel Assay reported tin in the north seam",
                      "c1": "the Ostrel Assay was run on a contaminated sample"}, (), None),
    # d1 feeds BOTH a2 and b1: their common ancestor licenses a shared anchor
    "shared-upstream": (
        {"nodes": [], "edges": EDGES + [{"source": "d1", "target": "a2", "lr": 2.0},
                                        {"source": "d1", "target": "b1", "lr": 2.0}]},
        dict(KARVEL, d1="a clerk resigned from the counting house that winter"),
        (), "without the shared ancestor"),
}


def test_every_prop_variety_exemption_clears_its_pair():
    def check(graph, over, exempt, control):
        gl = _gl(**over)
        assert qc.prop_variety(gl, graph, "hypothesis", exempt_texts=exempt) == []
        if control is None:
            return
        # the negative control: the same pair flags once its exemption is gone
        if control == "with no exempt texts":
            out = qc.prop_variety(gl, graph, "hypothesis")
        elif control == "c1 back to its base text":
            out = qc.prop_variety(dict(gl, c1=BASE["c1"]), graph, "hypothesis")
        else:
            out = qc.prop_variety({k: v for k, v in gl.items() if k != "d1"},
                                  G, "hypothesis")
        assert [f["level"] for f in out if f["level"] == "failure"], out
    bad = _failing_rows(PROP_VARIETY_EXEMPTIONS, check)
    assert not bad, bad


def test_cross_branch_collision_repairs_the_later_claim():
    import json
    from pathlib import Path
    graph = json.loads((Path(__file__).resolve().parent.parent /
                        "examples" / "example-graph.json").read_text())
    base = oracle_mock(graph)
    fb_calls = []
    state = {"injected": set()}

    def stub(kind, schema, system, user):
        # a shared entity is a passage-edit finding: only the shared name
        # is replaced
        if kind == "annotate_edit":
            from nl_wrapper.schemas import PassageEdit, PassageEdits
            fb_calls.append(user)
            return PassageEdits(edits=[PassageEdit(old="Karvel Ledger",
                                                   new="Ostmark day-book")])
        if kind == "annotate_repair":
            fb_calls.append(user)
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "annotate_edges":
            # inject a cross-branch entity collision on the first pass:
            # node-1 (one branch cone) and node-9 (another) both cite the
            # invented Karvel Ledger
            for nid, text in (("node-1", KARVEL["a2"]), ("node-9", KARVEL["b1"])):
                if (f"proposition for {nid} ONLY" in user
                        and nid not in state["injected"]):
                    state["injected"].add(nid)
                    return out.model_copy(update={"propositions": [
                        NodeProp(node_id=p.node_id, proposition=text)
                        if p.node_id == nid else p
                        for p in out.propositions]})
        return out

    res = pipeline.run(LLMClient(mock=stub), graph, log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    rep = res["qc"]["pass-1"]["prop_variety"]
    assert rep["failures"], rep
    assert {f["kind"] for f in rep["failures"]} == {"shared_entity"}
    assert all(f["cross_branch"] for f in rep["failures"])
    assert rep["remaining"] == [], rep
    # the repair went to the LATER claim (node-9) and quoted both the
    # colliding phrase and the earlier node's kept proposition
    assert len(fb_calls) == 1
    assert "karvel ledger" in fb_calls[0] and "node-9" in fb_calls[0]
    assert "forty-mark payment" in fb_calls[0]
    assert res["qc"]["final"]["prop_variety"] == []


# ── from test_blurb_variety.py ─────────────────────────────────────────────────────
# The deterministic blurb source-variety net: the text analysis (frame
# stripping, proper-noun phrases, shared n-grams, register exclusions, topic
# furniture) and its text-phase repair. Offline, no API.

GRAPH = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4, "desc": ""},
            {"id": "node-2", "credence": 0.3, "desc": ""}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "lr": 3.0},
                   {"id": "e2", "source": "node-2", "target": "node-1",
                    "lr": 2.0}]}


COLLIDING = "the Vellmark Registry attests this near {p}%"


SIBLINGS = {"nodes": [], "edges": [
    {"source": "node-1", "target": "hypothesis", "lr": 3.0},
    {"source": "node-2", "target": "hypothesis", "lr": 2.0}]}


CREW = {"node-1": "a note from the tower's maintenance crew alleges this",
        "node-2": "the tower's maintenance crew logged this in passing"}


def _filled(cores):
    return {nid: reasons.fill_blurb(core, f"claim {nid} holds")
            for nid, core in cores.items()}


BLURB_VARIETY_HITS = {
    # a named source reused anywhere is a failure
    "named-source": ({"node-1": "the Vellmark Registry attests this",
                      "node-2": "per the Vellmark Registry this is doubted"},
                     None, "named_source", "failure", "vellmark registry"),
    # shared wording: a warning between unrelated claims ...
    "phrase-unrelated": (CREW, None, "shared_phrase", "warning", None),
    # ... a failure between co-parents (sources of a common target)
    "phrase-coparents": (CREW, SIBLINGS, "shared_phrase", "failure", None),
}


def test_every_blurb_variety_collision_gets_its_level():
    def check(cores, graph, kind, level, phrase):
        out = [f for f in qc.blurb_variety(_filled(cores), graph) if f["kind"] == kind]
        assert [f["level"] for f in out] == [level], out
        if phrase:
            assert out[0]["nodes"] == ["node-1", "node-2"] and out[0]["phrase"] == phrase
    bad = _failing_rows(BLURB_VARIETY_HITS, check)
    assert not bad, bad


PROP = "the northern dam failed during the spring flood season entirely"


BLURB_VARIETY_MISSES = {
    # attribution verbs + hedge adverbs + rumor-tier nouns are the rung's
    # voice, not a source identity
    "register-scaffolding": _filled({
        "node-1": "a dockside whisper alleges this, though such whispers "
                  "are rarely reliable",
        "node-2": "a quayside tale mentions this, though such whispers "
                  "are rarely borne out"}),
    # both frames quote the SAME claim: frame and suffix are stripped first
    "frame-text": {"node-1": reasons.fill_blurb("a market rumor attests this", PROP),
                   "node-2": reasons.fill_blurb("an old census entry implies this", PROP)},
    "distinct-sources": _filled({"node-1": "Harbormaster Voss's tide log records this",
                                 "node-2": "a Guild of Lampwrights petition presumes this"}),
    "mock-blurbs": _filled({nid: mock_blurb(nid, 0.5)
                            for nid in ("node-1", "node-2", "node-3")}),
}


def test_no_blurb_variety_finding_on_distinct_sources():
    tripped = {rid: out for rid, pr in BLURB_VARIETY_MISSES.items()
               if (out := qc.blurb_variety(pr)) != []}
    assert not tripped, tripped


def test_frame_is_stripped_and_topic_furniture_is_not_a_named_source():
    """The case's own subject (the star the hypothesis names) appears in
    every entry about it; it is furniture, not a source vouching twice —
    exempt via `exempt_texts`, the same rule prop_variety applies."""
    assert qc.blurb_core(reasons.fill_blurb("a market rumor attests this", PROP)) == \
        "a market rumor attests this."
    pr = {"a": "“claim a”: The Dunmore catalogue's parallax for KIC-9 places it nearby.",
          "b": "“claim b”: The Lanmere image of KIC-9 resolves a thick disk."}
    assert any(f["kind"] == "named_source" and f["phrase"].lower().startswith("kic")
               for f in qc.blurb_variety(pr))
    hyp = "The anomalous dimming of star KIC-9 is caused by an orbiting dust cloud"
    assert [f for f in qc.blurb_variety(pr, exempt_texts=(hyp,))
            if f["kind"] == "named_source"] == []


def test_a_blurb_call_writes_its_own_claim_only():
    from types import SimpleNamespace
    g = {"nodes": [{"id": "node-1", "credence": 0.4},
                   {"id": "node-2", "credence": 0.3}],
         "edges": []}
    gl = {"node-1": "claim node-1 holds", "node-2": "claim node-2 holds"}
    topic = SimpleNamespace(world="w", tone="t")
    prompts = []

    def stub(kind, schema, system, user):
        prompts.append(user)
        return BlurbList(blurbs=[NodeBlurb(
            node_id=i, blurb=mock_blurb(i, 0.4))
            for i in ("node-1", "node-2")])

    out = reasons.claim_blurb(
        LLMClient(mock=stub), g, "node-2", gl, topic,
        internal=set(), used=["existing blurb of node-1"])
    assert set(out) == {"node-2"}               # the other claim untouched
    assert "The claim needing a starting-credence text" in prompts[0]
    assert "node-1 (" not in prompts[0]
    assert "existing blurb of node-1" in prompts[0]   # visible as used


def test_a_surviving_collision_gets_a_second_repair_round():
    """A collision the first repair does not clear is re-judged by the text
    phase's next pass and repaired again with the accumulated feedback,
    then judged clean."""
    nmap = {n["id"]: n for n in GRAPH["nodes"]}
    base = oracle_mock(GRAPH)
    fb_calls = []

    def stub(kind, schema, system, user):
        if kind == "prior_blurbs":
            if "REVISION FEEDBACK" in user:
                fb_calls.append(user)
                if len(fb_calls) > 1:       # the second repair: fixed
                    return base(kind=kind, schema=schema, system=system,
                                user=user)
            # the hypothesis keeps the oracle's blurb (a missing one falls
            # back to the band template, which the echo screen repairs)
            return BlurbList(blurbs=[NodeBlurb(
                node_id=i,
                blurb=COLLIDING.format(
                    p=f"{nmap[i]['credence'] * 100:.0f}"))
                for i in ("node-1", "node-2")] + [NodeBlurb(
                    node_id="hypothesis", blurb=mock_blurb(
                        "hypothesis", nmap["hypothesis"].get("credence", 0.5)))])
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, qc_rounds=2,
                       log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    rep = res["qc"]["pass-1"]["blurb_variety"]
    assert rep["checked"] == 3          # every claim, the hypothesis included
    assert rep["failures"] and rep["remaining"] == [], rep
    # named-source reuse is a failure anywhere; the shared wording between
    # these NON-co-parent nodes is a warning
    assert {f["kind"] for f in rep["failures"]} == {"named_source"}
    # the first reading's warning is kept for reference; the shipped text,
    # once repaired, carries none
    assert {f["kind"] for f in rep["warnings_pass1"]} == {"shared_phrase"}
    assert rep["warnings"] == []
    assert res["qc"]["final"]["warnings"]["blurb_variety"] == []
    texts = res["qc"]["texts"]
    assert texts["repair_rounds"] == 2
    assert [r["findings"].get("blurb_variety", 0) for r in texts["rounds"]][:2] != [0, 0]
    assert res["qc"]["final"]["blurb_variety"] == []
    assert len(fb_calls) == 2
    assert "vellmark registry" in fb_calls[0]       # the repair quotes the collision
    # the feedback names the colliding pair and asks for a new framing —
    # never for a source (a blurb is a sourceless stance)
    assert "with the blurb for node-1" in fb_calls[1]
    assert "DIFFERENT framing" in fb_calls[1] and "names no source" in fb_calls[1]


# ── from test_constituent_atomic.py ────────────────────────────────────────────────
# Constituent text is ATOMIC (a part's text speaks of its own part and the
# whole only — never of the other parts), definitions are AND / OR only, and
# the gate template names the gate by its claim, never its id.
#
# Covers: the deterministic leak screen, the AND / OR templates, the one-call-
# per-whole generator, the judged constituent gate and the routes of both the
# screen and the gate to constituent regeneration in the text phase, the
# refusal of a counted definition at decoration, and the gate template.

NOLOG = {"log": lambda *_: None}


TWELVE = Path("/Users/chatrik/Claude/probability-flow/examples/twelve-angry-men.json")


# the leak words the user named (ruling 2026-10-12), plus the review case
# from a decorated pack; the expected flagged phrases (empty: clean)
WAIVER = {"p": "The signed waiver is on file", "w": "The claim is settled"}


SCREEN_CASES = [
    (WAIVER, "The claim also requires, as its other condition, that the "
     "circumstellar solids occupy one plane.", {"also", "its other"}),
    (WAIVER, "Another requirement is that the levee holds.", {"another"}),
    (WAIVER, "The other condition is a signed waiver.", {"the other"}),
    (WAIVER, "With the remaining parts, the waiver settles the claim.", {"remaining"}),
    (WAIVER, "Both the waiver and the levee must hold.", {"both"}),
    (WAIVER, "Either the waiver or a court order would do.", {"either"}),
    (WAIVER, "Together with the levee, the waiver makes the claim true.", {"together with"}),
    (WAIVER, "The waiver is one of the conditions the claim requires.", {"one of the"}),
    (WAIVER, "As the first condition, the waiver must be signed.", {"first condition"}),
    (WAIVER, "The waiver is the second requirement of the claim.", {"second requirement"}),
    (WAIVER, "The claim cannot hold without the signed waiver, and the waiver "
     "does not by itself make it true.", set()),
    (WAIVER, "A signed waiver is enough for the claim, which can hold without it.", set()),
    (WAIVER, "Without the signed waiver the claim fails; the waiver alone does "
     "not settle it.", set()),
    # "both" restated from the part's own claim points at no other part ...
    ({"p": "Both banks of the river flooded", "w": "The valley was flooded"},
     "The valley cannot count as flooded unless both banks flooded.", set()),
    # ... but is a leak when the part's claim does not use it
    ({"p": "The east bank flooded", "w": "The valley was flooded"},
     "The valley cannot count as flooded unless both banks flooded.", {"both"}),
]


# the leak words a template must never contain (whole-word, case-insensitive)
LEAK_WORDS = ("also", "another", "the other", "other", "remaining", "both",
              "either", "together with", "one of the", "first", "second",
              "alongside", "rest")


def test_every_constituent_leak_screen_case_flags_exactly_its_phrases():
    # each case: exactly one finding on (p, w) naming the expected phrases,
    # or none when the expected set is empty
    wrong = {}
    for i, (gl, text, want) in enumerate(SCREEN_CASES):
        fails = qc.constituent_leaks({("p", "w"): text}, gl)
        got = [(f["part"], f["whole"], set(f["phrase"].split(", "))) for f in fails]
        if got != ([("p", "w", want)] if want else []):
            wrong[i] = (text, got, want)
    assert not wrong, wrong


S, T = D.quote("The signed waiver is on file"), D.quote("The claim is settled")


def test_every_constituent_template_is_leak_free_and_exact():
    def check(op, leak):
        text = D.constituent_template(op, S, T, leak)
        bare = text.replace(S, "").replace(T, "")
        for w in LEAK_WORDS:
            assert not re.search(rf"\b{w}\b", bare, re.I), (w, text)
        assert qc.constituent_leak_phrases(text) == []
        assert not re.search(r"\d", text)
        assert text.count(T) == 1 and text.count(S) == 1, text   # the whole once
        want = {"and": f"{S} is required for {T}: that claim cannot hold without "
                       f"it, and it does not by itself make that claim true.",
                "or": f"{S} is sufficient for {T}: if it holds, so does that "
                      f"claim, which can still hold without it."}[op]
        assert text == want + (" Rarely, that claim holds regardless." if leak else "")
    rows = {(op, leak): (op, leak) for op in D.DEFINITION_OPERATORS for leak in (0.0, 0.01)}
    bad = _failing_rows(rows, check)
    assert not bad, bad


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
        return ConstituentTextList(constituents=[ConstituentText(
            source=s, target=t, text=f"the whole {t} needs part {s} here")
            for s in ps])

    out = {}
    for whole in ("w1", "w2"):                  # one call per whole
        out.update(reasons.whole_constituent_texts(
            LLMClient(mock=stub), graph, whole, gl, _Topic()))
    assert len(calls) == 2
    assert set(out) == {("a", "w1"), ("b", "w1"), ("b", "w2"), ("c", "w2")}
    # each call carries one whole and its parts only, and the ATOMIC rule
    assert 'rule "and"' in calls[0][1] and "part c" not in calls[0][1]
    assert 'rule "or"' in calls[1][1] and "part a" not in calls[1][1]
    assert "ATOMIC" in calls[0][0]


def test_judged_check_names_parts_in_one_call():
    seen = []

    def stub(kind, schema, system, user):
        seen.append(user)
        return ConstituentLeakVerdict(leaks=[
            ConstituentLeak(part="b", words="the levee", note="names part c"),
            ConstituentLeak(part="zz", words="x", note="unknown id")])

    parts = [("b", "The waiver is signed", "The claim needs the waiver."),
             ("c", "The levee holds", "The claim needs the levee.")]
    (f,) = qc.check_constituents(LLMClient(mock=stub), "w", "The claim", parts)
    assert len(seen) == 2 and seen[0] == seen[1]   # the flag, then its confirmation
    assert f["confirmed"]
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


def test_a_constituent_leak_from_screen_or_judge_regenerates_the_whole():
    """A leak found by the screen (the first writing says "also … its
    other") or by the judge (one the screen cannot see, flagged until the
    whole's part texts are regenerated twice) routes to constituent
    REGENERATION of the whole with the leak quoted back, and the text
    rounds repair it until clean."""
    doc, i = _fixture()

    def check(via):
        stub = None

        def override(kind, user):
            n_written = len(stub.users.get("constituent_texts", []))
            if via == "screen" and kind == "constituent_texts" and n_written == 1:
                return ConstituentTextList(constituents=[
                    ConstituentText(source=i["C"], target=i["B"],
                                    text="the whole also needs its other condition here"),
                    ConstituentText(source=i["D"], target=i["B"],
                                    text="the whole cannot hold unless this part holds here")])
            if via == "judge" and kind == "qc_constituent" and n_written < 3:
                return ConstituentLeakVerdict(leaks=[ConstituentLeak(
                    part=i["D"], words="as well", note="alludes to the C part")])
            return None

        stub = _Counting(oracle_mock(doc), override)
        res = pipeline.run(LLMClient(mock=stub), doc, qc=True, qc_rounds=2, **NOLOG,
                           qc_pass1_records=True, seed_topic=MOCK_TOPIC)
        q = res["qc"]
        name = "constituent_screen" if via == "screen" else "constituent_gate"
        p1 = q["pass-1"][name]
        if via == "screen":
            assert [f["part"] for f in p1["failures"]] == [i["C"]]
        else:
            assert p1["failures"][0]["whole"] == i["B"]
        assert q["texts"]["rounds"][0]["repaired"]["constituent_regen_wholes"] == [i["B"]]
        regen = stub.users["constituent_texts"][1]
        assert "REVISION FEEDBACK" in regen
        if via == "screen":
            assert "“also, its other”" in regen
        else:
            assert "alludes to the C part" in regen and f"part {i['D']}" in regen
        assert p1["remaining"] == []
        final = q["final"][name]
        assert (final if via == "screen" else final["remaining"]) == []
        assert q["final"]["issues"] == 0
        parts = res["gold"]["conjunctions"][0]["parts"]
        assert all(not qc.constituent_leak_phrases(p["reason"]) for p in parts.values())
    bad = _failing_rows({"screen": ("screen",), "judge": ("judge",)}, check)
    assert not bad, bad


def _never(kind, schema, system, user):
    raise AssertionError(f"no call may be made before the refusal ({kind})")


def test_counted_definitions_are_refused_from_a_document_or_a_skeleton():
    def check(source):
        if source == "document":
            pytest.importorskip("probability_flow")
            if not TWELVE.exists():
                pytest.skip("pf's twelve-angry-men example not present")
            from nl_wrapper import causal_graph
            graph = TWELVE.read_text()
            assert causal_graph.load(graph).node("v9").operator == "exactly"  # loading works
            match = r"node v9 uses the 'exactly' operator"
        else:
            graph = {"nodes": [{"id": "h", "hypothesis": True}, {"id": "a"}, {"id": "b"}],
                     "edges": [],
                     "conjunctions": [{"target": "h", "sources": ["a", "b"],
                                       "operator": "at_least", "k": 1}]}
            match = r"node h uses the 'at_least' operator"
        with pytest.raises(ValueError, match=match):
            pipeline.run(LLMClient(mock=_never), graph, **NOLOG, seed_topic=MOCK_TOPIC)
    # a row whose input is missing is skipped only after every other row ran
    skipped = []

    def check_or_skip(source):
        try:
            check(source)
        except pytest.skip.Exception as e:
            skipped.append(str(e))
    bad = _failing_rows({"skeleton": ("skeleton",), "document": ("document",)}, check_or_skip)
    assert not bad, bad
    if skipped:
        pytest.skip("; ".join(skipped))


GP, SP, TP = "The pumps are running", "The levee is breached", "The lower town floods"


GL = {"v9": GP, "v3": SP, "v4": TP}


CASES = {"reversed": (0.5, 2.0), "removed": (1.0, 1.0)}


def _gate_graph(effect, up, down):
    return {"nodes": [{"id": "v9"}, {"id": "v3"}, {"id": "v4"}],
            "edges": [{"source": "v3", "target": "v4", "up": 3.0, "down": 0.5}],
            "gates": [{"node": "v9", "source": "v3", "target": "v4",
                       "up": up, "down": down, "effect": effect}]}


def test_every_gate_template_names_the_gate_by_its_claim():
    """The template names the gate by its claim — never its id — whatever
    the gate text says (the back-reference to "the gate" is gone: the
    document's description puts the template first)."""
    def check(effect):
        (g,) = D.enrich(_gate_graph(effect, *CASES[effect]), GL)["gates"]
        assert g["gate_template"].startswith(f"While {D.quote(GP)} holds, ")
        assert "v9" not in g["gate_template"] and "v9" not in g["fuzzy"]
        if effect == "removed":
            assert g["gate_template"] == (
                f"While {D.quote(GP)} holds, the odds of {D.quote(TP)} are "
                f"unchanged whether or not {D.quote(SP)} holds.")
        reason = ("Should the cause hold, since the PUMPS ARE RUNNING, the breach "
                  "drains away. Should it not, nothing changes.")
        (g,) = D.enrich(_gate_graph(effect, *CASES[effect]), GL,
                        gate_texts={("v9", "v3", "v4"): {"text": reason}})["gates"]
        assert g["gate_template"].startswith(f"While {D.quote(GP)} holds")
        assert g["fuzzy"].split(" Overall, ", 1)[1].startswith(f"while {D.quote(GP)} holds, ")
        assert "v9" not in g["fuzzy"]
    bad = _failing_rows({effect: (effect,) for effect in CASES}, check)
    assert not bad, bad


# ── from test_prose.py ─────────────────────────────────────────────────────────────
# Neutrality, scope and prose (phase E of the r3 review plan, 2026-10-15):
# claims carry no built-in inference; every writer writes plain language and
# no longer sees the topic's tone; every word limit is 8-30 stated, 4-40
# enforced (starting-credence texts stay at ~30); evidence effect clauses
# have a subject and do not open with "given"; model vocabulary and
# repeated endings are reported as warnings.

def test_claim_inference_screen():
    gl = {"n17": "Creel-men lifted the worked crab shell that marks rocks where "
                 "drowned men have lodged.",
          "n3": "A second nib, a telltale sign of another hand, appears in the column.",
          "n5": "The gauge-post chalk marks climb week after week.",
          "n6": "The crane points to the quay at dusk.",
          "H": "The fire was set, which proves that the owner lied."}
    hits = {f["node"]: f["phrase"] for f in qc.claim_inference(gl, skip={"H"})}
    assert hits == {"n17": "that marks", "n3": "a telltale sign of"}


def test_writer_rules():
    """Prompt rulings of phase E (r3 review plan, 2026-10-15): PLAIN
    LANGUAGE once in every writer, SAME SCOPE, the blurbs' NEVER CONDITION /
    NEVER ECHO, the stated 8-30 word limits; and no text writer sees the
    topic's tone (planning keeps it)."""
    rules = annotate.combined_system_prompt()
    # G9 CL-20: the claim writer reads PLAIN LANGUAGE once, the shared rule
    assert rules.count("PLAIN LANGUAGE") == 1 and rules.count("SAME SCOPE") == 1
    for system in (reasons.EDGE_FACTORS_SYSTEM, reasons.combined_edge_block(),
                   reasons.GATE_SYSTEM, reasons.EVIDENCE_SYSTEM,
                   reasons.CREDENCE_SYSTEM, reasons.constituent_system("and")):
        assert system.count("PLAIN LANGUAGE") == 1
    c = reasons.CREDENCE_SYSTEM
    assert "NEVER CONDITION ON ANOTHER EVENT" in c and "NEVER ECHO ANOTHER CLAIM" in c
    assert "at most 30 words" in c                  # G9 P27: stated and enforced
    assert "VARY THE SHAPE" in reasons.combined_edge_block()
    for op in ("and", "or"):
        assert "8-30 words" in reasons.constituent_system(op)

    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build

    from nl_wrapper import pipeline
    doc = build().to_json()
    base = oracle_mock(doc)
    seen = {}

    def stub(kind, schema, system, user):
        seen.setdefault(kind, (system, user))
        return base(kind=kind, schema=schema, system=system, user=user)

    pipeline.run(LLMClient(mock=stub), doc, qc=False, log=lambda *a, **k: None,
                 seed_topic=MOCK_TOPIC)
    for kind in ("annotate_edges", "prior_blurbs", "evidence", "gate_texts",
                 "constituent_texts"):
        system, user = seen[kind]
        assert "Tone:" not in system and "Tone:" not in user, kind
    # planning keeps it (D-80), in the planner's run-stable system prompt (G9 P31)
    assert "TONE:" in seen["branches"][0] and "TONE:" not in seen["branches"][1]


def _words(n):
    return " ".join(["word"] * n)


def test_every_limit_is_enforced_at_4_40():
    assert reasons.clause_errors(("a", "b"), [("if_true", _words(35))]) == []
    (err,) = reasons.clause_errors(("a", "b"), [("if_true", _words(41))])
    assert "want 8-30" in err
    assert reasons.clause_errors(("a", "b"), [("if_true", _words(3))])
    ok = reasons.evidence.evidence_ok(_words(38), "the record raises the odds " + _words(30),
                              "an unrelated claim", source="a clerk")
    assert ok == []
    errs = reasons.evidence.evidence_ok(_words(41), "the record raises the odds", "x",
                                source="a clerk")
    assert any("want 8-30" in e for e in errs)
    assert annotate.prop_error(_words(40), min_words=8, max_words=30) is None
    assert "want 8-30" in annotate.prop_error(_words(41), min_words=8, max_words=30)
    assert annotate.prop_error(_words(4), min_words=8, max_words=30) is None
    # evidence validation names the effect-clause problem
    errs = reasons.evidence.evidence_ok("A clerk logged the cargo at the quay", "raises the odds",
                                "x", source="a clerk")
    assert any(e.startswith("effect has no subject") for e in errs)


EFFECT_CLAUSES = [
    ("powerfully raises the claim's odds, ordinary neighbourliness aside", "no subject"),
    ("raises the claim's odds", "no subject"),
    ("given that shop takes in all such work, the claim's odds fall", None),  # repaired
    ("the record raises the claim's odds", None),
    ("such a gathering weakly raises the odds", None),
]


def test_every_effect_clause_gets_its_problem_or_none():
    wrong = {}
    for clause, problem in EFFECT_CLAUSES:
        p = reasons.effect_clause_problem(clause)
        if not ((p is None) if problem is None else (p is not None and problem in p)):
            wrong[clause] = (p, problem)
    assert not wrong, wrong


def test_model_vocabulary_and_repeated_endings_and_closings():
    v = qc.model_vocabulary({"n19/evidence": "a prior gathering", "n1": "a plain fact"})
    assert [(w["item"], w["words"]) for w in v] == [("n19/evidence", ["prior"])]
    clauses = {f"e{i}": f"clause {i} mildly raising those odds" for i in range(5)}
    clauses.update({f"f{i}": f"clause by route {w}" for i, w in
                    enumerate(("one", "two", "three", "four", "five"))})
    (w,) = qc.repeated_endings(clauses, "relation clauses")
    assert w["ending"] == "those odds" and len(w["items"]) == 5
    blurbs = {f"n{i}": f"keepers do this rarely; this is unlikely at stage {i}" for i in range(5)}
    blurbs["n9"] = "an even chance, by most accounts"
    (c,) = qc.repeated_closings(blurbs, "blurbs")
    assert c["opening"] == "this" and len(c["items"]) == 5
    assert qc.repeated_closings({"a": "x; this", "b": "y; this"}, "blurbs") == []   # too few



def test_model_vocabulary_spares_edge_in_its_ordinary_senses():
    """s145 opus-20-oct review: "shelf edge" is geography, not the model's
    vocabulary."""
    from nl_wrapper import qc
    texts = {"a": "Flares were seen seaward of the shelf edge.",
             "b": "She lay at the edge of the reef, by the water's edge.",
             "c": "The edge from the slump to the asking price is strong.",
             "d": "A prior survey found nothing."}
    got = {f["item"]: f["words"] for f in qc.model_vocabulary(texts)}
    assert got == {"c": ["edge"], "d": ["prior"]}


def test_shipped_warnings_survive_the_slim_pass1():
    """pass-1 holds counts by default (2026-11-02), so a zero-call check's
    warnings on the SHIPPED text live in `final["warnings"]` — the s437
    review read them there; the first reading's are counted only."""
    from nl_wrapper.stage2 import structure_qc_report
    flat = {"blurb_variety": {"checked": 3, "failures": [{"kind": "named_source"}],
                              "remaining": [], "warnings": [{"kind": "shared_phrase"}],
                              "warnings_pass1": [{"kind": "shared_phrase"}, {"kind": "x"}]}}
    q = structure_qc_report(flat)
    assert q["final"]["warnings"] == {"blurb_variety": [{"kind": "shared_phrase"}]}
    assert q["pass-1"]["blurb_variety"] == {"checked": 3, "failed_first": 1,
                                            "left_at_end": 0, "warnings_first": 2}
    assert structure_qc_report(flat, pass1_records=True)["pass-1"]["blurb_variety"] == \
        flat["blurb_variety"]
