"""The text writers and their validation: annotation, repair salvage, the
relation frame and the edge templates.

Sections, one per former test file: test_annotate_combined.py,
test_annotate_salvage.py, test_relation_frame.py, test_edge_template.py."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from nl_wrapper import annotate, describe, pipeline, reasons
from nl_wrapper import calibration as C
from nl_wrapper import describe as D
from nl_wrapper.client import LLMClient
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock
from nl_wrapper.schemas import EdgeFactors, NodeAnnotationWithFactors, NodeProp, Topic
from nl_wrapper.stage1 import structure
from nl_wrapper.stage2 import Decoration


def _failures(cases, check):
    """Run `check(*args)` on every `(id, args)` case; map the id of each case
    whose check fails (an assertion, or a `pytest.raises` that saw nothing)
    to what went wrong."""
    bad = {}
    for cid, args in cases:
        try:
            check(*args)
        except (AssertionError, pytest.fail.Exception) as e:
            bad[cid] = str(e)
    return bad

# ── from test_annotate_combined.py ─────────────────────────────────────────────────
# Combined node+edge annotation (--annotate-edges), v6 contract:
# TOP-DOWN one node per call — every node a node feeds into is annotated
# before it — each call writing the node's proposition plus ALL its
# outgoing edge text; gate nodes ordered after the gated edge is
# fully written; cache-shaped user message (run-stable prefix + append-only
# case ledger + per-call tail); seeded reasons flow into step 3 via preload
# and are invalidated by proposition repairs. Offline.

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


N_DEFEAS = len(GRAPH["edges"])


def _recording(kinds, prompts=None, systems=None):
    base = oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        kinds.append(kind)
        if prompts is not None:
            prompts.append((kind, user))
        if systems is not None:
            systems.append((kind, system))
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


@pytest.fixture(scope="module")
def oracle_run():
    """One oracle run (no repairs) of the example graph, every call recorded:
    (kinds, (kind, user) prompts, (kind, system) systems, the result)."""
    kinds, prompts, systems = [], [], []
    res = pipeline.run(LLMClient(mock=_recording(kinds, prompts, systems)), GRAPH,
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    return kinds, prompts, systems, res


def test_combined_seeds_all_edge_reasons(oracle_run):
    """run() annotates every non-hypothesis node in exactly one
    `annotate_edges` call — the gate claim's included (stage 1 plans its
    strand, so no call names one) — writing its proposition and outgoing
    relations together; with the oracle (no repairs) NO separate
    edge-reason generation happens."""
    kinds, _, _, res = oracle_run
    assert kinds.count("annotate_edges") == len(GRAPH["nodes"]) - 1
    assert "annotate" not in kinds and "plan" not in kinds
    assert kinds.count("edge_reasons") == 0
    assert res["qc"]["final"]["unreasoned_edges"] == []
    gold_reasoned = [e for e in res["gold"]["edges"] if e.get("relation_reason")]
    assert len(gold_reasoned) == N_DEFEAS


def test_annotation_calls_are_cache_shaped_and_top_down(oracle_run):
    """The cache layout rule. Every call shares the byte-identical
    run-stable prefix (strand boundaries included), each call's ledger
    extends the previous call's, and the run-stable context (the ledger's
    rules, the strand map, the world) rides in the cached system prompt,
    never in the message.

    Top-down order: on the cause side targets before sources; each call's
    YOUR EDGES covers exactly the node's outgoing causal edges; the gate
    node comes after the gated edge's source and sees its written link."""
    _, prompts, systems, _ = oracle_run
    users = [u for k, u in prompts if k == "annotate_edges"
             and "PREVIOUS ATTEMPT" not in u]
    marker = "THE CASE SO FAR (in the order written):"
    prefixes = {u.split(marker, 1)[0] for u in users}
    assert len(prefixes) == 1, "run-stable prefix differs between calls"

    def ledger(u):
        body = u.split(marker, 1)[1].split("\nYOUR NODE — ", 1)[0]
        return [ln for ln in body.split("\n") if ln.strip()]
    lados = [ledger(u) for u in users]
    for a, b in zip(lados, lados[1:]):
        assert b[:len(a)] == a, "ledger is not append-only"
        assert len(b) > len(a)
    sys_ann = [s for k, s in systems if k == "annotate_edges"]
    assert all(annotate.CASE_RULES in s and "World: " in s and "STRAND MAP" not in s
               for s in sys_ann)
    assert not any("IMMUTABLE" in u or "STRAND MAP" in u or "World: " in u
                   for u in users)
    # top-down order
    users = [u for k, u in prompts if k == "annotate_edges"]
    seq = [u.split("YOUR NODE — ", 1)[1].split(" ", 1)[0] for u in users]
    pos = {n: i for i, n in enumerate(seq)}
    for e in GRAPH["edges"]:
        if e["source"] in pos and e["target"] in pos:
            assert pos[e["target"]] < pos[e["source"]], e["id"]
        # gate node after the gated edge's source
        gate_node = e.get("gate_id")
        if gate_node and gate_node in pos and e["source"] in pos:
            assert pos[e["source"]] < pos[gate_node], (e["id"], gate_node)
    # node-8 has two outgoing causal edges -> both in its one call
    u8 = users[pos["node-8"]]
    tail = u8.split("YOUR EDGES", 1)[1]
    assert "[node-8 -> node-6]" in tail and "[node-8 -> node-7]" in tail
    # a node's incoming edges are never asked at its own call
    u6 = users[pos["node-6"]]
    tail6 = u6.split("YOUR EDGES", 1)[1]
    assert "[node-7 -> node-6]" not in tail6
    assert "[node-6 -> hypothesis]" in tail6
    # a gate node's call carries the gated inference's written link text
    all_ann = [u for k, u in prompts if k == "annotate_edges"]
    gate_edges = {e["gate_id"]: e for e in GRAPH["edges"] if e.get("gate_id")}
    assert gate_edges, "example graph should carry a gate node"
    for gate_node, e in gate_edges.items():
        u = next(x for x in all_ann if f"YOUR NODE — {gate_node} " in x)
        assert "it GATES edge" in u
        assert f"- edge {e['id']} [" in u and "Relation:" in u


def test_repair_invalidates_seed_and_step3_regenerates():
    """A step-1 repair rewrites ONLY the flagged proposition (one repair
    call; every other claim ships byte-identical); the stale seeds for edges
    touching it are dropped and regenerated — and BOTH repair prompts
    (re-annotation and edge-reason regeneration) carry the case ledger,
    minus the text being rewritten."""
    base = oracle_mock(GRAPH)
    kinds, prompts = [], []
    state = {"injected": False}

    def stub(kind, schema, system, user):
        kinds.append(kind)
        prompts.append((kind, user))
        out = base(kind=kind, schema=schema, system=system, user=user)
        # first combined call for node-2: a dangling demonstrative that
        # the step-1 net flags, forcing a re-annotation (props only)
        if (kind == "annotate_edges" and not state["injected"]
                and "proposition for node-2 ONLY" in user):
            state["injected"] = True
            out = NodeAnnotationWithFactors(
                propositions=[NodeProp(
                    node_id="node-2",
                    proposition="those same records also list the tally "
                                "for the season")],
                reasons=out.reasons)
        return out

    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       log=lambda *a, **k: None, qc_pass1_records=True,
                       seed_topic=MOCK_TOPIC)
    assert res["qc"]["pass-1"]["dangling"]["failures"], "injection did not trigger"
    assert res["qc"]["pass-1"]["dangling"]["remaining"] == []
    assert kinds.count("edge_reasons") >= 1
    assert res["qc"]["final"]["unreasoned_edges"] == []
    # targeted: one repair call, for node-2 only; the other claims untouched
    reps = [u for k, u in prompts if k == "annotate_repair"]
    assert len(reps) == 1
    rep = reps[0]
    assert "Return a corrected proposition for node-2 ONLY" in rep
    for nid in ("node-1", "node-2", "node-3", "node-4", "node-5"):
        assert res["glossary"][nid] == f"claim {nid} holds"
    # repair-time full visibility: the repair prompt carries the case
    # ledger WITHOUT the node being rewritten (its layout:
    # test_repair_prompt_layout)...
    assert "THE CASE SO FAR" in rep and '- node-2: "' not in rep
    # ...and the edge-reason regeneration prompt carries it too
    regen = next(u for k, u in prompts if k == "edge_reasons")
    assert "THE CASE SO FAR" in regen and "Relation:" in regen
    # locality of seed invalidation: only edges TOUCHING node-2 regenerate
    for k, u in prompts:
        if k != "edge_reasons":
            continue
        tail = u.split("Causal links", 1)[1]
        pairs = list(zip(re.findall(r"- source (\S+) ", tail),
                         re.findall(r"target (\S+) ", tail)))
        assert pairs
        for s_, t_ in pairs:
            assert "node-2" in (s_, t_), (s_, t_)


def test_failed_pair_tolerated_prop_kept():
    """A reason pair that fails validation twice is absent from the
    result; the proposition still lands."""
    order = structure.claim_order(GRAPH)
    hyp_id, order = order[0], order[1:]
    topic = Topic(world="w", hypothesis="rc", branch_hints=[])
    base = oracle_mock(GRAPH)
    bad_edge = ("node-6", "hypothesis")

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "annotate_edges":
            out = NodeAnnotationWithFactors(
                propositions=out.propositions,
                reasons=[EdgeFactors(source=r.source, target=r.target,
                                     if_true="too short",
                                     if_false=r.if_false)
                         if (r.source, r.target) == bad_edge else r
                         for r in out.reasons])
        return out

    props, reasons = annotate.annotate_claims(
        LLMClient(mock=stub), GRAPH, order, topic, hypothesis="rc",
        hyp_id=hyp_id, case_props={hyp_id: "rc"})
    assert bad_edge not in reasons
    assert list(props) == order
    every = {(e["source"], e["target"]) for e in GRAPH["edges"]}
    assert set(reasons) == every - {bad_edge}


# ── from test_annotate_salvage.py ──────────────────────────────────────────────────
# QC repair of one node (`annotate.repair_node`): the repair prompt's
# layout, the exact-id rule, the retry with the deterministic error quoted
# back, and the failure modes. Offline.

HYP = structure.claim_order(GRAPH)[0]


NID = structure.claim_order(GRAPH)[-1]          # the last claim written


TOPIC = Topic(world="w", hypothesis="claim r", branch_hints=[])


CASE = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}


CASE[HYP] = "claim r"


def _out(nid, text):
    return NodeAnnotationWithFactors(
        propositions=[NodeProp(node_id=nid, proposition=text)], reasons=[])


def _repair(stub, **kw):
    return annotate.repair_node(
        LLMClient(mock=stub), GRAPH, NID, TOPIC,
        current=CASE[NID], feedback="- vague", case_props=CASE,
        hypothesis="claim r", **kw)


def test_repair_prompt_layout():
    """The repair call sees the whole case minus the node being rewritten,
    and a TARGETED REPAIR block quoting the current text and the finding;
    it asks for that node only."""
    calls = []

    def stub(kind, schema, system, user):
        calls.append((kind, system, user))
        return _out(NID, f"claim {NID} is freshly attested")

    assert _repair(stub) == f"claim {NID} is freshly attested"
    ((kind, system, user),) = calls
    assert kind == "annotate_repair"
    assert f'- {NID}: "' not in user            # being rewritten -> excluded
    other = next(n for n in CASE if n != NID and n != HYP)
    assert f'- {other}: "claim {other} holds"' in user   # rest visible
    assert "TARGETED REPAIR" in user and f'"{CASE[NID]}"' in user and "- vague" in user
    assert f"Return a corrected proposition for {NID} ONLY" in user
    assert system.startswith(annotate.combined_system_prompt())


def test_repair_retries_with_the_error_quoted_then_raises_after_its_budget():
    def check(first, kw, quoted):
        calls = []
        good = f"claim {NID} is attested by three separate registries kept in the town"

        def stub(kind, schema, system, user):
            calls.append(user)
            return _out(NID, first if len(calls) == 1 else good)

        assert _repair(stub, **kw) == good
        assert len(calls) == 2
        assert "YOUR PREVIOUS ATTEMPT was rejected" in calls[1]
        if quoted:
            assert quoted in calls[1]

    bad = _failures([
        ("a refused word", (f"the registry should reflect {NID}", {}, "'should'")),
        # word bounds reach the repair
        ("word bounds", ("too short", {"min_words": 10, "max_words": 30}, None)),
    ], check)
    assert not bad, bad

    def check_raises(case, message):
        other = next(n for n in CASE if n not in (NID, HYP))
        calls = []

        def stub(kind, schema, system, user):
            calls.append(user)
            if case == "bare_id":
                return _out(NID.replace("node-", ""), f"claim {NID} stands on record")
            return _out(NID, CASE[other])

        with pytest.raises(ValueError) as e:
            _repair(stub)
        assert NID in str(e.value) and message in str(e.value)
        assert len(calls) == 2

    bad = _failures([
        # a reply keyed to a bare numeric id is discarded, not normalized
        ("bare_id", ("bare_id", "EXACTLY this id")),
        # a verbatim copy of another claim's proposition
        ("duplicate", ("duplicate", "duplicates")),
    ], check_raises)
    assert not bad, bad


# ── from test_relation_frame.py ────────────────────────────────────────────────────
# The relation-frame invariant: every STORED relation reads
# "Should the cause hold, {if_true}. Should it not, {if_false}." A relation
# in any other shape — e.g. the retired 0.x "{mechanism}. That said,
# {exception}." — is dropped at every decoration store site (the edge counts
# as unreasoned and is regenerated), and `describe.enrich` refuses one.
# Offline (oracle mock).

OLD = ("The arrangement steadily brings the outcome about. That said, a "
       "determined rival can still hold it off.")


FRAMED = reasons.assemble_factor_relation(
    "the outcome's odds rise sharply through the arrangement",
    "they fall back to their ordinary level")


def _edge_pairs(user):
    import re
    tail = user.split("Causal links", 1)[1]
    return list(zip(re.findall(r"- source (\S+) ", tail),
                    re.findall(r"target (\S+) ", tail)))


def _gold_relations(res):
    return {(e["source"], e["target"]): e.get("relation_reason")
            for e in res["gold"]["edges"]}


def test_only_a_framed_relation_is_read_or_enriched():
    assert reasons.is_framed_relation(FRAMED)
    assert reasons.split_factor_relation(FRAMED) is not None
    assert reasons.split_factor_relation(
        reasons.assemble_factor_relation("odds climb", "odds sink")) == ("odds climb", "odds sink")
    assert not reasons.is_framed_relation(OLD)
    assert not reasons.is_framed_relation("")
    assert not reasons.is_framed_relation(None)
    assert not reasons.is_framed_relation("Should the cause hold, it rises.")
    assert not reasons.is_framed_relation(
        "Should the cause hold, . Should it not, .")
    # `describe.enrich` stores a framed relation and refuses any other
    e = GRAPH["edges"][0]
    key = (e["source"], e["target"])
    gold = describe.enrich(GRAPH, relations={key: FRAMED})
    edge = next(x for x in gold["edges"]
                if (x["source"], x["target"]) == key)
    assert edge["relation_reason"] == FRAMED
    with pytest.raises(ValueError, match=f"{key[0]}->{key[1]}"):
        describe.enrich(GRAPH, relations={key: OLD})


def _poison_seed(monkeypatch, tmp_path):
    """An annotation-time seed in the retired shape."""
    real = annotate.annotate_claims
    poisoned = []

    def seeding(*a, **k):
        ann, rs = real(*a, **k)
        if rs and not poisoned:
            key = sorted(rs)[0]
            poisoned.append(key)
            rs = {**rs, key: OLD}
        return ann, rs

    monkeypatch.setattr(annotate, "annotate_claims", seeding)
    return {}, poisoned


def _poison_checkpoint(monkeypatch, tmp_path):
    """A resumed checkpoint carrying a relation in the retired shape."""
    ckpt = tmp_path / "decoration_checkpoint.json"
    pipeline.run(LLMClient(mock=oracle_mock(GRAPH)), GRAPH,
                 checkpoint_path=str(ckpt), log=lambda *a, **k: None,
                 seed_topic=MOCK_TOPIC)
    data = json.loads(ckpt.read_text())
    key = sorted(data["relations"])[0]
    data["relations"][key] = OLD
    ckpt.write_text(json.dumps(data))
    return ({"checkpoint_path": str(ckpt), "resume": True},
            [tuple(key.split("->", 1))])


def test_old_shape_relation_is_dropped_and_regenerated(tmp_path):
    """A relation in the retired shape — an annotation-time seed, or one
    in a resumed checkpoint — never reaches the relation map: it is
    dropped at preload and step 3 regenerates exactly that edge, in the
    frame."""
    def check(poison, where):
        where.mkdir()
        with pytest.MonkeyPatch.context() as monkeypatch:
            kw, poisoned = poison(monkeypatch, where)
            kinds, prompts = [], []
            res = pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                               log=lambda *a, **k: None, **kw, seed_topic=MOCK_TOPIC)
        assert poisoned
        key = poisoned[0]
        regen = [_edge_pairs(u) for k, u in prompts if k == "edge_reasons"]
        assert regen == [[key]], regen            # only the poisoned edge
        rel = _gold_relations(res)
        assert all(reasons.is_framed_relation(r) for r in rel.values()), rel
        assert res["qc"]["final"]["unreasoned_edges"] == []
        errs = res["qc"]["generation_errors"]
        assert any(e["stage"] == "preloaded relations"
                   and f"{key[0]}->{key[1]}" in e["error"] for e in errs), errs
        if "checkpoint_path" in kw:
            ckpt = Path(kw["checkpoint_path"])
            assert OLD not in json.loads(ckpt.read_text())["relations"].values()

    bad = _failures([("seed", (_poison_seed, tmp_path / "seed")),
                     ("checkpoint", (_poison_checkpoint, tmp_path / "checkpoint"))], check)
    assert not bad, bad


def test_unframed_step3_relation_leaves_the_edge_unreasoned(monkeypatch):
    """A regression that makes step 3 emit the retired shape (here: the
    generator itself is stubbed to) stores nothing: the edge is reported
    unreasoned, each text repair round retries it, and the gold edge carries no
    relation_reason. (Two rounds: one retry per round is counted.)"""
    real = annotate.annotate_claims
    dropped = []

    def seeding(*a, **k):                # leave one edge for step 3
        ann, rs = real(*a, **k)
        if rs and not dropped:
            key = sorted(rs)[0]
            dropped.append(key)
            rs = {k2: v for k2, v in rs.items() if k2 != key}
        return ann, rs

    calls = []

    def old_generator(client, graph, nid, glossary, topic, *, only=None,
                      **_kw):
        calls.append(set(only or ()))
        return {k: OLD for k in only or ()}

    qc_rounds = 2
    monkeypatch.setattr(annotate, "annotate_claims", seeding)
    monkeypatch.setattr(reasons, "claim_relations", old_generator)
    res = pipeline.run(LLMClient(mock=oracle_mock(GRAPH)), GRAPH,
                       qc_rounds=qc_rounds, log=lambda *a, **k: None,
                       seed_topic=MOCK_TOPIC)
    key = dropped[0]
    assert calls and all(c == {key} for c in calls), calls
    # the generation, then one retry per text repair round
    assert len(calls) == qc_rounds + 1
    assert res["qc"]["final"]["unreasoned_edges"] == [f"{key[0]}->{key[1]}"]
    rel = _gold_relations(res)
    assert rel[key] is None
    assert all(reasons.is_framed_relation(r) for k, r in rel.items()
               if k != key)
    errs = res["qc"]["generation_errors"]
    assert sum(f"{key[0]}->{key[1]}" in e["error"] for e in errs) == qc_rounds + 1


def test_store_sites_never_keep_an_unframed_or_arguing_relation(monkeypatch):
    """Every site that stores a relation (only `decorate()` builds a real
    `Decoration`, so the sites run on a stand-in for the run's state):
    - `write_relations` screens every new relation before it is stored: a
      text that argues from the cause ("means that") is rewritten once with
      the phrase quoted; clean texts are kept from the first call;
    - `regen_texts` (the one regeneration path): an unframed rewrite is a
      failed generation — the edge's previous text goes too, so the edge is
      unreasoned;
    - `restore_text` (a revert) never stores an unframed baseline."""
    key, other = ("a", "b"), ("c", "d")
    d = SimpleNamespace(relations={key: FRAMED, other: FRAMED}, gen_errors=[], lines=[],
                        graph={}, glossary={}, topic=None, client=None,
                        emap={key: {}, other: {}}, narr={key: "a", other: "c"},
                        claims={"a", "b", "c", "d"}, must_read=lambda e: "",
                        case_block=lambda **_k: "", REGEN_LABELS=Decoration.REGEN_LABELS)
    for name in ("framed", "write_relations", "try_", "store_regen"):
        setattr(d, name, getattr(Decoration, name).__get__(d))
    # the inference-language screen before storage
    arguing = reasons.assemble_factor_relation(
        "the booking means that the line is opened", "it stays shut")
    calls = []

    def writer(client, graph, nid, gl, topic, *, only=None, feedback=None,
               case_block=None, previous=None):
        calls.append((set(only), feedback, previous))
        if len(calls) == 1:
            return {key: arguing, other: FRAMED}
        return {key: FRAMED}

    monkeypatch.setattr(reasons, "claim_relations", writer)
    got = d.write_relations("a", {key, other}, feedback="fix x")
    assert got == {key: FRAMED, other: FRAMED}
    assert calls[1][0] == {key}                     # only the arguing edge
    assert "“means that”" in calls[1][1] and calls[1][1].startswith("fix x")
    # the retry is shown the text it fixes (P15)
    assert calls[1][2] == {key: arguing}
    assert any("rewritten before storage" in ln for ln in d.lines)
    # an unframed regeneration
    monkeypatch.setattr(reasons, "claim_relations",
                        lambda *a, only=None, **k: {key: OLD})
    Decoration.regen_texts(d, {"reason": {"a": []}}, {"reason": {"a": {key}}}, parallel=False)
    assert key not in d.relations and d.relations[other] == FRAMED
    assert d.gen_errors and "a->b" in d.gen_errors[0]["error"]
    # a revert
    d.relations, d.gen_errors = {key: FRAMED}, []
    Decoration.restore_text(d, ("reason", key), OLD)
    assert key not in d.relations and d.gen_errors
    Decoration.restore_text(d, ("reason", key), FRAMED)
    assert d.relations[key] == FRAMED


# ── from test_edge_template.py ─────────────────────────────────────────────────────
# The deterministic edge / gate templates quote the target claim ONCE
# (the second half refers back to its odds) and carry band words only.

S, T, G = "“the levee is breached”", "“the lower town floods”", "“the pumps are running”"


# (up, down) per case: promoting, inhibiting, mixed with an unchanged half
# either way round, and no bearing.
CASES = {
    "promoting": (3.0, 0.5),
    "inhibiting": (0.5, 2.0),
    "mixed_up_unchanged": (2.5, 1.0),
    "mixed_unchanged_down": (1.0, 0.4),
    "no_bearing": (1.0, 1.0),
}


def test_every_template_quotes_its_target_once():
    def check(family, case):
        up, down = CASES.get(case, (None, None))
        if family == "factor":
            text, cause = D.factor_template(up, down, S, T), S
        elif family == "gate":
            gate = {"node": "g7", "up": up, "down": down, "effect": "weakened"}
            text, cause = D.gate_template(gate, G, S, T), G
        else:
            text, cause = D.gate_template({"node": "g7", "effect": "removed"}, G, S, T), S
            assert "unchanged" in text
        assert text.count(T) == 1 and text.count(cause) == 1, text
        assert not re.search(r"\d", text), text

    rows = [*[("factor", c) for c in CASES], *[("gate", c) for c in CASES],
            ("removed_gate", None)]
    bad = _failures([(f"{fam}/{case}", (fam, case)) for fam, case in rows], check)
    assert not bad, bad
    # the one wording the goldens hold no instance of: an unchanged "if true"
    # half with a moving "if false" half
    _, w = C.factor_to_phrase(0.4)
    assert D.factor_template(1.0, 0.4, S, T) == (
        f"Taking {S}: should it turn out true, the odds of {T} would be "
        f"unchanged; should it turn out false, they would fall by a {w} factor.")


def test_the_text_writers_layout_and_inputs():
    """G9 (D-98..D-100): the link-text writer's World line ends its system
    prompt and its ledger has the relation header; the gate writer sees
    its link's text and the change by its name; the starting-credence
    writer sees the other texts without the claims they quote, and a text
    over 40 words is re-asked."""
    from nl_wrapper.schemas import (
        BlurbList,
        EdgeFactorList,
        GateText,
        GateTextList,
        NodeBlurb,
    )
    g = {"nodes": [{"id": "a", "credence": 0.4}, {"id": "b", "credence": 0.3},
                   {"id": "c", "credence": 0.5}],
         "edges": [{"source": "a", "target": "b", "up": 3.0, "down": 1 / 3.0}],
         "gates": [{"node": "c", "source": "a", "target": "b", "up": 1.0,
                    "down": 1.0, "effect": "removed"}]}
    gl = {"a": "claim a holds", "b": "claim b holds", "c": "claim c holds"}
    topic = SimpleNamespace(world="a river kingdom")
    seen = {}

    def stub(kind, schema, system, user):
        seen.setdefault(kind, []).append((system, user))
        if kind == "edge_reasons":
            return EdgeFactorList(reasons=[EdgeFactors(
                source="a", target="b",
                if_true="the cause lifts the outcome's odds moderately here",
                if_false="its absence lowers the outcome's odds moderately in turn")])
        if kind == "gate_texts":
            return GateTextList(gates=[GateText(
                gate="c", source="a", target="b",
                if_true="the outcome's odds stay where they are for now",
                if_false="the outcome's odds stay where they are all the same")])
        return BlurbList(blurbs=[NodeBlurb(node_id="b", blurb=" ".join(["this"] * 41))])

    c = LLMClient(mock=stub)
    block = annotate.render_case_block(g, {"a": gl["a"]}, header=reasons.RELATION_CASE_HEADER)
    reasons.claim_relations(c, g, structure.narrators(g)[("a", "b")], gl, topic,
                            case_block=block)
    system, user = seen["edge_reasons"][0]
    assert system.endswith("World: a river kingdom") and "World:" not in user
    assert user.startswith(reasons.RELATION_CASE_HEADER)
    reasons.claim_gate_texts(c, g, "c", gl, topic,
                             relations={("a", "b"): "Should the cause hold, x. Should it not, y."})
    user = seen["gate_texts"][0][1]
    assert "the link's own text: \"Should the cause hold, x." in user
    assert "(switched off)" in user and "(removed)" not in user
    reasons.claim_blurb(c, g, "b", gl, topic, internal=set(),
                        used=[reasons.fill_blurb("This kind of thing is rare, so it is "
                                                 "unlikely.", gl["a"])])
    user = seen["prior_blurbs"][0][1]
    assert "This kind of thing is rare" in user and gl["a"] not in user
    assert "41 words (want at most 30)" in seen["prior_blurbs"][1][1]


def test_every_text_writer_shows_the_text_it_is_told_to_fix():
    """P15 (D-119): under REVISION FEEDBACK each of the five text writers
    prints YOUR PREVIOUS TEXT — the flagged entry as it stands — then the
    lines under WHAT TO FIX; without a previous text the header asks the
    entry to meet its lines (MSG-09: never "a blind judge misread")."""
    from nl_wrapper.schemas import (
        BlurbList,
        ConstituentTextList,
        EdgeFactorList,
        EvidenceList,
        GateTextList,
    )
    g = {"nodes": [{"id": i, "credence": 0.4} for i in ("a", "b", "c", "w")],
         "edges": [{"source": "a", "target": "b", "up": 3.0, "down": 1 / 3.0}],
         "gates": [{"node": "c", "source": "a", "target": "b", "up": 1.0,
                    "down": 1.0, "effect": "removed"}],
         "conjunctions": [{"target": "w", "sources": ["a", "c"], "operator": "and"}],
         "evidence": {"b": {"p_if": 0.8, "factor": 3.0}}}
    gl = {i: f"claim {i} holds" for i in ("a", "b", "c", "w")}
    topic = SimpleNamespace(world="a river kingdom")
    seen = {}
    empty = {"edge_reasons": EdgeFactorList(reasons=[]), "gate_texts": GateTextList(gates=[]),
             "prior_blurbs": BlurbList(blurbs=[]), "evidence": EvidenceList(evidence=[]),
             "constituent_texts": ConstituentTextList(constituents=[])}

    def stub(kind, schema, system, user):
        seen.setdefault(kind, []).append(user)
        return empty[kind]
    c = LLMClient(mock=stub)
    fb = "- fix this"
    reasons.claim_relations(c, g, structure.narrators(g)[("a", "b")], gl, topic, feedback=fb,
                            previous={("a", "b"): reasons.assemble_factor_relation(
                                "the old true clause", "the old false clause")})
    reasons.claim_gate_texts(c, g, "c", gl, topic, feedback=fb, previous={
        ("c", "a", "b"): {"if_true": "old gate true", "if_false": "old gate false"}})
    reasons.claim_blurb(c, g, "b", gl, topic, internal=set(), feedback=fb,
                        previous=reasons.fill_blurb("This is unlikely, as of old.", gl["b"]))
    reasons.claim_evidence(c, g, "b", gl, topic, feedback=fb, previous={
        "source": "the old log", "observation": "the old log shows it", "effect": "old"})
    reasons.whole_constituent_texts(c, g, "w", gl, topic, feedback=fb,
                                    previous={("a", "w"): "the old part text"})
    want = {"edge_reasons": '  - link a -> b: if_true “the old true clause”; '
                            'if_false “the old false clause”',
            "gate_texts": '  - gate c on a -> b: if_true “old gate true”; '
                          'if_false “old gate false”',
            "prior_blurbs": '  - b: “This is unlikely, as of old”',
            "evidence": '  - b: source “the old log”; observation “the old log shows it”; '
                        'effect “old”',
            "constituent_texts": '  - part a of w: “the old part text”'}
    for kind, line in want.items():
        user = seen[kind][0]
        assert f"YOUR PREVIOUS TEXT\n{line}" in user, kind
        assert user.endswith("WHAT TO FIX\n- fix this") or "WHAT TO FIX\n- fix this\n" in user
        assert "a quality check flagged your previous entries" not in user
        # the retry names the entry it lacks (G9 MSG-18), never a bare "missing entry"
        assert "missing entry" not in seen[kind][1] and "('" not in seen[kind][1]
    reasons.claim_gate_texts(c, g, "c", gl, topic, feedback=fb)
    assert "YOUR PREVIOUS TEXT" not in seen["gate_texts"][2]
    assert "REVISION FEEDBACK — write each entry so it fixes exactly" in seen["gate_texts"][2]


def test_an_annotation_retry_keeps_a_kept_proposition_and_its_clauses_together():
    """G9 MSG-11: a proposition kept on the first attempt is shown and must
    come back unchanged; a refused one takes the clauses written for it
    with it."""
    g = {"nodes": [{"id": "a", "credence": 0.5}, {"id": "b", "credence": 0.5}],
         "edges": [{"source": "a", "target": "b", "up": 3.0, "down": 1 / 3.0}]}
    good = ("the cause lifts the outcome's odds moderately here",
            "its absence lowers the outcome's odds moderately in turn")
    users = []

    def run(first_prop, first_pair):
        users.clear()

        def stub(kind, schema, system, user):
            users.append(user)
            prop = first_prop if len(users) == 1 else "The harbour gate was closed at dusk"
            pair = first_pair if len(users) == 1 else good
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id="b", proposition=prop)],
                reasons=[EdgeFactors(source="a", target="b", if_true=pair[0],
                                     if_false=pair[1])])
        return annotate.annotate_claims(LLMClient(mock=stub), g, ["b"], TOPIC,
                                        case_props={"a": "The ferry ran on time"})
    props, rel = run("The mill wheel turned all night", ("too short", good[1]))
    assert props["b"] == "The mill wheel turned all night" and ("a", "b") in rel
    assert "Your proposition for b stands as written: “The mill wheel turned all night”" \
        in users[1]
    props, rel = run("The mill wheel should turn", good)    # refused: its clauses go too
    assert props["b"] == "The harbour gate was closed at dusk"
    assert "Return the whole output for this claim again" in users[1]


def test_a_definitions_whole_is_marked_for_its_starting_text_and_its_report():
    """D-223 (the single-graph test, 2026-11-13): a whole's starting text
    spoke of "strict terms few satisfy" and its report of "the steps a moot
    asks", so a judge who knew every part still held the whole open, and
    neither writer had been told its claim was a definition's whole. Both
    are told now, in their message, with the rule and the parts; a claim
    that is no whole gets no such line, and its causes are listed as
    before. Each writer's rules say what the whole's text may not add."""
    from nl_wrapper.schemas import BlurbList, EvidenceList
    g = {"nodes": [{"id": i, "credence": 0.4} for i in ("a", "b", "c", "w", "v")],
         "edges": [{"source": "a", "target": "b", "up": 3.0, "down": 1 / 3.0}],
         "conjunctions": [{"target": "w", "sources": ["a", "c"], "operator": "and"},
                          {"target": "v", "sources": ["a", "c"], "operator": "or"}],
         "evidence": {k: {"p_if": 0.8, "factor": 3.0} for k in ("b", "w")}}
    gl = {i: f"claim {i} holds" for i in ("a", "b", "c", "w", "v")}
    topic = SimpleNamespace(world="a river kingdom")
    seen = {}

    def stub(kind, schema, system, user):
        seen.setdefault(kind, []).append((system, user))
        return (BlurbList(blurbs=[]) if kind == "prior_blurbs"
                else EvidenceList(evidence=[]))
    c = LLMClient(mock=stub)
    internal = reasons.internal_ids(g)
    line = ("it is a DEFINITION'S WHOLE: it holds exactly when ALL of these parts hold, "
            'and needs nothing more: "claim a holds"; "claim c holds"')
    for nid in ("w", "v", "b"):
        seen.clear()
        reasons.claim_blurb(c, g, nid, gl, topic, internal=internal)
        system, user = seen["prior_blurbs"][0]
        assert "A DEFINITION'S WHOLE. When the message marks the claim" in system
        assert "DEFINITION'S WHOLE" not in system.split("Return the text keyed")[1]
        if nid == "w":
            assert line + " (the stance takes none of these as given)" in user
            assert "its listed causes" not in user
        elif nid == "v":
            assert "holds exactly when ANY ONE of these parts holds, and needs" in user
        else:
            assert "DEFINITION'S WHOLE" not in user and "its listed causes" in user
    for nid in ("w", "b"):
        seen.clear()
        reasons.claim_evidence(c, g, nid, gl, topic)
        system, user = seen["evidence"][0]
        assert "shows something that FOLLOWS once the whole holds" in system
        assert "never a step, test or condition" in system
        assert (line in user) is (nid == "w")
    assert reasons.whole_line(g, "b", gl) is None
