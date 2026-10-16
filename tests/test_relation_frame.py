"""The relation-frame invariant: every STORED relation reads
"Should the cause hold, {if_true}. Should it not, {if_false}." A relation
in any other shape — e.g. the retired 0.x "{mechanism}. That said,
{exception}." — is dropped at every decoration store site (the edge counts
as unreasoned and is regenerated), and `describe.enrich` refuses one.
Offline (oracle mock)."""
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from nl_wrapper import (
    annotate,
    describe,
    pipeline,
    qc,
    reasons,
    schemas,
    topic_select,
)
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import Decoration

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())
OLD = ("The arrangement steadily brings the outcome about. That said, a "
       "determined rival can still hold it off.")
FRAMED = reasons.assemble_factor_relation(
    "the outcome's odds rise sharply through the arrangement",
    "they fall back to their ordinary level")


def _recording(kinds, prompts=None):
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        kinds.append(kind)
        if prompts is not None:
            prompts.append((kind, user))
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def _edge_pairs(user):
    import re
    tail = user.split("Causal links", 1)[1]
    return list(zip(re.findall(r"- source (\S+) ", tail),
                    re.findall(r"target (\S+) ", tail)))


def _gold_relations(res):
    return {(e["source"], e["target"]): e.get("relation_reason")
            for e in res["gold"]["edges"]}


# ── the helper ──────────────────────────────────────────────────────────────

def test_is_framed_relation():
    assert reasons.is_framed_relation(FRAMED)
    assert reasons.split_factor_relation(FRAMED) is not None
    assert not reasons.is_framed_relation(OLD)
    assert not reasons.is_framed_relation("")
    assert not reasons.is_framed_relation(None)
    assert not reasons.is_framed_relation("Should the cause hold, it rises.")
    assert not reasons.is_framed_relation(
        "Should the cause hold, . Should it not, .")


# ── (a) no prompt or schema text carries the retired frame ──────────────────

def test_no_prompt_or_schema_text_carries_the_retired_frame():
    hits = []
    for mod in (reasons, annotate, qc, topic_select):
        for name, val in vars(mod).items():
            if isinstance(val, str) and "that said" in val.lower():
                hits.append(f"{mod.__name__}.{name}")
    n_models = 0
    for name, obj in vars(schemas).items():
        if not (inspect.isclass(obj) and issubclass(obj, BaseModel)
                and obj.__module__ == schemas.__name__):
            continue
        n_models += 1
        texts = [obj.__doc__ or ""]
        texts += [f.description or "" for f in obj.model_fields.values()]
        if any("that said" in t.lower() for t in texts):
            hits.append(f"schemas.{name}")
    assert n_models > 5                      # the scan actually saw the models
    assert hits == [], hits


# ── (b) preloaded / seeded old-shape relations are dropped and regenerated ──

def test_old_shape_annotation_seed_is_dropped_and_regenerated(monkeypatch):
    """An annotation-time seed in the retired shape never reaches the
    relation map: step 3 regenerates exactly that edge, in the frame."""
    real = annotate.annotate_chunk_with_edges
    poisoned = []

    def seeding(*a, **k):
        ann, rs = real(*a, **k)
        if rs and not poisoned:
            key = sorted(rs)[0]
            poisoned.append(key)
            rs = {**rs, key: OLD}
        return ann, rs

    monkeypatch.setattr(annotate, "annotate_chunk_with_edges", seeding)
    kinds, prompts = [], []
    res = pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                       log=lambda *a, **k: None)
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


def test_old_shape_checkpoint_relation_is_dropped_and_regenerated(tmp_path):
    """A resumed checkpoint carrying a relation in the retired shape: the
    text is dropped at preload and that edge alone regenerates."""
    ckpt = tmp_path / "decoration_checkpoint.json"
    pipeline.run(LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH,
                 checkpoint_path=str(ckpt), log=lambda *a, **k: None)
    data = json.loads(ckpt.read_text())
    key = sorted(data["relations"])[0]
    data["relations"][key] = OLD
    ckpt.write_text(json.dumps(data))
    kinds, prompts = [], []
    res = pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                       checkpoint_path=str(ckpt), resume=True,
                       log=lambda *a, **k: None)
    s, t = key.split("->", 1)
    regen = [_edge_pairs(u) for k, u in prompts if k == "edge_reasons"]
    assert regen == [[(s, t)]], regen
    rel = _gold_relations(res)
    assert reasons.is_framed_relation(rel[(s, t)])
    assert all(reasons.is_framed_relation(r) for r in rel.values())
    assert OLD not in json.loads(ckpt.read_text())["relations"].values()


# ── (c) an unframed relation from step 3 leaves the edge unreasoned ─────────

@pytest.mark.parametrize("qc_rounds", [1, 2])
def test_unframed_step3_relation_leaves_the_edge_unreasoned(monkeypatch,
                                                           qc_rounds):
    """A regression that makes step 3 emit the retired shape (here: the
    generator itself is stubbed to) stores nothing: the edge is reported
    unreasoned, each text repair round retries it, and the gold edge carries no
    relation_reason."""
    real = annotate.annotate_chunk_with_edges
    dropped = []

    def seeding(*a, **k):                # leave one edge for step 3
        ann, rs = real(*a, **k)
        if rs and not dropped:
            key = sorted(rs)[0]
            dropped.append(key)
            rs = {k2: v for k2, v in rs.items() if k2 != key}
        return ann, rs

    calls = []

    def old_generator(client, graph, chunk, glossary, topic, *, only=None,
                      **_kw):
        calls.append(set(only or ()))
        return {k: OLD for k in only or ()}

    monkeypatch.setattr(annotate, "annotate_chunk_with_edges", seeding)
    monkeypatch.setattr(reasons, "edge_reasons_chunk", old_generator)
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH,
                       qc_rounds=qc_rounds, log=lambda *a, **k: None)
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


def test_unframed_regen_removes_the_old_relation(monkeypatch):
    """`regen_reasons`: an unframed rewrite is a failed generation — the
    edge's previous text goes too, so the edge is unreasoned."""
    key, other = ("a", "b"), ("c", "d")
    d = SimpleNamespace(relations={key: FRAMED, other: FRAMED}, gen_errors=[],
                        lines=[], by_id={"c1": {}}, graph={}, glossary={},
                        topic=None, client=None, emap={}, narr={}, owner={},
                        case_block=lambda **_k: "")
    d.framed = lambda r, desc: Decoration.framed(d, r, desc)
    d.write_relations = lambda *a, **k: Decoration.write_relations(d, *a, **k)
    d.try_ = lambda desc, fn, default=None: Decoration.try_(d, desc, fn, default)
    monkeypatch.setattr(reasons, "edge_reasons_chunk",
                        lambda *a, only=None, **k: {key: OLD})
    Decoration.regen_reasons(d, {"c1": []}, {"c1": {key}})
    assert key not in d.relations and d.relations[other] == FRAMED
    assert d.gen_errors and "a->b" in d.gen_errors[0]["error"]


def test_revert_never_stores_an_unframed_baseline():
    key = ("a", "b")
    d = SimpleNamespace(relations={key: FRAMED}, gen_errors=[], lines=[])
    d.framed = lambda r, desc: Decoration.framed(d, r, desc)
    Decoration._set_text(d, ("reason", key), OLD)
    assert key not in d.relations and d.gen_errors
    Decoration._set_text(d, ("reason", key), FRAMED)
    assert d.relations[key] == FRAMED


# ── (d) enrich refuses an unframed relation ─────────────────────────────────

def test_enrich_refuses_an_unframed_relation():
    e = GRAPH["edges"][0]
    key = (e["source"], e["target"])
    gold = describe.enrich(GRAPH, relations={key: FRAMED})
    edge = next(x for x in gold["edges"]
                if (x["source"], x["target"]) == key)
    assert edge["relation_reason"] == FRAMED
    with pytest.raises(ValueError, match=f"{key[0]}->{key[1]}"):
        describe.enrich(GRAPH, relations={key: OLD})


# ── (e) inference language never reaches storage unchallenged ───────────────

def test_inference_language_is_rewritten_before_storage(monkeypatch):
    """`write_relations` screens every new relation before it is stored: a
    text that argues from the cause ("means that") is rewritten once with
    the phrase quoted; clean texts are kept from the first call."""
    key, other = ("a", "b"), ("c", "d")
    arguing = reasons.assemble_factor_relation(
        "the booking means that the line is opened", "it stays shut")
    calls = []

    def writer(client, graph, chunk, gl, topic, *, only=None, feedback=None,
               case_block=None):
        calls.append((set(only), feedback))
        if len(calls) == 1:
            return {key: arguing, other: FRAMED}
        return {key: FRAMED}

    monkeypatch.setattr(reasons, "edge_reasons_chunk", writer)
    d = SimpleNamespace(graph={}, glossary={}, topic=None, client=None,
                        by_id={"c1": {}}, lines=[], emap={key: {}, other: {}},
                        narr={key: "a", other: "c"}, owner={"a": "c1", "c": "c1"},
                        must_read=lambda e: "", case_block=lambda **_k: "")
    got = Decoration.write_relations(d, "c1", {key, other}, feedback="fix x")
    assert got == {key: FRAMED, other: FRAMED}
    assert calls[1][0] == {key}                     # only the arguing edge
    assert "'means that'" in calls[1][1] and calls[1][1].startswith("fix x")
    assert any("rewritten before storage" in ln for ln in d.lines)
