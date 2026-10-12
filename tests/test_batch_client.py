"""Offline checks for batch_client.BatchLLMClient (no API): aggregation of
concurrent calls into one batch, schema validation + retry-once semantics,
usage/cost accounting at batch rates, and the full decoration pipeline run
through the batch client via an injected fake transport."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nl_wrapper import pipeline
from nl_wrapper.batch_client import BatchLLMClient, schema_dict
from nl_wrapper.schemas import TopicCore

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


class FakeTransport:
    """answer(item) -> result record; every submit is recorded."""

    def __init__(self, answer):
        self.answer = answer
        self.submits = []
        self._batches = {}

    def submit(self, items):
        bid = f"b{len(self.submits)}"
        self.submits.append(list(items))
        self._batches[bid] = list(items)
        return bid

    def poll(self, bid):
        return {i.custom_id: self.answer(i) for i in self._batches[bid]}


def _ok(text, tin=100, tout=50):
    return {"ok": True, "text": text, "error": None, "in": tin, "out": tout}


def _client(answer, **kw):
    return BatchLLMClient(provider="groq", model="openai/gpt-oss-120b",
                          transport=FakeTransport(answer), linger=0.05,
                          poll_interval=0.01, **kw)


def test_coalescing_and_accounting():
    c = _client(lambda item: _ok(
        TopicCore(hypothesis=f"claim {item.custom_id}", world="w",
                  tone="t").model_dump_json()))
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(c.structured, kind="topic", schema=TopicCore,
                          system="s", user=f"u{i}") for i in range(8)]
        outs = [f.result() for f in futs]
    assert len(c.transport.submits) == 1, "8 concurrent calls != 1 batch"
    assert len(c.transport.submits[0]) == 8
    assert all(isinstance(o, TopicCore) for o in outs)
    assert len({o.hypothesis for o in outs}) == 8   # routed by custom_id
    u = c.usage_total()
    assert u["calls"] == 8 and u["in"] == 800 and u["out"] == 400
    # gpt-oss rates (0.15, 0.60) $/MTok, halved for batch
    expect = 8 * (100 * 0.15 + 50 * 0.60) / 1e6 * 0.5
    assert abs(u["cost"] - expect) < 1e-12, (u["cost"], expect)


def test_retry_once_then_error():
    seen = {}

    def answer(item):
        n = seen[item.custom_id] = seen.get(item.custom_id, 0) + 1
        if "flaky" in item.user and n == 1:
            return {"ok": False, "text": None, "error": "transient",
                    "in": 10, "out": 0}
        if "dead" in item.user:
            return {"ok": False, "text": None, "error": "permanent",
                    "in": 10, "out": 0}
        return _ok(TopicCore(hypothesis="r", world="w",
                             tone="t").model_dump_json())

    c = _client(answer)
    out = c.structured(kind="topic", schema=TopicCore, system="s",
                       user="flaky one")
    assert out.hypothesis == "r"
    assert len(c.transport.submits) == 2        # original + retry batch
    try:
        c.structured(kind="topic", schema=TopicCore, system="s",
                     user="dead one")
        raise AssertionError("second failure should raise")
    except RuntimeError as e:
        assert "failed twice" in str(e)


def test_schema_validation_failure_retries():
    calls = {"n": 0}

    def answer(item):
        calls["n"] += 1
        if calls["n"] == 1:
            return _ok("{\"not\": \"the schema\"}")   # valid JSON, wrong shape
        return _ok(TopicCore(hypothesis="r", world="w",
                             tone="t").model_dump_json())

    c = _client(answer)
    out = c.structured(kind="topic", schema=TopicCore, system="s", user="u")
    assert out.hypothesis == "r" and calls["n"] == 2


def test_schema_dict_strictness():
    s = schema_dict(TopicCore)
    assert s["additionalProperties"] is False
    from nl_wrapper.schemas import ChunkEdgeFactors
    s2 = schema_dict(ChunkEdgeFactors)
    assert s2["additionalProperties"] is False
    assert all(d.get("additionalProperties") is False
               for d in s2.get("$defs", {}).values())


def test_pipeline_e2e_through_batch_client():
    """The whole decoration pipeline through the batch client: the fake
    transport answers with the oracle mock's output serialized to JSON, so
    the real parse/validate path runs on every item."""
    mock = pipeline.oracle_mock(GRAPH)

    def answer(item):
        out = mock(kind=item.kind, schema=item.schema, system=item.system,
                   user=item.user)
        text = out.model_dump_json() if item.schema is not None else out
        return _ok(text)

    c = _client(answer)
    assert c.batched
    res = pipeline.run(c, GRAPH, log=lambda *a, **k: None)
    qc_rep = res["qc"]
    for gate in ("negation", "dangling", "verdict", "coparent_gate",
                 "edge_gate"):
        assert (gate in qc_rep["pass-1"]
                and qc_rep["pass-1"][gate]["failures"] == []), gate
    assert any("relation_reason" in e for e in res["gold"]["edges"])
    assert any("credence_reason" in n for n in res["gold"]["nodes"])
    assert c.usage_total()["cost"] > 0


def test_per_call_csv_log_and_context():
    """Batch calls land in the log_path CSV — full prompt, raw result text,
    tokens/cost, and the stage/round context captured at ENQUEUE time."""
    import csv
    import os
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "llm_log.csv")
    c = _client(lambda item: _ok(
        TopicCore(hypothesis=f"claim {item.custom_id}", world="w",
                  tone="t").model_dump_json()), log_path=path)
    c.set_context("decorate:2-coparent-gate")
    c.structured(kind="topic", schema=TopicCore, system="sys-text",
                 user="user-text")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1, rows
    r = rows[0]
    assert r["kind"] == "topic" and r["mode"] == "batch"
    assert r["context"] == "decorate:2-coparent-gate"
    assert r["system"] == "sys-text" and r["user"] == "user-text"
    assert "claim" in r["output"] and float(r["cost"]) > 0
    # a failing item logs a batch-failed row per attempt
    c2 = _client(lambda item: {"ok": False, "text": None,
                               "error": "boom", "in": 1, "out": 0},
                 log_path=path)
    try:
        c2.structured(kind="topic", schema=TopicCore, system="s", user="u")
    except RuntimeError:
        pass
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fails = [r for r in rows if r["mode"] == "batch-failed"]
    assert len(fails) == 2 and "boom" in fails[0]["output"], rows


if __name__ == "__main__":
    test_coalescing_and_accounting()
    test_retry_once_then_error()
    test_schema_validation_failure_retries()
    test_schema_dict_strictness()
    test_pipeline_e2e_through_batch_client()
    test_per_call_csv_log_and_context()
    print("ALL BATCH CLIENT TESTS PASSED")
