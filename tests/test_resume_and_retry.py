"""API-error safeguards: retry/backoff, the global concurrency cap, and
decoration checkpoint/resume. Offline."""
import json
import threading
import time
from pathlib import Path

from nl_wrapper import pipeline, util
from nl_wrapper.client import LLMClient

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


class _Flaky(Exception):
    def __init__(self, msg="", status_code=None):
        super().__init__(msg)
        if status_code is not None:
            self.status_code = status_code


def test_retryable_error_detection():
    assert util.is_retryable_error(_Flaky(status_code=429))
    assert util.is_retryable_error(_Flaky(status_code=529))
    assert util.is_retryable_error(_Flaky("Rate limit exceeded"))
    assert util.is_retryable_error(_Flaky("Connection reset by peer"))
    assert util.is_retryable_error(_Flaky("request timed out"))
    assert not util.is_retryable_error(_Flaky("invalid api key"))
    assert not util.is_retryable_error(ValueError("bad schema"))


def test_call_with_retries_backoff_then_success():
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise _Flaky("overloaded", status_code=529)
        return "ok"

    delays = []
    t0 = time.monotonic()
    out = util.call_with_retries(flaky, retries=5, base=0.01,
                                 on_retry=lambda a, d, e: delays.append(d))
    assert out == "ok" and len(attempts) == 3 and len(delays) == 2
    assert time.monotonic() - t0 < 2.0          # jittered but tiny base
    # exhausted budget: the last retryable error raises
    attempts.clear()
    try:
        util.call_with_retries(lambda: (_ for _ in ()).throw(
            _Flaky("x", status_code=429)), retries=1, base=0.01)
        raise AssertionError("should have raised")
    except _Flaky:
        pass
    # non-retryable: immediate, no sleeps
    try:
        util.call_with_retries(lambda: (_ for _ in ()).throw(
            ValueError("nope")), retries=5, base=10.0)
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_global_concurrency_cap_counts_actual_api_calls():
    """The cap lives at the CLIENT per API call (a pmap thunk can make
    several calls — votes, confirms, retries — so gating thunks
    undercounted): six concurrent structured() calls through a cap of 1
    must never overlap inside the provider call."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import PriorEstimate
    active, peak, lock = [0], [0], threading.Lock()

    class _Agent:
        def structured(self, user, schema, **kw):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.02)
            with lock:
                active[0] -= 1
            return PriorEstimate(probability=0.5)

        def get_total_cost(self):
            return 0.0

    c = LLMClient(mock=lambda **k: None)
    c._mock = None
    c._agent = lambda system: _Agent()
    old = util._global_sem
    util._global_sem = threading.BoundedSemaphore(1)
    try:
        out = util.pmap(
            {i: (lambda: c.structured(kind="qc_prior",
                                      schema=PriorEstimate,
                                      system="S", user="U"))
             for i in range(6)}, workers=6)
        assert len(out) == 6 and peak[0] == 1
    finally:
        util._global_sem = old


def test_checkpoint_resume_skips_generation(tmp_path):
    """Run once (checkpoint written at every stage), then resume with a
    client that FORBIDS generation calls: topic, annotation, reasons, and
    blurbs all come from the checkpoint; only judging re-runs. The resumed
    output is identical."""
    ckpt = str(tmp_path / "decoration_checkpoint.json")
    base = pipeline.oracle_mock(GRAPH)
    res1 = pipeline.run(LLMClient(mock=base), GRAPH, annotate_mode="waves",
                        checkpoint_path=ckpt, log=lambda *a, **k: None)
    data = json.loads(Path(ckpt).read_text())
    assert data["stage"] == "decorated" and data["lr_reasons"]

    def poisoned(kind, schema, system, user):
        assert kind not in ("topic", "branches", "plan", "annotate",
                            "edge_reasons", "prior_blurbs"), (
            f"resume regenerated {kind}")
        return base(kind=kind, schema=schema, system=system, user=user)

    res2 = pipeline.run(LLMClient(mock=poisoned), GRAPH, annotate_mode="waves",
                        checkpoint_path=ckpt, resume=True,
                        log=lambda *a, **k: None)
    assert res2["glossary"] == res1["glossary"]
    assert res2["hypothesis_negated"] == res1["hypothesis_negated"]
    r1 = {(e["source"], e["target"]): e.get("lr_reason")
          for e in res1["gold"]["edges"]}
    r2 = {(e["source"], e["target"]): e.get("lr_reason")
          for e in res2["gold"]["edges"]}
    assert r1 == r2


def test_stale_checkpoint_ignored(tmp_path):
    """A checkpoint from a different graph/chunking never resumes — the
    loader returns None and everything regenerates."""
    ckpt = tmp_path / "decoration_checkpoint.json"
    ckpt.write_text(json.dumps({"version": 1, "stage": "decorated",
                                "topic": {}, "negate_hypothesis": False,
                                "annotations": {"cX": {"theme": "t",
                                                       "propositions": {}}},
                                "lr_reasons": {}, "prior_reasons": {}}))
    kinds = []

    def counting(kind, schema, system, user):
        kinds.append(kind)
        return pipeline.oracle_mock(GRAPH)(kind=kind, schema=schema,
                                           system=system, user=user)

    res = pipeline.run(LLMClient(mock=counting), GRAPH, annotate_mode="waves",
                       checkpoint_path=str(ckpt), resume=True,
                       log=lambda *a, **k: None)
    assert "annotate" in kinds and "edge_reasons" in kinds   # regenerated
    assert res["glossary"]


def test_per_provider_cap_binds_only_its_provider():
    """NL_WRAPPER_MAX_CONCURRENCY_<PROVIDER>: a groq cap of 1 serializes
    groq calls while anthropic calls run unconstrained."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import PriorEstimate
    active, peak, lock = {}, {}, threading.Lock()

    def make_agent(tag):
        class _A:
            def structured(self, user, schema, **kw):
                with lock:
                    active[tag] = active.get(tag, 0) + 1
                    peak[tag] = max(peak.get(tag, 0), active[tag])
                time.sleep(0.02)
                with lock:
                    active[tag] -= 1
                return PriorEstimate(probability=0.5)

            def get_total_cost(self):
                return 0.0
        return _A()

    def client(provider):
        c = LLMClient(mock=lambda **k: None, provider=provider)
        c._mock = None
        c._agent = lambda system, p=provider: make_agent(p)
        return c

    g, a = client("groq"), client("anthropic")
    old = dict(util._provider_sems)
    util._provider_sems = {"GROQ": threading.BoundedSemaphore(1),
                           "ANTHROPIC": False}
    try:
        util.pmap(
            {i: (lambda c=(g if i % 2 else a): c.structured(
                kind="qc_prior", schema=PriorEstimate, system="S",
                user="U")) for i in range(8)}, workers=8)
        assert peak["groq"] == 1          # serialized by its cap
        assert peak["anthropic"] >= 2     # ran wide
    finally:
        util._provider_sems = old
