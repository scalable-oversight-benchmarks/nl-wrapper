"""Per-task model routing: DEFAULT_MODELS distribution, ModelRouter
dispatch by call kind, spec sharing, usage aggregation, and run(models=)
wiring. Offline."""
import json

import pytest

from nl_wrapper import pipeline
from nl_wrapper.client import (
    DEFAULT_MODELS,
    TASK_KINDS,
    LLMClient,
    ModelRouter,
)

# the hypothesis has TWO parents so the co-parent gate has a multi-parent target to run on
GRAPH = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4,
             "desc": ""},
            {"id": "node-2", "credence": 0.3,
             "desc": ""},
            {"id": "node-3", "credence": 0.6,
             "desc": ""}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "lr": 3.0},
                   {"id": "e2", "source": "node-2", "target": "node-1",
                    "lr": 2.0},
                   {"id": "e3", "source": "node-3", "target": "hypothesis",
                    "lr": 4.0}]}


def _tracking(base, seen):
    def stub(kind, schema, system, user):
        seen.append(kind)
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def test_default_distribution():
    """The production default (2026-10-16): Opus 5 for every call (no
    separate restatement judge), stage-1 kinds at high effort, everything
    else at the client default (medium)."""
    assert DEFAULT_MODELS == {"default": "anthropic/claude-opus-5"}
    from nl_wrapper.client import PROVIDERS
    assert PROVIDERS["anthropic"]["default_model"] == "claude-opus-5"
    from nl_wrapper.client import KIND_EFFORT, effort_for
    assert KIND_EFFORT == {"topic": "high", "branches": "high",
                           "subtopic_audit": "high",
                           "annotate_edges_uc": "high"}
    assert effort_for("topic") == "high"
    assert effort_for("branches") == "high"
    assert effort_for("subtopic_audit") == "high"
    assert effort_for("annotate_edges_uc") == "high"
    assert effort_for("annotate_edges") == "medium"
    assert effort_for("qc_coparents", "low") == "low"


def test_kind_effort_reaches_reasoning_kwargs(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    c = LLMClient(mock=lambda **k: "x", provider="anthropic",
                  model="claude-opus-5")
    assert c._reasoning_kwargs("branches")["output_config"] == \
        {"effort": "high"}
    assert c._reasoning_kwargs("qc_factors")["output_config"] == \
        {"effort": "medium"}
    assert c._reasoning_kwargs()["output_config"] == {"effort": "medium"}


def test_router_builds_clients_from_specs(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    base = LLMClient(mock=lambda **k: "x")
    legacy = {"default": "groq/openai/gpt-oss-120b",
              "restatement_gate": "anthropic/claude-sonnet-5"}
    r = ModelRouter(base, legacy)
    c = r._client("qc_restatement")
    assert (c.provider, c.model) == ("anthropic", "claude-sonnet-5")
    d = r._client("qc_factors")
    assert (d.provider, d.model) == ("groq", "openai/gpt-oss-120b")
    # unrouted kinds (unknown ones included) go to the default client
    assert r._client("no_such_kind") is d and r._client("annotate") is d
    # identical specs share ONE client instance
    r2 = ModelRouter(base, {"default": "groq/openai/gpt-oss-120b",
                            "edge_gate": "groq/openai/gpt-oss-120b"})
    assert r2._client("qc_factors") is r2._client("annotate")
    # spec-built clients inherit the base client's settings
    base2 = LLMClient(mock=lambda **k: "x", effort="high",
                      prompt_cache=False)
    r3 = ModelRouter(base2, {"edge_gate": "groq/openai/gpt-oss-120b"})
    c3 = r3._client("qc_factors")
    assert c3.effort == "high" and c3.prompt_cache is False


def test_router_rejects_unknown_task():
    base = LLMClient(mock=lambda **k: "x")
    with pytest.raises(ValueError, match="unknown task"):
        ModelRouter(base, {"restatement": "groq/x"})


def test_run_routes_gates_to_override_clients():
    """run(models=...) sends each task's calls to its own client and no
    other; usage aggregates across the fleet."""
    base_seen, ov_seen = [], []
    oracle = pipeline.oracle_mock(GRAPH)
    base = LLMClient(mock=_tracking(oracle, base_seen))
    override = LLMClient(mock=_tracking(oracle, ov_seen))
    res = pipeline.run(base, GRAPH,
                       models={"edge_gate": override,
                               "coparent_gate": override},
                       log=lambda *a, **k: None)
    assert set(ov_seen) == {"qc_factors", "qc_coparents"}
    assert not {"qc_factors", "qc_coparents"} & set(base_seen)
    assert {"annotate_edges", "prior_blurbs"} <= set(base_seen)
    # aggregate usage covers both clients; per-model split exposed
    total = base.usage_total()["calls"] + override.usage_total()["calls"]
    assert res["usage"]["calls"] == total
    assert sum(u["calls"] for u in res["usage"]["by_model"].values()) \
        == total


def test_restatement_goes_elsewhere_only_through_routing():
    """No separate judge client: a different model for the restatement
    check is a `models` entry like any other task."""
    ov_seen = []
    oracle = pipeline.oracle_mock(GRAPH)
    override = LLMClient(mock=_tracking(oracle, ov_seen))
    pipeline.run(LLMClient(mock=oracle), GRAPH,
                 models={"restatement_gate": override},
                 log=lambda *a, **k: None)
    assert set(ov_seen) == {"qc_restatement"}
    import inspect
    assert "judge_client" not in inspect.signature(pipeline.run).parameters


def test_task_kinds_cover_all_decoration_kinds():
    """Every decoration-path call kind is claimable by some task name."""
    covered = {k for kinds in TASK_KINDS.values() for k in kinds}
    assert {"topic", "branches", "annotate_edges", "annotate_edges_uc",
            "annotate_repair", "edge_reasons",
            "prior_blurbs", "qc_factors", "qc_coparents", "qc_observation",
            "qc_restatement"} <= covered
    # every judge kind the package calls is routable (a missing one would
    # silently fall through to the default client)
    import re
    from pathlib import Path
    src = "\n".join(f.read_text() for f in
                    (Path(__file__).resolve().parent.parent / "nl_wrapper").glob("*.py"))
    judge_kinds = set(re.findall(r'kind="(qc_\w+)"', src))
    assert "qc_constituent" in judge_kinds
    assert judge_kinds <= covered, judge_kinds - covered


def test_cli_models_json_parses():
    spec = json.loads('{"coparent_gate": "anthropic/claude-sonnet-5"}')
    assert spec["coparent_gate"].partition("/")[2] == "claude-sonnet-5"


def test_cli_defaults_follow_default_models():
    """The CLI's --provider/--model defaults are DEFAULT_MODELS["default"]
    (not just its provider); there is no separate judge."""
    assert (pipeline._DEF_PROVIDER, pipeline._DEF_MODEL) == \
        ("anthropic", "claude-opus-5")
    assert not hasattr(pipeline, "_DEF_JUDGE_MODEL")



def test_cache_warmup_holds_a_prompt_until_its_first_call_finishes():
    """The first call for a (model, system) pair runs alone; same-pair calls
    wait for it, other prompts never do, and a failed first call releases
    the waiters all the same."""
    import threading
    import time

    from nl_wrapper.client import cache_warmup
    order, release = [], threading.Event()

    def first():
        with cache_warmup("m", "warmup-test-A"):
            order.append("first")
            release.wait(5)
            order.append("first done")

    def same():
        with cache_warmup("m", "warmup-test-A"):
            order.append("same")

    def other():
        with cache_warmup("m", "warmup-test-B"):
            order.append("other")

    t1 = threading.Thread(target=first)
    t1.start()
    while not order:
        time.sleep(0.01)
    t2, t3 = threading.Thread(target=same), threading.Thread(target=other)
    t2.start()
    t3.start()
    t3.join(5)
    assert "other" in order and "same" not in order
    release.set()
    t1.join(5)
    t2.join(5)
    assert order.index("same") > order.index("first done")

    with pytest.raises(RuntimeError):
        with cache_warmup("m", "warmup-test-C"):
            raise RuntimeError("first call failed")
    with cache_warmup("m", "warmup-test-C"):          # released, no wait
        pass


def test_a_call_held_for_the_cache_waits_without_a_slot():
    """`_Slots`: with two slots, a call waiting for its prompt's first call
    does not take the second slot — a call on another prompt runs while
    the first is still in flight."""
    import threading
    import time

    from nl_wrapper.client import cache_warmup
    from nl_wrapper.decoration import _Slots
    order, release = [], threading.Event()

    class _C:
        def structured(self, *, kind, schema, system, user):
            with cache_warmup("m", system):
                order.append(user)
                if user == "first":
                    release.wait(5)
                    order.append("first done")
            return None

    s = _Slots(_C(), 2)
    def call(u, sysp):
        return threading.Thread(target=lambda: s.structured(
            kind="k", schema=None, system=sysp, user=u))
    t1 = call("first", "slots-test-A")
    t1.start()
    while not order:
        time.sleep(0.01)
    t2 = call("same", "slots-test-A")
    t2.start()
    time.sleep(0.05)                     # "same" is now waiting for "first"
    t3 = call("other", "slots-test-B")
    t3.start()
    t3.join(2)
    assert "other" in order and "first done" not in order
    release.set()
    for th in (t1, t2):
        th.join(5)
    assert order.index("same") > order.index("first done")
