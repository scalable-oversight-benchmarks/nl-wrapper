"""Prompt-cache opt-in, the prime-then-fan-out pattern, and cache-friendly
prompt shapes (run-stable context in the system prompt). Offline."""
import threading
import time
from types import SimpleNamespace

from nl_wrapper import pipeline, reasons, util
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import ChunkBlurbs, NodeBlurb


def test_prompt_cache_requested_by_default():
    c = LLMClient(mock=lambda **k: "x")
    kw = c._reasoning_kwargs()
    assert kw.get("use_prompt_cache") is True
    c_off = LLMClient(mock=lambda **k: "x", prompt_cache=False)
    assert c_off._reasoning_kwargs().get("use_prompt_cache") is False
    g = LLMClient(mock=lambda **k: "x", provider="groq")
    assert g._reasoning_kwargs().get("use_prompt_cache") is True


def test_usage_total_carries_cache_fields():
    c = LLMClient(mock=lambda **k: "x")
    u = c.usage_total()
    assert "cache_write" in u and "cache_read" in u


def test_pmap_prime_runs_first_thunk_alone():
    """With prime=True the first thunk completes before any other starts —
    the cache-warming pattern."""
    started, lock = [], threading.Lock()
    first_done = threading.Event()

    def make(i):
        def task():
            with lock:
                started.append(i)
            if i == 0:
                time.sleep(0.05)
                first_done.set()
            else:
                # any non-primed thunk must observe the primed one finished
                assert first_done.is_set(), "fan-out started before prime"
            return i
        return task

    out = util.pmap({i: make(i) for i in range(5)}, workers=5, prime=True)
    assert out == {i: i for i in range(5)}
    assert started[0] == 0                    # insertion-order first thunk


def test_pmap_prime_single_item_and_empty():
    assert util.pmap({}, workers=4, prime=True) == {}
    assert util.pmap({"a": lambda: 1}, workers=4, prime=True) == {"a": 1}


def test_prior_blurb_stable_context_lives_in_system():
    """World/tone, the credibility ladder, and the internal-stance note are
    run-stable — they must sit in the SYSTEM prompt (one cacheable prefix
    shared by every serial call and regen), leaving only the per-call
    claims/used/feedback in the user message."""
    g = {"nodes": [{"id": "node-1", "ntype": "ordinary", "prior": 0.4},
                   {"id": "node-2", "ntype": "ordinary", "prior": 0.3}],
         "edges": []}
    gl = {"node-1": "claim node-1 holds", "node-2": "claim node-2 holds"}
    topic = SimpleNamespace(world="a river kingdom", tone="dry chronicle")
    calls = []

    def stub(kind, schema, system, user):
        calls.append((system, user))
        ids = [i for i in ("node-1", "node-2") if f"- {i} (" in user]
        return ChunkBlurbs(blurbs=[NodeBlurb(
            node_id=i, blurb=pipeline.mock_blurb(i, 0.4)) for i in ids])

    c = LLMClient(mock=stub)
    reasons.prior_blurbs_chunk(c, g, {"own": ["node-1"]}, gl, topic,
                               internal=set())
    reasons.prior_blurbs_chunk(c, g, {"own": ["node-2"]}, gl, topic,
                               internal=set(), used=["blurb one"],
                               feedback="- fix it")
    (s1, u1), (s2, u2) = calls
    assert s1 == s2                       # byte-identical cacheable prefix
    for marker in ("CREDIBILITY LADDER", "World: a river kingdom",
                   "pre-investigation stance"):
        assert marker in s1 and marker not in u1, marker
    assert u1.startswith("Claims needing blurbs")
    # per-call material stays in the user message
    assert "blurb one" in u2 and "fix it" in u2


def test_reason_prime_order_prefers_both_family_chunk():
    """The reason fan-out primes the prompt cache with its first thunk;
    support and attack edges use different system prompts, so a chunk
    carrying BOTH families must sort first."""
    emap = {("a", "t"): {"lr": 3.0}, ("b", "t"): {"lr": 0.2},
            ("c", "t"): {"lr": 2.0}, ("d", "t"): {"lr": 5.0}}
    todo = {"ck-1": {("a", "t")},                  # support only
            "ck-2": {("c", "t"), ("b", "t")},      # both families
            "ck-3": {("d", "t")}}                  # support only
    ordered = pipeline._reason_prime_order(todo, emap)
    assert next(iter(ordered)) == "ck-2"
    assert set(ordered) == set(todo)


def test_gate_runners_accept_prime_flag():
    """Prime-once support: runners take prime= and pass it to the fan-out
    (the pipeline primes each prompt family once per run; rechecks and
    verification reuse the warm entry)."""
    from nl_wrapper import qc
    from nl_wrapper.schemas import RestatementVerdict
    g = {"nodes": [], "edges": [
            {"source": "a", "target": "b", "etype": "defeas", "lr": 2.0}]}
    gl = {"a": "claim a holds", "b": "claim b holds"}

    def stub(kind, schema, system, user):
        return RestatementVerdict(restatement=False)

    ks, fails = qc.run_restatement_gate(LLMClient(mock=stub), g, gl,
                                        workers=2, prime=False)
    assert ks == [("a", "b")] and fails == []
