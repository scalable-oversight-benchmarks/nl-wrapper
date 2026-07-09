"""Checks for the unified orchestral LLMClient (nl_wrapper.client).

Layers:

* Offline, always run:
    - test_mock_no_key    — the mock path works with NO API key (offline
      round trip of structured() + text() + usage_total()).
    - test_provider_select — provider selects model + env key; bad provider
      raises.
    - test_requires_key   — a real client with the selected provider's key
      unset fails clearly (per provider).
* Live, opt-in (skipped without the key):
    - test_live_anthropic — real structured() + text() on Anthropic.
    - test_live_groq      — real structured() + text() on Groq.
  Each needs its provider key set; skipped otherwise so the suite never
  requires a live key.
"""
import os

from nl_wrapper.client import LLMClient, PROVIDERS, DEFAULT_PROVIDER
from nl_wrapper.schemas import ChunkAnnotation, NodeProp


# ── offline ────────────────────────────────────────────────────────────────

def _mock(kind, schema, system, user):
    if schema is ChunkAnnotation:
        return ChunkAnnotation(theme="t", propositions=[
            NodeProp(node_id="n1", proposition="the bridge is safe")])
    return "pong"


def test_mock_no_key():
    """Mock path: no provider key needed; structured + text + usage all work."""
    saved = {k: os.environ.pop(v["env_key"], None)
             for k, v in PROVIDERS.items()}
    try:
        c = LLMClient(mock=_mock)
        out = c.structured(kind="annotate", schema=ChunkAnnotation,
                           system="s", user="u")
        assert isinstance(out, ChunkAnnotation), type(out)
        txt = c.text(kind="smoke", system="s", user="u")
        assert txt == "pong"
        u = c.usage_total()
        assert u["calls"] == 2
        assert u["in"] == 0 and u["out"] == 0 and u["cost"] == 0.0
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[PROVIDERS[k]["env_key"]] = v
    print("[mock_no_key] OK — mock structured+text+usage with no API key")


def test_provider_select():
    """provider picks default model; unknown provider raises."""
    a = LLMClient(provider="anthropic", mock=_mock)
    g = LLMClient(provider="groq", mock=_mock)
    assert a.model == PROVIDERS["anthropic"]["default_model"], a.model
    assert g.model == PROVIDERS["groq"]["default_model"], g.model
    assert LLMClient(mock=_mock).provider == DEFAULT_PROVIDER
    # explicit model override wins
    assert LLMClient(provider="groq", model="llama-3.3-70b-versatile",
                     mock=_mock).model == "llama-3.3-70b-versatile"
    raised = False
    try:
        LLMClient(provider="bogus", mock=_mock)
    except ValueError:
        raised = True
    assert raised, "unknown provider must raise ValueError"
    print("[provider_select] OK — model defaults per provider; bad provider raises")


def test_requires_key():
    """Real (non-mock) client fails clearly when the provider key is unset."""
    for prov, spec in PROVIDERS.items():
        saved = os.environ.pop(spec["env_key"], None)
        try:
            raised = False
            try:
                LLMClient(provider=prov)
            except RuntimeError as e:
                raised = True
                assert spec["env_key"] in str(e), str(e)
            assert raised, f"{prov}: expected RuntimeError when key unset"
        finally:
            if saved is not None:
                os.environ[spec["env_key"]] = saved
    print("[requires_key] OK — clear per-provider error when the key is missing")


# ── live (opt-in) ───────────────────────────────────────────────────────────

def _live_roundtrip(provider):
    c = LLMClient(provider=provider)
    out = c.structured(
        kind="annotate", schema=ChunkAnnotation,
        system="You annotate argument-graph nodes with one-line propositions.",
        user="Nodes: node-1 (claim: the bridge is safe). Write a one-line "
             "proposition for node-1.")
    assert isinstance(out, ChunkAnnotation), type(out)
    txt = c.text(kind="smoke", system="You are terse.",
                 user="Reply with exactly the word: pong")
    assert isinstance(txt, str) and txt.strip()
    u = c.usage_total()
    assert u["calls"] == 2
    assert u["cost"] > 0
    print(f"[live_{provider}] OK — structured + text round trip; usage={u}")


def test_live_anthropic():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[live_anthropic] SKIP — no ANTHROPIC_API_KEY set")
        return
    _live_roundtrip("anthropic")


def test_live_groq():
    if not os.environ.get("GROQ_API_KEY"):
        print("[live_groq] SKIP — no GROQ_API_KEY set")
        return
    _live_roundtrip("groq")


if __name__ == "__main__":
    test_mock_no_key()
    test_provider_select()
    test_requires_key()
    test_live_anthropic()
    test_live_groq()
    print("\nALL CLIENT TESTS PASSED")
