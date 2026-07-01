"""Checks for the opt-in Groq/orchestral backend (nl_wrapper.groq_client).

Two layers:

* test_interface / test_requires_key — offline, always run. Confirm GroqClient
  matches LLMClient's public surface and fails clearly with no GROQ_API_KEY.
* test_live_smoke — only runs when GROQ_API_KEY is set (and orchestral-ai is
  installed); a real structured() + text() round trip against Groq. Skipped
  otherwise so the suite never needs a live key.
"""
import inspect
import os

from nl_wrapper.client import LLMClient
from nl_wrapper.groq_client import GroqClient, DEFAULT_MODEL


def test_interface():
    """GroqClient exposes the same structured/text/usage_total signatures the
    pipeline calls on LLMClient."""
    for m in ("structured", "text", "usage_total"):
        g = inspect.signature(getattr(GroqClient, m))
        l = inspect.signature(getattr(LLMClient, m))
        assert g == l, f"{m}: {g} != {l}"
    print("[interface] OK — GroqClient matches the LLMClient client surface")


def test_requires_key():
    """No GROQ_API_KEY → a clear RuntimeError, not a late/opaque failure."""
    saved = os.environ.pop("GROQ_API_KEY", None)
    try:
        raised = False
        try:
            GroqClient()
        except RuntimeError as e:
            raised = True
            assert "GROQ_API_KEY" in str(e)
        assert raised, "expected RuntimeError when GROQ_API_KEY is unset"
    finally:
        if saved is not None:
            os.environ["GROQ_API_KEY"] = saved
    print("[requires_key] OK — clear error when GROQ_API_KEY is missing")


def test_live_smoke():
    """Real structured() + text() round trip. Skips without a live key."""
    if not os.environ.get("GROQ_API_KEY"):
        print("[live_smoke] SKIP — no GROQ_API_KEY set")
        return
    try:
        import orchestral  # noqa: F401
    except ImportError:
        print("[live_smoke] SKIP — orchestral-ai not installed")
        return

    from nl_wrapper.schemas import ChunkAnnotation

    c = GroqClient(model=DEFAULT_MODEL)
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
    print(f"[live_smoke] OK — structured + text round trip; usage={u}")


if __name__ == "__main__":
    test_interface()
    test_requires_key()
    test_live_smoke()
    print("\nALL GROQ CLIENT TESTS PASSED")
