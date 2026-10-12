"""Shared plumbing helpers."""
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── retryable-error detection + backoff ────────────────────────────────────
# API/transport failures that a large run must survive: rate limits,
# overload shedding, transient 5xx, network hiccups. Anything else (bad
# request, auth, validation) raises immediately.
_RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 529}
_RETRYABLE_MARKERS = (
    "rate limit", "rate_limit", "too many requests", "overloaded",
    "timeout", "timed out", "connection", "temporarily unavailable",
    "service unavailable", "server error", "internal server", "socket",
    " 429", " 529", " 503", " 502",
)


def is_retryable_error(exc):
    """True for errors worth retrying with backoff: an explicit retryable
    HTTP status on the exception, or a transport-flavored message."""
    status = getattr(exc, "status_code", None)
    if status in _RETRYABLE_STATUS:
        return True
    msg = f" {str(exc).lower()}"
    return any(m in msg for m in _RETRYABLE_MARKERS)


def call_with_retries(fn, *, retries=5, base=1.0, cap=60.0, on_retry=None):
    """Call `fn()`; on a retryable API/transport error, sleep with
    exponential backoff plus jitter and try again (up to `retries` extra
    attempts). Non-retryable errors — and the last retryable one once the
    budget is spent — raise to the caller."""
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt >= retries or not is_retryable_error(e):
                raise
            delay = min(cap, base * (2 ** attempt)) * (0.5 + random.random())
            if on_retry:
                on_retry(attempt + 1, delay, e)
            time.sleep(delay)


# ── global concurrency cap ─────────────────────────────────────────────────
# Fan-out multiplies: per-stage pmap pools x make_benchmark --workers can
# burst far past provider rate limits. NL_WRAPPER_MAX_CONCURRENCY=N caps
# in-flight thunks PROCESS-WIDE across every pmap pool (0/unset = no cap).
_GLOBAL_SEM_LOCK = threading.Lock()
_global_sem = None                    # None = uninitialized, False = no cap


def _global_limit():
    global _global_sem
    if _global_sem is None:
        with _GLOBAL_SEM_LOCK:
            if _global_sem is None:
                n = int(os.environ.get("NL_WRAPPER_MAX_CONCURRENCY", "0")
                        or 0)
                _global_sem = (threading.BoundedSemaphore(n) if n > 0
                               else False)
    return _global_sem


_provider_sems = {}


def _provider_limit(provider):
    """Optional per-provider in-flight cap via
    NL_WRAPPER_MAX_CONCURRENCY_<PROVIDER> (e.g. _GROQ, _ANTHROPIC) — for
    mixed-provider runs where one provider's rate tier is much tighter
    than the other's (groq TPM vs a high Anthropic tier). Composes with
    the global cap; unset = uncapped."""
    key = (provider or "").upper()
    if key not in _provider_sems:
        with _GLOBAL_SEM_LOCK:
            if key not in _provider_sems:
                n = int(os.environ.get(
                    f"NL_WRAPPER_MAX_CONCURRENCY_{key}", "0") or 0)
                _provider_sems[key] = (threading.BoundedSemaphore(n)
                                       if n > 0 else False)
    return _provider_sems[key]


def pmap(thunks, workers, prime=False):
    """Run {key: callable} concurrently; return {key: result}. Exceptions
    propagate on .result(). Safe for the LLM fan-out: the client builds a
    fresh orchestral Agent per call (no shared model state) and its
    usage/CSV bookkeeping is locked, so per-item calls parallelize freely.
    The process-wide NL_WRAPPER_MAX_CONCURRENCY cap is enforced at the
    CLIENT per API call (see client.LLMClient), not here — a thunk can
    make several calls (votes, confirms, retries), so gating thunks
    would undercount, and nested acquisition could deadlock.

    ``prime=True`` runs the FIRST thunk to completion before fanning out
    the rest — the prompt-cache priming pattern: calls in one fan-out
    share a large prompt prefix, and N racing cold calls would all miss
    the cache; one warm-up call writes it, the rest read it (Anthropic;
    harmless elsewhere). Costs one serial call of wall time per fan-out."""
    if not thunks:
        return {}

    def _run(fn):
        return fn()

    out = {}
    items = list(thunks.items())
    if prime and len(items) > 1:
        k0, fn0 = items[0]
        out[k0] = _run(fn0)
        items = items[1:]
    with ThreadPoolExecutor(max_workers=max(1, min(workers,
                                                   len(items)))) as ex:
        futs = {ex.submit(_run, fn): k for k, fn in items}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
    return out


def trunc(s, n=90):
    """One-line, whitespace-collapsed preview of `s`, at most `n` chars."""
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"
