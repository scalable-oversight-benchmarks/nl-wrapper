"""Shared plumbing helpers."""
import contextvars
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager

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


# ── the call budget: calls in flight, process-wide ─────────────────────────
# Fan-out multiplies (per-stage pools, votes inside a slot), so the limit on
# calls in flight is held per ACTUAL call by every client — nl_wrapper's
# own and the harness's — never per thunk (a thunk can make several calls,
# and nested acquisition could deadlock). The runner sets it from
# `run.concurrency`; unset, nothing is limited.
_BUDGET_LOCK = threading.Lock()
_budget = None                        # a BoundedSemaphore, or None (no limit)


def set_call_budget(n):
    """Limit calls in flight across the process to `n` (None or 0: no
    limit). A later driver running several graphs in one process shares
    this one budget among them."""
    global _budget
    with _BUDGET_LOCK:
        _budget = threading.BoundedSemaphore(int(n)) if n else None


@contextmanager
def call_slot():
    """Hold one slot of the call budget for the duration of one call."""
    sem = _budget
    if sem is None:
        yield
        return
    with sem:
        yield


#: the usage counters of the tasks the current context is inside, the
#: outermost first (`ThreadPool` opens one per task)
_USAGE = contextvars.ContextVar("nl_wrapper_usage", default=())


class _Usage:
    """What one task and the tasks it started have used."""

    def __init__(self):
        self.lock, self.n = threading.Lock(), {}

    def add(self, amounts):
        with self.lock:
            for k, v in amounts.items():
                self.n[k] = self.n.get(k, 0) + v


def count_usage(**amounts):
    """One call's usage ({key: amount}), counted for every task the calling
    context is inside. Every client calls it where it adds to its own
    totals (`LLMClient.count`)."""
    for u in _USAGE.get():
        u.add(amounts)


def task_usage():
    """What the current `ThreadPool` task and the tasks it started have
    used so far ({key: amount}, only the keys counted), or None outside
    any task. Work running beside the task, in another one, is not in it:
    a step that measures itself by two readings of the client's whole
    total counted a parallel step's calls as its own."""
    mine = _USAGE.get()
    if not mine:
        return None
    with mine[-1].lock:
        return dict(mine[-1].n)


class ThreadPool(ThreadPoolExecutor):
    """A ThreadPoolExecutor whose tasks run in a copy of the submitting
    thread's context (contextvars): the call label (`client.call_context`)
    set where the work is handed out holds in its workers, and a label one
    worker sets stays its own (stage 3's sweep beside the cold read). Each
    task has a usage counter of its own (`task_usage`), inside its
    submitter's."""

    def submit(self, fn, /, *args, **kwargs):
        def task():
            _USAGE.set((*_USAGE.get(), _Usage()))
            return fn(*args, **kwargs)
        return super().submit(contextvars.copy_context().run, task)


def pmap(thunks, workers, prime=False):
    """Run {key: callable} concurrently; return {key: result}, in the
    thunks' order. Exceptions
    propagate on .result(). Safe for the LLM fan-out: the client builds a
    fresh orchestral Agent per call (no shared model state) and its
    usage/CSV bookkeeping is locked, so per-item calls parallelize freely.
    The process-wide call budget (`set_call_budget`) is held by the
    CLIENT per API call (`call_slot`), not here — a thunk can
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
    with ThreadPool(max_workers=max(1, min(workers, len(items)))) as ex:
        futs = {ex.submit(_run, fn): k for k, fn in items}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
    # in the thunks' order, not the order they finished: what callers build
    # from it (a check's findings, the review's ledger numbers) is then the
    # same in every run of the same input
    return {k: out[k] for k in thunks}


def trunc(s, n=90):
    """One-line, whitespace-collapsed preview of `s`, at most `n` chars."""
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def natural_key(n):
    """The one sort order for ids (ruling Q5): by the number the id's digits
    make, then the id itself — the order the prompts list claims in."""
    digits = "".join(ch for ch in str(n) if ch.isdigit())
    return (int(digits) if digits else 0, str(n))
