"""What a failure inside a run means (ruling Q1, cleanup E14).

A model call that fails (API, transport, timeout), or whose output does not
validate, is part of running against a model: the run goes on, and the
failure is reported where it happened (a judge error, a text not written,
an edit that could not be made).

A PROGRAMMING error (`PROGRAMMING_ERRORS`: a typo'd key, a missing
attribute, a wrong type) is a bug. It raises in tests and in mock runs
(`strict`, the default), so a bug never ships as "judge error". In a real
run it is recorded by type in summary.json (`internal_errors`), and the
work it hit is left undone: never reported as a judge error, a failed
edit or a dead end.

Every guarded site asks `internal(e, where)`: True means "a programming
error, recorded" (the site then marks its work as not done), False means
an ordinary failure, which the site handles as before.
"""
import contextlib
import hashlib
import threading
import traceback
from contextvars import ContextVar

#: the bug classes; everything else is an ordinary failure of a call, of its
#: output's validation, or of the data a run was given
PROGRAMMING_ERRORS = (AttributeError, LookupError, TypeError, NameError, AssertionError,
                      ZeroDivisionError, ImportError, NotImplementedError, RecursionError)

#: the kind of a judged check's record for an item a programming error hit:
#: no verdict, not a judge error (`stage2.common.split_judge_errors` drops it)
INTERNAL_ERROR = "internal_error"

_STRICT = ContextVar("nl_wrapper_strict_errors", default=True)
_SINK = ContextVar("nl_wrapper_internal_errors", default=None)
_LOCK = threading.Lock()


class InputError(ValueError):
    """A run's input files cannot be used as given: a checkpoint of another
    document, progress saved for other inputs, a plan file without its plan
    (cleanup E26: library code raised SystemExit). The command line reports
    it and exits 2."""


def is_programming_error(e):
    return isinstance(e, PROGRAMMING_ERRORS)


def internal(e, where):
    """Classify `e`, caught at `where`. A programming error raises when the
    run is strict; otherwise it is recorded and the answer is True. Any
    other failure: False (the caller's own handling applies)."""
    if not is_programming_error(e):
        return False
    if _STRICT.get():
        raise e
    tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    rec = {"where": str(where), "type": type(e).__name__, "error": str(e)[:300],
           "digest": hashlib.sha256(tb.encode()).hexdigest()[:12]}
    sink = _SINK.get()
    if sink is not None:
        with _LOCK:
            sink.append(rec)
    return True


@contextlib.contextmanager
def collecting(strict):
    """Within: programming errors raise when `strict`, else they are
    recorded into the list this yields (one run's `internal_errors`). Work
    handed to a `util.ThreadPool` carries the setting."""
    sink = []
    t1, t2 = _STRICT.set(bool(strict)), _SINK.set(sink)
    try:
        yield sink
    finally:
        _STRICT.reset(t1)
        _SINK.reset(t2)


def by_type(records):
    """{error type: count} of a run's internal errors."""
    out = {}
    for r in records:
        out[r["type"]] = out.get(r["type"], 0) + 1
    return out


def no_verdict(f):
    """A judged check's record that carries no verdict: a judge error, or an
    item a programming error hit. Neither is marked judged."""
    return isinstance(f, dict) and f.get("kind") in ("gate_error", INTERNAL_ERROR)
