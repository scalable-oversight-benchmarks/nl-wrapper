"""Shared plumbing helpers."""
from concurrent.futures import ThreadPoolExecutor, as_completed


def pmap(thunks, workers):
    """Run {key: callable} concurrently; return {key: result}. Exceptions
    propagate on .result(). Safe for the LLM fan-out: the client builds a
    fresh orchestral Agent per call (no shared model state) and its
    usage/CSV bookkeeping is locked, so per-item calls parallelize freely."""
    if not thunks:
        return {}
    out = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers,
                                                   len(thunks)))) as ex:
        futs = {ex.submit(fn): k for k, fn in thunks.items()}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
    return out
