"""The judged checks' shared helpers: a guarded judge call, the majority of
judgments, the vote tally and the hint line.

The judgment rule every check follows (D-15): one judgment; if it flags,
a second; if both flag, the finding is CONFIRMED (2 calls); if they split,
a third decides. A pass costs one call, and no single judgment ever
repairs anything: an unconfirmed finding is reported as advisory.
"""
import contextvars
import threading
from collections import Counter
from contextlib import contextmanager

from .. import errors
from ..util import pmap

#: the judgment in progress in this thread (`majority`, `balanced`): it
#: numbers its calls by prompt, so a run's `JudgmentMemo` can replay a
#: judgment it has already taken on the identical prompt, call by call
_JUDGMENT = contextvars.ContextVar("nl_wrapper_judgment", default=None)


class _Judgment:
    def __init__(self):
        self._n, self._lock = Counter(), threading.Lock()

    def index(self, key):
        with self._lock:
            i = self._n[key]
            self._n[key] += 1
            return i


@contextmanager
def _one_judgment():
    token = _JUDGMENT.set(_Judgment())
    try:
        yield
    finally:
        _JUDGMENT.reset(token)


def judgment_index(key):
    """The place of this call among the current judgment's calls with the
    same prompt (`key`): 0 for its first judgment, 1 for the second, …; None
    outside a judgment (a writer's call, a single judged call)."""
    j = _JUDGMENT.get()
    return None if j is None else j.index(key)


def run_guarded(base, fn):
    """Run one gate check. A judge-call failure (malformed structured output,
    API error) must never kill the decoration — the gate is advisory. It is
    recorded as kind='gate_error' (reported, never repaired) instead. A
    programming error raises in a strict run; in a real one it is recorded
    (`errors.internal`) and the item is left unjudged (kind
    'internal_error')."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 — classified below
        if errors.internal(e, f"{base.get('check', 'check')} judgment"):
            return {**base, "kind": errors.INTERNAL_ERROR,
                    "note": f"internal error: {type(e).__name__}"}
        return {**base, "kind": "gate_error",
                "note": f"gate call failed: {str(e)[:200]}"}


def run_guarded_jobs(jobs, workers, prime=True):
    """Run {key: (base, fn)} concurrently, each guarded (`run_guarded`
    with its `base`), in the jobs' order. Returns {key: what fn returned,
    or the guard's record}."""
    return pmap({k: (lambda b=b, fn=fn: run_guarded(b, fn)) for k, (b, fn) in jobs.items()},
                workers, prime=prime)


def as_rows(r):
    """One judged result as failure rows: a list as it is, a record as one
    row, nothing as none."""
    return r if isinstance(r, list) else ([r] if r else [])


def run_jobs(jobs, workers, prime=True):
    """A judged check's run over its items: {key: (base, fn)} run guarded
    and concurrently. Returns (the keys judged, every failure row)."""
    res = run_guarded_jobs(jobs, workers, prime=prime)
    return list(jobs), [f for r in res.values() for f in as_rows(r)]


#: the one wording of a flag that further judgments did not confirm: it is
#: reported, never repaired (cleanup E22: there were 18 wordings)
ADVISORY_NOTE = "NOT confirmed — advisory only: "


def standing(confirmed):
    """The keys a finding carries for its standing."""
    return {"confirmed": True} if confirmed else {"advisory": True}


def finalize(row, confirmed, note):
    """A finding with its standing and note: a confirmed one's note as
    written; an unconfirmed one is advisory, its note led by
    `ADVISORY_NOTE`."""
    return {**row, **standing(confirmed), "note": note if confirmed else ADVISORY_NOTE + note}


def advisory(row, note):
    """An unconfirmed flag (`finalize`, not confirmed)."""
    return finalize(row, False, note)


def split_by_confirmed(items, is_confirmed):
    """[(True, the confirmed items), (False, the rest)], a part only when it
    has items: a check that reports both as separate findings."""
    out = []
    for done in (True, False):
        part = [x for x in items if bool(is_confirmed(x)) == done]
        if part:
            out.append((done, part))
    return out


def hint_line(note, pair=None):
    """A register conflict handed to a judge as a hint, never a verdict;
    `pair` names the two claims (G9 MSG-38)."""
    who = f"{pair[0]} and {pair[1]}" if pair else "these two"
    return (f"NOTE: a reading of the whole case set {who} at odds ({note}). "
            f"Judge it yourself: it may be a misreading.")


def in_setting(system, setting=None):
    """A judge's instructions with THE CASE'S SETTING (the World line) after
    them (D-221): the prompt tells the judge the world works as the real one
    does EXCEPT for what the setting says exists or works there. The line
    sits at the end, so the instructions before it are one cached prefix."""
    return f"{system}\n\nTHE CASE'S SETTING: {setting or '(none given)'}"


def majority(judge, flags, reread_pass=False):
    """`judge(i)` -> one verdict; `flags(verdict)` -> the findings it raises
    (hashable keys: a kind, a part id, a pair). Only the FIRST judgment's
    findings are in play: each is confirmed when the second judgment raises
    it too; one the second does not raise goes to a third judgment, which
    decides. With `reread_pass` (the definition check, D-229) a first
    judgment that raises nothing is not the end: a second is taken, and
    what IT raises is in play, each finding confirmed by a third. Returns
    (confirmed, unconfirmed, verdicts): two sets of findings and every
    verdict taken, in order; `lead_verdict` picks the one whose findings
    were in play."""
    with _one_judgment():
        return _majority(judge, flags, reread_pass)


def lead_verdict(verdicts, flags):
    """The verdict whose findings a `majority` vote put in play: the first
    that raised any (the first of all when none did)."""
    return next((v for v in verdicts if flags(v)), verdicts[0])


def _majority(judge, flags, reread_pass=False):
    v1 = judge(0)
    f1 = set(flags(v1))
    if not f1:
        if not reread_pass:
            return set(), set(), [v1]
        v2 = judge(1)
        f2 = set(flags(v2))
        if not f2:
            return set(), set(), [v1, v2]
        v3 = judge(2)
        confirmed = f2 & set(flags(v3))
        return confirmed, f2 - confirmed, [v1, v2, v3]
    v2 = judge(1)
    verdicts = [v1, v2]
    confirmed = f1 & set(flags(v2))
    split = f1 - confirmed
    if split:
        v3 = judge(2)
        verdicts.append(v3)
        confirmed |= split & set(flags(v3))
    return confirmed, f1 - confirmed, verdicts


def balanced(judge, decide):
    """The BALANCED vote (rulings Q14a, Q34): two judgments always, a third
    when they split. `judge(i)` -> one verdict; `decide(verdict)` -> its
    yes or no. Returns (the majority's answer, every verdict taken)."""
    with _one_judgment():
        verdicts = [judge(0), judge(1)]
        if bool(decide(verdicts[0])) != bool(decide(verdicts[1])):
            verdicts.append(judge(2))
    return sum(bool(decide(v)) for v in verdicts) * 2 > len(verdicts), verdicts


def graded(judge, level):
    """The GRADED vote (the user, 2026-11-12, D-207): two judgments; a third
    when they differ, on anything `level` tells apart; the answer is then
    the middle of the three. `judge(i)` -> one verdict; `level(verdict)` ->
    its place on an ordered scale. Returns (the level decided, every
    verdict taken). One judge of three can no longer set the answer, as
    the harsher of two could."""
    with _one_judgment():
        verdicts = [judge(0), judge(1)]
        if level(verdicts[0]) != level(verdicts[1]):
            verdicts.append(judge(2))
    levels = sorted(level(v) for v in verdicts)
    return levels[len(levels) // 2], verdicts


def tally_note(verdicts, flagged):
    """"k of n" for a report note: how many judgments raised the finding."""
    k = sum(1 for v in verdicts if flagged(v))
    return f"{k} of {len(verdicts)} judgments"
