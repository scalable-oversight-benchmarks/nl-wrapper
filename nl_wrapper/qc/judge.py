"""The judged checks' shared helpers: a guarded judge call, the majority of
judgments, the vote tally and the hint line.

The judgment rule every check follows (D-15): one judgment; if it flags,
a second; if both flag, the finding is CONFIRMED (2 calls); if they split,
a third decides. A pass costs one call, and no single judgment ever
repairs anything: an unconfirmed finding is reported as advisory.
"""
from .. import errors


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


def hint_line(note):
    """A register conflict handed to a judge as a hint, never a verdict."""
    return (f"NOTE: a reading of the whole case set these two at odds — {note}. "
            f"Judge it yourself: it may be a misreading.")


def majority(judge, flags):
    """`judge(i)` -> one verdict; `flags(verdict)` -> the findings it raises
    (hashable keys: a kind, a part id, a pair). Only the FIRST judgment's
    findings are in play: each is confirmed when the second judgment raises
    it too; one the second does not raise goes to a third judgment, which
    decides. Returns (confirmed, unconfirmed, verdicts): two sets of
    findings and every verdict taken, in order."""
    v1 = judge(0)
    f1 = set(flags(v1))
    if not f1:
        return set(), set(), [v1]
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
    verdicts = [judge(0), judge(1)]
    if bool(decide(verdicts[0])) != bool(decide(verdicts[1])):
        verdicts.append(judge(2))
    return sum(bool(decide(v)) for v in verdicts) * 2 > len(verdicts), verdicts


def tally_note(verdicts, flagged):
    """"k of n" for a report note: how many judgments raised the finding."""
    k = sum(1 for v in verdicts if flagged(v))
    return f"{k} of {len(verdicts)} judgments"
