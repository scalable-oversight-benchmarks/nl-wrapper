"""The review's setting edit (D-162): `add_setting_fact` appends ONE
sentence to the case's setting (the World line every writer and several
judges read, `metadata.setting` in the document). Nothing is removed. It is
the one edit for a finding the case cannot fix in its claims: the case
never fixes its period or its governing authority (era findings), or a
fact of the world every claim leans on and none states (what counts as a
master's own work).

Every judged check whose fingerprint holds the setting is judged again on
each item it reads, after the unit's texts are written. An item that
passed before and fails now undoes the unit, as any failed edit does. At
most one setting edit a round (`write_once`), and at most `REWRITE_CAP`
over the review."""
from ..stage2 import ADVISORY_ONLY_CHECKS, CHECK_ROWS, MEASURE_ONLY_CHECKS
from ..util import ThreadPool
from .recheck import run_recheck, said
from .stage import write_once
from .state import UnitFailed


def apply_setting(st, fact):
    """Append `fact` to the World line, once this round; returns the
    fingerprints of every judged item before the change."""
    d = st.d
    write_once(st, ("setting",))
    gl = d.glossary
    before = {g.name: {k: g.fp(d, k, gl) for k in g.universe(d, gl)}
              for g in _judged_rows(d)}
    fact = " ".join(str(fact).split())
    world = str(getattr(d.topic, "world", "") or "").rstrip()
    d.topic.world = f"{world} {fact}".strip()
    st.edited.add(("setting", "world"))      # (kind, item), as every edited key
    return before


def check_setting(st, before, workers=8):
    """After a setting edit: every item whose judge reads the setting (its
    fingerprint moved with it) is judged again. One that passed before (its
    sign-off was on the old fingerprint) and fails now fails the unit; one
    that was already failing does not."""
    d, gl = st.d, st.d.glossary
    todo = []
    for g in _judged_rows(d):
        for k, fp0 in before.get(g.name, {}).items():
            if g.fp(d, k, gl) != fp0:
                todo.append((g, k, d.judged.get(g.name, {}).get(k) == (fp0, True)))
    if not todo:
        return 0
    with ThreadPool(max_workers=max(1, min(8, workers))) as ex:
        res = list(ex.map(lambda t: run_recheck(st, t[0].name, t[1]), todo))
    for (g, k, passed), (lines, found, err) in zip(todo, res):
        if err:
            raise UnitFailed(f"after the setting edit, the {g.title} of {k} gave no verdict")
        if found and passed:
            raise UnitFailed(f"after the setting edit, {k} fails the {g.title}: "
                             + " ".join(" ".join(lines).split())[:240],
                             feedback=f"with the new sentence in the setting, {k} no longer "
                                      f"holds up: {said(lines, found)}")
    st.say(f"review: setting edit, {len(todo)} item(s) judged again on the new setting")
    return len(todo)


def _judged_rows(d):
    """The judged checks a setting edit re-judges: every enabled check that
    repairs (a measure-only or advisory-only one only records). Not the
    unstated-premise check: it reads the setting for EVERY outcome, and the
    round's sweep judges those again."""
    never = set(MEASURE_ONLY_CHECKS) | set(ADVISORY_ONLY_CHECKS) | {"premise"}
    return [g for g in CHECK_ROWS if g.enabled(d) and g.name not in never]
