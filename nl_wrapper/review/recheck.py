"""The re-check of one edited item by the pipeline check that owns it
(`run_recheck`, `ReviewState.recheck` is its seam), and what a rewritten
claim now informs (`informed_by`)."""

from .. import errors
from ..stage2 import (
    CHECK_ROWS,
)


def _gate_by_name(name):
    return next(g for g in CHECK_ROWS if g.name == name)


def run_recheck(st, gate_name, key):
    """One gate's confirmed findings on one item: (repair feedback lines,
    the findings, errored). An errored judgment is NOT a pass; the caller
    decides what it means for its unit. Goes through `st.recheck` when a
    test has set one (the seam that survives moving the callers)."""
    return (st.recheck or recheck_item)(st, gate_name, key)


def said(lines, found):
    """What a check found wrong with a new text, for the writer's second
    attempt (`UnitFailed.feedback`, D-184): its own repair lines, else its
    first finding's note."""
    return "\n".join(lines) or " ".join(str((found or [{}])[0].get("note") or "").split())


def recheck_item(st, gate_name, key):
    """`run_recheck`'s judgment itself: the gate run on the one item. An
    unconfirmed flag is no finding. A CONFIRMED flag is one even where its
    check marks it advisory (the recorded checks, cause order and the
    unstated premise, mark every flag so): leaving those out read a
    confirmed flag as a clean item."""
    d = st.d
    g = _gate_by_name(gate_name)
    if not g.enabled(d):
        return [], [], False
    _ks, fails = g.run(d, st.client, d.glossary, {key}, False)
    lines, found, errored = [], [], False
    for f in fails:
        if errors.no_verdict(f):
            errored = True
            continue
        if f.get("advisory") and not f.get("confirmed"):
            continue
        found.append(f)
        lines += [line for _k, action_kind, line in g.route(d, f)]
    return lines, found, errored


#: the checks that say what a claim informs outside the case's links, and
#: where the QC report keeps their findings
INFORMS_CHECKS = {"isolation": "isolation_gate", "hyp_tie": "hyp_tie_gate"}


def informed_by(st, x):
    """The claims `x` informs outside the case's links, as its texts now
    stand: ({claim: its row}, errored). Two checks, as stage 2 splits the
    question (D-168): the isolation check, x against every claim it must
    stay independent of, and the hypothesis-tie check, x against the
    question in dispute. Confirmed rows only. Its own run, not
    `recheck_item`: the isolation check only measures in stage 2, so every
    row of it is advisory there."""
    d = st.d
    rows, errored = {}, False
    for name in INFORMS_CHECKS:
        g = _gate_by_name(name)
        if not g.enabled(d):
            continue
        _ks, fails = g.run(d, st.client, d.glossary, {x}, False)
        for f in fails:
            if errors.no_verdict(f):
                errored = True
            elif f.get("confirmed"):
                rows.update({r["other"]: r for r in f.get("links") or []})
    return rows, errored
