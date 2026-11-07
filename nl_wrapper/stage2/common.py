"""Stage 2's shared primitives: the glossary, stage point labels, item keys
for reports, the split of judge errors and advisory flags off a check's
findings, and the case fingerprint."""

from .. import errors


def norm_text(s):
    return " ".join(s.lower().split())


def q(s):
    """A claim, text or quoted phrase in a repair line, in the case's own
    quote marks (`describe.quote`), with any quote marks a judge already put
    around it stripped (G9 MSG-29: never a Python repr)."""
    from ..describe import quote
    return quote(str(s or "").strip().strip("\"'“”‘’").strip())


def qs(words):
    """Several quoted phrases, comma-joined."""
    return ", ".join(q(w) for w in words)


def point(phase, event):
    """A check phase's checkpoint label — a run's start / end point
    (docs/ARCHITECTURE.md, the points): `stage2.claims.round2` after round 2's
    repairs, `stage2.claims.end` when the claims are frozen; the text
    phase's end is stage 2's end, `stage2.end`."""
    if event == "end":
        return "stage2.end" if phase == "texts" else f"stage2.{phase}.end"
    return f"stage2.{phase}.round{event}"


def build_glossary(annotations, topic, hyp_id):
    """{claim: its text}: the written claims (`annotations`, {nid: text})
    and the hypothesis, which is fixed input."""
    g = dict(annotations)
    g[hyp_id] = topic.hypothesis
    return g


def duplicate_claims(glossary, order, skip=()):
    """Claims whose prose is identical (whitespace and case aside) to an
    EARLIER claim in `order` (the annotation order): identical prose is
    unrecoverable for a reader. Zero calls — annotation and repair already
    refuse an exact duplicate at write time, so this is the backstop the
    claim screens run every round. Returns failure dicts naming the later
    claim and the earlier one it repeats."""
    seen, out = {}, []
    for nid in order:
        if nid in skip or nid not in glossary:
            continue
        k = norm_text(str(glossary[nid]))
        if k in seen:
            out.append({"check": "duplicate", "node": nid, "same_as": seen[k],
                        "text": glossary[nid]})
        else:
            seen[k] = nid
    return out


def pkey(key):
    """Render a repair item key (group, ident) for reports."""
    g, i = key
    if g == "reason":
        return f"{g}:{i[0]}->{i[1]}"
    if isinstance(i, tuple):                  # a gate-text key (gate, s, t)
        return f"{g}:{i[0]}|{i[1]}->{i[2]}"
    return f"{g}:{i}"


def split_judge_errors(fails):
    """Judge-call failures (kind='gate_error') are reported, never
    repaired — they say nothing about the text under test. An item a
    programming error hit (`errors.INTERNAL_ERROR`) is neither: it is in
    the run's `internal_errors`, and dropped here."""
    errs = [f for f in fails if f.get("kind") == "gate_error"]
    return [f for f in fails if not errors.no_verdict(f)], errs


def split_advisory(fails):
    """Unconfirmed magnitude flags (advisory=True, see qc.check_factors)
    are reported, never repaired, never issue-counted."""
    adv = [f for f in fails if f.get("advisory")]
    return [f for f in fails if not f.get("advisory")], adv


def case_fp(gl):
    """Every claim of the case: the judges whose prompt lists them all
    (isolation, edge, mechanism, credence, observation)."""
    return tuple(sorted(gl.items()))


EV_SUFFIX = "/evidence"
