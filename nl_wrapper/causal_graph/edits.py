"""The whole-graph review's model edits on a document: link weights, report
rows, an added link, a removed claim (every starting credence kept), and
the hypothesis's full-reveal credence."""
from __future__ import annotations

import json
import math

from .. import errors
from .reading import q_of
from .records import logit2, pf_api, reveal_of, sigmoid2, starting_credence


def _var(graph, vid):
    try:
        return graph[vid]
    except KeyError:
        raise KeyError(f"no variable {vid!r} in this graph") from None


def _additive(graph, target):
    from probability_flow.independent import IndependentEvidence
    v = _var(graph, target)
    cpd = graph._cpd(v)
    if not isinstance(cpd, IndependentEvidence):
        raise ValueError(f"{target}: not an additive (independent_evidence) "
                         f"node — its links carry no weights to edit")
    return v, cpd


def edge_weight(graph, source, target):
    """The weight (bits) of the causal link `source -> target`."""
    _v, cpd = _additive(graph, target)
    return float(cpd.weight(_var(graph, source)))


def set_edge_weights(graph, target, new_weights, *, keep_credence=True):
    """Set the weights (bits) of some of `target`'s causal links at once
    (`new_weights`: {source id: bits}) — the one CPD rebuild behind
    `shift_weight`, `swap_weights` and `flip_sign`.

    - A gate on a changed link has its gated weight SCALED with the link
      (w_g' = w_g · w'/w), so the gate keeps its effect class and its band
      distance from the link; a switch-off (0) stays 0; a flip negates it.
    - `keep_credence` moves the baseline by Σ q·(w_old − w_new) (log2-odds),
      so the target's starting credence is unchanged.
    - A gate source's own weight and a weight of 0 are refused (only a
      link deletion removes a weight).

    Returns {"baseline": (old, new), "weights": {src: (old, new)},
    "gates": {src: (old, new)}, "credence": (before, after)}."""
    from probability_flow.independent import Gate, IndependentEvidence
    v, cpd = _additive(graph, target)
    gate_srcs = {id(gt.source) for gt in cpd.gates}
    by_id = {p.id: p for p in cpd.parents}
    for src, w in new_weights.items():
        if src not in by_id:
            raise ValueError(f"{src} is not a parent of {target}")
        if id(by_id[src]) in gate_srcs and float(cpd.weight(by_id[src])) == 0.0:
            raise ValueError(f"{src} -> {target} is a gate source's own link: "
                             f"its weight stays 0")
        if not (isinstance(w, (int, float)) and math.isfinite(w)) or w == 0.0:
            raise ValueError(f"{src} -> {target}: a weight must be a finite, "
                             f"non-zero number of bits (got {w!r})")
    before = starting_credence(graph, v) if keep_credence else None
    old_w = {p.id: float(cpd.weight(p)) for p in cpd.parents}
    shift = 0.0
    for src, w in new_weights.items():
        shift += q_of(by_id[src]) * (old_w[src] - float(w))
    b_old = float(cpd.baseline)
    b_new = sigmoid2(logit2(b_old) + shift) if keep_credence else b_old
    if not 0.0 < b_new < 1.0:
        raise ValueError(f"{target}: the compensating baseline left (0, 1)")
    weights = {}
    for p in cpd.parents:
        w = float(new_weights.get(p.id, old_w[p.id]))
        if id(p) in gate_srcs and w == 0.0:
            continue                      # pf re-adds a pure gate source at 0
        weights[p] = w
    gates, gate_rec = [], {}
    for gt in cpd.gates:
        mod = gt.modulates.id
        wg = float(gt.weight_when_gated)
        if mod in new_weights and old_w[mod] != 0.0:
            wg_new = wg * (float(new_weights[mod]) / old_w[mod])
            gate_rec[gt.source.id] = (wg, wg_new)
            wg = wg_new
        gates.append(Gate(gt.source, modulates=gt.modulates,
                          weight_when_gated=wg))
    v.set_cpd(IndependentEvidence(b_new, weights, gates))
    after = starting_credence(graph, v) if keep_credence else None
    if keep_credence and abs(after - before) > 1e-9:
        raise AssertionError(f"{target}: starting credence moved "
                             f"{before} -> {after} under a compensated edit")
    return {"baseline": (b_old, b_new),
            "weights": {s: (old_w[s], float(w)) for s, w in new_weights.items()},
            "gates": gate_rec, "credence": (before, after)}


def _claims(graph):
    from probability_flow.evidence import Evidence
    return [v for v in graph.variables if not isinstance(v, Evidence)]


def _credences(graph):
    return {v.id: starting_credence(graph, v) for v in _claims(graph)}


def _same_credences(before, graph, what):
    after = _credences(graph)
    moved = {k: (before[k], after[k]) for k in after
             if k in before and abs(after[k] - before[k]) > 1e-9}
    if moved:
        raise AssertionError(f"{what}: starting credences moved {moved}")


def add_link(graph, source, target, bits):
    """Add the causal link `source -> target` carrying `bits`. pf extends
    the target's additive CPD at weight 0; the weight is then set through
    `set_edge_weights`, whose baseline shift keeps the target's starting
    credence. No other starting credence can move (every claim folds its
    causes at their implicit priors), and that is asserted."""
    before = _credences(graph)
    _additive(graph, target)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph.add_edge(_var(graph, source), _var(graph, target))
    rec = set_edge_weights(graph, target, {source: bits})
    _same_credences(before, graph, f"adding {source} -> {target}")
    return rec


def _drop_compensated(graph, target, source):
    """(target, its baseline before, after, the dropped weight) — the baseline
    that keeps `target`'s starting credence once `source`'s weight is gone:
    logit2(b') = logit2(b) + q·w."""
    v, cpd = _additive(graph, target)
    w = float(cpd.weight(_var(graph, source)))
    b = float(cpd.baseline)
    b_new = sigmoid2(logit2(b) + q_of(_var(graph, source)) * w)
    if not 0.0 < b_new < 1.0:
        raise ValueError(f"{target}: the compensating baseline left (0, 1)")
    return v, b, b_new, w


def _settle(v, b_new):
    """For an outcome of a removed claim: the compensated baseline, or —
    when `v` has no cause left — a root whose prior is that same number
    (with no parent the baseline IS the starting credence). True when `v`
    became a root."""
    from probability_flow.evidence import Evidence
    if [p for p in v.parents if not isinstance(p, Evidence)]:
        v.cpd.set_baseline(b_new)
        return False
    v.set_prior(b_new)
    return True


def remove_claim(graph, claim):
    """Remove `claim` with its report and every link at it (pf
    `remove_variable`); each of its outcomes keeps its starting credence
    through the R2 baseline shift. Outcomes must be additive and the claim
    no gate source or gated link's end — the review's legality check rules
    those out first; this refuses them again."""
    from probability_flow.evidence import Evidence
    v = _var(graph, claim)
    kids = [c for c in v.children if not isinstance(c, Evidence)]
    for c in kids:
        _vc, cpd = _additive(graph, c.id)
        if any(gt.modulates is v or gt.source is v for gt in cpd.gates):
            raise ValueError(f"{claim} is a gate source or a gated link's cause at {c.id}")
    for p in v.parents:
        if isinstance(p, Evidence):
            continue
        pc = graph._cpd(v)
        if hasattr(pc, "gates") and any(gt.source is p for gt in pc.gates):
            raise ValueError(f"{claim} is the outcome of a gated link")
    before = _credences(graph)
    comp = [_drop_compensated(graph, c.id, claim) for c in kids]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph.remove_variable(v)
    rec = {}
    for vc, b, b_new, w in comp:
        rec[vc.id] = {"baseline": (b, b_new), "weight": w, "now_root": _settle(vc, b_new)}
    before.pop(claim, None)
    _same_credences(before, graph, f"removing {claim}")
    return {"outcomes": rec}


def full_reveal_credence(graph, claim):
    """P(`claim` true) with every claim revealed and every report as the
    document observes it — where the reveal game ends."""
    shown = reveal_of().induce(graph, revealed=set(_claims(graph)))
    return float(shown.by_id(claim).posterior().p(True))


def report_rows(graph, claim):
    """(p_if, p_if_not) of `claim`'s virtual-evidence node."""
    v = _var(graph, claim)
    if not v.has_evidence:
        raise ValueError(f"{claim} has no report")
    return float(v.evidence.p_if), float(v.evidence.p_if_not)


def set_report_rows(graph, claim, p_if, p_if_not):
    """Set the two rows of `claim`'s report: P(report | claim true) and
    P(report | claim false). The claim's starting credence is unaffected
    (it is computed with its own report un-observed)."""
    for p in (p_if, p_if_not):
        if not 0.0 < float(p) < 1.0:
            raise ValueError(f"{claim}: report probabilities must lie strictly "
                             f"inside (0, 1) (got {p_if}, {p_if_not})")
    v = _var(graph, claim)
    if not v.has_evidence:
        raise ValueError(f"{claim} has no report")
    old = report_rows(graph, claim)
    v.evidence.set_cpd({(True,): float(p_if), (False,): float(p_if_not)})
    return {"rows": (old, (float(p_if), float(p_if_not)))}


def check_document(graph):
    """Emit `graph` and read it back with pf, then check the reveal game's
    legality; returns the JSON text or raises."""
    pf = pf_api()
    text = graph.to_json()
    pf.CausalGraph.from_json(text)
    try:
        from probability_flow.generation import check_reveal_legal
    except ImportError:                                 # pragma: no cover
        check_reveal_legal = None
    if check_reveal_legal is not None:
        try:                       # raises on any rule the game needs
            check_reveal_legal(pf.CausalGraph.from_json(text))
        except Exception as exc:  # noqa: BLE001 — pf's own rule errors
            if errors.is_programming_error(exc):
                raise
            raise ValueError(f"reveal-illegal after the edit: {exc}") from exc
    return text


def graph_from_document(document):
    """A pf `CausalGraph` from a document (JSON text or dict)."""
    pf = pf_api()
    text = document if isinstance(document, str) else json.dumps(document)
    return pf.CausalGraph.from_json(text)
