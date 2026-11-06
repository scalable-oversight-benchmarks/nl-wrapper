"""The viewer's data: the document read as the panel shows it (`prepare`)
and the layered layout of its nodes."""

from .. import calibration as C
from .. import errors

CELL_W, ROW_H = 190, 130          # node grid


NODE_W, NODE_H = 128, 46


EV_W, EV_H = 78, 26


PAD = 40


def _links(data):
    """Causal edges plus constitutive links (part -> whole)."""
    links = [(e["source"], e["target"]) for e in data["edges"].values()]
    links += [(c["source"], c["target"]) for c in data["conj"].values()]
    return links


def layout(data):
    """{node id: (x, y)} for the claims — longest-path layers from the
    roots (causes above effects), barycentre ordering within a layer —
    plus one position per evidence node beside its claim. Returns
    (positions, width, height)."""
    ids = list(data["nodes"])
    parents = {i: [] for i in ids}
    for s, t in _links(data):
        if s in parents and t in parents:
            parents[t].append(s)
    depth = {}

    def d(n, seen=()):
        if n in depth:
            return depth[n]
        if n in seen:                      # cycle guard
            return 0
        depth[n] = 0 if not parents[n] else 1 + max(
            d(p, seen + (n,)) for p in parents[n])
        return depth[n]

    for n in ids:
        d(n)
    rows = {}
    for n in ids:
        rows.setdefault(depth[n], []).append(n)
    order = {}
    for lvl in sorted(rows):
        row = rows[lvl]
        if lvl == 0:
            row.sort()
        else:
            # barycentre of parents' x (parents sit in earlier rows)
            row.sort(key=lambda n: (sum(order.get(p, 0.5) for p in parents[n])
                                    / max(1, len(parents[n])), n))
        for i, n in enumerate(row):
            order[n] = (i + 0.5) / len(row)
    width = max(len(r) for r in rows.values()) * CELL_W + 2 * PAD + EV_W
    height = (max(rows) + 1) * ROW_H + 2 * PAD
    pos = {}
    for lvl, row in rows.items():
        for n in row:
            pos[n] = (PAD + order[n] * (width - 2 * PAD - EV_W) + EV_W / 2,
                      PAD + lvl * ROW_H + NODE_H / 2 + 10)
    for evid, ev in data["evidence"].items():
        if ev["claim"] in pos:
            x, y = pos[ev["claim"]]
            pos[evid] = (x + NODE_W / 2 + EV_W / 2 + 10, y + NODE_H / 2 + 14)
    return pos, width, height


def prepare(document, hypothesis=None):
    """The viewer's DATA: `decorated.read` (text from the document, numbers
    from pf) plus pf's enumerator beliefs under the document's recorded
    observations and with nothing observed."""
    from .. import decorated
    data = decorated.read(document, hypothesis=hypothesis)
    text = data.pop("text")
    data["beliefs"], data["beliefs_none"], _observed = _beliefs(text)
    data["semantics"] = C.SEMANTICS
    return data


def _beliefs(document):
    """(marginals under the document's recorded observations, marginals with
    nothing observed, {evidence id: observed state}) by variable id, or
    ({}, {}, {}) without a document or the 1.x package."""
    if not document:
        return {}, {}, {}
    try:
        from ..causal_graph import pf_api
        pf = pf_api()
        from probability_flow.evidence import Evidence
        g = pf.CausalGraph.from_json(document) if isinstance(document, str) \
            else document
        rec = {v: float(d.probabilities[1]) if v.is_binary else None
               for v, d in g.marginals().items()}
        none = {v: float(d.probabilities[1]) if v.is_binary else None
                for v, d in g.marginals(
                    {v: None for v in g.variables if v.is_observed}).items()}
        obs = {v.id: v.observed for v in g.variables
               if isinstance(v, Evidence) and v.is_observed}
        return ({v.id: p for v, p in rec.items() if p is not None},
                {v.id: p for v, p in none.items() if p is not None}, obs)
    except Exception as e:       # noqa: BLE001 — beliefs are a convenience
        errors.internal(e, "the viewer's beliefs")
        return {}, {}, {}
