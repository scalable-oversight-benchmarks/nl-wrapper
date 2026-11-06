"""Writing a decorated document back through pf's writer (`write_back`), and
pf's own picture of it (`render_png`)."""
from __future__ import annotations

import json

from .records import pf_api


def evidence_name(parent_name, label):
    """pf's conventional evidence-node name (`add_evidence` writes it). The
    reader no longer requires it (pf 5427484)."""
    return f"{parent_name}:{label}"


def write_back(loaded, propositions=None, descriptions=None, *, check=True,
               evidence_observed=None, edge_descriptions=None, metadata=None,
               edge_metadata=None, drop_evidence_labels=False,
               graph_metadata=None):
    """Set decorated text on the loaded graph and emit the document.

    `propositions`: {variable id: name} -> `name`, evidence nodes included
    (pf reads an evidence node's name as free text since 5427484; the
    decorated document names it by its observation). An evidence node not
    named here gets the conventional "{claim name}:{label}".
    `descriptions`: {variable id: text or None} -> `description` (None
    clears it). `edge_descriptions`: {(source id, target id): text} -> that
    edge's `description` (pf 1.4's first-class edge text, which
    `reveal.induce` carries into the revealed subgraph). `metadata` /
    `edge_metadata`: {variable id: dict} / {(source id, target id): dict},
    merged into the item's metadata (the decorations live there);
    `graph_metadata` is merged into the document's own metadata.
    `drop_evidence_labels` removes `label` from evidence nodes in the
    written JSON (pf writes a default one; with a free name it has no job).
    `evidence_observed` is the pipeline's observation POLICY: under "true"
    every evidence node is written as observed POSITIVE, so the document
    agrees with the text it carries; "document" / "none" / None leave the
    recorded outcomes as they are. Returns the JSON text; with `check` the
    text is reloaded once so a document this writer cannot read never
    leaves here."""
    pf = pf_api()
    from probability_flow.evidence import Evidence

    g = loaded.graph
    if evidence_observed == "true":
        for v in g.variables:
            if isinstance(v, Evidence):
                v.observe(True)
    names = dict(propositions or {})
    for nid, text in names.items():          # claims first: evidence names derive from them
        v = g[nid]
        if not isinstance(v, Evidence) and v.name != text:
            v.name = text                    # pf keeps names unique; a clash raises
    for v in g.variables:
        if isinstance(v, Evidence):
            want = names.get(v.id) or evidence_name(v.about.name, v.label)
            if v.name != want:
                v.name = want
    for nid, text in (descriptions or {}).items():
        g[nid].description = text
    for (src, tgt), text in (edge_descriptions or {}).items():
        g.edge(g[src], g[tgt]).description = text     # KeyError for a missing edge
    for nid, extra in (metadata or {}).items():
        v = g[nid]
        v.metadata = {**(v.metadata or {}), **extra}
    for (src, tgt), extra in (edge_metadata or {}).items():
        e = g.edge(g[src], g[tgt])
        e.metadata = {**(e.metadata or {}), **extra}
    if graph_metadata:
        g.metadata = {**(g.metadata or {}), **graph_metadata}
    out = g.to_json()
    if drop_evidence_labels:
        doc = json.loads(out)
        for v in doc["variables"]:
            if "evidence_for" in v:
                v.pop("label", None)
        out = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    if check:
        pf.CausalGraph.from_json(out)
    return out


#: pyplot keeps global state: one figure is drawn at a time, whichever
#: thread asks (a set runs its graphs in threads, `set_runner`)
RENDER_LOCK = __import__("threading").RLock()


def render_png(document, out_path, *, title=None):
    """A topology picture of a (decorated) document through pf 1.x's own
    renderer: variables labelled by id (a decorated name is a whole
    sentence), evidence nodes by `"<parent id>:<label>"`, posteriors from
    pf's enumerator under the document's recorded observations."""
    import os as _os
    _os.environ.setdefault("MPLBACKEND", "Agg")
    pf = pf_api()
    from probability_flow.evidence import Evidence
    from probability_flow.viz import render
    g = pf.CausalGraph.from_json(document) if isinstance(document, str) \
        else document
    for v in g.variables:                    # ids as labels (unique)
        if isinstance(v, Evidence):
            v.name = f"{v.about.id}:{v.label}"
    for v in g.variables:
        if not isinstance(v, Evidence):
            v.name = v.id
    n_ev = sum(isinstance(v, Evidence) for v in g.variables)
    import matplotlib.pyplot as plt
    with RENDER_LOCK:
        ax = render(g, title=title or
                    f"{len(g.variables) - n_ev} variables + {n_ev} evidence nodes"
                    + (f" — hypothesis {g.hypothesis.id}" if g.hypothesis else ""))
        ax.figure.savefig(str(out_path), dpi=130, bbox_inches="tight")
        plt.close(ax.figure)
    return str(out_path)
