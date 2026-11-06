"""Reading a decorated causal-graph document (the document-format design doc).

`read(document)` gathers, per claim, causal edge, gate, constitutive part and
evidence node, the text the document carries — names, descriptions and
`metadata.decorations` ({numeric, template, fuzzy}) — together with the
numbers pf gives through the adapter (`causal_graph.load` / `skeleton`).
The viewer (`viewer`) and the calibration tools read documents through
it; nothing here rebuilds an intermediate graph format.

Items are keyed as the viewer wires them: causal edges by the adapter's
`e{i}`, gates by "gate|source->target", constitutive parts by
"part->whole", evidence by the evidence node's id (each record names its
`claim`)."""
import json

from . import calibration as C
from . import causal_graph, describe


def _dec(item):
    """An item's decorations ({numeric, template, fuzzy}) or {}."""
    return ((item or {}).get("metadata") or {}).get("decorations") or {}


def read(document, hypothesis=None):
    """Everything a reader of a decorated causal-graph document needs (JSON
    text or dict): text from the document itself — names, descriptions and
    `metadata.decorations` — and numbers from pf through the adapter
    (`causal_graph.load`: starting credences, odds factors, gates and their
    effect, evidence likelihoods, definitions). An undecorated document
    reads too: its names stand in for propositions and every template is
    computed from the numbers (`skeleton_only`)."""
    text = document if isinstance(document, str) else json.dumps(document)
    doc = json.loads(text)
    L = causal_graph.load(text, hypothesis=hypothesis)
    sk = causal_graph.skeleton(L, evidence_observed="document")
    V = {v["id"]: v for v in doc["variables"]}
    E = {(e["source"], e["target"]): e for e in doc["edges"]}
    decorated = any(_dec(x) for x in [*doc["variables"], *doc["edges"]])
    name = {nid: V[nid]["name"] for nid in L.nodes}
    q = {nid: describe.quote(t) for nid, t in name.items()}
    nodes = _read_claims(sk, V, name)
    edges, eid_of = _read_links(sk, E, name, q, nodes)
    gates = _read_gates(sk, E, q, nodes, edges, eid_of)
    evidence = _read_reports(sk, V, E, q, nodes)
    conj = _read_parts(sk, E, q, nodes)
    _mark_unresolved(V, E, nodes, edges, gates, evidence, conj)
    # every item's `metadata.decorations` as one record: the generated
    # text is the blurb (claims), the relation (causal edges) or the reason
    # (gates, evidence, constitutive parts); `description` is the item's
    # composed text (template + generated text)
    for items in (nodes, edges, gates, evidence, conj):
        for x in items.values():
            x["decorations"] = {
                "numeric": x["numeric"], "template": x["template"],
                "fuzzy": x.get("blurb") or x.get("relation") or x.get("reason")}
    return {"nodes": nodes, "edges": edges, "gates": gates, "evidence": evidence,
            "conj": conj, "hypothesis": sk.get("hypothesis"),
            "skeleton_only": not decorated, "name": doc.get("name") or "",
            "text": text}


def _read_claims(sk, V, name):
    nodes = {}
    for n in sk["nodes"]:
        nid, v = n["id"], V[n["id"]]
        dec = _dec(v)
        tmpl = dec.get("template") or describe.claim_template(n)
        nodes[nid] = {
            "proposition": name[nid], "description": v.get("description") or tmpl,
            "credence": n.get("credence"), "kind": n.get("kind"),
            "operator": n.get("operator"), "hypothesis": bool(n.get("hypothesis")),
            "blurb": dec.get("fuzzy") or None,
            "template": tmpl, "numeric": dec.get("numeric") or describe.claim_numeric(n),
            "in": [], "out": [], "gates": [], "gated": [], "parts_of": [],
            "constituents": [], "evidence": None}
    return nodes


def _read_links(sk, E, name, q, nodes):
    """(the causal links, {(source, target): link id})."""
    edges, eid_of = {}, {}
    for e in sk["edges"]:
        s, t = e["source"], e["target"]
        dec, de = _dec(E.get((s, t))), E.get((s, t)) or {}
        tmpl = dec.get("template") or describe.factor_template(e["up"], e["down"], q[s], q[t])
        edges[e["id"]] = {
            "source": s, "target": t, "up": e["up"], "down": e["down"],
            "proposition": describe.edge_text(e, name[s], name[t])[0],
            "description": de.get("description") or tmpl, "relation": dec.get("fuzzy") or None,
            "template": tmpl,
            "numeric": (dec.get("numeric")
                        or describe.factor_numeric(e["up"], e["down"], q[s], q[t])),
            "effect": C.factor_phrase(e["up"], e["down"], t), "gate": None}
        eid_of[(s, t)] = e["id"]
        nodes[s]["out"].append(e["id"])
        nodes[t]["in"].append(e["id"])
    return edges, eid_of


def _read_gates(sk, E, q, nodes, edges, eid_of):
    gates = {}
    for g in sk.get("gates") or []:
        key = f"{g['node']}|{g['source']}->{g['target']}"
        de = E.get((g["node"], g["target"])) or {}
        dec = _dec(de)
        args = (g, q[g["node"]], q[g["source"]], q[g["target"]])
        tmpl = dec.get("template") or describe.gate_template(*args)
        eid = eid_of.get((g["source"], g["target"]))
        gates[key] = {"node": g["node"], "source": g["source"], "target": g["target"],
                      "up": g.get("up"), "down": g.get("down"), "effect": g.get("effect"),
                      "description": de.get("description") or tmpl,
                      "reason": dec.get("fuzzy") or None, "template": tmpl,
                      "numeric": dec.get("numeric") or describe.gate_numeric(*args),
                      "edge": eid, "phrase": C.factor_phrase(g["up"], g["down"], g["target"])}
        nodes[g["node"]]["gates"].append(key)
        if eid:
            edges[eid]["gate"] = key
            nodes[g["source"]]["gated"].append(key)
    return gates


def _read_reports(sk, V, E, q, nodes):
    evidence = {}
    for cid, ev in (sk.get("evidence") or {}).items():
        evid, v = ev["id"], V[ev["id"]]
        de = E.get((cid, evid)) or {}
        dec = _dec(de)
        tmpl = dec.get("template") or describe.evidence_template(ev, q[cid])
        # the observation is the evidence node's name in the decoration
        # format; an earlier document kept it in the description
        obs = v["name"] if dec else (v.get("description") or v["name"])
        evidence[evid] = {
            "claim": cid, "label": v.get("label") or "evidence", "observation": obs,
            "description": de.get("description") or tmpl, "reason": dec.get("fuzzy") or None,
            "template": tmpl,
            "numeric": dec.get("numeric") or describe.evidence_numeric(ev, q[cid]),
            "p_if": ev.get("p_if"), "p_if_not": ev.get("p_if_not"),
            "lr_plus": ev.get("lr_plus"), "observed": v.get("observed"),
            "factor": ev.get("factor"), "states": ev.get("states"), "rows": ev.get("rows")}
        nodes[cid]["evidence"] = evid
    return evidence


def _read_parts(sk, E, q, nodes):
    conj = {}
    for c in sk.get("conjunctions") or []:
        t = c["target"]
        for s in c["sources"]:
            de = E.get((s, t)) or {}
            dec = _dec(de)
            op, leak = c.get("operator"), c.get("leak") or 0.0
            tmpl = (dec.get("template")
                    or describe.constituent_template(op, q[s], q[t], leak))
            conj[f"{s}->{t}"] = {
                "source": s, "target": t, "operator": op, "leak": leak,
                "description": de.get("description") or tmpl, "reason": dec.get("fuzzy") or None,
                "template": tmpl,
                "numeric": (dec.get("numeric")
                            or describe.constituent_numeric(op, q[s], q[t], leak))}
            nodes[s]["parts_of"].append(t)
            nodes[t]["constituents"].append(s)
    return conj


def _mark_unresolved(V, E, nodes, edges, gates, evidence, conj):
    """The QC issues an item shipped with (`metadata.unresolved`; claims on
    the variable, every other item on its edge — a gate's on the gate
    node's edge, a report's on the claim -> evidence edge)."""
    def _unres(x):
        return list(((x or {}).get("metadata") or {}).get("unresolved") or [])
    for nid, n in nodes.items():
        n["unresolved"] = _unres(V.get(nid))
    for e in edges.values():
        e["unresolved"] = _unres(E.get((e["source"], e["target"])))
    for g in gates.values():
        g["unresolved"] = _unres(E.get((g["node"], g["target"])))
    for evid, ev in evidence.items():
        ev["unresolved"] = _unres(E.get((ev["claim"], evid)))
    for c in conj.values():
        c["unresolved"] = _unres(E.get((c["source"], c["target"])))
