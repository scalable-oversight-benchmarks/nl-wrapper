"""The decorated document: the 1.x causal-graph document written through
pf's writer in the decoration format (docs/document-format.md), every item
carrying `metadata.decorations = {numeric, template, fuzzy}` and, when it
shipped with an unresolved QC issue, `metadata.unresolved`."""
from . import catalogue, causal_graph, describe, reasons

#: which outcome a report is written for (causal_graph.EVIDENCE_OBSERVED)
EVIDENCE_OBSERVED = causal_graph.EVIDENCE_OBSERVED


def issue_targets(check, f):
    """The document items one final-text issue concerns
    (`catalogue.targets`)."""
    return catalogue.targets(check, f)


def write_document(loaded, gold, log=None, qc_final=None, setting=None):
    """The decorated 1.x document, written through pf's writer in the
    decoration format (the document-format design doc). `qc_final` (the QC
    report's `final` section) marks every item whose text shipped with an
    unresolved issue. `setting` (the topic's world line) is stated in the
    hypothesis's text — where a reader sees it — and kept as the
    document's `metadata.setting`. Returns the JSON text."""
    return causal_graph.write_back(
        loaded, evidence_observed=EVIDENCE_OBSERVED, drop_evidence_labels=True,
        graph_metadata={"setting": setting} if setting else None,
        **_document_fields(gold, log=log,
                           unresolved=unresolved_items(qc_final or {}),
                           setting=setting))


def unresolved_items(final):
    """{item: [one line per issue]} for every issue on the final text (the
    QC report's `final` section: the deterministic nets, every judged check's
    remaining failures, edges left without relation text). Advisory flags
    and judge errors are not issues."""
    out = {}

    def add(check, f):
        if isinstance(f, dict):
            kind = f.get("kind")
            note = (f.get("note") or f.get("carrier") or f.get("phrase")
                    or "flagged")
        else:
            kind, note = None, {"unreasoned_edges": "no relation text was "
                                                    "generated"}.get(check, "flagged")
        label = check + (f" ({kind})" if kind and kind != check else "")
        line = " ".join(f"{label}: {note}".split())
        for item in issue_targets(check, f):
            lines = out.setdefault(item, [])
            if line not in lines:
                lines.append(line)

    for k in (*catalogue.SCREEN_CHECKS, "unreasoned_edges"):
        for f in final.get(k) or []:
            add(k, f)
    # texts that were never written (reports, starting credences, gate and
    # part texts; unreasoned edges are listed above)
    for group, ids in (final.get("unwritten") or {}).items():
        for ident in ids:
            item = ({"evidence": ("evidence", ident), "blurb": ("node", ident),
                     "constituent": ("node", ident)}.get(group)
                    or ("edge", tuple(ident.split("->")[0::2])))
            lines = out.setdefault(item, [])
            what = {"evidence": "report", "blurb": "starting-credence text",
                    "gate_text": "gate text", "constituent": "part text"}.get(group, group)
            line = f"unwritten: no {what} was ever written — generation failed"
            if line not in lines:
                lines.append(line)
    for k in catalogue.JUDGED_CHECKS:
        for f in (final.get(k) or {}).get("remaining") or []:
            add(k, f)
    return out


def _document_fields(gold, log=None, unresolved=None, setting=None):
    """write_back's keyword arguments for the decoration format: every
    claim and every edge gets `metadata.decorations = {numeric, template,
    fuzzy}` and `description` = template + fuzzy; a claim's `name` is its
    proposition; an evidence node is NAMED by its observation and carries
    no decorations or description — its bearing on the claim is decorated
    on the claim -> evidence edge. An item that shipped with unresolved QC
    issues (`unresolved`, from `unresolved_items`) also gets
    `metadata.unresolved`: one line per issue."""
    names, descs, meta, edescs, emeta = {}, {}, {}, {}, {}

    def dec(numeric, template, fuzzy):
        return {"decorations": {"numeric": numeric, "template": template,
                                "fuzzy": fuzzy or ""}}

    nodes = {n["id"]: n for n in gold["nodes"]}
    prop = {nid: n["proposition"] for nid, n in nodes.items()}
    # claims
    for nid, n in nodes.items():
        tmpl = describe.claim_template(n, setting)
        fuzzy = reasons.strip_blurb_frame(n.get("credence_reason"), n["proposition"])
        names[nid] = n["proposition"]
        descs[nid] = describe.compose_description(tmpl, fuzzy)
        meta[nid] = dec(describe.claim_numeric(n, setting), tmpl, fuzzy)
    # causal edges
    for e in gold["edges"]:
        key = (e["source"], e["target"])
        s, t = describe.quote(prop[e["source"]]), describe.quote(prop[e["target"]])
        tmpl = describe.factor_template(e["up"], e["down"], s, t)
        fuzzy = e.get("relation_reason") or ""
        edescs[key] = describe.compose_description(tmpl, fuzzy)
        emeta[key] = dec(describe.factor_numeric(e["up"], e["down"], s, t), tmpl, fuzzy)
    # constitutive edges (part -> whole)
    for c in gold.get("conjunctions") or []:
        if not c.get("operator"):
            continue
        t = describe.quote(prop[c["target"]])
        for part, rec in (c.get("parts") or {}).items():
            s = describe.quote(prop[part])
            tmpl = rec.get("template") or describe.constituent_template(
                c["operator"], s, t, c.get("leak") or 0.0)
            fuzzy = rec.get("reason") or ""
            key = (part, c["target"])
            edescs[key] = describe.compose_description(tmpl, fuzzy)
            emeta[key] = dec(describe.constituent_numeric(
                c["operator"], s, t, c.get("leak") or 0.0), tmpl, fuzzy)
    # gate edges (the gate node -> the target of the edge it modulates)
    for gt in gold.get("gates") or []:
        g = describe.quote(prop[gt["node"]])
        s, t = describe.quote(prop[gt["source"]]), describe.quote(prop[gt["target"]])
        tmpl = gt.get("gate_template") or describe.gate_template(gt, g, s, t)
        fuzzy = gt.get("gate_reason") or ""
        key = (gt["node"], gt["target"])
        edescs[key] = describe.compose_description(tmpl, fuzzy)
        emeta[key] = dec(describe.gate_numeric(gt, g, s, t), tmpl, fuzzy)
    # evidence: the node is named by its observation; the claim -> evidence
    # edge carries the report's bearing on its claim
    taken = set(names.values())
    for cid, ev in (gold.get("evidence") or {}).items():
        cq = describe.quote(prop[cid])
        obs = ev.get("observation") if ev.get("observation_reason") else None
        if obs and obs not in taken:
            names[ev["id"]] = obs
            taken.add(obs)
        elif obs and log:
            log(f"evidence {ev['id']}: observation duplicates another name; "
                f"kept the conventional name")
        descs[ev["id"]] = None
        tmpl = ev.get("observation_template") or describe.evidence_template(ev, cq)
        fuzzy = ev.get("observation_effect") or ""
        key = (cid, ev["id"])
        edescs[key] = describe.compose_description(tmpl, fuzzy)
        emeta[key] = dec(describe.evidence_numeric(ev, cq), tmpl, fuzzy)
    evidence_edge = {cid: (cid, ev["id"]) for cid, ev in (gold.get("evidence") or {}).items()}
    for (kind, ref), lines in (unresolved or {}).items():
        target = (meta.get(ref) if kind == "node" else
                  emeta.get(evidence_edge.get(ref)) if kind == "evidence" else
                  emeta.get(ref))
        if target is None:
            if log:
                log(f"unresolved issue on {kind} {ref} has no document item: "
                    f"{lines[0]}")
            continue
        target["unresolved"] = lines
    return {"propositions": names, "descriptions": descs, "metadata": meta,
            "edge_descriptions": edescs, "edge_metadata": emeta}
