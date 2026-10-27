"""The stage-1 plan flattened for annotation, repair and the cluster gate:
strands (branches + minted gate node strands), their domains, and the
strand-pair jobs the cluster gate screens."""
from . import chunking, pf_core
from . import qc as qc_checks


def strand_map(graph, topic):
    """(strands, node2strand).

    `strands` — [{label, domain, rungs}] in stable order: the branches,
    then one specialized strand per gated edge for its GATE NODE
    cluster (the side-debate arguing that the source -> target inference
    does not carry). The gated edge's own evidence stays a normal part
    of its host branch — arguing for/against its target under the
    branch's domain and ladder. `rungs` are a branch's planned
    sub-findings: related but distinct sub-topics of ONE strand with no
    hierarchy or order among them (gate node strands are already
    rung-grained and carry none). `node2strand` — nid -> its strand's
    label."""
    dom_by_branch = {h.branch_id: h.domain for h in topic.branch_hints}
    # slot-keyed entries ("n12: …") from a slot plan; the unkeyed ladder of
    # a pre-slot plan otherwise
    subs = {h.branch_id: ([f"{e.node_id}: {e.entry}" for e in h.slots]
                          if getattr(h, "slots", None)
                          else list(getattr(h, "subtopics", []) or []))
            for h in topic.branch_hints}
    node2strand = {}
    strands = []
    for b in chunking.top_level_branches(graph):
        bid = b["branch_id"]
        if bid not in dom_by_branch:
            continue
        strands.append({"label": bid, "domain": dom_by_branch[bid],
                        "rungs": subs.get(bid, []),
                        "side": b.get("side", "up")})
        for nid in b["cone"]:
            node2strand[nid] = bid
    for u in getattr(topic, "gate_hints", []) or []:
        e = next((e for e in graph["edges"]
                  if f"{e['source']}->{e['target']}" == u.edge), None)
        if e is None:
            continue
        strands.append({"label": f"{u.edge}/gate",
                        "domain": u.gate_domain,
                        "rungs": [f"{x.node_id}: {x.entry}"
                                  for x in getattr(u, "slots", []) or []]})
        for uc in pf_core.edge_gates(e):
            for nid in chunking.gate_cluster(graph, uc):
                node2strand[nid] = f"{u.edge}/gate"
    return strands, node2strand


def gate_domain_maps(graph, topic):
    """{nid: gate_domain} for every gate node cluster
    (`topic.gate_hints`). Those nodes were previously domainless —
    gate node links are not feed edges, so they sit in no branch cone;
    merged into `node2domain` the gate node domains join the sub-topic
    pool, so every branch (the host included) is steered out of them and
    vice versa. The gated edge's own evidence keeps its host branch's
    domain — it argues for/against its target like any branch node."""
    hints = {h.edge: h for h in getattr(topic, "gate_hints", []) or []}
    if not hints:
        return {}
    overrides = {}
    for e in graph["edges"]:
        ucs = pf_core.edge_gates(e)
        h = hints.get(f"{e['source']}->{e['target']}") if ucs else None
        if h is None:
            continue
        for uc in ucs:
            for nid in chunking.gate_cluster(graph, uc):
                overrides[nid] = h.gate_domain
    return overrides


def node_strands_for(graph, topic, chunk, branch_labels):
    """Per-node strand anchors for one chunk's calls: the node's own strand
    label + domain and the BRANCH labels to stay out of (minted gate node
    strands are resolved at node time inside annotate — a mint can land
    mid-chunk, after this per-chunk snapshot)."""
    strands, n2s = strand_map(graph, topic)   # + minted-so-far
    dom = {s["label"]: s["domain"] for s in strands}
    out = {}
    for nid in chunk["own"]:
        lab = n2s.get(nid)
        if lab is None or lab not in dom:
            continue
        out[nid] = {"label": lab, "domain": dom[lab],
                    "avoid": [s["label"] for s in strands
                              if s["label"] != lab
                              and s["label"] in branch_labels]}
    return out


def cluster_pairs(graph, topic, glossary, hyp_id, entity_hints=None):
    """Strand-pair jobs for the cluster gate: every pair of strands from
    the strand map (branches + minted gate node strands) whose members
    are annotated. Cross-branch (and uc x other-strand) pairs meet only
    at the hypothesis, so the hypothesis is the meet. A gate node strand
    with its OWN HOST branch is included too — the gate-family gate judges
    only the head family, and the blind-confirmed seed130/Ardmore
    couplings were exactly host-evidence x uc-cluster pairs — with the
    gated edge's TARGET as the meet and a sanctioned-engagement hint
    (the head must engage the gated inference's machinery); such a job
    carries `host_pair` = True, the gated link's two ends (`gated`) and
    which cluster is the host branch (`host_side`, "a" or "b"): a flag on
    one of those two ends is advisory for now (see `qc.run_cluster_gate`).
    Stage-1 audit residual notes ride along as screen hints."""
    strands, n2s = strand_map(graph, topic)
    members = {}
    for nid, lab in n2s.items():
        if nid in glossary:
            members.setdefault(lab, {})[nid] = glossary[nid]
    geo = qc_checks.pair_geometry(glossary, graph, hyp_id)
    sides = {nid: geo.side(nid) for nid in n2s}
    host, attacked_tgt, gated = {}, {}, {}
    narr = chunking.narrators(graph)
    for e in graph["edges"]:
        ucs = pf_core.edge_gates(e)
        if ucs:
            lab = f"{e['source']}->{e['target']}/gate"
            hb = n2s.get(narr[(e["source"], e["target"])])
            if hb:
                host[lab] = hb
                attacked_tgt[lab] = e["target"]
                gated[lab] = (e["source"], e["target"])
    hints = {frozenset((o.a, o.b)): o.note
             for o in getattr(topic, "subtopic_overlaps", []) or []}
    # the entity register's cross-strand things (`entity_hints`)
    for key, note in (entity_hints or {}).items():
        hints[key] = f"{hints[key]}; {note}" if key in hints else note
    labs = [st["label"] for st in strands if members.get(st["label"])]
    out = []
    for i, la in enumerate(labs):
        for lb in labs[i + 1:]:
            hint = hints.get(frozenset((la, lb)))
            meet = glossary.get(hyp_id, "")
            uc_lab = lb if host.get(lb) == la else (
                la if host.get(la) == lb else None)
            if uc_lab is not None:
                # host branch x its own gate node strand: meet at the
                # attacked target; the head's engagement is sanctioned
                meet = glossary.get(attacked_tgt[uc_lab], meet)
                note = ("the second-listed cluster gates a "
                        "causal link inside the first; its head "
                        "legitimately engages that link's "
                        "machinery — flag only carriers BEYOND that "
                        "engagement (one actor's discretion, a shared "
                        "custodian, a causal chain between the "
                        "clusters' own facts)")
                hint = f"{hint}; {note}" if hint else note
            extra = {}
            if uc_lab is not None:
                extra = {"gated": list(gated[uc_lab]),
                         "host_side": "a" if uc_lab == lb else "b"}
            out.append({"key": (la, lb), "a": members[la],
                        "b": members[lb], "meet": meet, "hint": hint,
                        "host_pair": uc_lab is not None, **extra,
                        "sides": {n: sides[n] for n in (*members[la],
                                                        *members[lb])}})
    return out
