"""The stage-1 plan's strands as the later stages read them: which strand
each claim belongs to (the claim writer's strand-mates, the prop-variety
net's cross-strand criterion), and the strand-pair jobs the cluster gate
screens."""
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
    hints = list(getattr(topic, "branch_hints", None) or [])
    dom_by_branch = {h.branch_id: h.domain for h in hints}
    # slot-keyed entries ("n12: …") from a slot plan; the unkeyed ladder of
    # a pre-slot plan otherwise
    subs = {h.branch_id: ([f"{e.node_id}: {e.entry}" for e in h.slots]
                          if getattr(h, "slots", None)
                          else list(getattr(h, "subtopics", []) or []))
            for h in hints}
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


def cluster_pairs(graph, topic, glossary, hyp_id, entity_hints=None):
    """Strand-pair jobs for the cluster gate: every pair of strands from
    the strand map (branches + the planned gate strands) whose members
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
