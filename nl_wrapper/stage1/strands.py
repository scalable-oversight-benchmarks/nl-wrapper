"""The stage-1 plan's strands as the later stages read them: which strand
each claim belongs to (the claim writer's strand-mates, the prop-variety
net's cross-strand criterion), and the strand-pair jobs the cluster check
screens."""
from .. import pf_core
from .. import qc as qc_checks
from . import structure


def strand_map(graph, topic):
    """(strands, node2strand).

    `strands` — [{label, side}] in stable order: the branches the plan
    covers, then one strand per planned gate strand for its GATE NODE
    cluster (the side-debate on how the gated link operates). The gated
    edge's own evidence stays a normal part of its host branch.
    `node2strand` — nid -> its strand's label."""
    planned = {h.branch_id for h in getattr(topic, "branch_hints", None) or []}
    node2strand = {}
    strands = []
    for b in structure.top_level_branches(graph):
        bid = b["branch_id"]
        if bid not in planned:
            continue
        strands.append({"label": bid, "side": b.get("side", "up")})
        for nid in b["cone"]:
            node2strand[nid] = bid
    for u in topic.gate_strands:
        e = next((e for e in graph["edges"]
                  if f"{e['source']}->{e['target']}" == u.edge), None)
        if e is None:
            continue
        strands.append({"label": f"{u.edge}/gate", "side": "gate"})
        for gate_node in pf_core.edge_gates(e):
            for nid in structure.gate_cluster(graph, gate_node):
                node2strand[nid] = f"{u.edge}/gate"
    return strands, node2strand


def cluster_pairs(graph, topic, glossary, hyp_id, entity_hints=None):
    """Strand-pair jobs for the cluster check: every pair of strands from
    the strand map (branches + the planned gate strands) whose members
    are annotated. Cross-branch (and gate x other-strand) pairs meet only
    at the hypothesis, so the hypothesis is the meet. A gate node strand
    with its OWN HOST branch is included too — the gate-family check judges
    only the head family (D-14) — with the
    gated edge's TARGET as the meet and a sanctioned-engagement line
    (`host_note`: the head must engage the gated inference's machinery);
    such a job carries `host_pair` = True, the gated link's two ends
    (`gated`) and which cluster is the host branch (`host_side`, "a" or
    "b"): a flag on one of those two ends is advisory: that pair is owned
    by the gate-family and gate-alone checks (see `qc.run_cluster_check`).
    Stage-1 audit residual notes and the entity register's notes ride
    along as screen hints (`hint`)."""
    strands, n2s = strand_map(graph, topic)
    members = {}
    for nid, lab in n2s.items():
        if nid in glossary:
            members.setdefault(lab, {})[nid] = glossary[nid]
    geo = qc_checks.pair_geometry(glossary, graph, hyp_id)
    sides = {nid: geo.side(nid) for nid in n2s}
    host, gated_tgt, gated = {}, {}, {}
    narr = structure.narrators(graph)
    for e in graph["edges"]:
        gnodes = pf_core.edge_gates(e)
        if gnodes:
            lab = f"{e['source']}->{e['target']}/gate"
            hb = n2s.get(narr[(e["source"], e["target"])])
            if hb:
                host[lab] = hb
                gated_tgt[lab] = e["target"]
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
            gate_lab = lb if host.get(lb) == la else (
                la if host.get(la) == lb else None)
            extra = {}
            if gate_lab is not None:
                # host branch x its own gate node strand: meet at the
                # gated target; the head's engagement is sanctioned. The
                # gate strand is either cluster (a nested gate's host is
                # a gate strand that may be listed later, J-34)
                meet = glossary.get(gated_tgt[gate_lab], meet)
                gate_c, host_c = (("SECOND", "FIRST") if gate_lab == lb
                                  else ("FIRST", "SECOND"))
                extra = {"gated": list(gated[gate_lab]),
                         "host_side": "a" if gate_lab == lb else "b",
                         "host_note": (
                             f"The {gate_c} cluster is a gate on a causal link "
                             f"inside the {host_c}: its claims may name that "
                             f"link's own machinery by design. Flag only "
                             f"carriers BEYOND that (one actor in both, a "
                             f"shared custodian, a causal chain between the "
                             f"clusters' own facts).")}
            out.append({"key": (la, lb), "a": members[la],
                        "b": members[lb], "meet": meet, "hint": hint,
                        "host_pair": gate_lab is not None, **extra,
                        "sides": {n: sides[n] for n in (*members[la],
                                                        *members[lb])}})
    return out
