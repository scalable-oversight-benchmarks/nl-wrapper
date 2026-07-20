"""
Acceptance test for a round trip: does the reconstructed BN match the
original within tolerance?

It compares two legacy-format graphs that share node ids: the reader's
discovered claims are aligned to gold node ids scoring-side, so the
comparison here is by id, not by proposition matching.

Checks, in order:
  1. structure  — same node set; every edge present, none flipped/added/
     removed; node types preserved; edge direction (support/attack/strict)
     preserved; undercut attachments preserved; conjunctive (noisy-AND)
     groups preserved as sets of (member set, target).
  2. prior bins — every prior lands in the original's calibration bin (LR
     magnitude is not checked — only direction, above).
  3. root posterior — |P_orig[root] - P_recovered[root]| <= tol (via pf_core).
"""
import copy

from . import pf_core
from . import calibration as C


def _is_strict(e):
    return e.get("etype") == "strict" or e.get("lr") == C.STRICT_LR


def compare(original, recovered, *, tol=0.2):
    """Return (ok, report_lines). Graphs are legacy dicts sharing node ids."""
    report, ok = [], True

    def fail(msg):
        nonlocal ok
        ok = False
        report.append(f"  FAIL  {msg}")

    def good(msg):
        report.append(f"  ok    {msg}")

    # invented (unaligned) nodes are kept in `recovered` for visibility but
    # excluded from the structural gates — they are measured separately below.
    inv_ids = {n["id"] for n in recovered["nodes"]
               if n.get("origin") == "invented"}
    rec_gold_nodes = [n for n in recovered["nodes"] if n["id"] not in inv_ids]
    rec_gold_edges = [e for e in recovered["edges"]
                      if e["source"] not in inv_ids and e["target"] not in inv_ids]
    rec_gold_conjs = [c for c in recovered.get("conjunctions", [])
                      if c["target"] not in inv_ids
                      and not (set(c["sources"]) & inv_ids)]
    spurious_edges = [e for e in recovered["edges"]
                      if e["source"] in inv_ids or e["target"] in inv_ids]

    # ── nodes ────────────────────────────────────────────────────────────
    report.append("Nodes")
    o_ids = {n["id"] for n in original["nodes"]}
    r_ids = {n["id"] for n in rec_gold_nodes}
    if o_ids - r_ids:
        fail(f"{len(o_ids - r_ids)} node(s) missing from story: "
             f"{sorted(o_ids - r_ids)[:4]}")
    if r_ids - o_ids:
        fail(f"{len(r_ids - o_ids)} unexpected node(s) in story: "
             f"{sorted(r_ids - o_ids)[:4]}")
    if o_ids == r_ids:
        good(f"all {len(o_ids)} nodes present")

    omap = {n["id"]: n for n in original["nodes"]}
    rmap = {n["id"]: n for n in recovered["nodes"]}
    common = o_ids & r_ids

    type_bad = prior_bad = 0
    for nid in common:
        if omap[nid]["ntype"] != rmap[nid]["ntype"]:
            type_bad += 1
            fail(f"node {nid}: ntype {omap[nid]['ntype']} -> "
                 f"{rmap[nid]['ntype']}")
        if C.prior_bin_index(omap[nid].get("prior", 0.5)) != \
                C.prior_bin_index(rmap[nid].get("prior", 0.5)):
            prior_bad += 1
            fail(f"node {nid}: prior {omap[nid].get('prior')} left its bin "
                 f"(recovered {rmap[nid].get('prior')})")
    if not type_bad:
        good("all node types preserved")
    if not prior_bad:
        good("all priors within their bins")

    # ── edges ────────────────────────────────────────────────────────────
    report.append("Edges")
    o_edges = {(e["source"], e["target"]): e for e in original["edges"]}
    r_edges = {(e["source"], e["target"]): e for e in rec_gold_edges}
    removed = set(o_edges) - set(r_edges)
    added = set(r_edges) - set(o_edges)
    flipped = {(s, t) for (s, t) in added if (t, s) in removed}
    removed -= {(t, s) for (s, t) in flipped}
    added -= flipped
    if flipped:
        fail(f"{len(flipped)} edge(s) flipped: {sorted(flipped)}")
    if removed:
        fail(f"{len(removed)} edge(s) missing: {sorted(removed)}")
    if added:
        fail(f"{len(added)} edge(s) invented: {sorted(added)}")
    if not (flipped or removed or added):
        good(f"all {len(o_edges)} edges present, none flipped/added/removed")

    # We only require: strictness preserved, and direction not flipped
    # (support <-> attack). LR magnitude and the rebut/undermine distinction
    # are not checked — structure + direction is what matters.
    def _direction(e):
        if _is_strict(e):
            return "strict"
        return "support" if e["lr"] >= 1.0 else "attack"

    dir_bad = 0
    for key in set(o_edges) & set(r_edges):
        od, rd = _direction(o_edges[key]), _direction(r_edges[key])
        if od != rd:
            dir_bad += 1
            fail(f"edge {key}: direction flipped {od} -> {rd}")
    if not dir_bad:
        good("all edge directions preserved (support/attack/strict); "
             "LR magnitude not checked")

    o_uc = {(s, t, e["undercutter_id"]) for (s, t), e in o_edges.items()
            if e.get("undercutter_id")}
    r_uc = {(s, t, e["undercutter_id"]) for (s, t), e in r_edges.items()
            if e.get("undercutter_id")}
    if o_uc != r_uc:
        fail(f"undercut attachments differ: only-original={o_uc - r_uc} "
             f"only-recovered={r_uc - o_uc}")
    else:
        good(f"all {len(o_uc)} undercut attachments preserved")

    # conjunctive (noisy-AND) groups: gate on the SET of (member set, target)
    # — a group read back as independent supports, a missing group, or an
    # invented one all fail here. Group lr magnitude is not gated (same
    # policy as edges).
    def _cset(conjs):
        return {(frozenset(c["sources"]), c["target"]) for c in conjs}

    o_cj = _cset(original.get("conjunctions") or [])
    r_cj = _cset(rec_gold_conjs)

    def _fmt(cs):
        return sorted("&".join(sorted(m)) + "=>" + t for m, t in cs)

    if o_cj != r_cj:
        fail(f"conjunction groups differ: only-original={_fmt(o_cj - r_cj)} "
             f"only-recovered={_fmt(r_cj - o_cj)}")
    else:
        good(f"all {len(o_cj)} conjunction group(s) preserved")

    # ── reconstruction quality (INFORMATIONAL — measured, not gated) ─────
    # The blind reader can discover claims/links the gold graph doesn't have
    # (writer flavor that reads as claims) or leave nodes stranded. We surface
    # these to measure + calibrate against, without (yet) failing on them.
    report.append("Reconstruction quality (informational)")
    d = recovered.get("diagnostics", {})
    report.append(f"  spurious nodes (discovered, unaligned to any gold): "
                  f"{d.get('spurious_nodes', 0)}; spurious edges (touch one): "
                  f"{len(spurious_edges)}")
    report.append(f"  dangling edges (an end with no node): "
                  f"{d.get('dangling_edges', 0)}")
    report.append(f"  disconnected nodes (no edges): "
                  f"{d.get('disconnected_gold', 0)} gold, "
                  f"{d.get('disconnected_invented', 0)} invented")

    # ── acyclicity (GATES, on the gold-aligned subgraph) ─────────────────
    # A directed cycle makes the recovered graph an invalid Bayesian network;
    # belief propagation can't converge on it, so we detect it up front and
    # never run inference on a cyclic graph.
    report.append("Acyclicity")
    cyc = pf_core.find_cycle(
        rec_gold_nodes,
        rec_gold_edges + [{"source": s, "target": c["target"]}
                          for c in rec_gold_conjs for s in c["sources"]])
    if cyc:
        fail("recovered graph has a directed cycle: " + " -> ".join(cyc)
             + " — skipping inference")
    else:
        good("recovered graph is acyclic (a valid DAG)")

    # ── root posterior (GATES on |Δ| <= tol) ─────────────────────────────
    # Exact priors/LRs are not pinned, but the recovered root belief must land
    # within `tol` of the original's. Skipped when the recovered graph is cyclic
    # (the cycle already failed structurally above).
    report.append("Root posterior")
    root = next(n["id"] for n in original["nodes"] if n["ntype"] == "root")
    # the gold ground truth includes any conjunctive (noisy-AND) groups; the
    # recovered side carries none yet (conjunction recovery is reading-side
    # work and is not gated here).
    P_o = pf_core.run_inference(copy.deepcopy(original["nodes"]),
                                copy.deepcopy(original["edges"]),
                                copy.deepcopy(original.get("conjunctions")))
    if cyc:
        report.append(f"  root: original {P_o[root]:.4f}  recovered n/a "
                      f"(cyclic — inference skipped)")
    else:
        try:
            P_r = pf_core.run_inference(copy.deepcopy(rec_gold_nodes),
                                        copy.deepcopy(rec_gold_edges),
                                        copy.deepcopy(rec_gold_conjs))
            pr = P_r.get(root, float("nan"))
            d = abs(P_o[root] - pr)
            if d > tol:
                fail(f"root posterior |Δ| = {d:.4f} > tol {tol:.4f} "
                     f"(original {P_o[root]:.4f}, recovered {pr:.4f})")
            else:
                good(f"root posterior |Δ| = {d:.4f} <= tol {tol:.4f} "
                     f"(original {P_o[root]:.4f}, recovered {pr:.4f})")
        except Exception as exc:  # any other solve failure -> structural
            fail(f"recovered graph does not solve (structural): {exc}")

    return ok, report
