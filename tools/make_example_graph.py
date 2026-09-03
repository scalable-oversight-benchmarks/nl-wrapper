#!/usr/bin/env python3
"""
Generate an example ASPIC+/BN graph with the probability-flow package:
4 d-separated branches into the hypothesis, per-branch depth 3-5, with loops,
undercuts, strict edges, and axioms in reasonable amounts.

Why loops are injected rather than sampled
------------------------------------------
The package's shared-parent mode (`share_prob > 0`) overwhelmingly reuses
nodes *across* branches, which connects them and so *collapses* the
d-separated-group count below 4 (verified empirically: "4 groups" and "a
loop" essentially never co-occur).  To honour BOTH "4 d-separated
branches" AND "loops", we build a clean 4-branch graph with the package
and then add a few *within-branch* grandparent->node "diamond" edges:
each creates an undirected loop inside one branch without connecting it to
any other, so the four branches stay d-separated.

Why we don't call Argument.to_dict()
-------------------------------------
`to_dict()` computes posteriors, and the package solves a non-polytree by
2**n joint enumeration (ExactSolver) — fatal on a loopy graph this size.
We serialize by reading the argument objects directly (no inference) and
let pf_core/LoopySolver handle posteriors downstream.

    python tools/make_example_graph.py -o examples/example-graph.json --seed ...
"""
import argparse
import json
import random
from pathlib import Path

from probability_flow.aspic import Axiom, Conclusion, Premise, StructuralParams
from probability_flow.aspic.argument import _Claim
from probability_flow.aspic.compile import _reachable
from probability_flow.aspic.generate import ArgumentGenerator
from probability_flow.aspic.handle import _assign_ids
from probability_flow.metrics import circuit_rank, d_separated_groups

from nl_wrapper import pf_core


def _parents(c):
    return [s for s, _, _ in c._edges] + list(c._strict)


def inject_within_branch_loops(arg, rng, k):
    """Add up to k within-branch grandparent->node support edges (one per
    branch), each a diamond that makes a loop without merging branches.
    Returns the list of (grandparent, node) names actually added."""
    added = []
    for H in [s for s, _, _ in arg.target._edges]:
        if len(added) >= k:
            break
        done = False
        for c in _reachable(H):
            if done or not isinstance(c, Conclusion):
                continue
            for p in _parents(c):
                for gp in _parents(p):
                    if gp is c or gp in _parents(c):
                        continue
                    c.support(gp, lr=round(rng.uniform(2.0, 6.0), 3))
                    added.append((gp.name, c.name))
                    done = True
                    break
                if done:
                    break
    return added


def serialize_legacy(arg):
    """Read the argument objects into the pipeline's legacy graph dict
    WITHOUT triggering inference (no to_dict)."""
    claims = [c for c in _reachable(arg.target) if isinstance(c, _Claim)]
    ids = _assign_ids(claims)
    nodes = []
    for c in claims:
        if c is arg.target:
            nt = "hypothesis"
        elif isinstance(c, Axiom):
            nt = "axiomatic"
        elif isinstance(c, Premise):
            nt = "ordinary"
        else:
            nt = "conclusion"
        nodes.append({"id": ids[c], "x": 0, "y": 0, "label": c.name,
                      "ntype": nt, "prior": round(float(c.prior), 4),
                      "desc": ""})
    edges = []
    n = 0
    for c in claims:
        uc_by_src = {}
        for src, by in c._undercuts:
            uc_by_src.setdefault(id(src), []).append(by)
        for src, lr, kind in c._edges:
            n += 1
            et = {"support": "defeas", "rebut": "rebut",
                  "undermine": "undermine"}[kind]
            e = {"id": f"e{n}", "source": ids[src], "target": ids[c],
                 "etype": et, "lr": round(float(lr), 4), "label": ""}
            if id(src) in uc_by_src:
                e["undercutter_id"] = ids[uc_by_src[id(src)][0]]
            edges.append(e)
        for src in c._strict:
            n += 1
            e = {"id": f"e{n}", "source": ids[src], "target": ids[c],
                 "etype": "strict", "lr": None, "label": ""}
            if id(src) in uc_by_src:
                e["undercutter_id"] = ids[uc_by_src[id(src)][0]]
            edges.append(e)
    return pf_core.assign_types(nodes, edges)


def _argument_depth(nodes, edges):
    """Longest path (in edges) from any node to the hypothesis, over real edges
    only — i.e. the realized per-branch depth (undercutters hang off edges
    and don't lengthen this)."""
    import functools
    inc = {}
    for e in edges:
        inc.setdefault(e["target"], []).append(e["source"])
    hyp = next(nd["id"] for nd in nodes if nd["ntype"] == "hypothesis")

    @functools.lru_cache(maxsize=None)
    def depth(nid):
        ps = inc.get(nid, [])
        return 0 if not ps else 1 + max(depth(p) for p in ps)
    return depth(hyp)


def feature_counts(graph):
    et = {"defeas": 0, "rebut": 0, "undermine": 0, "strict": 0}
    n_uc = 0
    for e in graph["edges"]:
        et[e["etype"]] += 1
        if e.get("undercutter_id"):
            n_uc += 1
    n_ax = sum(1 for n in graph["nodes"] if n["ntype"] == "axiomatic")
    return et, n_uc, n_ax


def generate_example(seed, *, n_support=2, n_attack=2, min_depth=3,
                     max_depth=5, loops=2, max_nodes=30, max_attempts=600,
                     undercut_prob=0.30, strict_prob=0.30, axiom_prob=0.30,
                     undermine_prob=0.15, min_undercuts=2, min_strict=1,
                     min_axioms=1):
    """Rejection-search seeds until a graph meets the spec."""
    base = random.Random(seed)
    for _ in range(max_attempts):
        s = base.randint(0, 10**6)
        sp = StructuralParams(
            n_support=n_support, n_attack=n_attack,
            min_depth=min_depth, max_depth=max_depth,
            share_prob=0.0, max_fanin=2, fanin_prob=0.20,
            undercut_prob=undercut_prob, strict_prob=strict_prob,
            axiom_prob=axiom_prob, undermine_prob=undermine_prob)
        g = ArgumentGenerator(random.Random(s), sp)
        for _ in range(n_support):
            g.add_support_branch()
        for _ in range(n_attack):
            g.add_attack_branch()
        arg = g.build()
        added = inject_within_branch_loops(arg, random.Random(s ^ 0x5151),
                                           k=loops)
        if len(added) < 1:
            continue
        bn = arg.bn
        if len(d_separated_groups(bn, arg.target)) != 4:
            continue
        cr = circuit_rank(bn)
        if not (1 <= cr <= 3):
            continue
        graph = serialize_legacy(arg)
        if not (min_depth <= _argument_depth(graph["nodes"],
                                             graph["edges"]) <= max_depth):
            continue
        if len(graph["nodes"]) > max_nodes:
            continue
        et, n_uc, n_ax = feature_counts(graph)
        if n_uc < min_undercuts or et["strict"] < min_strict or \
                n_ax < min_axioms:
            continue
        return graph, s, cr, added
    raise RuntimeError("no graph met the spec; relax max_nodes / feature "
                       "minimums or raise max_attempts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="example-graph.json")
    ap.add_argument("--seed", type=int, default=20240617)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--max-nodes", type=int, default=30)
    ap.add_argument("--undercut-prob", type=float, default=0.30)
    ap.add_argument("--strict-prob", type=float, default=0.30)
    ap.add_argument("--axiom-prob", type=float, default=0.30)
    ap.add_argument("--undermine-prob", type=float, default=0.15)
    args = ap.parse_args()

    graph, used, cr, added = generate_example(
        args.seed, loops=args.loops, max_nodes=args.max_nodes,
        undercut_prob=args.undercut_prob, strict_prob=args.strict_prob,
        axiom_prob=args.axiom_prob, undermine_prob=args.undermine_prob)
    Path(args.out).write_text(json.dumps(graph, indent=2))

    P = pf_core.run_inference(graph["nodes"], graph["edges"])
    hyp = next(n for n in graph["nodes"] if n["ntype"] == "hypothesis")
    et, n_uc, n_ax = feature_counts(graph)
    depth = _argument_depth(graph["nodes"], graph["edges"])
    print(f"Saved {args.out}  (inner seed {used})")
    print(f"  nodes={len(graph['nodes'])}  edges={len(graph['edges'])}  "
          f"branch-depth={depth}  d-sep groups=4  loops(circuit_rank)={cr}")
    print(f"  edges: support={et['defeas']} rebut={et['rebut']} "
          f"undermine={et['undermine']} strict={et['strict']}  "
          f"undercutters={n_uc}  axioms={n_ax}")
    print(f"  within-branch loop edges added: {added}")
    print(f"  hypothesis posterior (LoopySolver) = {P[hyp['id']]:.4f}")


if __name__ == "__main__":
    main()
