#!/usr/bin/env python3
"""
Minimal ASPIC+/BN graph generator built on the `probability-flow` package.

probability-flow is the source of truth for graph generation; this script
wraps its `generate()` and writes the result in the pipeline's on-disk JSON
format (via pf_core, which also re-derives the ASPIC+ types using the
package's conventions).  The output JSON is a valid input to
`python -m nl_wrapper`.

Requires Python >=3.11 (probability-flow's floor).  Run from the repo root
with nl_wrapper importable (e.g. after `pip install -e .`):

    python tools/generate_graph.py -o sample-graph.json --seed 42
"""
import argparse
import json
from pathlib import Path

from nl_wrapper import pf_core
from probability_flow.aspic import (generate, StructuralParams,
                                    DifficultyTargets)


def main():
    ap = argparse.ArgumentParser(
        description="Generate an ASPIC+/BN graph with probability-flow "
                    "and save it in the story pipeline's JSON format.")
    ap.add_argument("-o", "--out", default="sample-graph.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-support", type=int, default=2,
                    help="number of supporting d-separated branches")
    ap.add_argument("--n-attack", type=int, default=1,
                    help="number of attacking d-separated branches")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--undercut-prob", type=float, default=0.15)
    ap.add_argument("--strict-prob", type=float, default=0.1)
    ap.add_argument("--target-posterior", type=float, default=None,
                    help="calibrate the root prior to hit this posterior")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    structural = StructuralParams(
        n_support=args.n_support, n_attack=args.n_attack,
        max_depth=args.max_depth, undercut_prob=args.undercut_prob,
        strict_prob=args.strict_prob)
    targets = DifficultyTargets(target_posterior=args.target_posterior)

    arg = generate(seed=args.seed, structural=structural, targets=targets,
                   verbose=args.verbose)
    graph = pf_core.from_native(arg.to_dict())

    Path(args.out).write_text(json.dumps(graph, indent=2))
    root = next(n for n in graph["nodes"] if n["ntype"] == "root")
    P = pf_core.run_inference(graph["nodes"], graph["edges"])
    n_uc = sum(1 for e in graph["edges"] if e.get("undercutter_id"))
    print(f"Saved {args.out}: {len(graph['nodes'])} nodes, "
          f"{len(graph['edges'])} edges, {n_uc} undercuts "
          f"(seed {args.seed}, root posterior {P[root['id']]:.4f})")


if __name__ == "__main__":
    main()
