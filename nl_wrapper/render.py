#!/usr/bin/env python3
"""
Render an ASPIC+/BN graph (pipeline JSON) to a PNG using the
probability-flow package's OWN renderer (`Argument.render`, the argument
view: premises/conclusions/axioms with support/rebut/undermine/strict/
undercut edges on the package's confirming/disconfirming LR colour scale).

Node beliefs are precomputed with LoopySolver and passed in via `values=`,
which makes the package skip its default `marginals()` solve — that path
falls back to a 2**n ExactSolver on non-polytrees and would hang on a loopy
graph.

Labels are the graph's node names. With `brief=True` long labels (e.g. the
output graph's propositions) are shortened to a few words for readability;
the input graph's generic "Node 7" / "Hypothesis" names are already short.

    python -m nl_wrapper.render graph.json -o graph.png [--brief]
"""
import argparse
import copy
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")   # headless

from . import pf_core

# probability-flow 0.x is imported lazily inside render(): the 1.2 package
# shares the import name and has no aspic layer (see pf_core).


def _brief(label, max_words=6, max_chars=44):
    """Shorten a label to a few words for a node box."""
    label = " ".join(str(label).split())
    if len(label) <= max_chars:
        return label
    out = []
    for w in label.split():
        if len(out) >= max_words or len(" ".join(out + [w])) > max_chars:
            break
        out.append(w)
    return " ".join(out) + "…"


def _briefed(graph):
    """Copy with each node label shortened and kept unique."""
    g = copy.deepcopy(graph)
    seen = {}
    for n in g["nodes"]:
        b = _brief(n.get("label") or n["id"])
        if seen.get(b, n["id"]) != n["id"]:
            b = f"{b} [{n['id']}]"
        seen[b] = n["id"]
        n["label"] = b
    return g


def render(graph, out_path, *, title=None, layout="radial", brief=False):
    from probability_flow.aspic.argument import _Claim
    from probability_flow.aspic.compile import _reachable
    from probability_flow.core import LoopySolver
    conjs = graph.get("conjunctions")
    cyc_edges = list(graph["edges"]) + [
        {"source": s, "target": c["target"]}
        for c in conjs or [] for s in c["sources"]]
    if pf_core.find_cycle(graph["nodes"], cyc_edges):
        # the package's layout/compile can't handle a directed cycle
        raise ValueError("graph has a directed cycle; cannot render")
    # display the proposition (the NL claim) when present, else the label/id
    graph = copy.deepcopy(graph)
    for n in graph["nodes"]:
        n["label"] = n.get("proposition") or n.get("label") or n["id"]
    if brief:
        graph = _briefed(graph)
    # the package renderer draws conjunctions natively ("&" edges into the gate)
    arg = pf_core.to_argument(graph["nodes"], graph["edges"], conjs)
    # LoopySolver: exact on a polytree, approximate on loops; avoids the
    # ExactSolver fallback the package's own marginals() would trigger.
    m = LoopySolver(arg.bn).marginals(None)
    claims = [c for c in _reachable(arg.target) if isinstance(c, _Claim)]
    values = {c: float(m[c][1]) for c in claims}
    hyp_p = values[arg.target]
    if title is None:
        title = (f"{len(claims)} nodes, {len(graph['edges'])} edges, "
                 f"hypothesis P={hyp_p:.3f}")
    arg.render(values=values, beliefs=True, legend=True, colorbar=True,
               layout=layout, title=title, path=str(out_path))
    return hyp_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("graph")
    ap.add_argument("-o", "--out")
    ap.add_argument("--layout", default="radial",
                    choices=["radial", "layered"])
    ap.add_argument("--brief", action="store_true",
                    help="shorten long node labels (e.g. propositions)")
    ap.add_argument("--title")
    args = ap.parse_args()
    graph = json.loads(Path(args.graph).read_text())
    out = args.out or (args.graph.rsplit(".", 1)[0] + ".png")
    rp = render(graph, out, title=args.title, layout=args.layout,
                brief=args.brief)
    print(f"Wrote {out}  (hypothesis P = {rp:.4f}, package renderer)")


if __name__ == "__main__":
    main()
