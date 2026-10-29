#!/usr/bin/env python3
"""Interactive graph viewer CLI — see nl_wrapper.cg_viewer.

    python tools/graph_viewer.py <decorated-dir | decorated-causal-graph.json> \\
        [-o viewer.html] [--title "..."] [--layout tree|layered] [--qc qc_report.json]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for _mod, _repo in (("probability_flow",
                     Path.home() / "Claude" / "probability-flow"),):
    try:
        __import__(_mod)
    except ImportError:
        sys.path.insert(0, str(_repo))

from nl_wrapper.cg_viewer import main  # noqa: E402

if __name__ == "__main__":
    main()
