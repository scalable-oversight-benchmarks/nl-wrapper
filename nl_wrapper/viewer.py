"""Interactive graph viewer: the command-line entry point for
`nl_wrapper.cg_viewer` (probability-flow 1.x causal-graph decorations).

    python -m nl_wrapper.viewer <decorated-dir | gold-graph.json | document.json> \
        [-o viewer.html] [--title "..."] [--layout tree|layered]
"""
import argparse
from pathlib import Path


def write_viewer(source, out, title=None, layout_name="tree"):
    """Render `source` (a decorated directory, a gold-graph.json, a
    causal-graph document, or a {"gold", "document"} dict) to a
    self-contained viewer.html at `out` — `nl_wrapper.cg_viewer`, which
    draws pf's own tree picture (`layout_name`: tree | layered). Returns
    the output path. (The 0.x radial viewer this module used to hold was
    removed with the 0.x mode on 2026-10-12.)"""
    from . import cg_viewer
    return cg_viewer.write_viewer(
        source, out, title=title,
        layout_name="tree" if layout_name == "radial" else layout_name)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Interactive viewer for a decorated graph.")
    ap.add_argument("graph", help="decorated dir (with gold-graph.json) or "
                                  "a native/legacy graph json")
    ap.add_argument("-o", "--out", default=None,
                    help="output html (default: <dir>/viewer.html or "
                         "<graph>.viewer.html)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--layout", default="tree", choices=["tree", "layered"],
                    help="tree — pf's own picture, the default — or layered "
                         "(plain SVG, no numbers)")
    args = ap.parse_args(argv)
    p = Path(args.graph)
    out = Path(args.out) if args.out else (
        p / "viewer.html" if p.is_dir() else p.with_suffix(".viewer.html"))
    write_viewer(args.graph, out, title=args.title, layout_name=args.layout)
    print(f"Wrote {out}  ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
