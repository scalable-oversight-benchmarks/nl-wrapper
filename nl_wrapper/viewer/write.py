"""Writing the viewer for a document or a run folder (`write_viewer`), the
pictures beside it (`write_pictures`), and the command line (`main`)."""
import argparse
import json
from pathlib import Path

from .. import contracts, errors
from .. import layout as L
from .layout import layout, prepare
from .outsider import final_issues
from .page import build_html
from .qc_issues import issues
from .svg import render_svg


def _load_source(source):
    """(document JSON text, stem) from a decorated causal-graph document —
    a dict, JSON text, a path to it, or an output folder holding it."""
    from ..causal_graph import FORMAT
    if isinstance(source, dict):
        if source.get("format") != FORMAT:
            raise ValueError("viewer renders causal-graph (probability-flow 1.x) "
                             "documents only")
        return json.dumps(source), source.get("name") or ""
    if isinstance(source, str) and source.lstrip().startswith("{"):
        return _load_source(json.loads(source))
    p = Path(source)
    if p.is_dir():
        doc_p = _document_in(p)
        if doc_p is None:
            raise FileNotFoundError(f"no decorated document in {p}")
        return _load_source(json.loads(doc_p.read_text()))[0], p.name
    return _load_source(json.loads(p.read_text()))[0], p.stem


def _document_in(folder):
    """The decorated document in an output folder: the current file name,
    or the one runs before 2026-10-13 used."""
    for name in (L.DOCUMENT_FILE, L.LEGACY_DOCUMENT_FILE):
        if (folder / name).exists():
            return folder / name
    return None


def _report_beside(source):
    """The run's qc_report.json next to a document path or in an output
    folder, as a dict; None for anything else."""
    if isinstance(source, dict) or (isinstance(source, str)
                                    and source.lstrip().startswith("{")):
        return None
    p = Path(source)
    q = (p if p.is_dir() else p.parent) / L.QC_REPORT_FILE
    if not q.exists():
        return None
    return contracts.check_stamp(json.loads(q.read_text()), contracts.QC_REPORT_FORMAT,
                                 contracts.QC_REPORT_VERSION, q)


def write_viewer(source, out, title=None, layout_name="tree", qc_report=None,
                 issues_file=None, ledger=None):
    """Render a decorated causal-graph document (see `_load_source`) to a
    self-contained viewer.html at `out`. `layout_name` is "tree" (default —
    probability-flow's own picture, `viz.render`: causes above effects,
    switches for gates, chips for evidence, engine probabilities; needs
    matplotlib, and falls back to "layered" without it) or "layered"
    (nl-wrapper's plain SVG, causes above effects, no numbers).
    `qc_report` (a dict or a path; default: the qc_report.json beside the
    document) adds the Issues list (`issues`); `issues_file` (an outsider
    issues file, `nl_wrapper.issues`, as a dict or a path) makes it the
    OUTSIDER's viewer instead (final-viewer.html: `outsider`), read from
    the document, that file and the `ledger` (a dict or a path) alone, and
    worded for a reader who knows nothing of the pipeline. Returns the
    output path."""
    document, stem = _load_source(source)
    data = prepare(document)
    final = issues_file is not None
    if final:
        if isinstance(issues_file, (str, Path)):
            issues_file = json.loads(Path(issues_file).read_text())
        if isinstance(ledger, (str, Path)):
            ledger = json.loads(Path(ledger).read_text())
        listed = ((json.loads(document).get("metadata") or {}).get("review") or {}).get("changes")
        data["issues"] = final_issues(issues_file, data, ledger=ledger, changes=listed)
    else:
        if isinstance(qc_report, (str, Path)):
            qc_report = json.loads(Path(qc_report).read_text())
        data["issues"] = issues(qc_report if qc_report is not None
                                else _report_beside(source), data)
    wrap_class = ""
    svg = None
    n_nodes, n_edges = len(data["nodes"]), len(data["edges"])
    if layout_name == "tree":
        try:
            from .. import cg_tree
            svg = cg_tree.render_svg(
                data, document, title=(f"{n_nodes} claims, {n_edges} links" if final
                                       else f"{n_nodes} nodes, {n_edges} edges"))
            wrap_class = "mpl"
        except ImportError:            # no matplotlib
            svg = None
        if svg is None:
            layout_name = "layered"
    if layout_name == "layered":
        pos, width, height = layout(data)
        svg = render_svg(data, pos, width, height)
    elif layout_name == "radial":
        raise ValueError("the radial picture was removed with the 0.x mode; "
                         "causal-graph documents render as a tree (or layered)")
    elif svg is None:
        raise ValueError(f"unknown layout {layout_name!r} (tree | layered)")
    n_unres = sum(bool(x.get("unresolved")) for k in ("nodes", "edges", "gates",
                                                      "evidence", "conj")
                  for x in data[k].values())
    if final:
        def count(n, one, many):
            return f"{n} {one if n == 1 else many}"
        subtitle = " · ".join([count(n_nodes, "claim", "claims"), count(n_edges, "link", "links"),
                               count(len(data["gates"]), "gate", "gates"),
                               count(len(data["evidence"]), "report", "reports")]
                              + ([f"hypothesis {data['hypothesis']}"]
                                 if data.get("hypothesis") else []))
    else:
        subtitle = (f"{n_nodes} nodes · {n_edges} edges · "
                    f"{len(data['gates'])} gate(s) · {len(data['evidence'])} evidence chip(s)"
                    + (f" · hypothesis {data['hypothesis']}" if data.get("hypothesis") else "")
                    + (f" · ⚠ {n_unres} item(s) with unresolved QC issues"
                       if n_unres and not data["issues"] else "")
                    + (" · SKELETON (undecorated: placeholder names, template text)"
                       if data.get("skeleton_only") else ""))
    title = title or (f"{stem or data.get('name') or 'graph'} — "
                      + ("causal-graph skeleton" if data.get("skeleton_only")
                         else "decorated causal graph"))
    out = Path(out)
    out.write_text(build_html(svg, data, title, subtitle, wrap_class=wrap_class, final=final))
    return out


def write_pictures(out, document, *, png=None, viewer=None, title=None, log=print,
                   **viewer_kw):
    """The pictures of a document in folder `out`: the graph's PNG (file
    name `png`) and the viewer page (`viewer`; `viewer_kw` go to
    `write_viewer`, e.g. the QC report or the issues file). Either may be
    None. A picture never fails a run: one that cannot be drawn is logged
    and skipped. Returns the names written."""
    from .. import causal_graph
    out, written = Path(out), []
    if png:
        try:
            causal_graph.render_png(document, out / png, title=title or "")
            written.append(png)
        except Exception as e:  # noqa: BLE001 — a picture of the graph
            errors.internal(e, png)
            log(f"({png} skipped: {e!r})")
    if viewer:
        try:
            write_viewer(document, out / viewer, title=title or None, **viewer_kw)
            written.append(viewer)
        except Exception as e:  # noqa: BLE001
            errors.internal(e, viewer)
            log(f"({viewer} skipped: {e!r})")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Interactive viewer for a decorated causal-graph document.")
    ap.add_argument("graph", help="decorated output folder or a causal-graph "
                                  "document")
    ap.add_argument("-o", "--out", default=None,
                    help="output html (default: <dir>/viewer.html or "
                         "<graph>.viewer.html)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--layout", default="tree", choices=["tree", "layered"],
                    help="tree — pf's own picture, the default — or layered "
                         "(plain SVG, no numbers)")
    ap.add_argument("--qc", default=None,
                    help="the run's qc_report.json (default: the one beside "
                         "the document)")
    args = ap.parse_args(argv)
    p = Path(args.graph)
    out = Path(args.out) if args.out else (
        p / L.VIEWER_FILE if p.is_dir() else p.with_suffix(".viewer.html"))
    write_viewer(args.graph, out, title=args.title, layout_name=args.layout,
                 qc_report=args.qc)
    print(out)
