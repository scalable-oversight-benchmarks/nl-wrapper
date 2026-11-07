"""The package's shape, held by tests so it does not drift back into the
tangle the 2026-11 cleanup undid: which package may import which, and how
big a module or a function may grow.

IMPORT BOUNDARIES. The layers, lowest first:
- base modules (calibration, catalogue, contracts, errors, gating, layout,
  pf_core, schemas, settings, util, …): no package;
- causal_graph/: probability-flow's documents; imports only `errors`;
- stage1/, annotate/, reasons/, qc/: the planner, the writers, the judges;
- stage2/: decoration, which drives them;
- review/: stage 3, which drives stage 2's pieces;
- the runners at the top (runner, pipeline, set_runner).
viewer/ draws a finished run and touches no stage. Only causal_graph/,
viewer/ and cg_tree read probability-flow.

SIZE. A module of at most MODULE_MAX lines; a function body (its docstring
not counted) of at most FUNCTION_MAX lines. The ones over the limit when
this test was written are listed with their size then, as a ceiling: they
may shrink, never grow, and leave the list when they fit."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "nl_wrapper"
PACKAGES = {"annotate", "causal_graph", "qc", "reasons", "review", "stage1", "stage2",
            "viewer"}
RUNNERS = {"runner", "pipeline", "set_runner", "__main__"}
BASE = {"calibration", "catalogue", "contracts", "edit_plan", "errors", "gating", "layout",
        "pf_core", "ranking", "schemas", "set_runner", "settings", "util"}

#: (importer units, imported units it must never import, why)
FORBIDDEN = [
    ({"qc", "reasons", "annotate", "stage1", "causal_graph", "viewer"},
     {"stage2", "review"} | RUNNERS, "a lower layer never reaches up into stage 2, 3 or a runner"),
    ({"stage2"}, {"review"} | RUNNERS, "stage 2 never reaches into stage 3 or a runner"),
    ({"viewer"}, {"stage1", "stage2", "qc", "review", "annotate", "reasons"},
     "the viewer draws a finished run and touches no stage"),
    (BASE, PACKAGES, "a base module imports no package"),
]

MODULE_MAX = 800
FUNCTION_MAX = 80
#: over the limit on 2026-11-07: a ceiling, never to grow
MODULE_CEILING = {"stage2/phases.py": 820, "client.py": 810}
FUNCTION_CEILING = {"runner.py::execute": 98, "review/legality.py::check_proposal": 93,
                    "issues.py::describe": 90, "stage1/replan.py::plan_feedback": 88,
                    "stage1/check.py::audit_plan": 84}


def _unit(path):
    """A file's unit: its package's name, or a top-level module's."""
    parts = path.relative_to(PKG).parts
    return parts[0] if len(parts) > 1 else parts[0][:-3]


def _imports(path):
    """{(unit imported, line)}: every nl_wrapper unit `path` imports, at any
    depth (a function's lazy imports too), and "probability_flow"."""
    here = list(path.relative_to(PKG).parent.parts)
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")
                if top[0] == "probability_flow":
                    out.add(("probability_flow", node.lineno))
                elif top[0] == "nl_wrapper" and len(top) > 1:
                    out.add((top[1], node.lineno))
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".") if node.module else []
            if node.level == 0:
                if mod and mod[0] == "probability_flow":
                    out.add(("probability_flow", node.lineno))
                elif mod and mod[0] == "nl_wrapper":
                    names = mod[1:2] or [a.name for a in node.names]
                    out.update((n, node.lineno) for n in names)
                continue
            base = here[:len(here) - (node.level - 1)] if node.level > 1 else here
            target = base + mod
            if target:
                out.add((target[0], node.lineno))
            else:                                     # `from . import x` at the top
                out.update((a.name, node.lineno) for a in node.names)
    return out


def _files():
    return sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)


def test_only_the_graph_readers_import_probability_flow():
    allowed = {"causal_graph", "viewer", "cg_tree"}
    bad = [f"{p.relative_to(PKG)}:{line}" for p in _files()
           for u, line in _imports(p) if u == "probability_flow" and _unit(p) not in allowed]
    assert not bad, f"probability-flow is read through causal_graph only: {bad}"


def test_causal_graph_imports_nothing_of_nl_wrapper_but_errors():
    bad = [f"{p.relative_to(PKG)}:{line} imports {u}"
           for p in _files() if _unit(p) == "causal_graph"
           for u, line in _imports(p) if u not in ("causal_graph", "errors", "probability_flow")]
    assert not bad, bad


def test_no_layer_imports_upward():
    bad = []
    for p in _files():
        me = _unit(p)
        for importers, banned, why in FORBIDDEN:
            if me not in importers:
                continue
            bad += [f"{p.relative_to(PKG)}:{line} imports {u} ({why})"
                    for u, line in _imports(p) if u in banned and u != me]
    assert not bad, "\n".join(bad)


def _function_lengths():
    """{"path::name": body lines, its docstring left out}."""
    out = {}
    for p in _files():
        rel = str(p.relative_to(PKG))
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                doc = (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                       and isinstance(body[0].value.value, str))
                start = (body[1].lineno if len(body) > 1 else node.end_lineno) if doc \
                    else body[0].lineno
                key = f"{rel}::{node.name}"
                out[key] = max(out.get(key, 0), node.end_lineno - start + 1)
    return out


def test_no_module_grows_past_its_limit():
    over = {}
    for p in _files():
        rel, n = str(p.relative_to(PKG)), len(p.read_text().splitlines())
        cap = MODULE_CEILING.get(rel, MODULE_MAX)
        if n > cap:
            over[rel] = f"{n} lines > {cap}: split it by concept"
    assert not over, over


def test_no_function_grows_past_its_limit():
    lengths = _function_lengths()
    over = {k: f"{n} lines > {FUNCTION_CEILING.get(k, FUNCTION_MAX)}"
            for k, n in lengths.items() if n > FUNCTION_CEILING.get(k, FUNCTION_MAX)}
    assert not over, f"split these into named steps: {over}"


def test_the_ceilings_list_only_what_is_still_over():
    """A listed module or function that now fits leaves the list, so the
    ceiling cannot quietly hold room for it to grow back."""
    lengths = _function_lengths()
    sizes = {str(p.relative_to(PKG)): len(p.read_text().splitlines()) for p in _files()}
    stale = [k for k in MODULE_CEILING if sizes.get(k, 0) <= MODULE_MAX]
    stale += [k for k in FUNCTION_CEILING if lengths.get(k, 0) <= FUNCTION_MAX]
    assert not stale, f"fits now, remove from the ceiling list: {stale}"
