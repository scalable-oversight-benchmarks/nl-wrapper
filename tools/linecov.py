"""Line coverage of nl_wrapper/ and tools/ without a coverage package:
a pytest plugin on Python 3.12's sys.monitoring (each line reports once,
then its event is disabled, so the suite runs at about normal speed), and
a report.

    PYTHONPATH=tools:<probability-flow> python -m pytest -q -p linecov
    python tools/linecov.py linecov.json > linecov-report.txt

The plugin writes the lines run to $LINECOV_OUT (default linecov.json in
the working directory). The report lists every module's executable lines,
those run, and the unrun stretches of 4+ lines with their function."""
import ast
import collections
import json
import os
import sys

ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), "..")) + os.sep
DIRS = (ROOT + "nl_wrapper" + os.sep, ROOT + "tools" + os.sep)
_HIT = set()
_M = getattr(sys, "monitoring", None)


def _line(code, line):
    if code.co_filename.startswith(DIRS):
        _HIT.add((code.co_filename, line))
    return _M.DISABLE


def pytest_configure(config):
    _M.use_tool_id(_M.COVERAGE_ID, "nlw-linecov")
    _M.register_callback(_M.COVERAGE_ID, _M.events.LINE, _line)
    _M.set_events(_M.COVERAGE_ID, _M.events.LINE)


def pytest_unconfigure(config):
    _M.set_events(_M.COVERAGE_ID, 0)
    _M.free_tool_id(_M.COVERAGE_ID)
    with open(os.environ.get("LINECOV_OUT", "linecov.json"), "w") as fh:
        json.dump(sorted(_HIT), fh)


# ── the report ──────────────────────────────────────────────────────────────
def _executable(path):
    src = open(path).read()
    lines = set()

    def walk(co):
        lines.update(ln for _s, _e, ln in co.co_lines() if ln is not None)
        for c in co.co_consts:
            if hasattr(c, "co_lines"):
                walk(c)
    walk(compile(src, path, "exec"))
    return lines, ast.parse(src)


def _enclosing(tree):
    spans = [(n.lineno, n.end_lineno, n.name) for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def name(ln):
        inner = [(a, n) for a, b, n in spans if a <= ln <= b]
        return max(inner)[1] if inner else "<module>"
    return name


def report(hits_path, out=sys.stdout):
    hit = collections.defaultdict(set)
    for f, ln in json.load(open(hits_path)):
        hit[f].add(ln)
    mods, gaps = [], []
    for d in ("nl_wrapper", "tools"):
        for fn in sorted(os.listdir(ROOT + d)):
            if not fn.endswith(".py"):
                continue
            p = os.path.realpath(ROOT + d + os.sep + fn)
            ex, tree = _executable(p)
            h = hit.get(p, set()) & ex
            mods.append((f"{d}/{fn}", len(ex), len(h)))
            name, run = _enclosing(tree), []
            for ln in sorted(ex - h) + [None]:
                if run and (ln is None or ln != run[-1] + 1 or name(ln) != name(run[0])):
                    gaps.append((f"{d}/{fn}", run[0], run[-1], len(run), name(run[0])))
                    run = []
                if ln is not None:
                    run.append(ln)
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p(f"{'module':32} {'lines':>6} {'run':>6} {'%':>5} {'unrun':>6}")
    for group in ("nl_wrapper/", "tools/"):
        rows = [m for m in mods if m[0].startswith(group)]
        for m, e, h in sorted(rows, key=lambda r: -(r[1] - r[2])):
            p(f"{m:32} {e:6} {h:6} {100 * h / max(e, 1):5.0f} {e - h:6}")
        e, h = sum(r[1] for r in rows), sum(r[2] for r in rows)
        p(f"{group + ' total':32} {e:6} {h:6} {100 * h / max(e, 1):5.1f} {e - h:6}\n")
    p("# unrun stretches of 4+ executable lines, largest first "
      "(file:first-last, lines, function)")
    for f, a, b, n, fn in sorted(gaps, key=lambda g: -g[3]):
        if n >= 4:
            p(f"{f}:{a}-{b}\t{n}\t{fn}")


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else "linecov.json")
