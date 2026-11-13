#!/usr/bin/env python3
"""One table over many run folders: did each graph finish, what it shipped
(issues by severity and status), what each review round left, and how far
the review moved the hypothesis's probability with everything revealed,
against the range the benchmark built the graph for. Reads run folders
only: no model call, and nothing is written but `--json`.

    python tools/rollup.py <folder> [...] [--max-major N] [--json out.json]

A folder is a run folder (it holds run-config.json) or holds run folders
up to two levels down, so a set's out folder can be given whole. A graph
that has not finished is listed too, as not finished. `--max-major N` adds
a pass column: a graph passes when it ended ok with no internal error, no
critical issue, at most N major, and none "not re-checked" or "not judged".

The probabilities:
  start   the hypothesis before anything is revealed (its starting credence)
  A       the same with every claim revealed: where the reveal game ends
  built   the undecorated graph (the benchmark's); stage 2 never changes it
  range   the graph's `metadata.spec.target_A` (benchmark-1 v2.5 on)
  bits    |logit2(A shipped) - logit2(A built)|; the review's own limit is 1.5"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from nl_wrapper import causal_graph

CONFIG = "run-config.json"
NOT_FINISHED = "not finished"


def find_runs(paths):
    """Every run folder under `paths`, in order, once."""
    out = []
    for p in map(Path, paths):
        if (p / CONFIG).exists():
            out.append(p)
            continue
        for pat in ("*", "*/*"):
            out += sorted(q for q in p.glob(pat) if q.is_dir() and (q / CONFIG).exists())
    return list(dict.fromkeys(q.resolve() for q in out))


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def credences(doc):
    """(start, A) of a document's hypothesis."""
    g = causal_graph.graph_from_document(doc)
    hyp = doc["hypothesis"]
    return (causal_graph.starting_credence(g, g.by_id(hyp)),
            causal_graph.full_reveal_credence(g, hyp))


def _issues(run):
    """The issues file of what the run shipped: the review's, else stage 2's."""
    return load(run / "review" / "final-issues.json") or load(run / "final-issues.json")


def read(run):
    """One run folder as a row (a dict of plain values)."""
    run = Path(run)
    cfg = (load(run / CONFIG) or {}).get("settings", {})
    r, t = cfg.get("run", {}), cfg.get("topic", {})
    summary, issues = load(run / "summary.json"), _issues(run)
    # every call in the run's log, every launch together (claude-code-harness
    # writes it); summary.json counts the last launch only
    logged = ((load(run / "usage.json") or {}).get("total") or {}).get("calls")
    rs = load(run / "review" / "review-summary.json") or {}
    c = (issues or {}).get("counts", {})
    imp = c.get("by_impact", {})
    failed = [k for k, v in ((summary or {}).get("checks") or {}).items() if not v.get("ok")]
    failed += [k for k, v in (((summary or {}).get("review") or {}).get("checks") or {}).items()
               if not v.get("ok")]
    row = {"run": "/".join(run.parts[-2:]), "folder": str(run),
           "graph": Path(r.get("graph", "")).stem,
           "topic": t.get("id") or t.get("source", ""), "framing": t.get("framing", ""),
           "status": (summary or {}).get("status", NOT_FINISHED),
           "end": (summary or {}).get("end", ""), "reviewed": bool(rs),
           "internal_errors": len((summary or {}).get("internal_errors") or []),
           "failed_checks": failed, "failed_calls": (summary or {}).get("failed_calls", 0),
           "cold_read_failed": ((summary or {}).get("review") or {}).get("cold_read_failed")
           or [],
           "calls": logged if logged is not None else (summary or {}).get("calls"),
           "notional_usd": (summary or {}).get("notional_usd"),
           "minutes": round(summary["wall_s"] / 60) if summary and summary.get("wall_s") else None,
           "rounds": len(rs.get("rounds") or []), "shipped_round": rs.get("shipped_round"),
           "issues": len(issues["issues"]) if issues else None,
           "critical": imp.get("critical", 0), "major": imp.get("major", 0),
           "minor": imp.get("minor", 0), "unresolved": c.get("unresolved", 0),
           "disputed": c.get("disputed", 0), "not_rechecked": c.get("not_rechecked", 0),
           "not_judged": c.get("not_judged", 0), "per_round": []}
    built = load(r.get("graph", "")) if r.get("graph") else None
    if built:
        row["start_built"], row["A_built"] = credences(built)
        row["range"] = ((built.get("metadata") or {}).get("spec") or {}).get("target_A")
    shipped = load(run / "review" / "final-graph.json") or load(run / "final-graph.json")
    if shipped:
        row["start_shipped"], row["A_shipped"] = credences(shipped)
    for k, rd in enumerate(rs.get("rounds") or [], 1):
        doc = load(run / "review" / f"round-{k}" / "reviewed-graph.json")
        row["per_round"].append({
            "round": k, "confirmed_major": rd.get("confirmed_open"),
            "kept_edits": rd.get("committed"), "A": credences(doc)[1] if doc else None})
    if "A_built" in row and "A_shipped" in row:
        a, b = row["A_built"], row["A_shipped"]
        row["bits"] = abs(causal_graph.logit2(b) - causal_graph.logit2(a))
        row["crossed_half"] = (a - 0.5) * (b - 0.5) < 0
        row["start_moved"] = abs(row["start_shipped"] - row["start_built"]) > 5e-4
        if row.get("range"):
            lo, hi = row["range"]
            row["built_in_range"], row["in_range"] = lo <= a <= hi, lo <= b <= hi
    return row


def passes(row, max_major):
    return (row["status"] == "ok" and not row["internal_errors"] and not row["failed_checks"]
            and not row["critical"] and row["major"] <= max_major
            and not row["not_rechecked"] and not row["not_judged"])


def flags(row):
    """What about this graph a person should look at, in words."""
    out = []
    if row["status"] != "ok":
        out.append(row["status"])
    if row["internal_errors"]:
        out.append(f"{row['internal_errors']} internal error(s)")
    if row["failed_checks"]:
        out.append("failed check: " + ", ".join(row["failed_checks"]))
    if row["failed_calls"]:
        out.append(f"{row['failed_calls']} failed call(s)")
    if row["cold_read_failed"]:
        out.append("no cold read after the edits in round(s) "
                   + ", ".join(str(k) for k in row["cold_read_failed"]))
    if row["critical"]:
        out.append(f"{row['critical']} critical issue(s)")
    if row.get("crossed_half"):
        out.append("the hypothesis crossed one half")
    if row.get("in_range") is False and row.get("built_in_range"):
        out.append("the hypothesis left its range")
    if row.get("start_moved"):
        out.append("the hypothesis's start moved")
    if row["status"] == "ok" and not row["reviewed"] and row["end"].startswith("stage3"):
        out.append("no review on file")
    return out


def _n(x, width, digits=None):
    if x is None:
        return "-".rjust(width)
    return (f"{x:.{digits}f}" if digits is not None else str(x)).rjust(width)


def show(rows, max_major, out=print):
    w = max(len(r["run"]) for r in rows)
    out("WHAT EACH GRAPH SHIPPED")
    out(f"{'run':{w}}  status        rounds ships  issues crit major minor  calls   min"
        + ("  pass" if max_major is not None else ""))
    for r in rows:
        ok = "" if max_major is None else ("   yes" if passes(r, max_major) else "    NO")
        out(f"{r['run']:{w}}  {r['status'][:12]:12}  {_n(r['rounds'] or None, 6)} "
            f"{_n(r['shipped_round'], 5)}  {_n(r['issues'], 6)} {_n(r['critical'], 4)} "
            f"{_n(r['major'], 5)} {_n(r['minor'], 5)}  {_n(r['calls'], 5)} {_n(r['minutes'], 5)}{ok}")
    done = [r for r in rows if r["status"] == "ok" and r["issues"] is not None]
    out(f"finished ok: {len(done)} of {len(rows)}")
    if len(done) > 1:
        m = {k: statistics.mean(r[k] for r in done) for k in ("issues", "critical", "major", "minor")}
        out(f"mean of the finished: {m['issues']:.1f} issues, {m['critical']:.1f} critical, "
            f"{m['major']:.1f} major, {m['minor']:.1f} minor")
    if max_major is not None and done:
        out(f"pass (at most {max_major} major): {sum(passes(r, max_major) for r in done)} "
            f"of {len(done)} finished")
    moved = [r for r in rows if "bits" in r]
    if moved:
        out("\nTHE HYPOTHESIS WITH EVERYTHING REVEALED (A)")
        out(f"{'run':{w}}  start  built  shipped   bits  range          after each round")
        for r in moved:
            b = r.get("range")
            out(f"{r['run']:{w}}  {_n(r['start_built'], 5, 3)}  {_n(r['A_built'], 5, 3)}  "
                f"{_n(r['A_shipped'], 7, 3)}  {_n(r['bits'], 5, 2)}  "
                f"{f'{b[0]:.3f}-{b[1]:.3f}' if b else 'none on file':13}  "
                + " ".join(_n(p["A"], 5, 3) for p in r["per_round"]))
        ranged = [r for r in moved if r.get("range")]
        out(f"bits moved: median {statistics.median(r['bits'] for r in moved):.2f}, "
            f"most {max(r['bits'] for r in moved):.2f}; crossed one half: "
            f"{sum(bool(r.get('crossed_half')) for r in moved)} of {len(moved)}; left its range: "
            f"{sum(r.get('in_range') is False and bool(r.get('built_in_range')) for r in ranged)} "
            f"of {len(ranged)} with a range")
    reviewed = [r for r in rows if r["per_round"]]
    if reviewed:
        out("\nEACH REVIEW ROUND: confirmed critical or major after its edits (edits kept)")
        for r in reviewed:
            out(f"{r['run']:{w}}  " + "  ".join(f"{p['confirmed_major']}({p['kept_edits']})"
                                                for p in r["per_round"]))
    look = [(r, flags(r)) for r in rows if flags(r)]
    out(f"\nWORTH A LOOK: {len(look)} of {len(rows)}")
    for r, why in look:
        out(f"  {r['run']}: {'; '.join(why)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--max-major", type=int)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = [read(run) for run in find_runs(a.folders)]
    if not rows:
        print("no run folder (one with run-config.json) under " + ", ".join(a.folders))
        return 1
    show(rows, a.max_major)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
