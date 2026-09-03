#!/usr/bin/env python3
"""Decorate a SET of graphs in ONE process, under one API budget.

Why one process: the NL_WRAPPER_MAX_CONCURRENCY cap is process-wide and
counted per actual API call at the client — running N graphs as N CLI
processes gives N uncoordinated caps and a rate-limit storm at set scale.
Here every graph runs in a thread, all sharing one budget.

    python tools/decorate_set.py 'v0/graphs/graph_*.json' -o out/set \\
        --budget 48 --workers 8 --env-file /path/.env

Per graph: its own subdirectory (glossary.json, gold-graph.json,
qc_report.json, api log, checkpoint), resume ON by default — rerunning the
tool after a crash or Ctrl-C picks every graph up from its checkpoint.
Ends with a per-graph summary table and <out>/set_summary.json. A graph
that fails is recorded and skipped; the set continues.
"""
import argparse
import glob
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nl_wrapper import calibration as C  # noqa: E402
from nl_wrapper import pipeline, util  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402


def decorate_one(gpath, outdir, args, say):
    graph = json.loads(Path(gpath).read_text())
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = str(outdir / "llm_log.csv")
    common = dict(provider=args.provider, model=args.model,
                  effort=args.effort, log_path=log_path)
    if args.mock:
        client = LLMClient(mock=pipeline.oracle_mock(graph),
                           log_path=log_path)
        judge = None
    else:
        client = LLMClient(**common)
        judge = None
        if args.judge_provider != "none":
            jm = args.judge_model or (
                pipeline._DEF_JUDGE_MODEL
                if args.judge_provider == pipeline._DEF_JUDGE_PROVIDER
                else None)
            judge = LLMClient(provider=args.judge_provider, model=jm,
                              effort=args.effort, log_path=log_path)
    res = pipeline.run(
        client, graph, concurrency=args.concurrency,
        annotate_mode=args.annotate_mode,
        annotate_node_serial=args.serial_nodes,
        annotate_edges=args.annotate_edges,
        fuzzy=(args.mode == "fuzzy"),
        loadbearing_lrs=args.loadbearing_lrs,
        min_node_words=args.min_node_text_length or None,
        max_node_words=args.max_node_text_length or None,
        qc=args.qc, qc_rounds=args.qc_rounds, judge_client=judge,
        checkpoint_path=str(outdir / "decoration_checkpoint.json"),
        resume=not args.no_resume, log=say, semantics=args.semantics)
    (outdir / "glossary.json").write_text(
        json.dumps(res["glossary"], indent=2))
    (outdir / "gold-graph.json").write_text(
        json.dumps(res.get("gold_native") or res["gold"], indent=2))
    (outdir / "qc_report.json").write_text(json.dumps(res["qc"], indent=2))
    try:                               # interactive viewer (convenience)
        from nl_wrapper import viewer as _viewer
        _viewer.write_viewer(res.get("gold_native") or res["gold"],
                             outdir / "viewer.html", title=outdir.name)
    except Exception as e:  # noqa: BLE001
        say(f"viewer.html skipped: {e!r}")
    fin = res["qc"].get("final", {})
    cov = fin.get("coverage", {})
    return {
        "status": "ok",
        "topic": getattr(res["topic"], "hypothesis", "")[:80],
        "cost": round(res["usage"]["cost"], 4),
        "calls": res["usage"]["calls"],
        "final_issues": fin.get("issues"),
        "unjudged_final": sum(len(v["unjudged_final"])
                              for v in cov.values()) if cov else None,
        "parked": [p["item"] for p in fin.get("parked_residuals", [])],
        "unreasoned": fin.get("unreasoned_edges", []) or [],
    }


def main():
    ap = argparse.ArgumentParser(
        description="Decorate a set of graphs under one API budget.")
    ap.add_argument("graphs", nargs="+",
                    help="graph json paths or globs (native or legacy)")
    ap.add_argument("-o", "--out", required=True, help="output root")
    ap.add_argument("--budget", type=int, default=48,
                    help="max in-flight API calls across the WHOLE set "
                         "(process-wide; default 48 — tune to your rate "
                         "tier; 0 disables)")
    ap.add_argument("--groq-budget", type=int, default=0,
                    help="additional per-provider cap on in-flight GROQ "
                         "calls (0 = only the global budget applies). Use "
                         "for the default groq+sonnet-judge stack, where "
                         "groq's TPM tier is far tighter than Anthropic's")
    ap.add_argument("--anthropic-budget", type=int, default=0,
                    help="additional per-provider cap on in-flight "
                         "ANTHROPIC calls (0 = only the global budget)")
    ap.add_argument("--workers", type=int, default=8,
                    help="graphs decorated concurrently (default 8; the "
                         "budget is the real throttle)")
    ap.add_argument("--provider", choices=["anthropic", "groq"],
                    default=pipeline._DEF_PROVIDER)
    ap.add_argument("--model", default=None)
    ap.add_argument("--judge-provider",
                    choices=["anthropic", "groq", "none"],
                    default=pipeline._DEF_JUDGE_PROVIDER)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--effort", choices=["low", "medium", "high"],
                    default="medium")
    ap.add_argument("--annotate-mode", choices=["serial", "waves", "plan"],
                    default="serial",
                    help="'serial' (default): one chunk at a time with full "
                         "cross-branch visibility — at set scale throughput "
                         "is budget-bound, so serial costs per-graph "
                         "latency only; 'waves'/'plan' are the parallel "
                         "modes")
    ap.add_argument("--serial-nodes",
                    action=argparse.BooleanOptionalAction, default=False,
                    help="intra-chunk serialism: one NODE per call, each "
                         "seeing the chunkmates already written")
    ap.add_argument("--annotate-edges",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="combined node+edge annotation, top-down: one "
                         "node per call plus the edge text for all its "
                         "outgoing edges. DEFAULT ON under the default "
                         "serial mode (auto-off under waves/plan); "
                         "--no-annotate-edges = classic split pipeline")
    ap.add_argument("--mode", choices=["fuzzy", "nonfuzzy"],
                    default="fuzzy")
    ap.add_argument("--semantics", choices=list(C.SEMANTICS),
                    default=C.DEFAULT_SEMANTICS,
                    help="what the graphs' lr/prior numbers mean — 'odds' "
                         "(default: odds ratios + baselines given no "
                         "evidence, the engine's reading) or 'lr' (legacy "
                         "likelihood-ratio / prior wording); see "
                         "`python -m nl_wrapper --help`")
    ap.add_argument("--qc", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--qc-rounds", type=int, default=3)
    ap.add_argument("--loadbearing-lrs",
                    action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min-node-text-length", type=int, default=8)
    ap.add_argument("--max-node-text-length", type=int, default=25)
    ap.add_argument("--concurrency", type=int, default=8,
                    help="per-graph fan-out width (capped by --budget)")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore existing checkpoints")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--env-file", default=None)
    args = ap.parse_args()

    if args.env_file:
        pipeline._load_env_file(args.env_file)
    if args.mock:        # oracle propositions are synthetic and terse
        args.min_node_text_length = args.max_node_text_length = 0
    # the budgets must land before the first client call reads the caps
    os.environ["NL_WRAPPER_MAX_CONCURRENCY"] = str(max(0, args.budget))
    os.environ["NL_WRAPPER_MAX_CONCURRENCY_GROQ"] = \
        str(max(0, args.groq_budget))
    os.environ["NL_WRAPPER_MAX_CONCURRENCY_ANTHROPIC"] = \
        str(max(0, args.anthropic_budget))
    util._global_sem = None                 # force lazy re-read
    util._provider_sems = {}

    paths = []
    for g in args.graphs:
        hits = sorted(glob.glob(g))
        paths.extend(hits if hits else [g])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    say_lock = threading.Lock()

    def one(gpath):
        stem = Path(gpath).stem
        t0 = time.monotonic()

        def say(msg):
            with say_lock:
                print(f"[{stem}] {msg}", flush=True)
        try:
            row = decorate_one(gpath, out / stem, args, say)
        except Exception as e:
            say(f"FAILED: {e!r}")
            traceback.print_exc()
            row = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        row["graph"] = stem
        row["wall_s"] = round(time.monotonic() - t0, 1)
        return row

    t0 = time.monotonic()
    rows_by = util.pmap({p: (lambda p=p: one(p)) for p in paths},
                        args.workers)
    rows = [rows_by[p] for p in paths]
    summary = {
        "graphs": rows,
        "n": len(rows),
        "failed": [r["graph"] for r in rows if r["status"] != "ok"],
        "total_cost": round(sum(r.get("cost", 0) for r in rows), 4),
        "wall_s": round(time.monotonic() - t0, 1),
        "budget": args.budget,
        "groq_budget": args.groq_budget,
        "anthropic_budget": args.anthropic_budget,
        "config": {k: getattr(args, k) for k in
                   ("provider", "model", "judge_provider", "judge_model",
                    "effort", "mode", "annotate_mode", "serial_nodes",
                    "annotate_edges", "qc", "qc_rounds",
                    "loadbearing_lrs", "min_node_text_length",
                    "max_node_text_length", "concurrency", "workers")},
    }
    (out / "set_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{'graph':22s} {'status':7s} {'cost':>8s} {'issues':>6s} "
          f"{'unjudged':>8s} {'parked':>6s} {'wall':>7s}")
    for r in rows:
        print(f"{r['graph']:22s} {r['status']:7s} "
              f"{r.get('cost', 0):8.3f} {r.get('final_issues', '-'):>6} "
              f"{str(r.get('unjudged_final', '-')):>8} "
              f"{len(r.get('parked', [])):>6} {r['wall_s']:>6.0f}s")
    print(f"\n{len(rows)} graph(s), {len(summary['failed'])} failed, "
          f"${summary['total_cost']:.2f}, "
          f"{summary['wall_s'] / 60:.1f} min "
          f"(budget {args.budget} in-flight calls)")
    if summary["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
