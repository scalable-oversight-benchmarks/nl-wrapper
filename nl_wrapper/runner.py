"""The decoration runner: one config file, one graph, every stage.

    python -m nl_wrapper run.toml [--set section.key=value ...] [--check] [--describe]

(the claude-code backend through claude-code-harness's
`examples/run_nl_wrapper.py`, which registers it). Settings, defaults and
the start / end points are in `nl_wrapper.settings`; the design is
docs/master-config-plan.md §3, §6, §7.

A run writes into `run.out`: the run files (decorated-causal-graph.json,
qc_report.json, the pictures, the `final-*` outsider files), `llm_log.csv`,
the checkpoint, `run-config.json` (the resolved settings) and
`summary.json`; stage 3 writes into `<out>/review/`. Every point the run
passes is kept as a snapshot under `<out>/checkpoints/` — a later run can
start there (`run.start`, with `run.from` naming this folder)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import layout as L
from . import settings as S
from .settings import ConfigError

DOCUMENT_FILE = L.DOCUMENT_FILE
CHECKPOINT = L.CHECKPOINT_FILE
STAGE1_STATE = L.STAGE1_STATE_FILE
SNAPSHOTS = "checkpoints"

#: backend name -> factory(cfg, log_path, document_text) -> client;
#: "claude-code" is registered by claude-code-harness (nl-wrapper never
#: imports the harness)
BACKENDS = {}


def register_backend(name, factory):
    BACKENDS[name] = factory


def _api_client(cfg, log_path, _doc):
    from .client import LLMClient
    from .pipeline import DEFAULT_PROVIDER, load_env_file
    if cfg.run.env_file:
        load_env_file(cfg.run.env_file)
    return LLMClient(provider=DEFAULT_PROVIDER, model=cfg.run.model, effort=cfg.run.effort,
                     log_path=log_path)


def _mock_client(_cfg, log_path, doc):
    from .client import LLMClient
    from .pipeline import oracle_mock
    return LLMClient(mock=oracle_mock(doc), log_path=log_path)


register_backend("api", _api_client)
register_backend("mock", _mock_client)


class StopAtPoint(Exception):
    """Raised by the point hook once the run's end point is saved."""

    def __init__(self, point):
        super().__init__(point)
        self.point = point


# ── the topic ──────────────────────────────────────────────────────────────
def graph_index(cfg):
    """The benchmark index: `topic.index`, else the number in the graph's
    file name (graph_07.json -> 7), else None."""
    import re
    if cfg.topic.index >= 0:
        return cfg.topic.index
    m = re.search(r"(\d+)", Path(cfg.run.graph).stem)
    return int(m.group(1)) if m else None


def resolve_topic(cfg):
    """(seed_topic, given_topic, negate_hypothesis) for pipeline.run."""
    from . import pipeline, topics
    t = cfg.topic
    seed, given, negate = None, None, None
    if t.source == "file":
        given = pipeline.read_topic_file(t.file)
    elif t.source == "benchmark":
        i = graph_index(cfg)
        if i is None:
            raise ConfigError(f"topic.source = benchmark needs an index: name the graph "
                              f"graph_NN.json or set topic.index ({cfg.run.graph})")
        seed = topics.TOPICS[i % len(topics.TOPICS)]
        if t.framing == "benchmark":
            negate = i % 2 == 1
    elif t.id:
        try:
            seed = topics.get(t.id)
        except KeyError:
            raise ConfigError(f"topic.id: no bank topic {t.id!r}") from None
    elif cfg.run.backend == "mock":
        seed = pipeline.MOCK_TOPIC                  # the oracle mock's own debate
    negate = {"affirmative": False, "negated": True}.get(t.framing, negate)
    return seed, given, negate


# ── start points ───────────────────────────────────────────────────────────
def _source(cfg):
    return Path(cfg.run.from_ or cfg.run.out)


def snapshot_paths(folder, point):
    """The files a point's snapshot is kept in: stage 1's working state for
    its checks, the decoration checkpoint from stage1.end on."""
    base = Path(folder) / SNAPSHOTS
    rank = S.point_rank(point)
    if rank and rank[0] == 1:
        return {STAGE1_STATE: base / f"{point}.{STAGE1_STATE}"}
    return {CHECKPOINT: base / f"{point}.json"}


def check_start(cfg, doc):
    """Every problem with the start point, before any call: its snapshot
    exists in `run.from` (or `run.out`), it belongs to this graph, and the
    run that left it decorated this graph with this topic."""
    from . import causal_graph, pipeline, topic_select
    start, src = cfg.run.start, _source(cfg)
    if start == "stage1.start":
        return []
    errs = []
    rank = S.point_rank(start)
    if start == "stage3.round1.review":
        if not (src / L.REVIEW_DIR / L.REVIEW_FILE).exists():
            errs.append(f"run.start {start}: no review in {src}/review (review.json)")
    elif rank and rank[0] == 9 or start == "stage3.end":
        errs.append(f"run.start {start}: a review can be started at stage2.end or "
                    f"stage3.round1.review only")
    elif start == "stage2.end":
        for f in (DOCUMENT_FILE, L.QC_REPORT_FILE, CHECKPOINT):
            if not (src / f).exists():
                errs.append(f"run.start stage2.end: {src}/{f} is missing (a finished stage 2)")
    else:
        loaded = causal_graph.load(doc, hypothesis=cfg.topic.hypothesis or None)
        graph = causal_graph.skeleton(loaded)
        for kind, path in snapshot_paths(src, start).items():
            if not path.exists():
                errs.append(f"run.start {start}: no snapshot {path}")
            elif kind == CHECKPOINT and pipeline.load_checkpoint(
                    str(path), graph, loaded.hypothesis) is None:
                errs.append(f"run.start {start}: {path} is not a checkpoint of this graph")
            elif kind == STAGE1_STATE:
                key = json.loads(path.read_text()).get("key")
                if key != topic_select.PlanState.graph_key(graph):
                    errs.append(f"run.start {start}: {path} is stage 1 of another graph")
    prev = src / L.RUN_CONFIG_FILE
    if prev.exists() and not errs:
        old = json.loads(prev.read_text()).get("settings", {})
        mine = cfg.to_dict()
        if Path(old.get("run", {}).get("graph", "")).resolve() != Path(cfg.run.graph).resolve():
            errs.append(f"run.start: {src} decorated another graph "
                        f"({old.get('run', {}).get('graph')})")
        if S.point_rank(start) > (0,) and old.get("topic") != mine["topic"]:
            errs.append(f"run.start: {src} was run with another [topic] — "
                        f"{old.get('topic')}")
    return errs


def place_start(cfg, log):
    """Copy the start point's snapshot into `run.out` (the source is never
    written). Returns whether the run must resume from it."""
    start = cfg.run.start
    if start == "stage1.start" or S.point_rank(start) >= (8,):
        return cfg.run.resume
    out = Path(cfg.run.out)
    for kind, path in snapshot_paths(_source(cfg), start).items():
        shutil.copyfile(path, out / kind)
    if S.point_rank(start)[0] == 1:
        # a stage-1 start: the decoration checkpoint of a later point must
        # not take over (the pipeline resumes from the checkpoint first)
        (out / CHECKPOINT).unlink(missing_ok=True)
    log(f"starting at {start} from {_source(cfg)}")
    return True


# ── the run ────────────────────────────────────────────────────────────────
def write_run_files(out, res, log=print):
    """The run folder's files from a finished stage 2. Returns their names.
    Pictures never fail a run."""
    from . import causal_graph
    out, written = Path(out), []
    if res.get("qc") is not None:
        (out / L.QC_REPORT_FILE).write_text(json.dumps(res["qc"], indent=2, default=str))
        written.append(L.QC_REPORT_FILE)
    if res.get("document") is None:
        return written
    (out / DOCUMENT_FILE).write_text(res["document"])
    written.append(DOCUMENT_FILE)
    try:
        causal_graph.render_png(res["document"], out / L.GRAPH_PNG_FILE, title=out.name)
        written.append(L.GRAPH_PNG_FILE)
    except Exception as e:  # noqa: BLE001
        log(f"(causal-graph.png skipped: {e!r})")
    try:
        from . import cg_viewer
        cg_viewer.write_viewer(res["document"], out / L.VIEWER_FILE, title=out.name,
                               qc_report=res.get("qc"))
        written.append(L.VIEWER_FILE)
    except Exception as e:  # noqa: BLE001
        log(f"(viewer.html skipped: {e!r})")
    if res.get("qc") is not None:
        from . import issues
        written += issues.write_final(out, res["document"], res["qc"], graph=out.name, log=log)
    return written


def apply_advanced(cfg, shared_budget=False):
    """The process-wide settings: the call budget (unless a set holds one
    for all its graphs), the per-kind effort table, stage 1's method
    constants."""
    from . import client, topic_select, util
    if not shared_budget:
        util.set_call_budget(cfg.run.concurrency)
    client.KIND_EFFORT.update(cfg.advanced.effort_by_kind)
    topic_select.PAIR_TRIES = cfg.advanced.pair_tries
    topic_select.HUB_PAIRS = cfg.advanced.hub_pairs


def execute(cfg, log=print, shared_budget=False):
    """Run `cfg` (validated) to its end point. Returns the summary dict
    (also written to <out>/summary.json). `shared_budget`: a set's driver
    holds the call budget (`set_runner`)."""
    from . import pipeline
    t0 = time.monotonic()
    out = Path(cfg.run.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = Path(cfg.run.graph).read_text()
    if cfg.run.backend not in BACKENDS:
        raise ConfigError(f"run.backend {cfg.run.backend!r} is not registered here: the "
                          f"claude-code backend runs through claude-code-harness's "
                          f"examples/run_nl_wrapper.py")
    errs = check_start(cfg, doc)
    bad = pipeline.preflight_files([cfg.run.graph], cfg.topic.hypothesis or None,
                                   documents_only=True)
    if bad:
        errs.append(pipeline.preflight_report(bad))
    if errs:
        raise ConfigError("the run cannot start:\n" + "\n".join(f"  - {e}" for e in errs))
    seed, given, negate = resolve_topic(cfg)
    (out / L.RUN_CONFIG_FILE).write_text(json.dumps(
        {"settings": cfg.to_dict(), "digest": cfg.digest(),
         "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    apply_advanced(cfg, shared_budget)
    client = BACKENDS[cfg.run.backend](cfg, str(out / L.LLM_LOG_FILE), doc)
    summary = {"graph": cfg.run.graph, "start": cfg.run.start, "end": cfg.run.end,
               "status": "running"}
    written = []
    end_rank = S.point_rank(cfg.run.end)

    def on_point(point):
        """Keep the point's snapshot; stop at the end point — or at the
        first point past it, when the run never passes the end point itself
        (a phase that comes clean before that round). A stage's own end is
        finished by the stage (its files are written)."""
        snap = Path(out) / SNAPSHOTS
        snap.mkdir(exist_ok=True)
        for kind, path in snapshot_paths(out, point).items():
            if (out / kind).exists():
                shutil.copyfile(out / kind, path)
        if (S.point_rank(point) >= end_rank
                and point not in ("stage2.end", "stage3.end")):
            raise StopAtPoint(point)

    try:
        if S.point_rank(cfg.run.start) < (8,):
            resume = place_start(cfg, log)
            words = cfg.stage2.claim_words if cfg.run.backend != "mock" else []
            res = pipeline.run(
                client, doc, seed_topic=seed, topic=given, negate_hypothesis=negate,
                hypothesis=cfg.topic.hypothesis or None, concurrency=cfg.run.concurrency,
                min_node_words=(words[0] or None) if words else None,
                max_node_words=(words[1] or None) if words else None,
                qc=cfg.stage2.qc, qc_rounds=(cfg.stage1.replan_rounds, cfg.stage2.claim_rounds,
                                             cfg.stage2.text_rounds),
                models=cfg.advanced.models or None, checkpoint_path=str(out / CHECKPOINT),
                resume=resume, log=log,
                qc_pass1_records=cfg.advanced.pass1_records, on_point=on_point)
            written = write_run_files(out, res, log)
            q = (res.get("qc") or {}).get("final") or {}
            summary.update(issues=q.get("issues"), unwritten=q.get("unwritten"),
                           judge_failures=q.get("judge_failures") or {})
            if summary["judge_failures"]:
                log("WARNING: judge call(s) failed in stage 2's final judgment: "
                    + "; ".join(f"{k} {', '.join(x['item'] for x in v)}"
                                for k, v in summary["judge_failures"].items()))
        if end_rank > (8,):
            summary["review"] = run_review(cfg, client, out, log)
        summary["status"] = "ok"
    except StopAtPoint as e:
        summary.update(status="stopped", stopped_at=e.point)
        if e.point == "stage1.end":
            ck = json.loads((out / CHECKPOINT).read_text())
            (out / L.TOPIC_FILE).write_text(json.dumps(ck["topic"], indent=1))
            written.append(L.TOPIC_FILE)
        log(f"stopped at {e.point} (run.end); its snapshot: {out / SNAPSHOTS}")
    except Exception as e:
        summary.update(status="failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        u = client.usage_total()
        summary.update(calls=u.get("calls"), cost_usd=round(u.get("cost", 0.0), 4),
                       notional_usd=round(getattr(client, "notional_cost_usd", 0.0), 4),
                       written=written, wall_s=round(time.monotonic() - t0, 1))
        (out / L.SUMMARY_FILE).write_text(json.dumps(summary, indent=1, default=str))
    return summary


def run_review(cfg, client, out, log):
    """Stage 3 on the finished stage 2 in `out` (or, for a run that starts
    there, in `run.from`), written into <out>/review/."""
    from . import review
    end, start = cfg.run.end, cfg.run.start
    src = out if S.point_rank(start) < (8,) else _source(cfg)
    pr = S.point_round(end)
    rounds = pr[1] if pr and pr[0] == "reviewed" else cfg.stage3.rounds
    plan = (str(_source(cfg) / L.REVIEW_DIR / L.REVIEW_FILE)
            if start == "stage3.round1.review" else None)
    res = review.review_folder(src, client, out=out / L.REVIEW_DIR, seed=cfg.stage3.seed,
                               report_only=end == "stage3.round1.review",
                               workers=cfg.run.concurrency, log=log, resume=cfg.run.resume,
                               plan_from=plan, rounds=rounds)
    rep = res["qc_report"].get("final_report") or {}
    return {"folder": str(out / L.REVIEW_DIR), "verdict": rep.get("verdict"),
            "issues": rep.get("issues"),
            "rounds": len(res["review"].get("rounds") or []) or None,
            "judge_failures": res["qc_report"].get("judge_failures") or {}}


# ── the command line ───────────────────────────────────────────────────────
def build_parser():
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m nl_wrapper",
        description="Decorate one graph from a TOML config (nl_wrapper.settings).")
    ap.add_argument("config", nargs="?", help="the run's TOML config")
    ap.add_argument("--set", dest="sets", action="append", default=[],
                    metavar="SECTION.KEY=VALUE", help="override one setting (repeatable)")
    ap.add_argument("--check", action="store_true",
                    help="validate the config and the start point, then stop")
    ap.add_argument("--detach-child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--describe", action="store_true",
                    help="print every setting with its default and meaning")
    return ap


def main(argv=None, *, relaunch=None):
    """`relaunch`: the command that runs this entry point again (for
    `run.detach`); default `python -m nl_wrapper`."""
    args = build_parser().parse_args(argv)
    if args.describe:
        print(S.describe())
        return 0
    if not args.config:
        build_parser().error("a config file is required")
    from . import set_runner
    if set_runner.is_set_file(args.config):
        return main_set(args, relaunch)
    try:
        cfg = S.load(args.config, args.sets)
        if args.check:
            doc = Path(cfg.run.graph).read_text()
            errs = check_start(cfg, doc)
            if errs:
                raise ConfigError("the run cannot start:\n" + "\n".join(f"  - {e}" for e in errs))
            print(f"config ok: {cfg.run.graph} -> {cfg.run.out}, {cfg.run.start} -> "
                  f"{cfg.run.end}, backend {cfg.run.backend}")
            return 0
        if cfg.run.detach:
            return detach(cfg, args, relaunch)
        for extra in ("/opt/homebrew/bin", str(Path.home() / ".local" / "bin")):
            if extra not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = extra + os.pathsep + os.environ.get("PATH", "")
        summary = execute(cfg, log=lambda m: print(m, flush=True))
    except ConfigError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(f"\n=== {summary['status']}"
          + (f" at {summary['stopped_at']}" if summary.get("stopped_at") else "")
          + f": {summary.get('calls')} calls, ${summary.get('cost_usd')} billed"
          + (f", ${summary['notional_usd']} notional" if summary.get("notional_usd") else "")
          + f", {summary['wall_s']} s — {cfg.run.out} ===", flush=True)
    return 0


def main_set(args, relaunch=None):
    """A set file (nl_wrapper.set_runner): its graphs in one process under
    one call budget; `--set` applies to every graph."""
    from . import set_runner
    try:
        sc = set_runner.load_set(args.config, args.sets)
    except ConfigError as e:
        print(str(e), file=sys.stderr)
        return 2
    if args.check:
        print(f"set ok: {len(sc.runs)} graph(s) -> {sc.out}, one budget of "
              f"{sc.concurrency} call(s) in flight, "
              f"{sc.graphs_at_once or len(sc.runs)} graph(s) at once")
        return 0
    if sc.detach and not args.detach_child:
        out = Path(sc.out)
        out.mkdir(parents=True, exist_ok=True)
        log = out / L.SET_LOG_FILE
        cmd = (relaunch or [sys.executable, "-u", "-m", "nl_wrapper"]) + [
            str(Path(args.config).resolve()), *[x for s in args.sets for x in ("--set", s)],
            "--detach-child"]
        with open(log, "ab") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"detached: pid {proc.pid}, log {log}")
        return 0
    for extra in ("/opt/homebrew/bin", str(Path.home() / ".local" / "bin")):
        if extra not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = extra + os.pathsep + os.environ.get("PATH", "")
    summary = set_runner.execute_set(sc, log=lambda m: print(m, flush=True))
    print(f"\n=== set: {summary['ok']} of {len(summary['graphs'])} graph(s) done, "
          f"{summary['failed']} failed, {summary['calls']} calls, "
          f"{summary['wall_s']} s — {sc.out}/set_summary.json ===", flush=True)
    return 0 if not summary["failed"] else 1


def detach(cfg, args, relaunch=None):
    """Relaunch in a session of its own (it survives the terminal or the
    session that started it), logging to <out>/runner.log."""
    out = Path(cfg.run.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / L.RUNNER_LOG_FILE
    cmd = (relaunch or [sys.executable, "-u", "-m", "nl_wrapper"]) + [
        str(Path(args.config).resolve()), *[x for s in args.sets for x in ("--set", s)],
        "--set", "run.detach=false"]
    with open(log, "ab") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"detached: pid {proc.pid}, log {log}")
    return 0
