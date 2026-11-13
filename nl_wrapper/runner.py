"""The decoration runner: one config file, one graph, every stage.

    python -m nl_wrapper run.toml [--set section.key=value ...] [--check] [--describe]

The library's default backend is the offline mock (ruling Q18); the
claude-code backend runs through claude-code-harness's
`examples/run_nl_wrapper.py`, which registers it, makes it the default and
puts the Claude Code CLI on PATH. Settings, defaults and
the start / end points are in `nl_wrapper.settings`; the design is
docs/ARCHITECTURE.md (the runner and its points; the original plan is
docs/stale/master-config-plan.md).

A run writes into `run.out`: the run files (decorated-causal-graph.json,
qc_report.json, the pictures, the `final-*` outsider files), `llm_log.csv`,
the checkpoint, `run-config.json` (the resolved settings) and
`summary.json`; stage 3 writes into `<out>/review/`. Every point the run
passes is kept as a snapshot under `<out>/checkpoints/` — a later run can
start there (`run.start`, with `run.from` naming this folder)."""
import contextlib
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__, contracts, errors, run_checks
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
    from .mock import oracle_mock
    return LLMClient(mock=oracle_mock(doc), log_path=log_path)


register_backend("api", _api_client)
register_backend("mock", _mock_client)

#: the backends that answer with a model: a programming error in their runs
#: is recorded (summary.json `internal_errors`); in any other run (the mock,
#: a test's backend) it raises (`errors`, ruling Q1)
MODEL_BACKENDS = ("api", "claude-code")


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
    from .mock import MOCK_TOPIC
    from .stage1 import topics
    from .stage1.select import read_topic_file
    t = cfg.topic
    seed, given, negate = None, None, None
    if t.source == "file":
        given = read_topic_file(t.file)
    elif t.source == "benchmark":
        i = graph_index(cfg)
        if i is None:
            raise ConfigError(f"topic.source = benchmark needs an index: name the graph "
                              f"graph_NN.json or set topic.index ({cfg.run.graph})")
        seed = topics.TOPICS[i % topics.BENCHMARK_TOPICS]
        if t.framing == "benchmark":
            negate = i % 2 == 1
    elif t.id:
        try:
            seed = topics.get(t.id)
        except KeyError:
            raise ConfigError(f"topic.id: no bank topic {t.id!r}") from None
    elif cfg.run.backend == "mock":
        seed = MOCK_TOPIC                           # the oracle mock's own debate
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
    if S.is_stage1_round(rank):
        return {STAGE1_STATE: base / f"{point}.{STAGE1_STATE}"}
    return {CHECKPOINT: base / f"{point}.json"}


def graph_hash(doc):
    """The graph file's identity in run-config.json: a run folder belongs
    to one graph FILE, not to a file name (two versions of a benchmark
    reuse names)."""
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()


def _same_graph(old, cfg, doc):
    """Whether the run-config `old` (a saved run-config.json) was written
    for this graph file: by content, or by path for one written before the
    hash was kept."""
    if old.get("graph_sha256"):
        return old["graph_sha256"] == graph_hash(doc)
    was = (old.get("settings") or {}).get("run", {}).get("graph", "")
    return Path(was).resolve() == Path(cfg.run.graph).resolve()


def check_folder(cfg, doc):
    """Every reason `run.out` cannot be resumed by this run, before any
    call: it holds a run of another graph file (a resume would put that
    run's texts on this graph's numbers), or the review of a stage 2 kept
    elsewhere (a run from stage 1 would plan and write the case again
    under that review)."""
    out = Path(cfg.run.out)
    if not cfg.run.resume:
        return []
    errs = []
    prev = out / L.RUN_CONFIG_FILE
    if prev.exists():
        old = json.loads(prev.read_text())
        if not _same_graph(old, cfg, doc):
            errs.append(f"run.out: {out} holds a run of another graph file "
                        f"({(old.get('settings') or {}).get('run', {}).get('graph')}); "
                        f"delete the folder or give another run.out")
    if (S.point_rank(cfg.run.start) < S.RANK_STAGE2_END and (out / L.REVIEW_DIR).exists()
            and not (out / CHECKPOINT).exists() and not (out / STAGE1_STATE).exists()):
        errs.append(f"run.out: {out} holds the review of a stage 2 kept elsewhere (a run "
                    f"that started at stage2.end); start there again (run.start, "
                    f"run.from) or give another run.out")
    return errs


def check_start(cfg, doc):
    """Every problem with the start point, before any call: its snapshot
    exists in `run.from` (or `run.out`), it belongs to this graph, and the
    run that left it decorated this graph with this topic."""
    from . import causal_graph, checkpoint
    from .stage1.state import PlanState
    start, src = cfg.run.start, _source(cfg)
    errs = check_folder(cfg, doc)
    if start == "stage1.start":
        return errs
    rank = S.point_rank(start)
    if start == "stage3.round1.review":
        if not (src / L.REVIEW_DIR / L.REVIEW_FILE).exists():
            errs.append(f"run.start {start}: no review in {src}/review (review.json)")
    elif S.is_review_round(rank) or start == "stage3.end":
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
            elif kind == CHECKPOINT and checkpoint.load_checkpoint(
                    str(path), graph, loaded.hypothesis) is None:
                errs.append(f"run.start {start}: {path} is not a checkpoint of this graph")
            elif kind == STAGE1_STATE:
                key = json.loads(path.read_text()).get("key")
                if key != PlanState.graph_key(graph):
                    errs.append(f"run.start {start}: {path} is stage 1 of another graph")
    prev = src / L.RUN_CONFIG_FILE
    if prev.exists() and not errs:
        saved = json.loads(prev.read_text())
        old = saved.get("settings", {})
        mine = cfg.to_dict()
        if not _same_graph(saved, cfg, doc):
            errs.append(f"run.start: {src} decorated another graph "
                        f"({old.get('run', {}).get('graph')})")
        if S.point_rank(start) > S.RANK_STAGE1_START and old.get("topic") != mine["topic"]:
            errs.append(f"run.start: {src} was run with another [topic] — "
                        f"{old.get('topic')}")
    return errs


def place_start(cfg, log):
    """Copy the start point's snapshot into `run.out` (the source is never
    written). Returns whether the run must resume from it."""
    start = cfg.run.start
    if start == "stage1.start" or S.point_rank(start) >= S.RANK_STAGE2_END:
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
    out, written = Path(out), []
    if res.get("qc") is not None:
        qc = contracts.stamped(res["qc"], contracts.QC_REPORT_FORMAT,
                               contracts.QC_REPORT_VERSION)
        (out / L.QC_REPORT_FILE).write_text(json.dumps(qc, indent=2))
        written.append(L.QC_REPORT_FILE)
    if res.get("document") is None:
        return written
    (out / DOCUMENT_FILE).write_text(res["document"])
    written.append(DOCUMENT_FILE)
    from . import viewer
    written += viewer.write_pictures(out, res["document"], png=L.GRAPH_PNG_FILE,
                                        viewer=L.VIEWER_FILE, title=out.name, log=log,
                                        qc_report=res.get("qc"))
    if res.get("qc") is not None:
        from . import issues
        written += issues.write_final(out, res["document"], res["qc"], graph=out.name, log=log)
    return written


def end_checks(out, res, log):
    """A finished stage 2's end-of-run checks (`run_checks`), for
    summary.json; a failed one is logged as the bug it is."""
    issues_path = Path(out) / L.FINAL_ISSUES
    if res.get("document") is None or res.get("qc") is None or not issues_path.exists():
        return {}
    checks = run_checks.stage2_checks(res["document"], res["qc"],
                                      json.loads(issues_path.read_text()))
    bad = run_checks.failed(checks)
    if bad:
        log("WARNING (a bug): end-of-run check(s) failed: "
            + "; ".join(f"{k} {json.dumps({x: y for x, y in checks[k].items() if x != 'ok'})}"
                        for k in bad))
    return checks


def apply_advanced(cfg, shared_budget=False):
    """The process-wide settings: the call budget (unless a set holds one
    for all its graphs), the per-kind effort table, stage 1's method
    constants."""
    from . import client, util
    from .stage1 import replan
    if not shared_budget:
        util.set_call_budget(cfg.run.concurrency)
    client.KIND_EFFORT.update(cfg.advanced.effort_by_kind)
    replan.PAIR_TRIES = cfg.advanced.pair_tries
    replan.HUB_PAIRS = cfg.advanced.hub_pairs


def _stage2_summary(res, log):
    """summary.json's stage-2 fields: the issue count, the unwritten texts,
    the final judgment's failed judge calls and the failed writes and
    repairs (`_generation_errors`), with a warning line for each that is
    not empty."""
    q = (res.get("qc") or {}).get("final") or {}
    out = {"issues": q.get("issues"), "unwritten": q.get("unwritten"),
           "judge_failures": q.get("judge_failures") or {},
           "generation_errors": _generation_errors(res, log)}
    if out["judge_failures"]:
        log("WARNING: judge call(s) failed in stage 2's final judgment: "
            + "; ".join(f"{k} {', '.join(x['item'] for x in v)}"
                        for k, v in out["judge_failures"].items()))
    return out


def _generation_errors(res, log):
    """Stage 2's writes and repairs that failed and fell back (`Decoration.
    try_`: the text kept its old wording, or stayed unwritten), as
    summary.json lists them, with one warning line. Internal errors are
    `internal_errors`' (§9: these used to reach only qc_report.json)."""
    errs = [e for e in (res.get("qc") or {}).get("generation_errors") or []
            if not e.get("internal")]
    if errs:
        by = {}
        for e in errs:
            k = str(e.get("stage") or "").split(":")[0].split(" ")[0] or "?"
            by[k] = by.get(k, 0) + 1
        log(f"WARNING: {len(errs)} write(s) or repair(s) failed and fell back, by stage: "
            f"{by} (summary.json generation_errors)")
    return errs


def write_run_config(out, cfg, doc):
    """run-config.json: this launch's resolved settings, their digest and
    the graph file's hash, and `launches`, one row for every launch into
    the folder (the other fields are written over by each): a review made
    from another folder keeps where it came from when the folder is
    started again."""
    path = Path(out) / L.RUN_CONFIG_FILE
    try:
        earlier = list(json.loads(path.read_text()).get("launches") or [])
    except (OSError, ValueError):
        earlier = []
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    path.write_text(json.dumps(
        {"nl_wrapper_version": __version__, "settings": cfg.to_dict(),
         "digest": cfg.digest(), "graph_sha256": graph_hash(doc), "started": started,
         "launches": [*earlier, {
             "started": started, "nl_wrapper_version": __version__, "digest": cfg.digest(),
             "start": cfg.run.start, "end": cfg.run.end, "from": cfg.run.from_,
             "backend": cfg.run.backend}]},
        indent=1))


def execute(cfg, log=print, shared_budget=False) -> "contracts.Summary":
    """Run `cfg` (validated) to its end point. Returns the summary dict
    (also written to <out>/summary.json). `shared_budget`: a set's driver
    holds the call budget (`set_runner`)."""
    from . import pipeline, preflight
    t0 = time.monotonic()
    out = Path(cfg.run.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = Path(cfg.run.graph).read_text()
    if cfg.run.backend not in BACKENDS:
        raise ConfigError(f"run.backend {cfg.run.backend!r} is not registered here: the "
                          f"claude-code backend runs through claude-code-harness's "
                          f"examples/run_nl_wrapper.py")
    errs = check_start(cfg, doc)
    bad = preflight.preflight_files([cfg.run.graph], cfg.topic.hypothesis or None,
                                   documents_only=True)
    if bad:
        errs.append(preflight.preflight_report(bad))
    if errs:
        raise ConfigError("the run cannot start:\n" + "\n".join(f"  - {e}" for e in errs))
    seed, given, negate = resolve_topic(cfg)
    write_run_config(out, cfg, doc)
    apply_advanced(cfg, shared_budget)
    from .client import JudgmentMemo
    # a judgment already taken on the identical prompt is reused (G8)
    client = JudgmentMemo(BACKENDS[cfg.run.backend](cfg, str(out / L.LLM_LOG_FILE), doc))
    summary = {"nl_wrapper_version": __version__, "graph": cfg.run.graph,
               "start": cfg.run.start, "end": cfg.run.end, "status": "running"}
    if cfg.run.from_:
        summary["from"] = cfg.run.from_         # where the start point was read
    written = []
    end_rank = S.point_rank(cfg.run.end)
    stack = contextlib.ExitStack()
    internal_errors = stack.enter_context(
        errors.collecting(strict=cfg.run.backend not in MODEL_BACKENDS))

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
        if S.point_rank(cfg.run.start) < S.RANK_STAGE2_END:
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
            summary.update(_stage2_summary(res, log))
            summary["checks"] = end_checks(out, res, log)
        if end_rank > S.RANK_STAGE2_END:
            summary["review"] = run_review(cfg, client, out, log)
            if summary["review"].get("error"):
                # no review happened: never "ok" (the next start resumes it)
                raise ReviewFailed(summary["review"]["error"])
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
        stack.close()
        u = client.usage_total()
        summary.update(calls=u.get("calls"), cost_usd=round(u.get("cost", 0.0), 4),
                       notional_usd=round(getattr(client, "notional_cost_usd", 0.0), 4),
                       judgments_reused=getattr(client, "judgments_reused", 0),
                       written=written, wall_s=round(time.monotonic() - t0, 1),
                       # programming errors a real run recorded, never shown as a
                       # judge error or a failed edit (ruling Q1)
                       internal_errors=list(internal_errors))
        if internal_errors:
            log(f"WARNING: {len(internal_errors)} internal error(s), by type: "
                f"{errors.by_type(internal_errors)} (summary.json internal_errors)")
        (out / L.SUMMARY_FILE).write_text(json.dumps(summary, indent=1, default=str))
    return summary


class ReviewFailed(RuntimeError):
    """The review gave no result (its review call failed after every
    retry): the run is `failed`, and starting it again resumes the
    review."""


def run_review(cfg, client, out, log):
    """Stage 3 on the finished stage 2 in `out` (or, for a run that starts
    there, in `run.from`), written into <out>/review/."""
    from . import review
    from .review.hybrid import COLD_FAILED
    end, start = cfg.run.end, cfg.run.start
    src = out if S.point_rank(start) < S.RANK_STAGE2_END else _source(cfg)
    pr = S.point_round(end)
    rounds = pr[1] if pr and pr[0] == "reviewed" else cfg.stage3.rounds
    plan = (str(_source(cfg) / L.REVIEW_DIR / L.REVIEW_FILE)
            if start == "stage3.round1.review" else None)
    res = review.review_folder(src, client, out=out / L.REVIEW_DIR, seed=cfg.stage3.seed,
                               report_only=end == "stage3.round1.review",
                               workers=cfg.run.concurrency, log=log, resume=cfg.run.resume,
                               plan_from=plan, rounds=rounds)
    rep = res["qc_report"].get("final_report") or {}
    checks = {}
    fi, fg = out / L.REVIEW_DIR / L.FINAL_ISSUES, out / L.REVIEW_DIR / L.FINAL_GRAPH
    if fi.exists() and fg.exists():
        # the outsider files of the review: every issue names a shipped item
        checks["issue_items_exist"] = run_checks.issue_items_exist(
            fg.read_text(), json.loads(fi.read_text()))
        if not checks["issue_items_exist"]["ok"]:
            log("WARNING (a bug): the review's issues name items not in its final graph: "
                + "; ".join(checks["issue_items_exist"]["missing"][:10]))
    rows = res["review"].get("rounds") or []
    cold_failed = [r["round"] for r in rows if r.get("cold_verdict") == COLD_FAILED]
    if cold_failed:
        log(f"WARNING: the cold read after the edits gave no answer in round(s) "
            f"{cold_failed}: what such a round left open is not known "
            f"(summary.json review.cold_read_failed)")
    row = {"folder": str(out / L.REVIEW_DIR), "verdict": rep.get("verdict"),
           "checks": checks,
           "issues": rep.get("issues"),
           "rounds": len(rows) or None,
           "cold_read_failed": cold_failed,
           "judge_failures": res["qc_report"].get("judge_failures") or {}}
    for k in ("error", "skipped"):                  # a review that did not run
        if res["review"].get(k):
            row[k] = res["review"][k]
    return row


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


def utf8_or_error():
    """The console streams set to UTF-8 (the log lines hold arrows and
    dashes a Windows console's code page cannot encode); and the reason
    this Python cannot run a decoration, or None: every run file is UTF-8,
    so the default text encoding must be too."""
    import codecs
    import locale
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    enc = locale.getpreferredencoding(False)
    if codecs.lookup(enc).name == "utf-8":
        return None
    return (f"the run cannot start: this Python reads and writes text files as {enc}, "
            f"not UTF-8. Set the environment variable PYTHONUTF8=1 and start again")


def main(argv=None, *, relaunch=None):
    """`relaunch`: the command that runs this entry point again (for
    `run.detach`); default `python -m nl_wrapper`."""
    args = build_parser().parse_args(argv)
    bad = utf8_or_error()
    if bad and not args.describe:
        print(bad, file=sys.stderr)
        return 2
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
        summary = execute(cfg, log=lambda m: print(m, flush=True))
    except (ConfigError, errors.InputError) as e:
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
        return relaunch_detached(args, out / L.SET_LOG_FILE, ["--detach-child"], relaunch)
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
    return relaunch_detached(args, out / L.RUNNER_LOG_FILE, ["--set", "run.detach=false"],
                             relaunch)


def relaunch_detached(args, log, extra, relaunch=None):
    """Run this command again in a session of its own (it survives the
    terminal or the session that started it), with `extra` arguments,
    its output appended to `log`."""
    cmd = (relaunch or [sys.executable, "-u", "-m", "nl_wrapper"]) + [
        str(Path(args.config).resolve()), *[x for s in args.sets for x in ("--set", s)],
        *extra]
    with open(log, "ab") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"detached: pid {proc.pid}, log {log}")
    return 0
