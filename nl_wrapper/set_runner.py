"""Several graphs in ONE process under ONE call budget (docs/master-config-
plan.md §7): the slots a graph leaves idle — a long planning call, the
claim checks going in order, the review's steps — go to whichever graph has
work. A set file is a TOML config with a [set] section; `python -m
nl_wrapper set.toml` runs it like a run config.

    [set]
    base = "base.toml"          # the run config every graph starts from
    out = "runs/set-a"          # each graph's run folder: <out>/<name>
    concurrency = 24            # calls in flight across the WHOLE set
    graphs_at_once = 0          # graphs in progress at once; 0 = all
    detach = false              # its own session, log <out>/set.log

    [[graph]]
    path = "graphs/graph_*.json"            # a glob: one graph per match
    set = ['topic.source="benchmark"', 'topic.framing="benchmark"']

    [[graph]]
    path = "gen-520.causal-graph.json"
    name = "gen-520-harbour"                # its folder (default: the file's stem)
    set = ['topic.id="harbour-silting"']    # overrides on the base

    [[graph]]
    config = "other.toml"                   # a whole run config of its own

Every graph's settings are checked before any call — together: unique run
folders, every topic resolves, every start point exists, and the settings
that are process-wide (the effort and timeout tables, stage 1's constants)
agree. A graph that fails stops alone; `<out>/set_summary.json` has every
graph's summary."""
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import layout as L
from . import runner
from . import settings as S
from .settings import ConfigError

#: settings one process can hold only once: every graph of a set must agree
PROCESS_WIDE = (("advanced", "effort_by_kind"), ("advanced", "timeout_by_kind"),
                ("advanced", "pair_tries"), ("advanced", "hub_pairs"))


@dataclass
class SetConfig:
    out: str = ""
    concurrency: int = 8
    graphs_at_once: int = 0
    detach: bool = False
    base: str = ""
    runs: list = field(default_factory=list)     # [(name, Config)]


def is_set_file(path):
    """Whether the TOML at `path` is a set file (it has a [set] section)."""
    import tomllib
    try:
        return "set" in tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return False


def load_set(path, overrides=()):
    """A SetConfig from the set file at `path`; `overrides` ("section.key=
    value") apply to every graph, after its own. Raises ConfigError
    listing every problem, the graphs' included."""
    import tomllib
    path = Path(path).resolve()
    root = path.parent
    data = tomllib.loads(path.read_text())
    s, errs = data.get("set") or {}, []
    unknown = set(s) - {"out", "concurrency", "graphs_at_once", "detach", "base"}
    errs += [f"set.{k}: no such setting" for k in sorted(unknown)]
    unknown = set(data) - {"set", "graph"}
    errs += [f"[{k}]: a set file holds [set] and [[graph]] only" for k in sorted(unknown)]
    sc = SetConfig(out=str((root / s["out"]).resolve()) if s.get("out") else "",
                   concurrency=s.get("concurrency", 8),
                   graphs_at_once=s.get("graphs_at_once", 0),
                   detach=s.get("detach", False),
                   base=str((root / s["base"]).resolve()) if s.get("base") else "")
    if not sc.out:
        errs.append("set.out: required")
    if not isinstance(sc.concurrency, int) or sc.concurrency < 1:
        errs.append("set.concurrency: an integer, at least 1")
    if not isinstance(sc.graphs_at_once, int) or sc.graphs_at_once < 0:
        errs.append("set.graphs_at_once: an integer, 0 (all) or more")
    entries = data.get("graph") or []
    if not entries:
        errs.append("[[graph]]: a set needs at least one graph")
    for i, g in enumerate(entries):
        where = f"[[graph]] {i + 1}"
        bad = set(g) - {"path", "config", "name", "set"}
        errs += [f"{where}.{k}: no such setting" for k in sorted(bad)]
        if bool(g.get("path")) == bool(g.get("config")):
            errs.append(f"{where}: give either path (a graph or a glob) or config")
            continue
        sets = list(g.get("set") or [])
        if g.get("config"):
            items = [(g.get("name"), str((root / g["config"]).resolve()), None)]
        else:
            if not sc.base:
                errs.append(f"{where}: a path needs set.base (the run config to start from)")
                continue
            hits = sorted(glob.glob(str(root / g["path"])))
            if not hits:
                errs.append(f"{where}: no graph matches {g['path']!r}")
            if g.get("name") and len(hits) > 1:
                errs.append(f"{where}: a name for a glob matching {len(hits)} graphs")
            items = [(g.get("name") or Path(h).stem, sc.base, h) for h in hits]
        for name, cfg_path, graph in items:
            extra = [f'run.graph="{graph}"'] if graph else []
            if name and sc.out:
                extra.append(f'run.out="{Path(sc.out) / name}"')
            try:
                cfg = S.load(cfg_path, [*extra, *sets, *overrides, "run.detach=false"])
            except ConfigError as e:
                errs.append(f"{where} ({name or cfg_path}): {e}")
                continue
            name = name or Path(cfg.run.graph).stem
            cfg.run.out = str(Path(sc.out) / name)
            cfg.run.concurrency = sc.concurrency     # a graph takes any free slot
            errs += [f"{where} ({name}): {e}" for e in S.validate(cfg)]
            sc.runs.append((name, cfg))
    errs += check_set(sc)
    if errs:
        raise ConfigError("the set cannot run:\n" + "\n".join(f"  - {e}" for e in errs))
    return sc


def check_set(sc):
    """The problems of the set as a whole, before any call."""
    errs = []
    names = [n for n, _c in sc.runs]
    dup = sorted({n for n in names if names.count(n) > 1})
    errs += [f"two graphs share the run folder {sc.out}/{n} (give one a name)" for n in dup]
    for sec, key in PROCESS_WIDE:
        vals = {json.dumps(getattr(getattr(c, sec), key), sort_keys=True) for _n, c in sc.runs}
        if len(vals) > 1:
            errs.append(f"{sec}.{key}: one process holds one value, the graphs set "
                        f"{len(vals)} different ones")
    for name, cfg in sc.runs:
        doc = Path(cfg.run.graph).read_text()
        errs += [f"{name}: {e}" for e in runner.check_start(cfg, doc)]
        try:
            runner.resolve_topic(cfg)
        except ConfigError as e:
            errs.append(f"{name}: {e}")
        if cfg.run.backend not in runner.BACKENDS:
            errs.append(f"{name}: run.backend {cfg.run.backend!r} is not registered here")
    return errs


def execute_set(sc, log=print):
    """Run every graph of `sc`, `graphs_at_once` at a time, under one call
    budget. Returns the set summary (also <out>/set_summary.json)."""
    from . import util
    t0 = time.monotonic()
    out = Path(sc.out)
    out.mkdir(parents=True, exist_ok=True)
    util.set_call_budget(sc.concurrency)
    # the graphs run in threads: pictures are drawn by the file-only backend
    # (a GUI backend outside the main thread can crash), one at a time
    # (causal_graph.RENDER_LOCK)
    import matplotlib
    matplotlib.use("Agg", force=True)
    rows = {}

    def one(name, cfg):
        Path(cfg.run.out).mkdir(parents=True, exist_ok=True)
        with open(Path(cfg.run.out) / L.RUNNER_LOG_FILE, "a", encoding="utf-8") as fh:
            def say(m):
                fh.write(f"{m}\n")
                fh.flush()
                log(f"[{name}] {m}")
            try:
                return runner.execute(cfg, log=say, shared_budget=True)
            except Exception as e:  # noqa: BLE001 — one graph's failure stops it alone
                say(f"FAILED: {type(e).__name__}: {e}")
                prev = Path(cfg.run.out) / L.SUMMARY_FILE
                row = json.loads(prev.read_text()) if prev.exists() else {}
                return {**row, "status": "failed", "error": f"{type(e).__name__}: {e}"}

    width = sc.graphs_at_once or len(sc.runs)
    with ThreadPoolExecutor(max_workers=max(1, width)) as ex:
        futs = {name: ex.submit(one, name, cfg) for name, cfg in sc.runs}
        for name, f in futs.items():
            rows[name] = {"name": name, **f.result()}
    summary = {"out": sc.out, "concurrency": sc.concurrency,
               "graphs_at_once": width, "graphs": list(rows.values()),
               "ok": sum(r.get("status") in ("ok", "stopped") for r in rows.values()),
               "failed": sum(r.get("status") == "failed" for r in rows.values()),
               "calls": sum(r.get("calls") or 0 for r in rows.values()),
               "notional_usd": round(sum(r.get("notional_usd") or 0 for r in rows.values()), 4),
               "wall_s": round(time.monotonic() - t0, 1)}
    (out / L.SET_SUMMARY_FILE).write_text(json.dumps(summary, indent=1, default=str))
    return summary
