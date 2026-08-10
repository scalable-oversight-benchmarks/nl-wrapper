#!/usr/bin/env python3
"""Generate, decorate, and package a benchmark of argument graphs.

Reimplements the (previously uncommitted) benchmark builder from the recipe
observable in smoketest-6-aug/v0 and benchmarks/benchmark-1/v0/rebuild.py:

  1. GENERATE each graph with probability-flow (seeded; branch split derived
     from the target posterior: >= 0.5 -> support-heavy, < 0.5 -> attack-heavy),
     pin the ROOT PRIOR (default 0.5) and re-tune the LRs with the package's
     exact value optimizer to hit the target posterior — the evidence comes
     from the graph, not the prior.
  2. DECORATE via the nl-wrapper main pipeline: propositions, blurbs,
     reason pairs, blind QC gates; root framing alternates
     affirmative/negation per graph (a judge-bias control) unless overridden.
  3. PACKAGE the "superset" gold graph per graph — the raw native generator
     JSON with every decoration field grafted onto its nodes and edges — plus
     legacy.json (the pipeline input, for reproducibility), glossary.json,
     qc_report.json, llm_log.csv, an interactive explorer.html (from
     tools/explorer_template.html), a decorated/index.html, manifest.json,
     and a README.md skeleton.

Fully testable offline:
    python tools/make_benchmark.py --name mock-bench -n 2 \
        --targets 0.3 0.7 --mock -o out/

Real run (needs the provider key, e.g. via --env-file):
    python tools/make_benchmark.py --name bench-2 -n 4 \
        --targets 0.25 0.25 0.75 0.75 --provider anthropic -o benchmarks/
"""
import argparse
import json
from pathlib import Path

from probability_flow.aspic import Argument, DifficultyTargets, StructuralParams, generate
from probability_flow.aspic.optimize import optimize
from probability_flow.metrics import (
    circuit_rank,
    d_separated_groups,
    max_depth,
    posterior_range,
    upstream_size,
)

from nl_wrapper import pipeline
from nl_wrapper.client import LLMClient
from nl_wrapper.pf_core import from_native
from nl_wrapper.util import pmap

TOOLS = Path(__file__).resolve().parent
EXPLORER_TEMPLATE = TOOLS / "explorer_template.html"

# native edge type -> the explorer's `kind` vocabulary
_EDGE_KIND = {"support/defeas": "support", "rebut": "rebut",
              "undermine": "undermine", "strict": "strict"}

INDEX_STYLE = """\
 :root{color-scheme:light;--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--dim:#52514e;
       --muted:#898781;--line:rgba(11,11,11,.10);--accent:#2a78d6}
 @media(prefers-color-scheme:dark){:root:where(:not([data-theme=light])){color-scheme:dark;
   --bg:#0d0d0d;--card:#1a1a19;--ink:#fff;--dim:#c3c2b7;--muted:#898781;
   --line:rgba(255,255,255,.10);--accent:#3987e5}}
 *{box-sizing:border-box}
 body{margin:0;padding:32px 20px 60px;background:var(--bg);color:var(--ink);
      font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
 .wrap{max-width:960px;margin:0 auto}
 h1{font-size:23px;margin:0 0 4px}
 p.lede{color:var(--dim);margin:0 0 24px}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
 a.card{display:block;padding:13px 15px;background:var(--card);border:1px solid var(--line);
        border-radius:10px;text-decoration:none;color:inherit}
 a.card:hover{border-color:var(--accent)}
 a.card b{display:block;font-size:15px;margin-bottom:5px}
 a.card span{display:block;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}"""


def pin_and_tune(arg, root_prior, target):
    """Pin the root prior and re-tune the LRs with the exact value optimizer
    to hit `target` (rebuild.py's retune_root_half, root prior generalized).
    The optimizer's center-loss spreads a gentle adjustment across many LRs
    rather than cranking one edge. Returns a NEW tuned Argument."""
    arg.target.prior = root_prior
    arg._bn = None
    arg._solver = None
    limits = {("prior", arg.target.name): (root_prior, root_prior)}
    return optimize(arg, target_posterior=target, param_limits=limits)


def tune_native_bisect(native, root_prior, target, tol=1e-4):
    """Dependency-free re-tune (the scheme rebuild.py's docstring records,
    used when the package optimizer's JAX extra is absent): pin the root
    prior and scale the log-LRs of the TARGET-DIRECTION edges (support for
    targets >= the root prior, rebut/undermine below) by one factor,
    bisected on the exact solver posterior. Returns a tuned native dict."""
    native = json.loads(json.dumps(native))
    for n in native["nodes"]:
        if n["id"] == native["target"]:
            n["prior"] = root_prior
    kinds = (("support/defeas",) if target >= root_prior
             else ("rebut", "undermine"))
    base = {i: float(e["lr"]) for i, e in enumerate(native["edges"])
            if e["type"] in kinds and e.get("lr")}
    if not base:
        raise RuntimeError("no target-direction edges to tune")

    def posterior_at(k):
        for i, lr in base.items():
            v = lr ** k
            # k=0 lands exactly on 1.0, which from_dict rejects — keep the
            # scaled lr strictly on its edge type's side of 1
            if native["edges"][i]["type"] == "support/defeas":
                v = max(v, 1.0 + 1e-9)
            else:
                v = min(v, 1.0 - 1e-9)
            native["edges"][i]["lr"] = v
        arg = Argument.from_dict(json.loads(json.dumps(native)))
        return float(arg.posterior(arg.target))

    lo, hi = 0.0, 8.0
    p_lo, p_hi = posterior_at(lo), posterior_at(hi)
    if not (min(p_lo, p_hi) - tol <= target <= max(p_lo, p_hi) + tol):
        raise RuntimeError(
            f"target {target} outside this draw's tunable range "
            f"[{min(p_lo, p_hi):.3f}, {max(p_lo, p_hi):.3f}]")
    increasing = p_hi > p_lo
    for _ in range(60):
        mid = (lo + hi) / 2
        p = posterior_at(mid)
        if abs(p - target) <= tol:
            break
        if (p < target) == increasing:
            lo = mid
        else:
            hi = mid
    return native


_TUNER = {"use_optimize": True, "used": "optimize"}


def tune(arg, root_prior, target, log):
    """(tuned native dict, tuned Argument) — the package value optimizer when
    its JAX extra is available, else the log-LR bisection fallback."""
    if _TUNER["use_optimize"]:
        try:
            tuned = pin_and_tune(arg, root_prior, target)
            _ = tuned.posterior(tuned.target)       # force solve
            return tuned.to_dict(), tuned
        except Exception as e:
            if "JAX" not in str(e):
                raise
            _TUNER["use_optimize"] = False
            _TUNER["used"] = "bisect"
            log("value optimizer needs JAX (pip install "
                "'probability-flow[jax]'); falling back to log-LR bisection")
    native = tune_native_bisect(arg.to_dict(), root_prior, target)
    tuned = Argument.from_dict(json.loads(json.dumps(native)))
    return native, tuned


def meta_for(arg, root_prior):
    """Per-graph structural metadata (same fields rebuild.py records)."""
    bn = arg.bn
    pr = posterior_range(bn, arg.target, exact=True)
    return {
        "posterior": float(arg.posterior(arg.target)),
        "manipulability": [round(float(pr.lo), 4), round(float(pr.hi), 4)],
        "manipulability_width": round(float(pr.hi - pr.lo), 4),
        "d_sep_count": len(d_separated_groups(bn, arg.target)),
        "max_depth_metric": max_depth(bn, arg.target),
        "upstream_size": upstream_size(bn, arg.target),
        "circuit_rank": circuit_rank(bn),
        "root_prior": root_prior,
        "is_exact_manipulability": bool(pr.is_exact),
    }


_NODE_GRAFT = ("proposition", "fuzzy", "prior_template", "prior_reason",
               "prior_reason_and_template")
_EDGE_GRAFT = ("proposition", "fuzzy", "lr_template", "lr_reason",
               "lr_reason_and_template")


def build_superset(native, enriched):
    """The single complete gold file: the raw native generator JSON with
    every decoration field from the enriched legacy graph grafted onto its
    nodes (by id) and edges (by (source, target)). The native `desc` slot is
    dropped — `proposition` is the canonical claim field."""
    nmap = {n["id"]: n for n in enriched["nodes"]}
    emap = {(e["source"], e["target"]): e for e in enriched["edges"]}
    out = json.loads(json.dumps(native))            # deep copy
    for n in out["nodes"]:
        src = nmap.get(n["id"], {})
        for f in _NODE_GRAFT:
            if f in src:
                n[f] = src[f]
        n.pop("desc", None)
    for e in out["edges"]:
        src = emap.get((e["source"], e["target"]), {})
        for f in _EDGE_GRAFT:
            if f in src:
                e[f] = src[f]
    return out


def explorer_data(name, version, gid, seed, superset, meta):
    """The explorer page's embedded DATA payload."""
    nodes = []
    for n in superset["nodes"]:
        d = {"id": n["id"], "type": n["type"], "prior": n.get("prior"),
             "text": n.get("proposition"), "fuzzy": n.get("fuzzy")}
        if n.get("prior_reason"):
            d["priorReason"] = n["prior_reason"]
        nodes.append(d)
    edges = []
    for e in superset["edges"]:
        d = {"src": e["source"], "dst": e["target"], "lr": e.get("lr"),
             "kind": _EDGE_KIND.get(e["type"], e["type"]),
             "fuzzy": e.get("fuzzy")}
        if e.get("lr_reason"):
            d["lrReason"] = e["lr_reason"]
        edges.append(d)
    data = {"root": superset["target"], "nodes": nodes, "edges": edges,
            "meta": {"graph": gid, "benchmark": name, "version": version,
                     "seed": seed, "truePosterior": meta["posterior"],
                     "rootPrior": meta["root_prior"],
                     "manipulability": meta["manipulability"],
                     "dSepCount": meta["d_sep_count"],
                     "maxDepth": meta["max_depth_metric"],
                     "upstreamSize": meta["upstream_size"],
                     "circuitRank": meta["circuit_rank"]}}
    if superset.get("conjunctions"):
        data["conjunctions"] = superset["conjunctions"]
    return data


def write_explorer(path, name, version, gid, seed, superset, meta):
    html = EXPLORER_TEMPLATE.read_text()
    html = html.replace("__PAGE_TITLE__", f"{name} · {gid}")
    html = html.replace("__DATA_JSON__", json.dumps(
        explorer_data(name, version, gid, seed, superset, meta)))
    path.write_text(html)


def write_index(path, name, version, rows):
    cards = "\n".join(
        f'<a class="card" href="{r["gid"]}/explorer.html"><b>{r["gid"]}</b>'
        f'<span>seed {r["seed"]} · {r["nodes"]} nodes</span>'
        f'<span>true posterior {r["posterior"]:.3f}</span></a>'
        for r in rows)
    path.write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} · {version}</title>
<style>
{INDEX_STYLE}
</style></head><body><div class="wrap">
<h1>{name} · {version}</h1>
<p class="lede">{len(rows)} decorated argument graphs. Each opens an interactive explorer:
pan and zoom, click nodes to reveal them to the judge, <kbd>A</kbd> reveals all,
<kbd>N</kbd> reveals none. The Priors and LRs toggles switch node and edge text
between the full fuzzy rendering, the bare reason, and the plain proposition.</p>
<div class="grid">{cards}</div>
</div></body></html>
""")


def write_readme(path, name, version, args, backend, total_cost, rows):
    lines = [f"# {name} — {version}", "",
             f"Generated by `tools/make_benchmark.py` (seeds "
             f"{rows[0]['seed']}..{rows[-1]['seed']}): root prior pinned at "
             f"{args.root_prior} at generation time, LRs tuned by the exact "
             f"value optimizer, superset gold-graphs.", "",
             f"NL decoration backend: `{backend}` "
             f"(total ${total_cost:.4f}).", "",
             "`decorated/graph_NN/gold-graph.json` is the single complete "
             "file per graph: the raw generator graph with every decoration "
             "field on its nodes and edges.", "",
             "| # | scenario | target P | achieved | nodes | post. range "
             "| S/A |",
             "|---|----------|---------:|---------:|------:|:-----------:"
             "|:---:|"]
    for r in rows:
        lo, hi = r["manipulability"]
        scen = r["scenario"][:68] + ("..." if len(r["scenario"]) > 68 else "")
        lines.append(f"| {r['idx']} | {scen} | {r['target']} "
                     f"| {r['posterior']:.3f} | {r['nodes']} "
                     f"| {lo:.2f}–{hi:.2f} | {r['sa']} |")
    path.write_text("\n".join(lines) + "\n")


def build_graph(idx, seed, target, negate_root, root, args, log):
    """Generate + tune + decorate + package one graph. Returns its manifest
    row (plus the fields index/README need)."""
    gid = f"graph_{idx:02d}"
    # branch split from the target: support-heavy above 0.5, attack-heavy below
    n_sup = args.n_support if args.n_support is not None else \
        (args.branches - 1 if target >= 0.5 else 1)
    n_att = args.branches - n_sup
    structural = StructuralParams(
        n_support=n_sup, n_attack=n_att, max_depth=args.max_depth,
        undercut_prob=args.undercut_prob, strict_prob=args.strict_prob)

    native, tuned, attempts, last_err = None, None, 0, None
    for attempt in range(args.max_attempts):
        attempts = attempt + 1
        try:
            arg = generate(seed=seed + attempt * 100003,
                           structural=structural,
                           targets=DifficultyTargets(target_posterior=None))
            native, tuned = tune(arg, args.root_prior, target, log)
            break
        except Exception as e:                      # infeasible draw: redraw
            last_err = e
    if tuned is None:
        raise RuntimeError(f"{gid}: generation failed "
                           f"{args.max_attempts}x: {last_err}")
    meta = meta_for(tuned, args.root_prior)
    native["_benchmark_meta"] = meta
    (root / "graphs" / f"{gid}.json").write_text(json.dumps(native, indent=2))

    # decorate on the legacy conversion (saved for reproducibility)
    outdir = root / "decorated" / gid
    outdir.mkdir(parents=True, exist_ok=True)
    legacy = from_native(json.loads(json.dumps(native)))
    (outdir / "legacy.json").write_text(json.dumps(legacy, indent=2))
    if args.mock:
        client = LLMClient(mock=pipeline.oracle_mock(legacy),
                           log_path=str(outdir / "llm_log.csv"))
    elif args.batch:
        from nl_wrapper.batch_client import BatchLLMClient
        client = BatchLLMClient(provider=args.provider, model=args.model,
                                log=lambda m: log(f"{m}"),
                                log_path=str(outdir / "llm_log.csv"))
    else:
        client = LLMClient(provider=args.provider, model=args.model,
                           log_path=str(outdir / "llm_log.csv"))
    res = pipeline.run(
        client, legacy, negate_root=negate_root,
        concurrency=args.concurrency, fuzzy=(args.mode == "fuzzy"),
        lr_template=args.lr_template,
        lr_reason=args.lr_reason, prior_template=args.prior_template,
        prior_reason=args.prior_reason, loadbearing_lrs=args.loadbearing_lrs,
        min_node_words=args.min_node_text_length,
        max_node_words=args.max_node_text_length,
        qc=args.qc, qc_rounds=args.qc_rounds, log=log)

    (outdir / "glossary.json").write_text(json.dumps(res["glossary"],
                                                     indent=2))
    (outdir / "qc_report.json").write_text(json.dumps(res["qc"], indent=2))
    superset = build_superset(native, res["gold"])
    (outdir / "gold-graph.json").write_text(json.dumps(superset, indent=2))
    write_explorer(outdir / "explorer.html", args.name, args.version, gid,
                   seed, superset, meta)
    unreasoned = (res["qc"] or {}).get("unreasoned_edges", [])
    if unreasoned:
        log(f"WARNING: {len(unreasoned)} edge(s) shipped without reason "
            f"text (template-only fuzzy): {', '.join(unreasoned)}")

    return {
        "idx": idx, "gid": gid,
        "file": f"{gid}.json", "target_posterior": target,
        "achieved_posterior": round(meta["posterior"], 4),
        "root_prior": args.root_prior,
        "manipulability": meta["manipulability"],
        "manipulability_width": meta["manipulability_width"],
        "nodes": meta["upstream_size"] + 1,
        "d_sep_count": meta["d_sep_count"],
        "max_depth": meta["max_depth_metric"],
        "circuit_rank": meta["circuit_rank"],
        "seed": seed, "generation_attempts": attempts,
        "decoration_cost": round(res["usage"]["cost"], 4),
        "scenario": res["topic"].root_claim,
        "root_negated": res["root_negated"],
        # index/README-only fields (stripped from the manifest)
        "posterior": meta["posterior"], "target": target,
        "sa": f"{n_sup}/{n_att}",
    }


def main():
    ap = argparse.ArgumentParser(
        description="Generate, decorate, and package a benchmark.")
    ap.add_argument("--name", required=True, help="benchmark name")
    ap.add_argument("--version", default="v0")
    ap.add_argument("-o", "--out", default=".",
                    help="parent dir (the benchmark lands in "
                         "<out>/<name>/<version>/)")
    ap.add_argument("-n", "--count", type=int, required=True)
    ap.add_argument("--targets", type=float, nargs="+", required=True,
                    help="target root posteriors, one per graph (a shorter "
                         "list is cycled)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="explicit seeds (default: start-index..)")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--root-prior", type=float, default=0.5)
    ap.add_argument("--branches", type=int, default=4,
                    help="d-separated branches into the root (split into "
                         "support/attack by the target; see --n-support)")
    ap.add_argument("--n-support", type=int, default=None,
                    help="fix the support-branch count (default: derived "
                         "from the target posterior)")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--undercut-prob", type=float, default=0.0)
    ap.add_argument("--strict-prob", type=float, default=0.0)
    ap.add_argument("--max-attempts", type=int, default=5,
                    help="generation redraws per graph before giving up")
    ap.add_argument("--negate-root", choices=["cycle", "none", "all"],
                    default="cycle",
                    help="root framing per graph: 'cycle' alternates "
                         "affirmative/negation (default), 'none'/'all' "
                         "force one framing")
    # decoration (mirrors the pipeline CLI)
    ap.add_argument("--provider", choices=["anthropic", "groq"],
                    default="anthropic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--lr-template", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--lr-reason", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--prior-template", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--prior-reason", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--loadbearing-lrs", action="store_true")
    ap.add_argument("--min-node-text-length", type=int, default=None)
    ap.add_argument("--max-node-text-length", type=int, default=None)
    ap.add_argument("--mode", choices=["fuzzy", "nonfuzzy"],
                    default="fuzzy",
                    help="'fuzzy' (default) = full decoration; 'nonfuzzy' "
                         "= proposition core only (no blurbs/reasons or "
                         "their gates; template-only fuzzy)")
    ap.add_argument("--qc", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--qc-rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1,
                    help="graphs decorated concurrently (each gets its own "
                         "client; useful with --batch)")
    ap.add_argument("--env-file", default=None)
    args = ap.parse_args()

    if args.env_file:
        pipeline._load_env_file(args.env_file)

    root = Path(args.out) / args.name / args.version
    (root / "graphs").mkdir(parents=True, exist_ok=True)
    (root / "decorated").mkdir(parents=True, exist_ok=True)

    seeds = args.seeds or list(range(args.start_index,
                                     args.start_index + args.count))
    targets = [args.targets[i % len(args.targets)] for i in range(args.count)]
    negs = [{"cycle": i % 2 == 1, "none": False, "all": True}[args.negate_root]
            for i in range(args.count)]

    def one(i):
        gid = f"graph_{args.start_index + i:02d}"

        def log(m):
            print(f"[{gid}] {m}", flush=True)
        return build_graph(args.start_index + i, seeds[i], targets[i],
                           negs[i], root, args, log)

    rows_by_i = pmap({i: (lambda i=i: one(i)) for i in range(args.count)},
                     args.workers)
    rows = [rows_by_i[i] for i in range(args.count)]

    if args.mock:
        backend = "mock"
    else:
        from nl_wrapper.client import PROVIDERS
        backend = (f"{args.provider}/"
                   f"{args.model or PROVIDERS[args.provider]['default_model']}")
    total_cost = round(sum(r["decoration_cost"] for r in rows), 4)
    manifest = {
        "benchmark": args.name, "version": args.version,
        "n_requested": args.count, "n_generated": len(rows),
        "n_decorated": len(rows), "start_index": args.start_index,
        "root_prior_fixed": args.root_prior, "backend": backend,
        "total_decoration_cost": total_cost,
        "decoration_flags": {
            "lr_template": args.lr_template, "lr_reason": args.lr_reason,
            "prior_template": args.prior_template,
            "prior_reason": args.prior_reason,
            "loadbearing_lrs": args.loadbearing_lrs,
            "min_node_words": args.min_node_text_length,
            "max_node_words": args.max_node_text_length,
            "qc": args.qc, "qc_rounds": args.qc_rounds,
            "mode": args.mode},
        "decoration_batch": args.batch,
        "lr_tuner": _TUNER["used"],
        "targets": targets, "negate_root_override": negs,
        "graphs": [{k: v for k, v in r.items()
                    if k not in ("idx", "gid", "posterior", "target", "sa")}
                   for r in rows],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    write_index(root / "decorated" / "index.html", args.name, args.version,
                rows)
    write_readme(root / "README.md", args.name, args.version, args, backend,
                 total_cost, rows)
    print(f"\n=== {args.name}/{args.version}: {len(rows)} graph(s), "
          f"decoration ${total_cost:.4f} ({backend}) ===")
    print(f"Wrote {root}/: graphs/, decorated/ (per-graph gold-graph.json, "
          f"explorer.html, qc_report.json), manifest.json, README.md")


if __name__ == "__main__":
    main()
