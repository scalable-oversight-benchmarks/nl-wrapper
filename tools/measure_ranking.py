#!/usr/bin/env python3
"""Measure link-ranking inversions in decorated documents: for every claim
with two or more causes (or outcomes) whose link strengths differ by at
least MIN_GAP_BITS, a blind judge ranks the links strongest first and the
order is scored against the numbers (nl_wrapper.ranking).

Modes: `claims` (the claims alone — the strength the pairings imply),
`text` (the claims + each link's generated relation text — what a reader
sees), `template` (the claims + each link's template at the current band
words — a control). Each (set, mode) is judged `--votes` times, the links
shown in a different shuffled order every vote.

    # ALWAYS dry-run first: the sets and the planned call count
    python tools/measure_ranking.py --document runs/X --dry-run
    # offline plumbing check (an oracle that always ranks by the numbers)
    python tools/measure_ranking.py --document runs/X --mock -o /tmp/rank
    # the real measurement (production judge: Opus through the harness)
    python tools/measure_ranking.py --document runs/X --votes 3 -o out/rank

Outputs in -o: ranking_results.json (every set, every vote and its score),
ranking_summary.md (inversion rates per mode, per set), llm_log.csv."""
import argparse
import importlib
import json
import os
import sys
import threading
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nl_wrapper import decorated, ranking  # noqa: E402
from nl_wrapper.schemas import LinkRanking  # noqa: E402
from nl_wrapper.util import pmap  # noqa: E402

PRODUCTION_CLIENT = "claude_code_harness.nl_client:ClaudeCodeClient"
PRODUCTION_MODEL = "claude-opus-5"
DOCUMENT_NAMES = ("decorated-causal-graph.json", "decorated.causal-graph.json")
KIND = "qc_ranking"


def find_document(p):
    p = Path(p)
    if p.is_file():
        return p
    for d in [p, *sorted(x for x in p.rglob("*") if x.is_dir())]:
        for name in DOCUMENT_NAMES:
            if (d / name).is_file():
                return d / name
    raise FileNotFoundError(f"no decorated document under {p}")


def build_calls(read, modes, votes):
    """[(set index, mode, vote, user, labels)] for every judgment."""
    sets = ranking.ranking_sets(read)
    calls = []
    for si, rs in enumerate(sets):
        for mode in modes:
            for v in range(votes):
                user, labels = ranking.ranking_user(rs, read, mode, vote=v)
                calls.append((si, mode, v, user, labels))
    return sets, calls


def oracle(sets, calls):
    """An offline judge that always ranks by the numbers."""
    truth = {}
    for si, _, _, user, labels in calls:
        by_edge = {e: lab for lab, e in labels.items()}
        truth[user] = [by_edge[lk["edge"]] for lk in sets[si]["links"]]

    def stub(*, kind, schema, system, user):
        return LinkRanking(order=truth[user], reasoning="oracle")
    return stub


def make_client(args, sets, calls, log_path):
    if args.mock:
        from nl_wrapper.client import LLMClient
        return LLMClient(mock=oracle(sets, calls), log_path=log_path), "mock-oracle"
    if args.client_class != "api":
        if args.client_class.startswith("claude_code_harness") and args.harness:
            sys.path.insert(0, args.harness)
        mod, _, cls = args.client_class.partition(":")
        c = getattr(importlib.import_module(mod), cls)(model=args.model, log_path=log_path)
        return c, f"{args.client_class}/{getattr(c, 'model', args.model)}"
    if args.env_file:
        from nl_wrapper import pipeline
        pipeline._load_env_file(args.env_file)
    from nl_wrapper.client import LLMClient
    c = LLMClient(provider=args.provider, model=args.model, log_path=log_path)
    return c, f"{c.provider}/{c.model}"


def judge_all(client, sets, calls, workers=8, log=print):
    done, lock, total = [0], threading.Lock(), len(calls)

    def one(si, mode, user, labels):
        try:
            out = client.structured(kind=KIND, schema=LinkRanking,
                                    system=ranking.system(mode), user=user)
            res = {"order": list(out.order), "reasoning": out.reasoning,
                   "score": ranking.score(sets[si], out.order, labels)}
        except Exception as e:  # noqa: BLE001 — a failed vote is recorded
            res = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        with lock:
            done[0] += 1
            if log and (done[0] % max(1, total // 10) == 0 or done[0] == total):
                log(f"  {done[0]}/{total} calls")
        return res

    thunks = {i: (lambda c=c: one(c[0], c[1], c[3], c[4])) for i, c in enumerate(calls)}
    raw = pmap(thunks, workers)
    return [{"set": c[0], "mode": c[1], "vote": c[2], "labels": c[4], **raw[i]}
            for i, c in enumerate(calls)]


def summarize(sets, judged, modes):
    """Per mode: scored pair-votes, inversions, rate; per set and pair: the
    inverted votes out of the usable ones."""
    out = {"modes": {}, "sets": []}
    for mode in modes:
        js = [j for j in judged if j["mode"] == mode]
        ok = [j for j in js if j.get("score")]
        sc = sum(j["score"]["scored"] for j in ok)
        inv = sum(j["score"]["inverted"] for j in ok)
        out["modes"][mode] = {"votes": len(js), "unusable": len(js) - len(ok),
                              "scored_pair_votes": sc, "inverted": inv,
                              "rate": round(inv / sc, 3) if sc else None}
    for si, rs in enumerate(sets):
        rec = {"node": rs["node"], "side": rs["side"],
               "links": [{k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in lk.items()} for lk in rs["links"]],
               "pairs": []}
        for a, b, g in rs["pairs"]:
            row = {"stronger": a, "weaker": b, "gap": round(g, 3),
                   "scored": g >= ranking.MIN_GAP_BITS}
            for mode in modes:
                vs = [j for j in judged if j["set"] == si and j["mode"] == mode
                      and j.get("score")]
                inv = defaultdict(int)
                for j in vs:
                    for p in j["score"]["pairs"]:
                        if (p["stronger"], p["weaker"]) == (a, b):
                            inv[mode] += p["inverted"]
                row[mode] = f"{inv[mode]}/{len(vs)}"
            rec["pairs"].append(row)
        out["sets"].append(rec)
    return out


def markdown(report, read):
    N = read["nodes"]
    modes = report["config"]["modes"]
    s = report["summary"]
    lines = [f"# Link ranking — {report['config']['document']}", "",
             f"judge: {report['config']['judge']}; votes {report['config']['votes']}; "
             f"scored pairs differ by >= {ranking.MIN_GAP_BITS} b", "",
             "| mode | votes | unusable | scored pair-votes | inverted | rate |",
             "|---|---|---|---|---|---|"]
    for m in modes:
        r = s["modes"][m]
        rate = "—" if r["rate"] is None else f"{r['rate']:.0%}"
        lines.append(f"| {m} | {r['votes']} | {r['unusable']} | {r['scored_pair_votes']} "
                     f"| {r['inverted']} | {rate} |")
    lines += ["", "## Per pair (inverted votes / usable votes)", ""]
    for rec in s["sets"]:
        node = rec["node"]
        lines.append(f"### {node} — {rec['side']}: {N[node]['proposition'][:110]}")
        for lk in rec["links"]:
            lines.append(f"- {lk['other']} ({lk['bits']:+.2f} b; up {lk['up']:.2f}, "
                         f"down {lk['down']:.2f}): {N[lk['other']]['proposition'][:110]}")
        lines += ["", "| stronger | weaker | gap b | scored | "
                  + " | ".join(modes) + " |", "|---|---|---|---|" + "---|" * len(modes)]
        oth = {lk["edge"]: lk["other"] for lk in rec["links"]}
        for p in rec["pairs"]:
            lines.append(f"| {oth[p['stronger']]} | {oth[p['weaker']]} | {p['gap']:.2f} | "
                         f"{'yes' if p['scored'] else 'no'} | "
                         + " | ".join(p[m] for m in modes) + " |")
        lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--document", required=True,
                    help="a decorated document, or a directory holding one")
    ap.add_argument("--modes", default=",".join(ranking.MODES))
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--model", default=PRODUCTION_MODEL)
    ap.add_argument("--client-class", default=PRODUCTION_CLIENT)
    ap.add_argument("--harness", default=str(Path.home() / "Claude" / "claude-code-harness"))
    ap.add_argument("--provider", choices=["anthropic", "groq"], default="anthropic")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args(argv)
    args.modes = [m for m in args.modes.split(",") if m]
    if set(args.modes) - set(ranking.MODES):
        ap.error(f"unknown mode(s): {sorted(set(args.modes) - set(ranking.MODES))}")
    if not args.dry_run and not args.out:
        ap.error("-o/--out is required unless --dry-run")
    return args


def main(argv=None):
    args = parse_args(argv)
    doc = find_document(args.document)
    read = decorated.read(doc.read_text())
    sets, calls = build_calls(read, args.modes, args.votes)
    print(f"{doc}: {len(sets)} set(s) — "
          + ", ".join(f"{r['node']} {r['side']} ({len(r['links'])})" for r in sets))
    print(f"planned model calls: {len(calls)} = {len(sets)} sets x "
          f"{len(args.modes)} modes x {args.votes} votes")
    if args.dry_run or not calls:
        return {"sets": len(sets), "planned_calls": len(calls)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client, judge = make_client(args, sets, calls, str(out / "llm_log.csv"))
    print(f"judge: {judge}")
    judged = judge_all(client, sets, calls, workers=args.concurrency)
    report = {"tool": "measure_ranking",
              "config": {"document": str(doc), "modes": args.modes, "votes": args.votes,
                         "judge": judge, "min_gap_bits": ranking.MIN_GAP_BITS},
              "usage": client.usage_total() if hasattr(client, "usage_total") else {},
              "summary": summarize(sets, judged, args.modes),
              "judged": judged}
    (out / "ranking_results.json").write_text(json.dumps(report, indent=1))
    (out / "ranking_summary.md").write_text(markdown(report, read))
    for m in args.modes:
        r = report["summary"]["modes"][m]
        print(f"{m}: {r['inverted']}/{r['scored_pair_votes']} scored pair-votes inverted "
              f"({r['unusable']} unusable)")
    print(f"wrote {out / 'ranking_results.json'} and {out / 'ranking_summary.md'}")
    return report


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
