"""Run the stage-1 plan check on the planner prompt's own WORKED EXAMPLE.

The example in `topic_select.BRANCH_SYSTEM` (the Corran four) is written to
pass THE TEST at every slot. This tool reads its hypothesis, territories,
entries and if_false lines straight out of the prompt, lays them on the
example's graph (`EXAMPLE_GRAPH`, the shape its slot lines describe) and
judges the plan with the real plan check — one isolation call per slot plus
the entry audit (`topic_select.check_plan`), and the shape audit
(`topic_select.audit_plan`, scope "shape") — `--runs` times. A clean
example raises nothing; any confirmed finding makes the exit status 1. Re-run
it whenever the example or the plan-check prompts change.

    python tools/check_plan_example.py                  # harness client, 3 runs
    python tools/check_plan_example.py --runs 1 -o out/ # keep each run's call log
    python tools/check_plan_example.py --mock           # offline wiring check

About 12 calls per run (8 slots, two judgments per audit, confirmations on flags).
"""
import argparse
import importlib
import json
import re
import sys
from pathlib import Path

#: the example's graph — the shape its slot lines describe: m and k act on
#: the hypothesis directly, r reaches it through k; x is its consequence,
#: with c a co-cause on no path; z follows x, and g gates the link x -> z
EXAMPLE_GRAPH = {
    "nodes": [{"id": n, "hypothesis": n == "H"}
              for n in ("H", "m", "r", "k", "x", "c", "z", "g")],
    "edges": [{"source": "m", "target": "H", "lr": 2.0},
              {"source": "r", "target": "k", "lr": 2.0},
              {"source": "k", "target": "H", "lr": 2.0},
              {"source": "H", "target": "x", "lr": 2.0},
              {"source": "c", "target": "x", "lr": 2.0},
              {"source": "x", "target": "z", "lr": 2.0, "gate_id": "g"}]}

PRODUCTION_MODEL = "claude-opus-5"
PRODUCTION_CLIENT = "claude_code_harness.nl_client:ClaudeCodeClient"


def parse_example(system):
    """(hypothesis, {slot: (entry, if_false)}, {strand label: territory}) read
    out of the planner prompt's WORKED EXAMPLE."""
    text = " ".join(system.split())
    start = text.index("A WORKED EXAMPLE")
    text = text[start:text.index("Every slot passes THE TEST", start)]
    hypothesis = re.search(r'Hypothesis: "([^"]+)"', text).group(1)
    entries = {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(
        r'\b([a-z]) \([^)]*\): "([^"]+)" If it fails: "([^"]+)"', text)}
    territories = {m.group(1): m.group(2).strip() for m in re.finditer(
        r'\[([\w>-]+(?:/gate)?)\] (?:CAUSE strand|EFFECT strand|GATE STRAND) — '
        r'(.+?) (?=[a-z] \()', text)}
    return hypothesis, entries, territories


def example_plan(system=None):
    """(graph, sketch, hypothesis, BranchPlan) for the prompt's example.
    Raises ValueError when the prompt's slots and EXAMPLE_GRAPH disagree."""
    from nl_wrapper import slots, topic_select
    from nl_wrapper.schemas import BranchHint, BranchPlan, GateHint, SlotEntry
    hypothesis, entries, territories = parse_example(
        system or topic_select.BRANCH_SYSTEM)
    sk = slots.sketch(EXAMPLE_GRAPH)
    want = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}
    if set(entries) != want:
        raise ValueError(f"the prompt's example has slots {sorted(entries)}, "
                         f"its graph {sorted(want)}")

    def slot_entries(ids):
        return [SlotEntry(node_id=n, entry=entries[n][0], if_false=entries[n][1])
                for n in ids]
    plan = BranchPlan(
        branch_hints=[BranchHint(branch_id=s["label"],
                                 domain=territories.get(s["label"], s["label"]),
                                 slots=slot_entries(s["slots"]))
                      for s in sk["strands"]],
        gate_strands=[GateHint(edge=g["edge"],
                               gate_domain=territories.get(g["label"], g["label"]),
                               slots=slot_entries(g["slots"]))
                      for g in sk["gates"]])
    err = topic_select._plan_error(plan, sk)
    if err:
        raise ValueError(err)
    return EXAMPLE_GRAPH, sk, hypothesis, plan


def make_client(args, log_path):
    if args.mock:
        from nl_wrapper import pipeline
        from nl_wrapper.client import LLMClient
        return LLMClient(mock=pipeline.oracle_mock(EXAMPLE_GRAPH), log_path=log_path)
    if args.env_file:
        from nl_wrapper import pipeline
        pipeline._load_env_file(args.env_file)
    if args.client_class and args.client_class != "api":
        if args.client_class.startswith("claude_code_harness") and args.harness:
            sys.path.insert(0, args.harness)
        mod, _, cls = args.client_class.partition(":")
        return getattr(importlib.import_module(mod), cls)(model=args.model,
                                                          log_path=log_path)
    from nl_wrapper.client import LLMClient
    return LLMClient(provider=args.provider, model=args.model, effort=args.effort,
                     log_path=log_path)


def run(args):
    """Judge the example `args.runs` times. Returns the number of runs with
    a confirmed finding."""
    from nl_wrapper import slots, topic_select
    graph, sk, hypothesis, plan = example_plan()
    print("\n".join(slots.sketch_lines(sk)), "\n")
    print("\n".join(topic_select.plan_lines(plan, sk)), "\n")
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    dirty = 0
    for i in range(1, args.runs + 1):
        client = make_client(args, str(out / f"run-{i}.csv") if out else None)
        found = topic_select.check_plan(client, graph, sk, hypothesis, plan, {},
                                        workers=args.concurrency)
        # the shape phase's audit too: a slot check never judges a strand's shape
        argued, one_obj, _x, shape_unconf = topic_select.audit_plan(
            client, sk, hypothesis, plan, "shape")
        found = {**found, "argumentative": found["argumentative"] + argued,
                 "one_object": one_obj,
                 "unconfirmed": found["unconfirmed"] + shape_unconf}
        n = topic_select._count(found)
        dirty += bool(n)
        print(f"run {i}: {n} finding(s) — {len(found['pairs'])} linked pair(s), "
              f"{len(found['argumentative'])} argumentative, "
              f"{len(found['one_object'])} one-object, "
              f"{len(found['cross_refs'])} cross-reference(s); "
              f"{found['unconfirmed']} flag(s) not confirmed; "
              f"{found['judged_slots']} slot(s) judged")
        for (a, b), f in sorted(found["pairs"].items()):
            print(f"  {a} / {b} (judged in {f['node']}): {f.get('inference', '')} "
                  f"— carried by {f.get('carrier', '')!r} in {f.get('carrier_in')}")
        for x in found["argumentative"] + found["one_object"] + found["cross_refs"]:
            print(f"  audit: {json.dumps(x.model_dump())}")
    print(f"\n{args.runs - dirty} of {args.runs} run(s) clean")
    return dirty


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=int, default=3,
                    help="independent checks of the example (default 3)")
    ap.add_argument("-o", "--out", default=None,
                    help="directory for each run's call log (run-N.csv)")
    ap.add_argument("--mock", action="store_true",
                    help="offline: nl_wrapper's oracle mock answers every call")
    ap.add_argument("--provider", choices=["anthropic", "groq"], default="anthropic")
    ap.add_argument("--model", default=PRODUCTION_MODEL,
                    help=f"model id (default {PRODUCTION_MODEL})")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--client-class", default=PRODUCTION_CLIENT,
                    help="module:Class of an LLMClient-compatible client, built "
                         "as Class(model=--model, log_path=...); default the "
                         f"harness client ({PRODUCTION_CLIENT}, its checkout "
                         "from --harness); 'api' uses nl_wrapper's own API "
                         "client (--provider)")
    ap.add_argument("--harness", default=str(Path.home() / "Claude" / "claude-code-harness"),
                    help="the claude-code-harness checkout (for the default client)")
    ap.add_argument("--env-file", default=None, help="load API keys from this file")
    ap.add_argument("--concurrency", type=int, default=8, help="calls in flight")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be >= 1")
    return args


def main(argv=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    return 1 if run(parse_args(argv)) else 0


if __name__ == "__main__":
    sys.exit(main())
