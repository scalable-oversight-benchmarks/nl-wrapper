"""Plan fidelity on a completed run: does each claim still state its stage-1
slot entry's fact, and where a claim left it, what called for the change?

An experiment tool for finished runs, never part of a run. It ran inside the
pipeline as a measure-only check until 2026-11-05. On gen-437 s1score (three
arms, two departures each) five of the six departures it flagged were ones a
plan note or a repair finding on the material itself called for — the
departures stage 1's badly written entries need — so its flag is no defect
signal by itself. Here each departure comes with its context, at no extra
judging cost:

  - WHEN it departed: the claim as annotated is judged too (only for a
    departed claim whose text changed since annotation) — at annotation, or
    in the claim phase's repairs;
  - WHY: the slot's PLAN NOTES (the plan check's findings still open on it,
    handed to the claim writer) and the findings each claim-phase repair of
    it was given (read from the run's call log).

    python tools/plan_fidelity.py RUN_DIR                    # harness client
    python tools/plan_fidelity.py RUN_DIR --graph RUN_DIR/review/final-graph.json
    python tools/plan_fidelity.py RUN_DIR --mock             # offline wiring check

RUN_DIR is a run's output folder. The plan and the claims come from its
decoration checkpoint (`decoration_checkpoint.json`, or `--checkpoint`);
`--graph` takes the claims from a graph document instead (a reviewed graph,
say) and judges them against the same stage-1 plan. The claims as annotated
come from `checkpoints/stage2.annotated.json`, the repair findings from
`llm_log.csv`, when present. Writes `plan_fidelity.json` (or `-o`).

About one call per planned claim, more where the votes split or a departed
claim is judged again as annotated.
"""
import argparse
import csv
import importlib
import json
import re
import sys
from pathlib import Path
from typing import List

from pydantic import BaseModel

from nl_wrapper.client import DEFAULT_MODEL

PRODUCTION_MODEL = DEFAULT_MODEL
PRODUCTION_CLIENT = "claude_code_harness.nl_client:ClaudeCodeClient"
KIND = "qc_plan_fidelity"

PLAN_FIDELITY_SYSTEM = """\
You are comparing one claim from a fictional case file with the PLANNED
MATERIAL it was written from. The plan fixed each claim's FACT — what it
asserts: its actors, institutions, records, amounts, places and the act,
event or condition itself — and left the wording to the writer. You are
also told what holds instead when the planned material fails.

Decide which holds:
  - "same": the claim states the planned fact, in any words — rephrased,
    made plainer, given names the material leaves open, or with detail that
    changes nothing it asserts;
  - "adjusted": the claim states the planned fact with a change a writing
    rule can require — a report, record or finding in the material stated
    as the underlying fact; a conclusion stated as the plain fact; an exact
    figure widened to a bound, or one named thing widened to its kind;
  - "departed": the claim asserts a DIFFERENT fact — a different actor,
    institution, record, amount, place or event; a condition the material
    does not state in place of one it does; or part of the material dropped
    or added so that the claim is about something else.

Judge what the claim asserts, never its style. When torn between "same" and
"adjusted", say "adjusted"; say "departed" only when a reader setting the
two side by side would say the claim is about something else.

Fill every field: reasoning (brief); verdict ("same", "adjusted" or
"departed"); changed (for "adjusted" or "departed", each thing that
differs in a few words, as "what: the material's -> the claim's" — e.g.
"the institution: the tally clerks' society -> the Marrowgate weighers";
empty for "same"); note (one line)."""


class PlanFidelityVerdict(BaseModel):
    """Whether a claim states its stage-1 slot entry's fact: "same",
    "adjusted" (a change a writing rule can require) or "departed" (a
    different fact)."""
    reasoning: str = ""
    verdict: str = "same"
    changed: List[str] = []         # what differs, each "what: entry -> claim"
    note: str = ""


def check(client, node_id, entry, claim, if_false=""):
    """Blind-judge whether claim `node_id` states its planned `entry`'s
    fact. A "departed" verdict is decided by the pipeline's `majority` (two
    of two, or two of three). Returns None when the claim keeps its fact,
    else {"node", "entry", "claim", "changed", "note", "confirmed", "tally"}."""
    from nl_wrapper.describe import quote
    from nl_wrapper.qc import majority, tally_note
    user = "\n".join([f"THE PLANNED MATERIAL for {node_id}: {quote(entry)}"]
                     + ([f"(if it fails: {quote(if_false)})"] if if_false else [])
                     + ["", f"THE CLAIM: {quote(claim)}"])

    def departed(v):
        return ({("departed",)}
                if str(v.verdict or "").strip().lower() == "departed" else set())
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind=KIND, schema=PlanFidelityVerdict,
                                     system=PLAN_FIDELITY_SYSTEM, user=user),
        departed)
    v = vs[0]
    if not departed(v):
        return None
    return {"node": node_id, "entry": entry, "claim": claim,
            "changed": [str(c) for c in v.changed or []],
            "note": v.note or "the claim asserts a different fact from its planned material",
            "confirmed": bool(confirmed), "tally": tally_note(vs, departed)}


# ── reading a finished run ───────────────────────────────────────────────────

def load_topic(ck):
    from nl_wrapper.schemas import Topic
    return Topic(**dict(ck["topic"]))


def claims_of_graph(path):
    """{claim id: text} of a graph document (its variables' names)."""
    doc = json.loads(Path(path).read_text())
    return {v["id"]: v["name"] for v in doc.get("variables") or [] if v.get("name")}


_FLAGGED = re.compile(r"the proposition for (\S+) currently reads:.*?\n(A quality check "
                      r"flagged[^\n]*\n(?:[ \t]*-[^\n]*\n?)+)", re.S)


def repair_findings(log_path):
    """{claim id: [{"round", "call", "findings"}]}: what each claim-phase
    repair of a claim was told was wrong (its prompt's flagged block)."""
    out = {}
    if not Path(log_path).exists():
        return out
    csv.field_size_limit(sys.maxsize)
    with open(log_path, newline="") as fh:
        for r in csv.DictReader(fh):
            ctx = r.get("context") or ""
            if not ctx.startswith("claims:repair"):
                continue
            for m in _FLAGGED.finditer(r.get("user") or ""):
                lines = [x.strip()[2:].strip() for x in m.group(2).splitlines()[1:]
                         if x.strip().startswith("- ")]
                out.setdefault(m.group(1).rstrip(":"), []).append(
                    {"round": ctx.rsplit("-", 1)[-1], "call": r.get("kind"),
                     "findings": [x[:400] for x in lines]})
    return out


def run(args):
    from nl_wrapper.stage1 import slots
    from nl_wrapper.util import pmap
    rd = Path(args.run_dir)
    ck_path = Path(args.checkpoint) if args.checkpoint else rd / "decoration_checkpoint.json"
    if not ck_path.exists():
        sys.exit(f"{ck_path}: no decoration checkpoint. Give a run folder that holds stage 2 "
                 f"(a review-only folder has none), or --checkpoint <the run's checkpoint>.")
    ck = json.loads(ck_path.read_text())
    topic = load_topic(ck)
    planned, alt = slots.entries_of(topic), slots.if_false_of(topic)
    claims = claims_of_graph(args.graph) if args.graph else dict(ck.get("claims") or {})
    ann_path = rd / "checkpoints" / "stage2.annotated.json"
    annotated = (json.loads(ann_path.read_text()).get("claims") or {}) if ann_path.exists() else {}
    notes = getattr(topic, "slot_notes", None) or {}
    repairs = repair_findings(rd / "llm_log.csv")
    ids = sorted((n for n in planned if planned[n] and n in claims),
                 key=lambda n: (len(n), n))
    client = make_client(args, str(Path(args.out).with_suffix(".csv")) if args.out
                         else str(rd / "plan_fidelity_llm_log.csv"))

    def job(n):
        return lambda: check(client, n, planned[n], claims[n], alt.get(n, ""))
    res = pmap({n: job(n) for n in ids}, args.concurrency)
    departed = {n: f for n, f in res.items() if f}
    # when: a departed claim whose text changed since annotation is judged
    # again as annotated
    again = {n: (lambda n=n: check(client, n, planned[n], annotated[n], alt.get(n, "")))
             for n in departed if n in annotated and annotated[n] != claims[n]}
    as_annotated = pmap(again, args.concurrency) if again else {}
    rows = []
    for n in ids:
        f = res.get(n)
        row = {"node": n, "verdict": "departed" if f else "kept",
               "entry": planned[n], "claim": claims[n]}
        if f:
            if n not in annotated:
                when = "unknown (no annotation snapshot)"
            elif annotated[n] == claims[n]:
                when = "annotation"
            else:
                when = "repair" if as_annotated.get(n) is None else "annotation"
            row.update(confirmed=f["confirmed"], tally=f["tally"], changed=f["changed"],
                       note=f["note"], when=when, annotated=annotated.get(n),
                       plan_notes=list(notes.get(n) or []), repairs=repairs.get(n, []))
            row["warrant"] = ("plan notes" if row["plan_notes"] and when == "annotation"
                              else "repair findings" if row["repairs"] and when == "repair"
                              else "none found")
        rows.append(row)
    out = {"run": str(rd), "checkpoint": str(ck_path), "claims_from": args.graph or str(ck_path),
           "judged": len(ids), "departed": sum(r["verdict"] == "departed" for r in rows),
           "rows": rows}
    dest = Path(args.out) if args.out else rd / "plan_fidelity.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"{out['departed']} of {len(ids)} planned claim(s) departed — {dest}")
    for r in rows:
        if r["verdict"] != "departed":
            continue
        print(f"\n{r['node']}  ({'confirmed' if r['confirmed'] else 'NOT confirmed'}; "
              f"at {r['when']}; warrant: {r['warrant']})")
        print(f"  plan : {r['entry']}")
        print(f"  claim: {r['claim']}")
        for c in r["changed"]:
            print(f"  changed: {c}")
        for x in r["plan_notes"]:
            print(f"  plan note: {x[:220]}")
        for rep in r["repairs"]:
            for x in rep["findings"]:
                print(f"  repair {rep['round']}: {x[:220]}")
    return out


def make_client(args, log_path):
    if args.mock:
        from nl_wrapper.client import LLMClient

        def stub(kind, schema, system, user):
            return PlanFidelityVerdict()
        return LLMClient(mock=stub, log_path=log_path)
    if args.env_file:
        from nl_wrapper import pipeline
        pipeline.load_env_file(args.env_file)
    if args.client_class and args.client_class != "api":
        if args.client_class.startswith("claude_code_harness") and args.harness:
            sys.path.insert(0, args.harness)
        mod, _, cls = args.client_class.partition(":")
        return getattr(importlib.import_module(mod), cls)(model=args.model,
                                                          log_path=log_path)
    from nl_wrapper.client import LLMClient
    return LLMClient(model=args.model, effort=args.effort, log_path=log_path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", help="a completed run's output folder")
    ap.add_argument("--checkpoint", default=None,
                    help="the decoration checkpoint holding the plan (default "
                         "RUN_DIR/decoration_checkpoint.json)")
    ap.add_argument("--graph", default=None,
                    help="take the claims from this graph document instead")
    ap.add_argument("-o", "--out", default=None,
                    help="the result file (default RUN_DIR/plan_fidelity.json)")
    ap.add_argument("--mock", action="store_true", help="offline: every claim kept")
    ap.add_argument("--model", default=PRODUCTION_MODEL)
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--client-class", default=PRODUCTION_CLIENT,
                    help="module:Class of an LLMClient-compatible client, built as "
                         "Class(model=--model, log_path=...); 'api' uses nl_wrapper's "
                         "own API client")
    ap.add_argument("--harness", default=str(Path.home() / "Claude" / "claude-code-harness"),
                    help="the claude-code-harness checkout (for the default client)")
    ap.add_argument("--env-file", default=None, help="load API keys from this file")
    ap.add_argument("--concurrency", type=int, default=8, help="calls in flight")
    return ap.parse_args(argv)


def main(argv=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
