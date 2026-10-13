#!/usr/bin/env python3
"""Judged-versus-gold calibration of one decoration run (probability-flow
1.x documents, factors semantics).

Joins every evidence-gate and edge-gate judgment in the run's call log
(`llm_log.csv`, or the newest `api_log_*.csv` the CLI writes) to the numbers
of the decorated document (`decorated-causal-graph.json`: the quoted claim
text is a claim's name; the numbers come from pf through the adapter,
`decorated.read`) and prints the per-item and summary errors in bits
(log2 judged/gold). Positive = the judge read the text as stronger than
gold. Use it after a run to decide whether the factor bands or the
prompts need re-cutting (the bands are left alone until the numbers say
otherwise — see docs/cpt-schema-mode-spec.md §7f).

    python tools/measure_calibration.py runs/<run>/<graph-stem>

The gate judgments are blind (no gold in the prompt), so an item judged
several times (escalation votes, rechecks after a repair) appears once
per judgment.
"""
import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _norm(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().rstrip(".")


def _parse(o):
    try:
        return json.loads(o)
    except (TypeError, ValueError):
        return None


def _summary(label, bits):
    if not bits:
        return f"{label}: no judgments joined"
    q = st.quantiles(bits, n=4) if len(bits) >= 2 else [bits[0], bits[0], bits[0]]
    return (f"{label}: {len(bits)} judgments; judged-minus-gold median "
            f"{st.median(bits):+.2f} b, mean {st.mean(bits):+.2f} b, IQR "
            f"{q[0]:+.2f}..{q[2]:+.2f}, beyond 2 bands (|err| > 1.7 b): "
            f"{sum(abs(b) > 1.7 for b in bits)}")


#: the decorated document's file name, and the one runs before 2026-10-13 used
DOCUMENT_NAMES = ("decorated-causal-graph.json", "decorated.causal-graph.json")


def _call_log(run_dir):
    """The run's call log: the harness's llm_log.csv, else the newest
    api_log_<timestamp>.csv the nl-wrapper CLI writes."""
    if (run_dir / "llm_log.csv").exists():
        return run_dir / "llm_log.csv"
    logs = sorted(run_dir.glob("api_log_*.csv"))
    if not logs:
        raise FileNotFoundError(f"no llm_log.csv or api_log_*.csv in {run_dir}")
    return logs[-1]


def measure(run_dir):
    from nl_wrapper import decorated
    run_dir = Path(run_dir)
    with open(_call_log(run_dir)) as fh:
        rows = list(csv.DictReader(fh))
    doc = next((run_dir / n for n in DOCUMENT_NAMES if (run_dir / n).exists()), None)
    if doc is None:
        raise FileNotFoundError(f"no decorated document in {run_dir}")
    data = decorated.read(doc.read_text())
    prop2id = {_norm(n["proposition"]): nid for nid, n in data["nodes"].items()}
    ev = {e["claim"]: e for e in data["evidence"].values()}
    edges = {(e["source"], e["target"]): e for e in data["edges"].values()}
    gates = {(g["source"], g["target"]): g for g in data["gates"].values()}

    ev_rows, unjoined = [], 0
    for r in rows:
        if r["kind"] != "qc_evidence":
            continue
        m = re.match(r"[“\"](.+?)[”\"]:\s", r["user"], re.S)
        o = _parse(r["output"])
        if not m or not o or "factor" not in o:
            continue
        nid = prop2id.get(_norm(m.group(1)))
        g = (ev.get(nid) or {}).get("factor") if nid else None
        j = float(o["factor"])
        if not g or j <= 0:
            unjoined += 1
            continue
        ev_rows.append((nid, g, j, math.log2(j / g)))

    edge_rows = []
    for r in rows:
        if r["kind"] != "qc_factors":
            continue
        mx = re.search(r'X \(the cause\): "(.+?)"\nY \(the outcome\): "(.+?)"',
                       r["user"], re.S)
        o = _parse(r["output"])
        if not mx or not o:
            continue
        key = (prop2id.get(_norm(mx.group(1))), prop2id.get(_norm(mx.group(2))))
        gated = "Established gate" in r["user"]
        e = gates.get(key) if gated else edges.get(key)
        if not e or float(o["up"]) <= 0 or float(o["down"]) <= 0:
            unjoined += 1
            continue
        edge_rows.append((key, gated, e["up"], float(o["up"]), e["down"],
                          float(o["down"])))

    print(_summary("EVIDENCE gate (LR+)", [b for *_, b in ev_rows]))
    wrong = sum((g > 1) != (j > 1) for _, g, j, _ in ev_rows)
    print(f"   wrong direction: {wrong}")
    for nid, g, j, b in sorted(ev_rows):
        print(f"   {nid:5s} gold {g:7.2f}x  judged {j:7.2f}x  {b:+.2f} b")
    up = [math.log2(ju / gu) for _, _, gu, ju, _, _ in edge_rows]
    dn = [math.log2(jd / gd) for _, _, _, _, gd, jd in edge_rows]
    print(_summary("EDGE gate UP", up))
    print(_summary("EDGE gate DOWN", dn))
    for (s, t), gated, gu, ju, gd, jd in edge_rows:
        tag = " [gated]" if gated else ""
        print(f"   {s}->{t}{tag}: up {gu:5.2f} -> {ju:5.2f} ({math.log2(ju / gu):+.2f} b)"
              f"   down {gd:5.2f} -> {jd:5.2f} ({math.log2(jd / gd):+.2f} b)")
    if unjoined:
        print(f"   ({unjoined} judgment(s) could not be joined to the document)")
    return ev_rows, edge_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", help="the graph's output directory (holds the "
                                    "call log and decorated-causal-graph.json)")
    args = ap.parse_args()
    measure(args.run_dir)


if __name__ == "__main__":
    main()
