"""End-of-run checks (cleanup E27): facts every finished run must hold,
each a line in summary.json's `checks`. A failed one is a bug of the
pipeline, not of the case: the run still finishes, logs a warning and says
which items broke it.

- `unjudged_final_empty`: after stage 2's final judgment every item of
  every judged check was last judged on its final text
  (`qc_report.final.coverage`).
- `confirmed_flags_once`: every finding the outsider issues file must show
  (a confirmed one, a measure-only one) is in it once: per judged check,
  as many issues as findings.
- `issue_items_exist`: every item an issue names is in the shipped graph.
"""
from collections import Counter

from .catalogue import JUDGED_CHECKS, kind_of


def unjudged_final(qc_final):
    """{check: items not judged on their final text}: empty after a sound
    final judgment."""
    late = {rk: v["unjudged_final"] for rk, v in (qc_final.get("coverage") or {}).items()
            if v.get("unjudged_final")}
    return {"ok": not late, **({"left": late} if late else {})}


def confirmed_flags_once(qc_final, issues):
    """Per judged check: its findings the issues file must show, against the
    findings that came of it (`issues.pipeline_findings`: the outsider file
    itself no longer names the check, D-177)."""
    want = Counter()
    for rk in JUDGED_CHECKS:
        v = qc_final.get(rk) or {}
        for f in [*(v.get("remaining") or []), *(v.get("advisory") or [])]:
            if (f.get("confirmed") or f.get("measure_only")) and kind_of(rk, f) is not None:
                want[rk] += 1
    got = Counter(i["origin"]["check"] for i in issues.get("issues") or []
                  if (i.get("origin") or {}).get("check") in JUDGED_CHECKS)
    off = {rk: {"findings": want[rk], "issues": got[rk]}
           for rk in sorted(set(want) | set(got)) if want[rk] != got[rk]}
    return {"ok": not off, **({"mismatch": off} if off else {})}


def issue_items_exist(document, issues):
    """Every item an issue names is in the shipped graph (read as the issues
    file reads it, `viewer.prepare`)."""
    from .viewer import prepare
    d = prepare(document)
    have = {"claim": set(d["nodes"]), "gate": set(d["gates"]), "part": set(d["conj"]),
            "report": set(d["evidence"]),
            "link": {f"{e['source']}->{e['target']}" for e in d["edges"].values()}}
    gone = [f"{i['id']}: {x['type']} {x['id']}" for i in issues.get("issues") or []
            for x in i.get("items") or [] if x["id"] not in have.get(x["type"], set())]
    return {"ok": not gone, **({"missing": gone} if gone else {})}


def stage2_checks(document, qc_report, issues):
    """The three checks of a finished stage 2."""
    from .issues import pipeline_findings
    final = (qc_report or {}).get("final") or {}
    return {"unjudged_final_empty": unjudged_final(final),
            "confirmed_flags_once": confirmed_flags_once(
                final, pipeline_findings(document, qc_report)),
            "issue_items_exist": issue_items_exist(document, issues)}


def failed(checks):
    """The names of the checks that did not hold."""
    return [k for k, v in checks.items() if not v["ok"]]
