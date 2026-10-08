"""The split-out restatement gate: propositions-only judging on a separate
(stronger) judge client, run BEFORE reasons are generated. Offline."""
import json
from pathlib import Path

from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import RestatementVerdict

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


def test_run_restatement_gate_enumeration_and_only():
    """Judges EVERY edge from the propositions alone — defeasible edges
    for restatement, strict edges for same-level paraphrase; `only=`
    restricts the keys."""
    glossary = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}
    seen = []

    def stub(kind, schema, system, user):
        assert kind == "qc_restatement"
        assert "Assessment on file" not in user      # propositions only
        seen.append((system, user))
        return RestatementVerdict(restatement=False)

    ks, fails = qc.run_restatement_gate(LLMClient(mock=stub), GRAPH,
                                        glossary, workers=4)
    n_all = len(GRAPH["edges"])
    n_strict = sum(1 for e in GRAPH["edges"] if qc._is_legacy_strict(e))
    assert len(ks) == n_all == len(seen) and fails == []
    # 0.x strict edges get the constitutive-pair rubric; the rest the restatement one
    n_strict_sys = sum(1 for s, _ in seen if "CONSTITUTIVE link" in s)
    assert n_strict_sys == n_strict > 0
    e0 = next(e for e in GRAPH["edges"] if not qc._is_legacy_strict(e))
    key = (e0["source"], e0["target"])
    seen.clear()
    ks, _ = qc.run_restatement_gate(LLMClient(mock=stub), GRAPH, glossary,
                                    workers=4, only={key})
    assert ks == [key] and len(seen) == 1


def test_pipeline_routes_restatement_to_separate_judge_and_repairs():
    """With a judge_client supplied, qc_restatement calls go to the judge
    (never the main client); a flagged edge re-annotates the source chunk
    before reasons are generated, and the report records the gate."""
    base = pipeline.oracle_mock(GRAPH)
    e0 = next(e for e in GRAPH["edges"] if not qc._is_legacy_strict(e))
    bad_src = f"claim {e0['source']} holds"
    main_kinds, judge_calls = [], []

    def main_stub(kind, schema, system, user):
        main_kinds.append(kind)
        return base(kind=kind, schema=schema, system=system, user=user)

    def judge_stub(kind, schema, system, user):
        assert kind == "qc_restatement"
        judge_calls.append(user)
        # flag the edge while its source still carries the ORIGINAL mock
        # proposition; pass after the repair rewrites it (the oracle mock's
        # re-annotation reproduces the same text, so flag only once)
        first_time = f'X: "{bad_src}"' in user and len(
            [u for u in judge_calls if f'X: "{bad_src}"' in u]) == 1
        return RestatementVerdict(restatement=first_time,
                                  note="same state of affairs" if first_time
                                  else "")

    judge = LLMClient(mock=judge_stub)
    res = pipeline.run(LLMClient(mock=main_stub), GRAPH,
                       judge_client=judge, log=lambda *a, **k: None)
    qc_rep = res["qc"]
    rg = qc_rep["pass-1"]["restatement_gate"]
    n_all = len(GRAPH["edges"])
    assert rg["checked"] == n_all
    assert [f["source"] for f in rg["failures"]] == [e0["source"]]
    assert rg["failures"][0]["kind"] == "restatement"
    # the recheck covered the retried edge; judge saw gate + recheck calls
    assert len(judge_calls) == n_all + 1
    # the main client NEVER judged restatement
    assert "qc_restatement" not in main_kinds
    # judge spend recorded separately
    assert qc_rep["usage"]["restatement_judge"]["calls"] == n_all + 1


def test_no_judge_client_falls_back_to_main():
    """Without judge_client, the main client judges restatement (the mock
    oracle's stub answers it) and no separate-judge usage is recorded."""
    client = LLMClient(mock=pipeline.oracle_mock(GRAPH))
    res = pipeline.run(client, GRAPH,
                       log=lambda *a, **k: None)
    qc_rep = res["qc"]
    assert qc_rep["pass-1"]["restatement_gate"]["failures"] == []
    assert "restatement_judge" not in qc_rep["usage"]


def test_strict_pair_paraphrase_flagged_and_repaired():
    """A strict premise that rewords its conclusion is flagged with
    kind="rewording", the source chunk is re-annotated with the
    step-not-paraphrase feedback, and the recheck covers the retried key."""
    base = pipeline.oracle_mock(GRAPH)
    es = next(e for e in GRAPH["edges"] if qc._is_legacy_strict(e))
    bad_src = f"claim {es['source']} holds"
    flagged_once, repair_fb = [], []

    def stub(kind, schema, system, user):
        if kind == "qc_restatement" and "CONSTITUTIVE link" in system:
            first = (f'X: "{bad_src}"' in user and not flagged_once)
            if first:
                flagged_once.append(user)
            return RestatementVerdict(restatement=bool(first),
                                      note="one fact, two wordings"
                                      if first else "")
        if kind == "qc_restatement":
            return RestatementVerdict(restatement=False)
        if kind == "annotate_repair" and "MORE CONCRETE" in user:
            repair_fb.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       log=lambda *a, **k: None)
    rg = res["qc"]["pass-1"]["restatement_gate"]
    assert [f["kind"] for f in rg["failures"]] == ["rewording"]
    assert rg["failures"][0]["source"] == es["source"]
    assert rg["remaining"] == []
    assert len(repair_fb) == 1 and "REWORDS" in repair_fb[0]
    assert res["qc"]["final"]["restatement_gate"]["remaining"] == []
