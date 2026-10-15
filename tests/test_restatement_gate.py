"""The split-out restatement gate: propositions-only judging, run BEFORE
relations are generated. Offline."""
import json
from pathlib import Path

from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import RestatementVerdict

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


def test_run_restatement_gate_enumeration_and_only():
    """Judges EVERY edge from the propositions alone — causal edges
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
    assert len(ks) == n_all == len(seen) and fails == []
    # every edge is causal: the restatement rubric throughout
    assert not any("CONSTITUTIVE link" in s for s, _ in seen)
    e0 = GRAPH["edges"][0]
    key = (e0["source"], e0["target"])
    seen.clear()
    ks, _ = qc.run_restatement_gate(LLMClient(mock=stub), GRAPH, glossary,
                                    workers=4, only={key})
    assert ks == [key] and len(seen) == 1


def test_pipeline_judges_restatement_on_the_main_client_and_repairs():
    """The restatement check runs on the one client like every check; a
    flagged edge re-annotates its claim before relations are generated."""
    base = pipeline.oracle_mock(GRAPH)
    e0 = GRAPH["edges"][0]
    bad_src = f"claim {e0['source']} holds"
    calls = []

    def stub(kind, schema, system, user):
        if kind == "qc_restatement":
            calls.append(user)
            # flag the edge on its first two judgments (confirmed); the
            # mock's re-annotation reproduces the text, so pass after that
            first = f'X: "{bad_src}"' in user and len(
                [u for u in calls if f'X: "{bad_src}"' in u]) <= 2
            return RestatementVerdict(restatement=first,
                                      note="same state of affairs" if first else "")
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), GRAPH, log=lambda *a, **k: None)
    qc_rep = res["qc"]
    rg = qc_rep["pass-1"]["restatement_gate"]
    assert rg["checked"] == len(GRAPH["edges"])
    assert [f["source"] for f in rg["failures"]] == [e0["source"]]
    assert rg["failures"][0]["kind"] == "restatement"
    assert "restatement_judge" not in qc_rep["usage"]
