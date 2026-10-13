"""Step 3 of the causal-graph mode: the hypothesis blurb, checkpoint/resume
of the 1.x text families, healing routes for evidence and gate-text
residuals, and the pf render. Skips itself without pf."""
import json

import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("probability-flow 1.x (causal-graph) not on the path", allow_module_level=True)

from _cg_fixture import build, ids  # noqa: E402

from nl_wrapper import causal_graph, pipeline  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402
from nl_wrapper.schemas import EvidenceFactorEstimate, FactorEstimate  # noqa: E402

NOLOG = {"log": lambda *_: None}


class Counting:
    """Wraps an oracle stub, counting calls per kind and optionally
    overriding some."""

    def __init__(self, base, override=None):
        self.base, self.override = base, override or (lambda *a, **k: None)
        self.kinds = {}

    def __call__(self, kind, schema, system, user):
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        out = self.override(kind, schema, system, user, self)
        return out if out is not None else self.base(kind=kind, schema=schema,
                                                     system=system, user=user)


def test_hypothesis_gets_a_generated_starting_credence_blurb():
    g = build()
    i = ids(g)
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, qc=True,
                       **NOLOG)
    hyp = next(n for n in res["gold"]["nodes"] if n.get("hypothesis"))
    # the blurb lands H's starting credence from pf's reveal module (the
    # oracle quotes it)
    near = f"near {round(100 * causal_graph.starting_credence(g, g[i['H']]))}%"
    assert hyp["credence_reason"] and near in hyp["credence_reason"]
    assert hyp["fuzzy"].startswith("“") and "The question in dispute" in hyp["fuzzy"]
    assert hyp["credence_template"].startswith("The question in dispute")
    # under the factors semantics the blurb gates retire (a sourceless band
    # stance); the observation gate covers every claim's fact on file
    cov = res["qc"]["final"]["coverage"]
    assert cov["observation_gate"]["items"] == len(i) - 1   # H has no evidence
    assert res["qc"]["final"]["issues"] == 0
    # the written document carries it as the hypothesis's description
    g2 = pf.CausalGraph.from_json(res["document"])
    assert near in g2[i["H"]].description


def test_checkpoint_resume_preserves_the_new_text_families(tmp_path):
    g = build()
    doc = g.to_json()
    ck = tmp_path / "ck.json"
    first = Counting(pipeline.oracle_mock(doc))
    res1 = pipeline.run(LLMClient(mock=first), doc, qc=False,
                        checkpoint_path=str(ck), **NOLOG)
    data = json.loads(ck.read_text())
    assert data["evidence_texts"] and data["gate_texts"] and data["constituent_texts"]
    second = Counting(pipeline.oracle_mock(doc))
    res2 = pipeline.run(LLMClient(mock=second), doc, qc=False,
                        checkpoint_path=str(ck), resume=True, **NOLOG)
    for kind in ("evidence", "gate_texts", "constituent_texts", "prior_blurbs",
                 "edge_reasons", "annotate_edges"):
        assert second.kinds.get(kind, 0) == 0, (kind, second.kinds)
    # the resumed run's document carries the same text: every name,
    # description and decoration of every variable and edge
    d1, d2 = json.loads(res1["document"]), json.loads(res2["document"])
    assert d2["variables"] == d1["variables"] and d2["edges"] == d1["edges"]
    assert res2["gold"]["evidence"] == res1["gold"]["evidence"]
    assert res2["gold"]["gates"] == res1["gold"]["gates"]
    assert res2["glossary"] == res1["glossary"]


def test_healing_routes_evidence_and_gate_text_residuals():
    g = build()
    i = ids(g)
    doc = g.to_json()
    bad_ev = {"n": 0}
    bad_gt = {"n": 0}

    def override(kind, schema, system, user, me):
        # the evidence judge misreads node A's observation for its first
        # three judgments (main gate, its recheck, verify:1 — 3 votes each),
        # then reads it right: the residual must reach a healing round
        if kind == "qc_evidence" and f"{i['A']} report" in user:
            bad_ev["n"] += 1
            if bad_ev["n"] <= 9:
                return EvidenceFactorEstimate(factor=0.1)   # reads the report backwards
        # the gate-text judge misreads the hard gate's pair (a magnitude
        # miss against "unchanged": one judgment + one confirmation each)
        # for the main gate, its recheck and verify:1 — six calls — then
        # reads it right
        if kind == "qc_factors" and "Established gate" in user:
            bad_gt["n"] += 1
            if bad_gt["n"] <= 6:
                return FactorEstimate(up=0.2, down=5.0)
        return None

    stub = Counting(pipeline.oracle_mock(doc), override)
    res = pipeline.run(LLMClient(mock=stub), doc, qc=True, qc_rounds=3, **NOLOG)
    qc = res["qc"]
    assert qc["pass-1"]["evidence_gate"]["remaining"], "main pass should leave a residual"
    assert qc["pass-1"]["gate_text_gate"]["remaining"]
    heal = qc["pass-2"]["healing"]
    assert heal["evidence_regen_chunks"] and heal["gate_text_regen_chunks"], heal
    assert qc["final"]["evidence_gate"]["remaining"] == []
    assert qc["final"]["gate_text_gate"]["remaining"] == []
    assert qc["final"]["issues"] == 0
    assert stub.kinds["evidence"] >= 2 and stub.kinds["gate_texts"] >= 2


def test_render_png(tmp_path):
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, qc=False,
                       **NOLOG)
    out = causal_graph.render_png(res["document"], tmp_path / "cg.png")
    assert (tmp_path / "cg.png").stat().st_size > 1000, out
    # the document itself is untouched by rendering (labels only on a copy)
    g2 = pf.CausalGraph.from_json(res["document"])
    assert g2[ids(g)["H"]].name == res["glossary"][ids(g)["H"]]
