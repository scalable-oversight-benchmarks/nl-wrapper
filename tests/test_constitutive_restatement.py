"""Regression (showcase run 2026-10-06): the restatement gate judges a 1.2
constitutive (part, whole) pair under the strict-pair rubric, but the
repair routing looked the pair up in the EDGE narrator map and crashed
with KeyError(('D2', 'D')) half an hour into the run. Constitutive pairs
now have a narrator (the later-written member) and definition wording."""
import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("needs probability-flow 1.2", allow_module_level=True)

from _cg_fixture import build, ids  # noqa: E402

from nl_wrapper import causal_graph as cg  # noqa: E402
from nl_wrapper import chunking, pipeline  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402
from nl_wrapper.schemas import RestatementVerdict  # noqa: E402


def test_constitutive_pairs_have_a_narrator():
    g = build()
    K = ids(g)
    leg = cg.legacy_skeleton(cg.load(g.to_json()))
    narr = chunking.narrators(leg)
    # cause side: the PART is written after the whole it defines
    assert narr[(K["C"], K["B"])] == K["C"] and narr[(K["D"], K["B"])] == K["D"]
    # real edges keep their narrators
    assert narr[(K["A"], K["H"])] == K["A"] and narr[(K["H"], K["E"])] == K["E"]


def test_flagged_constitutive_pair_is_repaired_not_fatal():
    g = build()
    K = ids(g)
    doc = g.to_json()
    base = pipeline.oracle_mock(doc)
    part, whole = K["D"], K["B"]
    flagged_once, repair_fb = [], []

    def stub(kind, schema, system, user):
        if kind == "qc_restatement":
            hit = (f'X: "claim {part} holds"' in user
                   and f'Y: "claim {whole} holds"' in user and not flagged_once)
            if hit:
                flagged_once.append(user)
            return RestatementVerdict(restatement=bool(hit),
                                      note="the part just restates the whole"
                                      if hit else "")
        if kind == "annotate_repair" and "PART of what that whole MEANS" in user:
            repair_fb.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, qc_rounds=1,
                       log=lambda *a, **k: None)
    rg = res["qc"]["pass-1"]["restatement_gate"]
    assert [(f["source"], f["target"]) for f in rg["failures"]] == [(part, whole)]
    assert rg["failures"][0]["kind"] == "strict_paraphrase"
    assert rg["remaining"] == []
    # the PART was re-annotated with definition wording, not edge wording
    assert len(repair_fb) == 1
    assert "the whole it is a part of" in repair_fb[0]
    assert "outcome it acts on" not in repair_fb[0]
    assert not res["qc"]["final"]["issues"]            # a count: 0
