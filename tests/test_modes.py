"""The fuzzy / non-fuzzy pipeline split. Offline."""
import json
from pathlib import Path

from nl_wrapper import pipeline
from nl_wrapper.client import LLMClient

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


def _run(fuzzy, **kw):
    kinds = []
    base = pipeline.oracle_mock(GRAPH)

    def counting(kind, schema, system, user):
        kinds.append(kind)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=counting), GRAPH, annotate_mode="waves", fuzzy=fuzzy,
                       log=lambda *a, **k: None, **kw)
    return res, kinds


def test_nonfuzzy_is_the_proposition_core_only():
    res, kinds = _run(fuzzy=False, qc_rounds=2)
    qc_rep = res["qc"]
    assert qc_rep["mode"] == "nonfuzzy"
    # no prior/LR text generation and none of the QC related to those two
    for kind in ("edge_reasons", "prior_blurbs", "qc_lr", "qc_prior",
                 "qc_blurb"):
        assert kind not in kinds, kind
    for key in ("edge_gate", "prior_gate", "blurb_gate"):
        assert key not in qc_rep["pass-1"], key
    assert "unreasoned_edges" not in qc_rep["final"]
    # the proposition core still runs in full
    assert "qc_coparents" in kinds and "qc_restatement" in kinds
    assert ("coparent_gate" in qc_rep["pass-1"]
            and "restatement_gate" in qc_rep["pass-1"])
    assert ("negation" in qc_rep["pass-1"]
            and "verification" in qc_rep["pass-1"])
    # gold: template-only fuzzy; no reason/blurb fields anywhere
    assert not any("lr_reason" in e for e in res["gold"]["edges"])
    assert not any("prior_reason" in n for n in res["gold"]["nodes"])
    for e in res["gold"]["edges"]:
        if "lr_template" in e:
            assert e["fuzzy"] == e["lr_template"]
    for n in res["gold"]["nodes"]:
        if "prior_template" in n:
            assert n["fuzzy"] == n["prior_template"]


def test_fuzzy_is_the_default_and_unchanged():
    res, kinds = _run(fuzzy=True)
    assert res["qc"]["mode"] == "fuzzy"
    assert "edge_reasons" in kinds and "prior_blurbs" in kinds
    assert ("edge_gate" in res["qc"]["pass-1"]
            and "prior_gate" in res["qc"]["pass-1"])
    assert any("lr_reason" in e for e in res["gold"]["edges"])
    # run() defaults to fuzzy
    client = LLMClient(mock=pipeline.oracle_mock(GRAPH))
    res2 = pipeline.run(client, GRAPH, annotate_mode="waves", log=lambda *a, **k: None)
    assert res2["qc"]["mode"] == "fuzzy"


def test_nonfuzzy_ignores_composition_flag_validation():
    """The both-off flag combos are fuzzy-only concerns; nonfuzzy accepts
    them (they have nothing to compose)."""
    client = LLMClient(mock=pipeline.oracle_mock(GRAPH))
    res = pipeline.run(client, GRAPH, annotate_mode="waves", fuzzy=False,
                       lr_template=False, lr_reason=False,
                       prior_template=False, prior_reason=False,
                       log=lambda *a, **k: None)
    assert res["qc"]["mode"] == "nonfuzzy"
