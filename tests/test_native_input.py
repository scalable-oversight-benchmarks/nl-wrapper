"""Native-schema ingestion: the decoration pipeline accepts a
probability-flow Argument.to_dict() payload directly, works on the legacy
conversion internally, and emits the superset gold (native graph + grafted
decoration fields). Offline."""
from nl_wrapper import pf_core, pipeline
from nl_wrapper.client import LLMClient

LEGACY = {"nodes": [
             {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
              "desc": "", "x": 0, "y": 0},
             {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
              "label": "node-1", "desc": "", "x": 0, "y": 0},
             {"id": "node-2", "ntype": "ordinary", "prior": 0.3,
              "label": "node-2", "desc": "", "x": 0, "y": 0}],
          "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                     "etype": "defeas", "lr": 3.0, "label": ""},
                    {"id": "e2", "source": "node-2", "target": "node-1",
                     "etype": "defeas", "lr": 2.0, "label": ""}]}


def _native():
    return pf_core._to_native(LEGACY["nodes"], LEGACY["edges"])


def test_is_native_detection():
    assert pf_core.is_native(_native())
    assert not pf_core.is_native(LEGACY)
    assert not pf_core.is_native({"nodes": []})


def test_native_input_runs_and_emits_superset_gold():
    native = _native()
    client = LLMClient(mock=pipeline.oracle_mock(native))
    res = pipeline.run(client, native, log=lambda *a, **k: None)
    # the legacy-enriched gold is still built (rendering, qc consumers)
    assert any("fuzzy" in n for n in res["gold"]["nodes"])
    # the superset: native payload + decoration fields, desc dropped
    sup = res["gold_native"]
    assert sup is not None and sup["target"] == "hypothesis"
    for n in sup["nodes"]:
        assert "type" in n and "ntype" not in n       # still native schema
        assert "proposition" in n and "fuzzy" in n
        assert "desc" not in n
    by_key = {(e["source"], e["target"]): e for e in sup["edges"]}
    e = by_key[("node-1", "hypothesis")]
    assert e["type"] == "support/defeas"
    assert "fuzzy" in e and "lr_reason" in e and "lr_template" in e
    # blurb-eligible nodes carry the prior decoration fields
    n1 = next(n for n in sup["nodes"] if n["id"] == "node-1")
    assert "prior_reason" in n1 and "prior_template" in n1


def test_legacy_input_has_no_native_gold():
    client = LLMClient(mock=pipeline.oracle_mock(LEGACY))
    res = pipeline.run(client, LEGACY, log=lambda *a, **k: None)
    assert res["gold_native"] is None
