"""The credence gate (a blurb must convey its claim's starting credence),
the qc_rounds default (3: two healing rounds) and `metadata.unresolved` on
document items that ship with an open issue. Offline; the pipeline tests
need the probability-flow 1.x package."""
import json

import pytest

from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import CredenceEstimate

# ── the credence verdict ───────────────────────────────────────────────────

@pytest.mark.parametrize("gold, guess, kind", [
    (0.68, 0.72, None),             # same band
    (0.62, 0.55, None),             # across a band edge, within CREDENCE_TOL
    (0.68, 0.50, "magnitude"),      # likely read as an even chance
    (0.30, 0.75, "direction"),      # unlikely read as likely
    (0.68, 1.4, "magnitude"),       # not a probability
])
def test_credence_verdict(gold, guess, kind):
    assert qc._credence_verdict(guess, gold)[0] == kind


def test_credence_flag_needs_a_confirming_judgment():
    # a split goes to a third judgment, which decides (user, 2026-10-16)
    seq = iter([CredenceEstimate(probability=0.2), CredenceEstimate(probability=0.7),
                CredenceEstimate(probability=0.65)])
    f = qc.check_credence(LLMClient(mock=lambda **_: next(seq)), "n1", "A claim.",
                          "this is likely", 0.68)
    assert f["kind"] == "direction" and f["advisory"] is True
    assert f["judgments"] == [0.2, 0.7, 0.65]
    seq = iter([CredenceEstimate(probability=0.2), CredenceEstimate(probability=0.7),
                CredenceEstimate(probability=0.25)])
    f = qc.check_credence(LLMClient(mock=lambda **_: next(seq)), "n1", "A claim.",
                          "this is likely", 0.68)
    assert f.get("confirmed") is True
    seq = iter([CredenceEstimate(probability=0.2)] * 2)
    f = qc.check_credence(LLMClient(mock=lambda **_: next(seq)), "n1", "A claim.",
                          "this is likely", 0.68)
    assert f.get("confirmed") is True and not f.get("advisory")
    assert qc.check_credence(LLMClient(mock=lambda **_: CredenceEstimate(probability=0.7)),
                             "n1", "A claim.", "this is likely", 0.68) is None


# ── pipeline-level (needs pf 1.x) ──────────────────────────────────────────

def _fixture():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x (causal-graph) not on the path")
    from _cg_fixture import build, ids
    g = build()
    return g.to_json(), ids(g)


def test_credence_gate_repairs_a_misread_blurb_in_band_words():
    doc, i = _fixture()
    base = pipeline.oracle_mock(doc)
    target = i["A"]
    judged, blurb_users = [], []

    def stub(kind, schema, system, user):
        if kind == "qc_credence" and f"{target} ledger" in user:
            judged.append(user)
            if len(judged) <= 2:                    # judgment + confirm: misread
                return CredenceEstimate(probability=0.95)
        if kind == "prior_blurbs":
            blurb_users.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *_: None)
    cg = res["qc"]["pass-1"]["credence_gate"]
    assert [f["node"] for f in cg["failures"]] == [target], cg
    assert cg["remaining"] == [], cg
    fb = [u for u in blurb_users if "REVISION FEEDBACK" in u]
    assert len(fb) == 1
    line = fb[0].split("REVISION FEEDBACK", 1)[1]
    assert "reads as 'very likely'" in line
    assert not any(ch.isdigit() for ch in line.split(target, 1)[1])   # band words only
    assert res["qc"]["final"]["coverage"]["credence_gate"]["unjudged_final"] == []


def test_default_qc_rounds_is_two_per_phase():
    import inspect
    assert inspect.signature(pipeline.run).parameters["qc_rounds"].default == (2, 2, 2)
    assert pipeline.qc_round_limits("1,2,3") == (1, 2, 3)
    assert pipeline.qc_round_limits(3) == (3, 3, 3)
    assert pipeline.qc_round_limits("0") == (0, 0, 0)
    import pytest
    with pytest.raises(ValueError):
        pipeline.qc_round_limits("1,2")
    doc, _ = _fixture()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc,
                       log=lambda *_: None)
    assert res["qc"]["qc_rounds"]["requested"] == {"planning": 2, "claims": 2, "texts": 2}


def test_unresolved_issues_are_marked_on_their_document_items():
    """An edge whose relation every judgment misreads ships with its issue
    in `metadata.unresolved` (one field, one line per issue); clean items
    carry no such field."""
    doc, i = _fixture()
    base = pipeline.oracle_mock(doc)
    bad = (i["B"], i["H"])

    # the mock names every claim "claim <id> holds", the hypothesis
    # "claim hypothesis holds"
    pair = (f'X (the cause): "claim {bad[0]} holds"',
            'Y (the outcome): "claim hypothesis holds"')

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "qc_factors" and all(x in user for x in pair):
            return out.model_copy(update={"up": 40.0, "down": 0.02})
        return out

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *_: None)
    d = json.loads(res["document"])
    edge = next(e for e in d["edges"] if (e["source"], e["target"]) == bad)
    marks = edge["metadata"].get("unresolved")
    assert marks and marks[0].startswith("edge_gate (")
    assert res["qc"]["final"]["edge_gate"]["remaining"]
    others = [x for x in [*d["variables"], *d["edges"]]
              if x is not edge and "unresolved" in (x.get("metadata") or {})]
    assert others == []


def test_unresolved_items_maps_every_report_shape():
    final = {
        "prop_variety": [{"nodes": ["a", "b"], "kind": "shared_entity", "note": "n"}],
        "blurb_variety": [{"nodes": ["a/evidence", "c"], "kind": "named_source",
                           "note": "src"}],
        "stale_blurb_frames": ["c"],
        "unreasoned_edges": ["a->b"],
        "edge_gate": {"remaining": [{"source": "a", "target": "b",
                                     "kind": "magnitude", "note": "far"}]},
        "gate_text_gate": {"remaining": [{"gate": "g", "source": "a",
                                          "target": "b", "note": "x"}]},
        "evidence_gate": {"remaining": [{"node": "a", "note": "weak"}]},
        "constituent_gate": {"remaining": [{"whole": "w", "parts": [{"part": "p"}],
                                            "note": "leak"}]},
        "coparent_gate": {"remaining": [{"target": "t", "offending": ["a", "c"],
                                         "note": "shared"}]},
        "credence_gate": {"remaining": [{"node": "c", "kind": "magnitude",
                                         "note": "reads as likely"}]},
    }
    items = pipeline.unresolved_items(final)
    assert set(items) == {("node", "a"), ("node", "b"), ("node", "c"),
                          ("evidence", "a"), ("edge", ("a", "b")),
                          ("edge", ("g", "b")), ("edge", ("p", "w"))}
    assert items[("edge", ("a", "b"))] == [
        "unreasoned_edges: no relation text was generated",
        "edge_gate (magnitude): far"]
    assert "credence_gate (magnitude): reads as likely" in items[("node", "c")]
