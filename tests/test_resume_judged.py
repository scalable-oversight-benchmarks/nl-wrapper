"""Stage-3 resume (2026-10-07): the checkpoint persists, after every gate,
the fingerprint of the text each item was judged against, so a resumed
run re-judges only what is not yet signed off against its current text —
a crash or a killed session mid-stage-3 never costs the gates that already
ran. Offline, on the 1.3 fixture under the oracle mock."""
import json
from collections import Counter

import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("needs probability-flow 1.x", allow_module_level=True)

from _cg_fixture import build  # noqa: E402

from nl_wrapper import pipeline  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402

QC_KINDS = {"qc_coparents", "qc_gate_family", "qc_coupling", "qc_cluster",
            "qc_restatement", "qc_factors", "qc_factors", "qc_prior", "qc_blurb",
            "qc_evidence", "qc_observation", "qc_constituent", "qc_definition"}


def _counting(doc):
    base = pipeline.oracle_mock(doc)
    seen = Counter()

    def stub(kind, schema, system, user):
        seen[kind] += 1
        return base(kind=kind, schema=schema, system=system, user=user)
    return LLMClient(mock=stub), seen


def _run(doc, ck, resume):
    client, seen = _counting(doc)
    res = pipeline.run(client, doc, qc=True, qc_rounds=1, checkpoint_path=str(ck),
                       resume=resume, log=lambda *_: None)
    return res, seen


def test_checkpoint_carries_judged_fingerprints_and_the_report(tmp_path):
    doc = build().to_json()
    ck = tmp_path / "decoration_checkpoint.json"
    res, seen = _run(doc, ck, resume=False)
    data = json.loads(ck.read_text())
    assert data["stage"] == "decorated"
    judged = pipeline._judged_load(data["judged"])
    assert judged["edge"] and judged["observation"] and judged["evidence"]
    assert all(isinstance(k, tuple) for k in judged["edge"])          # keys round-trip
    # the raw decoration report rides along (restructured into pass-1 /
    # final only when the run returns)
    assert "edge_gate" in data["report"] and "verification" in data["report"]
    assert res["qc"]["final"]["issues"] == 0
    assert sum(seen[k] for k in QC_KINDS) > 0


def test_resume_after_a_complete_run_rejudges_nothing(tmp_path):
    doc = build().to_json()
    ck = tmp_path / "decoration_checkpoint.json"
    first, _ = _run(doc, ck, resume=False)
    second, seen = _run(doc, ck, resume=True)
    assert sum(seen[k] for k in QC_KINDS) == 0, dict(seen)
    assert second["glossary"] == first["glossary"]
    assert second["qc"]["resumed"]["judged_items"] > 0
    assert second["qc"]["final"]["issues"] == 0
    cov = second["qc"]["final"]["coverage"]
    assert all(v["unjudged_final"] == [] for v in cov.values())


def test_resume_rejudges_only_what_is_not_signed_off(tmp_path):
    """Simulate a crash before the evidence gate: strip its signatures (and
    the observation gate's, which judges the same text) from the checkpoint.
    The resume re-judges exactly those families and nothing else."""
    doc = build().to_json()
    ck = tmp_path / "decoration_checkpoint.json"
    _run(doc, ck, resume=False)
    data = json.loads(ck.read_text())
    data["judged"]["evidence"] = []
    data["judged"]["observation"] = []
    data["stage"] = "judged:restatement"
    ck.write_text(json.dumps(data))
    res, seen = _run(doc, ck, resume=True)
    assert seen["qc_evidence"] > 0 and seen["qc_observation"] > 0
    assert all(seen[k] == 0 for k in QC_KINDS - {"qc_evidence", "qc_observation"}), dict(seen)
    assert res["qc"]["final"]["issues"] == 0
    assert res["qc"]["resumed"]["stage"] == "judged:restatement"


def test_a_failed_item_is_not_signed_off_before_its_repair(tmp_path):
    """A main pass's first judgment marks passing items only: a failed item
    stays unjudged until its repair is re-judged, so a crash between the
    failure and the repair cannot resume past it."""
    from nl_wrapper.schemas import RestatementVerdict
    doc = build().to_json()
    base = pipeline.oracle_mock(doc)
    flagged = []

    def stub(kind, schema, system, user):
        if kind == "qc_restatement" and not flagged and "STRICT" not in system:
            flagged.append(user)
            return RestatementVerdict(restatement=True, note="rewords the target")
        return base(kind=kind, schema=schema, system=system, user=user)

    ck = tmp_path / "decoration_checkpoint.json"
    res = pipeline.run(LLMClient(mock=stub), doc, qc=True, qc_rounds=1,
                       checkpoint_path=str(ck), log=lambda *_: None)
    assert res["qc"]["pass-1"]["restatement_gate"]["failures"]
    assert res["qc"]["final"]["coverage"]["restatement_gate"]["unjudged_final"] == []
