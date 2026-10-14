"""Repair follow-ups from the r2 lighthouse run (2026-10-14):

- the variety net no longer counts a name an observation takes from its
  own claim ("Leith") as a source vouching twice;
- coupling / cluster findings name their partner claim, and the healing
  ratchet starts from the main pass's findings, so a repair that trades
  one coupling for another is reverted and repaired against both;
- an edge whose relation was already rewritten for a magnitude miss and
  still reads too strong escalates to a rewrite of the narrated claim."""
import csv
import os
import tempfile

from nl_wrapper import decoration, pipeline, qc
from nl_wrapper.client import LLMClient

# ── 1. own-claim names are not sources ─────────────────────────────────────

def test_a_name_from_the_entrys_own_claim_is_not_a_source():
    src = {"a/evidence": "The examiner's index for all Leith branches lists no such holder",
           "b/evidence": "An audit at the Leith shipping office found inked folio numbers"}
    hit = [f for f in qc.blurb_variety(src) if f["kind"] == "named_source"]
    assert [f["phrase"] for f in hit] == ["leith"]
    own = {"a/evidence": ["A savings account opened at Leith took deposits"],
           "b/evidence": ["A Leith shipping office issued discharge books"]}
    assert [f for f in qc.blurb_variety(src, own_texts=own)
            if f["kind"] == "named_source"] == []


def test_a_shared_source_beyond_the_claims_own_name_still_collides():
    """Only phrases whose every content word is the claim's own are
    exempt: the 'Leith Shipping Office' cited by two claims that name only
    Leith is still one source attesting twice."""
    src = {"a/evidence": "A clerk at the Leith Shipping Office counted the deposits",
           "b/evidence": "A clerk at the Leith Shipping Office found inked folios"}
    own = {"a/evidence": ["An account opened at Leith took wages"],
           "b/evidence": ["Discharge books were issued at Leith on oath"]}
    hit = [f for f in qc.blurb_variety(src, own_texts=own) if f["kind"] == "named_source"]
    assert [f["phrase"] for f in hit] == ["leith shipping office"]


# ── 2. partner-specific kinds and a seeded ratchet ─────────────────────────

class _D:
    owner = {"n4": "c4", "n5": "c1", "n2": "c1"}
    glossary = {"n4": "runnel", "n5": "inspection", "n2": "tarpaulin"}

    @staticmethod
    def repair_pick(nodes):
        return "n4" if "n4" in nodes else nodes[-1]

    @staticmethod
    def terr(nid):
        return ""


def test_cluster_and_coupling_kinds_name_the_partner():
    f = {"nodes": ["n5", "n4"], "strands": ["n1", "g"], "note": "x", "carrier": "c"}
    (key, kind, _), = decoration._route_cluster(_D, f)
    assert key == ("prop", "n4") and kind == "cluster:n5"
    (_, kind, _), = decoration._route_coupling(_D, {**f, "nodes": ["n2", "n4"]})
    assert kind == "coupling:n2"


def test_seeded_ratchet_reverts_a_trade_back_and_carries_both_notes():
    """Main pass: n4 (v1) coupled with n5, repaired to v2. Healing: v2
    coupled with n2 — a trade; the ratchet reverts to v1 and the repair
    is asked to avoid both."""
    seed = {("prop", "n4"): {"baseline": "v1", "notes": {"cluster:n5": "- n5 line"}}}
    r = decoration.Ratchet(seed=seed)
    r.begin_round({("prop", "n4")})
    assert r.observe(("prop", "n4"), "cluster:n2", "- n2 line", "v2") is True
    assert r.baseline(("prop", "n4")) == "v1"
    fb = "\n".join(r.feedback(("prop", "n4")))
    assert "n5 line" in fb and "n2 line" in fb and "MULTIPLE" in fb
    # an item the healing pass does not flag leaves the ledger
    r2 = decoration.Ratchet(seed=seed)
    r2.begin_round(set())
    assert r2._items == {}


# ── 3. a repeated over-read rewrites the claim ─────────────────────────────

def test_over_read():
    f = {"gold_up": 2.66, "gold_down": 0.376, "guessed_up": 7.0, "guessed_down": 0.07}
    assert decoration._over_read(f)
    assert not decoration._over_read({**f, "guessed_up": 1.3, "guessed_down": 0.8})
    assert not decoration._over_read({"gold_up": 2.0})


def test_a_repeated_over_read_escalates_to_the_narrated_claim():
    from nl_wrapper.schemas import FactorEstimate
    g = {"nodes": [{"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
                   {"id": "node-1", "credence": 0.4, "desc": ""}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis", "lr": 3.0}]}
    base = pipeline.oracle_mock(g)

    def stub(kind, schema, system, user):
        if kind == "qc_factors":                  # always reads it far too strong
            return FactorEstimate(up=1000, down=0.001)
        return base(kind=kind, schema=schema, system=system, user=user)

    path = os.path.join(tempfile.mkdtemp(), "llm_log.csv")
    res = pipeline.run(LLMClient(mock=stub, log_path=path), g, qc_rounds=2,
                       log=lambda *a, **k: None)
    heal = res["qc"]["pass-2"]["healing"]
    assert heal["reannotated_chunks"], heal      # the claim's chunk was rewritten
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["context"] == "heal:2"]
    assert any("nearly require one another" in r["user"] for r in rows)
    assert not any(r["kind"] == "edge_reasons" for r in rows)
