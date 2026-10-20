"""Repair follow-ups from the r2 lighthouse run (2026-10-14):

- the variety net no longer counts a name an observation takes from its
  own claim ("Leith") as a source vouching twice;
- coupling / cluster findings name their partner claim, and the healing
  ratchet starts from the main pass's findings, so a repair that trades
  one coupling for another is reverted and repaired against both;
- an edge whose relation was already rewritten for a magnitude miss and
  still reads too strong escalates to a rewrite of the narrated claim."""

from nl_wrapper import decoration, qc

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


def test_cluster_kinds_name_the_partner():
    f = {"nodes": ["n5", "n4"], "strands": ["n1", "g"], "note": "x", "carrier": "c"}
    (key, kind, _), = decoration._route_cluster(_D, f)
    assert key == ("prop", "n4") and kind == "cluster:n5"


def test_ratchet_reverts_a_trade_back_and_carries_both_notes():
    """Pass 1: n4 (v1) coupled with n5, repaired to v2. Pass 2: v2 coupled
    with n2 — a trade; the phase's memory reverts to v1 and the repair is
    asked to avoid both."""
    r = decoration.Ratchet()
    r.begin_round({("prop", "n4")})
    assert r.observe(("prop", "n4"), "cluster:n5", "- n5 line", "v1") is False
    r.begin_round({("prop", "n4")})
    assert r.observe(("prop", "n4"), "cluster:n2", "- n2 line", "v2") is True
    assert r.baseline(("prop", "n4")) == "v1"
    fb = "\n".join(r.feedback(("prop", "n4")))
    assert "n5 line" in fb and "n2 line" in fb and "MULTIPLE" in fb
    # the same kind again is no trade, and an item a pass stops flagging
    # leaves the ledger
    assert r.observe(("prop", "n4"), "cluster:n5", "- n5 again", "v2") is False
    r.begin_round(set())
    assert r._items == {}


def test_every_check_that_flags_an_item_feeds_its_one_repair():
    """Two findings on one item in one round — two checks, or one check on
    two partners — both reach the repair, as plain lines (no revert
    happened, so no "reverted" header)."""
    r = decoration.Ratchet()
    key = ("prop", "n4")
    r.begin_round({key})
    assert r.observe(key, "restatement:n5", "- restates n5", "v1") is False
    assert r.observe(key, "restatement:n6", "- restates n6", "v1") is False
    assert r.observe(key, "cluster:n2", "- coupled with n2", "v1") is False
    fb = r.feedback(key)
    assert fb == ["- restates n5", "- restates n6", "- coupled with n2"]


