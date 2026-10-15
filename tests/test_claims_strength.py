"""Strength and direction from the claims (phase B of the r3 review plan,
2026-10-15): writers see each link's implied conditionals; a judge reads
the two claims alone and flags a pairing that implies a much tighter link
than the case gives it (or one running the other way); the restatement
gate asks which way ordinary knowledge runs; near-certainty wording under a
weak link is screened."""
import pytest

from nl_wrapper import calibration as C
from nl_wrapper import qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import _route_claims_strength, _route_restatement
from nl_wrapper.schemas import ClaimsFactorEstimate, RestatementVerdict

# ── implied conditionals ───────────────────────────────────────────────────

def test_implied_conditionals_and_their_words():
    """r3's n0 -> n15: a moderate link onto an outcome at 0.24 leaves it
    as likely as not even when the cause holds."""
    pt, pf = C.implied_conditionals(0.242, 2.15, 0.46)
    assert pt == pytest.approx(0.407, abs=0.002) and pf == pytest.approx(0.128, abs=0.002)
    phrase = C.conditional_phrase(0.242, 2.15, 0.46)
    assert "as likely as not when the cause turns out true" in phrase
    assert "very unlikely when it turns out false" in phrase
    assert not any(ch.isdigit() for ch in phrase)


def test_writers_are_shown_the_conditionals():
    e = {"source": "a", "target": "b", "up": 2.15, "down": 0.46}
    lines = reasons.combined_edge_ask_lines(e, "a", credence=0.242)
    assert any("So, with its other causes unknown" in ln for ln in lines)
    assert not any("So," in ln for ln in reasons.combined_edge_ask_lines(e, "a"))


# ── the claims-only strength judge ─────────────────────────────────────────

@pytest.mark.parametrize("gold, read, kind", [
    ((2.15, 0.46), (2.4, 0.42), None),                  # same bands
    ((2.15, 0.46), (12.0, 0.05), "claims_stronger"),    # near-entailment
    ((1.5, 0.67), (0.4, 2.5), "claims_direction"),      # runs the other way
    ((1.5, 0.67), (1.1, 0.95), None),                   # weak and faint
    ((6.3, 0.16), (1.3, 0.8), "claims_weaker"),         # the relation carries it
])
def test_claims_strength_verdict(gold, read, kind):
    assert qc.claims_strength_verdict(*gold, *read)[0] == kind


def _strength(*reads):
    seq = iter(reads)

    def stub(kind, schema, system, user):
        assert kind == "qc_claims_strength" and "Account" not in user
        up, down = next(seq)
        return ClaimsFactorEstimate(up=up, down=down)
    return LLMClient(mock=stub)


EDGE = {"source": "n0", "target": "n15", "up": 2.15, "down": 0.46}


def test_strong_reading_needs_confirmation():
    f = qc.check_claims_strength(_strength((12, 0.05), (10, 0.06)), EDGE,
                                 "Finch staged it", "No body entered the sea", "w")
    assert f["kind"] == "claims_stronger" and f["confirmed"] and not f.get("advisory")
    f = qc.check_claims_strength(_strength((12, 0.05), (2.3, 0.45)), EDGE, "x", "y")
    assert f["advisory"] is True
    f = qc.check_claims_strength(_strength((1.0, 1.0)), {**EDGE, "up": 6.3, "down": 0.16},
                                 "x", "y")
    assert f["kind"] == "claims_weaker" and f["advisory"] is True
    assert qc.check_claims_strength(_strength((2.3, 0.45)), EDGE, "x", "y") is None


class _D:
    owner = {"n15": "c5", "n0": "c1"}
    glossary = {"n0": "Finch staged it", "n15": "No body entered the sea"}
    emap = {("n0", "n15"): EDGE}

    @staticmethod
    def nrole(s, t):
        return (t, s, "the cause it is an effect of")

    @staticmethod
    def must_read(e):
        return "the pair must read so that the cause promotes the outcome"

    @staticmethod
    def terr(nid):
        return ""


def test_strength_and_direction_findings_rewrite_the_narrated_claim():
    f = {"kind": "claims_stronger", "source": "n0", "target": "n15", "note": "n"}
    ((key, kind, line),) = _route_claims_strength(_D, f)
    assert key == ("prop", "n15") and kind == "claims_stronger:n0"
    assert "much tighter link" in line and "only these two claims" in line
    assert _route_claims_strength(_D, {**f, "kind": "claims_weaker"}) == []


def test_pipeline_rewrites_a_near_entailing_pair_before_relations():
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build, ids

    from nl_wrapper import pipeline
    g = build()
    doc, i = g.to_json(), ids(g)
    base = pipeline.oracle_mock(doc)
    flagged, repairs = [], []

    def stub(kind, schema, system, user):
        if kind == "qc_claims_strength" and f'"claim {i["E"]} holds"' in user \
                and len(flagged) < 2:
            flagged.append(user)
            return ClaimsFactorEstimate(up=200.0, down=0.005)
        if kind == "annotate_repair" and "much tighter link" in user:
            repairs.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *a, **k: None)
    cs = res["qc"]["pass-1"]["claims_strength_gate"]
    assert [(f["source"], f["target"], f["kind"]) for f in cs["failures"]] == [
        (i["H"], i["E"], "claims_stronger")]
    assert cs["remaining"] == [] and len(repairs) == 1


# ── direction by ordinary knowledge (the restatement gate) ─────────────────

def _restate(*directions):
    seq = iter(directions)

    def stub(kind, schema, system, user):
        return RestatementVerdict(restatement=False, brings_about=True,
                                  direction=next(seq))
    return LLMClient(mock=stub)


def test_direction_against_the_link_is_confirmed_then_flagged():
    e = {"source": "n15", "target": "n13", "up": 1.49, "down": 0.67}
    f = qc.check_restatement(_restate("less likely", "less likely"), e,
                             "No body entered the sea", "A keeper's coat was found ashore")
    assert f["kind"] == "direction_world" and f["confirmed"] and f["gold"] == "likelier"
    f = qc.check_restatement(_restate("less likely", "likelier"), e, "x", "y")
    assert f["advisory"] is True
    assert qc.check_restatement(_restate("neither"), e, "x", "y") is None
    assert qc.check_restatement(_restate("likelier"), e, "x", "y") is None
    assert "THIRD (direction)" in qc.RESTATEMENT_SYSTEM


def test_direction_finding_rewrites_the_narrated_claim():
    f = {"kind": "direction_world", "source": "n0", "target": "n15",
         "gold": "likelier", "note": "read alone, X makes Y less likely"}
    ((key, kind, line),) = _route_restatement(_D, f)
    assert key == ("prop", "n15") and kind == "direction_world:n0"
    assert "makes the outcome likelier" in line


# ── near-certainty wording ─────────────────────────────────────────────────

GRAPH = {"nodes": [{"id": "a"}, {"id": "b"}, {"id": "c"}],
         "edges": [{"source": "a", "target": "b", "up": 1.92, "down": 0.52},
                   {"source": "c", "target": "b", "up": 12.0, "down": 0.08}]}


def test_necessity_screen_reads_weak_clauses_only():
    rel = {("a", "b"): "Should the cause hold, arrears leave only flight as relief, "
                       "mildly raising those odds. Should it not, the odds ease weakly.",
           ("c", "b"): "Should the cause hold, the levy requires the sale, dramatically "
                       "raising those odds. Should it not, they fall dramatically."}
    (f,) = qc.necessity_screen(GRAPH, rel)
    assert (f["source"], f["clauses"][0]["clause"], f["clauses"][0]["words"]) == (
        "a", "if_true", ["leave only"])
    assert qc.necessity_phrases("it lifts the odds only faintly") == []


def test_necessity_screen_blocks_and_can_be_turned_to_warnings(monkeypatch):
    from nl_wrapper import decoration

    class D:
        graph, gate_texts, evidence_texts = GRAPH, {}, {}
        relations = {("a", "b"): "Should the cause hold, no ground exists, "
                                 "mildly. Should it not, weakly."}
    assert qc.NECESSITY_BLOCKING is True
    assert len(decoration._necessity(D, "failure")) == 1
    assert decoration._necessity(D, "warning") == []
    monkeypatch.setattr(qc, "NECESSITY_BLOCKING", False)
    assert decoration._necessity(D, "failure") == []
    assert len(decoration._necessity(D, "warning")) == 1


def test_relation_prompts_carry_the_new_rules():
    for text in (reasons.EDGE_FACTORS_SYSTEM, reasons.combined_edge_block()):
        flat = " ".join(text.split())
        assert "near-certainty" in flat and "two claims alone" in flat
    assert "DIRECTION BY ORDINARY KNOWLEDGE" in reasons.combined_edge_block()
