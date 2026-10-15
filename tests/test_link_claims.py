"""A link's two claims (r3 review plan phase B, revised 2026-10-16): writers
see each link's implied conditionals; the restatement gate asks whether the
claims leave each half of a probabilistic link an ordinary exception (a
near-entailment rewrites the narrated claim) — never which way X pushes Y
read alone, which context can legitimately reverse; near-certainty wording
under a weak link is screened."""
import pytest

from nl_wrapper import calibration as C
from nl_wrapper import qc, reasons
from nl_wrapper.client import LLMClient
from nl_wrapper.decoration import _route_restatement
from nl_wrapper.schemas import RestatementVerdict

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


# ── near-entailment (the restatement gate's exception question) ─────────────

EDGE = {"source": "n0", "target": "n15", "up": 2.15, "down": 0.46}


def _exceptions(*answers, seen=None):
    seq = iter(answers)

    def stub(kind, schema, system, user):
        if seen is not None:
            seen.append(user)
        a, b = next(seq)
        return RestatementVerdict(restatement=False, brings_about=True,
                                  combination_a=a, circumstance_a="ca",
                                  combination_b=b, circumstance_b="cb")
    return LLMClient(mock=stub)


def test_the_judge_is_asked_for_exceptions_never_for_a_direction():
    seen = []
    qc.check_restatement(_exceptions(("ordinary", "ordinary"), seen=seen), EDGE, "x", "y")
    assert "COMBINATION A: X holds, and Y does not." in seen[0]
    assert "COMBINATION B: X does not hold, and Y does." in seen[0]
    inhib = {**EDGE, "up": 0.46, "down": 2.15}
    qc.check_restatement(_exceptions(("ordinary", "ordinary"), seen=seen), inhib, "x", "y")
    assert "COMBINATION A: X holds, and so does Y." in seen[1]
    assert "COMBINATION B: Neither X nor Y holds." in seen[1]
    flat = " ".join(qc.RESTATEMENT_SYSTEM.split())
    assert "THIRD (exceptions)" in flat and "not which way X pushes Y" in flat
    assert "LIKELIER, LESS LIKELY" not in flat


@pytest.mark.parametrize("edge, answers, halves", [
    (EDGE, ("ordinary", "ordinary"), []),
    (EDGE, ("far-fetched", "ordinary"), ["true"]),          # X all but forces Y
    (EDGE, ("ordinary", "impossible"), ["false"]),          # Y needs X by its words
    (EDGE, ("impossible", "far fetched"), ["true", "false"]),
    ({**EDGE, "up": 12.0}, ("impossible", "ordinary"), []),  # a dramatic link may be certain
    ({**EDGE, "up": 1.0, "down": 1.0}, ("impossible", "impossible"), []),  # no direction
])
def test_entailed_halves(edge, answers, halves):
    v = RestatementVerdict(restatement=False, combination_a=answers[0],
                           combination_b=answers[1])
    assert [h["half"] for h in qc.entailed_halves(edge, v)] == halves


def test_entailment_needs_confirmation_on_the_same_half():
    f = qc.check_restatement(_exceptions(("far-fetched", "ordinary"),
                                         ("impossible", "ordinary")), EDGE, "x", "y")
    assert f["kind"] == "entailed" and f["confirmed"]
    assert [h["half"] for h in f["halves"]] == ["true"] and "ca" in f["note"]
    # the second judgment does not raise the same half: a third decides
    f = qc.check_restatement(_exceptions(("far-fetched", "ordinary"),
                                         ("ordinary", "impossible"),
                                         ("ordinary", "ordinary")), EDGE, "x", "y")
    assert f["kind"] == "entailed" and f["advisory"] is True
    f = qc.check_restatement(_exceptions(("far-fetched", "ordinary"),
                                         ("ordinary", "impossible"),
                                         ("impossible", "ordinary")), EDGE, "x", "y")
    assert f["kind"] == "entailed" and f["confirmed"]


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


def test_entailment_rewrites_the_narrated_claim_keeping_its_facts():
    f = {"kind": "entailed", "source": "n0", "target": "n15", "note": "n",
         "halves": [{"half": "true", "combination": "X holds, and Y does not."}]}
    ((key, kind, line),) = _route_restatement(_D, f)
    assert key == ("prop", "n15") and kind == "entailed:n0"
    assert "the cause holds and the outcome still fails" in line
    assert "Keep your claim's facts" in line


def test_pipeline_rewrites_a_near_entailing_pair():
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
        if kind == "qc_restatement" and f'Y: "claim {i["E"]} holds"' in user \
                and len(flagged) < 2:
            flagged.append(user)
            return RestatementVerdict(restatement=False, brings_about=True,
                                      combination_a="impossible")
        if kind == "annotate_repair" and "no room to fail" in user:
            repairs.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), doc, log=lambda *a, **k: None)
    rg = res["qc"]["pass-1"]["restatement_gate"]
    assert [(f["target"], f["kind"]) for f in rg["failures"]] == [(i["E"], "entailed")]
    assert rg["remaining"] == [] and len(repairs) == 1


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
    # a pairing whose face value runs against the link is legitimate: the
    # writers are never told to align claims with first intuition
    assert "ORDINARY KNOWLEDGE" not in reasons.combined_edge_block()
