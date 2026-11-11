"""The repair routes and fix builders B9 kept as live (cleanup F4), on a
`FakeView`: what each turns a finding into, and when it routes nothing."""
from _support import FakeView, gated_link

from nl_wrapper import calibration as C
from nl_wrapper.stage2 import (
    fixes_of,
    route_band_words,
    route_claim_inference,
    route_definition,
    route_duplicate,
    route_link_consistency,
    route_necessity_words,
    route_prop_variety,
)


def _view(**kw):
    g = gated_link()
    gate = g["gates"][0]
    base = dict(graph=g, claims={"g": "c1", "s": "c1", "t": "c1"},
                glossary={"g": "the sluice keeper was ill", "s": "the weir stood open",
                          "t": "the ferry ran late", "H": "the toll was cut"},
                emap={(e["source"], e["target"]): e for e in g["edges"]},
                narr={("s", "t"): "s", ("t", "H"): "t"},
                gate_keys={("g", "s", "t"): gate},
                must_read=lambda e: "MUST-READ", terr=lambda n: "",
                repair_pick=lambda nodes: sorted(nodes)[-1])
    return FakeView(**{**base, **kw})


def _band_finding(item, **f):
    return {"check": "band_words", "item": item, "note": "n",
            "clauses": [{"clause": "if_true", "band": "weak",
                         "words": ["overwhelmingly"]}], **f}


# ── band and necessity words: every text family ────────────────────────────
def test_band_words_route_each_text_family_of_the_run_to_its_own_rewrite():
    """Each text family goes to its own rewrite, naming each clause once
    with its band (G9 MSG-26); an item that is not this run's claim, or of
    no known family, routes nothing."""
    other = _view(claims={"t": "c1"})           # s and g are not claims of this run
    assert route_band_words(other, _band_finding("relation", source="s", target="t")) == []
    assert route_band_words(other, _band_finding("gate_text", gate="g", source="s",
                                                 target="t")) == []
    assert route_band_words(other, _band_finding("evidence", node="s")) == []
    assert route_band_words(other, _band_finding("unknown_family")) == []
    d = _view()
    (rel,) = route_band_words(d, _band_finding("relation", source="s", target="t"))
    assert rel[0] == ("reason", ("s", "t")) and "MUST-READ" in rel[2]
    # each clause named once, with its band (G9 MSG-26)
    assert "your if_true clause (weak band) says “overwhelmingly”" in rel[2]
    assert rel[2].count("overwhelmingly") == 1
    (gate,) = route_band_words(d, _band_finding("gate_text", gate="g", source="s",
                                                target="t"))
    assert gate[0] == ("gate_text", ("g", "s", "t"))
    assert "while the gate holds the cause" in gate[2]
    assert C.factor_phrase(1.0, 1.0, "the outcome") in gate[2]
    (ev,) = route_band_words(d, _band_finding("evidence", node="s"))
    assert ev[0] == ("evidence", "s") and "your report for s" in ev[2]
    (bl,) = route_band_words(d, _band_finding("blurb", node="t"))
    assert bl[0] == ("blurb", "t") and "likelihood word" in bl[2]


def test_necessity_words_route_each_text_family():
    d = _view()
    f = {"check": "necessity_words", "note": "n",
         "clauses": [{"clause": "if_false", "band": "moderate", "words": ["guarantees"]}]}
    (rel,) = route_necessity_words(d, {**f, "item": "relation", "source": "s", "target": "t"})
    assert rel[0] == ("reason", ("s", "t")) and "near-certainty" in rel[2]
    (gate,) = route_necessity_words(d, {**f, "item": "gate_text", "gate": "g",
                                        "source": "s", "target": "t"})
    assert gate[0] == ("gate_text", ("g", "s", "t"))
    (ev,) = route_necessity_words(d, {**f, "item": "evidence", "node": "s"})
    assert ev[0] == ("evidence", "s")
    assert route_necessity_words(d, {**f, "item": "blurb", "node": "s"}) == []


# ── claim routes ───────────────────────────────────────────────────────────
def test_claim_routes_rewrite_the_claim_at_fault_naming_its_partner():
    """A duplicate is rewritten naming the claim it repeats (never a claim
    outside the run); a claim that builds in an inference states the fact
    alone, quoting the phrase; shared wording rewrites the claim
    `repair_pick` picks, quoting the other."""
    d = _view()
    (item,) = route_duplicate(d, {"node": "s", "same_as": "t"})
    assert item[0] == ("prop", "s") and "the ferry ran late" in item[2], "duplicate"
    assert route_duplicate(d, {"node": "H", "same_as": "t"}) == [], "duplicate outside the run"
    (item,) = route_claim_inference(d, {"node": "t", "phrase": "a sign of"})
    assert item[:2] == (("prop", "t"), "claim_inference") and "“a sign of”" in item[2]
    f = {"nodes": ["s", "t"], "kind": "shared_wording", "phrase": "the old weir"}
    (item,) = route_prop_variety(_view(conflict_hints={}, planned={}), f)
    assert item[0] == ("prop", "t"), "shared wording"     # the fake's pick: the later id
    assert "the weir stood open" in item[2]               # the other claim, quoted


# ── fix builders ───────────────────────────────────────────────────────────
def test_a_link_consistency_conflict_is_one_fix_with_an_alternative_per_narrated_link():
    """One fix, one alternative per account: one account is rewritten,
    never both; a link with no narrating claim of the run offers none."""
    emap = {("s", "t"): {"up": 3.0, "down": 0.5}, ("g", "t"): {"up": 1.5, "down": 0.8}}
    f = {"check": "link_consistency_gate", "target": "t",
         "conflicts": [{"pair": ["s", "g"], "fact": "the sluice's state", "note": "n"}]}
    d = _view(relations={("s", "t"): "acct s", ("g", "t"): "acct g"}, emap=emap,
              narr={("s", "t"): "s", ("g", "t"): "g"})
    (fx,) = fixes_of(d, "link_consistency", route_link_consistency, f)
    assert fx.fid == "link_consistency:t:g|s"
    assert {o[0][0] for o in fx.options} == {("reason", ("s", "t")), ("reason", ("g", "t"))}
    assert len(fx.options) == 2                 # one account rewritten, never both
    d = _view(relations={("s", "t"): "acct s"}, narr={("s", "t"): "s"}, emap=emap)
    (fx,) = fixes_of(d, "link_consistency", route_link_consistency, f)
    assert [o[0][0] for o in fx.options] == [("reason", ("s", "t"))], "one narrated link"


def test_a_definition_overlap_is_a_pair_fix_and_a_misfit_one_group_edit():
    d = _view(claims={"w": "c1", "p": "c1", "q": "c1"},
              glossary={"w": "the toll was waived", "p": "the gate was down",
                        "q": "the clerk was absent", "H": "h"},
              parts_of={"w": ["p", "q"]}, planned={}, conj_pairs={("p", "w"), ("q", "w")},
              nrole=lambda s, t: (s, t, "the whole it is a part of"))
    overlap = {"check": "definition_gate", "kind": "part_overlap", "whole": "w",
               "overlaps": [{"parts": ["p", "q"], "carrier": "the toll-house", "note": "n"}]}
    (fx,) = fixes_of(d, "definition", route_definition, overlap)
    assert fx.fid == "pair:p|q" and len(fx.options) == 2
    misfit = {"check": "definition_gate", "kind": "definition_misfit", "whole": "w",
              "operator": "and", "misfits": [{"part": "p", "kind": "not_necessary",
                                              "note": "n", "claim": "the gate was down"}]}
    fxs = fixes_of(d, "definition", route_definition, misfit)
    assert [fx.fid for fx in fxs] == ["definition:w"] and len(fxs[0].options) == 1


# ── G9 messages: what a repair line tells the writer ───────────────────────
def test_a_very_small_factor_keeps_its_digits():
    """benchmark-1 v2.5 has reports that cut their claim's odds 100,000
    times over (a likelihood pinned at one in a million; the two graphs
    run before topped out at 14). Four decimals made such a factor 0: the
    case text read "multiplied by 0", and the report check's record of it
    crashed the repair that read it back (a division by zero, found by a
    mock run of effect-cone-narrow-k4-s2b2-11000)."""
    from nl_wrapper import describe
    from nl_wrapper.qc.factors import kept
    from nl_wrapper.stage2 import route_evidence
    assert describe.fmt_number(7.086e-06) == "0.0000071"
    assert describe.fmt_number(0.0033370) == "0.0033"
    assert describe.fmt_number(141123.0172) == "141123"
    # the numbers every case so far has shown are printed as before
    assert [describe.fmt_number(x) for x in (0.2276, 4.3939, 1.0, 0.5, 12.92088)] == [
        "0.2276", "4.3939", "1", "0.5", "12.9209"]
    assert kept(7.086e-06) == 7.086e-06 and kept(12.920884) == 12.9209 and kept(0.0) == 0.0
    ((_k, _kind, line),) = route_evidence(
        _view(claims={"s": "c1"}),
        {"node": "s", "gold_factor": kept(7.086e-06), "graded_factor": kept(0.04)})
    assert "it must lower the claim's odds by an overwhelming factor" in line


def test_a_misread_link_names_each_clause_in_band_words():
    """P14 (D-118): the line is built from the finding's fields — which
    clause a blind reader misread, as what, and which read right — never a
    multiplier, "gold", a tally or the judge's own note."""
    from nl_wrapper.stage2 import route_edge, route_evidence, route_gate_text
    d = _view()
    e = d.emap[("s", "t")]
    f = {"source": "s", "target": "t", "kind": "magnitude",
         "note": "judge landed 2 bands from gold (weak vs powerful); CONFIRMED (2 of 2)",
         "gold_up": e["up"], "gold_down": e["down"],
         "guessed_up": 1.0, "guessed_down": e["down"],
         "judgments": [[1.0, e["down"]], [1.0, e["down"]]]}
    ((_k, _kind, line),) = route_edge(d, f)
    assert "your if_true clause as saying" in line and "Your if_false clause read" in line
    for word in ("gold", "CONFIRMED", "judge", "x)", "2 of 2"):
        assert word not in line, word
    ((_k, _kind, ev),) = route_evidence(
        _view(claims={"s": "c1"}),
        {"node": "s", "gold_factor": 4.0, "graded_factor": 1.3,
         "note": "evidence text graded at 1.3x (2 of 2 judgments off)"})
    assert "took it to raise the claim's odds by a faint factor (too weak)" in ev
    assert "it must raise the claim's odds by a substantial factor" in ev
    assert "1.3" not in ev and "graded" not in ev
    gate = d.gate_keys[("g", "s", "t")]
    ((_k, _kind, gl),) = route_gate_text(d, {
        "gate": "g", "source": "s", "target": "t", "kind": "effect_mismatch",
        "effect": "removed", "described": "weakened",
        "note": "the text describes the link as weakened, but the gate leaves it "
                "switched off — the sluice only slows the flow"})
    assert "describe the link as weakened" in gl and "leaves it switched off" in gl
    assert "(the sluice only slows the flow)" in gl and "removed" not in gl
    assert C.factor_phrase(gate["up"], gate["down"], "the outcome") in gl


def test_report_lines_quote_their_own_flag_and_name_the_partner():
    """G9 MSG-27: each observation line quotes its own flag's fields, never
    the judgment's one note; MSG-28: a variety partner is "the report on"
    or "the blurb for" a claim, never its internal key."""
    from nl_wrapper.stage2 import route_blurb_variety, route_observation
    d = _view(repair_key=lambda n: (0,), vbase=lambda k: k.split("/")[0])
    lines = [ln for _k, _kind, ln in route_observation(d, {
        "node": "s", "restates_claim": True, "restated": "the weir was open",
        "presupposes_other": True, "other_claim": "t",
        "note": "the observation re-asserts its own claim"})]
    assert "“the weir was open”" in lines[0]
    assert "re-asserts its own claim" not in lines[1] and "claim t" in lines[1]
    ((_k, _kind, ln),) = route_blurb_variety(d, {"nodes": ["t/evidence", "s"],
                                                 "phrase": "the toll board"})
    assert "with the report on t" in ln and "t/evidence" not in ln


def test_an_isolation_alternative_quotes_its_own_claims_words():
    """G9 MSG-07: the alternative that rewrites the claim WITHOUT the
    carrier quotes the words a judgment found in it, else names the
    carrier as the partner's words."""
    from nl_wrapper.stage2.routes import isolation_item
    d = _view()
    f = {"node": "s", "held": []}
    x = {"other": "t", "inference": "a payoff", "carrier": "the toll",
         "carrier_in": "t", "carriers": {"t": "the toll"}}
    own = isolation_item(d, f, x, "t")[2]
    assert "carried by “the toll”. " in own and "the words that carry it" in own
    other = isolation_item(d, f, x, "s")[2]
    assert "carried by “the toll” in t's claim" in other
    assert "the words of YOUR claim that let a reader draw it" in other
    x["carriers"]["s"] = "the weir"
    assert "carried by “the weir”. " in isolation_item(d, f, x, "s")[2]


def test_a_restatement_repair_states_no_strength():
    """P13 (D-75): the claim writer is strength-neutral, so the entailed
    line says the link is probabilistic and names no band."""
    from nl_wrapper import qc
    from nl_wrapper.stage2 import route_restatement
    d = _view(nrole=lambda s, t: (s, t, "the outcome it acts on"))
    ((_k, _kind, line),) = route_restatement(d, {
        "source": "s", "target": "t", "kind": "entailed", "note": "n",
        "halves": [{"combination": next(iter(qc.EXCEPTION_GAPS))}]})
    assert "probabilistic, not certain" in line
    assert "MUST-READ" not in line and "factor" not in line


def test_a_part_told_to_fit_a_whole_that_did_not_change_gets_the_plain_line():
    """G9 MSG-46: a part's "fit the whole's NEW wording" line falls back to
    the plain misfit line when the whole's rewrite failed."""
    from nl_wrapper.stage2 import route_definition
    from nl_wrapper.stage2.texts import Texts
    d = _view(claims={"w": "c1", "a": "c1", "b": "c1"},
              glossary={"w": "the deed was void", "a": "A", "b": "B"},
              parts_of={"w": ("a", "b")}, conj_pairs={("a", "w"), ("b", "w")},
              nrole=lambda p, t: (p, t, "the whole it is a part of"), after_whole={})
    items = route_definition(d, {"whole": "w", "operator": "and", "misfits": [
        {"part": "a", "kind": "not_necessary", "note": "n"}]})
    whole = next(ln for k, _kind, ln in items if k == ("prop", "w"))
    part = next(ln for k, _kind, ln in items if k == ("prop", "a"))
    assert "NEW wording" in part

    def repaired(flagged, rewrite):
        """The feedback each claim's rewrite gets from `Texts.repair_claims`
        when `rewrite` maps a claim to its new text (else it is kept)."""
        seen, t = {}, Texts()
        t.graph = {"nodes": [{"id": n} for n in ("H", "w", "a", "b")],
                   "edges": [{"source": "w", "target": "H", "lr": 2.0}],
                   "conjunctions": [{"target": "w", "sources": ["a", "b"],
                                     "operator": "and"}]}
        t.claim_order, t.hyp_id, t.relations = ["H", "w", "a", "b"], "H", {}
        t.annotations = {"w": "the deed was void", "a": "A", "b": "B"}
        t.after_whole = d.after_whole
        t.glossary_now = lambda: dict(t.annotations)
        t.try_ = lambda _desc, fn: fn()

        def reannotate(nid, fb, *_a, **_k):
            seen[nid] = fb
            return rewrite.get(nid, t.annotations[nid])
        t.reannotate = reannotate
        t.repair_claims(flagged)
        return seen

    seen = repaired({"w": whole, "a": part}, {})          # the whole's rewrite failed
    assert "NEW wording" not in seen["a"] and "do not fit the definition" in seen["a"]
    seen = repaired({"w": whole, "a": part}, {"w": "the deed was annulled"})
    assert seen["a"] == part                              # the whole did change
