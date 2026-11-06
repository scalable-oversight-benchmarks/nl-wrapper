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
            "clauses": [{"words": ["overwhelmingly"]}], **f}


# ── band and necessity words: every text family ────────────────────────────
def test_band_words_route_each_text_family_to_its_own_rewrite():
    d = _view()
    (rel,) = route_band_words(d, _band_finding("relation", source="s", target="t"))
    assert rel[0] == ("reason", ("s", "t")) and "MUST-READ" in rel[2]
    (gate,) = route_band_words(d, _band_finding("gate_text", gate="g", source="s",
                                                target="t"))
    assert gate[0] == ("gate_text", ("g", "s", "t"))
    assert "while the gate holds the cause" in gate[2]
    assert C.factor_phrase(1.0, 1.0, "the outcome") in gate[2]
    (ev,) = route_band_words(d, _band_finding("evidence", node="s"))
    assert ev[0] == ("evidence", "s") and "effect sentence" in ev[2]
    (bl,) = route_band_words(d, _band_finding("blurb", node="t"))
    assert bl[0] == ("blurb", "t") and "likelihood word(s)" in bl[2]


def test_band_words_route_nothing_for_an_item_that_is_not_the_runs():
    d = _view(claims={"t": "c1"})               # s and g are not claims of this run
    assert route_band_words(d, _band_finding("relation", source="s", target="t")) == []
    assert route_band_words(d, _band_finding("gate_text", gate="g", source="s",
                                             target="t")) == []
    assert route_band_words(d, _band_finding("evidence", node="s")) == []
    assert route_band_words(d, _band_finding("unknown_family")) == []


def test_necessity_words_route_each_text_family():
    d = _view()
    f = {"check": "necessity_words", "note": "n", "clauses": [{"words": ["guarantees"]}]}
    (rel,) = route_necessity_words(d, {**f, "item": "relation", "source": "s", "target": "t"})
    assert rel[0] == ("reason", ("s", "t")) and "near-certainty" in rel[2]
    (gate,) = route_necessity_words(d, {**f, "item": "gate_text", "gate": "g",
                                        "source": "s", "target": "t"})
    assert gate[0] == ("gate_text", ("g", "s", "t"))
    (ev,) = route_necessity_words(d, {**f, "item": "evidence", "node": "s"})
    assert ev[0] == ("evidence", "s")
    assert route_necessity_words(d, {**f, "item": "blurb", "node": "s"}) == []


# ── claim routes ───────────────────────────────────────────────────────────
def test_a_duplicate_claim_is_rewritten_naming_the_claim_it_repeats():
    d = _view()
    (item,) = route_duplicate(d, {"node": "s", "same_as": "t"})
    assert item[0] == ("prop", "s") and "the ferry ran late" in item[2]
    assert route_duplicate(d, {"node": "H", "same_as": "t"}) == []


def test_a_claim_that_builds_in_an_inference_states_the_fact_alone():
    (item,) = route_claim_inference(_view(), {"node": "t", "phrase": "a sign of"})
    assert item[:2] == (("prop", "t"), "claim_inference") and "'a sign of'" in item[2]


def test_shared_wording_rewrites_the_claim_repair_pick_picks():
    f = {"nodes": ["s", "t"], "kind": "shared_wording", "phrase": "the old weir"}
    d = _view(conflict_hints={}, planned={})
    (item,) = route_prop_variety(d, f)
    assert item[0] == ("prop", "t")             # the fake's pick: the later id
    assert "the weir stood open" in item[2]     # the other claim, quoted


# ── fix builders ───────────────────────────────────────────────────────────
def test_a_link_consistency_conflict_is_one_fix_with_two_alternatives():
    d = _view(relations={("s", "t"): "acct s", ("g", "t"): "acct g"},
              emap={("s", "t"): {"up": 3.0, "down": 0.5}, ("g", "t"): {"up": 1.5, "down": 0.8}},
              narr={("s", "t"): "s", ("g", "t"): "g"})
    f = {"check": "link_consistency_gate", "target": "t",
         "conflicts": [{"pair": ["s", "g"], "fact": "the sluice's state", "note": "n"}]}
    (fx,) = fixes_of(d, "link_consistency", route_link_consistency, f)
    assert fx.fid == "link_consistency:t:g|s"
    assert {o[0][0] for o in fx.options} == {("reason", ("s", "t")), ("reason", ("g", "t"))}
    assert len(fx.options) == 2                 # one account rewritten, never both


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


def test_a_link_with_no_narrating_claim_of_the_run_offers_no_rewrite():
    d = _view(relations={("s", "t"): "acct s"}, narr={("s", "t"): "s"},
              emap={("s", "t"): {"up": 3.0, "down": 0.5}, ("g", "t"): {"up": 1.5, "down": 0.8}})
    f = {"check": "link_consistency_gate", "target": "t",
         "conflicts": [{"pair": ["s", "g"], "fact": "f", "note": "n"}]}
    (fx,) = fixes_of(d, "link_consistency", route_link_consistency, f)
    assert [o[0][0] for o in fx.options] == [("reason", ("s", "t"))]
