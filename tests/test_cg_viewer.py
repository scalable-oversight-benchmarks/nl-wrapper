# ruff: noqa: E501 — hand-made gold with long text fields
"""The interactive viewer for probability-flow 1.2 decorations. The
hand-made gold below needs no pf at all (beliefs are a convenience that
degrade to nothing), so this file runs under either package generation;
the last test builds a real decoration and needs pf 1.2."""
import json
import math

import pytest

from nl_wrapper import cg_viewer, viewer

GOLD = {
    "schema": "causal-graph", "topology": "radial", "semantics": "factors",
    "hypothesis": "h",
    "nodes": [
        {"id": "a", "ntype": "ordinary", "kind": "root", "prior": 0.3,
         "proposition": "A holds", "fuzzy": "“A holds”: going in, likely.",
         "prior_reason": "“A holds”: going in, this is unlikely.",
         "prior_template": "Before anything else in the case is revealed, the claim “A holds” is unlikely to be true."},
        {"id": "g", "ntype": "ordinary", "kind": "root", "prior": 0.2,
         "proposition": "G holds", "fuzzy": "g fuzzy"},
        {"id": "c", "ntype": "ordinary", "kind": "root", "prior": 0.6, "proposition": "C part"},
        {"id": "d", "ntype": "ordinary", "kind": "root", "prior": 0.4, "proposition": "D part"},
        {"id": "b", "ntype": "conclusion", "kind": "definitional", "operator": "and",
         "prior": 0.24, "proposition": "B whole", "fuzzy": "b fuzzy"},
        {"id": "h", "ntype": "hypothesis", "kind": "additive", "prior": 0.42,
         "proposition": "H is the question", "fuzzy": "“H is the question”: even. The question in dispute…"},
        {"id": "e", "ntype": "conclusion", "kind": "additive", "prior": 0.17,
         "proposition": "E effect", "fuzzy": "e fuzzy"},
    ],
    "edges": [
        {"id": "e1", "source": "a", "target": "h", "etype": "defeas", "lr": 8.0,
         "up": 4.7568, "down": 0.5946, "gate_id": "g",
         "gate": {"node": "g", "up": 1.0, "down": 1.0, "effect": "removed"},
         "proposition": "“A holds” makes “H is the question” more likely.",
         "fuzzy": "Should the cause hold, odds climb. Should it not, odds sink. Overall, …",
         "lr_reason": "Should the cause hold, odds climb. Should it not, odds sink.",
         "lr_template": "Taking “A holds”: …"},
        {"id": "e2", "source": "b", "target": "h", "etype": "defeas", "lr": 4.0,
         "up": 2.0, "down": 0.5, "proposition": "p", "fuzzy": "f", "lr_reason": "r",
         "lr_template": "t"},
        {"id": "e3", "source": "h", "target": "e", "etype": "defeas", "lr": 16.0,
         "up": 4.0, "down": 0.25, "proposition": "p", "fuzzy": "f", "lr_reason": "r",
         "lr_template": "t"},
    ],
    "gates": [{"node": "g", "source": "a", "target": "h", "up": 1.0, "down": 1.0,
               "effect": "removed", "weight_gated": 0.0,
               "gate_template": "While g holds, …", "gate_reason": "Should the cause hold, nothing. Should it not, nothing.",
               "fuzzy": "gate fuzzy"}],
    "conjunctions": [{"target": "b", "sources": ["c", "d"], "operator": "and", "leak": 0.0,
                      "parts": {"c": {"template": "ct", "reason": "cr", "fuzzy": "cf"},
                                "d": {"template": "dt", "reason": "dr", "fuzzy": "df"}}}],
    "evidence": {
        "a": {"id": "a:report", "label": "report", "p_if": 0.9, "p_if_not": 0.3,
              "lr_plus": 3.0, "observed": None, "states": [False, True],
              "rows": [[0.7, 0.3], [0.1, 0.9]], "observation": "A ledger entry.",
              "fuzzy": "A ledger entry. Were the claim true, …", "observation_reason": "A ledger entry. Were …",
              "observation_template": "Were “A holds” true, such a report would be very likely; were it false, it would be unlikely."},
        "e": {"id": "e:report", "label": "report", "p_if": 0.9, "p_if_not": 0.3,
              "lr_plus": 3.0, "observed": True, "states": [False, True],
              "rows": [[0.7, 0.3], [0.1, 0.9]], "observation": "E was logged.",
              "fuzzy": "E was logged. Were …"},
    },
}


def test_hit_areas_for_every_item(tmp_path):
    out = cg_viewer.write_viewer(GOLD, tmp_path / "v.html", title="t")
    page = out.read_text()
    assert page.count('id="hit:node:') == len(GOLD["nodes"])
    assert page.count('id="hit:edge:') == len(GOLD["edges"])
    assert page.count('id="badge:hit:edge:') == len(GOLD["edges"])
    assert page.count('id="hit:gate:') == 1
    assert page.count('id="hit:conj:') == 2
    assert page.count('id="hit:ev:') == 2
    assert "const DATA" in page and "<script" in page
    data = json.loads(page.split("const DATA = ", 1)[1].split(";</script>", 1)[0])
    assert data["edges"]["e1"]["gate"] == "g|a->h"
    assert data["gates"]["g|a->h"]["edge"] == "e1" and data["gates"]["g|a->h"]["effect"] == "removed"
    assert data["nodes"]["g"]["gates"] == ["g|a->h"] and data["nodes"]["a"]["gated"] == ["g|a->h"]
    assert data["nodes"]["b"]["constituents"] == ["c", "d"] and data["nodes"]["c"]["parts_of"] == ["b"]
    assert data["nodes"]["a"]["evidence"] == "a:report"
    assert data["evidence"]["e:report"]["observed"] is True
    assert "promotes h" in data["edges"]["e1"]["effect"]
    assert data["beliefs"] == {}                  # no document: no beliefs, no crash


def test_radial_layout_rings_and_sectors():
    """The ported 0.x radial layout: hypothesis at the origin, causes ringed
    by longest path into it, effects in the bottom arc, a gate node on its
    modulated source's ring, evidence just outside its claim."""
    from nl_wrapper import cg_radial
    pos, meta = cg_radial.radial_positions(GOLD)
    assert pos["h"] == (0.0, 0.0) and meta["target"] == "h"
    r = {n: math.hypot(*pos[n]) for n in pos}
    assert r["a"] == pytest.approx(2.9, abs=1e-6)            # ring 1
    assert r["b"] == pytest.approx(2.9, abs=1e-6)
    assert r["c"] == pytest.approx(5.8, abs=1e-6)            # a part: ring 2
    assert r["g"] == pytest.approx(r["a"], abs=1e-6)          # the gate rings with its source
    assert "e" in meta["effect"] and pos["e"][1] < 0          # effects hang below
    assert r["e"] == pytest.approx(2.9, abs=1e-6)
    # evidence is a chip on its claim, not a laid-out node
    assert "a:report" not in pos and "e:report" not in pos
    from nl_wrapper import cg_radial as _r
    assert _r.evidence_chip(GOLD["evidence"]["a"], None) == ("○", _r._CHIP_IDLE)
    txt, col = _r.evidence_chip(GOLD["evidence"]["e"], True)     # LR+ 3 → +1.6 bits
    assert txt == "▲ 1.6 b" and col == _r._CHIP_TRUE
    txt, col = _r.evidence_chip(GOLD["evidence"]["e"], False)    # (0.1/0.7) → down
    assert txt.startswith("▼") and col == _r._CHIP_FALSE
    # gate's layout link exists only for a gate without an edge of its own
    assert any(ln.get("gate_only") for ln in meta["links"])
    # the gate joins its source's group
    assert any({"a", "g"} <= set(g) for g in meta["groups"])


def test_radial_svg_hit_areas_and_gate_lands_on_arc(tmp_path):
    out = cg_viewer.write_viewer(GOLD, tmp_path / "r.html", title="t")   # radial default
    page = out.read_text()
    assert page.count('id="hit:node:') == len(GOLD["nodes"])
    assert page.count('id="hit:edge:') == len(GOLD["edges"])
    assert page.count('id="badge:hit:edge:') == len(GOLD["edges"])
    assert page.count('id="hit:gate:') == 1 and page.count('id="hit:conj:') == 2
    assert page.count('id="hit:ev:') == 2
    assert 'class="wrap mpl"' in page                         # the ported matplotlib picture
    assert "or=8" in page and "&amp;" in page                 # edge labels, constitutive "&"
    # the plain-SVG fallback (no matplotlib) draws the same hit areas with bowed paths
    from nl_wrapper import cg_radial
    pos, meta = cg_radial.radial_positions(GOLD)
    svg, _ = cg_radial.render_svg(GOLD, cg_viewer.prepare(GOLD), pos, meta)
    assert svg.count('id="hit:node:') == len(GOLD["nodes"]) and " Q" in svg
    layered = cg_viewer.write_viewer(GOLD, tmp_path / "l.html", layout_name="layered")
    assert layered.read_text().count('id="hit:node:') == len(GOLD["nodes"])
    with pytest.raises(ValueError, match="layout"):
        cg_viewer.write_viewer(GOLD, tmp_path / "x.html", layout_name="spiral")


def test_layout_is_layered_causes_above_effects():
    pos, w, h = cg_viewer.layout(GOLD)
    y = {n: pos[n][1] for n in ("a", "b", "h", "e", "c")}
    assert y["a"] < y["h"] < y["e"]               # cause, hypothesis, effect
    assert y["c"] < y["b"] < y["h"]               # part above its definitional whole
    assert pos["a:report"][0] > pos["a"][0]       # evidence beside its claim
    assert w > 0 and h > 0


def test_viewer_dispatches_on_schema(tmp_path):
    out = viewer.write_viewer(GOLD, tmp_path / "d.html", title="t")
    assert 'id="hit:gate:' in out.read_text()
    with pytest.raises(ValueError, match="causal-graph"):
        cg_viewer.write_viewer({"nodes": [], "edges": []}, tmp_path / "x.html")


def test_undecorated_document_renders_as_skeleton(tmp_path):
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("needs probability-flow 1.2")
    from pathlib import Path
    doc = Path(__file__).resolve().parent.parent / "examples" / "showcase-20.causal-graph.json"
    out = viewer.write_viewer(str(doc), tmp_path / "s.html")      # dispatches by `format`
    page = out.read_text()
    assert "SKELETON" in page and page.count('id="hit:node:') == 20
    assert page.count('id="hit:ev:') == 19 and page.count('id="hit:gate:') == 3   # H: none
    assert page.count('id="hit:conj:') == 4
    data = json.loads(page.split("const DATA = ", 1)[1].split(";</script>", 1)[0])
    assert data["nodes"]["H"]["proposition"].startswith("H —")        # placeholder name
    assert "Taking" in data["edges"]["e1"]["template"]                # numbers → template
    assert 0 < data["beliefs_none"]["H"] < 1                            # pf posteriors


def test_real_decoration_viewer_has_beliefs(tmp_path):
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("needs probability-flow 1.2")
    from _cg_fixture import build

    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient
    doc = build().to_json()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None)
    out = cg_viewer.write_viewer({"gold": res["gold"], "document": res["document"]},
                                 tmp_path / "v.html")
    data = json.loads(out.read_text().split("const DATA = ", 1)[1].split(";</script>", 1)[0])
    hyp = res["gold"]["hypothesis"]
    assert 0 < data["beliefs"][hyp] < 1 and 0 < data["beliefs_none"][hyp] < 1
    # the fixture observes one evidence node positive: the two belief sets differ
    assert data["beliefs"] != data["beliefs_none"]
    assert len(data["evidence"]) == len(res["gold"]["nodes"]) - 1      # H carries none
    # the gold's `observed` follows the game's rule (every report on file);
    # the viewer's belief columns still come from the DOCUMENT's recorded
    # observations (the fixture records one)
    assert all(ev["observed"] is True for ev in res["gold"]["evidence"].values())
    assert all(ev["observed"] is True for ev in data["evidence"].values())
    assert data["beliefs"] != data["beliefs_none"]
