"""The interactive viewer, read straight off the decorated document: text from
its names, descriptions and `metadata.decorations`, numbers from pf through
the adapter. Needs the probability-flow 1.x package (skips otherwise)."""
import json
from pathlib import Path

import pytest

pf = pytest.importorskip("probability_flow")
if not hasattr(pf, "CausalGraph"):
    pytest.skip("probability-flow 1.x (causal-graph) not on the path", allow_module_level=True)

from _cg_fixture import build, ids  # noqa: E402

from nl_wrapper import cg_viewer, pipeline  # noqa: E402
from nl_wrapper.client import LLMClient  # noqa: E402

SHOWCASE = Path(__file__).resolve().parent.parent / "examples" / "showcase-20.causal-graph.json"


@pytest.fixture(scope="module")
def decorated():
    """(input graph ids, decorated document text) from a mock run."""
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None)
    return ids(g), res["document"]


def _data(page):
    return json.loads(page.split("const DATA = ", 1)[1].split(";</script>", 1)[0])


def _counts(doc):
    """(claims, causal edges, gates, constitutive links, evidence nodes)."""
    v = doc["variables"]
    evidence = [x for x in v if "evidence_for" in x]
    gates = [(c["variable"], gt["source"]) for c in doc["cpds"]
             for gt in c["cpd"].get("gates", [])]
    gate_edges = {(s, t) for t, s in gates}
    ev_ids = {x["id"] for x in evidence}
    causal = [e for e in doc["edges"] if e.get("kind") != "constitutive"
              and e["target"] not in ev_ids and (e["source"], e["target"]) not in gate_edges]
    conj = [e for e in doc["edges"] if e.get("kind") == "constitutive"]
    return len(v) - len(evidence), len(causal), len(gates), len(conj), len(evidence)


def test_panel_text_comes_from_the_document(decorated):
    i, text = decorated
    doc = json.loads(text)
    data = cg_viewer.prepare(text)
    assert not data["skeleton_only"]
    V = {v["id"]: v for v in doc["variables"]}
    E = {(e["source"], e["target"]): e for e in doc["edges"]}
    dec = lambda x: x["metadata"]["decorations"]                       # noqa: E731
    for nid, n in data["nodes"].items():                             # claims
        v = V[nid]
        assert n["proposition"] == v["name"] and n["description"] == v["description"]
        assert n["decorations"] == dec(v)               # numeric / template / fuzzy
        assert (n["template"], n["blurb"], n["numeric"]) == (
            dec(v)["template"], dec(v)["fuzzy"], dec(v)["numeric"])
    for e in data["edges"].values():                                 # causal
        de = E[(e["source"], e["target"])]
        assert e["relation"] == dec(de)["fuzzy"] and e["description"] == de["description"]
        assert e["decorations"] == dec(de)
        assert e["template"] == dec(de)["template"] and e["up"] > 1 > e["down"]
    (key, gate), = data["gates"].items()                             # gate: its own edge
    de = E[(i["G"], i["H"])]
    assert key == f"{i['G']}|{i['A']}->{i['H']}" and gate["effect"] == "removed"
    assert gate["reason"] == dec(de)["fuzzy"] and gate["template"] == dec(de)["template"]
    assert gate["decorations"] == dec(de)
    assert data["edges"][gate["edge"]]["gate"] == key
    assert data["nodes"][i["G"]]["gates"] == [key] and data["nodes"][i["A"]]["gated"] == [key]
    for c in data["conj"].values():                                  # constitutive
        de = E[(c["source"], c["target"])]
        assert c["operator"] == "and" and c["reason"] == dec(de)["fuzzy"]
    assert sorted(data["nodes"][i["B"]]["constituents"]) == sorted([i["C"], i["D"]])
    for evid, ev in data["evidence"].items():                        # evidence
        de = E[(ev["claim"], evid)]
        assert ev["observation"] == V[evid]["name"]                  # the VE node's name
        assert ev["reason"] == dec(de)["fuzzy"] and ev["numeric"] == dec(de)["numeric"]
        assert ev["decorations"] == dec(de)
        assert ev["lr_plus"] == pytest.approx(3.0) and ev["observed"] is True
        assert data["nodes"][ev["claim"]]["evidence"] == evid
    assert len(data["evidence"]) == len(data["nodes"]) - 1           # H carries none


def test_layered_picture_has_a_hit_area_per_item(decorated, tmp_path):
    _, text = decorated
    n_claims, n_causal, n_gates, n_conj, n_ev = _counts(json.loads(text))
    page = cg_viewer.write_viewer(text, tmp_path / "v.html", layout_name="layered").read_text()
    assert 'class="wrap "' in page
    assert page.count('id="hit:node:') == n_claims
    assert page.count('id="hit:edge:') == page.count('id="badge:hit:edge:') == n_causal
    assert page.count('id="hit:gate:') == n_gates
    assert page.count('id="hit:conj:') == n_conj
    assert page.count('id="hit:ev:') == n_ev
    assert "const DATA" in page and "<script" in page


def test_tree_picture_carries_every_hit_area(decorated, tmp_path):
    """pf's tree picture is the default left panel: matplotlib SVG
    (wrap.mpl) with one hit area per item, on the viewer's ids."""
    pytest.importorskip("matplotlib")
    i, text = decorated
    n_claims, n_causal, n_gates, n_conj, n_ev = _counts(json.loads(text))
    page = cg_viewer.write_viewer(text, tmp_path / "t.html").read_text()
    assert 'class="wrap mpl"' in page
    assert page.count('id="hit:node:') == n_claims
    assert page.count('id="hit:edge:') == n_causal
    assert page.count('id="hit:ev:') == n_ev
    assert page.count('id="hit:gate:') == n_gates
    assert page.count('id="hit:conj:') == n_conj
    assert f'id="hit:node:{i["H"]}"' in page and f'id="hit:gate:{i["G"]}|' in page


def test_layout_is_layered_causes_above_effects(decorated):
    i, text = decorated
    data = cg_viewer.prepare(text)
    pos, w, h = cg_viewer.layout(data)
    y = {k: pos[i[k]][1] for k in ("A", "B", "H", "E", "C")}
    assert y["A"] < y["H"] < y["E"]               # cause, hypothesis, effect
    assert y["C"] < y["B"] < y["H"]               # part above its definitional whole
    evid = data["nodes"][i["A"]]["evidence"]
    assert pos[evid][0] > pos[i["A"]][0]          # evidence beside its claim
    assert w > 0 and h > 0


def test_layouts_and_inputs_refused(decorated, tmp_path):
    _, text = decorated
    with pytest.raises(ValueError, match="radial"):
        cg_viewer.write_viewer(text, tmp_path / "x.html", layout_name="radial")
    with pytest.raises(ValueError, match="layout"):
        cg_viewer.write_viewer(text, tmp_path / "x.html", layout_name="spiral")
    with pytest.raises(ValueError, match="causal-graph"):
        cg_viewer.write_viewer({"nodes": [], "edges": []}, tmp_path / "x.html")


def test_reads_an_output_folder(decorated, tmp_path):
    """A folder is read through its decorated document — the current name,
    or the one earlier runs used."""
    _, text = decorated
    for name in ("decorated-causal-graph.json", "decorated.causal-graph.json"):
        folder = tmp_path / name.split(".")[0].replace("-", "_")
        folder.mkdir()
        (folder / name).write_text(text)
        page = cg_viewer.write_viewer(folder, folder / "viewer.html",
                                      layout_name="layered").read_text()
        assert not _data(page)["skeleton_only"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        cg_viewer.write_viewer(empty, tmp_path / "x.html")


def test_undecorated_document_renders_as_skeleton(tmp_path):
    out = cg_viewer.write_viewer(str(SHOWCASE), tmp_path / "s.html")   # dispatches by `format`
    page = out.read_text()
    assert "SKELETON" in page and page.count('id="hit:node:') == 20
    assert page.count('id="hit:ev:') == 19 and page.count('id="hit:gate:') == 3   # H: none
    assert page.count('id="hit:conj:') == 4
    data = _data(page)
    assert data["nodes"]["H"]["proposition"].startswith("H —")        # placeholder name
    assert data["nodes"]["H"]["blurb"] is None
    assert "Taking" in data["edges"]["e1"]["template"]                # numbers → template
    assert 0 < data["beliefs_none"]["H"] < 1                            # pf posteriors


def test_beliefs_follow_the_documents_observations(decorated, tmp_path):
    i, text = decorated
    data = _data(cg_viewer.write_viewer(text, tmp_path / "v.html").read_text())
    hyp = i["H"]
    assert data["hypothesis"] == hyp
    assert 0 < data["beliefs"][hyp] < 1 and 0 < data["beliefs_none"][hyp] < 1
    # every report on file is written observed positive: the two belief sets differ
    assert all(ev["observed"] is True for ev in data["evidence"].values())
    assert data["beliefs"] != data["beliefs_none"]


def test_panel_has_numbers_and_decorations(decorated, tmp_path):
    """Two tabs: Numbers (the numbers the text must land) and Decorations
    (the item's metadata.decorations, one field at a time)."""
    _, text = decorated
    page = cg_viewer.write_viewer(text, tmp_path / "p.html", layout_name="layered").read_text()
    assert "numbers:'Numbers',decorations:'Decorations'" in page
    for field in ("numeric:['Numeric'", "template:['Template'", "fuzzy:['Fuzzy'"):
        assert field in page
    assert "parts:" not in page and "Numeric (judge)" not in page
    data = _data(page)
    assert all(set(x["decorations"]) == {"numeric", "template", "fuzzy"}
               for items in ("nodes", "edges", "gates", "evidence", "conj")
               for x in data[items].values())


def test_skeleton_decorations_are_computed_and_fuzzy_is_empty(tmp_path):
    data = _data(cg_viewer.write_viewer(str(SHOWCASE), tmp_path / "s.html").read_text())
    d = data["edges"]["e1"]["decorations"]
    assert d["template"].startswith("Taking") and "multiplied by" in d["numeric"]
    assert d["fuzzy"] is None and data["skeleton_only"]


def test_every_panel_is_rebuilt_on_each_render():
    """Regression (2026-10-14): the evidence, gate and constituent panels
    built their views once at selection, so the Decorations field buttons
    (Numeric / Template / Fuzzy) re-rendered stale content. Every show*
    function must hand render() views built at render time."""
    js = cg_viewer.JS
    assert "views, ''" not in js                  # a views object built once
    for item in ("g", "v", "c"):                  # gate, evidence, constituent
        assert f"views(), '', {item})" in js
    assert "nodeViews(nid), nodeConnections(nid)" in js
    assert "edgeViews(eid), edgeConnections(eid)" in js


def test_unresolved_issues_show_in_the_viewer(decorated, tmp_path):
    """An item's metadata.unresolved reaches the panel data, the picker is
    flagged and the header counts flagged items; clean items carry an empty
    list."""
    i, text = decorated
    doc = json.loads(text)
    claim = next(v for v in doc["variables"] if v["id"] == i["A"])
    claim["metadata"]["unresolved"] = ["credence_gate (magnitude): reads as likely"]
    edge = next(e for e in doc["edges"] if (e["source"], e["target"]) == (i["B"], i["H"]))
    edge["metadata"]["unresolved"] = ["edge_gate (magnitude): far", "inference_language: x"]
    page = cg_viewer.write_viewer(doc, tmp_path / "u.html", layout_name="layered").read_text()
    data = _data(page)
    assert data["nodes"][i["A"]]["unresolved"] == ["credence_gate (magnitude): reads as likely"]
    eid = next(k for k, e in data["edges"].items()
               if (e["source"], e["target"]) == (i["B"], i["H"]))
    assert len(data["edges"][eid]["unresolved"]) == 2
    assert data["nodes"][i["H"]]["unresolved"] == []
    assert "⚠ 2 item(s) with unresolved QC issues" in page
    assert "function unresolvedBox(x)" in cg_viewer.JS
