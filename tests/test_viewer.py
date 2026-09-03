"""The interactive viewer: the package render as SVG with a clickable hit
area per node and per edge, inlined into one HTML page. Offline (matplotlib
Agg), on the example graph without decorations and on a decorated legacy
graph."""
import json
from pathlib import Path

from nl_wrapper import viewer

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


def test_viewer_has_a_hit_area_per_node_and_edge(tmp_path):
    out = viewer.write_viewer(GRAPH, tmp_path / "v.html", title="t")
    page = out.read_text()
    assert page.count('id="hit:node:') == len(GRAPH["nodes"])
    assert page.count('id="hit:edge:') == len(GRAPH["edges"])
    # every edge id badge is present and the page is self-contained
    for e in GRAPH["edges"]:
        assert f'id="badge:hit:edge:{e["id"]}"' in page
    assert "<script" in page and "const DATA" in page
    # the undercutter link gets its own hit area
    assert page.count('id="hit:undercut:') == sum(
        1 for e in GRAPH["edges"] if e.get("undercutter_id"))


def test_viewer_carries_decorated_text():
    g = json.loads(json.dumps(GRAPH))
    for n in g["nodes"]:
        n["proposition"] = f"claim {n['id']} holds in the story"
        n["prior_reason"] = f"a registry attests {n['id']}"
    for e in g["edges"]:
        e["lr_reason"] = f"because {e['id']}. That said, maybe not."
    legacy, ninfo, einfo, stem, hyp, sem = viewer.prepare(g, "x")
    assert ninfo["node-1"]["proposition"] == "claim node-1 holds in the story"
    assert ninfo["node-1"]["blurb"].startswith("a registry")
    e0 = next(e for e in g["edges"] if e.get("etype") != "strict")
    assert einfo[e0["id"]]["relation"].startswith("because")
    # no `semantics` key on the graph -> the engine's ("odds") reading
    assert sem == "odds"
    assert "the odds that" in einfo[e0["id"]]["effect"]
    # a graph decorated under the legacy wording carries its key
    g["semantics"] = "lr"
    *_, sem2 = viewer.prepare(g, "x")
    assert sem2 == "lr"
    _, _, einfo2, _, _, _ = viewer.prepare(g, "x")
    assert "more likely to occur" in einfo2[e0["id"]]["effect"]
