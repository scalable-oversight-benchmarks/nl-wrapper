"""The link-ranking judge (nl_wrapper.ranking) and its measurement tool
(tools/measure_ranking.py): sets, prompts, scoring, an offline run.
Needs the probability-flow 1.x package for the document tests."""
import sys
from pathlib import Path

import pytest

from nl_wrapper import ranking

TOOLS = Path(__file__).resolve().parent.parent / "tools"


def _read():
    """A minimal decorated.read-shaped record: claim T with three causes
    (a 2.0 b, b 1.2 b, c 1.0 b) and claim a with one outcome."""
    nodes = {k: {"proposition": f"Claim {k} holds", "in": [], "out": []}
             for k in ("t", "a", "b", "c")}
    edges = {}
    for eid, s, up, down in (("e1", "a", 2.0, 0.5), ("e2", "b", 0.66, 1.52),
                             ("e3", "c", 1.41, 0.71)):
        edges[eid] = {"source": s, "target": "t", "up": up, "down": down,
                      "relation": f"Should the cause hold, {s} acts."}
        nodes[s]["out"].append(eid)
        nodes["t"]["in"].append(eid)
    return {"nodes": nodes, "edges": edges}


def test_sets_rank_by_separation_either_direction():
    (rs,) = ranking.ranking_sets(_read())
    assert (rs["node"], rs["side"]) == ("t", "causes")
    assert [lk["other"] for lk in rs["links"]] == ["a", "b", "c"]   # inhibit b counts
    gaps = {(a, b): round(g, 2) for a, b, g in rs["pairs"]}
    assert gaps[("e1", "e3")] == pytest.approx(1.0, abs=0.02)
    assert gaps[("e2", "e3")] < ranking.MIN_GAP_BITS                 # reported, not scored


def test_no_set_without_a_scored_pair():
    r = _read()
    r["edges"]["e1"].update(up=1.45, down=0.70)
    r["edges"]["e2"].update(up=0.69, down=1.45)
    assert ranking.ranking_sets(r) == []


def test_votes_rotate_the_shown_order():
    r = _read()
    (rs,) = ranking.ranking_sets(r)
    firsts = {ranking.ranking_user(rs, r, "claims", vote=v)[1]["A"] for v in range(3)}
    assert firsts == {"e1", "e2", "e3"}


def test_modes_show_what_they_name():
    r = _read()
    (rs,) = ranking.ranking_sets(r)
    claims, _ = ranking.ranking_user(rs, r, "claims")
    text, _ = ranking.ranking_user(rs, r, "text")
    tmpl, _ = ranking.ranking_user(rs, r, "template")
    assert "Account on file" not in claims and "Should the cause hold" in text
    assert "Taking" in tmpl and "Should the cause hold" not in tmpl
    assert "possible causes" in claims


def test_score_counts_inversions_on_scored_pairs_only():
    r = _read()
    (rs,) = ranking.ranking_sets(r)
    _, labels = ranking.ranking_user(rs, r, "claims")
    lab = {e: k for k, e in labels.items()}
    right = ranking.score(rs, [lab["e1"], lab["e2"], lab["e3"]], labels)
    assert (right["scored"], right["inverted"]) == (2, 0)
    wrong = ranking.score(rs, [lab["e3"], lab["e1"], lab["e2"]], labels)
    assert wrong["inverted"] == 1               # e1 below e3; e2 below e3 is unscored
    assert [p for p in wrong["pairs"] if p["inverted"]] == [
        p for p in wrong["pairs"] if (p["stronger"], p["weaker"]) in
        {("e1", "e3"), ("e2", "e3")}]
    assert ranking.score(rs, [lab["e1"], lab["e2"]], labels) is None   # a label missing
    assert ranking.score(rs, ["a.", "b", "c"], labels) is not None     # loose labels read


def test_tool_runs_offline_with_an_oracle(tmp_path):
    pf = pytest.importorskip("probability_flow")
    if not hasattr(pf, "CausalGraph"):
        pytest.skip("probability-flow 1.x not on the path")
    from _cg_fixture import build

    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=pipeline.oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None)
    path = tmp_path / "decorated-causal-graph.json"
    path.write_text(res["document"])
    sys.path.insert(0, str(TOOLS))
    import measure_ranking
    report = measure_ranking.main(["--document", str(tmp_path), "--mock", "--votes", "2",
                                   "-o", str(tmp_path / "out")])
    if report.get("planned_calls") == 0:
        pytest.skip("fixture has no claim with a scored pair")
    for m in ranking.MODES:
        r = report["summary"]["modes"][m]
        assert r["unusable"] == 0 and r["inverted"] == 0 and r["scored_pair_votes"] > 0
    assert (tmp_path / "out" / "ranking_summary.md").is_file()
