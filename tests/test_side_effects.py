"""Side effects: outcomes hanging off cause-side claims that are effects of
neither the hypothesis nor an undercutter (pf 1.3's generator grows them
freely — the first generated graph crashed chunking with an unowned node).
They are effect-side nodes: chunked in their own cone grown away from the
cause they hang off, narrated at their own call, in the strand of that
cause. Hand-made legacy graph; no probability-flow needed."""
from nl_wrapper import annotate, chunking, pf_core


def _graph():
    """H <- A <- R;  A -> S <- W (S: a side effect of A, W its co-cause
    root);  S -> S2 (a deeper side effect);  H -> E;  B -> H."""
    def node(i, ntype="ordinary"):
        return {"id": i, "label": i, "ntype": ntype, "prior": 0.5, "desc": ""}

    def edge(i, s, t, lr=4.0):
        return {"id": f"e{i}", "source": s, "target": t, "etype": "defeas",
                "lr": lr, "up": 2.0, "down": 0.5, "label": ""}

    nodes = [node("H", "hypothesis"), node("A", "conclusion"), node("R"),
             node("S", "conclusion"), node("W"), node("S2", "conclusion"),
             node("E", "conclusion"), node("B")]
    edges = [edge(1, "A", "H"), edge(2, "R", "A"), edge(3, "A", "S"),
             edge(4, "W", "S"), edge(5, "S", "S2"), edge(6, "H", "E"),
             edge(7, "B", "H")]
    return {"nodes": nodes, "edges": edges, "conjunctions": []}


def test_side_effects_are_effect_side_nodes_with_their_own_cone():
    g = _graph()
    assert pf_core.cause_core(g) == {"H", "A", "R", "B"}
    assert pf_core.side_effects(g) == {"S", "S2"}          # W is a co-cause root
    assert pf_core.effect_side(g) == {"E", "S", "S2"}
    ((anchor, cone),) = pf_core.side_effect_cones(g)
    assert anchor == "A" and cone == {"S", "S2", "W"}
    narr = chunking.narrators(g)
    assert narr[("A", "S")] == "S" and narr[("W", "S")] == "S"   # narrated at the effect
    assert narr[("S", "S2")] == "S2" and narr[("A", "H")] == "A"


def test_chunking_owns_every_node_and_strands_follow_the_cause():
    g = _graph()
    hyp, chunks = chunking.chunk_graph(g)
    owned = [n for c in chunks for n in c["own"]]
    assert sorted(owned) == sorted(n["id"] for n in g["nodes"])    # no orphan
    assert len(owned) == len(set(owned))
    side_chunk = next(c for c in chunks if "S" in c["own"])
    assert side_chunk["side"] == "down" and side_chunk["kind"] == "main"
    assert {"S", "S2", "W"} <= set(side_chunk["own"])
    assert "A" in side_chunk["targets"]              # written against its cause
    branches = chunking.top_level_branches(g)
    a_branch = next(b for b in branches if "A" in b["cone"])
    assert {"S", "S2", "W"} <= a_branch["cone"]      # the strand of the cause


def test_side_effect_node_line_says_it_is_not_an_effect_of_the_hypothesis():
    g = _graph()
    geo = annotate._Geometry(g)
    chunk = {"id": "c", "kind": "main", "own": ["S", "S2", "W"], "conjunctions": []}
    text = "\n".join(annotate._neighbourhood_lines(
        g, chunk, "S", {"H": 1, "A": 1, "R": 1, "B": 1}, geo))
    assert "NOT an effect of the hypothesis" in text
    assert "it is an EFFECT of A" in text and "it is an EFFECT of W" in text
    e_text = "\n".join(annotate._neighbourhood_lines(
        g, {"id": "d", "kind": "main", "own": ["E"], "conjunctions": []}, "E",
        {"H": 1}, geo))
    assert "BELOW the hypothesis" in e_text
