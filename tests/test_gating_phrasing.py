"""Effect-aware gate phrasing (nl_wrapper.gating): a 1.2 gate node is
written for what its gate DOES (switch off / damp / amplify / reverse the
link), while a 0.x undercutter keeps the legacy hard-gate strings
byte-for-byte. Hand-made legacy skeletons; no probability-flow needed."""
from nl_wrapper import annotate, gating, qc, topic_select


def _skeleton(with_gates=True):
    """H ← A gated by G1 (removed); H ← C gated by G2 (strengthened), G2
    also a cause of H; H → E gated by G3 (reversed)."""
    def node(i, ntype="ordinary"):
        return {"id": i, "label": i, "ntype": ntype, "prior": 0.5, "desc": ""}

    def edge(i, s, t, lr, uc=None, effect=None):
        e = {"id": f"e{i}", "source": s, "target": t, "etype": "defeas",
             "lr": lr, "up": 2.0, "down": 0.5, "label": ""}
        if uc:
            e["undercutter_id"] = uc
            if with_gates:
                e["gate"] = {"node": uc, "up": 1.0, "down": 1.0,
                             "effect": effect}
        return e

    nodes = [node("H", "hypothesis"), node("A"), node("G1"), node("C"),
             node("G2"), node("E", "conclusion"), node("G3")]
    edges = [edge(1, "A", "H", 8.0, "G1", "removed"),
             edge(2, "C", "H", 4.0, "G2", "strengthened"),
             edge(3, "G2", "H", 1.5),
             edge(4, "H", "E", 6.0, "G3", "reversed")]
    g = {"nodes": nodes, "edges": edges, "conjunctions": []}
    if with_gates:
        g["schema"] = "causal-graph"
    return g


def _lines(graph, nid, kind="undercut", own=None, case=None):
    chunk = {"id": "c", "kind": kind, "own": own or [nid], "conjunctions": []}
    geo = annotate._Geometry(graph)
    return "\n".join(annotate._neighbourhood_lines(
        graph, chunk, nid, case or {"H": 1, "A": 1, "C": 1, "E": 1}, geo))


def test_gate_heads_are_written_for_their_effect():
    g = _skeleton()
    g1, g2, g3 = (_lines(g, n) for n in ("G1", "G2", "G3"))
    assert "it GATES edge e1 [A -> H] (removed" in g1 and "SWITCHES" in g1
    assert "it GATES edge e2 [C -> H] (strengthened" in g2 and "AMPLIFIES" in g2
    assert "it GATES edge e4 [H -> E] (reversed" in g3 and "REVERSES" in g3
    for text in (g1, g2, g3):
        assert "UNDERCUTS" not in text and "voids" not in text
        assert "speaks only to HOW the cause's influence" in text
        assert "disjoint from the main case except for the link it gates" in text
    # the side-debate line names what this chunk's gate does
    assert "GATES a causal link elsewhere" in g2 and "strengthens it" in g2
    # a gate with its own weight is also a plain cause of the target
    assert "it is a CAUSE of H (edge e3" in g2


def test_endpoints_see_the_gate_by_its_effect():
    g = _skeleton()
    a = _lines(g, "A", kind="main")
    assert ("the edge e1 [A -> H] is GATED by G1: a separate claim that "
            "switches off this link while it holds") in a
    e = _lines(g, "E", kind="main")          # effect side: E writes H -> E
    assert "is GATED by G3: a separate claim that reverses this link" in e


def test_legacy_undercutter_strings_are_unchanged():
    g = _skeleton(with_gates=False)
    g1 = _lines(g, "G1")
    assert "it UNDERCUTS edge e1 [A -> H]" in g1
    assert "INOPERATIVE" in g1 and "GATES" not in g1
    assert "whose conclusion voids a causal link" in g1
    a = _lines(g, "A", kind="main")
    assert ("is attacked by undercutter G1: a separate claim that voids "
            "this link") in a
    assert gating.phrasing(None) == gating.LEGACY_PHRASING == annotate._UC_PHRASING
    assert gating.mint_header([None]).startswith("NAME THE UNDERCUTTER STRAND")
    assert qc.undercut_gate_system(None) is qc.UNDERCUT_GATE_SYSTEM
    assert qc.undercut_gate_system({"G1": None}) is qc.UNDERCUT_GATE_SYSTEM
    assert topic_select.topic_system(False, False) is topic_select.TOPIC_SYSTEM
    assert topic_select.topic_system(True, False) is topic_select.TOPIC_SYSTEM_NEG
    assert gating.stage1_count_line(3, 2, False).endswith(
        "2 undercutter side-debates.")


def test_minting_judge_and_stage1_wording_follow_the_effect():
    hdr = gating.mint_header(["strengthened"])
    assert hdr.startswith("NAME THE GATE STRAND") and "does not act" not in hdr
    item = gating.mint_item("C->H", ["G2"], "strengthened")
    assert "gated by G2" in item and "strengthens the link (strengthened)" in item
    assert 'return key "C->H"' in item
    sysp = qc.undercut_gate_system({"G2": "strengthened"})
    assert "CHANGES the link itself" in sysp and "voids the\nlink" not in sysp
    assert "left UNSETTLED" in sysp               # the marginal test stands
    assert gating.judge_role("reversed") == "   (gate — reverses the link while it holds)"
    rep = gating.repair_line("G3", "H", "E", "shares a witness", "reversed")
    assert "gates the H -> E inference (reversed" in rep
    assert "reverse the link through a different condition" in rep
    assert "gating side-debates" in gating.stage1_count_line(3, 3, True)
    assert "GATED by side-conditions" in topic_select.topic_system(False, True)
    assert "attacked by undercutters" in topic_select.topic_system(False, False)


def test_effect_lookup_helpers():
    g = _skeleton()
    assert gating.effects_by_edge(g) == {("A", "H"): "removed",
                                         ("C", "H"): "strengthened",
                                         ("H", "E"): "reversed"}
    assert gating.effect_of(g, "G2", "C", "H") == "strengthened"
    assert gating.effect_of(g, "G2") == "strengthened"
    assert gating.effect_of(g, "nobody") is None
    assert gating.gate_effect({"gate": {"effect": "bogus"}}) is None
