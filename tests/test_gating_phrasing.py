"""Effect-aware gate phrasing (nl_wrapper.gating): a gate node is written
for what its gate DOES (switch off / damp / amplify / reverse the link).
Hand-made skeletons; no probability-flow needed."""
from nl_wrapper import annotate, gating, qc, topic_select


def _skeleton(with_gates=True):
    """H ← A gated by G1 (removed); H ← C gated by G2 (strengthened), G2
    also a cause of H; H → E gated by G3 (reversed)."""
    def node(i, role=None):
        n = {"id": i, "credence": 0.5, "desc": ""}
        if role == "hypothesis":
            n["hypothesis"] = True
        return n

    def edge(i, s, t, lr, uc=None, effect=None):
        e = {"id": f"e{i}", "source": s, "target": t, "lr": lr, "up": 2.0, "down": 0.5}
        if uc:
            e["gate_id"] = uc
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


def _lines(graph, nid, kind="gate", own=None, case=None):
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
        assert "voids" not in text               # no hard-gate-only wording
        assert "speaks only to HOW the cause's influence" in text
        assert "disjoint from the main case except for the link it gates" in text
    # the gate-strand line names what this chunk's gate does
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


def test_minting_judge_and_stage1_wording_follow_the_effect():
    hdr = gating.mint_header(["strengthened"])
    assert hdr.startswith("NAME THE GATE STRAND") and "does not act" not in hdr
    item = gating.mint_item("C->H", ["G2"], "strengthened")
    assert "gated by G2" in item and "strengthens the link (strengthened)" in item
    assert 'return key "C->H"' in item
    sysp = qc.gate_family_system({"G2": "strengthened"})
    assert "CHANGES the link itself" in sysp and "voids the\nlink" not in sysp
    assert "left UNSETTLED" in sysp               # the marginal test stands
    assert gating.judge_role("reversed") == "   (gate — reverses the link while it holds)"
    rep = gating.repair_line("G3", "H", "E", "shares a witness", "reversed")
    assert "gates the H -> E causal link (reversed" in rep
    assert "it must still reverse the link" in rep and "remove what ties it" in rep
    line = gating.stage1_count_line(3, 3, True, n_effect=2)
    assert "3 independent causal branches acting on it" in line
    assert "2 independent strands of its consequences" in line
    assert "3 gate strands" in line and "side-debate" not in line
    assert "GATED by side-conditions" in topic_select.topic_system(False, True)


def test_effect_lookup_helpers():
    g = _skeleton()
    assert gating.effect_of(g, "G2", "C", "H") == "strengthened"
    assert gating.effect_of(g, "G2") == "strengthened"
    assert gating.effect_of(g, "nobody") is None
    assert gating.gate_effect({"gate": {"effect": "bogus"}}) == "removed"


def test_inventions_stay_inside_their_strand():
    """A real run (gen20-s142, 2026-10-14) routed three strands through one
    invented district's court, valuator and dip rods. Every writer is told
    that what a claim invents belongs to its strand, the name-reuse rules
    cover only a claim's own and linked claims, and the cross-strand repair
    feedback asks for a replacement, not a synonym."""
    from nl_wrapper import decoration, reasons, topic_select
    def flat(t):
        return " ".join(t.split())
    sysp = flat(annotate.combined_system_prompt())
    assert "STRAND-LOCAL INVENTIONS" in sysp
    assert "one parish's court, surveyor and tax office" in sysp
    ev = flat(reasons.EVIDENCE_SYSTEM)
    assert "with the exact name that claim uses" in ev
    assert "never reuse an office, register, district authority" in ev
    assert "the exact names the case already uses" not in ev
    gate_tail = flat(gating.phrasing("removed"))
    assert "never borrow a place, institution, register or person" in gate_tail
    assert "never borrow a place" in flat(gating.side_debate_line(["weakened"]))
    assert "one local authority's several offices" in flat(topic_select.BRANCH_SYSTEM)
    assert "not a synonym or a sister office" in decoration.SHARED_INVENTION
