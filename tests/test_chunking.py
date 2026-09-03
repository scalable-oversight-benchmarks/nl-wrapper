"""Offline checks for chunking.chunk_graph (no API)."""
import json
from pathlib import Path

from nl_wrapper import chunking as B


def _hyp(nid="hypothesis"):
    return {"id": nid, "ntype": "hypothesis", "prior": 0.5, "label": nid}


def _node(nid):
    return {"id": nid, "ntype": "ordinary", "prior": 0.5, "label": nid}


def _e(s, t, lr=3.0, uc=None):
    d = {"id": f"e{s}{t}", "source": s, "target": t, "etype": "defeas",
         "lr": lr, "label": ""}
    if uc:
        d["undercutter_id"] = uc
    return d


def _maps(graph):
    par, ch = {}, {}
    for e in graph["edges"]:
        par.setdefault(e["target"], []).append(e["source"])
        ch.setdefault(e["source"], []).append(e["target"])
    return par, ch


def _neighbours(own, chunks, par, ch):
    om = {n: i for i, c in enumerate(chunks) for n in c["own"]}
    me = om[next(iter(own))]
    nb = set()
    for n in own:
        for p in par.get(n, []):
            if p in om and om[p] != me:
                nb.add(om[p])
        for c in ch.get(n, []):
            if c in om and om[c] != me:
                nb.add(om[c])
    return nb


def check(graph, chunks, hyp, *, min_size=3, label=""):
    par, ch = _maps(graph)
    ids = [n["id"] for n in graph["nodes"]]
    owned = [n for c in chunks for n in c["own"]]
    assert sorted(owned) == sorted(ids), (
        f"[{label}] not a partition: missing={sorted(set(ids)-set(owned))} "
        f"dupes={sorted([x for x in owned if owned.count(x) > 1])}")
    rc = [c for c in chunks if c["own"] == [hyp]]
    assert len(rc) == 1, f"[{label}] hyp must be alone in its own chunk"
    for c in chunks:
        if c["own"] == [hyp]:
            continue
        if len(c["own"]) < min_size:
            # a remaining sub-min chunk must be a MAIN branch with no same-comp
            # non-hyp neighbour (e.g. feeds only hyp); undercut sub-args always
            # have a fallback (fold into the head's chunk) so none should remain
            assert c["comp"] == "main", (
                f"[{label}] {c['id']} undercut sub-arg left at "
                f"{len(c['own'])} < {min_size} (should fold into head's chunk)")
            nb = _neighbours(c["own"], chunks, par, ch)
            nb = [j for j in nb if chunks[j]["own"] != [hyp]
                  and chunks[j]["comp"] == c["comp"]]
            assert not nb, (f"[{label}] {c['id']} size {len(c['own'])} "
                            f"< {min_size} but has mergeable neighbour(s)")
    print(f"[{label}] OK — {len(chunks)} chunks; partition + hyp-alone + "
          f"min-size(>= {min_size} or unmergeable) hold")


def show(chunks):
    for c in chunks:
        uo = f" undercut_of={c['undercut_of']}" if c["undercut_of"] else ""
        print(f"  {c['id']:4} {c['kind']:8} own={c['own']} "
              f"inputs={c['inputs']} head={c['head']} "
              f"targets={c['targets']}{uo}")
        for s, t, u in c["undercuts"]:
            print(f"        undercut: {u} voids {s}->{t}")


# 1. split spec: intermediate A (NOT hyp) with a 5-node and a 3-node branch
def test_split():
    nodes = [_hyp("R"), _node("A")] + [_node(x) for x in
             ["P1", "Q1", "Q2", "Q3", "Q4",     # 5-cone
              "P2", "R1", "R2"]]                  # 3-cone
    edges = [_e("A", "R"),
             _e("Q4", "Q3"), _e("Q3", "Q2"), _e("Q2", "Q1"), _e("Q1", "P1"),
             _e("P1", "A"),
             _e("R2", "R1"), _e("R1", "P2"), _e("P2", "A")]
    graph = {"nodes": nodes, "edges": edges}
    B.annotate_dsep_branches(graph)
    a = next(n for n in graph["nodes"] if n["id"] == "A")
    print(f"\n[split] A.dsep_in={a['dsep_in']} sizes={a['dsep_in_sizes']}")
    assert a["dsep_in_sizes"] == [3, 5]
    hyp, chunks = B.chunk_graph(graph, max_size=5)
    show(chunks)
    check(graph, chunks, hyp, label="split")
    owns = sorted(sorted(c["own"]) for c in chunks)
    assert owns == [["A", "P2", "R1", "R2"],
                    ["P1", "Q1", "Q2", "Q3", "Q4"], ["R"]], owns
    print("[split] OK — hyp alone; A+3-branch one chunk; 5-branch the second")


# 2. canonical example graph
def test_example():
    graph = json.loads((Path(__file__).resolve().parent.parent
                        / "examples" / "example-graph.json").read_text())
    B.annotate_dsep_branches(graph)
    hyp, chunks = B.chunk_graph(graph, max_size=5)
    print("\n[example]")
    show(chunks)
    check(graph, chunks, hyp, label="example")
    owner = {n: c for c in chunks for n in c["own"]}
    for e in graph["edges"]:
        u = e.get("undercutter_id")
        if not u:
            continue
        # edges are narrated source-side, so the undercutter HEAD is OWNED by
        # the chunk owning the attacked edge's SOURCE
        host = owner[e["source"]]
        assert u in host["own"], (u, host["id"], host["own"])
        assert (e["source"], e["target"], u) in host["undercuts"]
    print("[example] OK — undercutter heads OWNED by the attacked-edge chunk")


# 3. nested undercutter (degenerate tiny graph: chunks stay small but
#    unmergeable, which check() permits)
def test_nested():
    nodes = [_hyp("hypothesis")] + [_node(x) for x in
             ["s", "t", "u1", "u1a", "u2", "u2a"]]
    edges = [_e("t", "hypothesis"), _e("s", "t", uc="u1"),
             _e("u1a", "u1", uc="u2"), _e("u2a", "u2")]
    graph = {"nodes": nodes, "edges": edges}
    B.annotate_dsep_branches(graph)
    hyp, chunks = B.chunk_graph(graph, max_size=5)
    print("\n[nested]")
    show(chunks)
    check(graph, chunks, hyp, label="nested")
    owner = {n: c for c in chunks for n in c["own"]}
    assert "u1" in owner["s"]["own"]      # u1 owned by s->t's source chunk
    assert "u2" in owner["u1a"]["own"]    # u2 owned by u1a->u1's source chunk
    print("[nested] OK — nesting; undercutter heads OWNED by attacked-edge chunk")




# 4. conjunctions: a noisy-AND source set is an ATOMIC narration unit
def test_conjunctions():
    # deep enough that plain d-sep chunking would tear a/b apart: without the
    # cluster union each conjunct + its 3-node chain is its own branch.
    nodes = [_hyp("hypothesis")] + [_node(x) for x in
             ["t", "a", "a1", "a2", "b", "b1", "b2"]]
    edges = [_e("t", "hypothesis"),
             _e("a1", "a"), _e("a2", "a1"),
             _e("b1", "b"), _e("b2", "b1")]
    graph = {"nodes": nodes, "edges": edges,
             "conjunctions": [{"sources": ["a", "b"], "target": "t",
                               "lr": 6.0, "leak": 0.05, "rule": None}]}
    hyp, chunks = B.chunk_graph(graph, max_size=5)
    print("\n[conj]")
    show(chunks)
    check(graph, chunks, hyp, label="conj")
    owner = {n: c for c in chunks for n in c["own"]}
    assert owner["a"] is owner["b"], "conjunct heads split across chunks"
    assert owner["t"] is owner["a"], \
        "conjunction target must be co-owned with its members (non-hyp)"
    host = owner["a"]
    assert host["conjunctions"] and \
        set(host["conjunctions"][0]["sources"]) == {"a", "b"}, host
    # every chunk knows its conjunctions field (empty list elsewhere)
    assert all("conjunctions" in c for c in chunks)
    print("[conj] OK — atomic source set; group narrated by its owner chunk")

    # boundary metadata: group straight into the hypothesis (owned elsewhere) — the
    # source chunk heads into the target; hyp's chunk sees sources as inputs
    nodes2 = [_hyp("hypothesis")] + [_node(x) for x in ["a", "b", "a1", "b1"]]
    edges2 = [_e("a1", "a"), _e("b1", "b")]
    graph2 = {"nodes": nodes2, "edges": edges2,
              "conjunctions": [{"sources": ["a", "b"], "target": "hypothesis",
                                "lr": 4.0, "leak": 0.0, "rule": "joint rule"}]}
    hyp2, chunks2 = B.chunk_graph(graph2, max_size=5)
    show(chunks2)
    check(graph2, chunks2, hyp2, label="conj-hyp")
    owner2 = {n: c for c in chunks2 for n in c["own"]}
    src = owner2["a"]
    assert owner2["a"] is owner2["b"]
    assert "hypothesis" in src["targets"] and {"a", "b"} <= set(src["head"]), src
    rc = owner2["hypothesis"]
    assert {"a", "b"} <= set(rc["inputs"]), rc
    print("[conj-hyp] OK — conj links drive heads/targets/inputs metadata")

    # overlapping groups chain into ONE atomic cluster: {a,b}=>t1, {b,c}=>t2
    nodes3 = [_hyp("hypothesis")] + [_node(x) for x in ["t1", "t2", "a", "b", "c"]]
    edges3 = [_e("t1", "hypothesis"), _e("t2", "hypothesis")]
    graph3 = {"nodes": nodes3, "edges": edges3,
              "conjunctions": [
                  {"sources": ["a", "b"], "target": "t1", "lr": 3.0,
                   "leak": 0.0, "rule": None},
                  {"sources": ["b", "c"], "target": "t2", "lr": 3.0,
                   "leak": 0.0, "rule": None}]}
    root3, chunks3 = B.chunk_graph(graph3, max_size=5)
    show(chunks3)
    check(graph3, chunks3, root3, label="conj-overlap")
    owner3 = {n: c for c in chunks3 for n in c["own"]}
    assert owner3["a"] is owner3["b"] is owner3["c"], \
        "overlapping conjunctions must co-own transitively"
    assert owner3["t1"] is owner3["t2"] is owner3["a"], \
        "non-hyp targets join the atomic cluster"
    print("[conj-overlap] OK — overlapping groups form one atomic cluster")


if __name__ == "__main__":
    test_split()
    test_example()
    test_nested()
    test_conjunctions()
    print("\nALL CHUNK TESTS PASSED")
