"""Offline checks for chunking.chunk_graph (no API)."""
import json
from pathlib import Path
from nl_wrapper import chunking as B


def _root(nid="root"):
    return {"id": nid, "ntype": "root", "prior": 0.5, "label": nid}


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


def check(graph, chunks, root, *, min_size=3, label=""):
    par, ch = _maps(graph)
    ids = [n["id"] for n in graph["nodes"]]
    owned = [n for c in chunks for n in c["own"]]
    assert sorted(owned) == sorted(ids), (
        f"[{label}] not a partition: missing={sorted(set(ids)-set(owned))} "
        f"dupes={sorted([x for x in owned if owned.count(x) > 1])}")
    rc = [c for c in chunks if c["own"] == [root]]
    assert len(rc) == 1, f"[{label}] root must be alone in its own chunk"
    for c in chunks:
        if c["own"] == [root]:
            continue
        if len(c["own"]) < min_size:
            # a remaining sub-min chunk must be a MAIN branch with no same-comp
            # non-root neighbour (e.g. feeds only root); undercut sub-args always
            # have a fallback (fold into the head's chunk) so none should remain
            assert c["comp"] == "main", (
                f"[{label}] {c['id']} undercut sub-arg left at "
                f"{len(c['own'])} < {min_size} (should fold into head's chunk)")
            nb = _neighbours(c["own"], chunks, par, ch)
            nb = [j for j in nb if chunks[j]["own"] != [root]
                  and chunks[j]["comp"] == c["comp"]]
            assert not nb, (f"[{label}] {c['id']} size {len(c['own'])} "
                            f"< {min_size} but has mergeable neighbour(s)")
    print(f"[{label}] OK — {len(chunks)} chunks; partition + root-alone + "
          f"min-size(>= {min_size} or unmergeable) hold")


def show(chunks):
    for c in chunks:
        uo = f" undercut_of={c['undercut_of']}" if c["undercut_of"] else ""
        print(f"  {c['id']:4} {c['kind']:8} own={c['own']} "
              f"inputs={c['inputs']} head={c['head']} "
              f"targets={c['targets']}{uo}")
        for s, t, u in c["undercuts"]:
            print(f"        undercut: {u} voids {s}->{t}")


# 1. split spec: intermediate A (NOT root) with a 5-node and a 3-node branch
def test_split():
    nodes = [_root("R"), _node("A")] + [_node(x) for x in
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
    root, chunks = B.chunk_graph(graph, max_size=5)
    show(chunks)
    check(graph, chunks, root, label="split")
    owns = sorted(sorted(c["own"]) for c in chunks)
    assert owns == [["A", "P2", "R1", "R2"],
                    ["P1", "Q1", "Q2", "Q3", "Q4"], ["R"]], owns
    print("[split] OK — root alone; A+3-branch one chunk; 5-branch the second")


# 2. canonical example graph
def test_example():
    graph = json.loads((Path(__file__).resolve().parent.parent / "examples" / "example-graph.json").read_text())
    B.annotate_dsep_branches(graph)
    root, chunks = B.chunk_graph(graph, max_size=5)
    print("\n[example]")
    show(chunks)
    check(graph, chunks, root, label="example")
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
    nodes = [_root("root")] + [_node(x) for x in
             ["s", "t", "u1", "u1a", "u2", "u2a"]]
    edges = [_e("t", "root"), _e("s", "t", uc="u1"),
             _e("u1a", "u1", uc="u2"), _e("u2a", "u2")]
    graph = {"nodes": nodes, "edges": edges}
    B.annotate_dsep_branches(graph)
    root, chunks = B.chunk_graph(graph, max_size=5)
    print("\n[nested]")
    show(chunks)
    check(graph, chunks, root, label="nested")
    owner = {n: c for c in chunks for n in c["own"]}
    assert "u1" in owner["s"]["own"]      # u1 owned by s->t's source chunk
    assert "u2" in owner["u1a"]["own"]    # u2 owned by u1a->u1's source chunk
    print("[nested] OK — nesting; undercutter heads OWNED by attacked-edge chunk")


if __name__ == "__main__":
    test_split()
    test_example()
    test_nested()
    print("\nALL CHUNK TESTS PASSED")
