"""Combined node+edge annotation (--annotate-edges), v6 contract:
TOP-DOWN one node per call — every node a node feeds into is annotated
before it — each call writing the node's proposition plus ALL its
outgoing edge text; gate nodes ordered after the gated edge is
fully written; cache-shaped user message (run-stable prefix + append-only
case ledger + per-call tail); seeded reasons flow into step 3 via preload
and are invalidated by proposition repairs. Offline."""
import json
from pathlib import Path
from types import SimpleNamespace

from nl_wrapper import annotate, chunking, pipeline
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import EdgeFactors, NodeAnnotationWithFactors, NodeProp

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())
N_DEFEAS = len(GRAPH["edges"])


def _recording(kinds, prompts=None, systems=None):
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        kinds.append(kind)
        if prompts is not None:
            prompts.append((kind, user))
        if systems is not None:
            systems.append((kind, system))
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def test_combined_seeds_all_edge_reasons():
    kinds, prompts = [], []
    res = pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                       
                       log=lambda *a, **k: None)
    # one call per non-hypothesis node; with the oracle (no repairs) NO separate
    # edge-reason generation happens at all
    n_uc_src = len({(e["source"], e["target"]) for e in GRAPH["edges"]
                    if e.get("gate_id") or e.get("gate_ids")})
    assert kinds.count("annotate_edges_uc") == n_uc_src
    assert (kinds.count("annotate_edges") + n_uc_src
            == len(GRAPH["nodes"]) - 1)
    assert kinds.count("edge_reasons") == 0
    assert res["qc"]["final"]["unreasoned_edges"] == []
    gold_reasoned = [e for e in res["gold"]["edges"] if e.get("relation_reason")]
    assert len(gold_reasoned) == N_DEFEAS


def test_prompt_layout_and_context_blocks():
    """v6 user message: immutability header + id-keyed case ledger with
    edge ids, LR effects, and link text; YOUR NODE neighbourhood; DOMAINS
    TO AVOID in the tail; none of the old chunk-batch blocks."""
    kinds, prompts, systems = [], [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts, systems)), GRAPH,
                 
                 log=lambda *a, **k: None)
    users = [u for k, u in prompts if k == "annotate_edges"]
    joined = "\n".join(users)
    # old batch-mode context blocks are gone from this mode
    for gone in ("Propositions already written for this chunk",
                 "ALREADY USED", "Chunk skeleton", "theme",
                 "These claims are GATE NODES", "branch domain"):
        assert gone not in joined, gone
    # every call: case ledger + YOUR NODE; the ledger's immutability rules
    # live in the (cached) system prompt, not in each message
    assert not any("IMMUTABLE" in u for u in users)
    assert all("IMMUTABLE" in s for k, s in systems if k == "annotate_edges")
    assert all("THE CASE SO FAR (in the order written):" in u
               for u in users)
    assert all("YOUR NODE — " in u for u in users)
    # the hypothesis opens every ledger
    assert all('- hypothesis: "claim hypothesis holds"' in u for u in users)
    # ledger entries are id-keyed for edges too, with the LR effect and
    # the written link text
    last = users[-1]
    assert '- node-1: "claim node-1 holds"' in last
    assert "- edge e" in last and "Relation:" in last
    # the edge number is spelled out under the default "odds" semantics
    assert "multiplies the odds of" in last or "divides the odds of" in last
    assert "more likely to occur if" not in last
    # the plan rides as a STRAND MAP in the SYSTEM prompt (the harness
    # path caches system, never the user message), with the quarry
    # framing and rungs related-but-distinct with no hierarchy; each
    # call's tail carries the node's own strand + the labels to stay out
    sys_last = [sp for k, sp in systems if k == "annotate_edges"][-1]
    assert "STRAND MAP" in sys_last
    assert "quarry, not a blueprint" in sys_last
    assert "no particular hierarchy or order" in sys_last
    assert "World: " in sys_last          # run-stable context moved too
    assert "STRAND MAP" not in last and "World: " not in last
    assert "YOUR STRAND: [" in last
    assert "Do NOT draw on the other strands'" in last
    # fellow-cause independence demand appears where outcomes are shared
    assert "fellow causes of" in joined
    assert "INDEPENDENT" in joined


def test_prefix_is_stable_and_ledger_append_only():
    """Cache shape: every call shares the byte-identical run-stable
    prefix (chunk boundaries included), and each call's ledger extends
    the previous call's."""
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                 
                 log=lambda *a, **k: None)
    users = [u for k, u in prompts if k == "annotate_edges"
             and "PREVIOUS ATTEMPT" not in u]
    marker = "THE CASE SO FAR (in the order written):"
    prefixes = {u.split(marker, 1)[0] for u in users}
    assert len(prefixes) == 1, "run-stable prefix differs between calls"

    def ledger(u):
        body = u.split(marker, 1)[1]
        return [ln for ln in body.split("\n")
                if ln.startswith("  - ")
                and "YOUR" not in ln][:0] or [
            ln for ln in body.split("\nYOUR NODE — ", 1)[0].split("\n")
            if ln.strip()]
    lados = [ledger(u) for u in users]
    for a, b in zip(lados, lados[1:]):
        assert b[:len(a)] == a, "ledger is not append-only"
        assert len(b) > len(a)


def test_topdown_order_and_edges_per_call():
    """Within a chunk: targets before sources; each call's YOUR EDGES
    covers exactly the node's outgoing causal edges; the gate node
    comes after the gated edge's source."""
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                 
                 log=lambda *a, **k: None)
    users = [u for k, u in prompts if k == "annotate_edges"]
    seq = [u.split("YOUR NODE — ", 1)[1].split(" ", 1)[0] for u in users]
    pos = {n: i for i, n in enumerate(seq)}
    for e in GRAPH["edges"]:
        if e["source"] in pos and e["target"] in pos:
            assert pos[e["target"]] < pos[e["source"]], e["id"]
        # gate node after the gated edge's source
        uc = e.get("gate_id")
        if uc and uc in pos and e["source"] in pos:
            assert pos[e["source"]] < pos[uc], (e["id"], uc)
    # node-8 has two outgoing causal edges -> both in its one call
    u8 = users[pos["node-8"]]
    tail = u8.split("YOUR EDGES", 1)[1]
    assert "[node-8 -> node-6]" in tail and "[node-8 -> node-7]" in tail
    # a node's incoming edges are never asked at its own call
    u6 = users[pos["node-6"]]
    tail6 = u6.split("YOUR EDGES", 1)[1]
    assert "[node-7 -> node-6]" not in tail6
    assert "[node-6 -> hypothesis]" in tail6


def test_gate_node_sees_attacked_link_text():
    kinds, prompts = [], []
    pipeline.run(LLMClient(mock=_recording(kinds, prompts)), GRAPH,
                 
                 log=lambda *a, **k: None)
    users = [u for k, u in prompts if k in ("annotate_edges", "annotate_edges_uc")]
    uc_edges = {e["gate_id"]: e for e in GRAPH["edges"]
                if e.get("gate_id")}
    assert uc_edges, "example graph should carry a gate node"
    for uc, e in uc_edges.items():
        u = next(x for x in users if f"YOUR NODE — {uc} " in x)
        assert "it GATES edge" in u
        # the gated inference's written link text is in the ledger
        eid = e["id"]
        assert f"- edge {eid} [" in u and "Relation:" in u


def test_repair_invalidates_seed_and_step3_regenerates():
    """A step-1 repair rewrites a proposition; the stale seeds for edges
    touching it are dropped and regenerated — and BOTH repair prompts
    (chunk re-annotation and edge-reason regeneration) carry the case
    ledger, minus the text being rewritten."""
    base = pipeline.oracle_mock(GRAPH)
    kinds, prompts = [], []
    state = {"injected": False}

    def stub(kind, schema, system, user):
        kinds.append(kind)
        prompts.append((kind, user))
        out = base(kind=kind, schema=schema, system=system, user=user)
        # first combined call for node-2: a dangling demonstrative that
        # the step-1 net flags, forcing a chunk re-annotation (props only)
        if (kind == "annotate_edges" and not state["injected"]
                and "proposition for node-2 ONLY" in user):
            state["injected"] = True
            out = NodeAnnotationWithFactors(
                propositions=[NodeProp(
                    node_id="node-2",
                    proposition="those same records also list the tally "
                                "for the season")],
                reasons=out.reasons)
        return out

    res = pipeline.run(LLMClient(mock=stub), GRAPH, 
                       log=lambda *a, **k: None)
    assert res["qc"]["pass-1"]["dangling"]["failures"], "injection did not trigger"
    assert res["qc"]["pass-1"]["dangling"]["remaining"] == []
    assert kinds.count("edge_reasons") >= 1
    assert res["qc"]["final"]["unreasoned_edges"] == []
    assert res["glossary"]["node-2"] == "claim node-2 holds"
    # repair-time full visibility: the repair prompt carries the case
    # ledger WITHOUT the node being rewritten...
    rep = next(u for k, u in prompts if k == "annotate_repair")
    assert "THE CASE SO FAR" in rep
    assert '- node-2: "' not in rep          # being rewritten -> excluded
    assert '- node-9: "claim node-9 holds"' in rep   # other chunk visible
    # ...and the edge-reason regeneration prompt carries it too
    regen = next(u for k, u in prompts if k == "edge_reasons")
    assert "THE CASE SO FAR" in regen and "Relation:" in regen
    # TARGETED repair: only the flagged node is asked for; its chunkmates
    # stay in the ledger as written
    assert "TARGETED REPAIR" in rep
    assert "Return a corrected proposition for node-2 ONLY" in rep
    assert '- node-1: "claim node-1 holds"' in rep
    # locality of seed invalidation: only edges TOUCHING node-2 regenerate
    import re as _re
    for k, u in prompts:
        if k != "edge_reasons":
            continue
        tail = u.split("Causal links", 1)[1]
        pairs = list(zip(_re.findall(r"- source (\S+) ", tail),
                         _re.findall(r"target (\S+) ", tail)))
        assert pairs
        for s_, t_ in pairs:
            assert "node-2" in (s_, t_), (s_, t_)


def test_targeted_repair_rewrites_only_the_flagged_node():
    """A single flagged node is rewritten alone (one repair call for it);
    chunkmates ship byte-identical."""
    base = pipeline.oracle_mock(GRAPH)
    state = {"injected": False}
    repair_prompts = []

    def stub(kind, schema, system, user):
        if kind == "annotate_repair":
            repair_prompts.append(user)
        out = base(kind=kind, schema=schema, system=system, user=user)
        if (kind == "annotate_edges" and not state["injected"]
                and "proposition for node-2 ONLY" in user):
            state["injected"] = True
            out = NodeAnnotationWithFactors(
                propositions=[NodeProp(
                    node_id="node-2",
                    proposition="those same records also list the tally "
                                "for the season")],
                reasons=out.reasons)
        return out

    res = pipeline.run(LLMClient(mock=stub), GRAPH,
                       log=lambda *a, **k: None)
    assert res["qc"]["pass-1"]["dangling"]["failures"]
    assert res["qc"]["pass-1"]["dangling"]["remaining"] == []
    assert len(repair_prompts) == 1
    assert "TARGETED REPAIR" in repair_prompts[0]
    assert "Return a corrected proposition for node-2 ONLY" in repair_prompts[0]
    # every chunkmate survives byte-identical; only node-2 was rewritten
    for nid in ("node-1", "node-3", "node-4", "node-5"):
        assert res["glossary"][nid] == f"claim {nid} holds"
    assert res["glossary"]["node-2"] == "claim node-2 holds"


def test_failed_pair_tolerated_prop_kept():
    """A reason pair that fails validation twice is absent from the
    result; the proposition still lands."""
    hyp_id, chunks = chunking.chunk_graph(GRAPH)
    chunk = next(c for c in chunks if c["own"] == ["node-6", "node-7",
                                                   "node-8"])
    topic = SimpleNamespace(world="w", tone="t", hypothesis="rc")
    base = pipeline.oracle_mock(GRAPH)
    bad_edge = ("node-6", "hypothesis")

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "annotate_edges":
            out = NodeAnnotationWithFactors(
                propositions=out.propositions,
                reasons=[EdgeFactors(source=r.source, target=r.target,
                                     if_true="too short",
                                     if_false=r.if_false)
                         if (r.source, r.target) == bad_edge else r
                         for r in out.reasons])
        return out

    ann, reasons = annotate.annotate_chunk_with_edges(
        LLMClient(mock=stub), GRAPH, chunk, topic, hypothesis="rc",
        hyp_id=hyp_id, case_props={hyp_id: "rc"})
    assert bad_edge not in reasons
    assert [p.node_id for p in ann.propositions] == chunk["own"]
    own_defeas = {(e["source"], e["target"]) for e in GRAPH["edges"]
                  if e["source"] in chunk["own"]}
    assert set(reasons) == own_defeas - {bad_edge}


def test_one_call_per_node_props_and_edges_together():
    """run() annotates every non-hypothesis node in exactly one call
    (`annotate_edges`, or `annotate_edges_uc` for a gated edge's
    source), writing its proposition and outgoing relations together."""
    kinds = []
    pipeline.run(LLMClient(mock=_recording(kinds)), GRAPH,
                 log=lambda *a, **k: None)
    n_uc_src = len({(e["source"], e["target"]) for e in GRAPH["edges"]
                    if e.get("gate_id") or e.get("gate_ids")})
    assert kinds.count("annotate_edges_uc") == n_uc_src
    assert (kinds.count("annotate_edges") + n_uc_src
            == len(GRAPH["nodes"]) - 1)
    assert "annotate" not in kinds and "plan" not in kinds
