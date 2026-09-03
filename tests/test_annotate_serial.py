"""Serial annotation modes: chunk-serial (`annotate_mode="serial"` — one
chunk at a time, cumulative avoid-list) and intra-chunk node-serial
(`annotate_node_serial=True` — one node per call, chunkmates-so-far in the
prompt). Offline, oracle mock."""
import json
from pathlib import Path
from types import SimpleNamespace

from nl_wrapper import annotate, chunking, pipeline
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import ChunkAnnotation, NodeProp

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())
N_NONHYP = len(GRAPH["nodes"]) - 1


def _recording(prompts):
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        if kind == "annotate":
            prompts.append(user)
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def test_serial_mode_cumulative_avoid_list():
    prompts = []
    res = pipeline.run(LLMClient(mock=_recording(prompts)), GRAPH,
                       annotate_mode="serial", annotate_edges=False, log=lambda *a, **k: None)
    # one call per non-hypothesis chunk (example graph: 4), no repairs needed
    assert len(prompts) == 4
    # the first chunk starts with nothing to avoid; every later chunk sees
    # the ALREADY-USED list, and the last sees the first chunk's text
    assert "ALREADY USED" not in prompts[0]
    assert all("ALREADY USED" in p for p in prompts[1:])
    first_chunk_prop = "claim node-1 holds"      # c2 is annotated first
    assert first_chunk_prop in prompts[-1]
    assert len(res["glossary"]) == len(GRAPH["nodes"])


def test_serial_matches_waves_glossary():
    # the oracle mock is deterministic: mode changes visibility, not output
    quiet = {"log": lambda *a, **k: None}
    a = pipeline.run(LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH,
                     annotate_mode="serial", annotate_edges=False, **quiet)
    b = pipeline.run(LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH,
                     annotate_mode="waves", **quiet)
    assert a["glossary"] == b["glossary"]


def test_node_serial_one_call_per_node():
    prompts = []
    res = pipeline.run(LLMClient(mock=_recording(prompts)), GRAPH,
                       annotate_mode="serial", annotate_edges=False, annotate_node_serial=True,
                       log=lambda *a, **k: None)
    assert len(prompts) == N_NONHYP
    assert all("SERIAL MODE" in p for p in prompts)
    # within a chunk: the theme pins after the first call, and each later
    # call carries the chunkmates already written as FIXED context
    assert "THEME is already fixed" not in prompts[0]
    assert "THEME is already fixed" in prompts[1]
    assert "- node-1: claim node-1 holds" in prompts[1]
    assert len(res["glossary"]) == len(GRAPH["nodes"])


def test_node_serial_retries_bad_proposition():
    hyp_id, chunks = chunking.chunk_graph(GRAPH)
    chunk = next(c for c in chunks if c["own"] == ["node-6", "node-7",
                                                   "node-8"])
    topic = SimpleNamespace(world="w", tone="t", hypothesis="rc")
    base = pipeline.oracle_mock(GRAPH)
    calls = []

    def stub(kind, schema, system, user):
        calls.append(user)
        if ("for node-7 ONLY" in user
                and "PREVIOUS ATTEMPT was rejected" not in user):
            return ChunkAnnotation(theme="x", propositions=[NodeProp(
                node_id="node-7", proposition="the guild should act")])
        return base(kind=kind, schema=schema, system=system, user=user)

    ann = annotate.annotate_chunk(
        LLMClient(mock=stub), GRAPH, chunk, topic, hypothesis="rc",
        hyp_id=hyp_id, node_serial=True)
    # 3 nodes + 1 retry for node-7's opinion-marker proposition
    assert len(calls) == 4
    retry = next(c for c in calls if "PREVIOUS ATTEMPT was rejected" in c)
    assert "should" in retry and "node-7" in retry
    got = {p.node_id: p.proposition for p in ann.propositions}
    assert got["node-7"] == "claim node-7 holds"
    assert [p.node_id for p in ann.propositions] == chunk["own"]
    assert ann.theme == "(mock theme)"           # first call's theme kept


def test_conjunctive_target_ordered_after_members():
    # a chunk owning a conjunctive conclusion annotates its members FIRST:
    # the target's proposition embeds theirs
    g = {"nodes": [{"id": n, "ntype": "ordinary", "prior": 0.5, "label": n,
                    "desc": "", "x": 0, "y": 0}
                   for n in ("m1", "m2", "t1")],
         "edges": [],
         "conjunctions": [{"target": "t1", "sources": ["m1", "m2"]}]}
    chunk = {"id": "cx", "kind": "main", "own": ["t1", "m1", "m2"],
             "targets": [], "undercuts": [],
             "conjunctions": g["conjunctions"]}
    topic = SimpleNamespace(world="w", tone="t", hypothesis="rc")
    order = []

    def stub(kind, schema, system, user):
        nid = user.rsplit("proposition for ", 1)[1].split(" ONLY")[0]
        order.append(nid)
        return ChunkAnnotation(theme="th", propositions=[NodeProp(
            node_id=nid, proposition=f"claim {nid} holds")])

    ann = annotate.annotate_chunk(LLMClient(mock=stub), g, chunk, topic,
                                  node_serial=True)
    assert order == ["m1", "m2", "t1"]
    # output order still follows chunk["own"]
    assert [p.node_id for p in ann.propositions] == ["t1", "m1", "m2"]
