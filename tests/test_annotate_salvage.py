"""Per-node annotation salvage with strict exact-id matching. Offline."""
import json
from pathlib import Path
from types import SimpleNamespace

from nl_wrapper import annotate, chunking
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import ChunkAnnotation, NodeProp

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())
_, CHUNKS = chunking.chunk_graph(GRAPH)
CHUNK = max(CHUNKS, key=lambda c: len(c["own"]))     # a multi-node chunk
TOPIC = SimpleNamespace(world="w", tone="neutral", root_claim="claim r")


def _props(pairs):
    return [NodeProp(node_id=n, proposition=p) for n, p in pairs]


def test_exact_id_instruction_in_prompt():
    for lb in (False, True):
        s = annotate.system_prompt(lb)
        assert "FULL id EXACTLY as listed" in s and "DISCARDED" in s


def test_one_bad_proposition_costs_only_its_node():
    """Attempt 1: all nodes but one valid ('should' in one). The retry asks
    ONLY for that node (accepted ones listed as fixed) and the final result
    keeps the attempt-1 texts verbatim."""
    own = CHUNK["own"]
    bad = own[-1]
    calls = []

    def stub(kind, schema, system, user):
        calls.append(user)
        if len(calls) == 1:
            return ChunkAnnotation(theme="t", propositions=_props(
                [(n, f"claim {n} stands on record")
                 for n in own if n != bad]
                + [(bad, f"the registry should reflect {bad}")]))
        return ChunkAnnotation(theme="t2", propositions=_props(
            [(bad, f"claim {bad} stands on record too")]))

    ann = annotate.annotate_chunk(LLMClient(mock=stub), GRAPH, CHUNK, TOPIC)
    assert len(calls) == 2
    assert "PARTIALLY accepted" in calls[1]
    assert f"- {bad}: contains 'should'" in calls[1]
    # accepted nodes are listed as fixed, not re-asked
    assert all(f"- {n}: claim {n} stands on record" in calls[1]
               for n in own if n != bad)
    got = {p.node_id: p.proposition for p in ann.propositions}
    assert set(got) == set(own)
    assert got[bad] == f"claim {bad} stands on record too"
    assert ann.theme == "t"                    # attempt-1 theme kept


def test_bare_number_ids_are_discarded_not_normalized():
    """The exact failure from the killed groq run: the retry returns bare
    numeric ids. They are discarded, the node stays failing with the
    exact-id error, and after the budget the raise names it."""
    own = CHUNK["own"]
    bad = own[0]

    def stub(kind, schema, system, user):
        good = _props([(n, f"claim {n} stands on record")
                       for n in own if n != bad])
        # every attempt keys the last node WRONG (prefix dropped)
        return ChunkAnnotation(theme="t", propositions=good + _props(
            [(bad.replace("node-", ""), f"claim {bad} stands on record")]))

    try:
        annotate.annotate_chunk(LLMClient(mock=stub), GRAPH, CHUNK, TOPIC)
        raise AssertionError("should have raised")
    except ValueError as e:
        assert bad in str(e) and "EXACTLY this id" in str(e)


def test_duplicate_across_attempts_rejected():
    """A retry that duplicates an ACCEPTED proposition is rejected for that
    node (uniqueness holds across kept + new)."""
    own = CHUNK["own"]
    a, b = own[0], own[1]
    calls = []

    def stub(kind, schema, system, user):
        calls.append(user)
        if len(calls) == 1:
            return ChunkAnnotation(theme="t", propositions=_props(
                [(n, f"claim {n} stands on record") for n in own
                 if n != b] + [(b, "it ought to be so")]))
        # retry duplicates a's accepted text for b
        return ChunkAnnotation(theme="t", propositions=_props(
            [(b, f"claim {a} stands on record")]))

    try:
        annotate.annotate_chunk(LLMClient(mock=stub), GRAPH, CHUNK, TOPIC)
        raise AssertionError("should have raised")
    except ValueError as e:
        assert b in str(e) and "duplicates" in str(e)
