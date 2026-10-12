"""QC repair of one node (`annotate.repair_node`): the repair prompt's
layout, the exact-id rule, the retry with the deterministic error quoted
back, and the failure modes. Offline."""
import json
from pathlib import Path
from types import SimpleNamespace

from nl_wrapper import annotate, chunking
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import NodeAnnotationWithFactors, NodeProp

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())
HYP, CHUNKS = chunking.chunk_graph(GRAPH)
CHUNK = max(CHUNKS, key=lambda c: len(c["own"]))     # a multi-node chunk
NID = CHUNK["own"][-1]
TOPIC = SimpleNamespace(world="w", tone="neutral", hypothesis="claim r")
CASE = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}
CASE[HYP] = "claim r"


def _out(nid, text):
    return NodeAnnotationWithFactors(
        propositions=[NodeProp(node_id=nid, proposition=text)], reasons=[])


def _repair(stub, **kw):
    return annotate.repair_node(
        LLMClient(mock=stub), GRAPH, CHUNK, NID, TOPIC,
        current=CASE[NID], feedback="- vague", case_props=CASE,
        hypothesis="claim r", **kw)


def test_exact_id_instruction_in_prompt():
    for lb in (False, True):
        s = annotate.combined_system_prompt(lb)
        assert "FULL id EXACTLY as listed" in s and "DISCARDED" in s


def test_repair_prompt_layout():
    """The repair call sees the whole case minus the node being rewritten,
    the node's neighbourhood, and a TARGETED REPAIR block quoting the
    current text and the finding; it asks for that node only."""
    calls = []

    def stub(kind, schema, system, user):
        calls.append((kind, system, user))
        return _out(NID, f"claim {NID} is freshly attested")

    got = _repair(stub)
    assert got == f"claim {NID} is freshly attested"
    kind, system, user = calls[0]
    assert kind == "annotate_repair"
    assert "THE CASE SO FAR" in user
    assert f'- {NID}: "' not in user            # being rewritten -> excluded
    other = next(n for n in CASE if n != NID and n != HYP
                 and n not in CHUNK["own"])
    assert f'- {other}: "claim {other} holds"' in user   # rest visible
    assert f"YOUR NODE — {NID} " in user
    assert "TARGETED REPAIR" in user and f'"{CASE[NID]}"' in user
    assert "- vague" in user
    assert f"Return a corrected proposition for {NID} ONLY" in user
    assert "Return no relations" in user
    assert system.startswith(annotate.combined_system_prompt(False))


def test_bad_first_attempt_is_retried_with_the_error_quoted():
    calls = []

    def stub(kind, schema, system, user):
        calls.append(user)
        if len(calls) == 1:
            return _out(NID, f"the registry should reflect {NID}")
        return _out(NID, f"claim {NID} stands on record too")

    got = _repair(stub)
    assert len(calls) == 2
    assert "YOUR PREVIOUS ATTEMPT was rejected" in calls[1]
    assert "'should'" in calls[1]
    assert got == f"claim {NID} stands on record too"


def test_bare_number_ids_are_discarded_not_normalized():
    """A reply keyed to a bare numeric id is discarded, the node stays
    failing with the exact-id error, and after the budget the raise names
    it."""
    calls = []

    def stub(kind, schema, system, user):
        calls.append(user)
        return _out(NID.replace("node-", ""), f"claim {NID} stands on record")

    try:
        _repair(stub)
        raise AssertionError("should have raised")
    except ValueError as e:
        assert NID in str(e) and "EXACTLY this id" in str(e)
    assert len(calls) == 2


def test_duplicate_of_a_case_proposition_rejected():
    other = next(n for n in CHUNK["own"] if n != NID)

    def stub(kind, schema, system, user):
        return _out(NID, CASE[other])           # verbatim copy of a chunkmate

    try:
        _repair(stub)
        raise AssertionError("should have raised")
    except ValueError as e:
        assert NID in str(e) and "duplicates" in str(e)


def test_word_bounds_reach_the_repair():
    calls = []

    def stub(kind, schema, system, user):
        calls.append(user)
        if len(calls) == 1:
            return _out(NID, "too short")
        return _out(NID, f"claim {NID} is attested by three separate "
                         f"registries kept in the town")

    got = _repair(stub, min_words=10, max_words=30)
    assert len(calls) == 2 and got.startswith(f"claim {NID}")
