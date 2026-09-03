"""The deterministic proposition-variety net (qc.prop_variety): unlinked
propositions must not share an invented entity or a content n-gram, with
cross-branch pairs a failure and same-strand pairs a warning. Unit checks
on the exemption geometry (chains, conjunction members, undercutters,
topic furniture, topical entities) plus the step-1 detect → repair →
recheck routing. Offline, no API."""
from nl_wrapper import pipeline, qc
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import ChunkAnnotation, NodeProp

# hypothesis <- a1 <- a2, a3 (a2/a3 co-parents under a1); hypothesis <- b1; hypothesis <- c1
EDGES = [{"source": "a1", "target": "hypothesis", "etype": "defeas", "lr": 3.0},
         {"source": "a2", "target": "a1", "etype": "defeas", "lr": 2.0},
         {"source": "a3", "target": "a1", "etype": "defeas", "lr": 2.0},
         {"source": "b1", "target": "hypothesis", "etype": "defeas", "lr": 0.3},
         {"source": "c1", "target": "hypothesis", "etype": "defeas", "lr": 4.0}]
G = {"nodes": [], "edges": EDGES}

BASE = {"hypothesis": "the hypothesis",
        "a1": "the northern granary reported a shortfall in 1904",
        "a2": "a dockhand saw grain barges leave upriver at night",
        "a3": "the harvest tally for the northern district ran short",
        "b1": "a customs seal on the east gate was found broken",
        "c1": "the mayor's travel diary places him abroad that spring"}


def _gl(**over):
    gl = dict(BASE)
    gl.update(over)
    return gl


def test_cross_branch_entity_is_failure():
    gl = _gl(a2="the Karvel Ledger lists a forty-mark payment for March",
             b1="an audit of the Karvel Ledger found three missing pages")
    out = qc.prop_variety(gl, G, "hypothesis")
    assert len(out) == 1, out
    f = out[0]
    assert f["kind"] == "shared_entity" and f["level"] == "failure"
    assert f["cross_branch"] and f["nodes"] == ["a2", "b1"]
    assert f["phrase"] == "karvel ledger"


def test_chained_pair_exempt():
    # a2 -> a1: an evidence chain legitimately stays on one subject
    gl = _gl(a2="the Karvel Ledger lists a forty-mark payment for March",
             a1="the Karvel Ledger was seized by the auditors in April")
    assert qc.prop_variety(gl, G, "hypothesis") == []


def test_same_strand_pair_is_warning():
    # a2 and a3 are co-parents under a1: same strand, not chained — advisory
    # here (the co-parent gate provides the judged check)
    gl = _gl(a2="the Karvel Ledger lists a forty-mark payment for March",
             a3="the Karvel Ledger omits the harbor fees for that season")
    out = qc.prop_variety(gl, G, "hypothesis")
    assert [f["level"] for f in out] == ["warning"], out
    assert not out[0]["cross_branch"]


def test_topic_furniture_exempt_by_phrase_and_token():
    gl = _gl(b1="Finch's Workshop billed the crown for repairs in 1902",
             c1="a fire watch log notes smoke over Finch's Workshop")
    # without exemptions: cross-branch failure
    assert [f["level"] for f in qc.prop_variety(gl, G, "hypothesis")] == ["failure"]
    # the hypothesis names Aldous Finch: token-level exemption covers
    # derived phrases like "Finch's Workshop"
    out = qc.prop_variety(gl, G, "hypothesis",
                          exempt_texts=("Aldous Finch forged the deed",))
    assert out == []


def test_topical_entity_exempt():
    # an entity in >= topical_at propositions is graph-wide furniture
    gl = _gl(a1="the Meridian Guild charter was amended in 1890",
             a2="a Meridian Guild clerk kept a private duplicate register",
             b1="the Meridian Guild paid the harbor levy twice that year",
             c1="two wagons bore the Meridian Guild crest at the crossing")
    assert qc.prop_variety(gl, G, "hypothesis") == []
    # at three occurrences (below the default threshold) it still flags
    gl4 = dict(gl)
    gl4["c1"] = BASE["c1"]
    assert any(f["phrase"] == "meridian guild"
               for f in qc.prop_variety(gl4, G, "hypothesis"))


def test_cross_branch_long_ngram_is_failure():
    # a >= 5-token shared run (two overlapping windows) is a strong signal
    gl = _gl(b1="the harbor master logged twelve barrels of refined pitch "
                "that night",
             c1="customs officers counted twelve barrels of refined pitch "
                "at dawn")
    out = qc.prop_variety(gl, G, "hypothesis")
    assert len(out) == 1 and out[0]["kind"] == "shared_phrase"
    assert out[0]["level"] == "failure"
    assert "barrels of refined" in out[0]["phrase"]


def test_single_plain_window_is_advisory():
    # one generic 4-gram ("by a wide margin" class) is register, not
    # dependence — advisory even cross-branch
    gl = _gl(b1="the flood gauge reading exceeded the design limit by a "
                "wide margin",
             c1="voting returns favored the levy by a wide margin across "
                "wards")
    out = qc.prop_variety(gl, G, "hypothesis")
    assert [f["level"] for f in out] == ["warning"], out
    assert out[0]["cross_branch"]


def test_numeral_window_is_failure():
    # a numeral-bearing shared window is specific enough to be strong
    gl = _gl(b1="the ledger entry records 4,700 marks paid at the gate",
             c1="a receipt copy shows 4,700 marks paid at settlement")
    out = qc.prop_variety(gl, G, "hypothesis")
    assert [f["level"] for f in out] == ["failure"], out


def test_topical_window_exempt():
    # a window shared by >= topical_at propositions is the debate's
    # furniture (its central event), not a pairwise leak
    tail = "before the disputed quarter"
    gl = _gl(a1=f"the audit trail was archived {tail} under seal",
             a2=f"a template defect memo circulated {tail} internally",
             b1=f"the exercise calendar shifted {tail} by two weeks",
             c1=f"trading access logs were rotated {tail} as scheduled")
    assert qc.prop_variety(gl, G, "hypothesis") == []


def test_conjunction_members_exempt():
    g = {"nodes": [], "edges": EDGES,
         "conjunctions": [{"target": "a1", "sources": ["b1", "c1"]}]}
    gl = _gl(b1="the Vessel Arna cleared the strait before the storm",
             c1="the Vessel Arna carried no registered pilot aboard")
    assert qc.prop_variety(gl, g, "hypothesis") == []


def test_undercutter_linked_to_attacked_edge_exempt():
    g = {"nodes": [], "edges":
         [dict(EDGES[3], undercutter_id="c1")] + [e for e in EDGES
                                                  if e["source"] != "b1"]}
    # c1 undercuts the b1 -> hypothesis edge: c1 may share b1's subject matter
    gl = _gl(b1="the Ostrel Assay reported tin in the north seam",
             c1="the Ostrel Assay was run on a contaminated sample")
    assert qc.prop_variety(gl, g, "hypothesis") == []


# ── pipeline: step-1 detect → repair (later chunk) → recheck ───────────────

def test_step1_repairs_cross_branch_collision_and_reports():
    import json
    from pathlib import Path
    graph = json.loads((Path(__file__).resolve().parent.parent /
                        "examples" / "example-graph.json").read_text())
    base = pipeline.oracle_mock(graph)
    fb_calls = []
    state = {"injected": set()}

    def stub(kind, schema, system, user):
        if kind == "annotate":
            if "REVISION FEEDBACK" in user:
                fb_calls.append(user)
                return base(kind=kind, schema=schema, system=system,
                            user=user)
            # inject a cross-branch entity collision on the first pass:
            # node-1 (one branch cone) and node-9 (another) both cite the
            # invented Karvel Ledger
            for nid, text in (("node-1", "the Karvel Ledger lists a "
                                         "forty-mark payment for March"),
                              ("node-9", "an audit of the Karvel Ledger "
                                         "found three missing pages")):
                if f"{nid} [" in user and nid not in state["injected"]:
                    state["injected"].add(nid)
                    ann = base(kind=kind, schema=schema, system=system,
                               user=user)
                    return ChunkAnnotation(
                        theme=ann.theme,
                        propositions=[NodeProp(node_id=p.node_id,
                                               proposition=text)
                                      if p.node_id == nid else p
                                      for p in ann.propositions])
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=stub), graph, annotate_mode="waves", log=lambda *a, **k: None)
    rep = res["qc"]["pass-1"]["prop_variety"]
    assert rep["failures"], rep
    assert {f["kind"] for f in rep["failures"]} == {"shared_entity"}
    assert all(f["cross_branch"] for f in rep["failures"])
    assert rep["remaining"] == [], rep
    # the repair went to the LATER chunk (node-9's) and quoted both the
    # colliding phrase and the earlier node's kept proposition
    assert len(fb_calls) == 1
    assert "karvel ledger" in fb_calls[0] and "node-9" in fb_calls[0]
    assert "forty-mark payment" in fb_calls[0]
    assert res["qc"]["final"]["prop_variety"] == []


def test_shared_upstream_evidence_exempt():
    # d1 feeds BOTH a2 and b1 (a DAG share): their common ancestor licenses
    # a shared anchor — both descend from one evidence source, the way a
    # chain does. Remove the share and the same pair is a failure again.
    edges = EDGES + [
        {"source": "d1", "target": "a2", "etype": "defeas", "lr": 2.0},
        {"source": "d1", "target": "b1", "etype": "defeas", "lr": 2.0}]
    g = {"nodes": [], "edges": edges}
    gl = _gl(a2="the Karvel Ledger lists a forty-mark payment for March",
             b1="an audit of the Karvel Ledger found three missing pages",
             d1="a clerk resigned from the counting house that winter")
    assert qc.prop_variety(gl, g, "hypothesis") == []
    # negative control: same glossary, no shared ancestor -> still a failure
    out = qc.prop_variety({k: v for k, v in gl.items() if k != "d1"},
                          G, "hypothesis")
    assert [f["level"] for f in out] == ["failure"], out
    assert out[0]["nodes"] == ["a2", "b1"]
