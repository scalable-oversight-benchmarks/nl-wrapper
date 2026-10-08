"""Number semantics (calibration.SEMANTICS). The input graph's `lr` and
`prior` fields are what probability-flow computes with — per edge an ODDS
RATIO (the multiplier on the target's odds when the evidence holds vs when
it does not) and per node a BASELINE probability (the node given none of
its evidence) — and every worded rendering of a number picks its gloss by
the mode: "odds" (default) says exactly that; "lr" reproduces the legacy
likelihood-ratio / marginal-prior wording byte-for-byte. The numbers are
never converted. Offline."""
import json
from pathlib import Path

import pytest

from nl_wrapper import calibration as C
from nl_wrapper import describe, pf_core, pipeline, qc, reasons, viewer
from nl_wrapper.client import LLMClient

GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())
GLOSSARY = {n["id"]: f"claim {n['id']} holds" for n in GRAPH["nodes"]}
NOLOG = {"log": lambda *a, **k: None}


def _recording(kinds, prompts, systems):
    base = pipeline.oracle_mock(GRAPH)

    def stub(kind, schema, system, user):
        kinds.append(kind)
        prompts.append((kind, user))
        systems.append((kind, system))
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


# ── the modes ──────────────────────────────────────────────────────────────

def test_modes_and_validation():
    assert C.DEFAULT_SEMANTICS == "odds"
    # "factors" is the probability-flow 1.2 document reading (see
    # tests/test_causal_graph_pipeline.py); it is rejected on a 0.x graph
    assert set(C.SEMANTICS) == {"odds", "lr", "factors"}
    with pytest.raises(ValueError, match="factors"):
        pipeline.run(LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH,
                     semantics="factors", **NOLOG)
    for bad in ("bayes", None, ""):
        with pytest.raises(ValueError):
            C.check_semantics(bad)
    with pytest.raises(ValueError):
        describe.node_fuzzy({"id": "x", "ntype": "ordinary", "prior": 0.5},
                            "P.", semantics="bayes")
    with pytest.raises(ValueError):
        describe.enrich(GRAPH, GLOSSARY, semantics="bayes")
    with pytest.raises(ValueError):
        pipeline.run(LLMClient(mock=pipeline.oracle_mock(GRAPH)), GRAPH,
                     semantics="bayes", **NOLOG)


def test_semantics_summary_names_the_readings():
    odds = C.semantics_summary("odds")
    assert "ODDS RATIO" in odds and "BASELINE" in odds
    lr = C.semantics_summary("lr")
    assert "LIKELIHOOD RATIO" in lr and "PRIOR" in lr


# ── edge number: the effect phrase ─────────────────────────────────────────

def test_edge_effect_phrase_per_mode():
    odds_for = C.lr_effect_phrase(7.6, "node-3")
    assert odds_for == ("promotes node-3 (firm) — if it holds, it multiplies "
                        "the odds that node-3 is true by 7.6x, relative to "
                        "it not holding")
    odds_against = C.lr_effect_phrase(1 / 7.6, "node-3")
    assert odds_against.startswith("inhibits node-3 (firm) — ")
    assert "divides the odds that node-3 is true by 7.6x" in odds_against
    # the legacy wording, verbatim, on request
    lr_for = C.lr_effect_phrase(7.6, "node-3", "lr")
    assert lr_for == ("firm evidence for node-3 — if established, this "
                      "evidence is 7.6x more likely to occur if node-3 is "
                      "true than if node-3 is false")
    lr_against = C.lr_effect_phrase(1 / 7.6, "node-3", semantics="lr")
    assert "7.6x more likely to occur if node-3 is false" in lr_against
    # magnitude formatting is shared: one decimal below 10, integer above
    assert "by 12x" in C.lr_effect_phrase(12.3, "t")
    assert "by 2x" in C.lr_effect_phrase(2.0, "t")
    # the band word is the same calibrated vocabulary either way
    for lr in (1.2, 2.0, 3.0, 5.0, 8.0, 12.0, 40.0):
        w = C.lr_to_phrase(lr)[1]
        assert C.lr_effect_phrase(lr, "t").startswith(f"promotes t ({w})")
        assert C.lr_effect_phrase(lr, "t", "lr").startswith(w)
    # the odds gloss used in the generation user messages is mode-neutral
    assert C.odds_phrase(7.0) == "multiplies the odds by roughly 7x"


# ── node number: the template sentence ─────────────────────────────────────

def test_node_sentence_per_mode_and_role():
    n = {"id": "x", "ntype": "ordinary", "prior": 0.72}
    q = "“It rained”"
    # odds, something bears on the node (or unknown): conditional baseline
    assert describe.node_fuzzy(n, "It rained.", internal=True) == (
        f"If none of the causes the case puts forward for it held, the "
        f"claim {q} would be likely to be true.")
    assert describe.node_fuzzy(n, "It rained.") == \
        describe.node_fuzzy(n, "It rained.", internal=True)
    # odds, a root (a node with no parents): its plain probability
    assert describe.node_fuzzy(n, "It rained.", internal=False) == (
        f"Taken on its own, the claim {q} is likely to be true.")
    # every band has a conditional rendering
    for p in (0.0, 0.05, 0.3, 0.5, 0.7, 0.9, 1.0):
        s = describe.node_fuzzy({"id": "x", "ntype": "ordinary", "prior": p},
                                "P.")
        assert s.startswith("If none of the causes") and (
            "would" in s or "could not" in s), s
    # hyp
    hyp = {"id": "r", "ntype": "hypothesis", "prior": 0.39}
    assert describe.node_fuzzy(hyp, "Guilty.") == (
        "The question in dispute: “Guilty”. If none of the causes the case "
        "puts forward held, it would be unlikely to be true, but plausible.")
    assert describe.node_fuzzy(hyp, "Guilty.", semantics="lr") == (
        "The question in dispute: “Guilty”. Before any evidence is weighed, "
        "it is unlikely to be true, but is plausible.")
    # axioms are mode-independent
    ax = {"id": "a", "ntype": "axiomatic", "prior": 1.0}
    assert describe.node_fuzzy(ax, "P.") == \
        describe.node_fuzzy(ax, "P.", semantics="lr")
    # legacy sentence unchanged, whatever `internal` says
    for internal in (None, True, False):
        assert describe.node_fuzzy(n, "It rained.", semantics="lr",
                                   internal=internal) == (
            f"Before the other evidence in the case is weighed, the claim "
            f"{q} is likely to be true.")
    # blurb composition keeps working in both modes
    both = describe.node_fuzzy(n, "It rained.", blurb="A registry says this")
    assert both.startswith("A registry says this. Overall, if none of")


def test_enrich_marks_semantics_and_uses_graph_structure():
    out = describe.enrich(GRAPH, GLOSSARY)
    assert out["semantics"] == "odds"
    fed = {e["target"] for e in GRAPH["edges"]}
    fed |= {c["target"] for c in GRAPH.get("conjunctions") or []}
    for n in out["nodes"]:
        nt = n.get("ntype", "ordinary")
        if nt == "axiomatic":
            continue
        if nt == "hypothesis":
            assert "If none of the causes the case puts forward held" in n["fuzzy"]
        elif n["id"] in fed:
            assert n["fuzzy"].startswith("If none of the causes the case "
                                         "puts forward for it"), n
        else:
            assert n["fuzzy"].startswith("Taken on its own"), n
    # the edge template never states what the number is a ratio of, so it
    # is identical in both modes
    lr = describe.enrich(GRAPH, GLOSSARY, semantics="lr")
    assert lr["semantics"] == "lr"
    for a, b in zip(out["edges"], lr["edges"]):
        assert a["fuzzy"] == b["fuzzy"]
    for n in lr["nodes"]:
        if n.get("ntype", "ordinary") == "ordinary":
            assert n["fuzzy"].startswith("Before the other evidence")
    # the native superset carries the key too
    native = pf_core._to_native(GRAPH["nodes"], GRAPH["edges"],
                                GRAPH.get("conjunctions"))
    assert pf_core.graft_native(native, out)["semantics"] == "odds"
    assert pf_core.graft_native(native, lr)["semantics"] == "lr"


# ── the prompt passages that DEFINE a number ───────────────────────────────

def test_prompt_definitions_swap_and_nothing_else():
    # edge gate: legacy constant == "lr" mode; "odds" mode swaps exactly the
    # definitional paragraph
    assert qc.lr_gate_system("lr") == qc.LR_GATE_SYSTEM
    odds = qc.lr_gate_system("odds")
    assert "ODDS RATIO" in odds
    assert "odds(Y given X) / odds(Y given not-X)" in odds
    assert "P(X given Y)" not in odds and "Bayes factor" not in odds
    assert odds.replace(C.strength_definition("odds"),
                        C.strength_definition("lr")) == qc.LR_GATE_SYSTEM
    # prior gate
    assert qc.prior_gate_system("lr") == qc.PRIOR_GATE_SYSTEM
    podds = qc.prior_gate_system("odds")
    assert "none of the causes the case puts forward for it" in podds
    assert "before any other evidence in the case is considered" not in podds
    assert podds.replace(C.prior_definition("odds"),
                         C.prior_definition("lr")) == qc.PRIOR_GATE_SYSTEM
    # blurb writer
    assert reasons.prior_system("lr") == reasons.PRIOR_SYSTEM
    bodds = reasons.prior_system("odds")
    assert "when NONE of the causes the case puts forward for it hold" \
        in bodds
    assert "BEFORE any of the case's other evidence is weighed" not in bodds
    assert bodds.replace(C.blurb_brief("odds"),
                         C.blurb_brief("lr")) == reasons.PRIOR_SYSTEM
    # the vocabulary header follows the mode
    assert "baseline likelihood" in C.vocabulary_block()
    assert "prior probability" in C.vocabulary_block("lr")


def test_ledger_lines_follow_the_mode():
    e = next(e for e in GRAPH["edges"] if not C.is_legacy_strict(e))
    assert "the odds that" in reasons.edge_case_line(e, "text")
    assert "more likely to occur" in reasons.edge_case_line(e, "text", "lr")
    ask = "\n".join(reasons.combined_edge_ask_lines(e, e["source"]))
    assert "the odds that" in ask
    ask_lr = "\n".join(reasons.combined_edge_ask_lines(e, e["source"], "lr"))
    assert "more likely to occur" in ask_lr
    # strict edges have no number to spell out in either mode
    s = next(e for e in GRAPH["edges"] if C.is_legacy_strict(e))
    assert reasons.edge_case_line(s) == reasons.edge_case_line(s, None, "lr")


# ── end to end: the mode reaches every prompt and every output ─────────────

@pytest.mark.parametrize("sem", ["odds", "lr"])
def test_pipeline_threads_semantics_everywhere(sem):
    kinds, prompts, systems = [], [], []
    client = LLMClient(mock=_recording(kinds, prompts, systems))
    res = pipeline.run(client, GRAPH, semantics=sem, **NOLOG)
    assert res["semantics"] == sem
    assert res["gold"]["semantics"] == sem
    assert res["qc"]["semantics"] == sem
    by_kind = {}
    for k, s in systems:
        by_kind.setdefault(k, set()).add(s)
    assert by_kind["qc_lr"] == {qc.lr_gate_system(sem)}
    assert by_kind["qc_prior"] == {qc.prior_gate_system(sem)}
    for s in by_kind["prior_blurbs"]:
        assert s.startswith(reasons.prior_system(sem))
    # the combined annotation ledger spells the numbers out per mode
    users = "\n".join(u for k, u in prompts
                      if k in ("annotate_edges", "annotate_edges_uc"))
    if sem == "odds":
        assert "the odds that" in users and "more likely to occur" not in users
    else:
        assert "more likely to occur" in users and "the odds that" not in users
    # every generated text is judged by the same oracle either way: the
    # mode changes wording, never the numbers or the QC outcome
    assert res["qc"]["final"]["unreasoned_edges"] == []
    for n in res["gold"]["nodes"]:
        if n.get("ntype", "ordinary") == "ordinary":
            assert n["prior_template"].startswith(
                ("If none of the causes", "Taken on its own")
                if sem == "odds" else "Before the other evidence")


def test_checkpoint_records_semantics_and_resume_warns(tmp_path):
    ck = tmp_path / "decoration_checkpoint.json"
    client = LLMClient(mock=pipeline.oracle_mock(GRAPH))
    pipeline.run(client, GRAPH, checkpoint_path=str(ck), **NOLOG)
    assert json.loads(ck.read_text())["semantics"] == "odds"
    lines = []
    pipeline.run(client, GRAPH, checkpoint_path=str(ck), resume=True,
                 semantics="lr", log=lines.append)
    joined = "\n".join(lines)
    assert "RESUMED from checkpoint" in joined
    assert "WARNING: checkpoint written under number semantics 'odds'" \
        in joined
    # the resumed run re-saved the checkpoint under ITS mode; resuming
    # again in that same mode raises no warning
    assert json.loads(ck.read_text())["semantics"] == "lr"
    lines.clear()
    pipeline.run(client, GRAPH, checkpoint_path=str(ck), resume=True,
                 semantics="lr", log=lines.append)
    assert "WARNING: checkpoint" not in "\n".join(lines)


def test_viewer_reads_the_graph_key(tmp_path):
    out = describe.enrich(GRAPH, GLOSSARY, semantics="lr")
    page = viewer.write_viewer(out, tmp_path / "v.html").read_text()
    assert '"semantics": "lr"' in page and "likelihood ratio" in page
    out = describe.enrich(GRAPH, GLOSSARY)
    page = viewer.write_viewer(out, tmp_path / "w.html").read_text()
    assert '"semantics": "odds"' in page and "odds ratio" in page
