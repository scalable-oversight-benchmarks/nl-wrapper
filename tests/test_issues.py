"""The issues file for outsiders (nl_wrapper.issues; docs/issues-format.md):
built from the QC report's final section and the decorated document, with
public kinds, the three statuses, items quoted from the document, plain
summaries; the outsider files (final-graph.json with metadata.issues,
final-issues.json / .md, final-viewer.html built from the file alone)."""
import json

import pytest
from _support import needs_pf

from nl_wrapper import catalogue, issues, pipeline, viewer
from nl_wrapper.client import LLMClient
from nl_wrapper.document import issue_targets
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock


@pytest.fixture(scope="module")
def decorated():
    from _cg_fixture import build, ids
    g = build()
    doc = g.to_json()
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc, qc=False,
                       log=lambda *_: None, seed_topic=MOCK_TOPIC)
    return ids(g), res["document"]


def _final(i):
    A, B, C, H = i["A"], i["B"], i["C"], i["H"]
    return {"final": {
        "duplicate": [],
        "cluster_gate": {"remaining": [{
            "check": "cluster_gate", "nodes": [A, C], "carrier": "One shared yard",
            "note": "B's grant takes in A's yard", "votes": {"coupled": 2, "uncoupled": 0},
            "confirmed": True}], "advisory": [], "gate_errors": []},
        "isolation_gate": {"remaining": [], "gate_errors": [], "advisory": [
            {"check": "isolation_gate", "node": A, "held": [], "confirmed": True,
             "advisory": True, "measure_only": True,
             "links": [{"other": C, "inference": "one implies the other", "carrier": "w",
                        "carrier_in": A}]},
            {"check": "isolation_gate", "node": C, "held": [], "advisory": True,
             "links": [{"other": A, "inference": "x"}]}]},
        "edge_gate": {"remaining": [{
            "check": "edge_gate", "source": B, "target": H, "kind": "magnitude",
            "note": "judge landed 2 bands from gold (powerful vs moderate); "
                    "CONFIRMED (2 of 3 judgments)"}], "advisory": [], "gate_errors": []},
        "restatement_gate": {"remaining": [{
            "check": "restatement_gate", "source": B, "target": H, "kind": "presupposes",
            "presupposed": "'the yard'", "tally": "2 of 2 judgments", "final_pass": True,
            "note": "the outcome's wording takes for granted what the cause asserts"}],
            "advisory": [], "gate_errors": []},
        "credence_gate": {"remaining": [], "advisory": [], "gate_errors": [
            {"check": "credence_gate", "node": A, "note": "judge call failed"}]},
        "coverage": {"restatement_gate": {"items": 3, "unjudged_final": []},
                     "credence_gate": {"items": 3, "unjudged_final": []}},
        "judge_failures": {"credence_gate": [{"item": A, "error": "judge call failed"}]},
        "final_pass": {"checks": {"restatement_gate": {"rejudged": 1, "failures": 1,
                                                       "advisory": 0, "gate_errors": 0}}},
        "warnings": {"entity_names": [{"kind": "name_conflict"}]},
        "issues": 3}}


@needs_pf
def test_the_issues_file_speaks_to_outsiders(decorated):
    i, text = decorated
    A, B, C, H = i["A"], i["B"], i["C"], i["H"]
    f = issues.pipeline_issues(text, _final(i), graph="g")
    raw = issues.pipeline_findings(text, _final(i), graph="g")
    assert f["format"] == "nl-wrapper/issues" and f["produced_by"] == "pipeline"
    assert f["version"] == 2
    # a measure-only check's confirmed finding is unresolved, with why
    # (user, 2026-11-05: no "known")
    assert f["counts"]["unresolved"] == 4 and f["counts"]["disputed"] == 0
    # a judge call that failed leaves its text without a verdict: an issue
    # of its own part (D-177), no longer only the run report's
    assert f["counts"]["not_judged"] == 1
    assert "known" not in f["counts"]
    # the four parts of the file (D-177); a flag only one judgment raised is
    # dismissed: counted by the findings, in no file
    assert set(f["counts"]) == {"unresolved", "disputed", "not_rechecked", "not_judged",
                                "by_impact"}
    assert raw["unconfirmed"] == 1 and "not_shown" not in f
    by = {x["kind"]: x for x in f["issues"]}
    assert set(by) == {"link_strength", "cross_strand_coupling", "claims_inform_each_other",
                       "restatement", "starting_credence"}
    nj = by["starting_credence"]
    assert (nj["status"], nj["note"]) == ("not_judged", issues.NOT_JUDGED_NOTE)
    assert nj["summary"] == "The starting credence check gave no verdict here."
    assert "report_restates_claim" not in json.dumps(f["kinds"])
    # numbered by group, then kind: text and numbers come first
    assert [x["id"] for x in f["issues"]] == [f"I{n}" for n in range(1, 6)]
    assert f["issues"][0]["kind"] == "link_strength"
    edge = by["link_strength"]
    assert edge["summary"] == ("The link account reads as powerful; "
                               "the number behind it is moderate.")
    assert edge["items"][0]["type"] == "link" and edge["items"][0]["id"] == f"{B}->{H}"
    assert edge["items"][0]["text"]                 # the account as it stands
    cl = by["cross_strand_coupling"]
    assert {x["id"] for x in cl["items"]} == {A, C}
    # the tally is the findings' (the ledger's), not the outsider file's
    assert "judgments" not in cl and "origin" not in cl
    assert next(x for x in raw["issues"]
                if x["kind"] == "cross_strand_coupling")["judgments"] == "2 of 2"
    assert cl["summary"].startswith(f"{A} and {C} share an unstated fact: One shared yard")
    assert f"{C}'s grant takes in {A}'s yard" in cl["details"][-1]["text"]
    iso = by["claims_inform_each_other"]
    assert iso["status"] == "unresolved" and "never repairs" in iso["note"]
    assert by["link_strength"]["note"] == issues.WHY_OPEN["repairs"]
    # found by stage 2's final judgment: no repair was left
    assert by["restatement"]["note"] == issues.WHY_OPEN["final_pass"]
    # no review graded it: no impact
    assert iso["impact"] is None and set(iso) == {"id", "kind", "status", "impact", "items",
                                                  "summary", "details", "note"}
    assert by["restatement"]["summary"] == f"{H}'s wording takes for granted what {B} asserts."
    for x in f["issues"]:                            # no internal names reach an outsider
        for word in ("gold", "CONFIRMED", "_gate", "advisory", "carrier_in"):
            assert word not in x["summary"], (word, x["summary"])
    assert f["kinds"]["starting_credence"]["found"] == 1
    assert issues.identity(cl) == ("cross_strand_coupling", tuple(sorted((A, C))))
    md = issues.render_md(f)
    assert md.startswith("# Issues: g") and "4 unresolved · 0 disputed" in md
    assert "0 not re-checked · 1 not judged" in md and "rechecked" not in md
    assert "Note: Stage 2 measures this check" in md
    assert "## Unresolved — 4" in md and "- **I1** · Not graded · Link strength" in md


@needs_pf
def test_the_outsider_files(decorated, tmp_path):
    """final-graph.json carries metadata.issues where it carried the
    internal metadata.unresolved, and says what decorated it;
    final-viewer.html is the outsider's viewer: read from the final graph
    and its issues file alone, in their words, the issues folded by status
    and then by impact, with nothing of the pipeline's own terms."""
    i, text = decorated
    A, B, H = i["A"], i["B"], i["H"]
    doc = json.loads(text)
    doc["variables"][0].setdefault("metadata", {})["unresolved"] = ["cluster_gate: x"]
    written = issues.write_final(tmp_path, json.dumps(doc), _final(i), graph="g",
                                 log=lambda *_: None)
    assert written[:3] == ["final-graph.json", "final-issues.json", "final-issues.md"]
    g = json.loads((tmp_path / "final-graph.json").read_text())
    assert not any("unresolved" in (x.get("metadata") or {}) for x in g["variables"] + g["edges"])
    V = {v["id"]: v for v in g["variables"]}
    assert {x["kind"] for x in V[A]["metadata"]["issues"]} >= {"cross_strand_coupling"}
    E = {(e["source"], e["target"]): e for e in g["edges"]}
    assert {x["kind"] for x in E[(B, H)]["metadata"]["issues"]} == {"link_strength", "restatement"}
    import nl_wrapper
    assert g["metadata"]["decorated_by"] == {"tool": "nl-wrapper", "issues": "final-issues.json",
                                             "version": nl_wrapper.__version__}
    f = json.loads((tmp_path / "final-issues.json").read_text())
    assert f["document"] == "final-graph.json"
    if "final-viewer.html" in written:
        page = (tmp_path / "final-viewer.html").read_text()
        data = json.loads(page.split("const DATA = ", 1)[1].split(";</script>", 1)[0])
        iss = data["issues"]
        assert iss["mode"] == "final" and iss["title"] == "Issues"
        assert iss["counts"] == {"unresolved": 4, "disputed": 0,
                                 "not_rechecked": 0, "not_judged": 1}
        assert iss["status"]["not_rechecked"][0] == "not re-checked"
        refs = [r[0] for c in iss["items"] for r in c["refs"]]
        assert any(r.startswith("edge:") for r in refs) and f"node:{A}" in refs
        # every issue by its id. A fold for unresolved and for disputed
        # always, for not judged because it holds one, none for not
        # re-checked; inside each, a fold per impact (the page's script)
        assert [c["id"] for c in iss["items"]] == [x["id"] for x in f["issues"]]
        assert iss["shown"] == ["unresolved", "disputed", "not_judged"]
        assert "Issues · 4 unresolved · 1 not judged" in page
        assert "byImpact(s, mine)" in viewer.JS_FINAL
        assert "look at first" not in page and "salient" not in page
        # what the review fixed or dismissed is not an outsider's to see
        assert "settled" not in iss and "Settled" not in page
        # nothing of the pipeline's own vocabulary, and no alarm
        shown = page.split("<script>const DATA", 1)[0] + viewer.JS_FINAL
        for word in ("QC", "qc_report", "pf's", "metadata.", "Decorations",
                     "unconfirmed", "judge error", "advisory", "stage 2", "⚠"):
            assert word not in shown, word
        # an item's description is ONE text given three ways, picked by a
        # switch (D-199): never three texts stacked
        assert "One description, shown three ways:" in viewer.JS_FINAL
        assert all(f"{k}:['{k.capitalize()}'" in viewer.JS_FINAL
                   for k in ("numeric", "template", "fuzzy"))
        assert "In numbers" not in viewer.JS_FINAL and "as written" not in viewer.JS_FINAL


def test_a_claims_box_shows_a_phrase_of_its_own_words():
    """The picture's boxes: a claim's id and a PHRASE of the claim, the run
    of consecutive words that holds most of what tells it from the other
    claims (D-191 left the picture with ids only; loose words, "air garden
    propped", read badly: the user, 2026-11-12). A word most claims share
    (the case's subject) and filler words count for nothing, the run starts
    and ends on a word that counts and never ends on a possessive; the
    viewer's box takes it on one line or two."""
    from nl_wrapper import cg_tree
    claims = {"n1": "The Marchhouse cellar's 1911 lots were drawn from their bins and recorked.",
              "n2": "The Marchhouse kitchen range flue ran up the cellar's lower vault wall.",
              "n3": "The Marchhouse cellar's 1911 lots are counterfeit"}
    assert cg_tree.short_labels(claims) == {
        "n1": "drawn from their bins", "n2": "kitchen range flue", "n3": "counterfeit"}
    two = cg_tree.short_labels(claims, lines=2)
    assert two["n1"] == "drawn from their bins and recorked"
    assert cg_tree.wrap_label(two["n1"]) == ["drawn from their", "bins and recorked"]
    assert cg_tree.wrap_label(two["n3"]) == ["counterfeit"]
    for label in two.values():
        assert all(len(line) <= cg_tree.LABEL_CHARS for line in cg_tree.wrap_label(label))
    # never ending on a possessive, unless the claim ends there; accents kept
    own = cg_tree.short_labels({"n1": "The lots were lodged in the county bank's strongroom",
                                "n2": "Racks bore the château's marks"}, lines=2)
    assert own["n1"].endswith("strongroom") and "château's marks" in own["n2"]
    # one word longer than the line is cut; a shorter stretch is preferred to that
    long = cg_tree.short_labels({"n1": "Supercalifragilisticexpialidocious"})
    assert len(long["n1"]) == cg_tree.LABEL_CHARS and long["n1"].endswith("…")
    assert cg_tree.short_labels({"n1": "Extraordinarily wrought-iron-bound consignments "
                                       "arrived"})["n1"] == "consignments arrived"
    # the plain picture carries them, on two lines where the phrase needs them
    from nl_wrapper.viewer import layout, render_svg
    data = {"nodes": {k: {"proposition": v} for k, v in claims.items()}, "edges": {}, "conj": {},
            "gates": {}, "evidence": {}, "hypothesis": "n3"}
    pos, w, h = layout(data)
    svg = render_svg(data, pos, w, h)
    assert ">drawn from their<" in svg and ">bins and recorked<" in svg and ">counterfeit<" in svg


def test_the_review_merges_under_one_identity():
    """One defect, one issue: the identity is the kind and the items it
    involves, whatever order they come in."""
    a = {"kind": "link_strength", "items": [{"id": "x"}, {"id": "y"}]}
    b = {"kind": "link_strength", "items": [{"id": "y"}, {"id": "x"}]}
    assert issues.identity(a) == issues.identity(b)
    f = issues.file_dict([{"kind": "link_strength", "status": "unresolved", "severity": "major",
                           "items": [{"id": "x"}], "summary": "s"},
                          {"kind": "link_strength", "status": "unresolved", "severity": None,
                           "items": [{"id": "z"}], "summary": "s"}],
                         document="d", produced_by="review", graph="g", hypothesis={},
                         changes={"links_renumbered": 1, "note": "n"})
    assert [x["impact"] for x in f["issues"]] == ["major", None]   # graded first
    # an issue no review graded is in no impact count
    assert f["counts"]["by_impact"] == {"major": 1}
    assert "Changes: links renumbered 1. n" in issues.render_md(f)
    assert viewer.final_issues(f, {"edges": {}})["counts"]["unresolved"] == 2


def test_the_catalogue_names_every_check_stage2_runs_and_each_places_its_findings():
    """nl_wrapper.catalogue holds what each check is; stage 2's rows say
    which checks run. They must agree: every screen and judged check has a
    catalogue row, in the pipeline's order, and every public kind a row
    names is defined. Every check places a plain finding on an item."""
    from nl_wrapper import stage2
    assert catalogue.ORDER == [*stage2.QC_DET, "unreasoned_edges", *stage2.QC_CHECKS]
    assert {d.name for d in stage2.DETS} <= set(catalogue.CHECKS)
    assert {g.report_key for g in stage2.CHECK_ROWS} == {
        c for c in catalogue.CHECKS if c.endswith("_gate")}
    assert {g.name for g in stage2.CHECK_ROWS} >= (catalogue.MEASURE_ONLY_CHECKS
                                                 | catalogue.ADVISORY_ONLY_CHECKS)
    assert all(x.kind in catalogue.KINDS for x in catalogue.CHECKS.values() if x.kind)
    assert {issues.kind_of("observation_gate", {"kind": k}) for k in ("bears_beyond", "restates")} \
        <= set(catalogue.KINDS)
    # whatever the check, a finding on a claim (or a link) is placed on it:
    # no check's findings vanish from the document's notes
    for check in catalogue.ORDER:
        got = issue_targets(check, {"node": "a", "source": "a", "target": "b", "gate": "a",
                                    "whole": "b", "item": "relation",
                                    "parts": [{"part": "a"}], "misfits": [{"part": "a"}],
                                    "links": [], "conflicts": [{"pair": ["a"]}],
                                    "nodes": ["a"], "part": "a"})
        assert got, check


# ── the items each check's finding concerns (cleanup F4) ───────────────────

TARGET_CASES = [
    ("gate_text_gate", {"gate": "g", "source": "s", "target": "t"}, [("edge", ("g", "t"))]),
    # band_words: test_calibration.test_issue_targets_for_band_words
    ("necessity_words", {"item": "evidence", "node": "a"}, [("evidence", "a")]),
    ("entity_sources", {"nodes": ["a", "b"]}, [("evidence", "a"), ("evidence", "b")]),
    ("constituent_gate", {"whole": "w", "parts": [{"part": "p"}]}, [("edge", ("p", "w"))]),
    ("definition_gate", {"whole": "w", "misfits": [{"part": "p"}, {"part": "*"}]},
     [("edge", ("p", "w")), ("node", "w")]),
    ("definition_gate", {"whole": "w", "overlaps": [{"parts": ["p", "q"]}]},
     [("node", "p"), ("node", "q")]),
    ("duplicate", {"node": "a", "same_as": "b"}, [("node", "a")]),
    ("gate_alone_gate", {"gate": "g", "target": "t"}, [("node", "g"), ("node", "t")]),
    ("isolation_gate", {"node": "a", "links": [{"other": "b"}]}, [("node", "a"), ("node", "b")]),
    ("link_consistency_gate", {"target": "t", "conflicts": [{"pair": ["a", "b"]}]},
     [("edge", ("a", "t")), ("edge", ("b", "t"))]),
    ("blurb_echo", {"node": "a"}, [("node", "a")]),
    ("constituent_screen", {"part": "p", "whole": "w"}, [("edge", ("p", "w"))]),
    # the common way (`_any_targets`)
    ("evidence_gate", {"node": "a"}, [("evidence", "a")]),
    ("edge_gate", {"source": "a", "target": "b"}, [("edge", ("a", "b"))]),
    ("credence_gate", {"node": "a"}, [("node", "a")]),
    ("cluster_gate", {"nodes": ["a", "b/evidence"]}, [("node", "a"), ("evidence", "b")]),
    ("coparent_gate", {"target": "t", "offending": ["a", "b"]}, [("node", "a"), ("node", "b")]),
    ("unreasoned_edges", "a->b", [("edge", ("a", "b"))]),
    ("stale_blurb_frames", "a", [("node", "a")]),
]


def test_every_checks_finding_names_its_items():
    wrong = {f"{c}-{i}": {"got": got, "want": want}
             for i, (c, finding, want) in enumerate(TARGET_CASES)
             if (got := issue_targets(c, finding)) != want}
    assert not wrong, wrong
