"""Every check's fingerprint holds everything its judge reads (user,
2026-11-05): a verdict goes stale when ANY text in its prompt changes, so
"re-judge the stale items" is "re-judge everything whose verdict could
differ". The drift test tags every editable text of a finished mock run with
a marker, records each item's prompts, and changes each text it finds there
in turn: the item's fingerprint must change with it. Offline: the oracle
mock answers every call.

The rule binds the fingerprint the final judgment holds an item to
(`Check.final_fp`). In the repair rounds one check is narrower by decision
(D-132, user 2026-11-09): the observation check's `fp` holds only the
report, its claim and the claims linked to it, so another report's rewrite
re-judges that report alone; the final judgment still judges every report
against the whole case."""
import copy
import json
import re
from pathlib import Path

import pytest
from _support import needs_pf

from nl_wrapper import qc
from nl_wrapper import stage2 as D
from nl_wrapper.checkpoint import rebuild_decoration
from nl_wrapper.layout import DOCUMENT_FILE
from nl_wrapper.mock import MOCK_TOPIC, oracle_mock

SHOWCASE = Path(__file__).resolve().parent.parent / "examples" / "showcase-20.causal-graph.json"
#: definitions whose parts are linked directly and through a connector
#: (D-135, D-137): the drift test runs on it too
CONNECTED = SHOWCASE.parent / "connected-definitions-20.causal-graph.json"
TAG = re.compile(r"QQ\d+Q")


def _recording_client(doc, seen):
    from nl_wrapper.client import LLMClient
    oracle = oracle_mock(json.loads(doc))

    def rec(kind, schema, system, user):
        seen.append(f"{system}\n{user}")
        return oracle(kind, schema, system, user)
    return LLMClient(mock=rec)


def _finished(tmp_path_factory, graph):
    """A finished mock run folder of `graph` (stages 1-2), and its qc
    report."""
    pytest.importorskip("probability_flow")
    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient
    folder = tmp_path_factory.mktemp("fp")
    doc = graph.read_text()
    res = pipeline.run(LLMClient(mock=oracle_mock(json.loads(doc))), json.loads(doc),
                       negate_hypothesis=False,
                       checkpoint_path=str(folder / "decoration_checkpoint.json"),
                       log=lambda *_: None, seed_topic=MOCK_TOPIC)
    (folder / DOCUMENT_FILE).write_text(res["document"])
    (folder / "qc_report.json").write_text(json.dumps(res["qc"], default=str))
    return folder, res


def _load(folder, client, tmp):
    d, _doc, _qc = rebuild_decoration(folder, client, scratch=tmp, log=lambda *_: None)
    return d


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """The showcase graph's finished mock run."""
    return _finished(tmp_path_factory, SHOWCASE)


@pytest.fixture(scope="module")
def tagged(finished, tmp_path_factory):
    """The showcase run, reloaded and tagged (`_tagged`)."""
    return _tagged(finished, tmp_path_factory)


@pytest.fixture(scope="module")
def tagged_connected(tmp_path_factory):
    """The connected-definitions graph's run, reloaded and tagged."""
    return _tagged(_finished(tmp_path_factory, CONNECTED), tmp_path_factory)


def _tagged(finished, tmp_path_factory):
    """The finished run, reloaded, with every text a check can read tagged:
    {tag: where} and the tagged glossary."""
    folder, res = finished
    seen = []
    d = _load(folder, _recording_client(res["document"], seen), tmp_path_factory.mktemp("t"))
    src, gl = {}, dict(d.glossary)

    def tag(where):
        t = f"QQ{len(src)}Q"
        src[t] = where
        return t
    for k in list(gl):
        gl[k] = f"{tag(('claim', k))} {gl[k]}"
    for name in ("relations", "blurbs", "gate_texts", "constituent_texts"):
        dd = getattr(d, name)
        for k, v in list(dd.items()):
            dd[k] = (dict(v, text=f"{tag((name, k, 'text'))} {v.get('text', '')}")
                     if isinstance(v, dict) else f"{tag((name, k))} {v}")
    for k, v in list(d.evidence_texts.items()):
        d.evidence_texts[k] = {f: (f"{tag(('evidence_texts', k, f))} {x}"
                                   if isinstance(x, str) and x else x)
                               for f, x in v.items()}
    # the register's hints (none on the mock run): one strand pair; one
    # linked pair (restatement) and one isolation pair that cannot both hold
    ck = next(iter(sorted(d.cl_ids)))
    d.entity_hints[frozenset(ck)] = f"{tag(('entity_hints', frozenset(ck)))} the same ledger"
    e = d.graph["edges"][0]
    a = next(iter(sorted(d.iso_ctx)))
    for pair in ((e["source"], e["target"]), (a, d.iso_ctx[a][2][0])):
        d.conflict_hints[frozenset(pair)] = (f"{tag(('conflict_hints', frozenset(pair)))} "
                                             f"cannot both hold")
    if getattr(d.topic, "world", None):
        d.topic.world = f"{tag(('world',))} {d.topic.world}"
    client = d.client
    return d, gl, src, seen, client


def _change(d, gl, where):
    """Change one tagged text; returns the undo."""
    kind = where[0]
    if kind == "claim":
        old = gl[where[1]]
        gl[where[1]] = old + " (changed)"
        return lambda: gl.__setitem__(where[1], old)
    if kind == "world":
        old = d.topic.world
        d.topic.world = old + " (changed)"
        return lambda: setattr(d.topic, "world", old)
    dd = getattr(d, kind)
    old = dd[where[1]]
    new = copy.deepcopy(old)
    if len(where) == 3:
        new[where[2]] = new[where[2]] + " (changed)"
    else:
        new = new + " (changed)"
    dd[where[1]] = new
    return lambda: dd.__setitem__(where[1], old)


def _fingerprint_gaps(tagged, g):
    """What check `g`'s fingerprint misses: a problem with the fixture, or
    {item: texts its judge reads that its fingerprint does not hold}."""
    d, gl, src, seen, client = tagged
    if not g.enabled(d):
        return "the fixture run leaves it off"
    universe = sorted(g.universe(d, gl), key=str)
    if not universe:
        return "no item to judge"
    missing = {}
    for k in universe:
        seen.clear()
        g.run(d, client, gl, {k}, False)
        read = set(TAG.findall("\n".join(seen)))
        if not read:
            missing[D.item_name(k)] = "no prompt recorded"
            continue
        base = g.final_fp(d, k, gl)
        for t in sorted(read):
            undo = _change(d, gl, src[t])
            try:
                same = g.final_fp(d, k, gl) == base
            finally:
                undo()
            if same:
                missing.setdefault(D.item_name(k), []).append(src[t])
    return missing


@needs_pf
def test_every_fingerprint_holds_every_text_its_judge_reads(tagged, tagged_connected):
    """On the showcase graph, and on one whose definition parts are linked
    directly and through a connector (D-137: the connector's claims)."""
    gaps = {}
    for graph, t in (("showcase", tagged), ("connected-definitions", tagged_connected)):
        for g in D.CHECK_ROWS:
            gap = _fingerprint_gaps(t, g)
            # a check this graph does not exercise is the showcase's to cover
            if gap and not (graph != "showcase" and isinstance(gap, str)):
                gaps[f"{graph}: {g.name}"] = gap
    assert not gaps, f"texts each judge reads, not in its fingerprint: {gaps}"


@needs_pf
def test_only_the_observation_check_is_narrower_in_the_rounds(tagged):
    """The rounds' fingerprint (`fp`) is the final one for every check but
    the observation check (D-132)."""
    d, gl = tagged[0], tagged[1]
    wrong = {}
    for g in D.CHECK_ROWS:
        if (g.whole_fp is not None) != (g.name == "observation"):
            wrong[g.name] = "whole_fp"
        elif g.whole_fp is None and any(g.fp(d, k, gl) != g.final_fp(d, k, gl)
                                        for k in g.universe(d, gl)):
            wrong[g.name] = "fp differs from final_fp"
    assert not wrong, wrong


@needs_pf
def test_the_observation_check_reads_its_own_report_and_claims_in_the_rounds(tagged):
    """In the rounds, a report's fingerprint changes with its own source and
    observation, its claim and each claim linked to it — and with no other
    report (D-132)."""
    d, gl, src = tagged[0], tagged[1], tagged[2]
    g = D.CHECK_BY_KEY["observation_gate"]
    linked = qc.linked_claims(d.graph)
    reports = sorted(g.universe(d, gl))
    assert len(reports) > 1 and any(linked.get(k) for k in reports)
    wrong = []
    for k in reports:
        base = g.fp(d, k, gl)
        for where in src.values():
            mine = (where in (("evidence_texts", k, "source"), ("evidence_texts", k, "observation"))
                    or where[0] == "claim" and (where[1] == k or where[1] in linked.get(k, ())))
            if not (mine or where[0] == "evidence_texts"):
                continue
            undo = _change(d, gl, where)
            try:
                moved = g.fp(d, k, gl) != base
            finally:
                undo()
            if moved != mine:
                wrong.append((k, where))
    assert not wrong, wrong


@needs_pf
def test_another_reports_rewrite_rejudges_only_it_in_the_rounds(finished, tmp_path):
    """One report rewritten: a judgment in the rounds re-judges that report
    alone (against the whole case); the final judgment then re-judges every
    other report, on the whole case as it now stands."""
    from nl_wrapper.client import LLMClient
    folder, res = finished
    oracle = oracle_mock(json.loads(res["document"]))
    judged = []

    def stub(kind, schema, system, user):
        if kind == "qc_observation":
            judged.append(re.search(r"THE REPORT UNDER TEST — on (\S+):", user).group(1))
        return oracle(kind, schema, system, user)
    d = _load(folder, LLMClient(mock=stub), tmp_path)
    g = D.CHECK_BY_KEY["observation_gate"]
    obs = sorted(d.evidence_texts)
    b = obs[1]
    d.evidence_texts[b] = {**d.evidence_texts[b],
                           "observation": d.evidence_texts[b]["observation"] + " MOVED"}
    assert d.uncovered(g, d.glossary) == {b}
    assert d.stale(g, d.glossary) == set(obs)
    d.run_phase("texts", D.TEXT_DETS, D.TEXT_CHECKS, 0, register=True)
    assert judged == [b]
    assert d.stale(g, d.glossary) == set(obs) - {b}
    judged.clear()
    checks = d.final_pass()
    assert checks["observation_gate"]["rejudged"] == len(obs) - 1
    assert sorted(judged) == sorted(set(obs) - {b})
    assert not d.stale(g, d.glossary)


def test_a_definition_reads_the_claims_its_parts_share():
    """The showcase's parts share no ancestor: a synthetic whole whose two
    parts share an upstream claim, judged with every claim tagged."""
    graph = {"nodes": [{"id": i} for i in ("U", "P1", "P2", "W", "X")],
             "edges": [{"source": "U", "target": "P1", "up": 2.0, "down": 0.5},
                       {"source": "U", "target": "P2", "up": 2.0, "down": 0.5},
                       {"source": "X", "target": "W", "up": 2.0, "down": 0.5}],
             "conjunctions": [{"target": "W", "sources": ["P1", "P2"], "operator": "and"}]}
    gl = {i: f"QQ{n}Q claim {i}" for n, i in enumerate(("U", "P1", "P2", "W", "X"))}
    seen = []

    class Rec:
        def structured(self, kind, schema, system, user):
            seen.append(f"{system}\n{user}")
            return schema()
    qc.run_definition_check(Rec(), graph, gl, 1, prime=False)
    read = {i for i in gl if gl[i].split()[0] in "\n".join(seen)}
    assert "U" in read                                   # the shared upstream claim
    assert read <= set(D.definition_reads(graph)["W"])


@needs_pf
def test_a_finished_run_leaves_nothing_stale(finished):
    final = finished[1]["qc"]["final"]
    assert final["final_pass"] == {"checks": {}}
    assert final["judge_failures"] == {}
    assert all(not c["unjudged_final"] for c in final["coverage"].values())


@needs_pf
def test_the_final_pass_rejudges_exactly_the_stale_items(finished, tmp_path):
    """One report rewritten after its checks last judged it: the final
    judgment re-judges every observation (each reads every report) and
    nothing else, repairs nothing, marks its findings `final_pass`, and a
    judge call that fails goes to `judge_failures`, not to coverage."""
    from nl_wrapper.client import LLMClient
    from nl_wrapper.schemas import ObservationIndependence
    folder, res = finished
    oracle = oracle_mock(json.loads(res["document"]))
    calls, flag, fail = [], [], []

    def stub(kind, schema, system, user):
        calls.append(kind)
        if kind == "qc_observation" and flag and flag[0] in user:
            return ObservationIndependence(restates_claim=True, restated=flag[0])
        if kind == "qc_observation" and fail and fail[0] in user:
            raise ValueError("simulated judge failure")
        return oracle(kind, schema, system, user)
    d = _load(folder, LLMClient(mock=stub), tmp_path)
    obs = sorted(d.evidence_texts)
    assert all(not d.stale(g, d.glossary) for g in D.CHECK_ROWS if g.enabled(d))
    a, b = obs[0], obs[1]
    d.evidence_texts[a] = {**d.evidence_texts[a],
                           "observation": d.evidence_texts[a]["observation"] + " MOVED"}
    flag.append(d.evidence_texts[a]["observation"])
    fail.append(d.evidence_texts[b]["observation"])
    texts = {k: dict(v) for k, v in d.evidence_texts.items()}
    checks = d.final_pass()
    assert set(checks) == {"observation_gate"}
    assert checks["observation_gate"]["rejudged"] == len(obs)
    assert checks["observation_gate"]["failures"] == 1
    assert checks["observation_gate"]["gate_errors"] == 1
    assert d.evidence_texts == texts                       # nothing repaired
    e = d.report["observation_gate"]
    assert [f["node"] for f in e["remaining"]] == [a] and e["remaining"][0]["final_pass"]
    assert [f["node"] for f in e["final_gate_errors"]] == [b]
    # judged, pass or fail: only the errored item is still stale
    g = D.CHECK_BY_KEY["observation_gate"]
    assert d.stale(g, d.glossary) == {b}


@needs_pf
def test_every_judge_failure_names_its_item(tagged):
    """`gate_error` writes an item's key where the check's own failures
    carry it: its `fkey` reads it back."""
    d, gl = tagged[0], tagged[1]
    wrong = {}
    for g in D.CHECK_ROWS:
        for k in g.universe(d, gl):
            f = D.judge_error(g, k, "x")
            if not (D.item_key(g.fkey(f)) == D.item_key(k) and f["kind"] == "gate_error"):
                wrong.setdefault(g.name, []).append(D.item_name(k))
    assert not wrong, wrong


@needs_pf
def test_a_check_that_crashes_in_the_final_pass_fails_every_item(finished, tmp_path,
                                                                 monkeypatch):
    """A whole check raising in the final judgment: each item it was to
    judge becomes a judge failure — never left unjudged in silence."""
    from nl_wrapper.client import LLMClient
    folder, res = finished
    d = _load(folder, LLMClient(mock=oracle_mock(json.loads(res["document"]))),
              tmp_path)
    a = sorted(d.evidence_texts)[0]
    d.evidence_texts[a] = {**d.evidence_texts[a],
                           "observation": d.evidence_texts[a]["observation"] + " MOVED"}

    def boom(*_a, **_k):
        raise RuntimeError("simulated crash")
    monkeypatch.setattr(qc, "run_observation_check", boom)
    g = D.CHECK_BY_KEY["observation_gate"]
    stale = d.stale(g, d.glossary)
    checks = d.final_pass()
    assert checks["observation_gate"]["gate_errors"] == len(stale) == len(d.evidence_texts)
    errs = d.report["observation_gate"]["final_gate_errors"]
    assert {e["node"] for e in errs} == stale
    assert all("simulated crash" in e["note"] for e in errs)
    # every stale item is a judge failure, so coverage has nothing left
    assert d.stale(g, d.glossary) - {D.item_key(g.fkey(e)) for e in errs} == set()
    assert any("failed in the final judgment" in ln for ln in d.lines)


@needs_pf
def test_a_check_that_always_crashes_ends_in_judge_failures(monkeypatch):
    """A whole check raising on every pass (not single judge calls): the run
    goes on, and every one of its items ends in `judge_failures`, none in
    coverage — the sweep's phases take the same path."""
    from nl_wrapper import pipeline
    from nl_wrapper.client import LLMClient
    doc = json.loads(SHOWCASE.read_text())

    def boom(*_a, **_k):
        raise RuntimeError("simulated crash")
    monkeypatch.setattr(qc, "run_mechanism_check", boom)
    res = pipeline.run(LLMClient(mock=oracle_mock(doc)), doc,
                       negate_hypothesis=False, log=lambda *_: None,
                       seed_topic=MOCK_TOPIC)
    final = res["qc"]["final"]
    items = {x["item"] for x in final["judge_failures"]["mechanism_gate"]}
    assert len(items) == final["coverage"]["mechanism_gate"]["items"] > 0
    assert all(not c["unjudged_final"] for c in final["coverage"].values())
