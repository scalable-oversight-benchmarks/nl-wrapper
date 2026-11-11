"""The LLM client: mock and provider, schema retries, caching, concurrency
and resume, model routing.

Sections, one per former test file: test_client.py, test_schema_retry.py,
test_caching.py, test_resume_and_retry.py, test_model_routing.py (the
batch client and the groq provider were retired on 2026-11-05)."""
import csv
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from nl_wrapper import pipeline, reasons, util
from nl_wrapper.checkpoint import CHECKPOINT_VERSION
from nl_wrapper.client import (
    DEFAULT_MODELS,
    DEFAULT_PROVIDER,
    PROVIDERS,
    TASK_KINDS,
    LLMClient,
    ModelRouter,
)
from nl_wrapper.mock import MOCK_TOPIC, mock_blurb, oracle_mock
from nl_wrapper.schemas import (
    BlurbList,
    FactorEstimate,
    NodeAnnotationWithFactors,
    NodeBlurb,
    NodeProp,
)
from nl_wrapper.stage1.select import read_topic_file, topic_framing

# ── from test_client.py ────────────────────────────────────────────────────────────
# The unified orchestral LLMClient (nl_wrapper.client), offline: the mock
# path needs no API key; the provider picks the model and the env key; a
# real client with its provider's key unset fails clearly.

def _mock(kind, schema, system, user):
    if schema is NodeAnnotationWithFactors:
        return NodeAnnotationWithFactors(propositions=[
            NodeProp(node_id="n1", proposition="the bridge is safe")], reasons=[])
    return "pong"


def test_a_step_counts_its_own_calls_not_the_work_beside_it():
    """Usage was read off the client's whole total, so a step that measured
    itself by two readings counted every call a parallel step made in
    between (the sweep beside the cold review: about 1 golden run in 10).
    `usage_here` is the current task's own count, its sub-tasks included;
    outside any task it is the whole total."""
    c = LLMClient(mock=_mock)

    def call():
        c.structured(kind="annotate", schema=NodeAnnotationWithFactors, system="s", user="u")
    first_done, second_read = threading.Event(), threading.Event()

    def one():                       # one call, while the other step is mid-measure
        second_read.wait(5)
        u0 = c.usage_here()
        call()
        first_done.set()
        return c.usage_here()["calls"] - u0["calls"]

    def two():                       # three calls, one of them in a sub-task
        u0 = c.usage_here()
        second_read.set()
        first_done.wait(5)
        call(), call()
        with util.ThreadPool(max_workers=1) as inner:
            inner.submit(call).result()
        return c.usage_here()["calls"] - u0["calls"]
    call()                           # before either step: in neither's count
    u0 = c.usage_here()
    with util.ThreadPool(max_workers=2) as ex:
        a, b = ex.submit(one), ex.submit(two)
        assert (a.result(), b.result()) == (1, 3)
    assert c.usage_here()["calls"] - u0["calls"] == 4
    assert c.usage_here() == c.usage_total() and c.usage_total()["calls"] == 5
    assert set(util.ThreadPool(max_workers=1).submit(c.usage_here).result()) == set(u0)


def test_the_mock_needs_no_key_and_a_real_client_names_it(monkeypatch):
    """Mock path: no provider key needed; structured calls and usage work.
    Anthropic is the only provider: its default model, an explicit model
    wins, any other provider raises (groq was retired on 2026-11-05), and a
    real client names the missing key."""
    for spec in PROVIDERS.values():
        monkeypatch.delenv(spec["env_key"], raising=False)
    c = LLMClient(mock=_mock)
    out = c.structured(kind="annotate", schema=NodeAnnotationWithFactors, system="s", user="u")
    assert isinstance(out, NodeAnnotationWithFactors), type(out)
    u = c.usage_total()
    assert u["calls"] == 1
    assert u["in"] == 0 and u["out"] == 0 and u["cost"] == 0.0
    assert "cache_write" in u and "cache_read" in u
    assert set(PROVIDERS) == {"anthropic"}
    assert LLMClient(mock=_mock).model == PROVIDERS["anthropic"]["default_model"]
    assert LLMClient(mock=_mock).provider == DEFAULT_PROVIDER == "anthropic"
    assert LLMClient(model="claude-sonnet-5", mock=_mock).model == "claude-sonnet-5"
    for bogus in ("groq", "bogus"):
        with pytest.raises(ValueError):
            LLMClient(provider=bogus, mock=_mock)
    for prov, spec in PROVIDERS.items():
        with pytest.raises(RuntimeError, match=spec["env_key"]):
            LLMClient(provider=prov)


class _FakeLLM:
    """Stands in for orchestral.llm.Claude: holds the model it was built for."""

    def __init__(self, model):
        self.model = model


def _api_path(monkeypatch, make_agent):
    """Point a real (non-mock) client at fakes of orchestral's public
    `llm.Claude` and `Agent`: `make_agent(model, system)` answers each call.
    The key is a placeholder; nothing is sent."""
    import orchestral
    import orchestral.llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-placeholder")
    monkeypatch.setattr(orchestral.llm, "Claude", _FakeLLM, raising=False)
    monkeypatch.setattr(orchestral, "Agent",
                        lambda llm, system_prompt: make_agent(llm.model, system_prompt))


class _Recorder:
    """An orchestral Agent that records (model, the provider kwargs) of each
    call into `sent` and answers a FactorEstimate."""

    def __init__(self, model, sent):
        self.model, self.sent = model, sent

    def structured(self, user, schema, **kw):
        self.sent.append((self.model, kw))
        return FactorEstimate(up=1.5, down=0.7)

    def get_total_cost(self):
        return 0.0


# ── from test_schema_retry.py ──────────────────────────────────────────────────────
# The structured-output schema-retry path (T-J5): a model reply missing a
# required field triggers ONE explicit retry with the rejection quoted back,
# the failed attempt is logged with its raw payload, and costs are accrued
# exactly once per attempt. Offline via a fake orchestral Agent.

class _FakeAgent:
    """Stands in for an orchestral Agent: each structured() call takes the
    next planned step — "fail" (a payload missing `up`), "ok" (the amended
    retry, which must quote the rejection) or "clean" (a first attempt)."""

    def __init__(self, script):
        self._script = script          # shared list of planned outcomes

    def structured(self, user, schema, **kw):
        from orchestral.llm.base.structured import StructuredOutputError
        step = self._script.pop(0)
        if step == "fail":
            raise StructuredOutputError(
                "Could not obtain a valid FactorEstimate after 2 attempt(s). "
                "Last error: 1 validation error for FactorEstimate\nup\n"
                "  Field required",
                raw={"reasoning": "it is strong evidence",
                     "restatement": False}, attempts=2)
        if step == "clean":
            assert "rejected" not in user
        else:
            # the missing fields by name, never the validator's text (P18)
            assert "YOUR PREVIOUS REPLY was missing" in user
            assert "up, down" in user and "Field required" not in user
        return FactorEstimate(up=3.0, down=0.33)

    def get_total_cost(self):
        return 0.01


def _client(monkeypatch, script, tmp_path):
    _api_path(monkeypatch, lambda model, system: _FakeAgent(script))
    # max_retries=0: no transport backoff in tests
    return LLMClient(max_retries=0, log_path=str(tmp_path / "log.csv"))


RETRY_SCRIPTS = [
    (["clean"], ["api"]),                                 # one attempt, untouched
    (["fail", "ok"], ["api-error", "api-schema-retry"]),
    # initial + ONE amended attempt, no loop; both failures leave evidence
    (["fail", "fail"], ["api-error", "api-error"]),
]


def _schema_retry_problems(monkeypatch, tmp_path, script, modes):
    """What went wrong running one planned `script` (empty: nothing)."""
    from orchestral.llm.base.structured import StructuredOutputError
    recovers = script[-1] != "fail"
    c = _client(monkeypatch, list(script), tmp_path)
    problems = []
    try:
        out = c.structured(kind="qc_factors", schema=FactorEstimate, system="S", user="U")
    except StructuredOutputError:
        if recovers:
            problems.append("raised though the retry recovers")
    else:
        if not recovers:
            problems.append("no StructuredOutputError")
        elif out.up != 3.0:
            problems.append(f"up={out.up}")
    # one accrual per attempt
    u = c.usage_total()
    if u["calls"] != len(modes) or u["cost"] != pytest.approx(0.01 * len(modes)):
        problems.append(f"usage {u['calls']} calls, cost {u['cost']}")
    with open(c.log_path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if [r["mode"] for r in rows] != modes:
        problems.append(f"modes {[r['mode'] for r in rows]}")
    # the failed attempt carries its raw payload as evidence
    if script[0] == "fail" and rows and not (
            "restatement" in rows[0]["output"] and '"up"' not in rows[0]["output"]):
        problems.append(f"failed attempt logged {rows[0]['output']!r}")
    return problems


def test_every_schema_retry_script_logs_and_accrues_each_attempt(tmp_path, monkeypatch):
    wrong = {}
    for i, (script, modes) in enumerate(RETRY_SCRIPTS):
        d = tmp_path / str(i)
        d.mkdir()
        if problems := _schema_retry_problems(monkeypatch, d, script, modes):
            wrong["+".join(script)] = problems
    assert not wrong, wrong


def test_xml_drift_salvaged_without_api_call():
    """The measured sonnet-5 failure: JSON tool payload drifts into XML
    parameter syntax mid-object — the missing fields sit embedded in the
    reasoning string (first tag mangled). repair_structured recovers them
    deterministically."""
    from orchestral.llm.base.structured import StructuredOutputError

    from nl_wrapper.salvage import repair_structured
    raw = {"reasoning": (
        'X and Y concern the same alleged poisoning event.\n'
        'estatement">true</parameter>\n'
        '<parameter name="note">Both rule on the Council poisoning the '
        'harvest.</parameter>\n</invoke>')}
    err = StructuredOutputError("missing fields", raw=raw, attempts=2)
    from nl_wrapper.schemas import RestatementVerdict
    out = repair_structured(RestatementVerdict, err)
    assert out is not None and out.restatement is True
    assert out.note.startswith("Both rule on")
    assert "parameter" not in out.reasoning and "</" not in out.reasoning
    assert out.reasoning.startswith("X and Y concern")


def test_a_bare_item_is_wrapped_in_the_schemas_one_list_field():
    """G4 (2026-11-07): a starting-credence call answered one bare
    {node_id, blurb} instead of {blurbs: [...]}, four times."""
    from orchestral.llm.base.structured import StructuredOutputError

    from nl_wrapper.salvage import repair_structured, wrap_bare_item
    from nl_wrapper.schemas import BlurbList, NodeBlurb
    item = {"node_id": "n15", "blurb": "Going in, unlikely."}
    want = BlurbList(blurbs=[NodeBlurb(**item)])
    for raw in (item, [item], json.dumps(item)):
        err = StructuredOutputError("missing blurbs", raw=raw, attempts=1)
        assert repair_structured(BlurbList, err) == want, raw
    bad = StructuredOutputError("x", raw={"node_id": "n15"}, attempts=1)
    assert repair_structured(BlurbList, bad) is None
    assert wrap_bare_item(NodeBlurb, item) is None      # not a one-list schema


# The example graph the resume and routing tests decorate.
GRAPH = json.loads((Path(__file__).resolve().parent.parent /
                    "examples" / "example-graph.json").read_text())


# ── from test_caching.py ───────────────────────────────────────────────────────────
# Prompt-cache opt-in, the prime-then-fan-out pattern, and cache-friendly
# prompt shapes (run-stable context in the system prompt). Offline.

def test_pmap_prime_runs_first_thunk_alone():
    """With prime=True the first thunk completes before any other starts —
    the cache-warming pattern."""
    started, lock = [], threading.Lock()
    first_done = threading.Event()

    def make(i):
        def task():
            with lock:
                started.append(i)
            if i == 0:
                time.sleep(0.05)
                first_done.set()
            else:
                # any non-primed thunk must observe the primed one finished
                assert first_done.is_set(), "fan-out started before prime"
            return i
        return task

    out = util.pmap({i: make(i) for i in range(5)}, workers=5, prime=True)
    assert out == {i: i for i in range(5)}
    assert started[0] == 0                    # insertion-order first thunk
    # edge cases: nothing to prime, or only the primed thunk
    assert util.pmap({}, workers=4, prime=True) == {}
    assert util.pmap({"a": lambda: 1}, workers=4, prime=True) == {"a": 1}


def test_prior_blurb_stable_context_lives_in_system():
    """The world, the credibility ladder, and the internal-stance note are
    run-stable — they must sit in the SYSTEM prompt (one cacheable prefix
    shared by every serial call and regen), leaving only the per-call
    claims/used/feedback in the user message."""
    g = {"nodes": [{"id": "node-1", "credence": 0.4},
                   {"id": "node-2", "credence": 0.3}],
         "edges": []}
    gl = {"node-1": "claim node-1 holds", "node-2": "claim node-2 holds"}
    topic = SimpleNamespace(world="a river kingdom")
    calls = []

    def stub(kind, schema, system, user):
        calls.append((system, user))
        ids = [i for i in ("node-1", "node-2") if f"- {i} (" in user]
        return BlurbList(blurbs=[NodeBlurb(
            node_id=i, blurb=mock_blurb(i, 0.4)) for i in ids])

    c = LLMClient(mock=stub)
    reasons.claim_blurb(c, g, "node-1", gl, topic, internal=set())
    reasons.claim_blurb(c, g, "node-2", gl, topic, internal=set(),
                        used=["blurb one"], feedback="- fix it")
    (s1, u1), (s2, u2) = calls
    assert s1 == s2                       # byte-identical cacheable prefix
    for marker in ("You are writing the starting-credence text", "World: a river kingdom"):
        assert marker in s1 and marker not in u1, marker
    assert u1.startswith("The claim needing a starting-credence text")
    # per-call material stays in the user message
    assert "blurb one" in u2 and "fix it" in u2


# ── from test_resume_and_retry.py ──────────────────────────────────────────────────
# API-error safeguards: retry/backoff, the global and per-provider
# concurrency caps, and decoration checkpoint/resume. Offline.

class _Flaky(Exception):
    def __init__(self, msg="", status_code=None):
        super().__init__(msg)
        if status_code is not None:
            self.status_code = status_code


def test_call_with_retries_backoff_then_success():
    assert util.is_retryable_error(_Flaky(status_code=429))
    assert util.is_retryable_error(_Flaky(status_code=529))
    assert util.is_retryable_error(_Flaky("Rate limit exceeded"))
    assert util.is_retryable_error(_Flaky("Connection reset by peer"))
    assert util.is_retryable_error(_Flaky("request timed out"))
    assert not util.is_retryable_error(_Flaky("invalid api key"))
    assert not util.is_retryable_error(ValueError("bad schema"))
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise _Flaky("overloaded", status_code=529)
        return "ok"

    delays = []
    t0 = time.monotonic()
    out = util.call_with_retries(flaky, retries=5, base=0.01,
                                 on_retry=lambda a, d, e: delays.append(d))
    assert out == "ok" and len(attempts) == 3 and len(delays) == 2
    assert time.monotonic() - t0 < 2.0          # jittered but tiny base
    # exhausted budget: the last retryable error raises
    with pytest.raises(_Flaky):
        util.call_with_retries(lambda: (_ for _ in ()).throw(
            _Flaky("x", status_code=429)), retries=1, base=0.01)
    # non-retryable: immediate, no sleeps
    with pytest.raises(ValueError):
        util.call_with_retries(lambda: (_ for _ in ()).throw(
            ValueError("nope")), retries=5, base=10.0)


def test_concurrency_caps_count_actual_api_calls(monkeypatch):
    """The cap lives at the CLIENT per API call (a pmap thunk can make
    several calls — votes, confirms, retries — so gating thunks
    undercounted): a global cap of 1 never lets two provider calls overlap."""
    state, lock = {"active": 0, "peak": 0}, threading.Lock()

    class _A:
        def structured(self, user, schema, **kw):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.02)
            with lock:
                state["active"] -= 1
            return FactorEstimate(up=1.5, down=0.7)

        def get_total_cost(self):
            return 0.0

    _api_path(monkeypatch, lambda model, system: _A())
    one = LLMClient()

    def call():
        return one.structured(kind="qc_factors", schema=FactorEstimate, system="S", user="U")

    util.set_call_budget(1)                       # the global cap
    try:
        out = util.pmap({i: call for i in range(6)}, workers=6)
    finally:
        util.set_call_budget(None)
    assert len(out) == 6 and state["peak"] == 1


STAGE1_KINDS = frozenset(TASK_KINDS["topic"])


def test_a_resume_starts_from_what_its_checkpoint_holds(tmp_path):
    """Stage 1's topic reaches the checkpoint (stage `stage1.end`) before any
    claim is written: a run that dies in annotation resumes with that topic
    and makes no stage-1 call — it annotates everything afresh. A checkpoint
    from another graph never resumes: everything regenerates. (A resume
    after a complete run regenerates nothing: test_pipeline.py.)"""
    ckpt = str(tmp_path / "decoration_checkpoint.json")
    base = oracle_mock(GRAPH)

    def dies_annotating(kind, schema, system, user):
        if kind == "annotate_edges":
            raise RuntimeError("session ended")
        return base(kind=kind, schema=schema, system=system, user=user)

    with pytest.raises(RuntimeError):
        pipeline.run(LLMClient(mock=dies_annotating), GRAPH,
                     checkpoint_path=ckpt, log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    data = json.loads(Path(ckpt).read_text())
    assert data["stage"] == "stage1.end" and data["claims"] == {}
    planned = data["topic"]

    def no_stage1(kind, schema, system, user):
        assert kind not in STAGE1_KINDS, f"resume planned again: {kind}"
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=no_stage1), GRAPH, checkpoint_path=ckpt,
                       resume=True, log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    assert res["hypothesis_negated"] == data["negate_hypothesis"]
    assert json.loads(Path(ckpt).read_text())["topic"] == planned
    assert len(res["glossary"]) == len(GRAPH["nodes"])

    # a stale checkpoint (another graph's claims) is ignored
    stale = tmp_path / "stale_checkpoint.json"
    stale.write_text(json.dumps({"version": CHECKPOINT_VERSION,
                                 "stage": "stage2.end",
                                 "topic": {}, "negate_hypothesis": False,
                                 "claims": {"cX": "a claim of another graph"},
                                 "relations": {}, "blurbs": {}}))
    made = []

    def recording(kind, schema, system, user):
        made.append(kind)
        return base(kind=kind, schema=schema, system=system, user=user)
    res = pipeline.run(LLMClient(mock=recording), GRAPH,
                       checkpoint_path=str(stale), resume=True,
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    assert "annotate_edges" in made                        # regenerated
    assert res["glossary"]


def test_a_given_topic_skips_stage_1(tmp_path):
    """`topic=` (CLI `--topic-file`: a topic JSON or a checkpoint holding
    one) decorates with that debate and plan — no stage-1 call — and a
    topic that does not plan exactly this graph's claims is refused."""
    ckpt = str(tmp_path / "decoration_checkpoint.json")
    base = oracle_mock(GRAPH)
    pipeline.run(LLMClient(mock=base), GRAPH, checkpoint_path=ckpt, qc=False,
                 log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    topic = read_topic_file(ckpt)                 # a checkpoint
    plain = tmp_path / "topic.json"
    plain.write_text(json.dumps(topic.model_dump()))
    assert read_topic_file(plain) == topic        # a topic JSON

    def no_stage1(kind, schema, system, user):
        assert kind not in STAGE1_KINDS, f"stage 1 ran: {kind}"
        return base(kind=kind, schema=schema, system=system, user=user)

    res = pipeline.run(LLMClient(mock=no_stage1), GRAPH, topic=topic, qc=False,
                       log=lambda *a, **k: None)
    assert res["glossary"]["hypothesis"] == topic.hypothesis
    short = topic.model_copy(deep=True)
    short.branch_hints[0].slots.pop()
    with pytest.raises(ValueError, match="does not fit this graph: no planned entry"):
        pipeline.run(LLMClient(mock=no_stage1), GRAPH, topic=short, qc=False,
                     log=lambda *a, **k: None)
    # the framing of a given topic: a bank topic's own wording decides
    from nl_wrapper.stage1 import topics
    t0 = topics.TOPICS[0]
    neg = topic.model_copy(update={"hypothesis": t0["hypothesis_neg"]})
    assert topic_framing(neg) is True
    assert topic_framing(topic.model_copy(
        update={"hypothesis": t0["hypothesis"]}), given=True) is False


# ── from test_model_routing.py ─────────────────────────────────────────────────────
# Per-task model routing: DEFAULT_MODELS distribution, ModelRouter
# dispatch by call kind, spec sharing, usage aggregation, and run(models=)
# wiring. Offline.

# the hypothesis has TWO parents so the co-parent gate has a multi-parent target to run on
GRAPH_mr = {"nodes": [
            {"id": "hypothesis", "hypothesis": True, "credence": 0.5, "desc": ""},
            {"id": "node-1", "credence": 0.4,
             "desc": ""},
            {"id": "node-2", "credence": 0.3,
             "desc": ""},
            {"id": "node-3", "credence": 0.6,
             "desc": ""}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "lr": 3.0},
                   {"id": "e2", "source": "node-2", "target": "node-1",
                    "lr": 2.0},
                   {"id": "e3", "source": "node-3", "target": "hypothesis",
                    "lr": 4.0}]}


def _tracking(base, seen):
    def stub(kind, schema, system, user):
        seen.append(kind)
        return base(kind=kind, schema=schema, system=system, user=user)
    return stub


def test_each_call_carries_its_kinds_effort_and_the_prompt_cache(monkeypatch):
    """The production default (ruling 2026-10-16): Opus 5 for every call
    (no separate restatement judge), and the CLI defaults follow
    DEFAULT_MODELS["default"]. A call kind's effort (the stage-1 audit and
    the review at high, everything else at the client default, medium)
    and the prompt-cache opt-in reach the provider call; a client can
    switch the cache off. The effort table itself is pinned by the golden
    catalogue/calls.json."""
    from nl_wrapper.client import effort_for
    assert DEFAULT_MODELS == {"default": "anthropic/claude-opus-5-5"}
    assert PROVIDERS["anthropic"]["default_model"] == "claude-opus-5-5"
    assert (pipeline.DEFAULT_PROVIDER, pipeline.DEF_MODEL) == \
        ("anthropic", "claude-opus-5-5")
    assert effort_for("review_confirm") == "medium"
    assert effort_for("review_permission") == effort_for("review_edit") == "medium"
    assert effort_for("annotate_edges") == "medium"     # gate claims too
    assert effort_for("qc_coparents", "low") == "low"
    sent = []
    _api_path(monkeypatch, lambda model, system: _Recorder(model, sent))
    c = LLMClient()
    want = {"branches": "medium", "subtopic_audit": "high", "qc_factors": "medium",
            "review": "medium", "review_cold": "medium", "review_cold_last": "medium",
            "review_merge": "medium"}
    for kind in want:
        c.structured(kind=kind, schema=FactorEstimate, system="S", user="U")
    assert [kw["output_config"] for _m, kw in sent] == [{"effort": e} for e in want.values()]
    assert {m for m, _kw in sent} == {"claude-opus-5-5"}
    assert all(kw["use_prompt_cache"] is True for _m, kw in sent)
    LLMClient(prompt_cache=False).structured(kind="qc_factors", schema=FactorEstimate,
                                             system="S", user="U")
    assert sent[-1][1]["use_prompt_cache"] is False


def test_router_builds_clients_from_specs(monkeypatch):
    """Each task's calls reach the model its spec names, unrouted kinds
    (unknown ones included) the default; spec-built clients inherit the
    base client's effort and cache setting."""
    sent = []
    _api_path(monkeypatch, lambda model, system: _Recorder(model, sent))
    base = LLMClient(mock=lambda **k: "x")

    def models(router, *kinds):
        sent.clear()
        for k in kinds:
            router.structured(kind=k, schema=FactorEstimate, system="S", user="U")
        return [m for m, _kw in sent]
    r = ModelRouter(base, {"default": "anthropic/claude-opus-5-5",
                           "restatement_gate": "anthropic/claude-sonnet-5"})
    assert models(r, "qc_restatement", "qc_factors", "no_such_kind", "annotate") == [
        "claude-sonnet-5", "claude-opus-5-5", "claude-opus-5-5", "claude-opus-5-5"]
    assert {k: u["calls"] for k, u in r.usage_by_model().items()} == {
        "anthropic/claude-opus-5-5": 3, "anthropic/claude-sonnet-5": 1}
    r2 = ModelRouter(base, {"default": "anthropic/claude-sonnet-5",
                            "edge_gate": "anthropic/claude-sonnet-5"})
    assert models(r2, "qc_factors", "annotate") == ["claude-sonnet-5"] * 2
    r3 = ModelRouter(LLMClient(mock=lambda **k: "x", effort="high", prompt_cache=False),
                     {"edge_gate": "anthropic/claude-sonnet-5"})
    models(r3, "qc_factors")
    (_m, kw), = sent
    assert kw["output_config"] == {"effort": "high"} and kw["use_prompt_cache"] is False
    with pytest.raises(ValueError, match="unknown task"):
        ModelRouter(base, {"restatement": "anthropic/x"})


def test_run_routes_gates_to_override_clients():
    """run(models=...) sends each task's calls to its own client and no
    other; usage aggregates across the fleet."""
    base_seen, ov_seen = [], []
    oracle = oracle_mock(GRAPH_mr)
    base = LLMClient(mock=_tracking(oracle, base_seen))
    override = LLMClient(mock=_tracking(oracle, ov_seen))
    res = pipeline.run(base, GRAPH_mr,
                       models={"edge_gate": override,
                               "coparent_gate": override},
                       log=lambda *a, **k: None, seed_topic=MOCK_TOPIC)
    assert set(ov_seen) == {"qc_factors", "qc_coparents"}
    assert not {"qc_factors", "qc_coparents"} & set(base_seen)
    assert {"annotate_edges", "prior_blurbs"} <= set(base_seen)
    # aggregate usage covers both clients; per-model split exposed
    total = base.usage_total()["calls"] + override.usage_total()["calls"]
    assert res["usage"]["calls"] == total
    assert sum(u["calls"] for u in res["usage"]["by_model"].values()) \
        == total


def test_a_call_held_for_the_cache_waits_without_a_slot():
    """`cache_warmup`: the first call for a (model, system) pair runs alone;
    same-pair calls wait for it, other prompts never do, and a failed first
    call releases the waiters all the same. `SharedSlots`: with two slots, a
    call waiting for its prompt's first call does not take the second slot —
    a call on another prompt runs while the first is still in flight."""
    import threading
    import time

    from nl_wrapper.client import SharedSlots, cache_warmup
    order, release = [], threading.Event()

    class _C:
        def structured(self, *, kind, schema, system, user):
            with cache_warmup("m", system):
                order.append(user)
                if user == "first":
                    release.wait(5)
                    order.append("first done")
            return None

    s = SharedSlots(_C(), 2)
    def call(u, sysp):
        return threading.Thread(target=lambda: s.structured(
            kind="k", schema=None, system=sysp, user=u))
    t1 = call("first", "slots-test-A")
    t1.start()
    while not order:
        time.sleep(0.01)
    t2 = call("same", "slots-test-A")
    t2.start()
    time.sleep(0.05)                     # "same" is now waiting for "first"
    t3 = call("other", "slots-test-B")
    t3.start()
    t3.join(2)
    assert "other" in order and "first done" not in order
    release.set()
    for th in (t1, t2):
        th.join(5)
    assert order.index("same") > order.index("first done")

    with pytest.raises(RuntimeError):
        with cache_warmup("m", "warmup-test-C"):
            raise RuntimeError("first call failed")
    with cache_warmup("m", "warmup-test-C"):          # released, no wait
        pass


def test_every_call_kind_is_registered():
    """client.CALL_KINDS holds every call kind's routing task and effort
    (cleanup C3): a kind missing there routes to the default client and
    runs at the default effort silently. Every kind a `structured(kind=...)`
    call, a judge's `kind=` argument or default, or a mock run uses must be
    registered."""
    import ast
    import inspect
    import json
    from pathlib import Path

    from nl_wrapper import client, qc, review
    root = Path(client.__file__).parent
    used = {review.COLD_KIND, review.COLD_KIND_LAST, "branches", "branches_replan"}
    judges = {"structured", "check_isolation", "check_gate_alone", "run_isolation"}
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name in judges:
                    used |= {k.value.value for k in node.keywords if k.arg == "kind"
                             and isinstance(k.value, ast.Constant)}
    for fn in (qc.check_isolation, qc.check_gate_alone):
        used.add(inspect.signature(fn).parameters["kind"].default)
    golden = Path(__file__).parent / "golden" / "mock"
    for f in golden.glob("*/calls.json"):
        used |= {row[0] for row in json.loads(f.read_text())}
    assert used - set(client.CALL_KINDS) == set()
    assert set(client.KIND_EFFORT) <= set(client.CALL_KINDS)


def test_a_judgment_on_an_identical_prompt_is_reused_vote_by_vote():
    """Cleanup G8: G2 judged 43 unchanged items again. The memo answers a
    judgment it has already taken on the same prompt; votes inside one
    judgment are still each asked, and nothing outside a judgment is
    remembered."""
    from nl_wrapper import qc
    from nl_wrapper.client import JudgmentMemo
    asked = []

    class Inner:
        notional_cost_usd = 1.5

        def structured(self, *, kind, schema, system, user):
            asked.append(user)
            return SimpleNamespace(flag=len(asked) % 2 == 1, n=len(asked))

    memo = JudgmentMemo(Inner())

    def judge(i):
        return memo.structured(kind="qc_x", schema=dict, system="s", user="u")
    first = qc.majority(judge, lambda v: {"f"} if v.flag else set())
    assert len(asked) == 3                    # flag, pass, then a third judgment
    again = qc.majority(judge, lambda v: {"f"} if v.flag else set())
    assert len(asked) == 3 and memo.judgments_reused == 3
    assert [v.n for v in again[2]] == [v.n for v in first[2]] and again[:2] == first[:2]
    again[2][0].n = 99                         # a copy: the memo's answer is untouched
    assert qc.majority(judge, lambda v: {"f"} if v.flag else set())[2][0].n == 1
    memo.structured(kind="qc_x", schema=dict, system="s", user="u")
    memo.structured(kind="qc_x", schema=dict, system="s", user="u")
    assert len(asked) == 5                    # outside a judgment: always asked
    qc.majority(lambda i: memo.structured(kind="qc_x", schema=dict, system="s",
                                          user="other"), lambda v: set())
    assert len(asked) == 6 and memo.notional_cost_usd == 1.5
