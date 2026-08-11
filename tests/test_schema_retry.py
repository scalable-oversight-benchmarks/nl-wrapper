"""The structured-output schema-retry path (T-J5): a model reply missing a
required field triggers ONE explicit retry with the rejection quoted back,
the failed attempt is logged with its raw payload, and costs are accrued
exactly once per attempt. Offline via a fake orchestral Agent."""
import csv

import pytest

from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import LREstimate


class _FakeAgent:
    """Stands in for an orchestral Agent: fails structured() with a payload
    missing `lr` until `fail_first` attempts are spent, then succeeds."""

    def __init__(self, script):
        self._script = script          # shared list of planned outcomes

    def structured(self, user, schema, **kw):
        from orchestral.llm.base.structured import StructuredOutputError
        step = self._script.pop(0)
        if step == "fail":
            raise StructuredOutputError(
                "Could not obtain a valid LREstimate after 2 attempt(s). "
                "Last error: 1 validation error for LREstimate\nlr\n"
                "  Field required",
                raw={"reasoning": "it is strong evidence",
                     "restatement": False}, attempts=2)
        assert "YOUR PREVIOUS STRUCTURED REPLY was rejected" in user
        assert "Field required" in user
        return LREstimate(lr=3.0, lead_world="target_true")

    def get_total_cost(self):
        return 0.01


def _client(script, tmp_path=None):
    c = LLMClient(mock=lambda **k: None)     # offline construction
    c._mock = None                           # force the API path
    c._agent = lambda system: _FakeAgent(script)
    c.max_retries = 0                        # no transport backoff in tests
    if tmp_path is not None:
        c.log_path = str(tmp_path / "log.csv")
    return c


def test_schema_retry_recovers_and_logs(tmp_path):
    script = ["fail", "ok"]
    c = _client(script, tmp_path)
    out = c.structured(kind="qc_lr", schema=LREstimate,
                       system="S", user="U")
    assert out.lr == 3.0
    assert script == []                      # both attempts consumed
    # one accrual per attempt
    assert c.usage_total()["calls"] == 2
    assert c.usage_total()["cost"] == pytest.approx(0.02)
    rows = list(csv.DictReader(open(c.log_path, newline="")))
    modes = [r["mode"] for r in rows]
    assert modes == ["api-error", "api-schema-retry"]
    # the failed attempt carries its raw payload as evidence
    assert "restatement" in rows[0]["output"]
    assert "lr" not in rows[0]["output"].replace("lr_", "")


def test_schema_retry_gives_up_after_one_amended_attempt(tmp_path):
    script = ["fail", "fail"]
    c = _client(script, tmp_path)
    from orchestral.llm.base.structured import StructuredOutputError
    with pytest.raises(StructuredOutputError):
        c.structured(kind="qc_lr", schema=LREstimate, system="S", user="U")
    assert script == []                      # exactly two attempts, no loop
    assert c.usage_total()["calls"] == 2     # both failures accrued once


def test_clean_call_unaffected(tmp_path):
    # a script with no failure: single attempt, mode "api"
    class _OkAgent(_FakeAgent):
        def structured(self, user, schema, **kw):
            assert "rejected" not in user
            return LREstimate(lr=1.5)
    c = _client([], tmp_path)
    c._agent = lambda system: _OkAgent([])
    out = c.structured(kind="qc_lr", schema=LREstimate, system="S", user="U")
    assert out.lr == 1.5
    assert c.usage_total()["calls"] == 1
    rows = list(csv.DictReader(open(c.log_path, newline="")))
    assert [r["mode"] for r in rows] == ["api"]
