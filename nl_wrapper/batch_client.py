"""Batch-mode LLM client — the decoration pipeline at 50% token cost.

``BatchLLMClient`` exposes the same ``structured()`` / ``text()`` /
``usage_total()`` surface as ``client.LLMClient``, but executes every call
through the provider's batch API (Anthropic Message Batches / Groq Batch
API), which bills all tokens at half the synchronous price. orchestral has
no batch support, so the transports talk to the providers directly — the
Anthropic path uses the ``anthropic`` SDK, the Groq path raw HTTP — with
request shapes mirroring ``lr-explorer/run_lr_prompts_batch.py`` (the
proven batch runner).

How it composes with the pipeline: a call to ``structured()`` enqueues the
request and BLOCKS the calling thread until the batch round-trip completes.
The pipeline already fans each stage out across threads (reason generation,
QC gates), so all of a stage's calls arrive within the
``linger`` window and coalesce into ONE provider batch — nothing upstream
changes except which client you construct. The trade is latency for cost:
every sequential pipeline stage costs one batch round trip (small batches
typically complete in minutes; the provider window is 24h).

Structured output: Anthropic via ``output_config.format`` json_schema
(supported in batches and alongside adaptive thinking), Groq via
``response_format`` json_schema (constrained decoding). Both return JSON in
the message text, which is parsed and validated against the pydantic
schema. An item that errors, is refused, or fails validation is resubmitted
once in the next flush; a second failure raises into the calling thread.

Model parameters mirror the sync clients: ``max_tokens`` 16000; Claude
models that support adaptive thinking get ``output_config.effort`` and keep
the model's default thinking behavior (adaptive on Sonnet 5); Haiku gets a
plain call. Transports are injectable (``transport=``) so the whole
aggregation/parse/retry path is testable offline.

Cost accounting: per-item usage from the batch results priced against
``BATCH_RATES`` ($/MTok standard rates, halved for batch). The table
mirrors lr-explorer's planning numbers — extend it when adding models; an
unknown model counts tokens but reports $0 cost.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from concurrent.futures import Future

from .client import PROVIDERS, _supports_adaptive_thinking, csv_log_row
from .util import call_with_retries

# $/MTok at standard synchronous rates (mirrors lr-explorer's planning
# numbers, 2026-07; Sonnet 5 is the intro price through 2026-08-31).
# Batches bill at 50% of these.
BATCH_RATES = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "claude-opus-5": (5.00, 25.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}

GROQ_BASE = "https://api.groq.com/openai/v1"


def _rates_for(model):
    m = (model or "").lower()
    for key, r in BATCH_RATES.items():
        if key in m or m in key:
            return r
    return (0.0, 0.0)


def schema_dict(schema):
    """Pydantic model -> JSON schema acceptable to both providers' strict
    json_schema formats: every object node gets additionalProperties:false
    (required by Anthropic structured outputs; harmless on Groq)."""
    s = schema.model_json_schema()

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node.setdefault("additionalProperties", False)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(s)
    return s


class _Item:
    __slots__ = ("custom_id", "kind", "schema", "system", "user", "future",
                 "attempts", "context", "t0")

    def __init__(self, custom_id, kind, schema, system, user, context=""):
        self.custom_id = custom_id
        self.kind = kind
        self.schema = schema
        self.system = system
        self.user = user
        self.future = Future()
        self.attempts = 0
        self.context = context   # pipeline stage/round at enqueue time
        self.t0 = time.monotonic()


# ── transports ─────────────────────────────────────────────────────────────
# Contract: submit(items) -> batch_id;
#           poll(batch_id) -> None while running, else
#           {custom_id: {"ok": bool, "text": str|None, "error": str|None,
#                        "in": int, "out": int}}
# Items missing from the returned dict are treated as errored.

class AnthropicBatchTransport:
    """Anthropic Message Batches via the `anthropic` SDK."""

    def __init__(self, model, effort="medium", max_tokens=16000, log=None):
        import anthropic  # lazy: not needed offline
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._log = log or (lambda m: None)

    def _params(self, item):
        p = {"model": self.model, "max_tokens": self.max_tokens,
             "system": item.system,
             "messages": [{"role": "user", "content": item.user}]}
        oc = {}
        if item.schema is not None:
            oc["format"] = {"type": "json_schema",
                            "schema": schema_dict(item.schema)}
        if _supports_adaptive_thinking(self.model):
            # thinking stays at the model default (adaptive on Sonnet 5);
            # Haiku rejects effort, so it gets a plain call
            oc["effort"] = self.effort
        if oc:
            p["output_config"] = oc
        return p

    def submit(self, items):
        batch = self.client.messages.batches.create(requests=[
            {"custom_id": i.custom_id, "params": self._params(i)}
            for i in items])
        return batch.id

    def poll(self, batch_id):
        batch = self.client.messages.batches.retrieve(batch_id)
        c = batch.request_counts
        self._log(f"[batch] {batch_id}: {batch.processing_status} — "
                  f"{c.processing} processing, {c.succeeded} ok, "
                  f"{c.errored} errored, {c.expired} expired")
        if batch.processing_status != "ended":
            return None
        out = {}
        for result in self.client.messages.batches.results(batch_id):
            cid = result.custom_id
            if result.result.type == "succeeded":
                msg = result.result.message
                text = "".join(b.text for b in msg.content
                               if b.type == "text")
                usage = {"in": msg.usage.input_tokens,
                         "out": msg.usage.output_tokens}
                if msg.stop_reason == "refusal":
                    out[cid] = {"ok": False, "text": None, **usage,
                                "error": "refusal"}
                elif msg.stop_reason == "max_tokens":
                    out[cid] = {"ok": False, "text": None, **usage,
                                "error": "max_tokens (output truncated)"}
                elif not text.strip():
                    out[cid] = {"ok": False, "text": None, **usage,
                                "error": "empty text"}
                else:
                    out[cid] = {"ok": True, "text": text, "error": None,
                                **usage}
            else:
                err = getattr(result.result, "error", None)
                out[cid] = {"ok": False, "text": None, "in": 0, "out": 0,
                            "error": f"{result.result.type}: {err}"}
        return out


class GroqBatchTransport:
    """Groq Batch API via raw HTTP (files + batches endpoints), mirroring
    lr-explorer/run_lr_prompts_batch.py."""

    def __init__(self, model, effort="medium", max_tokens=16000,
                 completion_window="24h", log=None):
        import requests  # lazy
        self._requests = requests
        self.api_key = os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.window = completion_window
        self._log = log or (lambda m: None)

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}"}

    def _line(self, item):
        body = {"model": self.model,
                "messages": [{"role": "system", "content": item.system},
                             {"role": "user", "content": item.user}],
                "max_completion_tokens": self.max_tokens,
                "reasoning_effort": self.effort}
        if item.schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": item.schema.__name__,
                                "schema": schema_dict(item.schema)}}
        return {"custom_id": item.custom_id, "method": "POST",
                "url": "/v1/chat/completions", "body": body}

    def submit(self, items):
        jsonl = "\n".join(json.dumps(self._line(i)) for i in items)
        r = self._requests.post(
            f"{GROQ_BASE}/files", headers=self._headers(),
            files={"file": ("batch.jsonl", io.BytesIO(jsonl.encode("utf-8")))},
            data={"purpose": "batch"}, timeout=300)
        r.raise_for_status()
        r = self._requests.post(
            f"{GROQ_BASE}/batches", headers=self._headers(),
            json={"input_file_id": r.json()["id"],
                  "endpoint": "/v1/chat/completions",
                  "completion_window": self.window}, timeout=60)
        r.raise_for_status()
        return r.json()["id"]

    def _file_lines(self, file_id):
        r = self._requests.get(f"{GROQ_BASE}/files/{file_id}/content",
                               headers=self._headers(), timeout=300)
        r.raise_for_status()
        return [json.loads(line) for line in r.text.splitlines()
                if line.strip()]

    def poll(self, batch_id):
        r = self._requests.get(f"{GROQ_BASE}/batches/{batch_id}",
                               headers=self._headers(), timeout=60)
        r.raise_for_status()
        batch = r.json()
        counts = batch.get("request_counts") or {}
        self._log(f"[batch] {batch_id}: {batch['status']} — "
                  f"{counts.get('completed', 0)}/{counts.get('total', '?')} "
                  f"done, {counts.get('failed', 0)} failed")
        if batch["status"] not in ("completed", "failed", "expired",
                                   "cancelled"):
            return None
        out = {}
        lines = []
        for key in ("output_file_id", "error_file_id"):
            if batch.get(key):
                lines += self._file_lines(batch[key])
        for line in lines:
            cid = line.get("custom_id", "?")
            if line.get("error"):
                out[cid] = {"ok": False, "text": None, "in": 0, "out": 0,
                            "error": str(line["error"])}
                continue
            resp = line.get("response") or {}
            if resp.get("status_code") != 200:
                out[cid] = {"ok": False, "text": None, "in": 0, "out": 0,
                            "error": f"status {resp.get('status_code')}: "
                                     f"{resp.get('body')}"}
                continue
            body = resp["body"]
            usage = body.get("usage") or {}
            text = (body["choices"][0]["message"].get("content") or "").strip()
            rec = {"in": usage.get("prompt_tokens", 0),
                   "out": usage.get("completion_tokens", 0)}
            if not text:
                out[cid] = {"ok": False, "text": None, **rec,
                            "error": "empty content"}
            else:
                out[cid] = {"ok": True, "text": text, "error": None, **rec}
        return out


# ── the client ─────────────────────────────────────────────────────────────

class BatchLLMClient:
    """Drop-in for LLMClient that routes calls through a provider batch API.

    ``batched`` is True so the pipeline can adapt stage shapes (e.g. run
    prior-blurb chunks in parallel instead of serially). ``transport`` may be
    injected for tests; otherwise it is built from ``provider``/``model``.
    """

    batched = True

    def __init__(self, *, provider="anthropic", model=None, effort="medium",
                 linger=3.0, poll_interval=15.0, max_tokens=16000,
                 max_wait=24 * 3600, transport=None, log=None,
                 log_path=None):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        self.provider = provider
        self.model = model or PROVIDERS[provider]["default_model"]
        self.log_path = log_path or os.environ.get("LLM_LOG_CSV")
        self._context = ""
        self._csv_lock = threading.Lock()
        self.linger = linger
        self.poll_interval = poll_interval
        self.max_wait = max_wait
        self._log = log or (lambda m: None)
        if transport is not None:
            self.transport = transport
        elif provider == "groq":
            self.transport = GroqBatchTransport(self.model, effort,
                                                max_tokens, log=self._log)
        else:
            self.transport = AnthropicBatchTransport(self.model, effort,
                                                     max_tokens,
                                                     log=self._log)
        self._rates = _rates_for(self.model)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending = []
        self._seq = 0
        self._totals = {"calls": 0, "in": 0, "out": 0, "cost": 0.0}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ── the pipeline surface ─────────────────────────────────────────────
    def structured(self, *, kind, schema, system, user):
        return self._enqueue(kind, schema, system, user)

    def text(self, *, kind, system, user):
        return self._enqueue(kind, None, system, user)

    def usage_total(self):
        with self._lock:
            return dict(self._totals)

    # ── internals ────────────────────────────────────────────────────────
    def set_context(self, label):
        """Stamp subsequent calls with a pipeline stage/round label (same
        contract as LLMClient.set_context; captured at enqueue time)."""
        self._context = str(label)

    def _enqueue(self, kind, schema, system, user):
        with self._lock:
            self._seq += 1
            item = _Item(f"i{self._seq:05d}-{kind}", kind, schema, system,
                         user, context=self._context)
            self._pending.append(item)
        self._wake.set()
        return item.future.result()          # blocks until the batch lands

    def _loop(self):
        while True:
            self._wake.wait()
            time.sleep(self.linger)          # let a whole stage coalesce
            with self._lock:
                items, self._pending = self._pending, []
                self._wake.clear()           # an enqueue after this re-sets it
            if not items:
                continue
            try:
                self._flush(items)
            except Exception as e:           # submit/poll infrastructure error
                for it in items:
                    if not it.future.done():
                        it.future.set_exception(e)

    def _flush(self, items):
        from collections import Counter
        kinds = ", ".join(f"{k}x{n}" for k, n in
                          Counter(i.kind for i in items).items())
        self._log(f"[batch] submitting {len(items)} item(s) [{kinds}] …")

        def _note(what):
            return lambda a, d, e: self._log(
                f"[batch] {what} retry {a}: {str(e)[:100]} — "
                f"backing off {d:.1f}s")

        batch_id = call_with_retries(lambda: self.transport.submit(items),
                                     on_retry=_note("submit"))
        self._log(f"[batch] submitted {len(items)} item(s) [{kinds}] "
                  f"as {batch_id}")
        t0 = time.monotonic()
        while True:
            results = call_with_retries(
                lambda: self.transport.poll(batch_id),
                on_retry=_note("poll"))
            if results is not None:
                break
            if time.monotonic() - t0 > self.max_wait:
                raise RuntimeError(f"batch {batch_id} exceeded max_wait")
            time.sleep(self.poll_interval)
        n_ok = sum(1 for i in items
                   if (results.get(i.custom_id) or {}).get("ok"))
        self._log(f"[batch] {batch_id} finished in "
                  f"{time.monotonic() - t0:.0f}s: {n_ok}/{len(items)} ok")
        retry = []
        for item in items:
            rec = results.get(item.custom_id) or {
                "ok": False, "text": None, "in": 0, "out": 0,
                "error": "missing from batch results"}
            self._accrue(rec)
            err = rec["error"]
            out = None
            if rec["ok"]:
                try:
                    out = (item.schema.model_validate(json.loads(rec["text"]))
                           if item.schema is not None else rec["text"])
                except Exception as e:
                    err = f"schema validation failed: {e}"
            self._csvlog(item, rec, err)
            if err is None:
                item.future.set_result(out)
            elif item.attempts < 1:
                item.attempts += 1
                retry.append(item)
            else:
                item.future.set_exception(RuntimeError(
                    f"batch item {item.custom_id} failed twice: {err}"))
        if retry:
            self._log(f"[batch] resubmitting {len(retry)} failed item(s)")
            with self._lock:
                self._pending.extend(retry)
            self._wake.set()

    def _csvlog(self, item, rec, err):
        """One per-call CSV row (same file format as LLMClient's log_path):
        the full prompt, the raw batch result text (or the error), tokens,
        batch-discounted cost, and the stage/round context captured when the
        call was enqueued. Retried items log one row per attempt."""
        if not self.log_path:
            return
        rin, rout = self._rates
        csv_log_row(self.log_path, self._csv_lock, {
            "kind": item.kind, "context": item.context,
            "mode": "batch" if err is None else "batch-failed",
            "provider": self.provider, "model": self.model,
            "output_kind": "structured" if item.schema is not None
                           else "text",
            "input_tokens": rec["in"], "output_tokens": rec["out"],
            "cost": (rec["in"] * rin + rec["out"] * rout) / 1e6 * 0.5,
            "duration_s": round(time.monotonic() - item.t0, 3),
            "system": item.system, "user": item.user,
            "output": (rec["text"] if err is None
                       else f"ERROR: {err}\n{rec['text'] or ''}")})

    def _accrue(self, rec):
        rin, rout = self._rates
        with self._lock:
            self._totals["calls"] += 1
            self._totals["in"] += rec["in"]
            self._totals["out"] += rec["out"]
            self._totals["cost"] += (rec["in"] * rin + rec["out"] * rout) \
                / 1e6 * 0.5                  # batch = 50% of standard rates
