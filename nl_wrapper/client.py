"""
Unified LLM client for the decoration pipeline, built on **native orchestral**.

ONE client, two providers, selected by ``provider=`` (CLI ``--provider
{anthropic,groq}``). The *only* per-provider difference is which
``orchestral.llm`` class is instantiated and the provider-native reasoning
knob:

    anthropic → orchestral.llm.Claude(model="claude-opus-5")
                reasoning via  thinking={"type":"adaptive"} + output_config effort
    groq      → orchestral.llm.Groq(model="openai/gpt-oss-120b")
                reasoning via  reasoning_effort=<effort>

Everything else — structured (Pydantic) output, free text, running usage/cost,
CSV logging, and the offline mock — is provider-agnostic and shared.

What orchestral gives us natively (so this file no longer hand-rolls it):
  * Structured output — ``Agent.structured(user, schema)`` returns a validated
    Pydantic instance. Native json-schema constrained decoding on Groq; a
    forced-tool fallback (still schema-validated) on Claude.
  * Prompt caching — orchestral's Anthropic client applies ephemeral
    ``cache_control`` when asked; we ask by default (``prompt_cache=True`` →
    ``use_prompt_cache`` per call), and cache write/read tokens are tracked
    in ``usage_total()`` and the CSV. (Groq accepts and ignores the flag.)
  * Cost — read straight from orchestral's per-Agent accounting
    (``Agent.get_total_cost()``); NO hard-coded rate table to keep in sync.

Thinking / effort is NOT a typed param on orchestral's ``Claude``/``Groq``
classes, so it rides orchestral's **llm-kwargs passthrough**: any kwarg given
to ``Agent.run(...)`` / ``Agent.structured(...)`` is forwarded into the
provider ``create()`` call. That is the same mechanism ``reasoning_effort``
uses. See ``_reasoning_kwargs``.

The pipeline surface (unchanged):
  * ``structured(*, kind, schema, system, user)`` → schema instance.
  * ``text(*, kind, system, user)`` → str.
  * ``usage_total()`` → cumulative ``{calls, in, out, cost}``.
  * a ``mock`` mode (no API key) that calls a per-call stub so the whole
    orchestration — schemas, chunking, calibration, gates — is testable
    offline. Provide stubs via ``LLMClient(mock=fn)`` where
    ``fn(kind, schema, system, user) -> schema instance / str``.

CSV logging: pass ``log_path=...`` (or the ``LLM_LOG_CSV`` env var) to append
one row per call — provider/model, full system + user inputs, the full output
(and any thinking text), token usage, cost, and duration. The header is written
once; rows are appended thereafter (thread-safe).

Real runs need the selected provider's key in the environment
(``ANTHROPIC_API_KEY`` for anthropic, ``GROQ_API_KEY`` for groq); the client
errors clearly at construction if it is missing.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Type

from .util import _global_limit, _provider_limit, call_with_retries

# provider -> its default model + the env var holding its key. The orchestral
# llm class itself is resolved lazily in _resolve_llm_cls (keeps `import
# nl_wrapper` cheap and avoids importing orchestral in mock/offline runs).
PROVIDERS = {
    "anthropic": {"default_model": "claude-opus-5", "env_key": "ANTHROPIC_API_KEY"},
    "groq": {"default_model": "openai/gpt-oss-120b", "env_key": "GROQ_API_KEY"},
}
DEFAULT_PROVIDER = "anthropic"

LOG_FIELDS = [
    "timestamp", "kind", "context", "mode", "provider", "model",
    "output_kind", "input_tokens", "output_tokens",
    "cache_write_tokens", "cache_read_tokens", "cost", "duration_s",
    "system", "user", "output", "thinking",
    # per-call accounting a backend may fill (the Claude Code harness does):
    # the API-equivalent cost, the call's reasoning effort, its retries,
    # timeouts and rate-limit waits, and the error a failed call raised
    "notional_usd", "effort", "retries", "timeouts", "waited_s", "error",
]


def csv_log_row(path, lock, row):
    """Append one row to a per-call CSV log (shared by the sync and batch
    clients). Creates the file with a header on first write; multiline
    prompt/output text is safe (csv quoting)."""
    row.setdefault("timestamp",
                   datetime.now(timezone.utc).isoformat(timespec="seconds"))
    full = {k: row.get(k, "") for k in LOG_FIELDS}
    with lock:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS,
                               extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(full)

# Anthropic models that do NOT support adaptive thinking / output-effort (e.g.
# Haiku 4.5 returns a 400 for them) — those get a plain call. Add substrings as
# needed; every other Anthropic model is assumed to support adaptive thinking.
_NO_ADAPTIVE_THINKING = ("haiku",)

# ── prompt-cache warm-up ───────────────────────────────────────────────────
# The calls of one fan-out share their system prompt, and N calls that start
# together all miss the prompt cache and each write it. So the FIRST call for
# a (model, system) pair runs alone: calls with the same pair that arrive while
# it is in flight wait for it (at most CACHE_WARMUP_WAIT_S), then read the
# cache it wrote. Process-wide, like the cache itself; every client (this
# one, the batch-free harness backend) calls it on its real-call path. It
# covers what per-fan-out priming (util.pmap's prime=) cannot: a family first
# run with no calls, a gate's second prompt variant, and every un-primed
# fan-out.
CACHE_WARMUP_WAIT_S = 180.0
_WARMED: dict = {}
_WARMED_LOCK = threading.Lock()


def warm_wait(system, model=None):
    """Wait for a first call on this system prompt that is still in flight
    (any model when `model` is None), WITHOUT entering `cache_warmup`: a
    caller about to take a concurrency slot waits here first, so a call
    held for the cache never sits on a slot another prompt's call could
    use. No first call in flight: returns at once."""
    h = hashlib.sha1((system or "").encode("utf-8")).hexdigest()
    with _WARMED_LOCK:
        pending = [ev for (m, hh), ev in _WARMED.items()
                   if hh == h and (model is None or m == model)
                   and not ev.is_set()]
    for ev in pending:
        ev.wait(CACHE_WARMUP_WAIT_S)


@contextmanager
def cache_warmup(model, system):
    """Hold this call until the first call with the same (model, system) has
    finished (or CACHE_WARMUP_WAIT_S passed); the first call itself runs at
    once. A failed first call releases the waiters all the same."""
    key = (model, hashlib.sha1((system or "").encode("utf-8")).hexdigest())
    with _WARMED_LOCK:
        done = _WARMED.get(key)
        first = done is None
        if first:
            done = _WARMED[key] = threading.Event()
    if not first:
        done.wait(CACHE_WARMUP_WAIT_S)
        yield
        return
    try:
        yield
    finally:
        done.set()


def _supports_adaptive_thinking(model: str) -> bool:
    m = (model or "").lower()
    return not any(tag in m for tag in _NO_ADAPTIVE_THINKING)


def _last_usage(agent):
    """Best-effort ``(input, output, cache_write, cache_read)`` token split
    from the agent's last response. orchestral records a provider-shaped
    ``tokens`` dict on each response's ``Usage`` (e.g. ``{"input": ...}`` on
    Groq, ``{"prompt_tokens": ...}`` on Anthropic; with prompt caching on,
    Anthropic adds ``cache_creation_input_tokens`` /
    ``cache_read_input_tokens``). Returns zeros if the provider didn't
    report usage."""
    try:
        for msg in reversed(agent.context.messages):
            tokens = getattr(getattr(msg, "usage", None), "tokens", None)
            if tokens:
                tin = tokens.get("input") or tokens.get("prompt_tokens") or 0
                tout = tokens.get("output") or tokens.get("completion_tokens") or 0
                cw = tokens.get("cache_creation_input_tokens") or 0
                cr = tokens.get("cache_read_input_tokens") or 0
                return int(tin), int(tout), int(cw), int(cr)
    except Exception:
        pass
    return 0, 0, 0, 0


def _thinking_text(agent):
    """Best-effort provider thinking/reasoning text from the last raw response
    (Anthropic emits ``thinking`` content blocks). Empty string when absent."""
    try:
        content = getattr(agent.llm.last_raw_response, "content", None) or []
        return "".join(getattr(b, "thinking", "") for b in content
                       if getattr(b, "type", None) == "thinking")
    except Exception:
        return ""


def _repair_structured(schema: Type, err: Exception):
    """Deterministic salvage of an orchestral ``StructuredOutputError``.

    orchestral's forced-tool structured path (used on Claude) occasionally gets
    the payload DOUBLE-ENCODED: the model calls the schema-tool with the whole
    object serialized as a JSON string — either as the entire argument payload
    or stuffed under a single key (e.g. ``{"propositions": '{"theme": ...}'}``).
    The error object carries the full raw payload in ``.raw``; if any string in
    it parses as JSON that validates against ``schema``, return that instance.
    Costs no API call. Returns None when nothing salvages (caller re-raises).
    """
    import json as _json
    raw = getattr(err, "raw", None)
    candidates = []
    if isinstance(raw, str):
        candidates.append(raw)
    elif isinstance(raw, dict):
        candidates.extend(v for v in raw.values() if isinstance(v, str))
    for cand in candidates:
        try:
            return schema.model_validate(_json.loads(cand))
        except Exception:
            continue
    return _xml_param_salvage(schema, raw)


# Amended re-asks after a rejected structured payload (per call; the
# transport-level max_retries is separate). ONE re-ask: the drift fault is
# window-correlated, so a second immediate retry mostly pays to fail —
# coverage re-judges stragglers in a later verification pass instead.
# Each failed attempt is logged and salvage-checked before the re-ask.
_SCHEMA_RETRIES = 1

_XML_FRAG_RE = re.compile(r'(\w+)"\s*>\s*(.*?)\s*</parameter>', re.DOTALL)


def _xml_param_salvage(schema: Type, raw):
    """Salvage sonnet-5's JSON->XML encoding drift: the forced-tool payload
    sometimes starts as JSON, then the model switches to Anthropic's
    '<parameter name="x">value</parameter>' syntax mid-object — the
    remaining fields arrive EMBEDDED in the first field's string value
    (often with the first tag's opening mangled, e.g. 'estatement">true').
    Extract the fragments, match them to schema fields by name suffix,
    trim the XML out of the host string, and revalidate. No API call."""
    if not isinstance(raw, dict):
        return None
    fields = list(getattr(schema, "model_fields", {}))
    merged, changed = dict(raw), False
    for key, val in raw.items():
        if not isinstance(val, str):
            continue
        hits = list(_XML_FRAG_RE.finditer(val))
        if not hits:
            continue
        for m in hits:
            name = m.group(1)
            tgt = next((f for f in fields
                        if f == name or f.endswith(name)
                        or name.endswith(f)), None)
            if tgt and tgt not in raw:
                merged[tgt] = m.group(2)
                changed = True
        if changed:
            host = val[:hits[0].start()].split("<parameter")[0]
            merged[key] = host.rstrip('<"\n ')
    if not changed:
        return None
    try:
        return schema.model_validate(merged)
    except Exception:
        return None


class LLMClient:
    """One orchestral-backed client for both providers.

    Args:
        provider: ``"anthropic"`` (default) or ``"groq"``. Selects which
            ``orchestral.llm`` class backs every call.
        model: provider-hosted model id; defaults to the provider's sweet-spot
            model (``claude-opus-5`` / ``openai/gpt-oss-120b``).
        effort: reasoning effort, mapped to the provider-native knob (Anthropic
            adaptive-thinking ``output_config`` effort; Groq ``reasoning_effort``).
        mock: offline stub ``fn(kind, schema, system, user)``; when set, no API
            key is required and no provider is contacted.
        max_tokens: max output tokens per call.
        log_path: CSV path for per-call logging (falls back to ``LLM_LOG_CSV``).
    """

    def __init__(self, *, provider: str = DEFAULT_PROVIDER,
                 model: Optional[str] = None, effort: str = "medium",
                 mock: Optional[Callable[..., Any]] = None,
                 max_tokens: int = 16000, max_retries: int = 5,
                 prompt_cache: bool = True,
                 log_path: Optional[str] = None):
        if provider not in PROVIDERS:
            raise ValueError(
                f"unknown provider {provider!r}; choose from "
                f"{sorted(PROVIDERS)}")
        self.provider = provider
        self.model = model or PROVIDERS[provider]["default_model"]
        self.effort = effort
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.prompt_cache = prompt_cache
        self._mock = mock
        self.log_path = log_path or os.environ.get("LLM_LOG_CSV")
        self._context = ""       # free label stamped on every logged call
        self._log_lock = threading.Lock()
        self._totals = {"calls": 0, "in": 0, "out": 0,
                        "cache_write": 0, "cache_read": 0, "cost": 0.0}
        self._llm_cls = None
        if mock is None:
            key = PROVIDERS[provider]["env_key"]
            if not os.environ.get(key):
                raise RuntimeError(
                    f"{key} is not set. Export it (or load it via the "
                    f"pipeline's --env-file) to use the {provider!r} provider, "
                    f"or construct LLMClient(mock=...) for offline runs.")
            self._llm_cls = self._resolve_llm_cls(provider)

    @staticmethod
    def _resolve_llm_cls(provider: str):
        # Imported lazily so `import nl_wrapper` stays cheap and offline/mock
        # runs never need orchestral installed.
        from orchestral.llm import Claude, Groq
        return {"anthropic": Claude, "groq": Groq}[provider]

    def _gated(self, fn):
        """Run one provider call under the process-wide cap AND the
        per-provider cap (fixed acquisition order: global then provider —
        no deadlock). Each actual API call occupies one slot of each."""
        sem = _global_limit()
        psem = _provider_limit(self.provider)
        from contextlib import ExitStack
        with ExitStack() as st:
            if sem:
                st.enter_context(sem)
            if psem:
                st.enter_context(psem)
            return fn()

    def _agent(self, system: str):
        # A fresh Agent per call: Agents are cheap and hold per-call
        # conversation state, so concurrent calls (the pipeline fans stages out
        # across a thread pool) never share mutable model state.
        from orchestral import Agent
        return Agent(llm=self._llm_cls(model=self.model), system_prompt=system)

    def _note_retry(self, kind):
        """A backoff logger for call_with_retries — a large run should say
        it is riding out a rate limit, not look hung."""
        def note(attempt, delay, exc):
            print(f"[retry {attempt}/{self.max_retries}] {kind} "
                  f"({self.provider}/{self.model}): {str(exc)[:120]} — "
                  f"backing off {delay:.1f}s", flush=True)
        return note

    def _reasoning_kwargs(self, kind=None) -> dict:
        """Provider-native reasoning/effort knob + prompt-cache opt-in,
        passed via orchestral's llm-kwargs passthrough (forwarded into the
        provider ``call_api``). ``use_prompt_cache`` makes orchestral apply
        ephemeral cache_control on Anthropic (0.1x reads / 1.25x writes,
        tracked in usage); Groq accepts and ignores it. The effort is
        per-call-kind: stage-1 kinds think at "high", everything else at
        this client's own effort (see ``KIND_EFFORT``)."""
        effort = effort_for(kind, self.effort)
        if self.provider == "anthropic":
            kw = {"max_tokens": self.max_tokens,
                  "use_prompt_cache": self.prompt_cache}
            # adaptive thinking + output-effort aren't supported on every
            # Anthropic model (e.g. Haiku 4.5 400s); send a plain call for those.
            if _supports_adaptive_thinking(self.model):
                kw["thinking"] = {"type": "adaptive"}
                kw["output_config"] = {"effort": effort}
            return kw
        # groq (and other open models): the gpt-oss reasoning knob
        return {"reasoning_effort": effort,
                "max_tokens": self.max_tokens,
                "use_prompt_cache": self.prompt_cache}

    # ── running usage / cost ─────────────────────────────────────────────
    def _accrue(self, agent) -> None:
        tin, tout, cw, cr = _last_usage(agent)
        with self._log_lock:
            self._totals["calls"] += 1
            self._totals["in"] += tin
            self._totals["out"] += tout
            self._totals["cache_write"] += cw
            self._totals["cache_read"] += cr
            # cost from orchestral's per-Agent accounting; a fresh Agent per
            # call means get_total_cost() is exactly this call's cost.
            self._totals["cost"] += float(agent.get_total_cost())

    def usage_total(self):
        """Cumulative ``{calls, in, out, cache_write, cache_read, cost}``.
        ``cost`` is USD from orchestral's per-Agent accounting (cache-aware
        rates included; no hard-coded table). ``in`` excludes cached-prefix
        tokens — the true input volume is in + cache_write + cache_read."""
        with self._log_lock:
            return dict(self._totals)

    # ── CSV logging ──────────────────────────────────────────────────────
    def set_context(self, label):
        """Stamp subsequent logged calls with a pipeline stage/round label
        (e.g. "claims:1", "texts:repair-2") so call logs can be analyzed
        per stage and per QC round."""
        self._context = str(label)

    def _log(self, **row):
        if not self.log_path:
            return
        row.setdefault("provider", self.provider)
        row.setdefault("model", self.model)
        row.setdefault("context", self._context)
        csv_log_row(self.log_path, self._log_lock, row)

    def _log_structured_failure(self, kind, system, user, agent, err):
        """CSV row for a failed structured attempt (mode="api-error"):
        the raw rejected payload lands in `output`, so schema failures
        carry their evidence instead of vanishing into an exception."""
        import json as _json
        try:
            raw = _json.dumps(getattr(err, "raw", None), default=str)
        except Exception:
            raw = repr(getattr(err, "raw", None))
        tin, tout, cw, cr = _last_usage(agent) if agent is not None \
            else (0, 0, 0, 0)
        self._log(kind=kind, mode="api-error", output_kind="structured",
                  system=system, user=user, output=raw[:20000],
                  thinking=_thinking_text(agent) if agent is not None
                  else "",
                  input_tokens=tin, output_tokens=tout,
                  cache_write_tokens=cw, cache_read_tokens=cr)

    # ── structured (Pydantic) ────────────────────────────────────────────
    def structured(self, *, kind: str, schema: Type, system: str, user: str):
        """Return a validated ``schema`` instance for one call.

        ``kind`` is a free label used for logging and to route mock stubs.
        Prompt caching is handled natively by orchestral on Anthropic (and
        does not exist on Groq) — there is no per-call knob.
        """
        start = time.monotonic()
        if self._mock is not None:
            out = self._mock(kind=kind, schema=schema, system=system, user=user)
            with self._log_lock:
                self._totals["calls"] += 1
            self._log(kind=kind, mode="mock", output_kind="structured",
                      system=system, user=user, output=_to_text(out),
                      duration_s=round(time.monotonic() - start, 3))
            return out
        with cache_warmup(self.model, system):
            return self._structured_call(kind, schema, system, user, start)

    def _structured_call(self, kind, schema, system, user, start):
        mode = "api"
        holder: dict = {}

        def _attempt(text):
            # fresh Agent per attempt: a failed attempt's conversation state
            # must never leak into the retry. The process-wide concurrency
            # cap (NL_WRAPPER_MAX_CONCURRENCY) is acquired HERE, per actual
            # API call — votes, confirms, and retries each count one slot,
            # so the cap tracks true in-flight calls (pmap used to gate
            # whole thunks, undercounting multi-call thunks up to 3x).
            def _once():
                holder["agent"] = self._agent(system)
                return self._gated(lambda: holder["agent"].structured(
                    text, schema, **self._reasoning_kwargs(kind)))
            return call_with_retries(_once, retries=self.max_retries,
                                     on_retry=self._note_retry(kind))

        try:
            out = _attempt(user)
        except Exception as e:
            from orchestral.llm.base.structured import StructuredOutputError
            if not isinstance(e, StructuredOutputError):
                raise
            # Evidence first (failed attempts previously vanished into the
            # exception), then free salvage, then up to _SCHEMA_RETRIES
            # amended re-asks — each failure logged and salvaged the same
            # way. Bounded so a bad provider window (the sonnet-5 encoding
            # drift is stochastic and time-varying) cannot spiral into
            # unbounded per-item spend.
            self._log_structured_failure(kind, system, user,
                                         holder.get("agent"), e)
            out = _repair_structured(schema, e)
            mode = "api-repaired"      # payload salvaged locally
            retries = 0
            while out is None:
                if retries >= _SCHEMA_RETRIES:
                    agent = holder.get("agent")
                    if agent is not None:
                        self._accrue(agent)
                    raise
                retries += 1
                prev = holder.get("agent")
                if prev is not None:
                    self._accrue(prev)          # failed call still cost money
                amended = (f"{user}\n\nYOUR PREVIOUS STRUCTURED REPLY was "
                           f"rejected by the schema validator: "
                           f"{str(e)[:400]}\nReturn the COMPLETE object — "
                           f"fill EVERY required field with your single "
                           f"best committed value.")
                try:
                    out = _attempt(amended)
                    mode = "api-schema-retry"
                except Exception as e2:
                    if not isinstance(e2, StructuredOutputError):
                        agent2 = holder.get("agent")
                        if agent2 is not None and agent2 is not prev:
                            self._accrue(agent2)
                        raise
                    e = e2
                    self._log_structured_failure(kind, system, amended,
                                                 holder.get("agent"), e2)
                    out = _repair_structured(schema, e2)
                    mode = "api-repaired"
        agent = holder["agent"]
        self._accrue(agent)
        tin, tout, cw, cr = _last_usage(agent)
        self._log(kind=kind, mode=mode, output_kind="structured",
                  system=system, user=user,
                  output=(out.model_dump_json() if out is not None else ""),
                  thinking=_thinking_text(agent),
                  input_tokens=tin, output_tokens=tout,
                  cache_write_tokens=cw, cache_read_tokens=cr,
                  cost=float(agent.get_total_cost()),
                  duration_s=round(time.monotonic() - start, 3))
        return out

    # ── free text ────────────────────────────────────────────────────────
    def text(self, *, kind: str, system: str, user: str) -> str:
        start = time.monotonic()
        if self._mock is not None:
            out = self._mock(kind=kind, schema=None, system=system, user=user)
            with self._log_lock:
                self._totals["calls"] += 1
            self._log(kind=kind, mode="mock", output_kind="text",
                      system=system, user=user, output=out,
                      duration_s=round(time.monotonic() - start, 3))
            return out
        with cache_warmup(self.model, system):
            return self._text_call(kind, system, user, start)

    def _text_call(self, kind, system, user, start):
        holder: dict = {}

        def _once():
            holder["agent"] = self._agent(system)
            msg = self._gated(lambda: holder["agent"].run(
                user, **self._reasoning_kwargs(kind)))
            return getattr(msg, "text", None) or str(msg)

        out = call_with_retries(_once, retries=self.max_retries,
                                on_retry=self._note_retry(kind))
        agent = holder["agent"]
        self._accrue(agent)
        tin, tout, cw, cr = _last_usage(agent)
        self._log(kind=kind, mode="api", output_kind="text",
                  system=system, user=user, output=out,
                  thinking=_thinking_text(agent),
                  input_tokens=tin, output_tokens=tout,
                  cache_write_tokens=cw, cache_read_tokens=cr,
                  cost=float(agent.get_total_cost()),
                  duration_s=round(time.monotonic() - start, 3))
        return out


def _to_text(out):
    if out is None:
        return ""
    if hasattr(out, "model_dump_json"):
        return out.model_dump_json()
    return str(out)


# ── per-task model routing ─────────────────────────────────────────────────
# The DEFAULT distribution (2026-10-16): Opus 5 for every call — the
# production decoration standard (the subscription-backed harness path runs
# the same model). The pipeline CLI takes its --provider/--model defaults
# from "default". A different model for one task (the cheap-model split of
# 2026-08: gpt-oss default + a stronger restatement gate) goes through
# per-task routing (`models=` / --models); the separate restatement judge
# client was removed on 2026-10-16.
DEFAULT_MODELS = {
    "default": "anthropic/claude-opus-5",
}

# per-call-kind reasoning effort: stage 1's topic and sub-topic audit
# think at "high". Every other call runs at the client's own default
# effort ("medium"). The stage-1 planner is deliberately absent, first
# plan ("branches") and REPLAN ("branches_replan") alike: at "high" a Pier 9
# replan reasoned for 62k tokens and 887 s (2026-10-27), and the first-plan
# experiment (2026-11-04, gen-437, five plans an arm) found high no better
# than medium — median plan-check weight 21 vs 22, best 16 vs 17, a wider
# spread — at 2.4x the plan time and 2.5x the output tokens.
# Every annotation call, the gate claim's included, runs at the default too:
# stage 1 plans each gate strand, so no annotation call names one any more.
KIND_EFFORT = {"topic": "high", "subtopic_audit": "high",
               # the whole-graph review: ONE call reads the entire case and
               # answers with every finding and its edit (user, 2026-10-26);
               # its permission checks and text edits stay at the default
               "review": "high",
               # the hybrid review's merge assigns the independent read's
               # new findings their edits, as the review does (2026-11-02)
               "review_merge": "high"}


def effort_for(kind, default="medium"):
    """The reasoning effort for one call `kind` (see KIND_EFFORT)."""
    return KIND_EFFORT.get(kind, default)

# task name -> the call `kind`s it covers. Kinds not listed under any task
# route to the default client.
TASK_KINDS = {
    "topic": ("topic", "branches", "branches_replan", "subtopic_audit",
              "plan_isolation"),
    "annotate": ("annotate_edges", "annotate_repair", "annotate_edit"),
    "reasons": ("edge_reasons", "gate_texts", "constituent_texts"),
    "blurbs": ("prior_blurbs", "evidence"),
    "edge_gate": ("qc_factors",),
    "mechanism_gate": ("qc_mechanism",),
    "evidence_gate": ("qc_evidence", "qc_observation", "qc_screening"),
    "coparent_gate": ("qc_coparents", "qc_gate_family"),
    "coupling_gate": ("qc_coupling", "qc_cluster"),
    "restatement_gate": ("qc_restatement",),
    "constituent_gate": ("qc_constituent",),
    "definition_gate": ("qc_definition",),
    "cause_order_gate": ("qc_cause_order",),
    "isolation_gate": ("qc_isolation",),
    "plan_fidelity_gate": ("qc_plan_fidelity",),
    "link_consistency_gate": ("qc_link_consistency",),
    "credence_gate": ("qc_credence",),
    "entity_register": ("entity_register",),
    "gate_effect_gate": ("qc_gate_effect",),
    # the whole-graph review (stage 4): the review calls, the permission
    # check per edit, and the minimal text edits
    "review": ("review", "review_permission", "review_edit", "review_stances"),
}


class ModelRouter:
    """Dispatch each LLM call to a per-task client by the call's `kind`.

    `models` maps task names (TASK_KINDS keys, plus "default") to either a
    ready LLMClient instance or a "provider/model" spec string. Spec-built
    clients inherit the base client's effort, prompt-cache setting, and CSV
    log path — one unified call log — and identical specs share one client
    (one usage ledger, one prompt cache namespace). Tasks not named route
    to the base client (or the "default" entry when given).

    The router exposes the same structured()/text()/set_context()/
    usage_total() surface as LLMClient, so it drops in anywhere run()
    takes a client.
    """

    def __init__(self, base, models):
        shared = {}

        def resolve(spec):
            if isinstance(spec, str):
                if spec not in shared:
                    provider, _, model = spec.partition("/")
                    shared[spec] = LLMClient(
                        provider=provider, model=model or None,
                        effort=base.effort, prompt_cache=base.prompt_cache,
                        log_path=base.log_path)
                return shared[spec]
            return spec

        unknown = set(models) - set(TASK_KINDS) - {"default"}
        if unknown:
            raise ValueError(
                f"unknown task name(s) in models: {sorted(unknown)}; "
                f"valid: {sorted(TASK_KINDS)} + 'default'")
        self.default = resolve(models["default"]) if "default" in models \
            else base
        self._by_kind = {}
        for task, kinds in TASK_KINDS.items():
            if task in models:
                c = resolve(models[task])
                for k in kinds:
                    self._by_kind[k] = c

    def _client(self, kind):
        return self._by_kind.get(kind, self.default)

    def _clients(self):
        out = []
        for c in (self.default, *self._by_kind.values()):
            if not any(c is o for o in out):
                out.append(c)
        return out

    def structured(self, *, kind: str, schema, system: str, user: str):
        return self._client(kind).structured(kind=kind, schema=schema,
                                             system=system, user=user)

    def text(self, *, kind: str, system: str, user: str) -> str:
        return self._client(kind).text(kind=kind, system=system, user=user)

    def set_context(self, label):
        for c in self._clients():
            getattr(c, "set_context", lambda _l: None)(label)

    def usage_total(self):
        tot = {}
        for c in self._clients():
            for k, v in c.usage_total().items():
                if isinstance(v, (int, float)):
                    tot[k] = tot.get(k, 0) + v
        if "cost" in tot:
            tot["cost"] = round(tot["cost"], 6)
        return tot

    def usage_by_model(self):
        """{"provider/model": usage_total} per underlying client."""
        out = {}
        for c in self._clients():
            key = f"{c.provider}/{c.model}"
            u = c.usage_total()
            if key in out:
                for k, v in u.items():
                    if isinstance(v, (int, float)):
                        out[key][k] = out[key].get(k, 0) + v
            else:
                out[key] = dict(u)
        return out


# kept as an alias for external callers (notebooks); construct LLMClient
# directly in new code
default_client = LLMClient
