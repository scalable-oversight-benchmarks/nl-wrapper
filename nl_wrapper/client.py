"""
Thin wrapper around the Anthropic SDK for the story pipeline.

Defaults: claude-sonnet-4-6 with adaptive thinking kept on
(`thinking={"type":"adaptive"}`) + effort "high", structured stages via
client.messages.parse() with a Pydantic schema, and a cache_control
breakpoint on the stable system prefix (a no-op below Sonnet's ~2048-token
minimum cacheable prefix, which our per-stage system prompts are under).

Two extras the pipeline needs:
  * structured(...) returns a validated Pydantic object (or plain text).
  * a `mock` mode (no API key) that calls a per-call stub so the whole
    orchestration — schemas, chunking, calibration, compare — is
    testable offline. Provide stubs via LLMClient(mock=fn) where fn(kind,
    schema, system, user) -> schema instance / str.

CSV logging: pass `log_path=...` (or LLM_LOG_CSV env var) to append one row
per call to a running CSV — full system + user inputs, the full output (and
thinking text), token usage, stop reason, request id, and duration. The
header is written once; rows are appended thereafter (thread-safe).

Real runs require ANTHROPIC_API_KEY in the environment.
"""
from __future__ import annotations

import csv
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Type

MODEL = "claude-sonnet-4-6"   # thinking stays on (adaptive) — see structured()/text()

LOG_FIELDS = [
    "timestamp", "kind", "mode", "model", "output_kind",
    "input_tokens", "output_tokens", "cache_read_tokens",
    "cache_creation_tokens", "stop_reason", "request_id", "duration_s",
    "system", "user", "output", "thinking",
]


def _usage(resp):
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    return {
        "input_tokens": getattr(u, "input_tokens", None),
        "output_tokens": getattr(u, "output_tokens", None),
        "cache_read_tokens": getattr(u, "cache_read_input_tokens", None),
        "cache_creation_tokens": getattr(u, "cache_creation_input_tokens", None),
    }


def _thinking_text(resp):
    try:
        return "".join(b.thinking for b in resp.content
                       if getattr(b, "type", None) == "thinking")
    except Exception:
        return ""


class LLMClient:
    def __init__(self, *, model: str = MODEL, effort: str = "medium",
                 mock: Optional[Callable[..., Any]] = None,
                 max_tokens: int = 16000,
                 log_path: Optional[str] = None):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._mock = mock
        self.log_path = log_path or os.environ.get("LLM_LOG_CSV")
        self._log_lock = threading.Lock()
        self._totals = {"calls": 0, "in": 0, "out": 0}
        self._client = None
        if mock is None:
            import anthropic
            # raises clearly if no credentials are configured. Extra retries
            # ride out transient disconnects (e.g. a "Server disconnected"
            # APIConnectionError).
            self._client = anthropic.Anthropic(max_retries=5)

    # ── running usage / cost ─────────────────────────────────────────────
    def _accrue(self, usage):
        with self._log_lock:
            self._totals["calls"] += 1
            self._totals["in"] += usage.get("input_tokens") or 0
            self._totals["out"] += usage.get("output_tokens") or 0

    def usage_total(self):
        """Cumulative {calls, in, out, cost} so far (Sonnet 4.6 pricing)."""
        t = dict(self._totals)
        t["cost"] = t["in"] * 3.0 / 1e6 + t["out"] * 15.0 / 1e6
        return t

    # ── CSV logging ──────────────────────────────────────────────────────
    def _log(self, **row):
        if not self.log_path:
            return
        row.setdefault("timestamp",
                       datetime.now(timezone.utc).isoformat(timespec="seconds"))
        full = {k: row.get(k, "") for k in LOG_FIELDS}
        with self._log_lock:
            d = os.path.dirname(self.log_path)
            if d:
                os.makedirs(d, exist_ok=True)
            new = not os.path.exists(self.log_path)
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=LOG_FIELDS,
                                   extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(full)

    def _sys_blocks(self, system, cache_system):
        blocks = [{"type": "text", "text": system}]
        if cache_system:
            blocks[0]["cache_control"] = {"type": "ephemeral"}
        return blocks

    # ── structured (Pydantic) ────────────────────────────────────────────
    def structured(self, *, kind: str, schema: Type, system: str, user: str,
                   cache_system: bool = True):
        """Return a validated `schema` instance for one call.

        `kind` is a free label used for logging and to route mock stubs.
        """
        start = time.monotonic()
        if self._mock is not None:
            out = self._mock(kind=kind, schema=schema, system=system, user=user)
            self._accrue({})
            self._log(kind=kind, mode="mock", model=self.model,
                      output_kind="structured", system=system, user=user,
                      output=_to_text(out),
                      duration_s=round(time.monotonic() - start, 3))
            return out
        # parse() accepts output_config (effort) and output_format (the
        # json schema) together and merges them.
        resp = self._client.messages.parse(
            model=self.model,
            max_tokens=self.max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            system=self._sys_blocks(system, cache_system),
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        out = resp.parsed_output
        self._accrue(_usage(resp))
        self._log(kind=kind, mode="api", model=self.model,
                  output_kind="structured", system=system, user=user,
                  output=(out.model_dump_json() if out is not None else ""),
                  thinking=_thinking_text(resp),
                  stop_reason=getattr(resp, "stop_reason", None),
                  request_id=getattr(resp, "_request_id", None),
                  duration_s=round(time.monotonic() - start, 3),
                  **_usage(resp))
        if out is None:
            raise RuntimeError(
                f"{kind}: model did not return schema-valid output "
                f"(stop_reason={resp.stop_reason})")
        return out

    # ── free text ────────────────────────────────────────────────────────
    def text(self, *, kind: str, system: str, user: str,
             cache_system: bool = True) -> str:
        start = time.monotonic()
        if self._mock is not None:
            out = self._mock(kind=kind, schema=None, system=system, user=user)
            self._accrue({})
            self._log(kind=kind, mode="mock", model=self.model,
                      output_kind="text", system=system, user=user,
                      output=out,
                      duration_s=round(time.monotonic() - start, 3))
            return out
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            system=self._sys_blocks(system, cache_system),
            messages=[{"role": "user", "content": user}],
        )
        out = "".join(b.text for b in resp.content if b.type == "text")
        self._accrue(_usage(resp))
        self._log(kind=kind, mode="api", model=self.model, output_kind="text",
                  system=system, user=user, output=out,
                  thinking=_thinking_text(resp),
                  stop_reason=getattr(resp, "stop_reason", None),
                  request_id=getattr(resp, "_request_id", None),
                  duration_s=round(time.monotonic() - start, 3),
                  **_usage(resp))
        return out


def _to_text(out):
    if out is None:
        return ""
    if hasattr(out, "model_dump_json"):
        return out.model_dump_json()
    return str(out)


def default_client(**kw) -> LLMClient:
    """Real client if ANTHROPIC_API_KEY is set, else a clear error unless a
    mock is supplied."""
    if kw.get("mock") is None and not (os.environ.get("ANTHROPIC_API_KEY")
                                       or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise RuntimeError(
            "No ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN set. Either export "
            "credentials, or construct LLMClient(mock=...) for offline runs.")
    return LLMClient(**kw)
