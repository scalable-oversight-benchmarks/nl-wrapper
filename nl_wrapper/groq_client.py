"""Groq/orchestral backend for the story pipeline — the cheap, fast path.

The pipeline takes its LLM client as an argument (`pipeline.run(client, ...)`)
and only ever calls three methods on it — `structured()`, `text()`, and
`usage_total()` — so a backend is a drop-in class. `GroqClient` implements that
same surface as `nl_wrapper.client.LLMClient`, but runs against open models on
Groq via `orchestral-ai` instead of the Anthropic SDK.

Why this backend
----------------
`structured()` is backed by orchestral's **native json-schema constrained
decoding** (`Agent.structured(user, schema, mode="auto")` → json-schema on
Groq), so the model's output is schema-valid *by construction* — no post-hoc
tool-validation 400s on the cheaper open models. That is what makes gpt-oss-120b
a viable, and far cheaper, stand-in for Sonnet on the structured stages.

Measured (`--no-story`, decorating argument graphs):

    single 43-node graph : Groq gpt-oss-120b ~$0.008 / ~6 s
                           vs Sonnet 4.6      ~$0.20  / ~106 s
    full 16-graph batch  : ~$0.11 / ~29 s (graphs run in parallel)
                           vs Anthropic sequential ~$3.0 / ~30 min

    => ~26x cheaper per graph, and ~60x faster on the batch with cross-graph
       parallelism (each graph's chunk annotation is already parallel inside
       the pipeline).

Requirements
------------
* `orchestral-ai>=1.7.0` (native constrained decoding lives here).
* `GROQ_API_KEY` in the environment.

Usage
-----
    from nl_wrapper import pipeline
    from nl_wrapper.groq_client import GroqClient

    res = pipeline.run(GroqClient(model="openai/gpt-oss-120b"), graph, ...)

This is an **opt-in** backend. The default path is still Anthropic
(`nl_wrapper.client.LLMClient` / `default_client()`); nothing here changes it.

Thread-safety
-------------
The pipeline fans stages out across a thread pool. `GroqClient` builds a fresh
`Agent` per call (Agents are cheap and hold per-call conversation state), so
concurrent calls never share mutable model state. The only shared state is the
running-usage counter, guarded by a lock.
"""
from __future__ import annotations

import os
import threading
from typing import Type

DEFAULT_MODEL = "openai/gpt-oss-120b"


def _last_usage(agent):
    """Best-effort {input, output} token split from the agent's last response.

    orchestral records per-response `Usage` on the agent's context; its `tokens`
    dict is provider-shaped (e.g. {"input": ..., "output": ..., "total_tokens":
    ...}). We read the most recent one. Returns (in, out) ints, (0, 0) if the
    provider didn't report usage.
    """
    try:
        for msg in reversed(agent.context.messages):
            tokens = getattr(getattr(msg, "usage", None), "tokens", None)
            if tokens:
                tin = tokens.get("input") or tokens.get("prompt_tokens") or 0
                tout = tokens.get("output") or tokens.get("completion_tokens") or 0
                return int(tin), int(tout)
    except Exception:
        pass
    return 0, 0


class GroqClient:
    """Drop-in for `nl_wrapper.client.LLMClient`, backed by orchestral + Groq.

    Implements the exact public surface the pipeline uses:

    * ``structured(*, kind, schema, system, user, cache_system=True)`` —
      returns a validated ``schema`` (Pydantic) instance, via native
      json-schema constrained decoding on Groq.
    * ``text(*, kind, system, user, cache_system=True)`` — returns the model's
      free-text reply as a ``str``.
    * ``usage_total()`` — cumulative ``{calls, in, out, cost}`` so far, with
      ``cost`` read straight from orchestral's per-Agent accounting (accurate
      Groq pricing, no hard-coded rate table).

    ``kind`` is a free label the pipeline uses for logging/routing; it is
    accepted for interface parity. ``cache_system`` is accepted for parity but
    has no effect here (Groq has no explicit prompt-cache breakpoint API); the
    system prompt is passed on every call.

    Args:
        model: any Groq-hosted model id orchestral understands. Default
            ``"openai/gpt-oss-120b"`` — the validated price/quality sweet spot
            for this pipeline.
    """

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self._lock = threading.Lock()
        self._totals = {"calls": 0, "in": 0, "out": 0, "cost": 0.0}
        if not os.environ.get("GROQ_API_KEY"):
            raise RuntimeError(
                "GROQ_API_KEY is not set. Export it (or load it via the "
                "pipeline's --env-file) to use the Groq backend.")

    # ── running usage / cost ─────────────────────────────────────────────
    def _accrue(self, agent) -> None:
        tin, tout = _last_usage(agent)
        with self._lock:
            self._totals["calls"] += 1
            self._totals["in"] += tin
            self._totals["out"] += tout
            # cost comes from orchestral's own per-model accounting — no rate
            # table to keep in sync.
            self._totals["cost"] += float(agent.get_total_cost())

    def _agent(self, system: str):
        # Imported lazily so `import nl_wrapper` stays cheap and doesn't hard-
        # require orchestral unless the Groq backend is actually used.
        from orchestral import Agent
        from orchestral.llm import Groq
        return Agent(llm=Groq(model=self.model), system_prompt=system)

    # ── structured (Pydantic) ────────────────────────────────────────────
    def structured(self, *, kind: str, schema: Type, system: str, user: str,
                   cache_system: bool = True):
        """Return a validated ``schema`` instance for one call.

        Uses native json-schema constrained decoding (``mode="auto"``), so the
        returned object is guaranteed to validate against ``schema``.
        """
        agent = self._agent(system)
        out = agent.structured(user, schema)
        self._accrue(agent)
        return out

    # ── free text ────────────────────────────────────────────────────────
    def text(self, *, kind: str, system: str, user: str,
             cache_system: bool = True) -> str:
        agent = self._agent(system)
        msg = agent.run(user)
        self._accrue(agent)
        return getattr(msg, "text", None) or str(msg)

    # ── cumulative usage ─────────────────────────────────────────────────
    def usage_total(self):
        """Cumulative ``{calls, in, out, cost}`` across all calls so far.

        ``cost`` is USD from orchestral's per-Agent accounting; ``in``/``out``
        are summed token counts where the provider reports them (0 otherwise).
        """
        with self._lock:
            return dict(self._totals)
