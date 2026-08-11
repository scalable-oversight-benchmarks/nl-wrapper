#!/usr/bin/env python3
"""Print the org's current API rate limits (both providers) and the
recommended decorate_set --budget, computed from the measured per-call
profile. Run before a big set; limits move with tier and spend.

    python tools/probe_limits.py --env-file /path/.env
"""
import argparse
import os
from pathlib import Path


def _load_env_file(path):
    # minimal KEY=VALUE loader (no pipeline import: the probe must run
    # without probability-flow on the path)
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# measured on sonnet-5 gate traffic (2026-08-11): ~6s/call, ~340 out tok,
# ~3k in tok (incl. cache reads); one in-flight slot ~10 calls/min
_CALLS_PER_SLOT_MIN = 10
_OUT_PER_CALL = 340
_IN_PER_CALL = 3000
_SAFETY = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--model", default="claude-sonnet-5")
    args = ap.parse_args()
    if args.env_file:
        _load_env_file(args.env_file)

    import anthropic
    c = anthropic.Anthropic()
    r = c.messages.with_raw_response.create(
        model=args.model, max_tokens=1,
        messages=[{"role": "user", "content": "hi"}])
    h = {k: int(v) for k, v in r.headers.items()
         if k.startswith("anthropic-ratelimit") and k.endswith("-limit")}
    print(f"== anthropic ({args.model}) ==")
    for k, v in sorted(h.items()):
        print(f"  {k.split('anthropic-ratelimit-')[1]}: {v:,}")
    rpm = h.get("anthropic-ratelimit-requests-limit", 0)
    otpm = h.get("anthropic-ratelimit-output-tokens-limit", 0)
    itpm = h.get("anthropic-ratelimit-input-tokens-limit", 0)
    bounds = [b for b in (
        rpm / _CALLS_PER_SLOT_MIN if rpm else None,
        otpm / (_CALLS_PER_SLOT_MIN * _OUT_PER_CALL) if otpm else None,
        itpm / (_CALLS_PER_SLOT_MIN * _IN_PER_CALL) if itpm else None,
    ) if b]
    if bounds:
        ceil = min(bounds)
        print(f"  -> sustainable in-flight ceiling ~{ceil:.0f}; "
              f"recommended decorate_set --budget "
              f"{max(8, int(ceil * _SAFETY))}")

    try:
        import requests
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization":
                     f"Bearer {os.environ['GROQ_API_KEY']}"},
            json={"model": "openai/gpt-oss-120b", "max_tokens": 1,
                  "messages": [{"role": "user", "content": "hi"}]},
            timeout=30)
        print("== groq (gpt-oss-120b) ==")
        for k in ("x-ratelimit-limit-requests", "x-ratelimit-limit-tokens"):
            if k in resp.headers:
                print(f"  {k.split('x-ratelimit-limit-')[1]}: "
                      f"{int(resp.headers[k]):,}")
        tpm = int(resp.headers.get("x-ratelimit-limit-tokens", 0))
        if tpm:
            # TPM, not requests, is the groq ceiling. Empirical: 4
            # graphs at nominal 32 in-flight (~150k tok/min) ran with
            # zero throttling; scale the groq cap from that anchor.
            gb = max(8, int(32 * (tpm / 250_000)))
            print(f"  -> for the default groq+sonnet-judge stack use "
                  f"decorate_set --groq-budget {gb} (with a wide global "
                  f"--budget for the sonnet judge)")
    except Exception as e:
        print(f"(groq probe skipped: {type(e).__name__})")


if __name__ == "__main__":
    main()
