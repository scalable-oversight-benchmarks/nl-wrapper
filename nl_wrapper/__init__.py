"""nl-wrapper — a Bayesian-network <-> natural-language debate-story pipeline.

Takes a formatted argument-graph JSON and produces a debate story plus the
graph reconstructed *blind* from that story (a faithfulness round-trip).

The orchestrator lives in `nl_wrapper.pipeline` (`run(...)` / CLI `main()`).
Run the CLI with `python -m nl_wrapper <graph.json> ...`.
"""
__version__ = "0.1.0"
