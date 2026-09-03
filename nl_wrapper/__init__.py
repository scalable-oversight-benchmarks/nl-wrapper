"""nl-wrapper — a Bayesian-network -> natural-language decoration pipeline.

Takes a formatted argument-graph JSON and produces the DECORATED gold
graph: a natural-language proposition for every node plus worded `fuzzy`
descriptions (baseline blurbs, causal relations), all
blind-QC-gated. The orchestrator is `nl_wrapper.pipeline.run(...)`
(CLI `python -m nl_wrapper <graph.json> ...`).
"""
__version__ = "0.1.0"
