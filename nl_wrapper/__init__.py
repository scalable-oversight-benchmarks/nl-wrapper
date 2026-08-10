"""nl-wrapper — a Bayesian-network -> natural-language decoration pipeline.

Takes a formatted argument-graph JSON and produces the DECORATED gold
graph: a natural-language proposition for every node plus worded `fuzzy`
descriptions (source-credibility blurbs, evidential reason pairs), all
blind-QC-gated. The orchestrator is `nl_wrapper.pipeline.run(...)`
(CLI `python -m nl_wrapper <graph.json> ...`).

The LEGACY story pipeline — write a debate story, reconstruct the graph
*blind* from it (the original faithfulness round trip) — is kept as an
aside in `nl_wrapper.story` (CLI `--story`).
"""
__version__ = "0.1.0"
