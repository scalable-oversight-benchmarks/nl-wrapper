"""nl-wrapper — a causal-graph -> natural-language decoration pipeline.

Takes a probability-flow causal-graph document and writes the DECORATED
graph: a claim for every node, a report for every piece of evidence, and
worded accounts of its links and starting credences, all
blind-QC-gated. The orchestrator is `nl_wrapper.pipeline.run(...)`
(CLI `python -m nl_wrapper <graph.json> ...`).
"""
__version__ = "0.1.0"
