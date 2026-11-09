"""nl-wrapper — a causal-graph -> natural-language decoration pipeline.

Takes a probability-flow causal-graph document and writes the DECORATED
graph: a claim for every node, a report for every piece of evidence, and
worded accounts of its links and starting credences, all
blind-QC-gated. The orchestrator is `nl_wrapper.pipeline.run(...)`
(CLI `python -m nl_wrapper <graph.json> ...`).
"""
#: the package version (semantic; the rules and every release are in
#: CHANGELOG.md). pyproject.toml and the changelog's newest entry say the same,
#: and tests/test_version.py holds the three together. The output files'
#: FORMAT versions are separate (contracts.py, issues.py).
__version__ = "1.1.0"
