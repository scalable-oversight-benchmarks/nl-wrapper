"""Every file name of a run folder, in one place.

A run folder holds stage 1-2's files; stage 3 writes into its `review/`
subfolder (one `round-k/` per round). A set's folder holds the set's log
and summary beside one run folder per graph."""

# ── a run folder (stages 1-2) ───────────────────────────────────────────────
DOCUMENT_FILE = "decorated-causal-graph.json"
#: the document's name before 2026-10: readers of an older folder look for it too
LEGACY_DOCUMENT_FILE = "decorated.causal-graph.json"
CHECKPOINT_FILE = "decoration_checkpoint.json"
STAGE1_STATE_FILE = "stage1_state.json"
TOPIC_FILE = "topic.json"
QC_REPORT_FILE = "qc_report.json"
GRAPH_PNG_FILE = "causal-graph.png"
VIEWER_FILE = "viewer.html"
RUN_CONFIG_FILE = "run-config.json"
SUMMARY_FILE = "summary.json"
LLM_LOG_FILE = "llm_log.csv"
RUNNER_LOG_FILE = "runner.log"

# ── the outsider files (either stage's last) ────────────────────────────────
FINAL_GRAPH = "final-graph.json"
FINAL_ISSUES = "final-issues.json"
FINAL_ISSUES_MD = "final-issues.md"
FINAL_PNG = "final-graph.png"
FINAL_VIEWER = "final-viewer.html"
#: the review's ledger of findings: every finding's history (`review_ledger`)
LEDGER_FILE = "ledger.json"
LEDGER_MD = "ledger.md"

# ── stage 3: <run>/review/ ──────────────────────────────────────────────────
REVIEW_DIR = "review"
REVIEW_FILE = "review.json"
REVIEW_MD = "review.md"
REVIEWED_FILE = "reviewed-graph.json"
REVIEW_CHECKPOINT_FILE = "review_checkpoint.json"
REVIEW_PROGRESS_FILE = "review_progress.json"
REVIEW_STATE_FILE = "review_state.pkl"
SUMMARY_FILES = ("review-summary.json", "review-summary.md")
ROUND_SUMMARY_FILES = ("round-summary.json", "round-summary.md")

# ── a set's folder ──────────────────────────────────────────────────────────
SET_LOG_FILE = "set.log"
SET_SUMMARY_FILE = "set_summary.json"
