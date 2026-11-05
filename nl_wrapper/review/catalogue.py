"""The review's catalogue: its actions by family, the limits on them
(per edit, per round, over the review), the record-only categories, and
the rubric the reviewer reads."""
from pathlib import Path

from .. import calibration as C
from ..stage2 import (
    DETS,
)

NUMBER_ACTIONS = ("shift_weight", "swap_weights", "shift_report",
                  "flip_sign", "flip_report")


#: `align_links` (user, 2026-11-05): two link accounts of one outcome that
#: assume opposite things about one unstated fact, rewritten together on the
#: one fact the reviewer names (`shared_fact`); rewritten one at a time, each
#: read fine on its own and the clash stayed (Junction 9 n8/n10 -> n9, all
#: eight rounds)
EDGE_TEXT_ACTIONS = ("regen_relation", "regen_gate_text", "regen_part_text",
                     "regen_report_effect", "align_links")


RESTRICTED_ACTIONS = ("regen_credence", "regen_observation", "rewrite_claim", "replace_fact",
                      "rewrite_definition")


STRUCTURE_ACTIONS = ("add_edge", "delete_edge", "delete_node", "delete_part",
                     "delete_gate")


ALL_ACTIONS = (*NUMBER_ACTIONS, *EDGE_TEXT_ACTIONS, *RESTRICTED_ACTIONS,
               *STRUCTURE_ACTIONS, "record")


#: structure edits the review CARRIES OUT (2026-10-27); `delete_edge`,
#: `delete_part` and `delete_gate` stay proposals (a delete_gate's gate-text
#: rewrite runs)
STRUCTURE_EXECUTED = ("add_edge", "delete_node")


LIMITS = {"number": 10, "restricted": 5, "structure": 2}


#: every edit that changes the model (a number or structure edit) keeps
#: every starting credence (R2); the most ALL the review's model edits, every
#: round together, may move the hypothesis's full-reveal credence, in bits
#: of log-odds against the pipeline's graph — beyond it the unit fails and
#: the finding's text edit is tried instead. History: a per-unit limit of
#: 0.5 (2026-10-28), then 1.0, then dropped (user, 2026-11-02: the
#: three-round Junction 9 run refused the n9->n0 swap at 1.11 bits while all
#: three rounds together had moved 0.06); the total is 1.5 so edits can push
#: and pull on it — lower it if the rounds spend it in one direction
MODEL_MAX_TOTAL_BITS = 1.5


#: rounds (user, 2026-11-02): the review runs again on its own output, at
#: most this many times (`review_rounds`; the stopping rules there)
ROUNDS = 2                        # user, 2026-11-02 (3 at first)


#: how often one text element may be rewritten, every round together
#: (churn: Junction 9's n7 gate text was rewritten three runs running).
#: A safety limit for longer reviews: at the default ROUNDS = 2 it cannot
#: bind (user, 2026-11-06: keep it)
REWRITE_CAP = 3


#: an identical edit refused (by the permission check) or failed in this
#: many earlier rounds is recorded, not tried again. Like REWRITE_CAP, it
#: binds only from a third round on
DEAD_END_CAP = 2


#: categories the review records but never edits (user rulings: era
#: 2026-10-26; insinuation 2026-10-28, advisory until we see how often it
#: is raised)
RECORD_ONLY_CATEGORIES = ("era", "insinuation")


K_SHIFT = 2                       # a link's target band at most 2 steps away


#: and at most 3 steps from the pipeline's band, every round together
#: (user, 2026-11-05: a link could move 2 steps every round, held back only
#: by the 1.5-bit budget)
K_SHIFT_TOTAL = 3


#: a report's: at most 4 (user, 2026-11-02). A report's reading follows its
#: observation, not its scale word: Junction 9's n14 (weak) and n4
#: (moderate) read dramatic once their strength sentences carried no
#: invented discount — beyond any 2-step target
K_SHIFT_REPORT = 4


SIZE_CAP = 50                     # claims; reports do not count


SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}


#: zero-call screens re-run on the final text at R0 (no stale ledger)
SCREENS = DETS


#: pipeline checks whose findings compare whole strands: shown, record-only
RECORD_ONLY_CHECKS = ("cluster_gate",)


#: weights of the change-size count (spec §7.2): a number or an edge text
#: is 1, a claim-side text 3 (other texts were written against it)
W_NUMBER, W_EDGE, W_CLAIM_SIDE = 1, 1, 3


#: sizes of the structure proposals (user's figures; proposals only in v1)
STRUCTURE_SIZE = {"add_edge": 4, "delete_edge": 4, "delete_gate": 5,
                  "delete_node": 6, "delete_part": 6}


BAND_NAMES = tuple(b[2] for b in C.FACTOR_BINS)


RUBRIC_PATH = Path(__file__).resolve().parent.parent / "graph-review-rubric.md"


def rubric(part="A"):
    """The rubric text: Part A (judging, every review) or "AB" (judging +
    the editing actions, the editing review only)."""
    text = RUBRIC_PATH.read_text()
    # the title and draft note are for the document's maintainers, not the
    # model: the prompt starts at Part A
    text = text[text.index("# Part A"):]
    head, sep, b = text.partition("\n# Part B")
    if part == "A":
        return head.strip().rstrip("-").strip()
    return (head + sep + b).strip()
