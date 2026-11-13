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


#: `align_links`: two link accounts of one outcome that assume opposite
#: things about one unstated fact, rewritten together on the one fact the
#: reviewer names (`shared_fact`) # D-52
#: a starting-credence text is a short text of its own, like a report's
#: effect sentence: rewritten without a restricted slot (D-154)
EDGE_TEXT_ACTIONS = ("regen_relation", "regen_gate_text", "regen_part_text",
                     "regen_report_effect", "align_links", "regen_credence")


RESTRICTED_ACTIONS = ("add_setting_fact", "regen_observation", "rewrite_claim",
                      "replace_fact", "rewrite_definition")


STRUCTURE_ACTIONS = ("add_edge", "delete_edge", "delete_node", "delete_part",
                     "delete_gate")


ALL_ACTIONS = (*NUMBER_ACTIONS, *EDGE_TEXT_ACTIONS, *RESTRICTED_ACTIONS,
               *STRUCTURE_ACTIONS, "record")


#: structure edits the review CARRIES OUT (D-53); `delete_edge`,
#: `delete_part` and `delete_gate` stay proposals (a delete_gate's gate-text
#: rewrite runs)
STRUCTURE_EXECUTED = ("add_edge", "delete_node")


#: what a finding's further rewrites may be (`ReviewFinding.also`, D-211):
#: one text or one report each, never a claim, a number or the structure
ALSO_ACTIONS = ("regen_relation", "regen_gate_text", "regen_part_text", "regen_credence",
                "regen_report_effect", "regen_observation")

#: the edits that rewrite a claim's own words: a legal executed structure
#: edit is tried before any of them (ruling Q37) # D-68
CLAIM_REWRITES = ("rewrite_claim", "replace_fact", "rewrite_definition")


LIMITS = {"number": 10, "restricted": 7, "structure": 2}


#: every edit that changes the model (a number or structure edit) keeps
#: every starting credence (R2); the most ALL the review's model edits, every
#: round together, may move the hypothesis's full-reveal credence, in bits
#: of log-odds against the pipeline's graph — beyond it the unit fails and
#: the finding's text edit is tried instead; the total is 1.5 so edits can
#: push and pull on it — lower it if the rounds spend it in one direction
#: # D-54
MODEL_MAX_TOTAL_BITS = 1.5
#: the most ONE unit whose number edits are all a minor finding's one-step
#: shifts (D-224) may move the hypothesis's full-reveal credence, in bits:
#: a minor finding changes nothing a judge concludes, and one step at the
#: strong end of the scale is over two bits on its item (a report moved
#: from 1/50 to 1/11 took a hypothesis from 0.695 to 0.586 on the Triton
#: run of 2026-11-13). Over it the unit fails as over the total does: the
#: text is fitted to the number instead  # D-226
MINOR_MAX_BITS = 0.5


#: rounds (D-55): the review runs again on its own output, at
#: most this many times (`review_rounds`; the stopping rules there). 2
#: since D-228: over six reviews a third round shipped in three, with one
#: open major fewer each time, for about a fifth of the review's calls,
#: and every round adds to how far the hypothesis moves
ROUNDS = 2


#: how often one text element may be rewritten, every round together. A
#: safety limit for longer reviews: at the default ROUNDS = 2 it cannot
#: bind # D-55
REWRITE_CAP = 3


#: an identical edit refused (by the permission check) or failed in this
#: many earlier rounds is recorded, not tried again. Like REWRITE_CAP, it
#: binds only from a third round on
DEAD_END_CAP = 2


#: categories the review records but never edits # D-56
RECORD_ONLY_CATEGORIES = ("era", "insinuation")
#: the one edit a record-only category may take: an era finding, a setting
#: edit (D-162); an insinuation finding, a link between its claim and the
#: hypothesis (D-210)
RECORD_ONLY_EDITS = {"era": ("add_setting_fact",), "insinuation": ("add_edge",)}
#: the longest sentence a setting edit may add, in words (D-162)
SETTING_MAX_WORDS = 40


K_SHIFT = 2                       # a link's target band at most 2 steps away


#: a report's: at most 4 in one edit; a report's reading follows its
#: observation, not its scale word # D-57
K_SHIFT_REPORT = 4


#: a link or a report ends at most 4 steps from its band before the review,
#: every round together (ruling Q17) # D-57
K_SHIFT_TOTAL = 4


SIZE_CAP = 50                     # claims; reports do not count


SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}


def severity_rank(severity):
    """A severity's rank, lower the harsher; an unknown one ranks below
    minor (§H4: one rank at every call site)."""
    return SEVERITY_RANK.get((severity or "").lower(), len(SEVERITY_RANK))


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
