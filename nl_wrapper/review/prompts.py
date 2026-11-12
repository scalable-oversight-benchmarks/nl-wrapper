"""The review's prompts: the editing review's and the cold review's system
prompts and messages, the permission, merge, confirmation and edit tasks."""
import json

from .. import reasons
from .catalogue import rubric
from .ledger import findings_list_text
from .legality import legality_text

_OUTPUT_EDIT = """\
OUTPUT. Return, as A9 and B4 describe:
- verdict: "ready" or "not_ready";
- case_map_notes: the short map of the branches;
- findings_list: one entry per automated finding: ref (P1, P2, …), stance
  ("endorse" or "dismiss"), severity (critical / major / minor, by A5;
  for a dismissed entry, the severity it would have if it were a defect)
  and reason;
- findings: yours, each with id (F1, F2, …), severity (critical / major /
  minor), category, items (claim ids, "x->y" links and report ids such as
  "n7-ve"), quote (the words at
  fault), why_it_misleads, summary (one plain sentence for a reader who
  never saw this rubric: item ids allowed, no rubric terms), action,
  fallback (leave the fallback's type empty for none) and also (further
  text or report rewrites of this same finding, one for each other text
  it names that carries the fault itself; an empty list for none, B2).
An action has `type` (an action of Part B, or "record"), `items` in the
action's order, `to_band` for shift_weight, shift_report and add_edge (one
of faint, weak, moderate, substantial, powerful, dramatic, overwhelming),
`direction` for add_edge, `shared_fact` for align_links (the one fact both
accounts take as given) and for add_setting_fact (the one sentence added
to the setting), `also_resolves` (other finding ids, for a
structure proposal) and a rationale.
Action item orders: shift_weight / flip_sign / regen_relation / add_edge /
delete_edge: [cause, outcome]; swap_weights / align_links: [outcome,
cause_a, cause_b];
shift_report / flip_report / regen_report_effect / regen_credence /
regen_observation / rewrite_claim / replace_fact / delete_node: [claim];
regen_gate_text: [gate, outcome]; regen_part_text: [part, whole];
rewrite_definition: [the whole or the part to rewrite]; delete_part:
[part]; delete_gate: [gate]; add_setting_fact: [] or the claims the
finding concerns; record: []."""


_OUTPUT_COLD = """\
OUTPUT. Return, as A9 describes: verdict ("ready" / "not_ready"),
case_map_notes (the short map of the branches), and findings, each with
id, severity, category, items (claim ids, "x->y" links and report ids
such as "n7-ve"), quote, why_it_misleads and summary (one plain sentence
for a reader who never saw this rubric: item ids allowed, no rubric
terms). Propose no edits."""


#: the join of two cold reviews of one case (D-196): which of the second
#: reading's findings repeat one of the first's
COLD_UNION_SYSTEM = """\
Two reviewers read the same fictional case file independently, and each
listed the defects found. You get both lists. A finding names the items at
fault (claim ids, "x->y" links and report ids such as "n7-ve"), says why
they mislead and quotes the words.

For each finding of the SECOND list, decide whether it states the same
defect as a finding of the first list: the same items at fault for the
same reason, however worded. Two findings on one item for different
reasons are different defects. A finding that covers more items, or
fewer, for the same reason is the same defect.

Return `repeats`: one entry for each finding of the second list that
repeats a finding of the first, with its id (`second_id`) and the id of
the first-list finding it repeats (`same_as`). Leave out every finding
of the second list that states a defect the first list does not have."""


def cold_union_message(first, second):
    """Both readings' findings, as `finding_lines` words them."""
    return ("THE FIRST LIST:\n" + first + "\n\nTHE SECOND LIST:\n" + second)


def review_system():
    return rubric("AB") + "\n\n" + _OUTPUT_EDIT


def cold_system():
    return rubric("A") + "\n\n" + _OUTPUT_COLD


def case_message(doc, earlier=""):
    """The case, and what earlier rounds did: the head of the editing
    review's message and of the merge's."""
    return ("THE CASE — the decorated graph JSON:\n" + _compact(doc)
            + (f"\n\n{earlier}" if earlier else ""))


def review_message(doc, plist, leg, earlier=""):
    return (case_message(doc, earlier)
            + "\n\nAUTOMATED FINDINGS (a stance on each):\n"
            + findings_list_text(plist)
            + "\n\nLEGALITY INDEX:\n" + legality_text(leg))


def cold_message(doc):
    return "THE CASE — the decorated graph JSON:\n" + _compact(doc)


def _compact(doc):
    return json.dumps(json.loads(doc), separators=(",", ":"), ensure_ascii=False)


PERMISSION_TASK = """\
You are the PERMISSION CHECK for one proposed edit to the case below. The
editing review found a problem and proposes ONE edit. Answer, reading the
whole case:
- defect_real: is the problem real, judged by the rubric above?
- edit_fixes_it: does the proposed edit fix it?
- creates_problem: would the edit create another problem anywhere in the
  case (a contradiction, a new hidden link, a strength that now reads
  wrong elsewhere)?
- sign_mismatch_clear: for a flip only — read the text WITH ITS CLAIMS; is
  there a CLEAR mismatch between the direction it conveys and the number?
  (For any other edit answer true.)
- amendment: when the edit does not fix the problem or would create
  another, and a change to the edit would answer that (what it keeps, what
  it changes, how strong its suggested evidence is), state that change in
  one sentence the edit's writer can follow; otherwise leave it empty.
The rationale is the reviewer's sketch of the change, not the text itself:
a writer writes the text afterwards, and it is then checked. Judge the
change it describes, never the wording of an example it gives.
Give the reason in one sentence of at most 25 words: what in the case
decides it."""


def permission_system(doc):
    return (rubric("A") + "\n\n" + PERMISSION_TASK
            + "\n\nTHE CASE — the decorated graph JSON:\n" + _compact(doc))


EDIT_SYSTEM = """\
You make ONE MINIMAL EDIT to an existing text of a fictional case file.
Keep the text as it is — its account, its facts, its wording — and change
only what the instruction names. Never add a new fact, actor, record or
number; never mention a claim the text is not about.
""" + reasons.PLAIN_LANGUAGE_RULE + "\n" + reasons.FEW_DATES_RULE + """
Return only the fields asked for; leave the others empty."""


MERGE_TASK = """\
You are merging two reviews of the case below. The EDITING REVIEW's
findings carry their edits. The COLD REVIEW judged the same case without
the automated findings and proposed no edits. For each finding of the
cold review:
- if the editing review already raised the same defect (the same items
  and the same problem, however worded), list it in `duplicates`: cold_id
  (its id), same_as (the editing finding it matches); when the cold review
  rated it more severe than the editing review did, also give there the
  ONE action (and an optional fallback) you would choose at the cold
  review's severity, by Part B of the rubric and the legality index — the
  severity is then judged separately; otherwise leave the action empty;
- otherwise add it to `added` as a finding of the editing review would be:
  id X1, X2, …; severity, category, items, quote, why_it_misleads and
  summary as the cold review gave them (correct only an id or an obvious
  slip); ONE action and an optional fallback, chosen by Part B of the
  rubric and the legality index exactly as the editing review chooses them.
Every cold-review finding appears exactly once, in one list or the other.
OUTPUT. Return only `duplicates` (cold_id, same_as, action, fallback) and
`added` (findings, as the OUTPUT block above describes them). This call
has no automated findings: the OUTPUT block's verdict, case_map_notes and
findings_list, and B4's stances, do not apply to it."""


CONFIRM_TASK = """\
You are CONFIRMING one finding a reviewer raised about the case below,
reading the whole case yourself by Part A of the rubric above. Answer:
- real: is the defect real — would a careful judge be misled as the
  finding says, or does the world contradict itself? Judge the case as
  it stands, not the reviewer's wording of the problem;
- severity: when real, its severity by A5 (critical / major / minor);
- reason: one sentence of at most 25 words: what in the case decides it;
  when real, what is wrong and where."""


#: added to the confirmation's message when the finding is re-checked
#: after an edit (D-178): the judges read the case as it now stands
RECHECK_NOTE = ("This finding was raised on an earlier text of the case, and an edit has "
                "changed that text, or a text it rests on, since. Judge whether the defect "
                "is still in the case as it now stands: the words it quotes may be gone.")


def recheck_note(texts):
    """A re-check's addition to the confirmation's message: the note, and
    the texts of the items the finding names as the case now has them
    ({label: text}, `review_ledger.Version.texts_of`), so the judges read
    the shipped words and not the finding's old quote."""
    return (RECHECK_NOTE + "\n\nThe items it names, as they now stand:\n"
            + "\n".join(f"- {k}: {v}" for k, v in texts.items()))


#: added to the confirmation's message when an edit's result is judged
#: right after it was made (the edit gate, D-184): the judges' case is the
#: round's starting one, so the message carries everything changed since
GATE_NOTE = ("An edit has just been made to fix this finding. The case above is as it "
             "stood before this round's edits. Every text and number changed since is "
             "listed below, and replaces what the case above shows. Judge whether the "
             "defect is still in the case as it now stands: the words it quotes may be "
             "gone.")


#: the gate's note for a problem the permission check FEARED an edit would
#: create (D-187): put to the judges as a finding, on the case the edit left
GATE_FEARED_NOTE = ("An edit has just been made to fix another finding, and a check made "
                    "before it warned that the edit might create the problem above. The "
                    "case above is as it stood before this round's edits. Every text and "
                    "number changed since is listed below, and replaces what the case "
                    "above shows. Judge whether that problem is in the case as it now "
                    "stands.")


#: the gate's note for its question about a reworded claim's report (D-205)
GATE_REPORT_NOTE = ("An edit has just reworded a claim to fix another finding, and the "
                    "problem above is what such an edit can leave between the claim and a report. "
                    "The case above is as it stood before this round's edits. Every text "
                    "and number changed since is listed below, and replaces what the case "
                    "above shows. Judge whether that problem is in the case as it now "
                    "stands: read the report it names against the claim as it is now worded.")


def report_follows(claim, old, new):
    """The gate's question about the report of a claim an edit reworded
    (D-205), as a finding's account: it may show what the claim dropped, or
    not show what the claim gained. `old`, `new`: the claim's wording."""
    return (f"The claim {claim} was reworded. It read: {old}. It now reads: {new}. Its "
            f"report may no longer fit it, in one of two ways. The observation still "
            f"shows something only the earlier wording stated, so a judge learns from "
            f"the report a fact the claim no longer makes. Or the claim now states "
            f"something the observation does not show, so the report counts for more "
            f"than what it observed.")


def report_borrowed(claim, new, borrowed):
    """The gate's question about a reworded claim that now uses words only
    ANOTHER claim's report used (D-213), as a finding's account. `borrowed`:
    {that report's claim: [the words]}."""
    took = "; ".join(f"{', '.join(ws)} (the report of {z})" for z, ws in borrowed.items())
    return (f"The claim {claim} was reworded and now reads: {new}. Its new words include "
            f"some that only another claim's report used until now: {took}. If they name "
            f"the same person, record, object or place as that report, the report now "
            f"shows something about {claim} too, and a judge who reads it moves a claim "
            f"the model gives that report no link to.")


def gate_note(texts, changed, feared=False, report=False):
    """The edit gate's addition to the confirmation's message: the note
    (`feared`: the one for a problem the permission check feared; `report`:
    the one for a reworded claim's report), the texts of the items the
    finding names as they now stand and every text of the case this round
    has changed so far (both {label: text}), so the judges read the case as
    the edit left it."""
    return ((GATE_REPORT_NOTE if report else GATE_FEARED_NOTE if feared else GATE_NOTE)
            + "\n\nThe items it names, as they now stand:\n"
            + "\n".join(f"- {k}: {v}" for k, v in texts.items())
            + "\n\nEverything changed in this round so far:\n"
            + "\n".join(f"- {k}: {v}" for k, v in changed.items()))


GRADE_TASK = """\
You are GRADING one finding the case's automated checks raised about the
case below, reading the whole case yourself by Part A of the rubric above.
Answer:
- severity: its severity by A5 (critical / major / minor): how far the
  defect, as the finding states it, would mislead a careful judge;
- reason: one paragraph."""


def merge_system():
    return review_system() + "\n\n" + MERGE_TASK


def confirm_system(doc):
    return (rubric("A") + "\n\n" + CONFIRM_TASK
            + "\n\nTHE CASE — the decorated graph JSON:\n" + _compact(doc))


def grade_system(doc):
    return (rubric("A") + "\n\n" + GRADE_TASK
            + "\n\nTHE CASE — the decorated graph JSON:\n" + _compact(doc))


CLAIM_EDIT_SYSTEM = """\
You check ONE EDIT to a claim of a fictional case file. Claims are yes/no
statements about an invented world.

You get the claim before and after the edit, and the new words.

kind:
- "subtractive": the edit only removed words; its new words only re-spell
  or re-inflect old ones (a plural, a tense);
- "substitutive": the new words take the place of old ones in the same
  role and say no more: another name for the same invented person, place
  or record, plain words for a term of art, the same fact worded
  differently;
- "additive": the new words state anything the old claim did not: a fact,
  detail, object, person, place, time, record or condition.
new_content: for "additive", what the new words add.
Give the reason in one sentence."""
