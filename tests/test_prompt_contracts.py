"""The prompts' contracts (cleanup F1): the phrases a ruling put into a
prompt, or took out of it, in one table beside the golden prompts
(tests/golden/prompts/). The goldens pin every word; this file says which
words a ruling depends on, so a rewrite that drops one fails with the
ruling's name.

Each row: (what it guards, the prompt texts, phrases each must carry,
phrases none may carry, the ruling). A contract that is not a plain
phrase test (it depends on the operator, counts, or a regex) is a test of
its own below the table."""
import re

import pytest

from nl_wrapper import annotate, qc, reasons
from nl_wrapper import review as R
from nl_wrapper.stage1.prompts import BRANCH_SYSTEM, ENTRY_AUDIT_SYSTEM

CONTRACTS = [
    ("reserved strength words",
     lambda: [reasons.EDGE_FACTORS_SYSTEM, reasons.GATE_SYSTEM, reasons.EVIDENCE_SYSTEM,
              reasons.combined_edge_block()],
     ["RESERVED STRENGTH WORDS", "substantially"], [],
     "user 2026-10-14: the band words are reserved for the numbers"),
    ("reserved likelihood words", lambda: [reasons.CREDENCE_SYSTEM],
     ["RESERVED LIKELIHOOD WORDS"], [], "user 2026-10-14"),
    ("writers' word count", lambda: [reasons.EDGE_FACTORS_SYSTEM, reasons.GATE_SYSTEM],
     ["8-30 words"], [], "the writers state 8-30 words (4-40 enforced)"),
    ("a gate text's mechanism", lambda: [reasons.GATE_SYSTEM],
     ["MECHANISM MATCHES THE CHANGE"], [], "r3 review: n4's switch-off mechanism"),
    ("claims: no presupposed objects, no opinions", lambda: [annotate.SYSTEM_RULES],
     ["Never PRESUPPOSE an object or event that another claim introduces",
      "ANY combination of the case's claims", "BELIEVE, SAY, AGREE, SUSPECT"], [],
     "r3 review plan, phase A (2026-10-15)"),
    ("claims are strength-neutral", lambda: [annotate.combined_system_prompt()],
     ["STRENGTH-NEUTRAL"], ["STRENGTH COMPATIBILITY"], "user 2026-10-12"),
    ("a claim says nothing beyond its causes", lambda: [annotate.combined_system_prompt()],
     ["SAY NOTHING BEYOND YOUR CAUSES"], [], "the annotation rule (was a test of its own)"),
    ("one world, one era", lambda: [BRANCH_SYSTEM], ["ONE WORLD, ONE ERA"], [],
     "the planner and every writer keep one world"),
    ("the entry audit's questions", lambda: [ENTRY_AUDIT_SYSTEM],
     ["2. BROKEN LINKS", "3. BORROWED FACTS"], ["ARGUMENTATIVE"],
     "2026-10-28: argumentative entries are no longer audited"),
    ("the plan check's isolation", lambda: [qc.PLAN_ISOLATION_SYSTEM],
     ["merely ALIKE", "COMMON EFFECTS ARE NO LINK"], ["THE SAME KIND"],
     "the plan check: likeness and common effects are no link"),
    ("the co-parent test is marginal", lambda: [qc.COPARENT_CHECK_SYSTEM],
     ["left UNSETTLED", "BESIDES the outcome's own assertion"],
     ["settle the target claim FALSE"], "user 2026-10-06"),
    ("the coupling judge: words in both claims, a clear shift",
     lambda: [qc.COUPLING_CHECK_SYSTEM, qc.coupling_system("unrelated"),
              qc.STRAND_SCREEN_SYSTEM],
     ["scope word or unit"], ["UNSTATED", "LATENT"],
     "coupling spot-check (2026-11-05): no condition the judge supplies"),
    ("the coupling judge's clear shift", lambda: [qc.COUPLING_CHECK_SYSTEM],
     ['shift = "clear"'], [], "coupling spot-check (2026-11-05)"),
    ("the strand screen's clear shift", lambda: [qc.STRAND_SCREEN_SYSTEM],
     ["CLEARLY move"], [], "coupling spot-check (2026-11-05)"),
    ("the constitutive judge's OR rule", lambda: [qc.CONSTITUTIVE_PAIR_SYSTEM],
     ["Under OR, Y often names a CLOSED set"], [], "definitions: OR names a closed set"),
    ("the mechanism check's three questions", lambda: [qc.MECHANISM_SYSTEM],
     ["3. AGAINST THE SETTING"], [], "Port Eldin fixes (22a034f); Q10: three questions"),
    ("the report writer: claim vs observation", lambda: [reasons.EVIDENCE_SYSTEM],
     ["STATE OF THE WORLD", "INSTRUMENT'S READING", "never re-asserts the claim's content",
      "GOOD:", "BAD:", "is true or that it is false"], [],
     "KIC-9 team review (2026-10-13)"),
    ("the observation check's questions", lambda: [qc.OBSERVATION_CHECK_SYSTEM],
     ["RE-ASSERT its own claim", "DENY its own claim", "denies_claim (true or false)",
      "judged separately", "Evidence AGAINST a claim is legitimate", "however strongly",
      "DIRECTION"],
     ["SCREENING OFF", "bears_beyond"],
     "KIC-9 team review (2026-10-13); screening off has its own judge"),
    ("the screening judge", lambda: [qc.SCREENING_SYSTEM],
     ["known TRUE", "known FALSE", "THE QUESTION IN"], [],
     "the focused screening-off judge (2026-10-29)"),
]


@pytest.mark.parametrize("what, prompts, must, never, ruling", CONTRACTS,
                         ids=[c[0] for c in CONTRACTS])
def test_a_ruled_phrase_stays_in_its_prompt(what, prompts, must, never, ruling):
    for text in prompts():
        for phrase in must:
            assert phrase in text, f"{what}: {phrase!r} is gone ({ruling})"
        for phrase in never:
            assert phrase not in text, f"{what}: {phrase!r} is back ({ruling})"


def test_each_definition_prompt_carries_only_its_own_operator():
    """r3 review plan, phase A (2026-10-15): AND parts are NECESSARY and OR
    parts SUFFICIENT conditions, in condition language, each prompt carrying
    only its own operator; the part texts' judge looks for leaks only."""
    assert "NECESSARY condition" in annotate.context.part_role("and")
    assert "SUFFICIENT condition" in annotate.context.part_role("or")
    for op, own, other in (("and", "NECESSARY", "SUFFICIENT"),
                           ("or", "SUFFICIENT", "NECESSARY")):
        w = reasons.constituent_system(op)
        assert own in w and other not in w and "CONDITION LANGUAGE" in w
        g = qc.definition_check_system(op)
        assert own in g and other not in g
        assert ("ONLY WHEN this part is true" in g) == (op == "and")
        assert ("WHENEVER this part is true" in g) == (op == "or")
        assert "CONVERSE" in g and "most ordinary circumstance" not in g
        c = qc.constituent_check_system(op)
        assert "ATOMIC" in c and "not_necessary" not in c and "OVERLAPS" not in c
    assert "LEAK" in reasons.constituent_system("and", 0.01)
    assert "LEAK" not in reasons.constituent_system("and", 0.0)


def test_no_prompt_counts_a_definitions_parts():
    """User 2026-10-12: definitions are logical AND / OR only."""
    for text in (reasons.CONSTITUENT_SYSTEM, annotate.context.conj_rule("and"),
                 annotate.context.conj_rule("or"), annotate.context.part_role("and"),
                 annotate.context.part_role("or")):
        assert not re.search(r"at_least|at_most|exactly k|COUNT", text), text


def test_the_coupling_judges_ask_for_the_words_in_each_claim():
    """Coupling spot-check (2026-11-05): a shared condition is stated or
    implied in BOTH claims, never one the judge supplies."""
    for prompt in (qc.COUPLING_CHECK_SYSTEM, qc.coupling_system("unrelated"),
                   qc.STRAND_SCREEN_SYSTEM):
        assert ("state or plainly imply" in prompt and "in the words of EACH claim" in prompt
                or "name the words in EACH claim" in prompt)


def test_the_planner_asks_for_statements_and_a_clean_worked_example():
    sysp = " ".join(BRANCH_SYSTEM.split())
    assert "EVERY ENTRY IS A STATEMENT THAT CAN HOLD OR FAIL" in sysp
    assert "`if_false`" in sysp and "A WORKED EXAMPLE" in sysp
    # the example's stakes sit only in its direct causes
    ex = sysp[sysp.index("A WORKED EXAMPLE"):sysp.index("Every slot passes THE TEST")]
    assert ex.count("acts on the hypothesis DIRECTLY") == 2
    assert "The motive sits here" in ex and "The opportunity" in ex


def test_the_review_prompt_starts_at_part_a():
    assert R.rubric("A").startswith("# Part A") and "Draft 1" not in R.rubric("AB")
