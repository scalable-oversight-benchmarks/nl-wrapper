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

from nl_wrapper import annotate, gating, qc, reasons
from nl_wrapper import review as R
from nl_wrapper.stage1.prompts import BRANCH_SYSTEM, ENTRY_AUDIT_SYSTEM, SHAPE_AUDIT_SYSTEM


def _flat(*texts):
    """Each text with its whitespace collapsed (a phrase that wraps)."""
    return [" ".join(t.split()) for t in texts]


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
    ("a claim says nothing beyond its links", lambda: [annotate.combined_system_prompt()],
     ["SAY NOTHING BEYOND YOUR LINKS"], ["SAY NOTHING BEYOND YOUR CAUSES"],
     "the annotation rule (was a test of its own); G9 CL-06: a cause bears on its outcome"),
    ("one world, one era",
     lambda: [BRANCH_SYSTEM, annotate.combined_system_prompt(), reasons.EDGE_FACTORS_SYSTEM,
              reasons.CREDENCE_SYSTEM, reasons.EVIDENCE_SYSTEM, reasons.GATE_SYSTEM,
              reasons.constituent_system("and")],
     ["ONE WORLD, ONE ERA"], [],
     "user 2026-10-21 (s145 review: sonar in a world of steam tramps): the planner and "
     "every writer keep one world"),
    ("the planner and the claim writer leave the world's classes open",
     lambda: _flat(BRANCH_SYSTEM, annotate.combined_system_prompt()),
     ["NO CLOSING WORDS", "drawn no wider than"], [],
     "user 2026-11-05 (gen-437: \"held by only two men\" coupled two claims)"),
    ("the gate-family judge asks independence only",
     lambda: _flat(qc.GATE_FAMILY_SYSTEM), ["by itself, make the cause more or less likely"],
     ["THE GATE ALONE AND THE OUTCOME", "moving"],
     "gates review 2026-10-16: the gate vs the outcome read alone was removed"),
    ("the production question names an outcome free to come first",
     lambda: _flat(qc.RESTATEMENT_SYSTEM), ["could as well have come BEFORE X"], [],
     "s437 n0 -> n19, Junction 9 n0 -> n18"),
    ("the isolation judge is told a request may end with a NOTE",
     lambda: [qc.ISOLATION_CHECK_SYSTEM], ["A request may end with a NOTE"], [],
     "G9 ruling P24 (R-B12)"),
    ("the entry audit's questions", lambda: [ENTRY_AUDIT_SYSTEM],
     ["2. BROKEN LINKS", "3. BORROWED FACTS", "4. OPPOSED ASSUMPTIONS"], ["ARGUMENTATIVE"],
     "2026-10-28: argumentative entries are no longer audited"),
    ("the plan check's isolation", lambda: [qc.PLAN_ISOLATION_SYSTEM],
     ["merely ALIKE", "COMMON EFFECTS ARE NO TIE"], ["THE SAME KIND"],
     "the plan check: likeness and common effects are no tie (G9 S1-06: a found "
     "dependence is a tie, a drawn link a link)"),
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
    ("a gate may switch off, weaken, strengthen or reverse its link",
     lambda: [qc.GATE_ALONE_SYSTEM],
     ["change ONLY how X acts on Y (switch the link off, weaken, strengthen or"],
     ["ONLY how strongly"], "G9 ruling P3 (R-B9)"),
    ("a link account rests on its two claims alone", lambda: [qc.MECHANISM_SYSTEM],
     ["is asked elsewhere"], ["no claim of the case states"], "G9 ruling P17 (R-B5)"),
    ("the mechanism judge owns 'as stated' and 'production'",
     lambda: _flat(qc.MECHANISM_SYSTEM), ["a weaker version of it", "it argues from X to Y"], [],
     "G9 ruling P21 (R-B8)"),
    ("the edge judge reads numbers and reliance only",
     lambda: [qc.FACTOR_CHECK_SYSTEM, qc.edge_case_system({})],
     [], ["addresses_cause", "PRODUCTION"], "G9 ruling P21 (R-B8)"),
    ("a gate shares its link's machinery, in isolation and the edge check",
     lambda: [qc.ISOLATION_CHECK_SYSTEM, qc.EDGE_RELIANCE_RULES],
     ["(marked in the list"], [], "G9 rulings P19 (R-B6), J-22"),
    ("the strand screen has the coupling judge's shapes, and its bar",
     lambda: [qc.STRAND_SCREEN_SYSTEM, qc.COUPLING_CHECK_SYSTEM],
     ["CONTRADICTION or mutual exclusion", "ENTAILMENT or subsumption",
      "ONE ACTOR IN BOTH", "TEMPORAL MECHANISM"], [], "G9 ruling P20 (R-B7)"),
    ("cause order compares the stronger side (D-31)", lambda: [qc.CAUSE_ORDER_SYSTEM],
     ["at its stronger side"], ["comparing that cause turning out TRUE"],
     "G9 ruling P22 (R-B10)"),
    ("a NOTE is a lead, not a verdict",
     lambda: [qc.ISOLATION_CHECK_SYSTEM, qc.STRAND_SCREEN_SYSTEM],
     ["a lead, not a verdict"], [], "G9 ruling P24 (R-B12)"),
    ("the gate-effect label for no change is not the writer's word",
     lambda: [qc.GATE_EFFECT_SYSTEM], ['"no different"'], ['"unchanged"'], "G9 J-03"),
    ("a report names its own claim's things only", lambda: [reasons.EVIDENCE_SYSTEM],
     ["It mentions no other claim's things", "SETTLED-CLAIM TEST"],
     ["a claim linked to it"], "G9 ruling P10 (R-15)"),
    ("the relation writer's worked split is strength-neutral",
     lambda: [reasons.combined_edge_block()],
     ["renewed its\n    fire policy at a fresh valuation", "a dramatic spur to arson"],
     ["Halvard", "triple", "brings no gain", "would name an insurance arrangement"],
     "G9 ruling P12 (R-11)"),
    ("a starting-credence text's stated length", lambda: [reasons.CREDENCE_SYSTEM],
     ["at most 30 words"], ["~30"], "G9 ruling P27 (R-10): stated and enforced"),
    ("the gate writer reads its link's text", lambda: [reasons.GATE_SYSTEM],
     ["the link's own text"], [], "G9 ruling P28 (R-16)"),
    ("an unchanged factor's clause",
     lambda: [reasons.EDGE_FACTORS_SYSTEM, reasons.combined_edge_block()],
     ["the link line calls", "with no band word"], ["move the OTHER way"], "G9 T-01"),
    ("every writer the necessity screen reads is told the rule",
     lambda: [reasons.EDGE_FACTORS_SYSTEM, reasons.combined_edge_block(),
              reasons.GATE_SYSTEM, reasons.EVIDENCE_SYSTEM],
     ["NEAR-CERTAINTY WORDS", '"leaves only"'], [], "G9 T-02, T-19 (D-35)"),
    ("an effect is a change in the world, never a record",
     lambda: [annotate.combined_system_prompt(), BRANCH_SYSTEM, qc.RESTATEMENT_SYSTEM],
     [], ["record, trace, measurement", "records,\ntraces, measurements",
          "a record, trace, measurement, later event"], "G9 ruling P1 (R-1)"),
    ("an effect claim names the change, not its record",
     lambda: [annotate.SYSTEM_RULES],
     ["never the record, report or\n    measurement that notes it"], [], "G9 ruling P1 (R-1)"),
    ("a gate shares its link's names", lambda: [annotate.SYSTEM_RULES],
     ["a GATE claim — with the cause and\n    outcome of the link it gates"], [],
     "G9 ruling P2 (R-2), D-44"),
    ("a gate strand may speak of its link's arrangements", lambda: [BRANCH_SYSTEM],
     ["(the\ngated link's own arrangements excepted)",
      "Nor may\nit make the link's SOURCE likelier"], [], "G9 ruling P2 (R-2)"),
    ("the writer's shared setting is the World line and the question in dispute",
     lambda: [annotate.SYSTEM_RULES], ["World line and the question in dispute name"], [],
     "G9 ruling P8 (R-12)"),
    ("the register's shared setting is the same, with no fixtures",
     lambda: [qc.ENTITY_REGISTER_SYSTEM], ["the WORLD or HYPOTHESIS line"],
     ["obvious fixtures"], "G9 ruling P8 (R-12)"),
    ("a dated effect follows its cause",
     lambda: [annotate.SYSTEM_RULES],
     ["places it after its cause"],
     ["timeless", "standing\n    records", "a lean, not a ban"],
     "G9 ruling P9 (R-13); the lean became FEW TIMES AND DATES (D-142)"),
    ("few times and dates",
     lambda: _flat(BRANCH_SYSTEM, annotate.combined_system_prompt(),
                   reasons.EDGE_FACTORS_SYSTEM, reasons.CREDENCE_SYSTEM,
                   reasons.EVIDENCE_SYSTEM, reasons.GATE_SYSTEM,
                   reasons.constituent_system("and"), reasons.constituent_system("or"),
                   R.EDIT_SYSTEM),
     ["FEW TIMES AND DATES", "never bring in a new one"], ["a preference, not a ban"],
     "user 2026-11-09: the planner and every writer stay away from times and dates (D-142)"),
    ("no example name in the claim writer's prompts",
     lambda: [annotate.combined_system_prompt(), *_definition_lines(),
              *(gating.phrasing(e) for e in gating.EFFECTS)],
     [], ["Harrowgate", "Vell", "Velani", "Velnor", "Merrow", "Hallam", "Holloway",
          "Aldermoor", "Ostwick", "Ashby", "Selden", "Kessel", "Holm", "Ceyla", "Orrin",
          "Bob ", "microscope"],
     "G9 leakage: the claim writer's example names were copied into a real case"),
    ("judges answer first, reason last",
     lambda: [qc.MECHANISM_SYSTEM, qc.LINK_CONSISTENCY_SYSTEM, qc.SCREENING_SYSTEM,
              qc.STRAND_SCREEN_SYSTEM, qc.RESTATEMENT_SYSTEM, qc.ISOLATION_CHECK_SYSTEM],
     [], ["Brief reasoning first", "structured output: reasoning (brief)"], "G9 J-09, J-24"),
    ("the plan's judges answer first, reason last",
     lambda: _flat(SHAPE_AUDIT_SYSTEM, ENTRY_AUDIT_SYSTEM, qc.PLAN_ISOLATION_SYSTEM),
     ["and reasoning (brief), last."], ["field: reasoning (brief)"], "G9 S1-24"),
    ("THE TEST is the plan check's question",
     lambda: _flat(BRANCH_SYSTEM),
     ["on any slot of another strand that does not lie downstream of it",
      "A slot is meant to move what it brings about"],
     ["On earlier plans"], "G9 S1-01 (D-24: parents held, descendants unknown)"),
    ("an OR part may share its whole's subject as a separate event",
     lambda: _flat(BRANCH_SYSTEM, SHAPE_AUDIT_SYSTEM),
     ["The parts of one OR definition may share their whole's subject"], [],
     "G9 ruling P5 (R-4)"),
    ("a definitional hypothesis's parts read its object",
     lambda: _flat(SHAPE_AUDIT_SYSTEM),
     ["The parts of the hypothesis's own definition"], [], "G9 ruling P6 (R-5), D-06"),
    ("a plan entry is written as an arrangement, not an absence",
     lambda: _flat(BRANCH_SYSTEM),
     ["a missing or default condition is stated as the arrangement that made it so"],
     ["stood unlocked through the night", "had no night watch"], "G9 ruling P7 (R-6)"),
    ("the entry audit judges no definition and no gate acting alone",
     lambda: _flat(ENTRY_AUDIT_SYSTEM),
     ["whether a definition fits is judged elsewhere",
      "other = the outcome of the link it gates"],
     ["what its parts together make", "acts on its link's outcome by itself"],
     "G9 ruling P25 (R-7: D-09, D-30); S1-26"),
    ("the planner is told of no tone", lambda: _flat(BRANCH_SYSTEM),
     ["come the hypothesis, the world and THE CASE'S SLOTS"], ["TONE", "the tone"],
     "D-167 (topic tone retired)"),
    ("a plan entry's stated length", lambda: _flat(BRANCH_SYSTEM),
     ["at most 30 words"], ["in one line", "to one line"],
     "G9 ruling P27 (R-10): stated and enforced (4-40)"),
    ("the plan check calls a found dependence a tie",
     lambda: [qc.PLAN_ISOLATION_SYSTEM], ["In a plan the ties are, above all"],
     ["In a plan the links are"], "G9 S1-06"),
    ("a report's effect sentence may give reasons resting on its observation",
     lambda: _flat(R.rubric("A")),
     ["rests only on the observation's own fact, how its source works and general "
      "knowledge", "a review edit writes it so, and the observation carries the strength"],
     ["Judge the report's strength from the observation alone",
      "the sentence carries the strength and adds no fact of its own"],
     "G9 ruling P11 (R-B1); review edits stay bare (D-63)"),
    ("a structure edit is tried before a claim rewrite (Q37)",
     lambda: _flat(R.rubric("AB"), R.review_system()),
     ["is tried before a claim rewrite", "4. **delete a claim** (`delete_node`)",
      "used when your action is refused or fails when carried out"],
     ["used only if your action is refused", "used only if the action is refused"],
     "G9 ruling P29 (R-B14), D-68"),
    ("the cross-round cap is 4 steps for links and reports (Q17)",
     lambda: _flat(R.rubric("AB")), ["and at most 4 from its step before the review"],
     ["at most 3 from its step"], "G9 REV-03, D-57"),
    ("no real run's case or ids in the rubric's examples",
     lambda: [R.rubric("AB")], [],
     ["Junction", "Port Eldin", "n11", "n17", "n7's", "praecipe", "pegged account"],
     "G9 REV-01: the real review read its own case's n17 in the rubric"),
    ("add_edge's stated legality is the coded one",
     lambda: _flat(R.rubric("AB")),
     ["into or out of the hypothesis only for a critical or major finding, and then with "
      "a claim of a main branch (never one inside a gate's side branch), a gate claim "
      "only to or from claims of its own side branch, never into a definition's whole or "
      "a claim with no causes of its own",
      "never one whose loss cuts claims off"],
     ["The legality index lists what each allows"], "G9 REV-17"),
    ("the merge and the stances call each say what they return",
     lambda: [R.prompts.MERGE_TASK], ["Return only `duplicates`"], [], "G9 REV-05"),
    ("a text writer is shown the text it is told to fix",
     lambda: ["\n".join(reasons.assembly.revision_lines("- x", ["  - b: “t”"]))],
     ["YOUR PREVIOUS TEXT\n  - b: “t”", "WHAT TO FIX\n- x"],
     ["a quality check flagged your previous entries", "a blind judge misread"],
     "G9 ruling P15 (R-B3), MSG-09"),
    ("the schema re-ask names the fields, not the validator's text",
     lambda: [_schema_retry()], ["missing, or had an invalid value for: up, down"],
     ["validation error", "Field required", "schema validator"], "G9 ruling P18 (R-B16)"),
    ("an unrevealed cause or part counts as likely as not, and the gap is no finding",
     lambda: _flat(R.rubric("A")),
     ["A cause or a part that has not been revealed is counted as likely as not, never "
      "at its own starting credence", "The judge is told this rule",
      "an OR of two parts starts likely and of three very likely",
      "This is the design and is never a finding in any form",
      "Starting credences that differ as A4 allows"],
     ["its causes counted at their own background chance"],
     "D-230: the design (implicit prior one half); the rubric had said the opposite"),
    ("a cross-branch entry takes any claim edit, a definition's included",
     lambda: _flat(R.rubric("AB")),
     ["An entry marked \"compares whole branches\" is edited only by a claim edit"], [],
     "G9 REV-08, D-68"),
]


def _schema_retry():
    """The API path's re-ask after a reply missing two required fields."""
    from orchestral.llm.base.structured import StructuredOutputError

    from nl_wrapper.salvage import schema_retry_line
    from nl_wrapper.schemas import FactorEstimate
    err = StructuredOutputError("1 validation error for FactorEstimate\nup\n  Field required",
                                raw={"reasoning": "strong"})
    return schema_retry_line(FactorEstimate, err)


def _definition_lines():
    """The claim writer's YOUR NODE lines for a definitional whole and its
    parts, under AND and under OR (their worked examples)."""
    out = []
    for op in ("and", "or"):
        g = {"nodes": [{"id": n} for n in ("w", "a", "b")], "edges": [],
             "conjunctions": [{"target": "w", "sources": ["a", "b"], "operator": op}]}
        geo = annotate.Geometry(g)
        for n in ("w", "a"):
            out += annotate.neighbourhood_lines(g, n, {}, geo)
    return out


def test_every_ruled_phrase_stays_in_its_prompt():
    broken = []
    for what, prompts, must, never, ruling in CONTRACTS:
        for text in prompts():
            broken += [f"{what}: {p!r} is gone ({ruling})" for p in must if p not in text]
            broken += [f"{what}: {p!r} is back ({ruling})" for p in never if p in text]
    assert not broken, "\n".join(broken)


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
        # the judge reads the claims in their case (D-227): the setting and
        # the question in dispute follow the instructions, run-stable, so
        # the instructions before them are one cached prefix
        assert "THE CASE'S SETTING and THE QUESTION IN DISPUTE follow" in g
        full = qc.in_case(g, "A vale with a water charter.", "The race breaks it")
        assert full.startswith(g) and full.endswith(
            "THE CASE'S SETTING: A vale with a water charter.\n"
            'THE QUESTION IN DISPUTE: "The race breaks it"')
        assert qc.in_case(g, None, "W", whole="W").endswith(
            '"W" (it is the whole you are checking)')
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
    # G9 P4 (R-3): the worked gate stays as it is until plan_gate_alone has
    # judged it 3x (stage1.examples.json, "judged_run")
    assert ('"The regatta\'s rules let a heat run one crew short rather than be '
            're-drawn."') in ex


def test_the_review_prompt_starts_at_part_a():
    # the heading itself, not a stray "# Part A" quoted in the draft note
    assert R.rubric("A").startswith("# Part A — Judging the case")
    assert "Draft 1" not in R.rubric("AB")


def test_every_judge_verdict_has_a_required_answer_and_reasons_last():
    """G9 J-09 / MSG-31: a cut-off or empty answer must fail validation
    (and be asked again), never read as a clean pass: every judge verdict
    has an answer field with no default, and `reasoning` comes last."""
    from nl_wrapper import schemas as S
    verdicts = [S.StrandScreen, S.FactorEstimate, S.GateFactorEstimate,
                S.EvidenceFactorEstimate, S.GateEffectVerdict, S.CredenceEstimate,
                S.RestatementVerdict, S.PartRewordingVerdict, S.IndependenceVerdict,
                S.CouplingVerdict, S.ObservationIndependence, S.ScreeningVerdict,
                S.MechanismVerdict, S.ConstituentLeakVerdict, S.DefinitionVerdict,
                S.CauseOrderVerdict, S.PremiseVerdict, S.IsolationVerdict, S.GateStrandVerdict,
                S.GateAloneJudgment,
                S.LinkConsistencyVerdict, S.EntityRegister, S.ShapeAudit, S.EntryAudit]
    for v in verdicts:
        fields = v.model_fields
        assert any(f.is_required() for f in fields.values()), v.__name__
        if "reasoning" in fields:
            assert list(fields)[-1] == "reasoning", v.__name__
        try:
            v.model_validate({"reasoning": "cut off here"})
        except Exception:  # noqa: BLE001 — pydantic's ValidationError
            continue
        raise AssertionError(f"{v.__name__} validates a reasoning-only answer")


def test_the_stated_necessity_words_are_the_screens():
    """G9 T-19: every near-certainty word the writers are told is one the
    necessity screen fails, and a bare "only" (which it passes) is not
    among them."""
    words = [w.strip(' "') for w in re.split(r'",\s*"', reasons.NECESSITY_WORDS)]
    assert "only" not in words
    for w in words:
        for one in w.replace("(ly)", "").split(" / "):
            phrase = one if one.startswith("no ") or " " not in w else "no " + one
            assert qc.necessity_phrases(f"x {phrase} to y"), (w, phrase)


def test_each_part_prompt_offers_only_its_own_condition_form():
    """G9 T-17: an AND part could not have happened without its part; an
    OR part on its own guarantees the whole — each prompt offers its own."""
    a, o = reasons.constituent_system("and"), reasons.constituent_system("or")
    assert "could not have happened unless" in a and "on its own guarantees …" not in a
    assert "on its own guarantees" in o and "could not have happened unless" not in o



def test_the_confirmation_is_not_shown_the_reviewers_severity():
    """G9 ruling P30 (R-B15): D-50 confirms because severity drifts between
    reads, so the judge that re-rates a finding never sees its rating; the
    merge reads each finding's summary, which it copies (REV-06)."""
    from nl_wrapper.review.hybrid import finding_lines
    from nl_wrapper.schemas import ReviewFinding
    f = ReviewFinding(id="F1", severity="critical", category="sign", items=["a->b"],
                      quote="q", why_it_misleads="w", summary="the plain summary")
    assert "critical" not in finding_lines([f], severity=False)
    assert "the plain summary" in finding_lines([f], summary=True)


def test_every_category_the_rubric_offers_has_a_kind():
    """G9 REV-09: every A6 item names its category; each category A9 lists
    is one the issues file knows (none falls through to `other`)."""
    from nl_wrapper import review_issues
    a9 = R.rubric("A").split("## A9.", 1)[1]
    cats = re.findall(r"`([a-z_]+)`", a9.split("- items;", 1)[0])
    assert len(cats) >= 23 and "other" in cats
    items = [{"type": "claim", "id": "x"}, {"type": "link", "id": "x->y",
                                            "source": "x", "target": "y"}]
    for c in cats:
        if c != "other":
            assert review_issues.kind_for(c, items) != "other", c
    a6 = R.rubric("A").split("## A6.", 1)[1].split("## A7.", 1)[0]
    for n in range(1, 22):
        item = re.split(rf"\n{n + 1}\. \*\*", re.split(rf"\n{n}\. \*\*", a6)[1])[0]
        assert re.search(r"categor(y|ies):?\s+`", item, re.I), n


def test_a_bare_sentence_is_told_every_word_it_is_refused_for():
    """G9 REV-32: the reasoning words a bare effect sentence is refused for
    are the ones it is told."""
    from nl_wrapper.review import writers as W
    for w in W.REASONING_WORDS:
        assert f"'{w}'" in W.BARE_STRENGTH and f"'{w}'" in W.BARE_CURRENT, w
        assert W.REASONING_RE.search(f"x {w} y"), w


def test_a_refused_minimal_edit_is_told_what_failed():
    """G9 MSG-19: the review's effect re-asks name the failing check — the
    word count or the missing subject — never "malformed; fix it"."""
    from nl_wrapper.review.writers import effect_retry
    assert "Your previous effect was 2 words: return 4-12 words" in effect_retry("too short",
                                                                                 "4-12")
    line = effect_retry("raises the claim's odds by a weak factor", "8-30")
    assert "has no subject" in line and "malformed" not in line
