# ruff: noqa: E501 — the kinds and checks tables
"""What each QC check is, in one place: the public kinds an outsider sees
(their group, description, whether stage 2 repairs them) and, per check,
its kind, how the QC viewer titles and describes it when that differs from
its kind, whether its findings concern a claim's report, and the pipeline's
order of checks. The issues file (`issues`), the QC viewer (`viewer`),
the document's per-item issues (`pipeline`) and stage 2's tables
(`stage2`) all read it; nothing here imports the pipeline."""
from dataclasses import dataclass

GROUPS = {
    "numbers": ("Text and numbers",
                "The text conveys a different strength or direction than the number "
                "behind it, so a judge reading the text reaches a different answer."),
    "independence": ("Independence",
                     "The model treats these claims as independent, but their text "
                     "couples them, so evidence counts twice or leaks between strands."),
    "soundness": ("Claim soundness",
                  "A claim or a link account that misleads on its own: it restates its "
                  "cause, rules on the question, or leans on something unstated."),
    "wording": ("Wording",
                "Rule-based wording faults: reserved strength words in the wrong band, "
                "near-certainty wording, a reused source, an empty text."),
}

#: {kind: (title, group, description, repaired)} — the pipeline's kinds; the
#: review adds its own here (docs/issues-format.md, "Decided for the review side")
KINDS = {
    "link_strength": ("Link strength", "numbers", "A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers.", True),
    "starting_credence": ("Starting credence", "numbers", "A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band.", True),
    "report_strength": ("Report strength", "numbers", "A judge reads a report and grades how far it moves its claim's odds; the grade must land within one band of the real factor.", True),
    "gate_strength": ("Gate text", "numbers", "A gate's text must convey the gated link's two factors while the gate holds, and the effect it claims (strengthened, weakened, removed …).", True),
    "cause_order": ("Cause order", "numbers", "Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently.", False),
    "cross_strand_coupling": ("Cross-strand coupling", "independence", "Two claims on different strands of the case must not share an unstated fact that makes each one evidence for the other.", True),
    "coupled_causes": ("Co-parent causes", "independence", "An outcome's causes, read side by side, must not depend on each other: if one cause's claim makes another's likelier, the two links count the same support twice.", True),
    "gate_coupling": ("Gate family", "independence", "A gated link's cause and its gates must be independent of each other before anything downstream is known.", True),
    "claims_inform_each_other": ("Claims inform each other", "independence", "Two claims the graph leaves unconnected must not inform each other once each one's causes are known; two that cannot both hold are repaired, the rest are measured.", False),
    "opposed_link_accounts": ("Link consistency", "independence", "The accounts of one outcome's incoming links, read together, must not assume opposite things about the same unstated fact.", True),
    "report_reaches_other_claims": ("Report reaches other claims", "independence", "A report must bear on its own claim only — not on another claim once its own is settled.", True),
    "definition_misfit": ("Definition", "independence", "A definition's parts must fit its rule read plainly: for AND, the whole is true only when every part is; for OR, whenever any part is. No two parts may be one fact.", True),
    "part_reveals_parts": ("Part texts", "independence", "No part's text may reveal anything about the definition's other parts.", True),
    "restatement": ("Restatement", "soundness", "A linked cause and outcome must be two different facts: the cause must not reword, deny or entail the outcome, and must be something that can bring it about.", True),
    "unstated_premise": ("Unstated premise", "soundness", "Read from its two claims, a cause should be able to act on its outcome without a fact neither claim states; otherwise no account of the link can be written without bringing that fact in.", True),
    "missing_mechanism": ("Link mechanism", "soundness", "A link's account must be about the two claims as stated, give a way the cause brings the outcome about, and keep both its halves inside the case's setting.", True),
    "verdict_claim": ("Verdict wording", "soundness", "A claim worded as a verdict or a causal denial instead of a fact.", True),
    "inference_in_claim": ("Inference in a claim", "soundness", "A claim that builds in an inference (“which marks …”, “a sign that”) instead of stating a fact.", True),
    "dangling_reference": ("Dangling reference", "soundness", "A claim or report that points at something (“for that quarter”, “those entries”) neither it nor its own claim states.", True),
    "duplicate_claim": ("Duplicate claims", "soundness", "Two claims with the same prose.", True),
    "report_restates_claim": ("Report restates its claim", "soundness", "A report must not merely restate, deny or say nothing about its claim, and must name an instrument of its own.", True),
    "missing_text": ("Missing text", "soundness", "A text the case needs was never written: generation failed.", True),
    "band_words": ("Band words", "wording", "A text that uses a word reserved for another strength band.", True),
    "necessity_words": ("Necessity words", "wording", "Near-certainty wording (“cannot”, “requires”, “only”) in a faint-to-moderate clause.", True),
    "inference_language": ("Inference language", "wording", "A link account that argues from cause to outcome (“implies”, “means that”) instead of describing how the cause brings it about.", True),
    "empty_starting_credence": ("Empty starting-credence text", "wording", "A starting-credence text that says nothing beyond its band, or quotes an outdated version of its claim.", True),
    "reused_source": ("Reused source", "wording", "One named source vouching for two claims, in starting-credence texts or reports.", True),
    "shared_invented_entity": ("Shared invented entity", "wording", "Unlinked claims on independent strands that share an invented entity or phrase.", True),
    # the whole-graph review's own kinds: what no pipeline check judges
    # (review_issues.CATEGORY_KIND maps the rest of its categories onto the
    # kinds above); a review finding in the file is one it did not fix
    "gate_alone": ("Gate acts alone", "independence", "A gate should only change how strongly its link's cause acts; read on its own, it must not make the outcome likelier or less likely.", True),
    "gate_strand": ("Gate strand acts on the link", "independence", "The claims of a gate's strand reach the gated link only through the gate: with the gate known to hold, none of them may bear on how the link's cause acts on its outcome by itself.", True),
    "insinuation": ("Insinuation", "independence", "A claim's wording hints at the answer to the question through a route the case's links do not contain.", True),
    "gate_mechanism": ("Gate mechanism", "soundness", "A gate's text must give a way its condition changes how the cause acts on the outcome.", False),
    "contradiction": ("Contradiction", "soundness", "The case's world contradicts itself: two of its texts cannot both be true.", False),
    "knows_truth": ("Knows the answer", "soundness", "A text is written from a vantage that knows which way the question was settled.", False),
    "underdescribed": ("Underdescribed", "soundness", "A claim or link says too little for a judge to estimate how much it should move anything.", False),
    "era": ("Out of period", "soundness", "A detail that does not belong to the case's time and place.", False),
    "claim_meaning": ("Claim meaning", "soundness", "A claim whose wording misleads about what it asserts.", False),
    "other": ("Other", "soundness", "A problem a careful judge would be misled by that fits no other kind.", False),
    "terms_of_art": ("Terms of art", "wording", "Unexplained technical terms a lay judge cannot weigh.", False),
    "prose": ("Prose", "wording", "Wording that obscures what a text says.", False),
}



@dataclass(frozen=True)
class Check:
    """One check of the QC report's `final` section. `kind`: its public
    kind (None: the observation check, split per finding by `kind_of`; or a
    warnings-only screen an outsider never gets). `title` / `description`:
    the QC viewer's, where they differ from the kind's. `viewer`: listed by
    the QC viewer. `evidence`: a finding on a claim concerns its report
    (the claim -> evidence edge)."""
    kind: str | None
    title: str | None = None
    description: str | None = None
    viewer: bool = True
    evidence: bool = False


#: every check, in the pipeline's order: the zero-call screens
#: (stage2.QC_DET), edges left without an account, the judged checks
#: (stage2.QC_CHECKS); then `unwritten`, which only the issues file lists
CHECKS = {
    'duplicate': Check('duplicate_claim'),
    'negation': Check('restatement', title='Negation', description='A linked cause and outcome where one is the other negated or restated.'),
    'dangling': Check('dangling_reference', description='A claim that refers to something it never introduces; every claim must stand on its own.'),
    'verdict': Check('verdict_claim'),
    'claim_inference': Check('inference_in_claim'),
    'prop_variety': Check('shared_invented_entity', title='Shared entity across strands'),
    'blurb_echo': Check('empty_starting_credence', description='A starting-credence text that says nothing beyond its band.'),
    'blurb_variety': Check('reused_source'),
    'stale_blurb_frames': Check('empty_starting_credence', title='Stale starting-credence text', description='A starting-credence text that quotes an outdated version of its claim.'),
    'inference_language': Check('inference_language'),
    'band_words': Check('band_words'),
    'necessity_words': Check('necessity_words'),
    'dangling_observation': Check('dangling_reference', title='Dangling report reference', description='A report that points at something (“for that quarter”, “those entries”) neither it nor its own claim states; a report is read beside its claim only.', evidence=True),
    'constituent_screen': Check('part_reveals_parts', title='Part-text leak', description="A part's text that points at the definition's other parts (“also”, “both”, “the other”)."),
    'entity_sources': Check('reused_source', title='Shared report source', description='One source behind the reports on two claims.'),
    'entity_names': Check(None, viewer=False),
    'prose_warnings': Check(None, viewer=False),
    'unreasoned_edges': Check('missing_text', title='Missing link account', description='A link left without its account: generation failed.'),
    'coparent_gate': Check('coupled_causes'),
    'cluster_gate': Check('cross_strand_coupling', description='Two claims on different strands of the case must not share an unstated fact (the carrier) that makes each one evidence for the other. A screen proposes pairs; further judgments confirm them.'),
    'restatement_gate': Check('restatement'),
    'gate_family_gate': Check('gate_coupling'),
    'definition_gate': Check('definition_misfit'),
    'cause_order_gate': Check('cause_order', description="Measured, never repaired. Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently."),
    'premise_gate': Check('unstated_premise', description="Read from its two claims, a cause should be able to act on its outcome without a fact neither claim states. Stage 2 repairs it by having one of the two claims state the fact; a cause that needs the fact on several outcomes is recorded for the whole-graph review."),
    'isolation_gate': Check('claims_inform_each_other', title='Isolation', description="Measured, never repaired. Two claims the graph leaves unconnected must not inform each other once each one's causes are known. Each link names the other claim, the carrier (the words that couple them) and which claim holds them."),
    'hyp_tie_gate': Check('insinuation', title='Hypothesis tie', description="With its own causes known either way, a claim must tell a reader nothing about the question in dispute: no motive, plan or payoff, and no detail that reads as the deed itself."),
    'gate_alone_gate': Check('gate_alone', description="A gate may only change how strongly its link's cause acts; apart from that it must not make the outcome likelier or less likely. Each flag quotes the gate's words carrying the tie."),
    'gate_strand_gate': Check('gate_strand'),
    'edge_gate': Check('link_strength'),
    'mechanism_gate': Check('missing_mechanism', description="A link's account must be about the two claims as stated (not a nearby version of either), give a way the cause brings the outcome about, and keep both its halves inside the case's setting."),
    'link_consistency_gate': Check('opposed_link_accounts'),
    'credence_gate': Check('starting_credence'),
    'evidence_gate': Check('report_strength', evidence=True),
    'observation_gate': Check(None, title='Observation', description='A report must bear on its own claim only (not on another claim once its own is settled), and must not merely restate, deny or say nothing about its claim.', evidence=True),
    'gate_text_gate': Check('gate_strength'),
    'constituent_gate': Check('part_reveals_parts'),
    'unwritten': Check('missing_text', viewer=False),
}

#: the judged checks that never repair: measured only (a confirmed finding is
#: an advisory flag marked "measure_only"), or advisory by design
MEASURE_ONLY_CHECKS = {"isolation"}
ADVISORY_ONLY_CHECKS = {"cause_order"}

#: the observation check's finding kinds that concern ANOTHER claim
OBSERVATION_OTHERS = {"bears_beyond", "presupposes_other", "shared_source"}

#: what an outsider never gets (counted in `not_shown`)
EXCLUDED = {"entity_names": "entity names", "prose_warnings": "prose warnings"}

#: the pipeline's order of checks (the QC viewer lists them so)
ORDER = [c for c in CHECKS if c != "unwritten"]
#: internal check -> public kind
CHECK_KIND = {c: x.kind for c, x in CHECKS.items() if x.kind}
#: checks whose node-level findings concern a claim's report (judged first)
EVIDENCE_CHECKS = tuple(sorted((c for c, x in CHECKS.items() if x.evidence),
                               key=lambda c: (not c.endswith("_gate"), ORDER.index(c))))
#: the judged checks that never repair, as report keys
NEVER_REPAIRED = {f"{g}_gate" for g in (*MEASURE_ONLY_CHECKS, *ADVISORY_ONLY_CHECKS)}


def kind_of(check, f=None):
    """The public kind of one internal finding."""
    if check == "observation_gate":
        return ("report_reaches_other_claims" if (f or {}).get("kind") in OBSERVATION_OTHERS
                else "report_restates_claim")
    return CHECK_KIND.get(check)


def viewer_kinds():
    """{check: (title, description)} as the QC viewer shows them."""
    out = {}
    for c, x in CHECKS.items():
        if x.viewer:
            kt, _g, kd, _r = KINDS[x.kind] if x.kind else (None, None, None, None)
            out[c] = (x.title or kt, x.description or kd)
    return out
#: the zero-call screens' report keys, in the pipeline's order
#: (stage2.QC_DET)
SCREEN_CHECKS = tuple(c for c in ORDER if not c.endswith("_gate") and c != "unreasoned_edges")
#: the judged checks' report keys, in the pipeline's order (stage2.QC_CHECKS)
JUDGED_CHECKS = tuple(c for c in ORDER if c.endswith("_gate"))


#: the one wording of a finding that is a bare id ("s->t"), not a record:
#: the document's notes, the issues file and the QC viewer share it (§H3)
BARE_NOTES = {"unreasoned_edges": "no link account was written"}


def bare_note(check):
    """What a bare-id finding of `check` says, lower case, no full stop."""
    return BARE_NOTES.get(check, "flagged")


# ── the document items a finding concerns ──────────────────────────────────

def _gate_text_edge(f):
    return [("edge", (f.get("gate"), f.get("target")))]


def _word_targets(f):
    """A band-word or necessity-word finding: on a gate text, its edge; on a
    report, the report; anything else as any finding."""
    if f.get("item") == "gate_text":
        return _gate_text_edge(f)
    if f.get("item") == "evidence":
        return [("evidence", f.get("node"))]
    return None


def _definition_targets(f):
    return ([("edge", (m.get("part"), f.get("whole")))
             if m.get("part") != "*" else ("node", f.get("whole"))
             for m in f.get("misfits") or []]
            + [("node", n) for o in f.get("overlaps") or []
               for n in o.get("parts") or []])


#: {check: targets(finding)}, the checks whose findings name their items in
#: their own fields; None from a function falls back on `_any_targets`
_TARGETS = {
    "gate_text_gate": _gate_text_edge,
    "band_words": _word_targets,
    "necessity_words": _word_targets,
    "entity_sources": lambda f: [("evidence", n) for n in f.get("nodes") or []],
    "constituent_gate": lambda f: [("edge", (p.get("part"), f.get("whole")))
                                   for p in (f.get("parts") or [])],
    "definition_gate": _definition_targets,
    "duplicate": lambda f: [("node", f.get("node"))],
    "gate_alone_gate": lambda f: [("node", f.get("gate")), ("node", f.get("target"))],
    "gate_strand_gate": lambda f: [("node", x.get("carrier_in")) for x in f.get("links") or []]
    + [("edge", (f.get("source"), f.get("target")))],
    "isolation_gate": lambda f: [("node", f.get("node"))] + [
        ("node", x.get("other")) for x in f.get("links") or []],
    "link_consistency_gate": lambda f: [("edge", (s, f.get("target")))
                                        for c in f.get("conflicts") or []
                                        for s in c.get("pair") or []],
    "blurb_echo": lambda f: [("node", f.get("node"))],
    "constituent_screen": lambda f: [("edge", (f.get("part"), f.get("whole")))],
}


def _any_targets(check, f):
    """A finding that names its item the common way: a report's claim (an
    evidence check), an edge, a claim, or a list of ids."""
    if check in EVIDENCE_CHECKS and f.get("node"):
        return [("evidence", f["node"])]
    if f.get("source") and f.get("target"):
        return [("edge", (f["source"], f["target"]))]
    if f.get("node"):
        return [("node", f["node"])]
    out = []
    for x in [*(f.get("nodes") or []), *(f.get("offending") or [])]:
        x = str(x)
        out.append(("evidence", x[:-len("/evidence")]) if x.endswith("/evidence")
                   else ("node", x))
    return out


def targets(check, f):
    """The document items one final-text finding of `check` concerns:
    ("node", id), ("edge", (source, target)) or ("evidence", claim id)."""
    if isinstance(f, str):                       # a bare id or "s->t"
        return [("edge", tuple(f.split("->", 1)))] if "->" in f else [("node", f)]
    own = _TARGETS.get(check)
    got = own(f) if own else None
    return got if got is not None else _any_targets(check, f)
