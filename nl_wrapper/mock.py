"""The offline oracle mock (the `mock` backend; tests): an LLM stand-in that
derives correct outputs from the graph, so the whole decoration
orchestration (topic, annotation, reasons, blurbs, checks, the review) runs
offline end to end.

`oracle_mock(graph)` returns the stub the client calls with
(kind, schema, system, user). Every call kind has one entry in `_KINDS`:
a handler that reads what it needs from the prompt. Writers' clauses carry
their gold number as an explicit marker that the check handlers read back,
so the check plumbing round-trips offline.
"""
import re

from . import calibration as C
from . import causal_graph
from .schemas import (
    BlurbList,
    BranchHint,
    BranchPlan,
    CauseOrderVerdict,
    ClaimEditCheck,
    ColdRepeat,
    ColdReviewResult,
    ColdUnion,
    ConfirmVerdict,
    ConstituentLeak,
    ConstituentLeakVerdict,
    ConstituentText,
    ConstituentTextList,
    CouplingVerdict,
    CredenceEstimate,
    DefinitionVerdict,
    EdgeFactorList,
    EdgeFactors,
    EditedClauses,
    EntityRegister,
    EvidenceFactorEstimate,
    EvidenceList,
    FactorEstimate,
    FindingStance,
    GateAloneJudgment,
    GateEffectVerdict,
    GateHint,
    GateStrandVerdict,
    GateText,
    GateTextList,
    IndependenceVerdict,
    IsolationVerdict,
    LinkConsistencyVerdict,
    MechanismVerdict,
    MergeResult,
    NodeAnnotationWithFactors,
    NodeBlurb,
    NodeEvidence,
    NodeProp,
    ObservationIndependence,
    PassageEdit,
    PassageEdits,
    PermissionVerdict,
    PremiseVerdict,
    RestatementVerdict,
    ReviewAction,
    ReviewFinding,
    ReviewResult,
    ScreeningVerdict,
    SeverityGrade,
    SlotEntry,
    StanceList,
    StrandScreen,
)
from .stage1 import slots as slot_sketch


def mock_blurb(nid, prior):
    """The oracle's blurb text for one node. The node id is interleaved so
    that every 4-word window contains it — no two nodes ever share a window,
    keeping the deterministic blurb-variety net quiet on mock runs (a fixed
    template would collide on every pair). Tests that craft their own blurbs
    should build on this for the same reason."""
    p = f"{prior * 100:.0f}"
    return f"{nid} ledger sets {nid} this at {nid} near {p}% {nid}"


#: the oracle mock's debate: a bank-shaped topic whose hypothesis follows the
#: mock's "claim <id> holds" pattern. Offline runs and tests pass it as
#: `seed_topic`. # D-01
MOCK_TOPIC = {"id": "mock", "hypothesis": "claim hypothesis holds",
              "hypothesis_neg": "claim hypothesis holds",
              "world": "(mock world)"}


class _Oracle:
    """The graph's gold numbers, as the handlers read them."""

    def __init__(self, graph, plan_gates):
        if causal_graph.detect_schema(graph) == causal_graph.SCHEMA_CAUSAL_GRAPH:
            graph = causal_graph.skeleton(causal_graph.load(graph))
        else:
            graph = causal_graph.coerce_skeleton(graph)
        self.graph, self.plan_gates = graph, plan_gates
        self.nmap = {n["id"]: n for n in graph["nodes"]}
        # the two factors per edge, the gated pairs, the evidence rows — the
        # mock's clauses carry them as markers
        self.efac = {(e["source"], e["target"]): (e.get("up"), e.get("down"))
                     for e in graph["edges"]}
        self.egate = {(g["node"], g["source"], g["target"]): (g["up"], g["down"])
                      for g in graph.get("gates") or []}
        self.eev = graph.get("evidence") or {}
        self.conj_op = {c["target"]: c.get("operator")
                        for c in graph.get("conjunctions") or []}

    @staticmethod
    def prop(nid):
        return f"claim {nid} holds"

    def factor_reasons(self, pairs):
        return [EdgeFactors(source=s, target=t,
                            if_true=mock_factor_clause(self.efac[(s, t)][0], True),
                            if_false=mock_factor_clause(self.efac[(s, t)][1], False))
                for s, t in pairs]

    def __call__(self, kind, schema, system, user):
        handler = _KINDS.get(kind)
        if handler is None:
            raise ValueError(kind)
        return handler(self, schema, user)


# ── the writers ────────────────────────────────────────────────────────────

def _edge_reasons(o, schema, user):
    pairs = list(zip(re.findall(r"source (\S+)", user),
                     re.findall(r"target (\S+)", user), strict=False))   # a prompt names
    #                                                     more targets than sources
    return EdgeFactorList(reasons=o.factor_reasons(pairs))


def _evidence(o, schema, user):
    # the claims to write come first; the case's other claims and the
    # reports already on file follow in their own sections
    ids = re.findall(r"^\s+- (\S+): \"", user.split("\n\n")[0], flags=re.M)

    def one(i):
        e = o.eev[i]
        if e.get("factor") is not None:
            return NodeEvidence(
                node_id=i, source=f"the {i} archive",
                observation=f"{i} archive logs {i} report {i} filed",
                effect=f"the odds of the claim move by a factor "
                       f"{e['factor']:.3f} given this report")
        return NodeEvidence(
            node_id=i, source=f"the {i} archive",
            observation=f"{i} archive logs {i} report {i} filed",
            effect=f"such a report is near {e['p_if'] * 100:.0f}% "
                   f"likely to appear if the claim holds")
    return EvidenceList(evidence=[one(i) for i in ids if i in o.eev])


def _gate_texts(o, schema, user):
    keys = re.findall(r"- gate (\S+): .*?\n\s+modulates the link from "
                      r"cause (\S+) .*? to outcome (\S+) ", user, flags=re.S)
    return GateTextList(gates=[GateText(
        gate=g, source=s, target=t,
        if_true=mock_factor_clause(o.egate[(g, s, t)][0], True),
        if_false=mock_factor_clause(o.egate[(g, s, t)][1], False))
        for g, s, t in keys if (g, s, t) in o.egate])


def _constituent_texts(o, schema, user):
    # one call per whole; an atomic text per part (its own part and the
    # whole only), worded per the whole's operator
    t = re.search(r"The whole (\S+): ", user).group(1)
    parts = re.findall(r"^\s+- part (\S+): \"", user, flags=re.M)
    return ConstituentTextList(constituents=[ConstituentText(
        source=s, target=t,
        text=(f"part {s} holding is enough for the whole {t} here"
              if o.conj_op.get(t) == "or" else
              f"the whole {t} cannot hold unless part {s} holds here"))
        for s in parts])


def _prior_blurbs(o, schema, user):
    ids = re.findall(r"- (\S+) \(starting credence ", user)
    return BlurbList(blurbs=[NodeBlurb(
        node_id=i, blurb=mock_blurb(i, o.nmap[i].get("credence", 0.5)))
        for i in ids])


def _annotate_repair(o, schema, user):
    # a QC repair rewrites ONE node against the case ledger; the oracle
    # hands back the node's canonical text (tests that need a genuinely
    # different rewrite stub this kind themselves)
    nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
    # a repair asked for by the whole-graph review gets a visibly different
    # text (the review refuses a rewrite that changed nothing)
    text = (f"claim {nid} holds, as revised" if "a review of the whole case" in user
            else o.prop(nid))
    return NodeAnnotationWithFactors(
        propositions=[NodeProp(node_id=nid, proposition=text)], reasons=[])


def _annotate_edit(o, schema, user):
    # a passage edit: the oracle marks the claim's last word revised (tests
    # that need a particular edit stub this kind themselves)
    cur = re.search(r'currently reads:\n  "(.*)"', user).group(1)
    last = cur.split()[-1]
    return PassageEdits(edits=[PassageEdit(old=last, new=f"{last}, as revised")])


def _annotate_edges(o, schema, user):
    # combined node+edge call: one proposition plus a reason pair per edge
    # under YOUR EDGES (same gold-marker clauses as the edge_reasons stub,
    # so the check plumbing round-trips). Only the YOUR EDGES block is
    # parsed — the case ledger lists already-written edges in the same
    # "edge eN [s -> t]" shape.
    nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
    # split on the block HEADER, not the phrase: the YOUR NODE lines say
    # "see YOUR EDGES" too, and a gated edge listed after that phrase would
    # otherwise be parsed as a pair
    header = "YOUR EDGES — write the RELATION"
    tail = user.split(header, 1)[1] if header in user else ""
    pairs = [(s2, t2) for s2, t2 in
             re.findall(r"edge \S+ \[(\S+) -> (\S+)\]", tail)
             if (s2, t2) in o.efac]
    return NodeAnnotationWithFactors(
        propositions=[NodeProp(node_id=nid, proposition=o.prop(nid))],
        reasons=o.factor_reasons(pairs))


# ── stage 1 ────────────────────────────────────────────────────────────────

def _branches(o, schema, user):
    sk = slot_sketch.sketch(o.graph)
    # the schema asked for: BranchPlan, or BranchReplan for a replan
    return (schema or BranchPlan)(
        branch_hints=[
            BranchHint(branch_id=s["label"],
                       slots=[SlotEntry(node_id=n, entry=f"sub {n} as planned",
                                        if_false=f"not sub {n}")
                              for n in s["slots"]])
            for s in sk["strands"]],
        gate_strands=[
            GateHint(edge=g["edge"],
                     slots=[SlotEntry(node_id=n, entry=f"sub {n} as planned",
                                      if_false=f"not sub {n}")
                            for n in g["slots"]])
            for g in sk["gates"]] if o.plan_gates else [])


# ── the checks ─────────────────────────────────────────────────────────────

def _qc_constituent(o, schema, user):
    # the oracle judge flags exactly what the deterministic screen would: a
    # part text with a cross-part leak phrase
    from . import qc as _qc
    found = re.findall(r'^\s+- part (\S+): claim .*\n\s+text: "(.*)"$',
                       user, flags=re.M)
    return ConstituentLeakVerdict(leaks=[
        ConstituentLeak(part=s, words=", ".join(ph), note="leak")
        for s, text in found
        if (ph := _qc.constituent_leak_phrases(text))])


def _qc_factors(o, schema, user):
    nums = re.findall(r"factor ([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
                      user.split("Account on file:", 1)[-1])
    up, down = (float(nums[0]), float(nums[1])) if len(nums) >= 2 else (1.0, 1.0)
    # FactorEstimate (the edge check) or GateFactorEstimate (a gate text)
    return (schema or FactorEstimate)(up=up, down=down)


def _qc_evidence(o, schema, user):
    fac = re.search(r"factor ([0-9.]+) given", user)
    return EvidenceFactorEstimate(factor=float(fac.group(1)) if fac else 1.0)


def _qc_credence(o, schema, user):
    p = re.search(r"near ([0-9.]+)%", user)
    return CredenceEstimate(probability=float(p.group(1)) / 100 if p else 0.5)


def _qc_gate_effect(o, schema, user):
    # the oracle names the change the gate's own effect makes, so a correct
    # gate text passes: the gate and the cause are read off their claims
    # ("claim <id> holds"; the hypothesis reads otherwise, so the outcome
    # is not), the cause telling apart two links one gate gates
    from .qc.factors import CHANGE_OF

    def said(label):
        m = re.search(rf'{label}: "claim (\S+?),? holds', user)
        return m.group(1) if m else None
    gid, sid = said("Gate"), said(r"X \(the cause\)")
    mine = [g for g in o.graph.get("gates") or [] if g["node"] == gid]
    g = next((g for g in mine if g["source"] == sid), mine[0] if mine else {})
    return GateEffectVerdict(change=CHANGE_OF.get(g.get("effect") or "removed"),
                             mechanism_fits=True)


def _gates_only(o, schema, user):
    return GateAloneJudgment(acts_alone=False, words="", reason="mock: gates only")


# ── the review ─────────────────────────────────────────────────────────────

def _review(o, schema, user):
    if schema is ColdReviewResult:
        return ColdReviewResult(verdict="ready", case_map_notes="mock", findings=[])
    return _mock_review_plan(user)


def _cold_union(o, schema, user):
    """A second-list finding worded as a first-list one repeats it."""
    first, second = user.split("THE SECOND LIST:")
    said = lambda block: [line[2:].split(" ", 1) for line in block.splitlines()  # noqa: E731
                          if line.startswith("- ")]
    seen = {rest: fid for fid, rest in said(first)}
    return ColdUnion(repeats=[ColdRepeat(second_id=fid, same_as=seen[rest])
                              for fid, rest in said(second) if rest in seen])


def _review_stances(o, schema, user):
    refs = re.findall(r"^(P\d+) ", user.split("NO STANCE YET", 1)[-1], flags=re.M)
    return StanceList(findings_list=[FindingStance(ref=r, stance="endorse", severity="major",
                                                   reason="mock") for r in refs])


#: the rubric's critical categories (A6.1-6): the mock confirmation rates
#: a finding by its category, since it is not shown the reviewer's severity
#: (G9 ruling P30)
_CRITICAL_CATEGORIES = ("sign", "report_direction", "contradiction", "object_clash",
                        "definition", "missing_text", "report_restates")


def _review_confirm(o, schema, user):
    # the edit gate's questions (`review.prompts.GATE_NOTE`, `GATE_FEARED_NOTE`,
    # `GATE_REPORT_NOTE`, which D-213's question shares): the edit worked,
    # and made no new problem
    if "An edit has just been made to fix" in user or "An edit has just reworded" in user:
        return ConfirmVerdict(real=False, reason="mock: the edit fixed it")
    cat = re.search(r"^- \S+ \((\w+)\) ", user, flags=re.M)
    sev = "critical" if cat and cat.group(1) in _CRITICAL_CATEGORIES else "major"
    return ConfirmVerdict(real=True, severity=sev, reason="mock: confirmed")


def _fixed(make):
    """A handler whose answer does not depend on the prompt."""
    return lambda o, schema, user: make()


#: every call kind the oracle answers (`client.CALL_KINDS` registers them)
_KINDS = {
    "edge_reasons": _edge_reasons,
    "evidence": _evidence,
    "gate_texts": _gate_texts,
    "constituent_texts": _constituent_texts,
    # every judge verdict has a required answer field (J-09): the fixed
    # answers give it
    "qc_definition": _fixed(lambda: DefinitionVerdict(converse_holds=True)),
    "qc_cause_order": _fixed(lambda: CauseOrderVerdict(pairs=[])),
    "qc_premise": _fixed(lambda: PremiseVerdict(links=[])),
    "qc_isolation": _fixed(lambda: IsolationVerdict(links=[])),
    "qc_hyp_tie": _fixed(lambda: IsolationVerdict(links=[])),
    "qc_screening": _fixed(lambda: ScreeningVerdict(beyond=[])),
    "qc_mechanism": _fixed(lambda: MechanismVerdict(nearby=False)),
    "qc_link_consistency": _fixed(lambda: LinkConsistencyVerdict(conflicts=[])),
    "qc_constituent": _qc_constituent,
    "qc_factors": _qc_factors,
    "qc_evidence": _qc_evidence,
    "qc_credence": _qc_credence,
    "prior_blurbs": _prior_blurbs,
    # RestatementVerdict, or PartRewordingVerdict for a part-whole pair
    "qc_restatement": lambda o, schema, user: (schema or RestatementVerdict)(
        restatement=False),
    "qc_gate_effect": _qc_gate_effect,
    "entity_register": _fixed(lambda: EntityRegister(entities=[])),
    "qc_coparents": _fixed(lambda: IndependenceVerdict(independent=True)),
    "qc_gate_family": _fixed(lambda: IndependenceVerdict(independent=True)),
    "qc_coupling": _fixed(lambda: CouplingVerdict(coupled=False)),
    "qc_cluster": _fixed(lambda: StrandScreen(coupled=[])),
    "qc_observation": _fixed(lambda: ObservationIndependence(restates_claim=False)),
    "branches": _branches,
    "branches_replan": _branches,
    # the shape or the entry audit: its required answers, empty
    "subtopic_audit": lambda o, schema, user: schema(**{
        k: [] for k, f in schema.model_fields.items() if f.is_required()}),
    "plan_isolation": _fixed(lambda: IsolationVerdict(links=[])),
    "plan_gate_alone": _gates_only,
    "qc_gate_alone": _gates_only,
    "qc_gate_strand": _fixed(lambda: GateStrandVerdict(claims=[])),
    "annotate_repair": _annotate_repair,
    "annotate_edit": _annotate_edit,
    "annotate_edges": _annotate_edges,
    "review": _review,
    "review_cold": _review,
    "review_cold_last": _review,
    "review_cold_union": _cold_union,
    "review_permission": _fixed(lambda: PermissionVerdict(
        defect_real=True, edit_fixes_it=True, creates_problem=False,
        sign_mismatch_clear=True, reason="mock: permitted")),
    "review_stances": _review_stances,
    "review_edit": lambda o, schema, user: _mock_review_edit(user),
    "review_merge": _fixed(MergeResult),
    "review_confirm": _review_confirm,
    "review_grade": _fixed(lambda: SeverityGrade(severity="minor", reason="mock: graded")),
    "review_gate_alone": _gates_only,
    "review_claim_edit": _fixed(lambda: ClaimEditCheck(kind="substitutive",
                                                       reason="mock: no new content")),
}


def oracle_mock(graph, plan_gates=True):
    """An oracle that derives correct outputs from the graph, so the whole
    decoration orchestration (topic, annotation, reasons, blurbs, checks)
    runs offline end to end. `plan_gates=False` leaves the gate strands out
    of the stage-1 plan (a topic from before gates were planned)."""
    return _Oracle(graph, plan_gates)


def _mock_review_plan(user):
    """The oracle's editing review: a fixed plan read off the legality index
    that exercises every executable action (flips, shifts, a swap, an edge
    rewrite, a claim rewrite, a gate proposal with its fallback, a record)."""
    idx = user.split("LEGALITY INDEX:", 1)[-1]
    links = re.findall(r"^  (\S+)->(\S+): (promotes|inhibits), (\w+); (.*)$", idx, flags=re.M)
    reports = re.findall(r"^  report of (\S+): [^,]+, (\w+)$", idx, flags=re.M)
    claims = re.findall(r"^  (\S+): branch [^;]*; claim; ", idx, flags=re.M)
    gates = re.findall(r"^  (\S+) on (\S+)->(\S+); side branch ", idx, flags=re.M)
    refs = re.findall(r"^(P\d+) ", user.split("AUTOMATED FINDINGS", 1)[-1], flags=re.M)
    names = [b[2] for b in C.FACTOR_BINS]

    def near(band):
        i = names.index(band)
        return names[i + 1] if i + 1 < len(names) else names[i - 1]
    used, out = set(), []

    def add(sev, cat, items, action, fallback=None):
        out.append(ReviewFinding(id=f"F{len(out) + 1}", severity=sev, category=cat,
                                 items=items, quote="(mock)", why_it_misleads="(mock)",
                                 action=action, fallback=fallback or ReviewAction()))
    free = [lk for lk in links]
    for s, t, _d, band, rest in free:
        if (s, t) in used:
            continue
        used.add((s, t))
        add("critical", "sign", [f"{s}->{t}"], ReviewAction(type="flip_sign", items=[s, t]))
        break
    for s, t, _d, band, rest in free:
        if (s, t) in used:
            continue
        used.add((s, t))
        add("major", "relative_strength", [f"{s}->{t}"],
            ReviewAction(type="shift_weight", items=[s, t], to_band=near(band)))
        break
    for s, t, _d, band, rest in free:
        m = re.search(r"swap_weights with (\S+?)[;,]", rest + ";")
        if (s, t) in used or not m or (m.group(1), t) in used:
            continue
        used |= {(s, t), (m.group(1), t)}
        add("major", "relative_strength", [f"{s}->{t}", f"{m.group(1)}->{t}"],
            ReviewAction(type="swap_weights", items=[t, s, m.group(1)]))
        break
    for s, t, _d, band, rest in free:
        if (s, t) in used:
            continue
        used.add((s, t))
        add("major", "non_parent_mechanism", [f"{s}->{t}"],
            ReviewAction(type="regen_relation", items=[s, t]))
        break
    if reports:
        add("major", "relative_strength", [reports[0][0]],
            ReviewAction(type="shift_report", items=[reports[0][0]],
                         to_band=near(reports[0][1])))
    if len(reports) > 1:
        add("critical", "report_direction", [reports[1][0]],
            ReviewAction(type="flip_report", items=[reports[1][0]]))
    busy = {x for k in used for x in k} | {r[0] for r in reports[:2]}
    for c in claims:
        if c not in busy:
            add("major", "claim_meaning", [c], ReviewAction(type="rewrite_claim", items=[c]))
            break
    if gates:
        g, _s, t = gates[0]
        add("major", "gate_alone", [g], ReviewAction(type="delete_gate", items=[g]),
            ReviewAction(type="regen_gate_text", items=[g, t]))
    add("minor", "prose", [], ReviewAction(type="record"))
    return ReviewResult(verdict="not_ready", case_map_notes="mock",
                        findings_list=[FindingStance(ref=r, stance="endorse",
                                                     severity="major", reason="mock")
                                       for r in refs],
                        findings=out)


def _mock_review_edit(user):
    """The oracle's minimal edit: a flipped link's clauses trade places (at
    q = 0.5 the new up factor is the old down factor and vice versa), a
    flipped report's factor marker is inverted; anything else is kept."""
    m1 = re.search(r"^  if_true(?: \([^)]*\))?: (.*)$", user, flags=re.M)
    m2 = re.search(r"^  if_false(?: \([^)]*\))?: (.*)$", user, flags=re.M)
    if m1 and m2:
        a, b = m1.group(1), m2.group(1)
        if "reversed" in user:
            return EditedClauses(if_true=b.replace("absent", "holding"),
                                 if_false=a.replace("holding", "absent"))
        return EditedClauses(if_true=a, if_false=b)
    m = re.search(r'^  effect \("Given this, …"\): (.*)$', user, flags=re.M)
    eff = m.group(1) if m else "the record moves the claim's odds"
    if "OTHER WAY" in user:
        f = re.search(r"factor ([0-9.eE+-]+)", eff)
        if f:
            eff = eff.replace(f.group(0), f"factor {1.0 / float(f.group(1))!r}")
    obs = re.search(r'^  observation: "(.*)"$', user, flags=re.M)
    return EditedClauses(effect=eff, observation=obs.group(1) if obs else "")


def mock_factor_clause(factor, when_true):
    """The oracle's factors-semantics clause: carries one gold factor as an
    explicit marker (read back by the qc_factors stub in clause order)."""
    state = "holding" if when_true else "absent"
    return (f"with the cause {state}, the outcome's odds move by factor "
            f"{float(factor)!r} overall")
