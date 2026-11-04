#!/usr/bin/env python3
"""
Orchestrator for a decoration run (see README), in three stages:

  stage 1  graph -> topic and plan (topic_select)
  stage 2  the main pipeline: annotation (one claim per call), the claim
           phase, generation, the text phase (decoration)
  stage 3  the whole-graph review, with --review (review)
        -> the decorated document (proposition + texts on every item).

Run against a real model (needs the provider key, e.g. via --env-file):
    python -m nl_wrapper examples/example-graph.json -o out/ --world "a courtroom drama"

Or fully offline, to exercise the plumbing (schemas, structure, calibration,
gates, checkpointing) with a built-in oracle mock:
    python -m nl_wrapper examples/example-graph.json --mock -o out/
"""
import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

from . import annotate, causal_graph, describe, pf_core, reasons, structure, topic_select
from . import calibration as C
from .client import DEFAULT_MODELS, TASK_KINDS, LLMClient, ModelRouter
from .decoration import (
    QC_DET,
    QC_GATES,
    build_glossary,
    decorate,
    structure_qc_report,
)
from .util import trunc as _trunc

# CLI defaults derive from the model distribution (see
# client.DEFAULT_MODELS): its "default" entry is the client's
# provider/model.
_DEF_PROVIDER, _, _DEF_MODEL = DEFAULT_MODELS["default"].partition("/")

#: the default repair-round caps: (stage-1 plan, claims, texts) — the plan
#: is checked slot by slot and rewritten as a whole (topic_select); the
#: phases plan their edits (edit_plan), deferring what waits on a changing
#: text, so their rounds are smaller and there are more of them
QC_ROUNDS_DEFAULT = (3, 3, 3)

#: which outcome a report is written for (causal_graph.EVIDENCE_OBSERVED)
EVIDENCE_OBSERVED = causal_graph.EVIDENCE_OBSERVED


def qc_round_limits(qc_rounds=QC_ROUNDS_DEFAULT):
    """(planning, claims, texts) — the repair-round caps of stage 1's plan
    check (its replans), the claim checks and the text checks — from a 3-sequence, an
    "R1,R2,R3" string, or a single N (N for all three). 0 judges and
    reports without repairing."""
    if isinstance(qc_rounds, str):
        parts = [p.strip() for p in qc_rounds.split(",") if p.strip()]
        vals = [int(p) for p in parts]
    elif isinstance(qc_rounds, int):
        vals = [qc_rounds]
    else:
        vals = [int(v) for v in qc_rounds]
    if len(vals) == 1:
        vals *= 3
    if len(vals) != 3 or any(v < 0 for v in vals):
        raise ValueError(f"qc rounds must be N or R1,R2,R3 with every value "
                         f">= 0, got {qc_rounds!r}")
    return tuple(vals)


#: the main output's file name; runs before 2026-10-13 wrote it as
#: "decorated.causal-graph.json" (`LEGACY_DOCUMENT_FILE`), which readers of an
#: output folder still accept
DOCUMENT_FILE = "decorated-causal-graph.json"
LEGACY_DOCUMENT_FILE = "decorated.causal-graph.json"


class _Reporter:
    """Emits a flushed diagnostic block after each stage: per-stage and
    cumulative wall-clock, running call count / tokens / cost, and
    stage-specific detail. `sink` is the log callable (a flushing print for
    real runs, a no-op for tests)."""

    def __init__(self, client, sink):
        self.client = client
        self.sink = sink
        self.t0 = time.monotonic()
        self.tprev = self.t0

    def stage(self, title, lines=()):
        now = time.monotonic()
        dt, elapsed = now - self.tprev, now - self.t0
        self.tprev = now
        head = f"━━━ {title}  [+{dt:.1f}s | elapsed {elapsed:.0f}s"
        try:
            u = self.client.usage_total()
            head += (f" | {u['calls']} calls, "
                     f"{u['in']:,}+{u['out']:,} tok, ${u['cost']:.3f}")
        except Exception:
            pass
        head += "]"
        self.sink(head)
        for ln in lines:
            self.sink("    " + ln)


# ── decoration checkpointing (crash / rate-limit survival) ─────────────────
# A large run's expensive artifacts are the GENERATED texts: annotation,
# reason pairs, blurbs. The checkpoint persists exactly those (plus the
# topic and hypothesis framing) after every stage that changes them, atomically;
# --resume rebuilds them and regenerates only what is missing. Gates and
# verification re-run on resume — judging is cheap relative to generation
# and its state is not worth the resume complexity.

def _tuples_to_lists(x):
    if isinstance(x, tuple):
        return {"__t__": [_tuples_to_lists(v) for v in x]}
    if isinstance(x, list):
        return [_tuples_to_lists(v) for v in x]
    if isinstance(x, dict):
        return {k: _tuples_to_lists(v) for k, v in x.items()}
    return x


def _lists_to_tuples(x):
    if isinstance(x, dict) and set(x) == {"__t__"}:
        return tuple(_lists_to_tuples(v) for v in x["__t__"])
    if isinstance(x, list):
        return [_lists_to_tuples(v) for v in x]
    if isinstance(x, dict):
        return {k: _lists_to_tuples(v) for k, v in x.items()}
    return x


def _judged_dump(judged):
    """The per-gate judged-text fingerprints as JSON: {check: [[key, fp]]}
    with tuples tagged so they round-trip (keys and fingerprints are
    tuples of text)."""
    return {check: [[_tuples_to_lists(k), _tuples_to_lists(v)]
                    for k, v in items.items()]
            for check, items in (judged or {}).items()}


def _judged_load(data):
    return {check: {_lists_to_tuples(k): _lists_to_tuples(v) for k, v in items}
            for check, items in (data or {}).items()}


#: the checkpoint format: 2 = claims keyed by claim id (2026-11-05, chunks
#: retired); a checkpoint of another version never resumes
CHECKPOINT_VERSION = 2

#: the checkpoint's stage labels — the run's start and end points
#: (docs/master-config-plan.md §6): `stage<N>.<phase>.<event>`, a check
#: phase's rounds `round<k>`
STAGE1_END = "stage1.end"
ANNOTATED = "stage2.annotated"
GENERATED = "stage2.generated"
STAGE2_END = "stage2.end"
STAGE3_END = "stage3.end"

#: (a check phase's round labels: `decoration.point`)


def _write_checkpoint(path, stage, topic, negate_hypothesis, annotations,
                      relations, blurbs, extras=None):
    """`annotations` is {claim: text} (the hypothesis excluded). `extras`:
    the 1.x text families — {"evidence_texts": {nid: {...}},
    "gate_texts": {(gate, source, target): {...}}, "constituent_texts":
    {(source, target): text}} — persisted so a resume regenerates only
    what is missing, like reasons and blurbs; plus `judged` (per gate, the
    fingerprint of the text each item was LAST judged against) and the
    QC `report` so far, persisted after every gate so a resume re-judges
    only what is not yet signed off against its current text — a crash
    mid-stage-2 never costs the gates that already ran."""
    extras = extras or {}
    data = {"version": CHECKPOINT_VERSION, "stage": stage,
            "judged": _judged_dump(extras.get("judged")),
            "iso_partners": {k: list(v) for k, v in
                             (extras.get("iso_partners") or {}).items()},
            "report": _tuples_to_lists(extras.get("report") or {}),
            "topic": topic.model_dump(),
            "negate_hypothesis": bool(negate_hypothesis),
            "semantics": C.SEMANTICS,
            "claims": dict(annotations or {}),
            "relations": {f"{s}->{t}": r
                           for (s, t), r in (relations or {}).items()},
            "blurbs": dict(blurbs or {}),
            "evidence_texts": dict(extras.get("evidence_texts") or {}),
            "gate_texts": {f"{g}|{s}->{t}": v for (g, s, t), v in
                           (extras.get("gate_texts") or {}).items()},
            "constituent_texts": {f"{s}->{t}": v for (s, t), v in
                                  (extras.get("constituent_texts") or {}).items()}}
    tmp = f"{path}.tmp"
    Path(tmp).write_text(json.dumps(data))
    os.replace(tmp, str(path))


def _checkpoint_extras(ck):
    """The persisted 1.x text families of a loaded checkpoint, keys
    restored (older checkpoints have none)."""
    gt = {}
    for k, v in (ck.get("gate_texts") or {}).items():
        g, rest = k.split("|", 1)
        s, t = rest.split("->", 1)
        gt[(g, s, t)] = v
    return {"evidence_texts": dict(ck.get("evidence_texts") or {}),
            "gate_texts": gt,
            "constituent_texts": {tuple(k.split("->", 1)): v for k, v in
                                  (ck.get("constituent_texts") or {}).items()},
            "judged": _judged_load(ck.get("judged")),
            "iso_partners": {k: list(v) for k, v in
                             (ck.get("iso_partners") or {}).items()},
            "report": _lists_to_tuples(ck.get("report") or {}),
            "stage": ck.get("stage")}


def _load_checkpoint(path, graph, hyp_id):
    """The checkpoint, or None when absent/stale (a checkpoint of another
    format, or of a graph whose claims differ, never resumes — everything
    regenerates)."""
    try:
        data = json.loads(Path(path).read_text())
    except Exception:
        return None
    if data.get("version") != CHECKPOINT_VERSION:
        return None
    # checkpoints written before the terminology switch (the contested
    # claim was "root"; it is now the hypothesis): translate their keys
    if "negate_root" in data:
        data["negate_hypothesis"] = data.pop("negate_root")
    if "root_claim" in (data.get("topic") or {}):
        data["topic"]["hypothesis"] = data["topic"].pop("root_claim")
    if data.get("stage") == STAGE1_END and not data.get("claims"):
        return data                   # stage 1 done: the topic resumes alone
    if set(data.get("claims") or {}) | {hyp_id} != {n["id"] for n in graph["nodes"]}:
        return None
    return data


def _annotate_serial(client, graph, topic, hyp_id, ann_kwargs=None,
                     seed=None, on_claim=None):
    """Annotate every claim ONE AT A TIME in the claim order
    (`structure.claim_order`): the hypothesis is fixed, then strand by
    strand — the cause strands, then the effect strands, each gate strand
    after the strand it attacks — from the hypothesis outward, every
    claim after the claims its call is written against (an edge at its
    narrator, after the other end; a gate after the link it gates; a
    definition's whole first on the cause side, last on the effect side).
    One call per claim (`annotate.annotate_claims`): the proposition plus
    the relations of the edges it narrates, against THE CASE SO FAR — the
    id-keyed ledger of everything written anywhere in the graph, which is
    what keeps disconnected strands from silently converging on the same
    fact, entity, or wording (the `qc.prop_variety` net then VERIFIES what
    the ledger steers). Written relations accumulate into `seed`;
    `on_claim` runs after each claim. Returns {claim: text} (the
    hypothesis excluded)."""
    order = [n for n in structure.claim_order(graph) if n != hyp_id]
    props, rs = annotate.annotate_claims(
        client, graph, order, topic,
        hypothesis=topic.hypothesis, hyp_id=hyp_id,
        case_props={hyp_id: topic.hypothesis},
        case_reasons=dict(seed if seed is not None else {}),
        on_claim=on_claim, **(ann_kwargs or {}))
    if seed is not None:
        seed.update(rs)
    return props


def _topic_framing(topic, given=None):
    """Whether a given topic's hypothesis is the negation framing: a bank
    topic's own wording decides; else `given`; else whether it says
    "not"."""
    from . import topics
    for t in topics.TOPICS:
        if topic.hypothesis == t.get("hypothesis_neg"):
            return True
        if topic.hypothesis == t.get("hypothesis"):
            return False
    if given is not None:
        return bool(given)
    return " not " in f" {topic.hypothesis.lower()} "


def _check_topic_fits(topic, graph):
    """A given topic must plan exactly this graph's slots (raises
    ValueError otherwise): a plan for another graph would leave claims
    without material, or plan claims that are not there."""
    from . import slots
    sk = slots.sketch(graph)
    want = {n for s in sk["strands"] + sk["gates"] for n in s["slots"]}
    have = set(slots.entries_of(topic))
    if have != want:
        raise ValueError(
            "the topic does not fit this graph: "
            + (f"no planned entry for {', '.join(sorted(want - have, key=slots._nat))}"
               if want - have else "")
            + ("; " if want - have and have - want else "")
            + (f"entries for slots it does not have: "
               f"{', '.join(sorted(have - want, key=slots._nat))}"
               if have - want else ""))


def read_topic_file(path):
    """A `Topic` from a JSON file: a topic itself (a stage-1 replay's
    topic.json) or a decoration checkpoint holding one."""
    import json

    from .schemas import Topic
    data = json.loads(Path(path).read_text())
    if "topic" in data and "hypothesis" not in data:
        data = data["topic"]
    return Topic(**data)


def _prepare(client, graph, *, seed_topic=None, concurrency=8,
             min_node_words=None,
             max_node_words=None,
             negate_hypothesis=None, checkpoint_path=None, resume=False,
             log=print, planning_rounds=QC_ROUNDS_DEFAULT[0], topic=None):
    """The front half of the pipeline: pick (or resume) the topic and
    hypothesis framing (stage 1), annotate (stage 2's first step), and wire
    checkpointing. Returns the working set `run` decorates.

    Stage 1 saves its working state after every step beside the checkpoint
    (`stage1_state.json`, `topic_select.PlanState`) and the finished topic
    into the checkpoint itself (stage `stage1.end`) before any annotation, so
    `resume` never plans twice. `topic` (a `Topic`) skips stage 1: the
    debate and plan are taken as given (`--topic-file`)."""
    ann_kwargs = {
                  "min_words": min_node_words, "max_words": max_node_words}
    reason_seed = {}            # relations written by the annotation calls
    hyp_id = pf_core.hypothesis_id(graph["nodes"])
    ck = (_load_checkpoint(checkpoint_path, graph, hyp_id)
          if (resume and checkpoint_path) else None)
    annotated = ck is not None and bool(ck.get("claims"))
    state_path = (str(Path(checkpoint_path).with_name("stage1_state.json"))
                  if checkpoint_path else None)
    # Hypothesis framing (a judge-bias control): None flips a 50/50 coin —
    # deterministic when the caller has seeded the module RNG (--seed) or
    # passes an explicit bool per graph (make_benchmark). A resumed run
    # keeps the checkpointed framing (or stage 1's saved one); a given
    # topic carries its own.
    saved = (topic_select.PlanState(state_path, topic_select.PlanState.graph_key(graph),
                                    resume=True).d["core"]
             if ck is None and topic is None and resume and state_path else None)
    if ck is not None:
        negate_hypothesis = ck["negate_hypothesis"]
    elif topic is not None:
        negate_hypothesis = _topic_framing(topic, negate_hypothesis)
    elif saved is not None:
        negate_hypothesis = saved["negate_hypothesis"]
    elif negate_hypothesis is None:
        negate_hypothesis = random.random() < 0.5
    negate_hypothesis = bool(negate_hypothesis)
    rep = _Reporter(client, log)
    _setctx = getattr(client, "set_context", lambda *_: None)
    _setctx("topic")

    # ── Stage 1: topic + the strand plan ─────────────────────────────────
    if ck is not None:
        from .schemas import Topic
        topic = Topic(**ck["topic"])
        source = f"resumed from checkpoint (stage {ck['stage']!r})"
    elif topic is not None:
        _check_topic_fits(topic, graph)
        source = "given topic (stage 1 skipped)"
    else:
        topic = topic_select.select_topic(client, graph,
                                          seed_topic=seed_topic,
                                          negate_hypothesis=negate_hypothesis,
                                          max_rounds=planning_rounds,
                                          log=lambda m: log(f"    {m}"),
                                          workers=concurrency,
                                          state_path=state_path, resume=resume)
        source = "bank topic" if seed_topic else "resumed stage-1 state"
    if not annotated and checkpoint_path:
        # stage 1's result survives a crash in stage 2
        _write_checkpoint(checkpoint_path, STAGE1_END, topic, negate_hypothesis,
                          {}, None, None)
    rep.stage("Stage 1 · topic + strand plan", [
        f"graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges",
        f"source: {source}",
        f"hypothesis framing: {'negation' if negate_hypothesis else 'affirmative'}",
        f"hypothesis: {_trunc(topic.hypothesis, 120)}",
        f"world: {_trunc(topic.world, 110)}",
        f"tone:  {topic.tone}",
        "strand plan:",
        *(line for h in topic.branch_hints
          for line in (f"  [{h.branch_id}]",
                       *(f"    {e.node_id}: {_trunc(e.entry, 72)}"
                         for e in getattr(h, "slots", []) or []),
                       *(f"    - {_trunc(s, 76)}"
                         for s in (getattr(h, "subtopics", []) or [])
                         if not getattr(h, "slots", None)))),
        *(line for g in getattr(topic, "gate_hints", []) or []
          for line in (f"  [{g.edge}/gate]",
                       *(f"    {e.node_id}: {_trunc(e.entry, 72)}"
                         for e in getattr(g, "slots", []) or []))),
        *(["plan check: " + " → ".join(
            f"{r.get('pairs', r.get('overlaps', 0))} pair(s)/"
            f"{r.get('argumentative', 0)} argumentative/"
            f"{r.get('one_object', 0)} one-object/"
            f"{r.get('cross_refs', 0)} cross-ref(s)/"
            f"{r.get('broken_links', 0)} broken link(s)"
            for r in topic.subtopic_rounds)
           + f" ({sum(r['repaired'] for r in topic.subtopic_rounds)} replan(s))"]
          if getattr(topic, "subtopic_rounds", None) else []),
        *([f"plan notes for the claim writer: "
           f"{sum(len(v) for v in topic.slot_notes.values())} on "
           f"{len(topic.slot_notes)} slot(s)"]
          if getattr(topic, "slot_notes", None) else ["plan notes: none"]),
    ])

    # ── Stage 2, annotation (one node per call, hypothesis outward) ──
    if annotated:
        annotations = dict(ck["claims"])
        reason_seed = None          # a resumed run preloads from checkpoint
        mode_line = (f"mode: RESUMED from checkpoint "
                     f"(stage {ck['stage']!r} — annotation reused)")
    else:
        _setctx("annotate")
        annotations = _annotate_serial(client, graph, topic, hyp_id, ann_kwargs,
                                       seed=reason_seed)
        mode_line = (f"annotated {len(annotations)} claim(s), one per call in the "
                     f"claim order, props + narrated relations together")

    def reannotate(nid, feedback, case_props, case_reasons, mode=None,
                   fallbacks=None):
        """QC repair of ONE flagged claim against the CURRENT case
        (`case_props`: every proposition; `case_reasons`: the written
        relations) minus its own text. `feedback` is its own lines; `mode`
        "passage" repairs it by a PASSAGE EDIT (only the quoted words
        change) — a passage edit that fails both tries falls back to a
        whole rewrite in the same call, the claim appended to `fallbacks`.
        Returns the claim's new text."""
        case = dict(case_props)
        case.setdefault(hyp_id, topic.hypothesis)
        kw = dict(current=case[nid], feedback=feedback, case_props=case,
                  case_reasons=case_reasons,
                  hypothesis=topic.hypothesis, **ann_kwargs)
        if mode == "passage":
            try:
                return annotate.edit_node(client, graph, nid, topic, **kw)
            except ValueError:
                if fallbacks is not None:
                    fallbacks.append(nid)
        return annotate.repair_node(client, graph, nid, topic, **kw)

    # the glossary the seeded edge texts were written against — step 3
    # keeps a seed only while BOTH its endpoint propositions still read
    # exactly like this (claim repairs invalidate; step 3 regenerates)
    seed_gl = (build_glossary(annotations, topic, hyp_id)
               if reason_seed is not None else None)
    glossary = build_glossary(annotations, topic, hyp_id)
    sample = list(annotations.values())[:3]
    rep.stage("Stage 2 · annotation: the claims", [
        mode_line,
        f"{len(glossary) - 1} claim propositions",
        *(f"e.g. {_trunc(s, 80)}" for s in sample),
    ])

    # persist progress (see --resume): the annotation is now reusable, and
    # decoration re-saves after every stage that changes generated text
    def save_ckpt(stage, relations=None, blurbs=None, extras=None):
        if checkpoint_path:
            _write_checkpoint(checkpoint_path, stage, topic, negate_hypothesis,
                              annotations, relations, blurbs, extras=extras)

    save_ckpt(ANNOTATED, relations=reason_seed or None)
    preload = None
    if annotated:
        preload = {"relations": {tuple(k.split("->", 1)): v
                                  for k, v in (ck.get("relations") or {}).items()},
                   "blurbs": dict(ck.get("blurbs") or {}),
                   **_checkpoint_extras(ck)}
    elif reason_seed:
        preload = {"relations": dict(reason_seed), "blurbs": {},
                   "relation_seed_glossary": seed_gl}
    return {"topic": topic, "negate_hypothesis": negate_hypothesis, "hyp_id": hyp_id,
            "annotations": annotations,
            "reannotate": reannotate, "rep": rep,
            "save_ckpt": save_ckpt, "preload": preload}


def run(client, graph, *, seed_topic=None, concurrency=8,
        min_node_words=None, max_node_words=None,
        negate_hypothesis=None, qc=True, qc_rounds=QC_ROUNDS_DEFAULT,
        models=None, checkpoint_path=None, resume=False, log=print,
        hypothesis=None, review=False, review_seed=0,
        topic=None, plan_fidelity=True, review_rounds=None,
        qc_pass1_records=False):
    """A decoration run: stage 1 (the plan), stage 2 (annotation, the claim
    phase, generation, the text phase) and, with `review=True`, stage 3.
    The debate is a bank topic (`seed_topic`, a `topics.TOPICS` entry) or
    `topic` (a `Topic`, e.g. `read_topic_file`), which skips stage 1: the
    debate and its plan are used as given. Invented topics were retired on
    2026-11-05.

    INPUT. A probability-flow 1.x causal-graph document
    (`format: "probability-flow/causal-graph"`) is loaded through
    `nl_wrapper.causal_graph` and decorated (starting-credence blurbs,
    two-factor relations, evidence / gate / constituent text); the result
    then also carries `document` — the input document with
    `name`/`description` written back through pf's writer — and
    `decorations`, the per-item field sidecar. `hypothesis` overrides the
    document's own. A ready skeleton dict (tests, tooling) is accepted
    as-is. Numbers are always read as the "factors" semantics (baseline
    probability per node, two q-corrected odds factors per edge) and
    rendered as band words only; the gold graph and the QC report record
    the reading.

    Node propositions are always written STRENGTH-NEUTRAL: the edge
    relations carry each link's direction and strength (the former
    `loadbearing_relations` switch is the only mode).

    Every text is written and checked (the claims-only "nonfuzzy" mode was
    retired on 2026-11-05). A shipped text is its written reason followed by
    the band sentence ("… Overall, <template>"); a report is
    written for the game's rule, on file and observed positive
    (`EVIDENCE_OBSERVED`).

    `models` (optional) routes tasks to different models: a dict mapping
    task names (`client.TASK_KINDS` keys, plus "default") to an LLMClient
    instance or a "provider/model" spec string — see `client.ModelRouter`
    (e.g. `{"restatement_gate": "anthropic/<model>"}` for a different model
    on that one check).

    `review=True` (CLI `--review`) runs STAGE 3, the whole-graph review
    (the graph-review spec), on the finished decoration: per round, one
    review, its edits, then a sweep of every check over the new graph in
    parallel with a fresh final review; at most `review_rounds` rounds
    (default `review.ROUNDS`), each on the last one's output. The result's
    `document` is then the reviewed one; `document_pre_review`,
    `qc_pre_review`, `review` and `review_markdown` carry the rest.
    `review_seed` seeds the noise of the numbers a band shift sets.

    `plan_fidelity` (default on; CLI `--no-plan-fidelity` turns it off)
    runs the measure-only plan-fidelity gate once at the end of the claim
    phase: one judgment per planned claim of whether it still states its
    stage-1 slot entry's fact — reported under `plan_fidelity_gate`, never
    repaired.

    `qc_pass1_records` (CLI `--qc-pass1-records`) keeps every check's full
    first-judgment records under the report's `pass-1`, for writer and
    prompt experiments; by default it holds counts only
    (`structure_qc_report`)."""
    # Annotation is one node per call, hypothesis outward, proposition +
    # outgoing relations together (the only mode since 2026-09-03).
    if models:
        client = ModelRouter(client, models)
    # the input: a probability-flow 1.x causal-graph document (loaded and
    # reduced to the skeleton), or a ready skeleton dict (tests, tooling)
    loaded = None
    if causal_graph.detect_schema(graph) == causal_graph.SCHEMA_CAUSAL_GRAPH:
        loaded = causal_graph.load(graph, hypothesis=hypothesis)
        # every reason decoration cannot proceed, before any model call
        refuse_undecoratable(loaded)
        graph = causal_graph.skeleton(loaded, evidence_observed=EVIDENCE_OBSERVED)
    else:
        graph = causal_graph.coerce_skeleton(graph)
        refuse_unsupported_definitions(
            (c["target"], c["operator"]) for c in graph.get("conjunctions") or []
            if c.get("operator"))
    # definitions no claim can be written for (the hypothesis as a part,
    # or linked parts): decorated anyway, but warned and recorded
    input_warnings = [w["note"] for w in pf_core.definition_problems(graph)]
    for w in input_warnings:
        log(f"WARNING (input): {w} — this definition cannot be written as a "
            f"separate fact; tools/generate_cg.py skips such seeds")
    limits = qc_round_limits(qc_rounds)
    p = _prepare(client, graph, seed_topic=seed_topic,
                 concurrency=concurrency,
                 min_node_words=min_node_words,
                 max_node_words=max_node_words, negate_hypothesis=negate_hypothesis,
                 checkpoint_path=checkpoint_path, resume=resume, log=log,
                 planning_rounds=limits[0], topic=topic)
    # the enriched gold stores the `*_template` variant and the raw
    # `*_reason` component; the shipped text composes both
    extras = {}
    glossary, blurbs, relations, qc_report, dec_lines = decorate(
        client, graph, p["topic"], p["hyp_id"],
        p["annotations"], p["reannotate"], concurrency,
        gates=qc, qc_rounds=limits[1:],
        preload=p["preload"],
        ckpt=p["save_ckpt"],
        extras_out=extras, log=log, plan_fidelity=plan_fidelity)
    qc_report = structure_qc_report(qc_report, pass1_records=qc_pass1_records)
    # stage 1's plan-check rounds join the phases' record
    rounds = getattr(p["topic"], "subtopic_rounds", None) or []
    qc_report.setdefault("qc_rounds", {}).setdefault("requested", {})["planning"] = limits[0]
    qc_report["qc_rounds"].setdefault("run", {})["planning"] = sum(
        bool(r.get("repaired")) for r in rounds)
    if rounds:
        qc_report["planning"] = {"rounds": rounds,
                                 "residuals": {
                                     "overlaps": [o.model_dump() for o in
                                                  p["topic"].subtopic_overlaps],
                                     "argumentative": [a.model_dump() for a in
                                                       p["topic"].subtopic_argumentative]}}
    if input_warnings:
        qc_report["input_warnings"] = input_warnings
    gold = describe.enrich(graph, glossary,
                           blurbs=blurbs,
                           relations=relations,
                           evidence_texts=extras.get("evidence_texts"),
                           gate_texts=extras.get("gate_texts"),
                           constituent_texts=extras.get("constituent_texts"))
    document = None
    if loaded is not None:
        document = _write_document(
            loaded, gold, log=log, qc_final=(qc_report or {}).get("final"),
            setting=getattr(p["topic"], "world", None))
    p["rep"].stage("Stage 2 · claim and text phases", dec_lines)
    review_out, document_pre, qc_pre = None, document, qc_report
    if review and document is not None and qc:
        from .review import ROUNDS
        from .review import review_rounds as run_rounds
        review_out = run_rounds(
            extras["decoration"], document, qc_report, seed=review_seed,
            rounds=review_rounds or ROUNDS, log=log)
        document, qc_report = review_out["document"], review_out["qc_report"]
        rep4 = (qc_report or {}).get("final_report") or {}
        p["rep"].stage("Stage 3 · whole-graph review", [
            f"final verdict: {rep4.get('verdict')}, issues {rep4.get('issues')}"])
        if p.get("save_ckpt"):
            d4 = extras["decoration"]
            p["save_ckpt"](STAGE3_END, d4.relations, d4.blurbs, extras=d4.extras())
    usage = client.usage_total()
    if hasattr(client, "usage_by_model"):        # per-task routing active
        usage["by_model"] = client.usage_by_model()
    p["rep"].stage("Done — decoration pipeline", [
        f"totals: {usage['calls']} calls, {usage['in']:,}+{usage['out']:,} "
        f"tokens, ${usage['cost']:.4f}",
    ])
    out = {"topic": p["topic"], "hypothesis_negated": p["negate_hypothesis"],
           "semantics": C.SEMANTICS,
           "glossary": glossary, "gold": gold,
           "document": document,
           "qc": qc_report, "usage": usage}
    if review_out is not None:
        out.update({"document_pre_review": document_pre, "qc_pre_review": qc_pre,
                    "review": review_out.get("review"),
                    "review_markdown": review_out.get("markdown")})
    return out


def refuse_unsupported_definitions(defs):
    """Raise a ValueError naming every definitional node (`defs`: (node
    id, operator) pairs) whose logical operator is not AND / OR — the only
    definitions decoration writes text for (pf's generator draws only
    these by default). Called by `run` before any work."""
    bad = [(nid, op) for nid, op in defs
           if op not in describe.DEFINITION_OPERATORS]
    if not bad:
        return
    which = ", ".join(f"{nid} uses the {op!r} operator" for nid, op in bad)
    raise ValueError(
        f"cannot decorate this document: definitional "
        f"node{'s' if len(bad) > 1 else ''} {which} — "
        f"decoration supports only logical 'and' / 'or' definitions. The "
        f"document still loads and views; regenerate it with AND / OR "
        f"definitions (pf's generator default) to decorate it.")


def decoration_problems(loaded):
    """Every reason a loaded causal-graph document cannot be decorated, one
    line each (empty when it can): no hypothesis; a definition whose
    operator is not logical AND / OR; a claim that is not binary; a claim
    with a TABLE CPD over parents (its causal edges carry no odds factors
    to word — pf's generator never writes one: an unrevealed parent has no
    additive baseline to fold into); a categorical (non-binary) evidence
    node (decoration words binary reports only)."""
    out = []
    if loaded.hypothesis is None:
        out.append("the document names no hypothesis (pass "
                   "hypothesis=<variable id>)")
    for n in loaded.nodes.values():
        if n.operator is not None and n.operator not in describe.DEFINITION_OPERATORS:
            out.append(f"definitional node {n.id} uses the {n.operator!r} "
                       f"operator (decoration supports logical 'and' / 'or' "
                       f"only)")
        if len(n.states) != 2:
            out.append(f"claim {n.id} is not binary ({len(n.states)} states)")
        if n.kind == "table" and n.parents:
            out.append(f"claim {n.id} has a table CPD over its parents "
                       f"({', '.join(n.parents)}): its causal edges carry no "
                       f"odds factors to word")
    for claim, ev in loaded.evidence.items():
        if ev.p_if is None:
            out.append(f"evidence node {ev.id} on {claim} is categorical "
                       f"({len(ev.states)} outcomes)")
    return out


def refuse_undecoratable(loaded):
    """Raise one ValueError listing every `decoration_problems` line.
    Called by `run` after loading, before any model call."""
    problems = decoration_problems(loaded)
    if problems:
        raise ValueError(
            "cannot decorate this document:\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\nRegenerate it with pf's generator (binary claims, additive "
              "causal CPDs, AND / OR definitions, binary evidence) to "
              "decorate it.")


def preflight(graph, hypothesis=None, *, documents_only=False):
    """Every reason `run` would refuse `graph` (a causal-graph document as
    a dict or JSON text, or a hand-built skeleton dict), without decorating
    anything; [] when it can be decorated. `documents_only` refuses
    anything but a probability-flow causal-graph document."""
    try:
        if causal_graph.detect_schema(graph) == causal_graph.SCHEMA_CAUSAL_GRAPH:
            return decoration_problems(causal_graph.load(graph, hypothesis=hypothesis))
        if documents_only:
            return ["not a probability-flow causal-graph document"]
        g = causal_graph.coerce_skeleton(graph)
        refuse_unsupported_definitions(
            (c["target"], c["operator"]) for c in g.get("conjunctions") or []
            if c.get("operator"))
        return []
    except ValueError as e:
        return [str(e)]


def preflight_files(paths, hypothesis=None, *, documents_only=False):
    """{path: problems} for every input file that cannot be decorated
    (unreadable JSON included) — what a set run checks before it starts."""
    bad = {}
    for p in paths:
        try:
            graph = json.loads(Path(p).read_text())
        except (OSError, ValueError) as e:
            bad[p] = [f"unreadable: {e}"]
            continue
        problems = preflight(graph, hypothesis, documents_only=documents_only)
        if problems:
            bad[p] = problems
    return bad


def preflight_report(bad):
    """The refusal text for `preflight_files`' result."""
    lines = [f"{len(bad)} input(s) cannot be decorated — nothing was started:"]
    for p, problems in bad.items():
        lines.append(f"  {p}:")
        lines += [f"    {ln}" for pr in problems for ln in str(pr).splitlines()]
    return "\n".join(lines)


def _write_document(loaded, gold, log=None, qc_final=None, setting=None):
    """The decorated 1.x document, written through pf's writer in the
    decoration format (the document-format design doc). `qc_final` (the QC
    report's `final` section) marks every item whose text shipped with an
    unresolved issue. `setting` (the topic's world line) is stated in the
    hypothesis's text — where a reader sees it — and kept as the
    document's `metadata.setting`. Returns the JSON text."""
    return causal_graph.write_back(
        loaded, evidence_observed=EVIDENCE_OBSERVED, drop_evidence_labels=True,
        graph_metadata={"setting": setting} if setting else None,
        **_document_fields(gold, log=log,
                           unresolved=unresolved_items(qc_final or {}),
                           setting=setting))


#: checks whose node-level findings concern a claim's OBSERVATION: they mark
#: the claim -> evidence edge, which carries the report's decorations
_EVIDENCE_CHECKS = ("evidence_gate", "observation_gate", "observation_overlap",
                    "dangling_observation")


def _issue_targets(check, f):
    """The document items one final-text issue concerns: ("node", id),
    ("edge", (source, target)) or ("evidence", claim id)."""
    if isinstance(f, str):                       # a bare id or "s->t"
        return [("edge", tuple(f.split("->", 1)))] if "->" in f else [("node", f)]
    if check == "gate_text_gate" or (check == "band_words"
                                     and f.get("item") == "gate_text"):
        return [("edge", (f.get("gate"), f.get("target")))]
    if check in ("band_words", "necessity_words") and f.get("item") == "evidence":
        return [("evidence", f.get("node"))]
    if check in ("band_words", "necessity_words") and f.get("item") == "gate_text":
        return [("edge", (f.get("gate"), f.get("target")))]
    if check == "entity_sources":
        return [("evidence", n) for n in f.get("nodes") or []]
    if check == "constituent_gate":
        return [("edge", (p.get("part"), f.get("whole")))
                for p in (f.get("parts") or [])]
    if check == "definition_gate":
        return ([("edge", (m.get("part"), f.get("whole")))
                 if m.get("part") != "*" else ("node", f.get("whole"))
                 for m in f.get("misfits") or []]
                + [("node", n) for o in f.get("overlaps") or []
                   for n in o.get("parts") or []])
    if check == "duplicate":
        return [("node", f.get("node"))]
    if check == "isolation_gate":
        return [("node", f.get("node"))] + [("node", x.get("other"))
                                            for x in f.get("links") or []]
    if check == "link_consistency_gate":
        return [("edge", (s, f.get("target"))) for c in f.get("conflicts") or []
                for s in c.get("pair") or []]
    if check == "blurb_echo":
        return [("node", f.get("node"))]
    if check == "constituent_screen":
        return [("edge", (f.get("part"), f.get("whole")))]
    if check in _EVIDENCE_CHECKS and f.get("node"):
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


def unresolved_items(final):
    """{item: [one line per issue]} for every issue on the final text (the
    QC report's `final` section: the deterministic nets, every gate's
    remaining failures, edges left without relation text). Advisory flags
    and judge errors are not issues."""
    out = {}

    def add(check, f):
        if isinstance(f, dict):
            kind = f.get("kind")
            note = (f.get("note") or f.get("carrier") or f.get("phrase")
                    or "flagged")
        else:
            kind, note = None, {"stale_blurb_frames": "the blurb frame quotes "
                                                      "an outdated claim text",
                                "unreasoned_edges": "no relation text was "
                                                    "generated"}.get(check, "flagged")
        label = check + (f" ({kind})" if kind and kind != check else "")
        line = " ".join(f"{label}: {note}".split())
        for item in _issue_targets(check, f):
            lines = out.setdefault(item, [])
            if line not in lines:
                lines.append(line)

    for k in (*QC_DET, "unreasoned_edges"):
        for f in final.get(k) or []:
            add(k, f)
    # texts that were never written (reports, starting credences, gate and
    # part texts; unreasoned edges are listed above)
    for group, ids in (final.get("unwritten") or {}).items():
        for ident in ids:
            item = ({"evidence": ("evidence", ident), "blurb": ("node", ident),
                     "constituent": ("node", ident)}.get(group)
                    or ("edge", tuple(ident.split("->")[0::2])))
            lines = out.setdefault(item, [])
            what = {"evidence": "report", "blurb": "starting-credence text",
                    "gate_text": "gate text", "constituent": "part text"}.get(group, group)
            line = f"unwritten: no {what} was ever written — generation failed"
            if line not in lines:
                lines.append(line)
    for k in QC_GATES:
        for f in (final.get(k) or {}).get("remaining") or []:
            add(k, f)
    return out


def _document_fields(gold, log=None, unresolved=None, setting=None):
    """write_back's keyword arguments for the decoration format: every
    claim and every edge gets `metadata.decorations = {numeric, template,
    fuzzy}` and `description` = template + fuzzy; a claim's `name` is its
    proposition; an evidence node is NAMED by its observation and carries
    no decorations or description — its bearing on the claim is decorated
    on the claim -> evidence edge. An item that shipped with unresolved QC
    issues (`unresolved`, from `unresolved_items`) also gets
    `metadata.unresolved`: one line per issue."""
    names, descs, meta, edescs, emeta = {}, {}, {}, {}, {}

    def dec(numeric, template, fuzzy):
        return {"decorations": {"numeric": numeric, "template": template,
                                "fuzzy": fuzzy or ""}}

    nodes = {n["id"]: n for n in gold["nodes"]}
    prop = {nid: n["proposition"] for nid, n in nodes.items()}
    # claims
    for nid, n in nodes.items():
        tmpl = describe.claim_template(n, setting)
        fuzzy = reasons.strip_blurb_frame(n.get("credence_reason"), n["proposition"])
        names[nid] = n["proposition"]
        descs[nid] = describe.compose_description(tmpl, fuzzy)
        meta[nid] = dec(describe.claim_numeric(n, setting), tmpl, fuzzy)
    # causal edges
    for e in gold["edges"]:
        key = (e["source"], e["target"])
        s, t = describe.quote(prop[e["source"]]), describe.quote(prop[e["target"]])
        tmpl = describe.factor_template(e["up"], e["down"], s, t)
        fuzzy = e.get("relation_reason") or ""
        edescs[key] = describe.compose_description(tmpl, fuzzy)
        emeta[key] = dec(describe.factor_numeric(e["up"], e["down"], s, t), tmpl, fuzzy)
    # constitutive edges (part -> whole)
    for c in gold.get("conjunctions") or []:
        if not c.get("operator"):
            continue
        t = describe.quote(prop[c["target"]])
        for part, rec in (c.get("parts") or {}).items():
            s = describe.quote(prop[part])
            tmpl = rec.get("template") or describe.constituent_template(
                c["operator"], s, t, c.get("leak") or 0.0)
            fuzzy = rec.get("reason") or ""
            key = (part, c["target"])
            edescs[key] = describe.compose_description(tmpl, fuzzy)
            emeta[key] = dec(describe.constituent_numeric(
                c["operator"], s, t, c.get("leak") or 0.0), tmpl, fuzzy)
    # gate edges (the gate node -> the target of the edge it modulates)
    for gt in gold.get("gates") or []:
        g = describe.quote(prop[gt["node"]])
        s, t = describe.quote(prop[gt["source"]]), describe.quote(prop[gt["target"]])
        tmpl = gt.get("gate_template") or describe.gate_template(gt, g, s, t)
        fuzzy = gt.get("gate_reason") or ""
        key = (gt["node"], gt["target"])
        edescs[key] = describe.compose_description(tmpl, fuzzy)
        emeta[key] = dec(describe.gate_numeric(gt, g, s, t), tmpl, fuzzy)
    # evidence: the node is named by its observation; the claim -> evidence
    # edge carries the report's bearing on its claim
    taken = set(names.values())
    for cid, ev in (gold.get("evidence") or {}).items():
        cq = describe.quote(prop[cid])
        obs = ev.get("observation") if ev.get("observation_reason") else None
        if obs and obs not in taken:
            names[ev["id"]] = obs
            taken.add(obs)
        elif obs and log:
            log(f"evidence {ev['id']}: observation duplicates another name; "
                f"kept the conventional name")
        descs[ev["id"]] = None
        tmpl = ev.get("observation_template") or describe.evidence_template(ev, cq)
        fuzzy = ev.get("observation_effect") or ""
        key = (cid, ev["id"])
        edescs[key] = describe.compose_description(tmpl, fuzzy)
        emeta[key] = dec(describe.evidence_numeric(ev, cq), tmpl, fuzzy)
    evidence_edge = {cid: (cid, ev["id"]) for cid, ev in (gold.get("evidence") or {}).items()}
    for (kind, ref), lines in (unresolved or {}).items():
        target = (meta.get(ref) if kind == "node" else
                  emeta.get(evidence_edge.get(ref)) if kind == "evidence" else
                  emeta.get(ref))
        if target is None:
            if log:
                log(f"unresolved issue on {kind} {ref} has no document item: "
                    f"{lines[0]}")
            continue
        target["unresolved"] = lines
    return {"propositions": names, "descriptions": descs, "metadata": meta,
            "edge_descriptions": edescs, "edge_metadata": emeta}


# ── offline oracle mock (no API) ───────────────────────────────────────────

def mock_blurb(nid, prior):
    """The oracle's blurb text for one node. The node id is interleaved so
    that every 4-word window contains it — no two nodes ever share a window,
    keeping the deterministic blurb-variety net quiet on mock runs (a fixed
    template would collide on every pair). Tests that craft their own blurbs
    should build on this for the same reason."""
    p = f"{prior * 100:.0f}"
    return f"{nid} ledger sets {nid} this at {nid} near {p}% {nid}"


#: the oracle mock's debate: a bank-shaped topic whose hypothesis follows the
#: mock's "claim <id> holds" pattern (invented topics were retired on
#: 2026-11-05; the mock used to invent exactly this one). Offline runs and
#: tests pass it as `seed_topic`.
MOCK_TOPIC = {"id": "mock", "hypothesis": "claim hypothesis holds",
              "hypothesis_neg": "claim hypothesis holds",
              "world": "(mock world)", "tone": "neutral"}


def oracle_mock(graph, plan_gates=True):
    """An oracle that derives correct outputs from the graph, so the whole
    decoration orchestration (topic, annotation, reasons, blurbs, gates)
    runs offline end to end. `plan_gates=False` leaves the gate strands out
    of the stage-1 plan (a topic from before gates were planned)."""
    import re

    if causal_graph.detect_schema(graph) == causal_graph.SCHEMA_CAUSAL_GRAPH:
        graph = causal_graph.skeleton(causal_graph.load(graph))
    else:
        graph = causal_graph.coerce_skeleton(graph)

    from .schemas import (
        BlurbList,
        BranchHint,
        BranchPlan,
        ConstituentText,
        ConstituentTextList,
        CouplingVerdict,
        EdgeFactorList,
        EdgeFactors,
        EvidenceEstimate,
        EvidenceFactorEstimate,
        EvidenceList,
        FactorEstimate,
        GateText,
        GateTextList,
        IndependenceVerdict,
        NodeAnnotationWithFactors,
        NodeBlurb,
        NodeEvidence,
        NodeProp,
        RestatementVerdict,
    )
    nmap = {n["id"]: n for n in graph["nodes"]}
    # the two factors per edge, the gated pairs, the evidence rows — the
    # mock's clauses carry them as markers
    efac = {(e["source"], e["target"]): (e.get("up"), e.get("down"))
            for e in graph["edges"]}
    egate = {(g["node"], g["source"], g["target"]): (g["up"], g["down"])
             for g in graph.get("gates") or []}
    eev = graph.get("evidence") or {}
    conj_op = {c["target"]: c.get("operator")
               for c in graph.get("conjunctions") or []}

    def prop(nid):
        return f"claim {nid} holds"

    def _factor_reasons(pairs):
        return [EdgeFactors(source=s, target=t,
                            if_true=_mock_factor_clause(efac[(s, t)][0], True),
                            if_false=_mock_factor_clause(efac[(s, t)][1], False))
                for s, t in pairs]

    def stub(kind, schema, system, user):
        # ── decoration stages: reason clauses / blurbs carry their gold
        # number as an explicit marker; the QC-gate stubs read it back, so
        # the gate plumbing round-trips offline.
        if kind == "edge_reasons":
            pairs = list(zip(re.findall(r"source (\S+)", user),
                             re.findall(r"target (\S+)", user)))
            return EdgeFactorList(reasons=_factor_reasons(pairs))
        if kind == "evidence":
            # the claims to write come first; the case's other claims and
            # the reports already on file follow in their own sections
            ids = re.findall(r"^\s+- (\S+): \"", user.split("\n\n")[0], flags=re.M)
            def _ev(i):
                e = eev[i]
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
                           f"likely to appear if the claim holds",
                    effect_if_absent=f"such a report is near "
                                     f"{e['p_if_not'] * 100:.0f}% likely to appear "
                                     f"if it does not")
            return EvidenceList(evidence=[_ev(i) for i in ids if i in eev])
        if kind == "gate_texts":
            keys = re.findall(r"- gate (\S+): .*?\n\s+modulates the link from "
                              r"cause (\S+) .*? to outcome (\S+) ", user,
                              flags=re.S)
            return GateTextList(gates=[GateText(
                gate=g, source=s, target=t,
                if_true=_mock_factor_clause(egate[(g, s, t)][0], True),
                if_false=_mock_factor_clause(egate[(g, s, t)][1], False))
                for g, s, t in keys if (g, s, t) in egate])
        if kind == "constituent_texts":
            # one call per whole; an atomic text per part (its own part
            # and the whole only), worded per the whole's operator
            t = re.search(r"The whole (\S+): ", user).group(1)
            parts = re.findall(r"^\s+- part (\S+): \"", user, flags=re.M)
            return ConstituentTextList(constituents=[ConstituentText(
                source=s, target=t,
                text=(f"part {s} holding is enough for the whole {t} here"
                      if conj_op.get(t) == "or" else
                      f"the whole {t} cannot hold unless part {s} holds here"))
                for s in parts])
        if kind == "qc_definition":
            from .schemas import DefinitionVerdict
            return DefinitionVerdict()
        if kind == "qc_cause_order":
            from .schemas import CauseOrderVerdict
            return CauseOrderVerdict()
        if kind == "qc_isolation":
            from .schemas import IsolationVerdict
            return IsolationVerdict()
        if kind == "qc_screening":
            from .schemas import ScreeningVerdict
            return ScreeningVerdict()
        if kind == "qc_mechanism":
            from .schemas import MechanismVerdict
            return MechanismVerdict()
        if kind == "qc_plan_fidelity":
            from .schemas import PlanFidelityVerdict
            return PlanFidelityVerdict()
        if kind == "qc_link_consistency":
            from .schemas import LinkConsistencyVerdict
            return LinkConsistencyVerdict()
        if kind == "qc_constituent":
            # the oracle judge flags exactly what the deterministic screen
            # would: a part text with a cross-part leak phrase
            from . import qc as _qc
            from .schemas import ConstituentLeak, ConstituentLeakVerdict
            found = re.findall(r'^\s+- part (\S+): claim .*\n\s+text: "(.*)"$',
                               user, flags=re.M)
            return ConstituentLeakVerdict(leaks=[
                ConstituentLeak(part=s, words=", ".join(ph), note="leak")
                for s, text in found
                if (ph := _qc.constituent_leak_phrases(text))])
        if kind == "qc_factors":
            nums = re.findall(r"factor ([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
                              user.split("Account on file:", 1)[-1])
            up, down = (float(nums[0]), float(nums[1])) if len(nums) >= 2 \
                else (1.0, 1.0)
            return FactorEstimate(up=up, down=down, production=True)
        if kind == "qc_evidence":
            fac = re.search(r"factor ([0-9.]+) given", user)
            if fac:
                return EvidenceFactorEstimate(factor=float(fac.group(1)))
            nums = re.findall(r"near ([0-9.]+)%", user)
            p1, p0 = (float(nums[0]) / 100, float(nums[1]) / 100) \
                if len(nums) >= 2 else (0.5, 0.5)
            return EvidenceEstimate(p_if=p1, p_if_not=p0)
        if kind == "qc_credence":
            from .schemas import CredenceEstimate
            p = re.search(r"near ([0-9.]+)%", user)
            return CredenceEstimate(probability=float(p.group(1)) / 100 if p else 0.5)
        if kind == "prior_blurbs":
            ids = re.findall(r"- (\S+) \((?:INTERNAL|ROOT)", user)
            return BlurbList(blurbs=[NodeBlurb(
                node_id=i, blurb=mock_blurb(i, nmap[i].get("credence", 0.5)))
                for i in ids])
        if kind == "qc_restatement":
            return RestatementVerdict(restatement=False, brings_about=True)
        if kind == "qc_gate_effect":
            from .schemas import GateEffectVerdict
            return GateEffectVerdict(change="", mechanism_fits=True)
        if kind == "entity_register":
            from .schemas import EntityRegister
            return EntityRegister()
        if kind == "qc_coparents":
            return IndependenceVerdict(independent=True)
        if kind == "qc_gate_family":
            return IndependenceVerdict(independent=True)
        if kind == "qc_coupling":
            return CouplingVerdict(coupled=False)
        if kind == "qc_cluster":
            from .schemas import StrandScreen
            return StrandScreen(reasoning="", coupled=[])
        if kind == "qc_observation":
            from .schemas import ObservationIndependence
            return ObservationIndependence(bears_beyond=False,
                                           restates_claim=False)
        if kind in ("branches", "branches_replan"):
            from . import slots as slot_sketch
            from .schemas import GateHint, SlotEntry
            sk = slot_sketch.sketch(graph)
            # the schema asked for: BranchPlan, or BranchReplan for a replan
            return (schema or BranchPlan)(
                branch_hints=[
                    BranchHint(branch_id=s["label"],
                               slots=[SlotEntry(node_id=n, entry=f"sub {n}",
                                                if_false=f"not sub {n}")
                                      for n in s["slots"]])
                    for s in sk["strands"]],
                gate_strands=[
                    GateHint(edge=g["edge"],
                             slots=[SlotEntry(node_id=n, entry=f"sub {n}",
                                              if_false=f"not sub {n}")
                                    for n in g["slots"]])
                    for g in sk["gates"]] if plan_gates else [])
        if kind == "subtopic_audit":          # the shape or the entry audit
            return schema(reasoning="")
        if kind == "plan_isolation":
            from .schemas import IsolationVerdict
            return IsolationVerdict()
        if kind == "plan_gate_alone":
            from .schemas import GateAloneJudgment
            return GateAloneJudgment(acts_alone=False, words="", reason="mock: gates only")
        if kind == "annotate_repair":
            # a QC repair rewrites ONE node against the case ledger; the
            # oracle hands back the node's canonical text (tests that need
            # a genuinely different rewrite stub this kind themselves)
            nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
            # a repair asked for by the whole-graph review gets a visibly
            # different text (the review refuses a rewrite that changed nothing)
            text = (f"claim {nid} holds, as revised" if "whole-case review" in user
                    else prop(nid))
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id=nid, proposition=text)],
                reasons=[])
        if kind == "annotate_edit":
            # a passage edit: the oracle marks the claim's last word revised
            # (tests that need a particular edit stub this kind themselves)
            from .schemas import PassageEdit, PassageEdits
            cur = re.search(r'currently reads:\n  "(.*)"', user).group(1)
            last = cur.split()[-1]
            return PassageEdits(edits=[PassageEdit(old=last,
                                                   new=f"{last}, as revised")])
        if kind == "annotate_edges":
            # combined node+edge call: one proposition plus a reason pair
            # per edge under YOUR EDGES (same gold-marker clauses as the
            # edge_reasons stub, so the gate plumbing round-trips). Only
            # the YOUR EDGES block is parsed — the case ledger lists
            # already-written edges in the same "edge eN [s -> t]" shape.
            nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
            # split on the block HEADER, not the phrase: the YOUR NODE lines
            # say "see YOUR EDGES" too, and a gated edge listed
            # after that phrase would otherwise be parsed as a pair
            header = "YOUR EDGES — write the RELATION"
            tail = user.split(header, 1)[1] if header in user else ""
            pairs = [(s2, t2) for s2, t2 in
                     re.findall(r"edge \S+ \[(\S+) -> (\S+)\]", tail)
                     if (s2, t2) in efac]
            rs = _factor_reasons(pairs)
            return NodeAnnotationWithFactors(
                propositions=[NodeProp(node_id=nid, proposition=prop(nid))],
                reasons=rs)
        if kind in ("review", "review_cold", "review_cold_last"):
            from .schemas import ColdReviewResult
            if schema is ColdReviewResult:
                return ColdReviewResult(verdict="ready", case_map_notes="mock",
                                         findings=[])
            return _mock_review_plan(user)
        if kind == "review_permission":
            from .schemas import PermissionVerdict
            return PermissionVerdict(defect_real=True, edit_fixes_it=True,
                                     creates_problem=False, sign_mismatch_clear=True,
                                     reason="mock: permitted")
        if kind == "review_stances":
            from .schemas import FindingStance, StanceList
            refs = re.findall(r"^(P\d+) ", user.split("NO STANCE YET", 1)[-1], flags=re.M)
            return StanceList(findings_list=[FindingStance(ref=r, stance="endorse",
                                                           reason="mock") for r in refs])
        if kind == "review_edit":
            return _mock_review_edit(user)
        if kind == "review_merge":
            from .schemas import MergeResult
            return MergeResult()
        if kind == "review_confirm":
            from .schemas import ConfirmVerdict
            sev = re.search(r"\((critical|major|minor), ", user)
            return ConfirmVerdict(real=True, severity=sev.group(1) if sev else "major",
                                  reason="mock: confirmed")
        if kind == "review_gate_alone":
            from .schemas import GateAloneJudgment
            return GateAloneJudgment(acts_alone=False, words="", reason="mock: gates only")
        if kind == "review_claim_edit":
            from .schemas import ClaimEditCheck
            return ClaimEditCheck(kind="substitutive", reason="mock: no new content")
        raise ValueError(kind)
    return stub


def _mock_review_plan(user):
    """The oracle's editing review: a fixed plan read off the legality index
    that exercises every executable action (flips, shifts, a swap, an edge
    rewrite, a claim rewrite, a gate proposal with its fallback, a record)."""
    import re

    from .schemas import FindingStance, ReviewAction, ReviewFinding, ReviewResult
    idx = user.split("LEGALITY INDEX:", 1)[-1]
    links = re.findall(r"^  (\S+)->(\S+): (promotes|inhibits), (\w+); (.*)$", idx, flags=re.M)
    reports = re.findall(r"^  report of (\S+): [^,]+, (\w+)$", idx, flags=re.M)
    claims = re.findall(r"^  (\S+): branch [^;]*; claim; ", idx, flags=re.M)
    gates = re.findall(r"^  (\S+) on (\S+)->(\S+); cluster ", idx, flags=re.M)
    refs = re.findall(r"^(P\d+) ", user.split("AUTOMATED READERS' FINDINGS", 1)[-1], flags=re.M)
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
                        findings_list=[FindingStance(ref=r, stance="endorse", reason="mock")
                                       for r in refs],
                        findings=out)


def _mock_review_edit(user):
    """The oracle's minimal edit: a flipped link's clauses trade places (at
    q = 0.5 the new up factor is the old down factor and vice versa), a
    flipped report's factor marker is inverted; anything else is kept."""
    import re

    from .schemas import EditedClauses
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


def _mock_factor_clause(factor, when_true):
    """The oracle's factors-semantics clause: carries one gold factor as an
    explicit marker (read back by the qc_factors stub in clause order)."""
    state = "holding" if when_true else "absent"
    return (f"with the cause {state}, the outcome's odds move by factor "
            f"{float(factor)!r} overall")


def _load_env_file(path):
    """Load KEY=VALUE lines from an env file into os.environ (does not
    overwrite already-set vars; values are never printed)."""
    import os
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("graph")
    ap.add_argument("-o", "--out", default="llm_out",
                    help="output directory")
    ap.add_argument("--effort", choices=["low", "medium", "high"],
                    default="medium",
                    help="reasoning effort for every call whose kind has none "
                         "of its own (client.KIND_EFFORT). Default medium; low "
                         "cuts per-call latency substantially — judge "
                         "quality at low is unmeasured, A/B before "
                         "trusting")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="max parallel API calls per stage wave")
    ap.add_argument("--hypothesis", default=None,
                    help="(probability-flow 1.x documents) the variable id "
                         "under debate, when the document does not name "
                         "one in its `hypothesis` field")
    ap.add_argument("--negate-hypothesis", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="force the hypothesis's framing: --negate-hypothesis = "
                         "a negation containing 'not', --no-negate-hypothesis = "
                         "affirmative (the bank topic's hand-written "
                         "hypothesis_neg). Default: a 50/50 coin per run")
    ap.add_argument("--min-node-text-length", type=int, default=8,
                    metavar="N", help="minimum proposition length in words, "
                                      "as STATED to the model (default 8; "
                                      "enforcement allows slack below; "
                                      "0 disables)")
    ap.add_argument("--max-node-text-length", type=int, default=30,
                    metavar="N", help="maximum proposition length in words, "
                                      "as STATED to the model (default 30; "
                                      "enforcement allows slack above; "
                                      "0 disables)")
    ap.add_argument("--qc", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="blind QC gates with single-retry repair on the "
                         "decoration path (default on; deterministic "
                         "validators always run)")
    ap.add_argument("--models", default=None, metavar="JSON",
                    help="per-task model routing: a JSON dict mapping task "
                         "names (" + ", ".join((*TASK_KINDS, "default"))
                         + ") to \"provider/model\" specs, e.g. "
                         "'{\"coparent_gate\": \"anthropic/claude-sonnet-5\"}'"
                         ". Unlisted tasks use the main client. Ignored "
                         "under --mock and --batch.")
    ap.add_argument("--qc-rounds", type=qc_round_limits,
                    default=QC_ROUNDS_DEFAULT, metavar="R1,R2,R3",
                    help="repair-round caps of the three QC phases: the "
                         "stage-1 plan check's replans, the claim checks, the text "
                         "checks (default 3,3,3). Each phase judges, "
                         "repairs its findings by an edit plan (deferring "
                         "what waits on a changing text), and re-judges "
                         "what changed, up to its cap, plus one extra round "
                         "for deferred findings never attempted; 0 judges "
                         "and reports only. A single N means N,N,N.")
    ap.add_argument("--topic", default=None,
                    help="the debate: a topics.py topic id (required unless "
                         "--topic-file is given or a saved run resumes)")
    ap.add_argument("--model", default=None,
                    help=f"model id (default: {_DEF_MODEL}). Models without "
                         "adaptive thinking are called plainly.")
    ap.add_argument("--resume", action="store_true",
                    help="resume from <out>/decoration_checkpoint.json if "
                         "present and matching this graph: annotation, "
                         "reason pairs, and blurbs are reused; only missing "
                         "pieces regenerate (gates re-run). The checkpoint "
                         "is always written as a run progresses — stage "
                         "1's working state after every step, its topic "
                         "before annotation — so a crashed or rate-limited "
                         "run never plans twice and loses only judging")
    ap.add_argument("--topic-file", default=None, metavar="JSON",
                    help="skip stage 1: decorate with this debate and plan "
                         "— a topic JSON (a stage-1 replay's topic.json) or "
                         "a decoration checkpoint holding one. It must plan "
                         "exactly this graph's claims. Overrides --topic / "
                         "--seed")
    ap.add_argument("--mock", action="store_true",
                    help="offline oracle mock (no API key needed)")
    ap.add_argument("--log", dest="log_path", default=None,
                    help="write full inputs/outputs to this CSV (default: a "
                         "new <out>/api_log_<YYYYMMDD-HHMMSS>.csv per run)")
    ap.add_argument("--review", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="stage 3, the whole-graph review: per round, one "
                         "review of the whole decorated graph, its edits "
                         "(numbers first), then every check over the new "
                         "graph and a fresh final review; up to "
                         "--review-rounds rounds. Default off")
    ap.add_argument("--review-rounds", type=int, default=None,
                    help="at most this many review rounds (default 2)")
    ap.add_argument("--plan-fidelity", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="measure how far each claim drifted from its stage-1 "
                         "slot entry, once at the end of the claim phase (one "
                         "judgment per planned claim; reported, never "
                         "repaired). Default on")
    ap.add_argument("--qc-pass1-records", action="store_true",
                    help="keep every check's full first-judgment records in "
                         "qc_report.json's pass-1 (default: counts only)")
    ap.add_argument("--review-seed", type=int, default=0,
                    help="seed of the noise in the numbers a review band "
                         "shift sets (default 0)")
    ap.add_argument("--env-file", default=None,
                    help="load credentials (e.g. ANTHROPIC_API_KEY) from "
                         "this KEY=VALUE file before running")
    args = ap.parse_args()

    if args.env_file:
        _load_env_file(args.env_file)

    graph = json.loads(Path(args.graph).read_text())
    if args.mock:
        # the oracle mock's synthetic propositions ("claim node-X holds")
        # are deliberately terse — word bounds are for real models
        args.min_node_text_length = args.max_node_text_length = 0
    if causal_graph.detect_schema(graph) != causal_graph.SCHEMA_CAUSAL_GRAPH:
        raise SystemExit(f"{args.graph}: not a probability-flow causal-graph "
                         f"document (the 0.x graph formats are no longer "
                         f"supported)")
    bad = preflight_files([args.graph], args.hypothesis, documents_only=True)
    if bad:
        raise SystemExit(preflight_report(bad))
    seed_topic = None
    given = read_topic_file(args.topic_file) if args.topic_file else None
    if given is None and args.topic:
        from . import topics
        seed_topic = topics.get(args.topic)
    elif given is None and args.mock:
        seed_topic = MOCK_TOPIC
    if args.model is None:
        args.model = _DEF_MODEL
    run_ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = args.log_path or str(Path(args.out) / f"api_log_{run_ts}.csv")
    client = LLMClient(provider=_DEF_PROVIDER, model=args.model,
                       effort=args.effort, log_path=log_path,
                       mock=oracle_mock(graph) if args.mock else None)

    # per-task model routing (see client.ModelRouter)
    models = None
    if args.models:
        if args.mock:
            print("(--models ignored under --mock)", flush=True)
        else:
            models = json.loads(args.models)

    # flushing log so per-stage updates stream live (e.g. when backgrounded)
    def stream(m):
        print(m, flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = str(out / "decoration_checkpoint.json")

    res = run(client, graph, seed_topic=seed_topic,
              concurrency=args.concurrency,
              min_node_words=args.min_node_text_length or None,
              max_node_words=args.max_node_text_length or None,
              negate_hypothesis=args.negate_hypothesis,
              qc=args.qc, qc_rounds=args.qc_rounds,
              models=models,
              checkpoint_path=checkpoint_path, resume=args.resume,
              log=stream,
              hypothesis=args.hypothesis, topic=given,
              review=args.review, review_seed=args.review_seed,
              review_rounds=args.review_rounds,
              plan_fidelity=args.plan_fidelity,
              qc_pass1_records=args.qc_pass1_records)

    reviewed = res.get("review") is not None
    written_qc = []
    if res.get("qc") is not None:
        # with --review, the pipeline's own QC report; the review's record
        # and its summary are files of their own
        (out / "qc_report.json").write_text(json.dumps(
            res["qc_pre_review"] if reviewed else res["qc"], indent=2, default=str))
        written_qc = ["qc_report.json"]
    if res.get("document") is not None:
        # the decorated document (pf's writer), the main output; with
        # --review the reviewed graph is `reviewed-graph.json`, beside it
        (out / DOCUMENT_FILE).write_text(
            res["document_pre_review"] if reviewed else res["document"])
        written = [DOCUMENT_FILE, *written_qc]
        if reviewed:
            from . import review as review_mod
            for name, text in review_mod.output_files(
                    res["document"], res["review"], res.get("qc"),
                    res.get("review_markdown")).items():
                (out / name).write_text(text)
                written.append(name)
            # the outsider files' pictures (final-graph.png, final-viewer.html);
            # the review wrote final-graph.json and final-issues.json above
            from . import review_issues
            written += review_issues.write_final_pictures(
                out, title=out.name, log=lambda m: print(m, flush=True))
        try:
            causal_graph.render_png(res["document"], out / "causal-graph.png",
                                    title=out.name)
            written.append("causal-graph.png")
        except Exception as e:  # noqa: BLE001
            print(f"(causal-graph.png skipped: {e})", flush=True)
        try:
            from . import cg_viewer
            cg_viewer.write_viewer(res["document"],
                                   out / "viewer.html", title=out.name,
                                   qc_report=res.get("qc"))
            written.append("viewer.html")
        except Exception as e:  # noqa: BLE001
            print(f"viewer.html skipped: {e!r}", flush=True)
        if not reviewed and res.get("qc") is not None:
            # the outsider files; with --review the review writes its own
            from . import issues
            written += issues.write_final(out, res["document"], res["qc"],
                                          graph=out.name,
                                          log=lambda m: print(m, flush=True))
        u = res["usage"]
        print(f"\n=== DONE: decorated (causal-graph) | "
              f"{u['calls']} calls, {u['in']:,}+{u['out']:,} tok, "
              f"${u['cost']:.4f} ===", flush=True)
        print(f"Wrote {out}/: {', '.join(written)}")
        print(f"API log: {log_path}", flush=True)
    else:
        # a hand-built skeleton dict (no probability-flow document to
        # decorate): the enriched gold is the run's only record
        (out / "gold-graph.json").write_text(json.dumps(res["gold"], indent=2))
        print(f"Wrote {out}/: {', '.join(['gold-graph.json', *written_qc])}")
        print(f"API log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
