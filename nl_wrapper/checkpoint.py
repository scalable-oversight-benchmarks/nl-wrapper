"""The decoration checkpoint (crash / rate-limit survival):
`decoration_checkpoint.json`, its schema, its writer and reader, and the
rebuild of a finished run's `Decoration` from its folder (stage 3).

The checkpoint persists, atomically after every stage that changes them,
the generated texts (annotation, relations, blurbs, reports, gate and part
texts), the topic and hypothesis framing, and the checks' state: the
fingerprint each item was last judged on, each check phase's rounds and
the QC report so far. A resume regenerates only what is missing and
re-judges only what is not signed off against its current text
(`write_checkpoint`).
"""
import json
import os
from pathlib import Path
from typing import TypedDict

from . import calibration as C
from . import causal_graph, errors, pf_core
from . import layout as L


class PhaseRounds(TypedDict, total=False):
    """One check phase's progress (`Decoration.keep_phase`)."""
    done: int                 # rounds done
    records: list             # one record per round
    cap: int                  # the phase's round cap
    extra_used: bool          # whether the extra round was used
    ratchet: dict             # the repair memory (`stage2.Ratchet.dump`)
    planner: dict             # the edit planner's memory (attempts, changed,
                              # deferred_seen, deferred_last, passage_tried)


class CheckpointData(TypedDict):
    """`decoration_checkpoint.json` (version 2), as `write_checkpoint`
    writes it. Tuples inside `judged` and `report` are tagged
    `{"__t__": [...]}` so they round-trip."""
    version: int              # CHECKPOINT_VERSION
    stage: str                # the stage point it was written at
    judged: dict              # {check: [[item key, fingerprint, passed]]}: each
                              # item's last judgment (D-166)
    phase_rounds: dict        # {phase: PhaseRounds}
    report: dict              # the QC report so far
    topic: dict               # `schemas.Topic`, dumped
    negate_hypothesis: bool   # the hypothesis framing
    semantics: str            # the number semantics (calibration.SEMANTICS)
    claims: dict              # {claim: text}, the hypothesis excluded
    relations: dict           # {"s->t": relation text}
    blurbs: dict              # {claim: starting-credence text}
    evidence_texts: dict      # {claim: report fields}
    gate_texts: dict          # {"g|s->t": gate text fields}
    constituent_texts: dict   # {"part->whole": part text}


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
    """Each check's last judgments as JSON: {check: [[key, fp, passed]]}
    with tuples tagged so they round-trip (keys and fingerprints are
    tuples of text)."""
    return {check: [[_tuples_to_lists(k), _tuples_to_lists(fp), bool(ok)]
                    for k, (fp, ok) in items.items()]
            for check, items in (judged or {}).items()}


def judged_load(data, seen=None):
    """{check: {key: (fingerprint, passed)}} from a checkpoint's `judged`.
    A checkpoint written before D-166 kept two maps, the last passed
    fingerprint (`judged`) and the last judged one (`seen`): an item's last
    judgment is its `seen` entry, passed when the two agree. (Drop the old
    reading once no pre-D-166 run is resumed: task list §9.)"""
    out = {}
    for check, items in (data or {}).items():
        rows = {_lists_to_tuples(r[0]): r[1:] for r in items}
        if all(len(v) == 2 for v in rows.values()):
            out[check] = {k: (_lists_to_tuples(fp), bool(ok)) for k, (fp, ok) in rows.items()}
            continue
        signed = {k: _lists_to_tuples(v[0]) for k, v in rows.items()}
        last = {_lists_to_tuples(r[0]): _lists_to_tuples(r[1])
                for r in (seen or {}).get(check) or []}
        out[check] = {k: (fp, signed.get(k) == fp) for k, fp in last.items()}
        out[check].update({k: (fp, True) for k, fp in signed.items() if k not in last})
    return out


#: the checkpoint format; a checkpoint of another version never resumes # D-02
CHECKPOINT_VERSION = 2

#: the checkpoint's stage labels — the run's start and end points
#: (docs/ARCHITECTURE.md, the points): `stage<N>.<phase>.<event>`, a check
#: phase's rounds `round<k>`
STAGE1_END = "stage1.end"
ANNOTATED = "stage2.annotated"
GENERATED = "stage2.generated"

#: (a check phase's round labels: `stage2.point`)


def write_checkpoint(path, stage, topic, negate_hypothesis, annotations,
                      relations, blurbs, extras=None):
    """`annotations` is {claim: text} (the hypothesis excluded). `extras`:
    the 1.x text families — {"evidence_texts": {nid: {...}},
    "gate_texts": {(gate, source, target): {...}}, "constituent_texts":
    {(source, target): text}} — persisted so a resume regenerates only
    what is missing, like reasons and blurbs; plus `judged` (per check, the
    fingerprint each item was LAST judged on and whether it passed) and the
    QC `report` so far, persisted after every check so a resume re-judges
    only what is not yet signed off against its current text — a crash
    mid-stage-2 never costs the checks that already ran."""
    extras = extras or {}
    data = {"version": CHECKPOINT_VERSION, "stage": stage,
            "judged": _judged_dump(extras.get("judged")),
            "phase_rounds": extras.get("phase_rounds") or {},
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


def checkpoint_extras(ck):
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
            "judged": judged_load(ck.get("judged"), ck.get("seen")),
            "phase_rounds": ck.get("phase_rounds") or {},
            "report": _lists_to_tuples(ck.get("report") or {}),
            "stage": ck.get("stage")}


def load_checkpoint(path, graph, hyp_id):
    """The checkpoint, or None when absent/stale (a checkpoint of another
    format, or of a graph whose claims differ, never resumes — everything
    regenerates)."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):            # absent, or not JSON: no resume
        return None
    if data.get("version") != CHECKPOINT_VERSION:
        return None
    if data.get("stage") == STAGE1_END and not data.get("claims"):
        return data                   # stage 1 done: the topic resumes alone
    if set(data.get("claims") or {}) | {hyp_id} != {n["id"] for n in graph["nodes"]}:
        return None
    return data


class Checkpointer:
    """The decoration checkpoint of one run (`write_checkpoint`): the
    stage-1 result and the annotated claims it was made with (the same
    dict decoration repairs in place), saved after every stage that
    changes generated text; `on_point` is called with each saved stage."""

    def __init__(self, path, stage1, annotations, on_point=None):
        self.path, self.stage1, self.annotations = path, stage1, annotations
        self.on_point = on_point

    def save(self, stage, relations=None, blurbs=None, extras=None):
        write_checkpoint(self.path, stage, self.stage1.topic,
                          self.stage1.negate_hypothesis, self.annotations,
                          relations, blurbs, extras=extras)
        if self.on_point:
            self.on_point(stage)


def preload_from(ck, reason_seed, seed_gl):
    """What the claim phase preloads: a resumed checkpoint's texts and
    check state, or the relations the annotation calls wrote (with the
    glossary they were written against)."""
    if ck is not None and ck.get("claims"):
        return {"relations": {tuple(k.split("->", 1)): v
                              for k, v in (ck.get("relations") or {}).items()},
                "blurbs": dict(ck.get("blurbs") or {}),
                **checkpoint_extras(ck)}
    if reason_seed:
        return {"relations": dict(reason_seed), "blurbs": {},
                "relation_seed_glossary": seed_gl}
    return None



def rebuild_decoration(folder, client, *, workers=8, log=print, scratch=None):
    """Rebuild a finished run's Decoration from its folder (document +
    checkpoint), without touching the folder's own checkpoint: it is copied
    to `scratch` (default: the folder) as the review's checkpoint. Returns
    (decoration, document text, qc report)."""
    import shutil

    from .pipeline import prepare
    from .stage2 import Decoration
    folder = Path(folder)
    doc = (folder / L.DOCUMENT_FILE).read_text()
    loaded = causal_graph.load(doc)
    graph = causal_graph.skeleton(loaded, evidence_observed=causal_graph.EVIDENCE_OBSERVED)
    ck_src = folder / L.CHECKPOINT_FILE
    ck = Path(scratch or folder) / L.REVIEW_CHECKPOINT_FILE
    shutil.copyfile(ck_src, ck)
    hyp_id = pf_core.hypothesis_id(graph["nodes"])
    if load_checkpoint(str(ck), graph, hyp_id) is None:
        raise errors.InputError(f"{ck_src}: the checkpoint does not match this document")
    p = prepare(client, graph, checkpoint_path=str(ck), resume=True,
                concurrency=workers, log=log)
    pre = p.preload or {}
    d = Decoration(client, graph, p.stage1, p.annotations, workers, with_judges=True,
                   word_limits=p.word_limits, preload=pre, ckpt=None, log=log)
    d.relations = dict(pre.get("relations") or {})
    d.blurbs = dict(pre.get("blurbs") or {})
    d.evidence_texts = dict(pre.get("evidence_texts") or {})
    d.gate_texts = dict(pre.get("gate_texts") or {})
    d.constituent_texts = dict(pre.get("constituent_texts") or {})
    from . import contracts
    q = folder / L.QC_REPORT_FILE
    qc = contracts.check_stamp(json.loads(q.read_text()), contracts.QC_REPORT_FORMAT,
                               contracts.QC_REPORT_VERSION, q)
    return d, doc, qc
