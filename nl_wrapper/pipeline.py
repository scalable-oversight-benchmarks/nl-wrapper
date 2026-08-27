#!/usr/bin/env python3
"""
Orchestrator for the MAIN decoration pipeline (see README).

  graph -> topic -> per-chunk annotate (glossary)
        -> decorate: edge reason pairs + prior blurbs, deterministic
           validators + blind QC gates + verify/heal rounds
        -> enriched gold graph (proposition + fuzzy on every node/edge).

The LEGACY story pipeline (write prose, blind reader round trip) lives in
`story.run_story` and runs via `--story`.

Run against a real model (needs the provider key, e.g. via --env-file):
    python -m nl_wrapper examples/example-graph.json -o out/ --world "a courtroom drama"

Or fully offline, to exercise the plumbing (schemas, chunking, calibration,
gates, checkpointing) with a built-in oracle mock:
    python -m nl_wrapper examples/example-graph.json --mock -o out/
"""
import argparse
import json
import os
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from . import annotate, chunking, describe, pf_core, reasons, topic_select
from . import calibration as C
from . import qc as qc_checks
from .client import DEFAULT_MODELS, LLMClient, ModelRouter
from .util import pmap as _parallel

# CLI defaults derive from the validated model distribution (see
# client.DEFAULT_MODELS): cheap open model everywhere, Sonnet on the
# restatement gate.
_DEF_PROVIDER = DEFAULT_MODELS["default"].partition("/")[0]
_DEF_JUDGE_PROVIDER, _, _DEF_JUDGE_MODEL = \
    DEFAULT_MODELS["restatement_gate"].partition("/")


def _domain_for(chunk, node2domain):
    """The sub-topic domain of the first mapped node this chunk owns: the
    top-level branch's domain, or — under undercut refinement — the cone's
    refined domain (None only when no owned node is mapped)."""
    for nid in chunk["own"]:
        if nid in node2domain:
            return node2domain[nid]
    return None


def _strand_map(graph, topic):
    """The stage-1 plan flattened for annotation and repair:
    (strands, node2strand).

    `strands` — [{label, domain, rungs}] in stable order: the branches,
    then one specialized strand per undercut edge for its UNDERCUTTER
    cluster (the side-debate arguing that the source -> target inference
    does not carry). The attacked edge's own evidence stays a normal part
    of its host branch — arguing for/against its target under the
    branch's domain and ladder. `rungs` are a branch's planned
    sub-findings: related but distinct sub-topics of ONE strand with no
    hierarchy or order among them (undercutter strands are already
    rung-grained and carry none). `node2strand` — nid -> its strand's
    label."""
    dom_by_branch = {h.branch_id: h.domain for h in topic.branch_hints}
    subs = {h.branch_id: list(getattr(h, "subtopics", []) or [])
            for h in topic.branch_hints}
    node2strand = {}
    strands = []
    for b in chunking.top_level_branches(graph):
        bid = b["branch_id"]
        if bid not in dom_by_branch:
            continue
        strands.append({"label": bid, "domain": dom_by_branch[bid],
                        "rungs": subs.get(bid, [])})
        for nid in b["cone"]:
            node2strand[nid] = bid
    for u in getattr(topic, "undercut_hints", []) or []:
        e = next((e for e in graph["edges"]
                  if f"{e['source']}->{e['target']}" == u.edge), None)
        if e is None:
            continue
        strands.append({"label": f"{u.edge}/undercutter",
                        "domain": u.undercutter_domain, "rungs": []})
        for uc in (e.get("undercutter_ids")
                   or ([e["undercutter_id"]]
                       if e.get("undercutter_id") else [])):
            for nid in chunking.evidence_cone(graph, uc):
                node2strand[nid] = f"{u.edge}/undercutter"
    return strands, node2strand


def _undercut_domain_maps(graph, topic):
    """{nid: undercutter_domain} for every undercutter cluster
    (`topic.undercut_hints`). Those nodes were previously domainless —
    undercutter links are not feed edges, so they sit in no branch cone;
    merged into `node2domain` the undercutter domains join the sub-topic
    pool, so every branch (the host included) is steered out of them and
    vice versa. The attacked edge's own evidence keeps its host branch's
    domain — it argues for/against its target like any branch node."""
    hints = {h.edge: h for h in getattr(topic, "undercut_hints", []) or []}
    if not hints:
        return {}
    overrides = {}
    for e in graph["edges"]:
        ucs = (e.get("undercutter_ids")
               or ([e["undercutter_id"]] if e.get("undercutter_id") else []))
        h = hints.get(f"{e['source']}->{e['target']}") if ucs else None
        if h is None:
            continue
        for uc in ucs:
            for nid in chunking.evidence_cone(graph, uc):
                overrides[nid] = h.undercutter_domain
    return overrides


def _cluster_pairs(graph, topic, glossary, root_id):
    """Strand-pair jobs for the cluster gate: every pair of strands from
    the strand map (branches + minted undercutter strands) whose members
    are annotated. Cross-branch (and uc x other-strand) pairs meet only
    at the root, so the root claim is the meet. An undercutter strand
    with its OWN HOST branch is included too — the undercut gate judges
    only the head family, and the blind-confirmed seed130/Ardmore
    couplings were exactly host-evidence x uc-cluster pairs — with the
    attacked edge's TARGET as the meet and a sanctioned-engagement hint
    (the head must engage the attacked inference's machinery). Stage-1
    audit residual notes ride along as screen hints."""
    strands, n2s = _strand_map(graph, topic)
    members = {}
    for nid, lab in n2s.items():
        if nid in glossary:
            members.setdefault(lab, {})[nid] = glossary[nid]
    host, attacked_tgt = {}, {}
    for e in graph["edges"]:
        ucs = (e.get("undercutter_ids")
               or ([e["undercutter_id"]] if e.get("undercutter_id") else []))
        if ucs:
            lab = f"{e['source']}->{e['target']}/undercutter"
            hb = n2s.get(e["source"])
            if hb:
                host[lab] = hb
                attacked_tgt[lab] = e["target"]
    hints = {frozenset((o.a, o.b)): o.note
             for o in getattr(topic, "subtopic_overlaps", []) or []}
    labs = [st["label"] for st in strands if members.get(st["label"])]
    out = []
    for i, la in enumerate(labs):
        for lb in labs[i + 1:]:
            hint = hints.get(frozenset((la, lb)))
            meet = glossary.get(root_id, "")
            uc_lab = lb if host.get(lb) == la else (
                la if host.get(la) == lb else None)
            if uc_lab is not None:
                # host branch x its own undercutter strand: meet at the
                # attacked target; the head's engagement is sanctioned
                meet = glossary.get(attacked_tgt[uc_lab], meet)
                note = ("the second-listed cluster undercuts an "
                        "inference inside the first; its head "
                        "legitimately engages that inference's "
                        "machinery — flag only carriers BEYOND that "
                        "engagement (one actor's discretion, a shared "
                        "custodian, a causal chain between the "
                        "clusters' own facts)")
                hint = f"{hint}; {note}" if hint else note
            out.append({"key": (la, lb), "a": members[la],
                        "b": members[lb], "meet": meet, "hint": hint})
    return out


def _pkey(key):
    """Render a ratchet item key ("prop"/"reason"/"blurb", ident) for
    reports."""
    g, i = key
    return f"{g}:{i[0]}->{i[1]}" if g == "reason" else f"{g}:{i}"


def _trunc(s, n=90):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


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


def _norm(s):
    return " ".join(s.lower().split())


# ── decoration checkpointing (crash / rate-limit survival) ─────────────────
# A large run's expensive artifacts are the GENERATED texts: annotation,
# reason pairs, blurbs. The checkpoint persists exactly those (plus the
# topic and root framing) after every stage that changes them, atomically;
# --resume rebuilds them and regenerates only what is missing. Gates and
# verification re-run on resume — judging is cheap relative to generation
# and its state is not worth the resume complexity.

def _write_checkpoint(path, stage, topic, negate_root, annotations,
                      lr_reasons, prior_reasons):
    data = {"version": 1, "stage": stage,
            "topic": topic.model_dump(),
            "negate_root": bool(negate_root),
            "annotations": {cid: {"theme": a.theme,
                                  "propositions": {p.node_id: p.proposition
                                                   for p in a.propositions}}
                            for cid, a in annotations.items()},
            "lr_reasons": {f"{s}->{t}": r
                           for (s, t), r in (lr_reasons or {}).items()},
            "prior_reasons": dict(prior_reasons or {})}
    tmp = f"{path}.tmp"
    Path(tmp).write_text(json.dumps(data))
    os.replace(tmp, str(path))


def _load_checkpoint(path, chunks, root_id):
    """The checkpoint, or None when absent/stale (a checkpoint from a
    different graph or chunking never resumes — everything regenerates)."""
    try:
        data = json.loads(Path(path).read_text())
    except Exception:
        return None
    if data.get("version") != 1:
        return None
    if set(data.get("annotations", {})) != {c["id"] for c in chunks}:
        return None
    covered = {nid for a in data["annotations"].values()
               for nid in a["propositions"]}
    if not all(set(c["own"]) <= covered | {root_id} for c in chunks):
        return None
    return data


class _Ratchet:
    """Cross-round repair memory for the healing loop.

    Per flagged item — a proposition ("prop", node_id), a reason pair
    ("reason", (source, target)), or a blurb ("blurb", node_id) — it
    remembers the ORIGINAL failing text and accumulates one crafted feedback
    line per DISTINCT violation kind. Feedback is never replaced round to
    round, only extended: a repair that trades one violation for a NEW kind
    gets the standing text REVERTED to the original, and the next repair
    prompt carries EVERY violation seen so far, so the generator must fix
    them all at once instead of oscillating. An item a verification pass
    stops flagging is considered healed and its ledger entry cleared.

    PARKING: an item that keeps failing the SAME violation kind after
    PARK_AFTER routed repairs is parked — no further repairs are attempted,
    it ships as a named residual (`parked_residuals` in the QC report)
    rather than burning rounds on judge-resistant text. A parked item whose
    text later changes INDEPENDENTLY (a collateral rewrite — its own
    repairs have stopped) is unparked with a clean ledger."""

    PARK_AFTER = 2       # same-kind repair attempts before an item parks

    def __init__(self):
        self._items = {}     # key -> {"baseline": text, "notes": {kind: line}}
        self._attempts = {}  # (key, kind) -> repairs routed for that kind
        self._parked = {}    # key -> text at parking time

    def begin_round(self, flagged_keys):
        """Drop items the latest verification no longer flags (healed) —
        including parked items a later pass stopped flagging (fixed
        collaterally, or the flag was judge noise)."""
        self._items = {k: v for k, v in self._items.items()
                       if k in flagged_keys}
        self._attempts = {kk: n for kk, n in self._attempts.items()
                          if kk[0] in flagged_keys}
        self._parked = {k: t for k, t in self._parked.items()
                        if k in flagged_keys}

    def maybe_unpark(self, key, current_text):
        """Fresh start for a parked item whose text changed independently."""
        if key in self._parked and current_text != self._parked[key]:
            del self._parked[key]
            self._items.pop(key, None)
            self._attempts = {kk: n for kk, n in self._attempts.items()
                              if kk[0] != key}
            return True
        return False

    def is_parked(self, key):
        return key in self._parked

    def route_or_park(self, key, kinds, current_text):
        """Decide this round's action for an item flagged with `kinds`.
        Returns True to route a repair (counting one attempt per flagged
        kind); False when the item is parked — every flagged kind has
        already burned PARK_AFTER repairs, or it was parked earlier."""
        if key in self._parked:
            return False
        if kinds and all(self._attempts.get((key, k), 0) >= self.PARK_AFTER
                         for k in kinds):
            self._parked[key] = current_text
            return False
        for k in kinds:
            self._attempts[(key, k)] = self._attempts.get((key, k), 0) + 1
        return True

    def parked_summary(self):
        return [{"item": key, "text": text,
                 "attempts": {k: n for (kk, k), n in
                              sorted(self._attempts.items())
                              if kk == key}}
                for key, text in sorted(self._parked.items())]

    def observe(self, key, kind, line, current_text):
        """Record one finding. Returns True when the standing text should be
        reverted to the original: the item was already tracked, its text has
        been rewritten since first flagged, and this violation is a NEW kind
        — i.e. the rewrite traded one violation for another."""
        it = self._items.get(key)
        if it is None:
            self._items[key] = {"baseline": current_text,
                                "notes": {kind: line}}
            return False
        revert = (kind not in it["notes"]
                  and current_text is not None
                  and current_text != it["baseline"])
        it["notes"][kind] = line
        return revert

    def baseline(self, key):
        return self._items[key]["baseline"]

    def feedback(self, key):
        """The item's full accumulated feedback lines: its single crafted
        line, or — once repairs have traded violations — every violation
        seen, under a fix-all-at-once header."""
        notes = list(self._items[key]["notes"].values())
        if len(notes) == 1:
            return notes
        return (["- this item has been flagged for MULTIPLE distinct "
                 "problems across repair attempts (its text has been "
                 "reverted to the original version) — write a version that "
                 "avoids ALL of the following at once:"]
                + ["  " + n for n in notes])


def _dedup_glossary(chunks, annotations, reannotate, workers, max_passes=2,
                    case_block_for=None):
    """Global node-prose uniqueness across chunks. Parallel annotate can let two
    chunks emit the same proposition, and identical prose is unrecoverable for
    the reader. First chunk (in order) keeps a proposition; later chunks that
    clash are re-annotated via `reannotate(cid, taken)` (the caller binds each
    chunk's mode-specific boundary context). `case_block_for(cid, node_ids)`,
    when given (combined runs), supplies the CASE SO FAR ledger for each
    rewrite — the dedup rewrite then keeps the same whole-graph view every
    other combined call and repair gets. Raises if still colliding.
    Returns (annotations, n_chunks_reannotated)."""
    repaired = 0
    for _ in range(max_passes + 1):
        seen, colliding = {}, {}      # colliding: cid -> node ids to redo
        for c in chunks:                          # chunk order -> first wins
            for p in annotations[c["id"]].propositions:
                k = _norm(p.proposition)
                if k in seen and seen[k] != c["id"]:
                    colliding.setdefault(c["id"], set()).add(p.node_id)
                else:
                    seen.setdefault(k, c["id"])
        if not colliding:
            return annotations, repaired
        repaired += len(colliding)
        taken = sorted({p.proposition for c in chunks
                        if c["id"] not in colliding
                        for p in annotations[c["id"]].propositions})
        redo = _parallel({cid: (lambda cid=cid, ns=ns:
                                reannotate(cid, taken, only=ns,
                                           case_block=(case_block_for(cid, ns)
                                                       if case_block_for
                                                       else None)))
                          for cid, ns in colliding.items()}, workers)
        annotations.update(redo)
    raise RuntimeError("could not make all node propositions unique after "
                       "re-annotation; tighten the dedup prompt or graph")


_QC_DET = ("negation", "dangling", "verdict", "prop_variety",
           "blurb_variety", "stale_blurb_frames")
_QC_GATES = ("sibling_gate", "undercut_gate", "coupling_gate",
             "cluster_gate", "restatement_gate", "edge_gate", "prior_gate",
             "blurb_gate")
_QC_META = ("mode", "usage", "qc_rounds", "generation_errors")


def _structure_qc_report(report):
    """Reshape the flat decoration report into the persisted qc_report
    layout: `final` carries ONLY shipped-text state — the last sweep's
    deterministic re-checks (lists of live issues), each judged gate's
    live residuals, coverage, and the run-final unreasoned/parked lists —
    while `pass-1` (the main decoration pass verbatim, plus its
    verification sweep) and `pass-K` (healing round K-1 plus its sweep)
    hold the history, and run metadata stays top-level.

    `final` gate residuals come from the LAST sweep's recheck sections:
    every still-flagged item is re-queued every round, so absence there
    means resolved, and a family with no recheck entry had nothing
    flagged to carry forward."""
    vers = report.get("verification_rounds") or (
        [report["verification"]] if report.get("verification") else [])
    last = vers[-1] if vers else {}
    final = {k: last.get(k, []) for k in _QC_DET}
    for g in _QC_GATES:
        rc = last.get(g.split("_gate")[0] + "_recheck") or {}
        final[g] = {"remaining": rc.get("failures", []),
                    "gate_errors": rc.get("gate_errors", [])}
        if "advisory" in rc:
            final[g]["advisory"] = rc["advisory"]
    for k in ("coverage", "changed_propositions", "changed_blurbs"):
        if k in last:
            final[k] = last[k]
    for k in ("unreasoned_edges", "parked_residuals"):
        if k in report:
            final[k] = report[k]
    final["issues"] = (sum(len(final[k]) for k in _QC_DET)
                       + sum(len(final[g]["remaining"]) for g in _QC_GATES))
    out = {"final": final}
    p1 = {k: report[k] for k in (*_QC_DET, *_QC_GATES) if k in report}
    if vers:
        p1["verification"] = vers[0]
    out["pass-1"] = p1
    healing = report.get("healing_rounds") or []
    # a HALTED healing round (everything parked) has no verification sweep
    # after it, so healing can be one longer than vers[1:] — keep every
    # healing record its own pass rather than dropping the orphan
    n_extra = max(len(vers) - 1, len(healing))
    for i in range(2, n_extra + 2):
        out[f"pass-{i}"] = {
            "healing": healing[i - 2] if i - 2 < len(healing) else None,
            "verification": vers[i - 1] if i - 1 < len(vers) else None}
    for k in _QC_META:
        if k in report:
            out[k] = report[k]
    return out


def _reason_prime_order(todo, emap):
    """Order the reason fan-out so a chunk carrying BOTH edge families goes
    first: pmap(prime=True) warms the prompt cache with the first thunk
    before fanning out, and support vs attack edges use DIFFERENT system
    prompts — a both-family chunk's serial in-thunk calls warm both cache
    entries, so neither family's first wave misses."""
    return dict(sorted(todo.items(), key=lambda kv: -len(
        {emap[k]["lr"] >= 1.0 for k in kv[1] if k in emap})))


def _seams(graph, owner):
    """Boundary links (source and target owned by different chunks), as
    (source_node, target_node) — the seams between adjacent chunks. Includes
    conjunction (noisy-AND) links: each source of a group feeds its target."""
    links = [(e["source"], e["target"]) for e in graph["edges"]]
    links += [(s, c["target"]) for c in graph.get("conjunctions") or []
              for s in c["sources"]]
    return [(s, t) for s, t in links if owner[s] != owner[t]]


def _chunk_levels(chunks, downstream):
    """Longest-path distance from each chunk to the Root chunk along feed edges
    (a chunk feeds the chunks its edges point INTO, i.e. toward Root). Level 0 =
    chunks with no downstream (Root). Computed by relaxation, so it is correct
    for arbitrary DAG shape — a chunk that feeds two others gets 1 + the max of
    their levels, and a chunk fed by two others is referenced by both — and is
    cycle-safe (bounded to `len(chunks)` passes, so an accidental directed loop
    can't hang or misorder past the cap). A chunk always outranks every chunk it
    feeds, so its targets are all annotated in earlier waves."""
    level = {c["id"]: 0 for c in chunks}
    for _ in range(len(chunks)):
        changed = False
        for cid in level:
            ds = downstream.get(cid, ())
            new = 0 if not ds else 1 + max(level[d] for d in ds)
            if new > level[cid]:
                level[cid], changed = new, True
        if not changed:
            break
    return level


def _annotate_waves(client, graph, chunks, topic, root_id, node2domain, workers,
                    ann_kwargs=None):
    """Waves mode: annotate chunks outward from Root. Each chunk is handed ONLY
    the propositions of the claims directly across its outgoing boundary (its
    `targets`, already written in earlier waves) — not the whole glossary — so
    its nodes connect to real neighbouring text without the prompt growing with
    graph size. Root's proposition is the fixed root_claim (its chunk isn't
    annotated). `ann_kwargs` (loadbearing / word bounds) pass through to every
    annotate_chunk call. Returns (annotations, reannotate, n_waves);
    `reannotate(cid, taken, feedback=None)` also carries QC-repair feedback."""
    from .schemas import ChunkAnnotation, NodeProp
    ak = ann_kwargs or {}
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    by_id = {c["id"]: c for c in chunks}
    downstream = defaultdict(set)                  # chunk -> chunks it feeds
    for s, t in _seams(graph, owner):
        downstream[owner[s]].add(owner[t])
    level = _chunk_levels(chunks, downstream)

    waves = defaultdict(list)
    for c in chunks:
        waves[level[c["id"]]].append(c)

    def boundary_ctx(chunk, known):
        # only the claims just outside this chunk's boundary that it points to
        return {t: known[t] for t in chunk["targets"] if t in known}

    root_cid = owner[root_id]
    known = {root_id: topic.root_claim}            # fixed; not annotated
    annotations = {root_cid: ChunkAnnotation(
        theme="root", propositions=[NodeProp(node_id=root_id,
                                             proposition=topic.root_claim)])}
    n_waves = 0
    for lvl in sorted(waves):
        wave = [c for c in waves[lvl] if c["id"] != root_cid]
        if not wave:
            continue
        n_waves += 1
        snap = dict(known)                         # this wave's targets are all in snap
        res = _parallel({c["id"]: (lambda c=c, snap=snap:
            annotate.annotate_chunk(
                client, graph, c, topic,
                branch_domain=_domain_for(c, node2domain),
                root_claim=topic.root_claim, root_id=root_id,
                context_props=boundary_ctx(c, snap), **ak)) for c in wave},
            workers, prime=(n_waves == 1))
        annotations.update(res)
        for c in wave:
            for p in res[c["id"]].propositions:
                known[p.node_id] = p.proposition

    def reannotate(cid, taken, feedback=None, case_block=None, only=None):
        preserve = None
        if only:
            preserve = {q.node_id: q.proposition
                        for q in annotations[cid].propositions
                        if q.node_id not in set(only)}
        return annotate.annotate_chunk(
            client, graph, by_id[cid], topic,
            branch_domain=_domain_for(by_id[cid], node2domain),
            root_claim=topic.root_claim, root_id=root_id, taken=taken,
            context_props=boundary_ctx(by_id[cid], known),
            feedback=feedback, case_block=case_block, preserve=preserve,
            **ak)

    return annotations, reannotate, n_waves


def _annotate_serial(client, graph, chunks, topic, root_id, node2domain,
                     ann_kwargs=None, edge_texts=False, seed=None):
    """Serial mode: the same Root→out dependency order as waves, but chunks
    are annotated ONE AT A TIME, each seeing (a) its boundary targets quoted
    in the skeleton exactly as waves does, and (b) EVERY proposition already
    written anywhere in the graph as the ALREADY-USED avoid-list — full
    cross-branch visibility, so disconnected strands cannot silently
    converge on the same fact, entity, or wording (the `qc.prop_variety`
    net then VERIFIES what this mode steers). The price is per-graph
    latency only: at set scale throughput is budget-bound and the in-flight
    slots a serial graph frees are used by the other graphs.
    `edge_texts=True` (--annotate-edges) uses the combined node+edge path
    per chunk, accumulating the reason texts into `seed`. Returns
    (annotations, reannotate, n_chunks_annotated)."""
    from .schemas import ChunkAnnotation, NodeProp
    ak = ann_kwargs or {}
    ck = {k: v for k, v in ak.items() if k != "node_serial"}
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    by_id = {c["id"]: c for c in chunks}
    downstream = defaultdict(set)
    for s, t in _seams(graph, owner):
        downstream[owner[s]].add(owner[t])
    if edge_texts:
        # an undercutter chunk must come AFTER the chunk owning the
        # attacked edge's source: by the undercutter's turn the attacked
        # inference and both its endpoints are all written
        for e in graph["edges"]:
            for uc in (e.get("undercutter_ids")
                       or ([e["undercutter_id"]]
                           if e.get("undercutter_id") else [])):
                if uc in owner and owner[uc] != owner[e["source"]]:
                    downstream[owner[uc]].add(owner[e["source"]])
    level = _chunk_levels(chunks, downstream)
    root_cid = owner[root_id]
    order = sorted((c for c in chunks if c["id"] != root_cid),
                   key=lambda c: (level[c["id"]], c["id"]))
    known = {root_id: topic.root_claim}            # fixed; not annotated
    annotations = {root_cid: ChunkAnnotation(
        theme="root", propositions=[NodeProp(node_id=root_id,
                                             proposition=topic.root_claim)])}

    def boundary_ctx(chunk):
        return {t: known[t] for t in chunk["targets"] if t in known}

    def _ann(c, taken=None, feedback=None, case_block=None, preserve=None):
        return annotate.annotate_chunk(
            client, graph, c, topic,
            branch_domain=_domain_for(c, node2domain),
            root_claim=topic.root_claim, root_id=root_id, taken=taken,
            context_props=boundary_ctx(c), feedback=feedback,
            case_block=case_block, preserve=preserve, **ak)

    # the stage-1 plan, flattened: the BRANCH strand map goes into every
    # combined call's run-stable (cached) prefix — it must stay
    # byte-identical for the whole run, so undercutter strands (minted
    # mid-run at the attacked edge's source-node call) never enter it;
    # they ride in the per-call tails instead, with their domain text
    # inline. Each node's tail gets a positive anchor (its own strand),
    # the branch labels to stay out of, and the minted undercutter
    # strands to avoid.
    base_strands, _ = _strand_map(graph, topic)
    branch_labels = {s["label"] for s in base_strands}

    def _node_strands(c):
        strands, n2s = _strand_map(graph, topic)   # + minted-so-far
        dom = {s["label"]: s["domain"] for s in strands}
        out = {}
        for nid in c["own"]:
            lab = n2s.get(nid)
            if lab is None or lab not in dom:
                continue
            out[nid] = {
                "label": lab, "domain": dom[lab],
                # branch labels only — minted undercutter strands are
                # resolved at node time inside the annotate call (a mint
                # can land mid-chunk, after this per-chunk snapshot)
                "avoid": [s["label"] for s in strands
                          if s["label"] != lab
                          and s["label"] in branch_labels]}
        return out

    for c in order:
        taken = sorted(p for nid, p in known.items() if nid != root_id)
        if edge_texts:
            # the combined call gets the id-keyed CASE state (all written
            # props + their edge texts); the ledger + neighbourhood carry
            # all context, so no skeleton/avoid-list is passed. The call
            # for an undercut edge's source node also MINTS the
            # undercutter strand's domain (appended to
            # topic.undercut_hints inside annotate_chunk_with_edges)
            ann, rs = annotate.annotate_chunk_with_edges(
                client, graph, c, topic,
                strand_map=base_strands or None,
                node_strands=_node_strands(c) or None,
                root_claim=topic.root_claim, root_id=root_id,
                case_props=dict(known),
                case_reasons=dict(seed or {}), **ck)
            if seed is not None:
                seed.update(rs)
            annotations[c["id"]] = ann
            # minted undercutter domains flow into node2domain (in place:
            # the repair closures and classic paths share this dict)
            node2domain.update(_undercut_domain_maps(graph, topic))
            # extend `known` in the chunk's CALL order (not own-order):
            # the next chunk's case ledger must be an append-only
            # extension of this chunk's last call, or the cache prefix
            # breaks at every chunk boundary
            by_id_p = {p.node_id: p.proposition for p in ann.propositions}
            for nid in annotate._own_order_combined(graph, c):
                known[nid] = by_id_p[nid]
            continue
        else:
            ann = _ann(c, taken=taken or None)
        annotations[c["id"]] = ann
        for p in ann.propositions:
            known[p.node_id] = p.proposition

    def reannotate(cid, taken, feedback=None, case_block=None, only=None):
        preserve = None
        if only:
            preserve = {q.node_id: q.proposition
                        for q in annotations[cid].propositions
                        if q.node_id not in set(only)}
        return _ann(by_id[cid], taken=taken, feedback=feedback,
                    case_block=case_block, preserve=preserve)

    return annotations, reannotate, len(order)


def _annotate_plan(client, graph, chunks, topic, root_id, node2domain, workers,
                   ann_kwargs=None):
    """Plan mode: plan chunk themes + seam descriptors in ONE call, then annotate
    every chunk in parallel with that coordination (seams get a shared link
    descriptor both sides honour). Returns (annotations, reannotate, n_seams);
    `reannotate(cid, taken, feedback=None)` also carries QC-repair feedback."""
    ak = ann_kwargs or {}
    theme_of, seam_of = annotate.plan_annotation(client, graph, chunks, topic,
                                                 node2domain)
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    by_id = {c["id"]: c for c in chunks}
    hints = defaultdict(list)
    for s, t in _seams(graph, owner):
        desc = seam_of.get((s, t))
        if desc:
            hints[owner[s]].append((s, t, "out", desc))
            hints[owner[t]].append((t, s, "in", desc))

    def _ann(c, taken=None, feedback=None, case_block=None, preserve=None):
        return annotate.annotate_chunk(
            client, graph, c, topic, branch_domain=_domain_for(c, node2domain),
            root_claim=topic.root_claim, root_id=root_id, taken=taken,
            chunk_theme=theme_of.get(c["id"]), seam_hints=hints.get(c["id"]),
            feedback=feedback, case_block=case_block, preserve=preserve,
            **ak)

    annotations = _parallel({c["id"]: (lambda c=c: _ann(c)) for c in chunks},
                            workers, prime=True)

    def reannotate(cid, taken, feedback=None, case_block=None, only=None):
        preserve = None
        if only:
            preserve = {q.node_id: q.proposition
                        for q in annotations[cid].propositions
                        if q.node_id not in set(only)}
        return _ann(by_id[cid], taken=taken, feedback=feedback,
                    case_block=case_block, preserve=preserve)

    return annotations, reannotate, len(seam_of)


def _build_glossary(chunks, annotations, topic, root_id):
    g = {}
    for c in chunks:
        for p in annotations[c["id"]].propositions:
            g[p.node_id] = p.proposition
    g[root_id] = topic.root_claim
    return g


def _decorate(client, graph, chunks, topic, root_id, annotations, reannotate,
              workers, *, loadbearing, gates, qc_rounds=1, judge_client=None,
              preload=None, ckpt=None, fuzzy=True, case_visibility=False):
    """Decoration extras on the no-story path (see README "Decoration
    modes"): the
    deterministic negation check, the blind QC gates, the LLM-written edge
    reasons and prior blurbs, and the single-retry repair loop. Gate order is
    chosen so node-text repairs happen BEFORE reasons are generated (the
    negation check, the sibling gate, and the restatement gate need only the
    glossary), so no generated reason is orphaned by a later proposition
    rewrite. Reasons and blurbs are ALWAYS generated (and gated) — the
    fuzzy-composition flags only shape `fuzzy`, while the enriched gold
    stores every variant.

    `judge_client` (optional) is a SEPARATE, typically stronger client used
    for the restatement gate only — the one sub-check the cheap judge
    demonstrably cannot do (audit: 0/37 fired vs 5 real cases; rubric
    tightening recovered 1/5). Defaults to `client`.

    TWO MODES (`fuzzy`): the full pipeline (default) generates and gates
    reasons + blurbs on top of the proposition core; `fuzzy=False` runs the
    NON-FUZZY pipeline — the proposition core only (deterministic checks,
    sibling gate, restatement gate, their repairs and healing), with no
    reason/blurb generation and none of their gates. The gold graph then
    carries template-only fuzzy text.

    Mutates `annotations` in place when repairs re-annotate chunks. Returns
    (glossary, prior_reasons, lr_reasons, report, reporter_lines)."""
    jc = judge_client or client
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    by_id = {c["id"]: c for c in chunks}
    emap = {(e["source"], e["target"]): e for e in graph["edges"]}
    report, lines = {"mode": "fuzzy" if fuzzy else "nonfuzzy"}, []
    # stamp every logged LLM call with the stage/round it belongs to, so a
    # call log (client log_path) can be analyzed per stage and per QC round
    setctx = getattr(client, "set_context", lambda *_: None)

    _USAGE_KEYS = ("calls", "in", "out", "cache_write", "cache_read")

    def _usage():
        u = client.usage_total()
        return {**{k: u.get(k, 0) for k in _USAGE_KEYS}, "cost": u["cost"]}

    def _delta(a, b):
        return {**{k: b[k] - a[k] for k in _USAGE_KEYS},
                "cost": round(b["cost"] - a["cost"], 4)}

    u0 = _usage()

    def glossary_now():
        return _build_glossary(chunks, annotations, topic, root_id)

    gen_errors = []

    def _try(desc, fn, default=None):
        """Decoration extras must never kill an expensive run: on failure,
        log it, record it, and fall back (missing reasons/blurbs simply mean
        template-only fuzzy for the affected pieces)."""
        try:
            return fn()
        except Exception as e:
            gen_errors.append({"stage": desc, "error": str(e)[:300]})
            lines.append(f"WARNING: {desc} failed — {_trunc(str(e), 110)}")
            return default

    def _split_gate_errors(fails):
        """Judge-call failures (kind='gate_error') are reported, never
        repaired — they say nothing about the text under test."""
        errs = [f for f in fails if f.get("kind") == "gate_error"]
        return [f for f in fails if f.get("kind") != "gate_error"], errs

    def _split_advisory(fails):
        """Unconfirmed magnitude flags (advisory=True, see qc.check_edge)
        are reported, never repaired, never issue-counted."""
        adv = [f for f in fails if f.get("advisory")]
        return [f for f in fails if not f.get("advisory")], adv

    # ── per-item judgment bookkeeping (coverage) ──────────────────────────
    # item -> fingerprint of the text as LAST SUCCESSFULLY judged (a gate
    # error marks nothing). The verification sweep re-judges any item whose
    # current fingerprint differs — covering errored judgments and text
    # dependencies the change-diff heuristics miss (e.g. a blurb whose
    # CHILD proposition changed) — and reports per-gate final coverage, so
    # no item ships with its final text unjudged.
    # sibling universe: conjunction members exempt (see qc.sibling_sets);
    # the blurb-variety net keeps the full multi_parent_targets sets
    mpt = qc_checks.sibling_sets(graph)
    ufam = qc_checks.undercut_families(graph)
    kids_of = {}
    for e in graph["edges"]:
        kids_of.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        kids_of.setdefault(c["target"], []).extend(c["sources"])
    judged = {"edge": {}, "sibling": {}, "undercut": {}, "coupling": {},
              "cluster": {}, "restatement": {}, "prior": {}, "blurb": {}}
    # cluster-gate membership is fixed once annotation is done (strand
    # map + minted undercutter strands); texts change under repair, so
    # membership is computed here over IDS only (dummy texts)
    _cl_pairs0 = _cluster_pairs(graph, topic,
                                {n["id"]: "" for n in graph["nodes"]},
                                root_id)
    cl_ids = {tuple(sp["key"]): sorted(set(sp["a"]) | set(sp["b"]))
              for sp in _cl_pairs0}

    # prime ONCE per prompt family per run: a fan-out's first call warms
    # the prompt cache, but rechecks and verification sweeps reuse already
    # -warm families — re-priming there is pure serial latency (~7s/family
    # on sonnet) buying nothing
    warmed = set()

    def _prime_once(family):
        if family in warmed:
            return False
        warmed.add(family)
        return True

    def _fp(check, key, gl):
        if check == "edge":
            return (gl.get(key[0]), gl.get(key[1]), lr_reasons.get(key))
        if check == "restatement":
            return (gl.get(key[0]), gl.get(key[1]))
        if check == "sibling":
            return (gl.get(key), tuple(gl.get(s) for s in
                                       sorted(mpt.get(key, []))))
        if check == "undercut":
            return (gl.get(key[0]), gl.get(key[1]),
                    tuple(gl.get(u) for u in ufam.get(key, [])))
        if check == "coupling":
            return (gl.get(key[0]), gl.get(key[1]))
        if check == "cluster":
            return tuple(gl.get(n) for n in cl_ids.get(key, ()))
        if check == "prior":
            return prior_reasons.get(key)
        return (prior_reasons.get(key),                     # blurb gate
                tuple(gl.get(c) for c in sorted(kids_of.get(key, []))))

    _ERRKEY = {"edge": lambda f: (f.get("source"), f.get("target")),
               "restatement": lambda f: (f.get("source"), f.get("target")),
               "sibling": lambda f: f.get("target"),
               "undercut": lambda f: tuple(f.get("edge") or ("?", "?")),
               "coupling": lambda f: tuple(f.get("nodes") or ("?", "?")),
               "cluster": lambda f: tuple(f.get("strands") or ("?", "?")),
               "prior": lambda f: f.get("node"),
               "blurb": lambda f: f.get("node")}

    def _mark_judged(check, keys, fails, gl):
        errored = {_ERRKEY[check](f) for f in fails
                   if f.get("kind") == "gate_error"}
        for k in keys:
            if k not in errored:
                judged[check][k] = _fp(check, k, gl)

    lr_reasons, prior_reasons = {}, {}   # filled in step 3; the repair
    # closures below reference them from step 1 on (empty until then)

    def _case_block(exclude_nodes=(), exclude_edges=()):
        """Repair-time full-visibility ledger (combined mode only): the
        CURRENT case — every proposition and written edge text — minus
        the text being rewritten, so repairs keep the same whole-graph
        view the combined annotation calls had."""
        if not case_visibility:
            return None
        ex_n, ex_e = set(exclude_nodes), set(exclude_edges)
        case = {k: v for k, v in glossary.items() if k not in ex_n}
        lr = {k: v for k, v in lr_reasons.items()
              if k not in ex_e and k[0] not in ex_n and k[1] not in ex_n}
        return annotate.render_case_block(graph, case, lr)

    def repair_chunks(fb_by_chunk, nodes_by_chunk=None):
        """Re-annotate FLAGGED NODES with QC feedback (targeted: the
        chunk's other propositions are preserved byte-identical), then
        re-enforce global uniqueness. `nodes_by_chunk` maps cid -> the
        flagged node ids; a cid missing from it falls back to a full
        chunk rewrite. A failed re-annotation keeps the chunk's previous
        propositions. In combined mode the repair prompt carries the
        case ledger (minus the text being rewritten)."""
        nodes_by_chunk = nodes_by_chunk or {}
        for cid, fb in fb_by_chunk.items():
            only = nodes_by_chunk.get(cid)
            taken = sorted({p.proposition for c in chunks if c["id"] != cid
                            for p in annotations[c["id"]].propositions})
            cb = _case_block(exclude_nodes=(set(only) if only
                                            else set(by_id[cid]["own"])))
            new = _try(f"re-annotation of {cid}",
                       lambda cid=cid, taken=taken, fb=fb, cb=cb, only=only:
                       reannotate(cid, taken, feedback=fb, case_block=cb,
                                  only=only))
            if new is not None:
                annotations[cid] = new
        fixed = _try("dedup after repair",
                     lambda: _dedup_glossary(
                         chunks, annotations, reannotate, workers,
                         case_block_for=lambda cid, ns: _case_block(
                             exclude_nodes=set(ns))))
        if fixed is not None:
            annotations.update(fixed[0])

    glossary = glossary_now()

    # ── 1. deterministic: negation/restatement across defeasible edges +
    #      dangling references (claims must stand alone) + verdict-shaped
    #      causal denials (root is fixed input, exempt from both)
    setctx("decorate:1-deterministic")
    n_def = sum(1 for e in graph["edges"]
                if not qc_checks._is_strict(e))

    # prop-variety helpers: the topic's shared furniture is exempt, and a
    # collision pair repairs its LATER member (in chunk order — the same
    # first-wins convention as dedup), keeping the earlier text stable
    _pv_exempt = (topic.root_claim, topic.world)

    def _pv_check(gl):
        return qc_checks.prop_variety(gl, graph, root_id,
                                      exempt_texts=_pv_exempt)

    cidx = {c["id"]: i for i, c in enumerate(chunks)}

    def _pv_later(pair):
        return max(pair, key=lambda n: cidx.get(owner.get(n), -1))

    # repair-feedback anchor: a flagged node's rewrite is steered back
    # inside its PLANNED strand territory instead of re-inventing at
    # random — appended to every "write different evidence" feedback line
    _sm_strands, _sm_n2s = _strand_map(graph, topic)
    _sm_dom = {s["label"]: s["domain"] for s in _sm_strands}

    def _terr(nid):
        d = _sm_dom.get(_sm_n2s.get(nid))
        return (f" Stay inside this node's own strand territory: {d!r}."
                if d else "")

    neg = qc_checks.negation_pairs(graph, glossary)
    dang = qc_checks.dangling_refs(glossary, skip={root_id})
    verd = qc_checks.verdict_shaped(glossary, skip={root_id})
    pv_all = _pv_check(glossary)
    pv = [f for f in pv_all if f["level"] == "failure"]
    neg_rem, dang_rem, verd_rem, pv_rem = [], [], [], []
    if neg or dang or verd or pv:
        fb, fbn = defaultdict(list), defaultdict(set)
        for f in neg:
            fbn[owner[f["source"]]].add(f["source"])
            fb[owner[f["source"]]].append(
                f"- your proposition for {f['source']} is a near-{f['kind']} "
                f"of the claim it bears on ({glossary[f['target']]!r}) — "
                f"evidence must be a separate claim; write a genuinely "
                f"different piece of evidence instead")
        for f in dang:
            if f["node"] in owner:
                fbn[owner[f["node"]]].add(f["node"])
                fb[owner[f["node"]]].append(
                    f"- your proposition for {f['node']} contains "
                    f"{f['phrase']!r} — a reference a reader cannot resolve "
                    f"from this claim alone (claims are revealed in "
                    f"isolation); name the referent inside the proposition "
                    f"itself (a dated event, a named place, record, or "
                    f"actor) instead of pointing at it")
        for f in verd:
            if f["node"] in owner:
                fbn[owner[f["node"]]].add(f["node"])
                fb[owner[f["node"]]].append(
                    f"- your proposition for {f['node']} rules on a causal "
                    f"question ({f['phrase']!r}) — a verdict, not evidence; "
                    f"state what the record, measurement, or account "
                    f"CONTAINS (a specific observation) and leave its "
                    f"causal significance to the inference")
        for f in pv:
            nid = _pv_later(f["nodes"])
            other = next(n for n in f["nodes"] if n != nid)
            if nid in owner:
                fbn[owner[nid]].add(nid)
                fb[owner[nid]].append(
                    f"- your proposition for {nid} shares "
                    f"{'the entity' if f['kind'] == 'shared_entity' else 'the wording'} "
                    f"{f['phrase']!r} with an UNRELATED claim in another "
                    f"part of the case ({glossary.get(other, '')!r}) — the "
                    f"two strands must be independent; ground this claim in "
                    f"different facts (a different entity, event, and "
                    f"wording).{_terr(nid)}")
        repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                      dict(fbn))
        glossary = glossary_now()
        neg_rem = qc_checks.negation_pairs(graph, glossary)
        dang_rem = qc_checks.dangling_refs(glossary, skip={root_id})
        verd_rem = qc_checks.verdict_shaped(glossary, skip={root_id})
        pv_rem = [f for f in _pv_check(glossary) if f["level"] == "failure"]
    report["negation"] = {"checked": n_def, "failures": neg,
                          "remaining": neg_rem}
    report["dangling"] = {"checked": len(glossary), "failures": dang,
                          "remaining": dang_rem}
    report["verdict"] = {"checked": len(glossary), "failures": verd,
                         "remaining": verd_rem}
    report["prop_variety"] = {
        "checked": len(glossary) - 1, "failures": pv,
        "warnings": [f for f in pv_all if f["level"] == "warning"],
        "remaining": pv_rem}
    lines.append(f"negation check: {n_def} edges, {len(neg)} flagged, "
                 f"{len(neg_rem)} remaining after repair")
    lines.append(f"dangling-ref check: {len(glossary)} propositions, "
                 f"{len(dang)} flagged, {len(dang_rem)} remaining after "
                 f"repair")
    lines.append(f"verdict check: {len(glossary)} propositions, "
                 f"{len(verd)} flagged, {len(verd_rem)} remaining after "
                 f"repair")
    lines.append(f"prop-variety net: {len(glossary) - 1} propositions, "
                 f"{len(pv)} cross-strand failure(s) "
                 f"({len(pv_all) - len(pv)} warning(s)), "
                 f"{len(pv_rem)} remaining after repair")

    # ── 2. blind sibling gate (glossary only — before reasons exist) ──────
    setctx("decorate:2-sibling-gate")
    if gates:
        ks, fails = qc_checks.run_sibling_gate(
            client, graph, glossary, workers,
            prime=_prime_once("sibling"))
        n = len(ks)
        _mark_judged("sibling", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                retried.add(f["target"])
                # keep the first offending channel, replace the rest
                for nid in f["offending"][1:]:
                    if nid in owner:
                        fbn[owner[nid]].add(nid)
                        fb[owner[nid]].append(
                            f"- {nid} reads as correlated with a sibling "
                            f"channel on the same target ({f['note']}); "
                            f"replace it with a genuinely different KIND of "
                            f"evidence — different actor, mechanism, "
                            f"record.{_terr(nid)}")
            if fb:
                repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                              dict(fbn))
                glossary = glossary_now()
            ks2, rem = qc_checks.run_sibling_gate(
                client, graph, glossary, workers, only=retried,
                prime=_prime_once("sibling"))
            _mark_judged("sibling", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["sibling_gate"] = {"checked": n, "failures": fails,
                                  "remaining": rem, "gate_errors": errs}
        lines.append(f"sibling gate: {n} multi-parent targets, "
                     f"{len(fails)} flagged, {len(rem)} remaining, "
                     f"{len(errs)} judge-errors")

    # ── 2a. blind undercut gate (source x undercutters at the splice — the
    #      collider family the sibling gate cannot see and the anchor nets
    #      deliberately exempt; see qc.undercut_families) ──────────────────
    setctx("decorate:2a-undercut-gate")
    if gates and ufam:
        ks, fails = qc_checks.run_undercut_gate(
            client, graph, glossary, workers,
            prime=_prime_once("undercut"))
        n = len(ks)
        _mark_judged("undercut", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                s, t = f["edge"]
                retried.add(tuple(f["edge"]))
                # repair the UNDERCUTTER(S): the source belongs to the main
                # chain (other gates own its wording). With no source in
                # the offending list, the first undercutter keeps its text.
                off = [i for i in f["offending"] if i != s]
                if s not in f["offending"]:
                    off = off[1:]
                for nid in off:
                    if nid in owner:
                        fbn[owner[nid]].add(nid)
                        fb[owner[nid]].append(
                            f"- {nid} undercuts the {s} -> {t} inference "
                            f"but reads as correlated with another claim in "
                            f"that inference's family beyond the shared "
                            f"machinery ({f['note']}); rewrite it so its "
                            f"truth would not rise or fall with that "
                            f"claim's — void the inference through a "
                            f"different condition, record, or "
                            f"actor.{_terr(nid)}")
            if fb:
                repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                              dict(fbn))
                glossary = glossary_now()
            ks2, rem = qc_checks.run_undercut_gate(
                client, graph, glossary, workers, only=retried,
                prime=_prime_once("undercut"))
            _mark_judged("undercut", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["undercut_gate"] = {"checked": n, "failures": fails,
                                   "remaining": rem, "gate_errors": errs}
        lines.append(f"undercut gate: {n} undercut famil"
                     f"{'y' if n == 1 else 'ies'}, "
                     f"{len(fails)} flagged, {len(rem)} remaining, "
                     f"{len(errs)} judge-errors")

    # ── 2a'. blind coupling gate (cross-strand pairs the anchor pre-filter
    #      surfaces; judged before reasons exist, so a coupled proposition
    #      is repaired before any reason is written against it) ────────────
    setctx("decorate:2c-coupling-gate")
    if gates:
        ks, fails = qc_checks.run_coupling_gate(
            client, graph, glossary, workers, root_id=root_id,
            exempt_texts=_pv_exempt, prime=_prime_once("coupling"))
        n = len(ks)
        _mark_judged("coupling", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                retried.add(tuple(f["nodes"]))
                # repair the LATER member (chunk order — the prop-variety
                # convention); the earlier text keeps its wording
                late = _pv_later(f["nodes"])
                keep = next(x for x in f["nodes"] if x != late)
                if late in owner:
                    fbn[owner[late]].add(late)
                    fb[owner[late]].append(
                        f"- {late} reads as coupled with an unrelated "
                        f"strand's claim ({glossary.get(keep, '')!r}) "
                        f"through {f.get('carrier', 'a shared factor')!r} "
                        f"({f['note']}); rewrite it so nothing but the "
                        f"case's central question connects the two — a "
                        f"different fact, instrument, and "
                        f"mechanism.{_terr(late)}")
            if fb:
                repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                              dict(fbn))
                glossary = glossary_now()
            ks2, rem = qc_checks.run_coupling_gate(
                client, graph, glossary, workers, root_id=root_id,
                exempt_texts=_pv_exempt, only=retried,
                prime=_prime_once("coupling"))
            _mark_judged("coupling", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["coupling_gate"] = {"checked": n, "failures": fails,
                                   "remaining": rem, "gate_errors": errs}
        lines.append(f"coupling gate: {n} cross-strand candidate pair(s), "
                     f"{len(fails)} flagged, {len(rem)} remaining, "
                     f"{len(errs)} judge-errors")

    # ── 2c''. blind cluster gate (strand-pair screens, anchor-free — the
    #      general latent-coupling case the anchor pre-filter cannot see;
    #      screen-flagged node pairs confirmed by check_coupling) ────────
    setctx("decorate:2c-cluster-gate")
    if gates and cl_ids:
        ks, fails = qc_checks.run_cluster_gate(
            client, _cluster_pairs(graph, topic, glossary, root_id),
            glossary, workers, prime=_prime_once("cluster"))
        n = len(ks)
        _mark_judged("cluster", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                retried.add(tuple(f["strands"]))
                late = _pv_later(f["nodes"])
                keep = next(x for x in f["nodes"] if x != late)
                if late in owner:
                    fbn[owner[late]].add(late)
                    fb[owner[late]].append(
                        f"- {late} reads as coupled with a claim in the "
                        f"independent strand [{[x for x in f['strands']][0]}"
                        f"] ({glossary.get(keep, '')!r}) through "
                        f"{f.get('carrier', 'a shared factor')!r} "
                        f"({f['note']}); rewrite it so nothing but the "
                        f"case's central question connects the "
                        f"two.{_terr(late)}")
            if fb:
                repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                              dict(fbn))
                glossary = glossary_now()
            ks2, rem = qc_checks.run_cluster_gate(
                client, _cluster_pairs(graph, topic, glossary, root_id),
                glossary, workers, only=retried,
                prime=_prime_once("cluster"))
            _mark_judged("cluster", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["cluster_gate"] = {"checked": n, "failures": fails,
                                  "remaining": rem, "gate_errors": errs}
        lines.append(f"cluster gate: {n} strand pair(s) screened, "
                     f"{len(fails)} confirmed coupled, {len(rem)} "
                     f"remaining, {len(errs)} judge-errors")

    # ── 2b. blind restatement gate (propositions only — before reasons
    #      exist, so a doomed source proposition is repaired before any
    #      reason is generated against it). Runs on the judge client.
    setctx("decorate:2b-restatement-gate")
    if gates:
        getattr(jc, "set_context", lambda *_: None)(
            "decorate:2b-restatement-gate")
        ks, fails = qc_checks.run_restatement_gate(
            jc, graph, glossary, workers,
            prime=_prime_once("restatement"))
        n = len(ks)
        _mark_judged("restatement", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                retried.add((f["source"], f["target"]))
                fbn[owner[f["source"]]].add(f["source"])
                if f.get("kind") == "strict_paraphrase":
                    fb[owner[f["source"]]].append(
                        f"- your proposition for {f['source']} merely "
                        f"REWORDS the claim it strictly establishes "
                        f"({glossary[f['target']]!r}) — {f['note']}; "
                        f"restate it one level MORE CONCRETE: the specific "
                        f"document, record, measurement, or dated act from "
                        f"which that claim follows with certainty")
                else:
                    fb[owner[f["source"]]].append(
                        f"- your proposition for {f['source']} is "
                        f"essentially a restatement, negation, or verdict "
                        f"on the claim it bears on "
                        f"({glossary[f['target']]!r}) — {f['note']}; "
                        f"write a genuinely different piece of evidence "
                        f"(different fact, actor, "
                        f"mechanism).{_terr(f['source'])}")
            repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                          dict(fbn))
            glossary = glossary_now()
            ks2, rem = qc_checks.run_restatement_gate(
                jc, graph, glossary, workers, only=retried,
                prime=_prime_once("restatement"))
            _mark_judged("restatement", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["restatement_gate"] = {"checked": n, "failures": fails,
                                      "remaining": rem, "gate_errors": errs}
        lines.append(f"restatement gate: {n} edges, {len(fails)} flagged, "
                     f"{len(rem)} remaining"
                     + (" (separate judge)" if jc is not client else ""))

    u_after_node_qc = _usage()
    # the glossary state every node-text check has now signed off on — the
    # verification sweep compares the final text against this
    g_after_sibling = dict(glossary)

    # ── 3. generate reasons + blurbs (FUZZY mode only) ────────────────────
    setctx("decorate:3-reasons")
    defeas_keys = [k for k, e in emap.items() if not qc_checks._is_strict(e)]

    def _unreasoned():
        """Defeasible edges with no reason text at all — generation failed
        per-edge (or a whole chunk's call errored). These skip the edge gate,
        get template-only fuzzy, and are retried by healing rounds. In the
        NON-FUZZY mode nothing generates reasons, so nothing counts."""
        if not fuzzy:
            return []
        return sorted(k for k in defeas_keys if k not in lr_reasons)

    if fuzzy:
        # A resumed run preloads checkpointed reasons/blurbs and generates
        # only what is missing (only= per chunk; covered chunks skipped).
        # Combined-annotation seeds (--annotate-edges) arrive the same way,
        # plus lr_seed_glossary: a seed survives only while BOTH endpoint
        # propositions still read exactly as when it was written — a
        # dedup/QC repair invalidates it and the missing-reason path below
        # regenerates against the final text.
        sgl = (preload or {}).get("lr_seed_glossary")
        pre_lr = {k: v for k, v in ((preload or {}).get("lr_reasons")
                                    or {}).items() if k in emap}
        n_stale = 0
        if sgl is not None:
            fresh = {k: v for k, v in pre_lr.items()
                     if glossary.get(k[0]) == sgl.get(k[0])
                     and glossary.get(k[1]) == sgl.get(k[1])}
            n_stale = len(pre_lr) - len(fresh)
            pre_lr = fresh
        lr_reasons.update(pre_lr)
        if sgl is not None:
            lines.append(f"combined-annotation seeds: {len(pre_lr)} edge "
                         f"reason(s) kept, {n_stale} invalidated by "
                         f"proposition repairs")
        prior_reasons.update((preload or {}).get("prior_reasons") or {})
        todo = {}
        for c in chunks:
            cown = set(c["own"])
            missing = {(e["source"], e["target"]) for e in graph["edges"]
                       if e["source"] in cown
                       and not qc_checks._is_strict(e)} - set(lr_reasons)
            if missing:
                todo[c["id"]] = missing
        todo = _reason_prime_order(todo, emap)
        cb3 = _case_block()
        res = _parallel({cid: (lambda cid=cid, ks=ks: _try(
            f"edge reasons for {cid}",
            lambda: reasons.edge_reasons_chunk(
                client, graph, by_id[cid], glossary, topic,
                loadbearing=loadbearing, only=ks, case_block=cb3),
            {})) for cid, ks in todo.items()}, workers,
            prime=_prime_once("reasons"))
        for d in res.values():
            lr_reasons.update(d)
        unre = _unreasoned()
        report["unreasoned_edges"] = [f"{s}->{t}" for s, t in unre]
        lines.append(f"edge reasons: {len(lr_reasons)} defeasible edges"
                     + (f" ({len(unre)} unreasoned after per-edge retry)"
                        if unre else ""))
        internal = reasons.internal_ids(graph)
        ntype_of = {n["id"]: n.get("ntype") for n in graph["nodes"]}
        # resume: only nodes still missing a blurb are generated — a
        # partially-covered chunk keeps its checkpoint-preserved blurbs
        # (they join the used-source context) instead of being overwritten
        def _bmissing(c):
            return {nid for nid in c["own"]
                    if ntype_of.get(nid) not in ("root", "axiomatic")
                    and nid not in prior_reasons}
        bchunks = [c for c in chunks if _bmissing(c)]
        if getattr(client, "batched", False):
            # batch mode: one batch for all chunks. Forgoes the accumulated
            # cross-chunk used-sources list (which forces serial generation
            # and would cost one batch round trip PER CHUNK); within-chunk
            # source variety and the blurb gates still apply.
            res = _parallel({c["id"]: (lambda c=c, m=_bmissing(c): _try(
                f"prior blurbs for {c['id']}",
                lambda: reasons.prior_blurbs_chunk(
                    client, graph, c, glossary, topic, internal=internal,
                    used=list(prior_reasons.values()) or None, only=m),
                {})) for c in bchunks}, workers)
            for d in res.values():
                prior_reasons.update(d)
        else:
            used = list(prior_reasons.values())  # preloaded blurbs count too
            for c in bchunks:            # serial: accumulate used sources
                d = _try(f"prior blurbs for {c['id']}",
                         lambda c=c: reasons.prior_blurbs_chunk(
                             client, graph, c, glossary, topic,
                             internal=internal, used=used,
                             only=_bmissing(c)), {})
                prior_reasons.update(d)
                used.extend(d.values())
        lines.append(f"prior blurbs: {len(prior_reasons)} nodes"
                     + (f" ({len(chunks) - len(bchunks)} chunk(s) preloaded)"
                        if len(bchunks) < len(chunks) else ""))
    else:
        lines.append("mode: NON-FUZZY — reasons/blurbs and their gates "
                     "skipped (gold ships template-only fuzzy)")
    if ckpt:
        ckpt("post-generation", lr_reasons, prior_reasons)

    u_after_reasons = _usage()

    def regen_blurbs(fb_by_chunk, only_by_chunk=None):
        """Regenerate blurbs per chunk. With `only_by_chunk` (cid -> node
        ids) the repair is TARGETED: chunkmates outside the set keep their
        text and are passed as used-source context instead of being
        rewritten (blast-radius control). Without it the whole chunk
        regenerates — reserved for the case where every frame is stale
        because the chunk's propositions were rewritten."""
        internal = reasons.internal_ids(graph)
        for cid, fb in fb_by_chunk.items():
            only = (only_by_chunk or {}).get(cid)
            other = [b for nid, b in prior_reasons.items()
                     if (nid not in only if only is not None
                         else owner.get(nid) != cid)]
            prior_reasons.update(_try(
                f"blurb regen for {cid}",
                lambda cid=cid, other=other, fb=fb, only=only:
                reasons.prior_blurbs_chunk(
                    client, graph, by_id[cid], glossary, topic,
                    internal=internal, used=other, feedback=fb,
                    only=only), {}))

    # ── 3b. deterministic blurb source-variety net ────────────────────────
    # The first actual VERIFICATION of source variety — until now the
    # global no-shared-sources constraint rested on prompt trust plus the
    # serial used-list (which --batch drops entirely). Runs like the other
    # deterministic checks: always (gates or not), zero judge calls. On a
    # collision the LATER node's chunk regenerates with the collision
    # quoted; the earlier blurb keeps its text (mirrors dedup).
    if fuzzy and prior_reasons:
        setctx("decorate:3b-blurb-variety")
        vall = qc_checks.blurb_variety(prior_reasons, graph)
        vfails = [f for f in vall if f["level"] == "failure"]
        vwarns = [f for f in vall if f["level"] == "warning"]
        vrem = []
        if vfails:
            order = {nid: i for i, c in enumerate(chunks)
                     for nid in c["own"]}
            vfb, vonly = defaultdict(list), defaultdict(set)
            for f in vfails:
                a, b = f["nodes"]
                later = max(a, b, key=lambda n: (order.get(n, 0), n))
                if later in owner:
                    vonly[owner[later]].add(later)
                    vfb[owner[later]].append(
                        f"- your blurb for {later} shares the source or "
                        f"wording {f['phrase']!r} with another claim's "
                        f"blurb — attribute this claim to a clearly "
                        f"DIFFERENT source (different institution, person, "
                        f"and phrasing)")
            regen_blurbs({cid: "\n".join(dict.fromkeys(v))
                          for cid, v in vfb.items()}, vonly)
            vrem = [f for f in qc_checks.blurb_variety(prior_reasons, graph)
                    if f["level"] == "failure"]
        report["blurb_variety"] = {"checked": len(prior_reasons),
                                   "failures": vfails, "warnings": vwarns,
                                   "remaining": vrem}
        lines.append(f"blurb variety net: {len(prior_reasons)} blurbs, "
                     f"{len(vfails)} collision(s), {len(vwarns)} "
                     f"warning(s), {len(vrem)} remaining")

    # ── 4. blind edge gate (props + reason text; no template, no numbers) ─
    setctx("decorate:4-edge-gate")
    # Failure kinds route differently: "restatement" means the SOURCE
    # PROPOSITION is the problem (a semantic paraphrase/negation the lexical
    # negation check can't catch) → re-annotate its chunk, then regenerate
    # every reason that quotes a changed node; "direction"/"magnitude"/
    # "mismatch" (reason text answers a weakened version of the evidence)
    # mean the REASON PAIR misled the judge → regenerate it with the miss
    # quoted.
    if gates and lr_reasons:
        ks, fails = qc_checks.run_edge_gate(
            client, graph, glossary, lr_reasons, workers,
            prime=_prime_once("edge"))
        n = len(ks)
        _mark_judged("edge", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        fails, advisory = _split_advisory(fails)
        rem = []
        if fails:
            rest = [f for f in fails if f.get("kind") == "restatement"]
            mags = [f for f in fails if f.get("kind") != "restatement"]
            keys = {(f["source"], f["target"]) for f in fails}
            changed = set()
            if rest:
                fb, fbn = defaultdict(list), defaultdict(set)
                for f in rest:
                    fbn[owner[f["source"]]].add(f["source"])
                    fb[owner[f["source"]]].append(
                        f"- your proposition for {f['source']} is essentially "
                        f"a restatement or negation of the claim it bears on "
                        f"({glossary[f['target']]!r}) — write a genuinely "
                        f"different piece of evidence (different fact, actor, "
                        f"mechanism)")
                repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                              dict(fbn))
                glossary = glossary_now()
                changed = {nid for f in rest
                           for nid in by_id[owner[f["source"]]]["own"]}
                # the affected chunks' blurbs were generated against the old
                # propositions (their frames quote stale claim text) —
                # regenerate them; steps 5-6 gate the fresh ones as usual
                regen_blurbs({owner[f["source"]]:
                              "several propositions in this chunk were "
                              "rewritten after your blurbs were generated; "
                              "write fresh blurbs for the current claims"
                              for f in rest})
            # reason regen: the edges with magnitude misses (with feedback)
            # plus every reasoned edge that touches a changed node —
            # regenerated per edge (only=), so untouched approved pairs in
            # the same chunk are never rewritten
            regen, regen_keys = defaultdict(list), defaultdict(set)
            for f in mags:
                e = emap[(f["source"], f["target"])]
                _, word = C.lr_to_phrase(e["lr"])
                regen[owner[f["source"]]].append(
                    f"- edge {f['source']} -> {f['target']}: {f['note']}; "
                    f"the pair must read as {word} — if established, it "
                    f"{C.odds_phrase(e['lr'])}")
                regen_keys[owner[f["source"]]].add((f["source"], f["target"]))
            for s, t in list(lr_reasons):
                if s in changed or t in changed:
                    regen.setdefault(owner[s], [])
                    regen_keys[owner[s]].add((s, t))
                    keys.add((s, t))
            for cid, v in regen.items():
                lr_reasons.update(_try(
                    f"edge-reason regen for {cid}",
                    lambda cid=cid, v=v, ks=regen_keys[cid]:
                    reasons.edge_reasons_chunk(
                        client, graph, by_id[cid], glossary, topic,
                        loadbearing=loadbearing, only=ks,
                        feedback="\n".join(v) if v else None,
                        case_block=_case_block(exclude_edges=ks)), {}))
            ks2, rem = qc_checks.run_edge_gate(
                client, graph, glossary, lr_reasons, workers, only=keys,
                prime=_prime_once("edge"))
            _mark_judged("edge", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
            rem, adv2 = _split_advisory(rem)
            advisory += adv2
        report["edge_gate"] = {
            "checked": n, "failures": fails, "remaining": rem,
            "advisory": advisory, "gate_errors": errs,
            "attack_edges_checked": sum(
                1 for k in lr_reasons if k in emap
                and C.lr_bin_index(emap[k]["lr"])[0] == "attack")}
        lines.append(f"edge gate: {n} edges, {len(fails)} flagged "
                     f"({len([f for f in fails if f.get('kind') == 'restatement'])} "
                     f"restatements, "
                     f"{len([f for f in fails if f.get('kind') == 'mismatch'])} "
                     f"as-stated mismatches), {len(advisory)} advisory, "
                     f"{len(rem)} remaining")

    # ── 5. blind prior gate (blurb alone → probability band) ──────────────
    setctx("decorate:5-prior-gate")
    if gates and prior_reasons:
        ks, fails = qc_checks.run_prior_gate(
            client, graph, prior_reasons, workers,
            prime=_prime_once("prior"))
        n = len(ks)
        _mark_judged("prior", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, ids = defaultdict(list), set()
            onl = defaultdict(set)
            for f in fails:
                ids.add(f["node"])
                onl[owner[f["node"]]].add(f["node"])
                fb[owner[f["node"]]].append(f"- {f['node']}: {f['note']}")
            regen_blurbs({cid: "\n".join(v) for cid, v in fb.items()}, onl)
            ks2, rem = qc_checks.run_prior_gate(
                client, graph, prior_reasons, workers, only=ids,
                prime=_prime_once("prior"))
            _mark_judged("prior", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["prior_gate"] = {"checked": n, "failures": fails,
                                "remaining": rem, "gate_errors": errs}
        lines.append(f"prior gate: {n} blurbs, {len(fails)} flagged, "
                     f"{len(rem)} remaining")
    # the blurb state the prior gate has now signed off on — blurbs the
    # blurb gate rewrites after this point must be re-graded
    b_after_prior = dict(prior_reasons)

    # ── 6. blind internal-blurb gate (stance vs the node's children) ──────
    setctx("decorate:6-blurb-gate")
    if gates and prior_reasons:
        ks, fails = qc_checks.run_blurb_gate(
            client, graph, glossary, prior_reasons, workers,
            prime=_prime_once("blurb"))
        n = len(ks)
        _mark_judged("blurb", ks, fails, glossary)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, ids = defaultdict(list), set()
            onl = defaultdict(set)
            for f in fails:
                ids.add(f["node"])
                onl[owner[f["node"]]].add(f["node"])
                fb[owner[f["node"]]].append(
                    f"- {f['node']}: {f['note']}; restate as a stance that "
                    f"could not have rested on the case's own evidence "
                    f"(pre-investigation, base rate, or theoretical "
                    f"plausibility)")
            regen_blurbs({cid: "\n".join(v) for cid, v in fb.items()}, onl)
            ks2, rem = qc_checks.run_blurb_gate(
                client, graph, glossary, prior_reasons, workers, only=ids,
                prime=_prime_once("blurb"))
            _mark_judged("blurb", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["blurb_gate"] = {"checked": n, "failures": fails,
                                "remaining": rem, "gate_errors": errs}
        lines.append(f"blurb gate: {n} internal blurbs, {len(fails)} "
                     f"flagged, {len(rem)} remaining")
    if ckpt:
        ckpt("post-gates", lr_reasons, prior_reasons)

    # ── 7. verification — measure the final text ──────────────────────────
    # Same-gate re-checks only prove a repair satisfied the gate that
    # demanded it. Repairs made after a check has run are otherwise never
    # re-examined by that check (a step-4 re-annotation is invisible to the
    # deterministic checks and the sibling gate; a step-6 blurb rewrite is
    # invisible to the prior gate), so this layer re-measures: free
    # deterministic sweeps of the full final text, plus scoped judge
    # re-checks of exactly what changed since each gate signed off. With
    # `qc_rounds` > 1, actionable findings feed targeted repair rounds
    # (verify → heal → re-verify), each round re-checking only what its
    # repairs touched — cost scales with defect count, not graph size.

    def _verification(g_seen, b_seen, lr_seen, label, prev=None):
        """One measurement pass: re-judge anything not currently known-good.
        `g_seen`/`b_seen`/`lr_seen` are the glossary/blurb/reason states the
        gates last signed off on (text changed since then gets a scoped
        re-judgment); `prev` carries the previous pass's still-flagged items
        (gate residuals, or the prior verification's failures), which are
        re-judged even when a repair reproduced identical text — a claim of
        health must rest on a judgment of the current text. Returns
        (ver dict, current glossary)."""
        setctx(label)
        prev = prev or {}
        prev_edge = {(f["source"], f["target"]) for f in
                     prev.get("edge_recheck", {}).get("failures", [])}
        prev_sib = {f["target"] for f in
                    prev.get("sibling_recheck", {}).get("failures", [])}
        prev_uc = {tuple(f["edge"]) for f in
                   prev.get("undercut_recheck", {}).get("failures", [])}
        prev_coup = {tuple(f["nodes"]) for f in
                     prev.get("coupling_recheck", {}).get("failures", [])}
        prev_cl = {tuple(f["strands"]) for f in
                   prev.get("cluster_recheck", {}).get("failures", [])}
        prev_rest = {(f["source"], f["target"]) for f in
                     prev.get("restatement_recheck", {}).get("failures", [])}
        prev_blurb = (
            {f["node"] for f in
             prev.get("prior_recheck", {}).get("failures", [])}
            | {f["node"] for f in
               prev.get("blurb_recheck", {}).get("failures", [])})
        gl = glossary_now()
        ver = {"negation": qc_checks.negation_pairs(graph, gl),
               "dangling": qc_checks.dangling_refs(gl, skip={root_id}),
               "verdict": qc_checks.verdict_shaped(gl, skip={root_id}),
               "prop_variety": [f for f in _pv_check(gl)
                                if f["level"] == "failure"],
               "stale_blurb_frames": sorted(
                   nid for nid, b in prior_reasons.items()
                   if nid in gl and not reasons.frame_ok(b, gl[nid])),
               "blurb_variety": (
                   [f for f in qc_checks.blurb_variety(prior_reasons, graph)
                    if f["level"] == "failure"]
                   if prior_reasons else [])}
        changed = sorted(nid for nid, p in gl.items()
                         if g_seen.get(nid) != p)
        ver["changed_propositions"] = changed
        changed_b = sorted(nid for nid, b in prior_reasons.items()
                           if b_seen.get(nid) != b)
        ver["changed_blurbs"] = changed_b
        if gates:
            def _uncovered(check, keys_iter):
                return {k for k in keys_iter
                        if judged[check].get(k) != _fp(check, k, gl)}

            touched = {t for t, ss in mpt.items()
                       if (t in changed or t in prev_sib
                           or any(s in changed for s in ss))
                       and t in gl and all(s in gl for s in ss)}
            touched |= _uncovered("sibling",
                                  (t for t, ss in mpt.items() if t in gl
                                   and all(s in gl for s in ss)))
            if touched:
                ks_s, sib = qc_checks.run_sibling_gate(
                    client, graph, gl, workers, only=touched,
                    prime=_prime_once("sibling"))
                _mark_judged("sibling", ks_s, sib, gl)
                sib, verrs = _split_gate_errors(sib)
                ver["sibling_recheck"] = {"checked": len(ks_s),
                                          "failures": sib,
                                          "gate_errors": verrs}
            # undercut recheck: an undercut family is re-judged when any
            # member's proposition (source, target, or an undercutter)
            # changed, the previous pass left it flagged, or its current
            # text was never successfully judged
            live_uf = {k: us for k, us in ufam.items()
                       if k[0] in gl and k[1] in gl
                       and all(u in gl for u in us)}
            ukeys = {k for k, us in live_uf.items()
                     if k[0] in changed or k[1] in changed
                     or any(u in changed for u in us)
                     or k in prev_uc}
            ukeys |= _uncovered("undercut", live_uf)
            if ukeys:
                ks_u, uf = qc_checks.run_undercut_gate(
                    client, graph, gl, workers, only=ukeys,
                    prime=_prime_once("undercut"))
                _mark_judged("undercut", ks_u, uf, gl)
                uf, verrs = _split_gate_errors(uf)
                ver["undercut_recheck"] = {"checked": len(ks_u),
                                           "failures": uf,
                                           "gate_errors": verrs}
            # coupling recheck: candidate pairs are recomputed on the
            # CURRENT text (a repair that removes the shared anchor
            # removes the pair); rechecked when an endpoint changed, the
            # previous pass left the pair flagged, or its current text was
            # never successfully judged
            cand_now = {(c["a"], c["b"])
                        for c in qc_checks.coupling_candidates(
                            gl, graph, root_id, exempt_texts=_pv_exempt)}
            ckeys = {k for k in cand_now
                     if k[0] in changed or k[1] in changed
                     or k in prev_coup}
            ckeys |= _uncovered("coupling", cand_now)
            if ckeys:
                ks_c, cf = qc_checks.run_coupling_gate(
                    client, graph, gl, workers, root_id=root_id,
                    exempt_texts=_pv_exempt, only=ckeys,
                    prime=_prime_once("coupling"))
                _mark_judged("coupling", ks_c, cf, gl)
                cf, verrs = _split_gate_errors(cf)
                ver["coupling_recheck"] = {"checked": len(ks_c),
                                           "failures": cf,
                                           "gate_errors": verrs}
            # cluster recheck: a strand pair re-screens when any member
            # proposition changed, the previous pass left it flagged, or
            # its current text was never successfully judged
            clkeys = {k for k, ids in cl_ids.items()
                      if any(n in changed for n in ids) or k in prev_cl}
            clkeys |= _uncovered("cluster", cl_ids)
            clkeys = {k for k in clkeys
                      if all(n in gl for n in cl_ids[k])}
            if clkeys:
                ks_cl, clf = qc_checks.run_cluster_gate(
                    client, _cluster_pairs(graph, topic, gl, root_id),
                    gl, workers, only=clkeys,
                    prime=_prime_once("cluster"))
                _mark_judged("cluster", ks_cl, clf, gl)
                clf, verrs = _split_gate_errors(clf)
                ver["cluster_recheck"] = {"checked": len(ks_cl),
                                          "failures": clf,
                                          "gate_errors": verrs}
            # edges whose endpoint propositions changed, whose reason text
            # was regenerated since the edge gate last judged them, which
            # the previous pass left flagged, or whose current text was
            # never successfully judged (coverage)
            keys = {k for k in lr_reasons
                    if k[0] in changed or k[1] in changed
                    or lr_seen.get(k) != lr_reasons[k]
                    or k in prev_edge}
            keys |= _uncovered("edge", lr_reasons)
            if keys:
                ks_e, ef = qc_checks.run_edge_gate(
                    client, graph, gl, lr_reasons, workers, only=keys,
                    prime=_prime_once("edge"))
                _mark_judged("edge", ks_e, ef, gl)
                ef, verrs = _split_gate_errors(ef)
                ef, vadv = _split_advisory(ef)
                ver["edge_recheck"] = {"checked": len(ks_e),
                                       "failures": ef, "advisory": vadv,
                                       "gate_errors": verrs}
            # restatement recheck (judge client): defeasible edges whose
            # endpoint propositions changed, plus the previous pass's flags
            # and never-successfully-judged pairs
            rkeys = {(e["source"], e["target"]) for e in graph["edges"]
                     if e["source"] in changed or e["target"] in changed}
            rkeys |= prev_rest
            rkeys |= _uncovered("restatement",
                                ((e["source"], e["target"])
                                 for e in graph["edges"]))
            rkeys = {k for k in rkeys if k[0] in gl and k[1] in gl}
            if rkeys:
                getattr(jc, "set_context", lambda *_: None)(label)
                ks_r, rf = qc_checks.run_restatement_gate(
                    jc, graph, gl, workers, only=rkeys,
                    prime=_prime_once("restatement"))
                _mark_judged("restatement", ks_r, rf, gl)
                rf, verrs = _split_gate_errors(rf)
                ver["restatement_recheck"] = {"checked": len(ks_r),
                                              "failures": rf,
                                              "gate_errors": verrs}
            recheck_b = set(changed_b) | (prev_blurb & set(prior_reasons))
            recheck_b |= _uncovered("prior", prior_reasons)
            recheck_b |= _uncovered("blurb",
                                    (nid for nid in prior_reasons
                                     if kids_of.get(nid)))
            if recheck_b:
                ks_p, pf = qc_checks.run_prior_gate(
                    client, graph, prior_reasons, workers, only=recheck_b,
                    prime=_prime_once("prior"))
                _mark_judged("prior", ks_p, pf, gl)
                pf, verrs = _split_gate_errors(pf)
                ver["prior_recheck"] = {"checked": len(ks_p),
                                        "failures": pf,
                                        "gate_errors": verrs}
                ks_b, bf = qc_checks.run_blurb_gate(
                    client, graph, gl, prior_reasons, workers,
                    only=recheck_b, prime=_prime_once("blurb"))
                _mark_judged("blurb", ks_b, bf, gl)
                bf, verrs = _split_gate_errors(bf)
                ver["blurb_recheck"] = {"checked": len(ks_b),
                                        "failures": bf,
                                        "gate_errors": verrs}
            # final-text coverage per gate family: an item is covered iff
            # its CURRENT text carries a successful judgment
            fams = {
                "edge_gate": ("edge", set(lr_reasons)),
                "restatement_gate": (
                    "restatement",
                    {(e["source"], e["target"]) for e in graph["edges"]
                     if e["source"] in gl and e["target"] in gl}),
                "sibling_gate": ("sibling",
                                 {t for t, ss in mpt.items() if t in gl
                                  and all(s in gl for s in ss)}),
                "undercut_gate": ("undercut", set(live_uf)),
                "coupling_gate": ("coupling", cand_now),
                "cluster_gate": ("cluster",
                                 {k for k, ids in cl_ids.items()
                                  if all(n in gl for n in ids)}),
                "prior_gate": ("prior", set(prior_reasons)),
                "blurb_gate": ("blurb", {nid for nid in prior_reasons
                                         if kids_of.get(nid)}),
            }
            ver["coverage"] = {
                fam: {"items": len(items),
                      "unjudged_final": sorted(
                          f"{k[0]}->{k[1]}" if isinstance(k, tuple) else k
                          for k in items
                          if judged[check].get(k) != _fp(check, k, gl))}
                for fam, (check, items) in fams.items()}
        return ver, gl

    def _issue_count(ver):
        return (len(ver["negation"]) + len(ver["dangling"])
                + len(ver["verdict"]) + len(ver["prop_variety"])
                + len(ver["stale_blurb_frames"])
                + len(ver["blurb_variety"])
                + sum(len(ver.get(k, {}).get("failures", []))
                      for k in ("sibling_recheck", "undercut_recheck",
                                "coupling_recheck", "cluster_recheck",
                                "edge_recheck", "prior_recheck",
                                "blurb_recheck", "restatement_recheck")))

    # lr state the edge gate signed off on (unchanged since step 4: steps
    # 5-6 touch only blurbs), so the first sweep's reason-diff is empty.
    # The main gates' RESIDUALS seed the sweep: every still-flagged item
    # gets one independent re-judgment, and healing rounds can target it.
    prev0 = {
        "edge_recheck": {"failures":
                         report.get("edge_gate", {}).get("remaining", [])},
        "sibling_recheck": {"failures":
                            report.get("sibling_gate", {}).get("remaining",
                                                               [])},
        "undercut_recheck": {"failures":
                             report.get("undercut_gate",
                                        {}).get("remaining", [])},
        "cluster_recheck": {"failures":
                            report.get("cluster_gate",
                                       {}).get("remaining", [])},
        "coupling_recheck": {"failures":
                             report.get("coupling_gate",
                                        {}).get("remaining", [])},
        "prior_recheck": {"failures":
                          report.get("prior_gate", {}).get("remaining", [])},
        "blurb_recheck": {"failures":
                          report.get("blurb_gate", {}).get("remaining", [])},
        "restatement_recheck": {"failures":
                                report.get("restatement_gate",
                                           {}).get("remaining", [])},
    }
    ver, glossary = _verification(g_after_sibling, b_after_prior,
                                  dict(lr_reasons), "verify:1", prev=prev0)
    ver_history = [{"round": 1, **ver}]
    lines.append(f"verification sweep: "
                 f"{len(ver['changed_propositions'])} proposition(s) and "
                 f"{len(ver['changed_blurbs'])} blurb(s) changed after "
                 f"sign-off, {_issue_count(ver)} issue(s) on final text")

    # ── healing rounds (qc_rounds > 1): repair what verification found ────
    ratchet = _Ratchet()

    def _set_prop(nid, text):
        for p in annotations[owner[nid]].propositions:
            if p.node_id == nid:
                p.proposition = text

    rounds_run = 1
    for rnd in range(2, max(1, qc_rounds) + 1):
        # unreasoned edges count as healable work: even with a clean
        # verification, a round runs to retry their generation
        if not gates or (_issue_count(ver) == 0 and not _unreasoned()):
            break
        rounds_run = rnd
        setctx(f"heal:{rnd}")
        u_round = _usage()             # per-round spend (repairs + re-verify)
        g_seen, b_seen = dict(glossary), dict(prior_reasons)
        lr_seen0 = dict(lr_reasons)
        # ── collect this round's findings as (item key, kind, crafted line)
        flagged = []
        for f in ver["negation"]:
            flagged.append((("prop", f["source"]), "negation",
                f"- your proposition for {f['source']} is a near-{f['kind']} "
                f"of the claim it bears on ({glossary[f['target']]!r}) — "
                f"write a genuinely different piece of "
                f"evidence.{_terr(f['source'])}"))
        for f in ver["dangling"]:
            if f["node"] in owner:
                flagged.append((("prop", f["node"]), "dangling",
                    f"- your proposition for {f['node']} contains "
                    f"{f['phrase']!r} — name the referent inside the "
                    f"proposition itself; every claim must stand alone"))
        for f in ver["verdict"]:
            if f["node"] in owner:
                flagged.append((("prop", f["node"]), "verdict",
                    f"- your proposition for {f['node']} rules on a causal "
                    f"question ({f['phrase']!r}) — state what the record or "
                    f"measurement CONTAINS instead"))
        for f in ver["prop_variety"]:
            # repair the LATER member (chunk order); the first keeps its text
            nid = _pv_later(f["nodes"])
            other = next(n for n in f["nodes"] if n != nid)
            if nid in owner:
                flagged.append((("prop", nid), "prop_variety",
                    f"- your proposition for {nid} shares "
                    f"{'the entity' if f['kind'] == 'shared_entity' else 'the wording'} "
                    f"{f['phrase']!r} with an unrelated claim elsewhere in "
                    f"the case ({glossary.get(other, '')!r}) — ground it in "
                    f"different facts (a different entity, event, and "
                    f"wording).{_terr(nid)}"))
        for f in ver.get("sibling_recheck", {}).get("failures", []):
            for nid in f["offending"][1:]:
                if nid in owner:
                    flagged.append((("prop", nid), "sibling",
                        f"- {nid} is correlated with a sibling channel "
                        f"({f['note']}); replace it with a genuinely "
                        f"different KIND of evidence, off that causal "
                        f"path.{_terr(nid)}"))
        for f in ver.get("undercut_recheck", {}).get("failures", []):
            s, t = f["edge"]
            # repair undercutters only — the source stays (main-pass rule)
            off = [i for i in f["offending"] if i != s]
            if s not in f["offending"]:
                off = off[1:]
            for nid in off:
                if nid in owner:
                    flagged.append((("prop", nid), "undercut",
                        f"- {nid} undercuts the {s} -> {t} inference but "
                        f"reads as correlated with another claim in that "
                        f"inference's family beyond the shared machinery "
                        f"({f['note']}); void the inference through a "
                        f"different condition, record, or "
                        f"actor.{_terr(nid)}"))
        for f in ver.get("coupling_recheck", {}).get("failures", []):
            nid = _pv_later(f["nodes"])
            other = next(x for x in f["nodes"] if x != nid)
            if nid in owner:
                flagged.append((("prop", nid), "coupling",
                    f"- {nid} is coupled with an unrelated strand's claim "
                    f"({glossary.get(other, '')!r}) through "
                    f"{f.get('carrier', 'a shared factor')!r} "
                    f"({f['note']}); rewrite it so nothing but the case's "
                    f"central question connects the "
                    f"two.{_terr(nid)}"))
        for f in ver.get("cluster_recheck", {}).get("failures", []):
            nid = _pv_later(f["nodes"])
            other = next(x for x in f["nodes"] if x != nid)
            if nid in owner:
                flagged.append((("prop", nid), "cluster",
                    f"- {nid} is coupled with a claim in an independent "
                    f"strand ({glossary.get(other, '')!r}) through "
                    f"{f.get('carrier', 'a shared factor')!r} "
                    f"({f['note']}); rewrite it so nothing but the "
                    f"case's central question connects the "
                    f"two.{_terr(nid)}"))
        for f in ver.get("edge_recheck", {}).get("failures", []):
            if f.get("kind") == "restatement":
                flagged.append((("prop", f["source"]), "restatement",
                    f"- your proposition for {f['source']} is essentially a "
                    f"restatement of the claim it bears on — write a "
                    f"genuinely different piece of evidence"))
            else:
                e = emap[(f["source"], f["target"])]
                _, word = C.lr_to_phrase(e["lr"])
                flagged.append(
                    (("reason", (f["source"], f["target"])),
                     f.get("kind", "edge"),
                     f"- edge {f['source']} -> {f['target']}: {f['note']}; "
                     f"the pair must read as {word} — if established, it "
                     f"{C.odds_phrase(e['lr'])}"))
        for f in ver.get("restatement_recheck", {}).get("failures", []):
            if f["source"] not in owner:
                continue
            if f.get("kind") == "strict_paraphrase":
                flagged.append((("prop", f["source"]), "restatement",
                    f"- your proposition for {f['source']} merely REWORDS "
                    f"the claim it strictly establishes "
                    f"({f.get('note', '')}) — restate it one level MORE "
                    f"CONCRETE: the specific document, record, measurement, "
                    f"or dated act from which that claim follows"))
            else:
                flagged.append((("prop", f["source"]), "restatement",
                    f"- your proposition for {f['source']} is essentially a "
                    f"restatement, negation, or verdict on the claim it "
                    f"bears on ({f.get('note', '')}) — write a genuinely "
                    f"different piece of evidence"))
        for nid in ver["stale_blurb_frames"]:
            if nid in owner:
                flagged.append((("blurb", nid), "stale_frame",
                    f"- the blurb frame for {nid} quotes outdated claim "
                    f"text; write a fresh blurb for the current claim"))
        for f in ver["blurb_variety"]:
            # repair the LATER member of the pair; the first keeps its text
            nid = f["nodes"][1]
            if nid in owner:
                flagged.append((("blurb", nid), "variety",
                    f"- your blurb for {nid} shares the source or wording "
                    f"{f['phrase']!r} with the blurb for {f['nodes'][0]} — "
                    f"attribute this claim to a clearly DIFFERENT source "
                    f"(different institution, person, and phrasing)"))
        for f in ver.get("prior_recheck", {}).get("failures", []):
            if f["node"] in owner:
                flagged.append((("blurb", f["node"]), "prior_gate",
                    f"- {f['node']}: {f['note']}"))
        for f in ver.get("blurb_recheck", {}).get("failures", []):
            if f["node"] in owner:
                flagged.append((("blurb", f["node"]), "blurb_gate",
                    f"- {f['node']}: {f['note']}; restate as a stance that "
                    f"could not have rested on the case's own evidence"))

        # ── ratchet: accumulate feedback per item; revert text when a
        # repair traded one violation kind for a new one
        cur = {"prop": lambda i: glossary.get(i),
               "reason": lambda i: lr_reasons.get(i),
               "blurb": lambda i: prior_reasons.get(i)}
        # a parked item whose text changed through some OTHER repair gets a
        # fresh start before this round's bookkeeping
        for key in {k for k, _, _ in flagged}:
            ratchet.maybe_unpark(key, cur[key[0]](key[1]))
        ratchet.begin_round({k for k, _, _ in flagged})
        reverted = []
        for key, kind, line in flagged:
            if ratchet.observe(key, kind, line, cur[key[0]](key[1])):
                base = ratchet.baseline(key)
                if base is None:
                    continue
                reverted.append(key)
                if key[0] == "prop":
                    _set_prop(key[1], base)
                elif key[0] == "reason":
                    lr_reasons[key[1]] = base
                else:
                    prior_reasons[key[1]] = base
        if any(k[0] == "prop" for k in reverted):
            glossary = glossary_now()

        # ── route each item's ACCUMULATED feedback to its repair channel —
        # unless the item PARKS: every kind it is flagged with this round
        # has already burned PARK_AFTER repairs without clearing
        kinds_by_key = defaultdict(set)
        for key, kind, _ in flagged:
            kinds_by_key[key].add(kind)
        fb, fbn = defaultdict(list), defaultdict(set)
        regen_fb, regen_fb_keys = defaultdict(list), defaultdict(set)
        bfb, bonly = defaultdict(list), defaultdict(set)
        parked_now = []
        for key in dict.fromkeys(k for k, _, _ in flagged):
            group, ident = key
            was_parked = ratchet.is_parked(key)
            if not ratchet.route_or_park(key, kinds_by_key[key],
                                         cur[group](ident)):
                if not was_parked:
                    parked_now.append(key)
                continue
            fb_lines = ratchet.feedback(key)
            if group == "prop":
                fbn[owner[ident]].add(ident)
                fb[owner[ident]].extend(fb_lines)
            elif group == "reason":
                regen_fb[owner[ident[0]]].extend(fb_lines)
                regen_fb_keys[owner[ident[0]]].add(ident)
            else:
                bonly[owner[ident]].add(ident)
                bfb[owner[ident]].extend(fb_lines)
        # nothing left to do (every remaining finding parked, no reverts,
        # no missing reasons): stop burning verify rounds on frozen text
        if not (fb or regen_fb or bfb or reverted) and not _unreasoned():
            rounds_run = rnd - 1
            report.setdefault("healing_rounds", []).append({
                "round": rnd, "halted": "all remaining findings parked",
                "parked": sorted(_pkey(k) for k in parked_now)})
            break
        if fb:
            repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                          dict(fbn))
            glossary = glossary_now()
        changed = {nid for nid, p in glossary.items()
                   if g_seen.get(nid) != p}
        # rebuild dependents of rewritten propositions: reasons quoting them
        for s, t in list(lr_reasons):
            if s in changed or t in changed:
                regen_fb.setdefault(owner[s], [])
                regen_fb_keys[owner[s]].add((s, t))
        for cid, v in regen_fb.items():
            lr_reasons.update(_try(
                f"edge-reason regen for {cid} (round {rnd})",
                lambda cid=cid, v=v, ks=regen_fb_keys[cid]:
                reasons.edge_reasons_chunk(
                    client, graph, by_id[cid], glossary, topic,
                    loadbearing=loadbearing, only=ks,
                    feedback="\n".join(v) if v else None,
                    case_block=_case_block(exclude_edges=ks)), {}))
        # retry GENERATION for edges that still have no reason at all (a
        # failed initial chunk call, or pairs the per-edge retry dropped) —
        # fresh reasons land in lr_reasons and are re-judged by this round's
        # verification like any other regenerated pair
        gen_missing = defaultdict(set)
        for s, t in _unreasoned():
            gen_missing[owner[s]].add((s, t))
        for cid, ks in gen_missing.items():
            lr_reasons.update(_try(
                f"edge-reason gen for {cid} (round {rnd})",
                lambda cid=cid, ks=ks: reasons.edge_reasons_chunk(
                    client, graph, by_id[cid], glossary, topic,
                    loadbearing=loadbearing, only=ks,
                    case_block=_case_block(exclude_edges=ks)), {}))
        # blurb repairs: the ratcheted findings routed above, plus blurbs
        # whose OWN proposition this round rewrote (their frames quote the
        # old text; untouched chunkmates keep theirs)
        for nid in changed:
            if nid in owner and nid in prior_reasons:
                bonly[owner[nid]].add(nid)
                bfb.setdefault(owner[nid], []).append(
                    f"- the claim for {nid} was rewritten; write a fresh "
                    f"blurb for its current text")
        if bfb:
            regen_blurbs({cid: "\n".join(dict.fromkeys(v))
                          for cid, v in bfb.items()}, bonly)
        # full before/after diff of everything this round touched — enough
        # to reconstruct exactly what a lower --qc-rounds run would have
        # shipped, and to study whether healing helped
        report.setdefault("healing_rounds", []).append({
            "round": rnd,
            "reannotated_chunks": sorted(fb),
            "reason_regen_chunks": sorted(regen_fb),
            "reason_gen_chunks": sorted(gen_missing),
            "blurb_regen_chunks": sorted(bfb),
            "reverted": sorted(_pkey(k) for k in reverted),
            "parked": sorted(_pkey(k) for k in parked_now),
            "propositions": {nid: {"before": g_seen.get(nid),
                                   "after": glossary[nid]}
                             for nid in sorted(changed)},
            "reasons": {f"{s}->{t}": {"before": lr_seen0.get((s, t)),
                                      "after": r}
                        for (s, t), r in sorted(lr_reasons.items())
                        if lr_seen0.get((s, t)) != r},
            "blurbs": {nid: {"before": b_seen.get(nid), "after": b}
                       for nid, b in sorted(prior_reasons.items())
                       if b_seen.get(nid) != b}})
        ver, glossary = _verification(g_seen, b_seen, lr_seen0,
                                      f"verify:{rnd}", prev=ver)
        ver_history.append({"round": rnd, **ver})
        if ckpt:
            ckpt(f"post-heal-{rnd}", lr_reasons, prior_reasons)
        d_round = _delta(u_round, _usage())
        report["healing_rounds"][-1]["usage"] = d_round
        lines.append(f"qc round {rnd}: repaired {len(fb)} chunk(s), "
                     f"regenerated reasons in {len(regen_fb)} and blurbs "
                     f"in {len(bfb)}"
                     + (f", reverted {len(reverted)} traded rewrite(s)"
                        if reverted else "")
                     + f" — {_issue_count(ver)} issue(s) remain "
                     f"(${d_round['cost']:.4f}, {d_round['calls']} calls)")

    # final unreasoned state (healing rounds may have filled some in)
    if fuzzy:
        report["unreasoned_edges"] = [f"{s}->{t}" for s, t in _unreasoned()]
    parked = ratchet.parked_summary()
    if parked:
        report["parked_residuals"] = [{**p, "item": _pkey(p["item"])}
                                      for p in parked]
        lines.append(f"parked residuals: {len(parked)} item(s) shipped "
                     f"after {_Ratchet.PARK_AFTER} failed same-kind "
                     f"repair(s): "
                     + ", ".join(_pkey(p["item"]) for p in parked))
    report["verification"] = ver
    if len(ver_history) > 1:
        # per-round history: ver_history[0] is exactly what a --qc-rounds 1
        # run would have reported as its final verification
        report["verification_rounds"] = ver_history
    if qc_rounds > 1:
        report["qc_rounds"] = {"requested": qc_rounds, "run": rounds_run}

    # ── decoration spend, by phase (persisted in qc_report.json) ──────────
    u_end = _usage()
    d_node = _delta(u0, u_after_node_qc)          # negation repair + sibling gate
    d_gen = _delta(u_after_node_qc, u_after_reasons)
    d_gate = _delta(u_after_reasons, u_end)       # reason gates + repairs
    if gen_errors:
        report["generation_errors"] = gen_errors
    report["usage"] = {"node_text_qc": d_node, "reasons": d_gen,
                       "reason_gates": d_gate,
                       "decoration_total": _delta(u0, u_end)}
    if jc is not client:
        # the separate restatement judge's spend (not in the deltas above,
        # which track the main client only)
        ju = jc.usage_total()
        report["usage"]["restatement_judge"] = {
            **{k: ju.get(k, 0) for k in _USAGE_KEYS},
            "cost": round(ju["cost"], 4)}
        lines.append(f"restatement judge (separate client): "
                     f"${ju['cost']:.4f} ({ju['calls']} calls)")
    lines.append(
        f"spend: node-text QC ${d_node['cost']:.4f} ({d_node['calls']} "
        f"calls), reasons ${d_gen['cost']:.4f} ({d_gen['calls']}), reason "
        f"gates ${d_gate['cost']:.4f} ({d_gate['calls']}) — decoration "
        f"total ${d_node['cost'] + d_gen['cost'] + d_gate['cost']:.4f}")

    if ckpt:
        ckpt("decorated", lr_reasons, prior_reasons)
    return glossary, prior_reasons, lr_reasons, report, lines


def _prepare(client, graph, *, seed_topic=None, domain_hint=None,
             tone_hint=None, concurrency=8, annotate_mode="waves",
             annotate_node_serial=False, annotate_edges=False,
             loadbearing_lrs=False, min_node_words=None, max_node_words=None,
             negate_root=None, checkpoint_path=None, resume=False,
             log=print):
    """Shared front half of both pipelines: chunk the graph, pick (or
    resume) the topic and root framing (stage 1), annotate + dedup
    (stage 2), and wire checkpointing. Returns the working set the MAIN
    decoration pipeline (`run`) and the legacy story path
    (`story.run_story`) both build on."""
    ann_kwargs = {"loadbearing": loadbearing_lrs,
                  "min_words": min_node_words, "max_words": max_node_words,
                  "node_serial": annotate_node_serial}
    if annotate_edges and annotate_mode != "serial":
        raise ValueError("--annotate-edges requires --annotate-mode serial: "
                         "the combined node+edge path needs a strict global "
                         "targets-first order (every node a node feeds into "
                         "is annotated before it), which only the serial "
                         "ordering provides")
    reason_seed = {} if annotate_edges else None
    root_id, chunks = chunking.chunk_graph(graph)
    by_id = {c["id"]: c for c in chunks}
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    ck = (_load_checkpoint(checkpoint_path, chunks, root_id)
          if (resume and checkpoint_path) else None)
    # Root-claim framing (a judge-bias control): None flips a 50/50 coin —
    # deterministic when the caller has seeded the module RNG (--seed) or
    # passes an explicit bool per graph (make_benchmark). A resumed run
    # keeps the checkpointed framing.
    if ck is not None:
        negate_root = ck["negate_root"]
    elif negate_root is None:
        negate_root = random.random() < 0.5
    negate_root = bool(negate_root)
    rep = _Reporter(client, log)
    _setctx = getattr(client, "set_context", lambda *_: None)
    _setctx("topic")
    n_main = sum(c["kind"] == "main" for c in chunks)
    n_undercut = sum(c["kind"] == "undercut" for c in chunks)

    # ── Stage 1: topic + branch subtopics ────────────────────────────────
    if ck is not None:
        from .schemas import Topic
        topic = Topic(**ck["topic"])
    else:
        topic = topic_select.select_topic(client, graph,
                                          seed_topic=seed_topic,
                                          domain_hint=domain_hint,
                                          tone_hint=tone_hint,
                                          negate_root=negate_root)
    # map every node to its top-level evidence strand's sub-topic domain, so
    # each chunk inherits the domain of the branch it belongs to; undercut
    # refinement then re-maps each undercut edge's source cone and
    # undercutter cluster to their own paired sub-topics (see
    # `_undercut_domain_maps`)
    dom_by_branch = {h.branch_id: h.domain for h in topic.branch_hints}
    node2domain = {nid: dom_by_branch[b["branch_id"]]
                   for b in chunking.top_level_branches(graph)
                   if b["branch_id"] in dom_by_branch for nid in b["cone"]}
    uc_overrides = _undercut_domain_maps(graph, topic)
    node2domain.update(uc_overrides)
    rep.stage("Stage 1 · topic + branch subtopics", [
        f"graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges → "
        f"{len(chunks)} chunks ({n_main} main, {n_undercut} undercut)",
        f"source: {'bank topic' if seed_topic else 'model-invented'}",
        f"root framing: {'negation' if negate_root else 'affirmative'}",
        f"root:  {_trunc(topic.root_claim, 120)}",
        f"world: {_trunc(topic.world, 110)}",
        f"tone:  {topic.tone}",
        "branch subtopics:",
        *(line for h in topic.branch_hints
          for line in (f"  {h.branch_id}: {_trunc(h.domain, 80)}",
                       *(f"    - {_trunc(s, 76)}"
                         for s in getattr(h, "subtopics", []) or []))),
        *([f"subtopic audit: {len(topic.subtopic_overlaps)} residual "
           f"overlap(s) after repair:"]
          + [f"  {o.a} vs {o.b}: {_trunc(o.note, 70)}"
             for o in topic.subtopic_overlaps]
          if getattr(topic, "subtopic_overlaps", None) else
          ["subtopic audit: clean"]),
    ])

    # ── Stage 2: annotate (mode-specific boundary coherence) + dedup ──────
    if ck is not None:
        from .schemas import ChunkAnnotation, NodeProp
        annotations = {cid: ChunkAnnotation(
            theme=a["theme"],
            propositions=[NodeProp(node_id=nid, proposition=p)
                          for nid, p in a["propositions"].items()])
            for cid, a in ck["annotations"].items()}
        known = {p.node_id: p.proposition for a in annotations.values()
                 for p in a.propositions}
        known[root_id] = topic.root_claim

        def reannotate(cid, taken, feedback=None, case_block=None,
                       only=None):
            # repairs on a resumed run: same boundary context waves mode
            # gives its reannotate (targets' current propositions)
            preserve = None
            if only:
                preserve = {q.node_id: q.proposition
                            for q in annotations[cid].propositions
                            if q.node_id not in set(only)}
            return annotate.annotate_chunk(
                client, graph, by_id[cid], topic,
                branch_domain=_domain_for(by_id[cid], node2domain),
                root_claim=topic.root_claim, root_id=root_id, taken=taken,
                context_props={t: known[t]
                               for t in by_id[cid]["targets"] if t in known},
                feedback=feedback, case_block=case_block, preserve=preserve,
                **ann_kwargs)

        mode_line = (f"mode: RESUMED from checkpoint "
                     f"(stage {ck['stage']!r} — annotation reused)")
    elif annotate_mode == "waves":
        _setctx("annotate")
        annotations, reannotate, n = _annotate_waves(
            client, graph, chunks, topic, root_id, node2domain, concurrency,
            ann_kwargs)
        mode_line = f"mode: waves — annotated Root→out in {n} wave(s)"
    elif annotate_mode == "serial":
        _setctx("annotate")
        annotations, reannotate, n = _annotate_serial(
            client, graph, chunks, topic, root_id, node2domain, ann_kwargs,
            edge_texts=annotate_edges, seed=reason_seed)
        mode_line = (f"mode: serial — {n} chunk(s)"
                     + (", top-down, props + outgoing edge text per node"
                        if annotate_edges
                        else " one at a time, cumulative avoid-list"
                        + (", one node per call" if annotate_node_serial
                           else "")))
    elif annotate_mode == "plan":
        _setctx("annotate")
        annotations, reannotate, n = _annotate_plan(
            client, graph, chunks, topic, root_id, node2domain, concurrency,
            ann_kwargs)
        mode_line = f"mode: plan — {n} seam descriptor(s), then parallel"
    else:
        raise ValueError(f"unknown annotate_mode {annotate_mode!r} "
                         f"(expected 'waves', 'serial', or 'plan')")
    if ck is not None:
        reason_seed = None          # a resumed run preloads from checkpoint
    # the glossary the seeded edge texts were written against — step 3
    # keeps a seed only while BOTH its endpoint propositions still read
    # exactly like this (dedup/QC repairs invalidate; step 3 regenerates)
    seed_gl = (_build_glossary(chunks, annotations, topic, root_id)
               if reason_seed is not None else None)
    cb_for = None
    if annotate_edges:
        # combined runs: the dedup rewrite carries the CASE SO FAR ledger
        # (every proposition written so far minus the colliding nodes, plus
        # the seeded edge texts), the same view the annotation calls had
        def cb_for(cid, ns):
            ex = set(ns)
            props = {p.node_id: p.proposition
                     for c2 in chunks
                     for p in annotations[c2["id"]].propositions
                     if p.node_id not in ex}
            reasons_ = {k: v for k, v in (reason_seed or {}).items()
                        if k[0] not in ex and k[1] not in ex}
            return annotate.render_case_block(graph, props, reasons_)
    annotations, repaired = _dedup_glossary(chunks, annotations, reannotate,
                                            concurrency,
                                            case_block_for=cb_for)
    glossary = _build_glossary(chunks, annotations, topic, root_id)
    sample = [p.proposition for c in chunks
              for p in annotations[c["id"]].propositions][:3]
    rep.stage("Stage 2 · annotate chunks → glossary", [
        mode_line,
        f"annotated {len(chunks)} chunks → {len(glossary) - 1} node "
        f"propositions",
        (f"dedup: {repaired} chunk(s) re-annotated for uniqueness"
         if repaired else "dedup: all node prose globally unique"),
        *(f"minted undercutter strand {h.edge}: "
          f"{_trunc(h.undercutter_domain, 66)}"
          for h in getattr(topic, "undercut_hints", []) or []),
        *(f"e.g. {_trunc(s, 80)}" for s in sample),
    ])

    # persist progress (see --resume): the annotation is now reusable, and
    # _decorate re-saves after every stage that changes generated text
    def save_ckpt(stage, lr_reasons=None, prior_reasons=None):
        if checkpoint_path:
            _write_checkpoint(checkpoint_path, stage, topic, negate_root,
                              annotations, lr_reasons, prior_reasons)

    save_ckpt("annotated", lr_reasons=reason_seed or None)
    preload = None
    if ck is not None:
        preload = {"lr_reasons": {tuple(k.split("->", 1)): v
                                  for k, v in ck["lr_reasons"].items()},
                   "prior_reasons": dict(ck["prior_reasons"])}
    elif reason_seed:
        preload = {"lr_reasons": dict(reason_seed), "prior_reasons": {},
                   "lr_seed_glossary": seed_gl}
    return {"topic": topic, "negate_root": negate_root, "root_id": root_id,
            "chunks": chunks, "by_id": by_id, "owner": owner,
            "node2domain": node2domain, "annotations": annotations,
            "reannotate": reannotate, "glossary": glossary, "rep": rep,
            "save_ckpt": save_ckpt, "preload": preload}


def run(client, graph, *, seed_topic=None, domain_hint=None, tone_hint=None,
        concurrency=8, annotate_mode="serial", annotate_node_serial=False,
        annotate_edges=None, fuzzy=True,
        lr_template=True, lr_reason=True,
        prior_template=True, prior_reason=True,
        loadbearing_lrs=False, min_node_words=None, max_node_words=None,
        negate_root=None, qc=True, qc_rounds=1, judge_client=None,
        models=None, checkpoint_path=None, resume=False, log=print):
    """The MAIN pipeline: graph → topic → annotate → decorate → enriched
    gold graph.

    `fuzzy=True` (default, CLI `--mode fuzzy`) is the FULL pipeline:
    propositions plus blurbs and reason pairs, all blind-QC-gated.
    `fuzzy=False` (CLI `--mode nonfuzzy`) is the NON-FUZZY pipeline:
    the proposition core only — no prior/LR text generation and none of
    the QC related to those two; the gold graph carries template-only
    fuzzy. The legacy story/round-trip path lives in `story.run_story`
    (CLI `--story`).

    `models` (optional) routes tasks to different models: a dict mapping
    task names (`client.TASK_KINDS` keys, plus "default") to an LLMClient
    instance or a "provider/model" spec string — see `client.ModelRouter`.
    `judge_client`, when given, takes precedence over a `models`
    "restatement_gate" entry (backward compatibility)."""
    # THE DEFAULT MODE (since 2026-08-25): combined all-serial — one node
    # per call, top-down, proposition + all outgoing relations together.
    # annotate_edges=None means "auto": on under the serial ordering, off
    # under waves/plan (which cannot host it); pass False explicitly for
    # the classic split pipeline on serial ordering.
    if annotate_edges is None:
        annotate_edges = annotate_mode == "serial"
    if fuzzy and not (lr_template or lr_reason):
        raise ValueError("at least one of lr_template / lr_reason must be on")
    if fuzzy and not (prior_template or prior_reason):
        raise ValueError(
            "at least one of prior_template / prior_reason must be on")
    if models:
        client = ModelRouter(client, models)
    # native ingestion: a probability-flow Argument.to_dict() payload is
    # accepted directly — converted to the legacy working shape here, and
    # the result then also carries `gold_native` (the superset: the native
    # graph with every decoration field grafted on)
    native = graph if pf_core.is_native(graph) else None
    if native:
        graph = pf_core.from_native(native)
    p = _prepare(client, graph, seed_topic=seed_topic,
                 domain_hint=domain_hint, tone_hint=tone_hint,
                 concurrency=concurrency, annotate_mode=annotate_mode,
                 annotate_node_serial=annotate_node_serial,
                 annotate_edges=annotate_edges,
                 loadbearing_lrs=loadbearing_lrs,
                 min_node_words=min_node_words,
                 max_node_words=max_node_words, negate_root=negate_root,
                 checkpoint_path=checkpoint_path, resume=resume, log=log)
    # reasons + blurbs are always generated (and gated) — the four
    # fuzzy-composition flags only choose what `fuzzy` is composed from,
    # while the enriched gold stores the `*_template` variant and the raw
    # `*_reason` component whatever the flags say (fuzzy = the both-on
    # composition)
    glossary, prior_reasons, lr_reasons, qc_report, dec_lines = _decorate(
        client, graph, p["chunks"], p["topic"], p["root_id"],
        p["annotations"], p["reannotate"], concurrency,
        loadbearing=loadbearing_lrs, gates=qc, qc_rounds=qc_rounds,
        judge_client=judge_client, preload=p["preload"],
        ckpt=p["save_ckpt"], fuzzy=fuzzy, case_visibility=annotate_edges)
    qc_report = _structure_qc_report(qc_report)
    gold = describe.enrich(graph, glossary,
                           prior_reasons=prior_reasons,
                           lr_reasons=lr_reasons,
                           prior_template=prior_template,
                           lr_template=lr_template,
                           prior_reason=prior_reason,
                           lr_reason=lr_reason)
    p["rep"].stage(f"Stage 3 · decorate "
                   f"({'fuzzy' if fuzzy else 'non-fuzzy'} mode)", dec_lines)
    usage = client.usage_total()
    if hasattr(client, "usage_by_model"):        # per-task routing active
        usage["by_model"] = client.usage_by_model()
    p["rep"].stage("Done — decoration pipeline", [
        f"totals: {usage['calls']} calls, {usage['in']:,}+{usage['out']:,} "
        f"tokens, ${usage['cost']:.4f}",
    ])
    return {"topic": p["topic"], "root_negated": p["negate_root"],
            "glossary": glossary, "gold": gold,
            "gold_native": (pf_core.graft_native(native, gold)
                            if native else None),
            "story": None, "recovered": None, "diagnostics": {},
            "ok": None, "report": [], "qc": qc_report, "usage": usage}


# ── offline oracle mock (no API) ───────────────────────────────────────────

def mock_blurb(nid, prior):
    """The oracle's blurb text for one node. The node id is interleaved so
    that every 4-word window contains it — no two nodes ever share a window,
    keeping the deterministic blurb-variety net quiet on mock runs (a fixed
    template would collide on every pair). Tests that craft their own blurbs
    should build on this for the same reason."""
    p = f"{prior * 100:.0f}"
    return f"{nid} ledger sets {nid} this at {nid} near {p}% {nid}"


def oracle_mock(graph):
    """A perfect writer+reader that derives correct outputs from the graph, so
    the orchestration round-trips offline. The writer encodes each section as
    its node ids; the BLIND reader stub re-discovers those ids from the section
    text (labels == gold ids) and the alignment stub maps them back, so the
    discovery → align → recover plumbing is exercised end to end."""
    import re

    if pf_core.is_native(graph):        # mirror run()'s native ingestion
        graph = pf_core.from_native(graph)

    from .schemas import (
        Alignment,
        AnnotationPlan,
        BlurbIndependence,
        BranchHint,
        BranchPlan,
        ChunkAnnotation,
        ChunkBlurbs,
        ChunkEdgeReasons,
        ChunkTheme,
        ClaimMatch,
        CouplingVerdict,
        DiscoveredClaim,
        DiscoveredGraph,
        EdgeReason,
        IndependenceVerdict,
        JointRelation,
        LREstimate,
        NodeAnnotationWithEdges,
        NodeBlurb,
        NodeProp,
        PriorEstimate,
        Relation,
        RestatementVerdict,
        SeamHint,
        StorySection,
        TopicCore,
    )
    nmap = {n["id"]: n for n in graph["nodes"]}
    elr = {(e["source"], e["target"]): e.get("lr")
           for e in graph["edges"]}

    def prop(nid):
        return f"claim {nid} holds"

    def phr(nid):
        return C.prior_to_phrase(nmap[nid].get("prior", 0.5))

    def stub(kind, schema, system, user):
        # ── decoration stages: reason clauses / blurbs carry their gold
        # number as an explicit marker; the QC-gate stubs read it back, so
        # the gate plumbing round-trips offline exactly like the story does.
        if kind == "edge_reasons":
            pairs = list(zip(re.findall(r"source (\S+):", user),
                             re.findall(r"target (\S+):", user)))
            return ChunkEdgeReasons(reasons=[EdgeReason(
                source=s, target=t,
                reason_if_true=(f"in a true-target world this evidence "
                                f"carries odds factor {elr[(s, t)]!r} "
                                f"overall"),
                reason_if_false=(f"in a false-target world the balance "
                                 f"still reflects odds factor "
                                 f"{elr[(s, t)]!r}")) for s, t in pairs])
        if kind == "prior_blurbs":
            ids = re.findall(r"- (\S+) \((?:INTERNAL|LEAF)", user)
            return ChunkBlurbs(blurbs=[NodeBlurb(
                node_id=i, blurb=mock_blurb(i, nmap[i].get("prior", 0.5)))
                for i in ids])
        if kind == "qc_lr":
            m = re.search(r"odds factor ([0-9]+(?:\.[0-9]+)?"
                          r"(?:[eE][+-]?[0-9]+)?)", user)
            # the mock's clauses name their world, so the slot-fidelity
            # answer is read off the leading clause of the assessment
            lead = ("target_false"
                    if 'Assessment on file: "In a false-target world' in user
                    else "target_true")
            return LREstimate(lr=float(m.group(1)) if m else 1.0,
                              lead_world=lead)
        if kind == "qc_prior":
            m = re.search(r"near ([0-9.]+)%", user)
            return PriorEstimate(
                probability=float(m.group(1)) / 100 if m else 0.5)
        if kind == "qc_restatement":
            return RestatementVerdict(restatement=False)
        if kind == "qc_siblings":
            return IndependenceVerdict(independent=True)
        if kind == "qc_undercut":
            return IndependenceVerdict(independent=True)
        if kind == "qc_coupling":
            return CouplingVerdict(coupled=False)
        if kind == "qc_dated":
            from .schemas import TemporalScreen
            return TemporalScreen(reasoning="", coupled=[])
        if kind == "qc_cluster":
            from .schemas import StrandScreen
            return StrandScreen(reasoning="", coupled=[])
        if kind == "qc_blurb":
            return BlurbIndependence(based_on_children=False)
        if kind == "topic":
            # root_claim must match the mock's "claim <id> holds" pattern so
            # the writer/reader stubs encode/recover the root like any node
            return TopicCore(root_claim="claim root holds",
                             world="(mock world)", tone="neutral")
        if kind == "branches":
            return BranchPlan(
                branch_hints=[
                    BranchHint(branch_id=b["branch_id"],
                               domain=f"domain {b['branch_id']}",
                               subtopics=[f"sub {b['branch_id']} {i}"
                                          for i in range(b["depth"])])
                    for b in chunking.top_level_branches(graph)])
        if kind == "subtopic_audit":
            from .schemas import SubtopicAudit
            return SubtopicAudit(reasoning="", overlaps=[])
        if kind == "plan":
            _, chs = chunking.chunk_graph(graph)
            own = {n: c["id"] for c in chs for n in c["own"]}
            seams = [(e["source"], e["target"]) for e in graph["edges"]
                     if own.get(e["source"]) != own.get(e["target"])]
            return AnnotationPlan(
                chunks=[ChunkTheme(chunk_id=c["id"], theme=f"theme {c['id']}")
                        for c in chs],
                seams=[SeamHint(source=s, target=t, descriptor=f"link {s}->{t}")
                       for s, t in seams])
        if kind == "annotate":
            ids = [nid for nid in nmap if f"{nid} [" in user]
            return ChunkAnnotation(theme="(mock theme)",
                                   propositions=[NodeProp(node_id=i,
                                                          proposition=prop(i))
                                                 for i in ids])
        if kind in ("annotate_edges", "annotate_edges_uc"):
            # combined node+edge call: one proposition plus a reason pair
            # per edge under YOUR EDGES (same gold-marker clauses as the
            # edge_reasons stub, so the gate plumbing round-trips). Only
            # the YOUR EDGES block is parsed — the case ledger lists
            # already-written edges in the same "edge eN [s -> t]" shape.
            # The _uc variant additionally mints one undercutter domain
            # per requested edge key.
            from .schemas import NodeAnnotationWithEdgesUC, UndercutHint
            nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
            tail = (user.split("YOUR EDGES", 1)[1]
                    if "YOUR EDGES" in user else "")
            pairs = re.findall(r"edge \S+ \[(\S+) -> (\S+)\]", tail)
            if kind == "annotate_edges_uc":
                keys = re.findall(r'return key "([^"]+)"', user)
                return NodeAnnotationWithEdgesUC(
                    propositions=[NodeProp(node_id=nid,
                                           proposition=prop(nid))],
                    reasons=[EdgeReason(
                        source=s2, target=t2,
                        reason_if_true=(f"in a true-target world this "
                                        f"evidence carries odds factor "
                                        f"{elr[(s2, t2)]!r} overall"),
                        reason_if_false=(f"in a false-target world the "
                                         f"balance still reflects odds "
                                         f"factor {elr[(s2, t2)]!r}"))
                             for s2, t2 in pairs],
                    undercutter_domains=[
                        UndercutHint(edge=k,
                                     undercutter_domain=f"uc domain {k}")
                        for k in keys])
            return NodeAnnotationWithEdges(
                propositions=[NodeProp(node_id=nid, proposition=prop(nid))],
                reasons=[EdgeReason(
                    source=s, target=t,
                    reason_if_true=(f"in a true-target world this evidence "
                                    f"carries odds factor {elr[(s, t)]!r} "
                                    f"overall"),
                    reason_if_false=(f"in a false-target world the balance "
                                     f"still reflects odds factor "
                                     f"{elr[(s, t)]!r}")) for s, t in pairs])
        if kind == "story":
            # encode the section as the gold ids it references (own + boundary
            # targets), which the writer's skeleton names as "claim <id> holds"
            ids = list(dict.fromkeys(re.findall(r"claim (\S+) holds", user)))
            prose = "SECTION_NODES: " + " ".join(ids)
            # CoT writer expects a StorySection (schema set); plain path wants str
            return StorySection(plan="(mock)", prose=prose) if schema else prose
        if kind == "assemble":
            return "(mock assembled story)"
        if kind == "extract":
            ids = set(re.findall(r"claim (\S+) holds", user)) \
                | set(user.replace("SECTION_NODES:", "").split())
            ids = [i for i in ids if i in nmap]
            claims = [DiscoveredClaim(label=i, text=prop(i), likelihood=phr(i))
                      for i in ids]
            rels = []
            for e in graph["edges"]:
                if e["source"] not in ids or e["target"] not in ids:
                    continue
                if C.is_strict(e):
                    k_, strength = "strict", None
                else:
                    direction, strength = C.lr_to_phrase(e["lr"])
                    k_ = "support" if direction == "support" else "attack"
                uc = e.get("undercutter_id")
                rels.append(Relation(source_id=e["source"], target_id=e["target"],
                                     kind=k_, strength=strength,
                                     undercutter_id=uc if uc in ids else None))
            joints = [JointRelation(source_ids=sorted(c["sources"]),
                                    target_id=c["target"],
                                    strength=(C.lr_to_phrase(c["lr"])[1]
                                              if c.get("lr") else "moderate"))
                      for c in graph.get("conjunctions") or []
                      if c["target"] in ids
                      and all(s in ids for s in c["sources"])]
            return DiscoveredGraph(claims=claims, relations=rels,
                                   conjunctions=joints)
        if kind == "align":
            keys = re.findall(r"^\s*(\S+::\S+):", user, re.M)
            return Alignment(matches=[
                ClaimMatch(discovered_key=k, gold_id=k.split("::", 1)[1])
                for k in keys])
        raise ValueError(kind)
    return stub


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
    ap.add_argument("--world", dest="domain_hint", default=None)
    ap.add_argument("--tone", dest="tone_hint", default=None)
    ap.add_argument("--story", action="store_true",
                    help="run the LEGACY story pipeline instead (write prose "
                         "per chunk, blind round trip via the reader, "
                         "story.md + recovered-graph outputs). The DEFAULT "
                         "is the main decoration pipeline: glossary + "
                         "decorated gold graph + qc_report")
    ap.add_argument("--tol", type=float, default=0.2,
                    help="(--story only) max |Δ| between original and "
                         "recovered root posterior; exceeding it FAILS the "
                         "run but does NOT trigger a revision (default 0.2)")
    ap.add_argument("--max-rounds", type=int, default=1,
                    help="(--story only) 0 = write story.md only, NO round "
                         "trip; N>=1 = round trip with up to N revision "
                         "rounds (best-of is kept)")
    ap.add_argument("--effort", choices=["low", "medium", "high"],
                    default="medium",
                    help="provider reasoning effort for every client "
                         "(adaptive-thinking effort on Anthropic, "
                         "reasoning_effort on groq). Default medium; low "
                         "cuts per-call latency substantially — judge "
                         "quality at low is unmeasured, A/B before "
                         "trusting")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="max parallel API calls per stage wave")
    ap.add_argument("--annotate-mode", choices=["serial", "waves", "plan"],
                    default="serial",
                    help="how chunks see each other while being annotated: "
                         "'serial' (default) annotates one chunk at a time "
                         "Root→out, each seeing every proposition already "
                         "written anywhere (full cross-branch visibility; "
                         "costs per-graph latency only); 'waves' annotates "
                         "in parallel waves, feeding each chunk only its "
                         "boundary neighbours' real text; 'plan' pre-plans "
                         "chunk themes + seam descriptors then annotates "
                         "fully in parallel")
    ap.add_argument("--serial-nodes", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="intra-chunk serialism: annotate ONE NODE per call, "
                         "each seeing the chunkmate propositions already "
                         "written (default off). Composes with any "
                         "--annotate-mode; most useful with 'serial'")
    ap.add_argument("--annotate-edges",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="combined node+edge annotation, top-down: one "
                         "node per call, every node it feeds into "
                         "annotated before it; each call writes the "
                         "node's proposition plus the edge text for ALL "
                         "its outgoing edges. DEFAULT ON under the "
                         "default serial ordering (auto-off under "
                         "waves/plan); --no-annotate-edges selects the "
                         "classic split pipeline. Edge relations "
                         "invalidated by later proposition repairs "
                         "regenerate in step 3")
    ap.add_argument("--cot", action="store_true",
                    help="(--story only) opt-in explicit chain-of-thought "
                         "(writer plans first, reader reasons first) for "
                         "models without adaptive thinking. OFF by default.")
    ap.add_argument("--mode", choices=["fuzzy", "nonfuzzy"], default="fuzzy",
                    help="'fuzzy' (default): the full pipeline — blurbs and "
                         "reason pairs generated and blind-QC-gated on top "
                         "of the propositions. 'nonfuzzy': the proposition "
                         "core only — no prior/LR text generation and none "
                         "of the QC related to those two; the gold graph "
                         "carries template-only fuzzy")
    # decoration flags (see README "Decoration modes")
    ap.add_argument("--lr-template", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="include the deterministic strength sentence in edge "
                         "fuzzy text (default on)")
    ap.add_argument("--lr-reason", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="include the LLM-written two-clause reason pair in "
                         "edge fuzzy text (default on); with --lr-template "
                         "the fuzzy is '{reasons} Overall, {template}'. The "
                         "pair is generated, gated, and stored on every "
                         "defeasible edge (lr_template / lr_reason) "
                         "whichever flags are set")
    ap.add_argument("--prior-template", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="include the deterministic prior sentence in node "
                         "fuzzy text (default on)")
    ap.add_argument("--prior-reason", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="include the LLM-written source-credibility blurb "
                         "in node fuzzy text (default on); with "
                         "--prior-template the fuzzy is '{blurb} Overall, "
                         "{template}'. The blurb is generated, gated, and "
                         "stored on every eligible node (prior_template / "
                         "prior_reason) whichever flags are set")
    ap.add_argument("--negate-root", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="force the root claim's framing: --negate-root = "
                         "a negation containing 'not', --no-negate-root = "
                         "affirmative. Default: a 50/50 coin per run "
                         "(deterministic under --seed). Bank topics use "
                         "their hand-written root_claim_neg; invented "
                         "topics get the negation framing prompt")
    ap.add_argument("--loadbearing-lrs",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="node propositions stay strength-neutral; the edge "
                         "text carries direction and strength (ON by "
                         "default — the benchmark-build mode)")
    ap.add_argument("--min-node-text-length", type=int, default=8,
                    metavar="N", help="minimum proposition length in words, "
                                      "as STATED to the model (default 8; "
                                      "enforcement allows slack below; "
                                      "0 disables)")
    ap.add_argument("--max-node-text-length", type=int, default=25,
                    metavar="N", help="maximum proposition length in words, "
                                      "as STATED to the model (default 25; "
                                      "enforcement allows slack above; "
                                      "0 disables)")
    ap.add_argument("--qc", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="blind QC gates with single-retry repair on the "
                         "decoration path (default on; deterministic "
                         "validators always run)")
    ap.add_argument("--judge-provider", choices=["anthropic", "groq",
                                                 "none"],
                    default=_DEF_JUDGE_PROVIDER,
                    help="run the RESTATEMENT gate on a separate (stronger) "
                         "judge client from this provider — the one "
                         "sub-check cheap judges demonstrably miss "
                         f"(default: {_DEF_JUDGE_PROVIDER}/"
                         f"{_DEF_JUDGE_MODEL}, per the validated model "
                         "distribution). 'none' = the main client judges "
                         "everything")
    ap.add_argument("--judge-model", default=None,
                    help="model id for --judge-provider (default: "
                         f"{_DEF_JUDGE_MODEL} when the judge provider is "
                         f"{_DEF_JUDGE_PROVIDER}, else that provider's "
                         "default model)")
    ap.add_argument("--models", default=None, metavar="JSON",
                    help="per-task model routing: a JSON dict mapping task "
                         "names (topic, annotate, reasons, blurbs, "
                         "edge_gate, prior_gate, sibling_gate, "
                         "coupling_gate, blurb_gate, "
                         "restatement_gate, default) to \"provider/model\" "
                         "specs, e.g. "
                         "'{\"sibling_gate\": \"anthropic/claude-sonnet-5\"}'"
                         ". Unlisted tasks use the main client. Ignored "
                         "under --mock and --batch.")
    ap.add_argument("--qc-rounds", type=int, default=3, metavar="N",
                    help="verify -> heal -> re-verify rounds (default 3; "
                         "1 = single repair pass with log-only "
                         "verification; N>1 feeds verification findings "
                         "back into targeted repairs until clean, all "
                         "residuals parked, or N rounds)")
    ap.add_argument("--topic", default=None,
                    help="seed the debate from a topics.py topic id")
    ap.add_argument("--seed", type=int, default=None,
                    help="reproducibility seed: when --topic is not given, "
                         "deterministically PICK a bank debate "
                         "(topics.pick). NOTE: only the debate "
                         "(root/world/tone) is pinned — LLM outputs still vary "
                         "(adaptive thinking forces temperature=1; the API has "
                         "no sampling seed).")
    ap.add_argument("--provider", choices=["anthropic", "groq"],
                    default=_DEF_PROVIDER,
                    help="LLM provider (native orchestral). anthropic → "
                         "claude-sonnet-4-6 (adaptive thinking); groq → "
                         "openai/gpt-oss-120b (cheap/fast open models). "
                         f"Default: {_DEF_PROVIDER} (generation and all "
                         "gates except restatement — see --judge-provider). "
                         "Reads the provider's key from the env "
                         "(ANTHROPIC_API_KEY / GROQ_API_KEY); errors "
                         "clearly if it's missing.")
    ap.add_argument("--model", default=None,
                    help="override the provider's default model id (e.g. "
                         "claude-haiku-4-5-20251001). Models without adaptive "
                         "thinking are called plainly.")
    ap.add_argument("--batch", action="store_true",
                    help="route all calls through the provider's batch API "
                         "at 50%% token cost (Anthropic Message Batches / "
                         "Groq Batch API). Each pipeline stage becomes one "
                         "batch round trip, so wall time rises. No API log "
                         "CSV in this mode.")
    ap.add_argument("--resume", action="store_true",
                    help="resume from <out>/decoration_checkpoint.json if "
                         "present and matching this graph: annotation, "
                         "reason pairs, and blurbs are reused; only missing "
                         "pieces regenerate (gates re-run). The checkpoint "
                         "is always written as a run progresses, so a "
                         "crashed or rate-limited run loses only judging")
    ap.add_argument("--mock", action="store_true",
                    help="offline oracle mock (no API key needed)")
    ap.add_argument("--log", dest="log_path", default=None,
                    help="write full inputs/outputs to this CSV (default: a "
                         "new <out>/api_log_<YYYYMMDD-HHMMSS>.csv per run)")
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
    # native payloads run directly (run() converts internally and emits the
    # superset gold); the legacy view drives rendering and the
    # legacy-frozen story path
    legacy_view = (pf_core.from_native(graph) if pf_core.is_native(graph)
                   else graph)
    seed_topic = None
    if args.topic or args.seed is not None:
        from . import topics
        if args.topic:
            seed_topic = topics.get(args.topic)
        else:
            random.seed(args.seed)              # any future RNG, deterministic
            seed_topic = topics.pick(args.seed)
            print(f"[seed {args.seed}] debate: "
                  f"{seed_topic['root_claim']}", flush=True)
    run_ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = args.log_path or str(Path(args.out) / f"api_log_{run_ts}.csv")
    if args.mock:
        if args.batch:
            print("(--batch ignored under --mock)", flush=True)
        client = LLMClient(provider=args.provider, model=args.model,
                           effort=args.effort,
                           mock=oracle_mock(graph), log_path=log_path)
    elif args.batch:
        from .batch_client import BatchLLMClient
        client = BatchLLMClient(provider=args.provider, model=args.model,
                                effort=args.effort,
                                log=lambda m: print(m, flush=True))
    else:
        client = LLMClient(provider=args.provider, model=args.model,
                           effort=args.effort, log_path=log_path)

    # separate restatement judge (see --judge-provider; on by default per
    # the validated distribution — sync even under --batch). Under --mock
    # the main mock client judges everything.
    judge_client = None
    if args.judge_provider != "none" and not args.mock:
        jm = args.judge_model or (_DEF_JUDGE_MODEL
                                  if args.judge_provider ==
                                  _DEF_JUDGE_PROVIDER else None)
        judge_client = LLMClient(provider=args.judge_provider, model=jm,
                                 effort=args.effort, log_path=log_path)

    # per-task model routing (see client.ModelRouter)
    models = None
    if args.models:
        if args.mock or args.batch:
            print("(--models ignored under --mock/--batch)", flush=True)
        else:
            models = json.loads(args.models)

    # flushing log so per-stage updates stream live (e.g. when backgrounded)
    def stream(m):
        print(m, flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = str(out / "decoration_checkpoint.json")

    if args.story:
        from . import story
        res = story.run_story(
            client, legacy_view, seed_topic=seed_topic,
            domain_hint=args.domain_hint, tone_hint=args.tone_hint,
            tol=args.tol, max_rounds=args.max_rounds,
            concurrency=args.concurrency,
            annotate_mode=args.annotate_mode, cot=args.cot,
            loadbearing_lrs=args.loadbearing_lrs,
            min_node_words=args.min_node_text_length or None,
            max_node_words=args.max_node_text_length or None,
            negate_root=args.negate_root,
            checkpoint_path=checkpoint_path, resume=args.resume,
            log=stream)
    else:
        res = run(client, graph, seed_topic=seed_topic,
                  domain_hint=args.domain_hint, tone_hint=args.tone_hint,
                  concurrency=args.concurrency,
                  annotate_mode=args.annotate_mode,
                  annotate_node_serial=args.serial_nodes,
                  annotate_edges=args.annotate_edges,
                  fuzzy=(args.mode == "fuzzy"),
                  lr_template=args.lr_template, lr_reason=args.lr_reason,
                  prior_template=args.prior_template,
                  prior_reason=args.prior_reason,
                  loadbearing_lrs=args.loadbearing_lrs,
                  min_node_words=args.min_node_text_length or None,
                  max_node_words=args.max_node_text_length or None,
                  negate_root=args.negate_root,
                  qc=args.qc, qc_rounds=args.qc_rounds,
                  judge_client=judge_client, models=models,
                  checkpoint_path=checkpoint_path, resume=args.resume,
                  log=stream)

    (out / "glossary.json").write_text(json.dumps(res["glossary"], indent=2))
    # enriched gold graph (built in run()): every node/edge carries `proposition`
    # (NL description) + `fuzzy` (worded, numbers->phrases), from the canonical
    # glossary wording. For a native input this is the SUPERSET — the native
    # payload with the decoration fields grafted on.
    (out / "gold-graph.json").write_text(json.dumps(
        res.get("gold_native") or res["gold"], indent=2))

    from . import render
    written_qc = []
    if res.get("qc") is not None:
        (out / "qc_report.json").write_text(json.dumps(res["qc"], indent=2))
        written_qc = ["qc_report.json"]
    # always render the input topology + the labeled gold graph (the input
    # topology with gold propositions as node labels). (graph, file, brief, title)
    renders = [(legacy_view, "input-graph.png", False,
                "Input graph (generated)"),
               (res["gold"], "gold-graph.png", True, "Gold graph (labeled)")]
    written = ["glossary.json", "gold-graph.json", *written_qc,
               "input-graph.png", "gold-graph.png"]
    # the interactive viewer (probability-flow render, clickable node/edge
    # text); a convenience that never fails the run
    try:
        from . import viewer as _viewer
        _viewer.write_viewer(res.get("gold_native") or res["gold"],
                             out / "viewer.html", title=out.name)
        written.append("viewer.html")
    except Exception as e:  # noqa: BLE001
        print(f"viewer.html skipped: {e!r}")

    # the rest is driven by how far run() went (see --no-story, --max-rounds 0):
    # story present? recovered graph present?
    if res["story"] is not None:
        (out / "story.md").write_text(res["story"])
        written.append("story.md")

    if res["recovered"] is not None:
        recovered = res["recovered"]
        # recovered-graph uses the reader's discovered wording from story.md.
        (out / "recovered-graph.json").write_text(json.dumps(recovered, indent=2))
        written.append("recovered-graph.json")
        # recovered-graph.png = the gold-aligned recovered subgraph with the
        # spurious / dangling / disconnected counts in the title; the FULL
        # marked graph (invented nodes + origin/disconnected flags) lives in
        # recovered-graph.json.
        diag = res["diagnostics"]
        inv_ids = {n["id"] for n in recovered["nodes"]
                   if n.get("origin") == "invented"}
        rec_gold = {"nodes": [n for n in recovered["nodes"]
                              if n["id"] not in inv_ids],
                    "edges": [e for e in recovered["edges"]
                              if e["source"] not in inv_ids
                              and e["target"] not in inv_ids],
                    "conjunctions": [c for c in
                                     recovered.get("conjunctions", [])
                                     if c["target"] not in inv_ids
                                     and not (set(c["sources"]) & inv_ids)]}
        out_title = (f"Recovered (gold-aligned) — {diag.get('spurious_nodes', 0)} "
                     f"spurious nodes, {diag.get('dangling_edges', 0)} dangling, "
                     f"{diag.get('disconnected_gold', 0)}g/"
                     f"{diag.get('disconnected_invented', 0)}i disconnected")
        renders.append((rec_gold, "recovered-graph.png", True, out_title))
        written.append("recovered-graph.png")

    for g, fname, brief, ttl in renders:
        try:
            render.render(g, out / fname, title=ttl, brief=brief)
        except Exception as e:
            print(f"({fname} skipped: {e})", flush=True)

    u = res["usage"]
    verdict = ("decorated" if res["story"] is None
               else "story only (no round trip)" if res["recovered"] is None
               else ("PASS" if res["ok"] else "FAIL"))
    print(f"\n=== DONE: {verdict} | "
          f"{u['calls']} calls, {u['in']:,}+{u['out']:,} tok, "
          f"${u['cost']:.4f} ===", flush=True)
    print(f"Wrote {out}/: {', '.join(written)}")
    print(f"API log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
