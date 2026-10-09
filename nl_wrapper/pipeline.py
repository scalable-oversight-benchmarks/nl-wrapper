#!/usr/bin/env python3
"""
Orchestrator for the MAIN decoration pipeline (see README).

  graph -> topic -> per-chunk annotate (glossary)
        -> decorate: edge reason pairs + prior blurbs, deterministic
           validators + blind QC gates + verify/heal rounds
        -> enriched gold graph (proposition + fuzzy on every node/edge).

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

from . import annotate, causal_graph, chunking, describe, gating, pf_core, reasons, topic_select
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
                        "rungs": subs.get(bid, []),
                        "side": b.get("side", "up")})
        for nid in b["cone"]:
            node2strand[nid] = bid
    for u in getattr(topic, "undercut_hints", []) or []:
        e = next((e for e in graph["edges"]
                  if f"{e['source']}->{e['target']}" == u.edge), None)
        if e is None:
            continue
        strands.append({"label": f"{u.edge}/undercutter",
                        "domain": u.undercutter_domain, "rungs": []})
        for uc in pf_core.edge_gates(e):
            for nid in chunking.undercutter_cluster(graph, uc):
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
        ucs = pf_core.edge_gates(e)
        h = hints.get(f"{e['source']}->{e['target']}") if ucs else None
        if h is None:
            continue
        for uc in ucs:
            for nid in chunking.undercutter_cluster(graph, uc):
                overrides[nid] = h.undercutter_domain
    return overrides


def _cluster_pairs(graph, topic, glossary, hyp_id):
    """Strand-pair jobs for the cluster gate: every pair of strands from
    the strand map (branches + minted undercutter strands) whose members
    are annotated. Cross-branch (and uc x other-strand) pairs meet only
    at the hypothesis, so the hypothesis is the meet. An undercutter strand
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
    geo = qc_checks.pair_geometry(glossary, graph, hyp_id)
    sides = {nid: geo.side(nid) for nid in n2s}
    host, attacked_tgt = {}, {}
    narr = chunking.narrators(graph)
    for e in graph["edges"]:
        ucs = pf_core.edge_gates(e)
        if ucs:
            lab = f"{e['source']}->{e['target']}/undercutter"
            hb = n2s.get(narr[(e["source"], e["target"])])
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
            meet = glossary.get(hyp_id, "")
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
                        "b": members[lb], "meet": meet, "hint": hint,
                        "sides": {n: sides[n] for n in (*members[la],
                                                        *members[lb])}})
    return out


def _pkey(key):
    """Render a ratchet item key ("prop"/"reason"/"blurb", ident) for
    reports."""
    g, i = key
    if g == "reason":
        return f"{g}:{i[0]}->{i[1]}"
    if isinstance(i, tuple):                  # a gate-text key (gate, s, t)
        return f"{g}:{i[0]}|{i[1]}->{i[2]}"
    return f"{g}:{i}"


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


def _write_checkpoint(path, stage, topic, negate_hypothesis, annotations,
                      lr_reasons, prior_reasons, semantics=None, extras=None):
    """`extras`: the 1.2 text families — {"evidence_texts": {nid: {...}},
    "gate_texts": {(gate, source, target): {...}}, "constituent_texts":
    {(source, target): text}} — persisted so a resume regenerates only
    what is missing, like reasons and blurbs; plus `judged` (per gate, the
    fingerprint of the text each item was LAST judged against) and the
    QC `report` so far, persisted after every gate so a resume re-judges
    only what is not yet signed off against its current text — a crash
    mid-stage-3 never costs the gates that already ran."""
    extras = extras or {}
    data = {"version": 1, "stage": stage,
            "judged": _judged_dump(extras.get("judged")),
            "report": _tuples_to_lists(extras.get("report") or {}),
            "topic": topic.model_dump(),
            "negate_hypothesis": bool(negate_hypothesis),
            "semantics": semantics,
            "annotations": {cid: {"theme": a.theme,
                                  "propositions": {p.node_id: p.proposition
                                                   for p in a.propositions}}
                            for cid, a in annotations.items()},
            "lr_reasons": {f"{s}->{t}": r
                           for (s, t), r in (lr_reasons or {}).items()},
            "prior_reasons": dict(prior_reasons or {}),
            "evidence_texts": dict(extras.get("evidence_texts") or {}),
            "gate_texts": {f"{g}|{s}->{t}": v for (g, s, t), v in
                           (extras.get("gate_texts") or {}).items()},
            "constituent_texts": {f"{s}->{t}": v for (s, t), v in
                                  (extras.get("constituent_texts") or {}).items()}}
    tmp = f"{path}.tmp"
    Path(tmp).write_text(json.dumps(data))
    os.replace(tmp, str(path))


def _checkpoint_extras(ck):
    """The persisted 1.2 text families of a loaded checkpoint, keys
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
            "report": _lists_to_tuples(ck.get("report") or {}),
            "stage": ck.get("stage")}


def _load_checkpoint(path, chunks, hyp_id):
    """The checkpoint, or None when absent/stale (a checkpoint from a
    different graph or chunking never resumes — everything regenerates)."""
    try:
        data = json.loads(Path(path).read_text())
    except Exception:
        return None
    if data.get("version") != 1:
        return None
    # checkpoints written before the terminology switch (the contested
    # claim was "root"; it is now the hypothesis): translate their keys
    if "negate_root" in data:
        data["negate_hypothesis"] = data.pop("negate_root")
    if "root_claim" in (data.get("topic") or {}):
        data["topic"]["hypothesis"] = data["topic"].pop("root_claim")
    if set(data.get("annotations", {})) != {c["id"] for c in chunks}:
        return None
    covered = {nid for a in data["annotations"].values()
               for nid in a["propositions"]}
    if not all(set(c["own"]) <= covered | {hyp_id} for c in chunks):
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
                    case_reasons=None):
    """Global node-prose uniqueness across chunks: identical prose is
    unrecoverable for a reader. First chunk (in order) keeps a proposition;
    a later chunk's colliding node is rewritten via
    `reannotate(cid, only, feedback, case_props, case_reasons)` with the
    collision quoted, against the current case ledger (every proposition,
    plus `case_reasons` — the written relations — so the rewrite keeps the
    same whole-graph view every annotation call and repair gets). Raises
    if still colliding. Returns (annotations, n_chunks_reannotated)."""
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
        props = {p.node_id: p.proposition for c in chunks
                 for p in annotations[c["id"]].propositions}
        redo = _parallel({cid: (lambda cid=cid, ns=ns: reannotate(
            cid, ns,
            "\n".join(f"- your proposition for {n} duplicates a proposition "
                      f"already used elsewhere in the case "
                      f"({props[n]!r}) — write genuinely different "
                      f"substance (different wording AND meaning)"
                      for n in sorted(ns)),
            props, case_reasons or {}))
            for cid, ns in colliding.items()}, workers)
        annotations.update(redo)
    raise RuntimeError("could not make all node propositions unique after "
                       "re-annotation; tighten the dedup prompt or graph")


_QC_DET = ("negation", "dangling", "verdict", "prop_variety",
           "blurb_variety", "stale_blurb_frames")
_QC_GATES = ("coparent_gate", "undercut_gate", "coupling_gate",
             "cluster_gate", "restatement_gate", "edge_gate", "prior_gate",
             "blurb_gate", "evidence_gate", "observation_gate",
             "gate_text_gate")
_QC_META = ("mode", "semantics", "usage", "qc_rounds", "generation_errors",
            "resumed")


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


def _chunk_levels(chunks, before):
    """Longest-path distance from each chunk to the hypothesis chunk along
    the chunk dependencies: `before[c]` = the chunks c must be annotated
    after (the chunks holding the other endpoints of the edges c
    narrates — toward the hypothesis on the cause side, away from it on
    the effect side). Level 0 = chunks with no dependency (the
    hypothesis). Computed by relaxation, so it is correct for arbitrary
    DAG shape — a chunk depending on two others gets 1 + the max of their
    levels — and is cycle-safe (bounded to `len(chunks)` passes, so an
    accidental directed loop can't hang or misorder past the cap). A
    chunk always outranks every chunk it depends on, so the nodes its
    edges are written against are all annotated before it."""
    level = {c["id"]: 0 for c in chunks}
    for _ in range(len(chunks)):
        changed = False
        for cid in level:
            ds = before.get(cid, ())
            new = 0 if not ds else 1 + max(level[d] for d in ds)
            if new > level[cid]:
                level[cid], changed = new, True
        if not changed:
            break
    return level


def _node_strands_for(graph, topic, chunk, branch_labels):
    """Per-node strand anchors for one chunk's calls: the node's own strand
    label + domain and the BRANCH labels to stay out of (minted undercutter
    strands are resolved at node time inside annotate — a mint can land
    mid-chunk, after this per-chunk snapshot)."""
    strands, n2s = _strand_map(graph, topic)   # + minted-so-far
    dom = {s["label"]: s["domain"] for s in strands}
    out = {}
    for nid in chunk["own"]:
        lab = n2s.get(nid)
        if lab is None or lab not in dom:
            continue
        out[nid] = {"label": lab, "domain": dom[lab],
                    "avoid": [s["label"] for s in strands
                              if s["label"] != lab
                              and s["label"] in branch_labels]}
    return out


def _annotate_serial(client, graph, chunks, topic, hyp_id, node2domain,
                     ann_kwargs=None, seed=None,
                     semantics=C.DEFAULT_SEMANTICS):
    """Annotate the chunks ONE AT A TIME from the hypothesis outward —
    cause side first (a chunk comes after every chunk its edges point
    into), then the effect side (a chunk comes after every chunk whose
    nodes its edges come FROM), and an undercutter chunk after the chunk
    narrating the attacked edge, so by any node's turn the other ends of
    all the edges it writes (and, for an undercutter, the attacked link
    and both its endpoints) are written and FIXED. Each chunk goes
    through `annotate.annotate_chunk_with_edges`: one call per node, the
    proposition plus the relations of the node's narrated edges, against
    THE CASE SO FAR — the id-keyed ledger of everything written anywhere
    in the graph, which is what keeps disconnected strands from silently
    converging on the same fact, entity, or wording (the `qc.prop_variety`
    net then VERIFIES what the ledger steers). Written relations
    accumulate into `seed`. The price is per-graph latency only: at set
    scale throughput is budget-bound and the in-flight slots a serial
    graph frees are used by the other graphs. Returns (annotations,
    n_chunks_annotated)."""
    from .schemas import ChunkAnnotation, NodeProp
    ak = ann_kwargs or {}
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    narr = chunking.narrators(graph)
    down = pf_core.effect_side(graph)
    # before[c] = the chunks c must come after: every chunk holding the
    # other endpoint of an edge c narrates (a conjunction link is written
    # at its target on the effect side, its source elsewhere), and the
    # chunk narrating an edge one of c's undercutters attacks
    before = defaultdict(set)
    for s, t in _seams(graph, owner):
        n = narr.get((s, t), t if t in down else s)
        before[owner[n]].add(owner[t if n == s else s])
    for e in graph["edges"]:
        n = narr[(e["source"], e["target"])]
        for uc in pf_core.edge_gates(e):
            if uc in owner and owner[uc] != owner[n]:
                before[owner[uc]].add(owner[n])
    level = _chunk_levels(chunks, before)
    # CAUSES FIRST, THEN EFFECTS: an effect-side chunk — and any chunk
    # that must follow one (an undercutter of an effect-side edge) —
    # ranks after the whole cause side, so every effect is written
    # against the complete causal case
    rank = {c["id"]: 1 if c.get("side") == "down" else 0 for c in chunks}
    for _ in range(len(chunks)):
        moved = False
        for cid, deps in before.items():
            if rank[cid] == 0 and any(rank[d] for d in deps):
                rank[cid], moved = 1, True
        if not moved:
            break
    hyp_cid = owner[hyp_id]
    order = sorted((c for c in chunks if c["id"] != hyp_cid),
                   key=lambda c: (rank[c["id"]], level[c["id"]], c["id"]))
    known = {hyp_id: topic.hypothesis}            # fixed; not annotated
    annotations = {hyp_cid: ChunkAnnotation(
        theme="hypothesis", propositions=[NodeProp(node_id=hyp_id,
                                             proposition=topic.hypothesis)])}
    # the stage-1 plan, flattened: the BRANCH strand map goes into every
    # call's run-stable (cached) prefix — it must stay byte-identical for
    # the whole run, so undercutter strands (minted mid-run at the attacked
    # edge's source-node call) never enter it; they ride in the per-call
    # tails instead, with their domain text inline.
    base_strands, _ = _strand_map(graph, topic)
    branch_labels = {s["label"] for s in base_strands}
    for c in order:
        # the call for an undercut edge's source node also MINTS the
        # undercutter strand's domain (appended to topic.undercut_hints
        # inside annotate_chunk_with_edges)
        ann, rs = annotate.annotate_chunk_with_edges(
            client, graph, c, topic,
            strand_map=base_strands or None,
            node_strands=_node_strands_for(graph, topic, c, branch_labels)
            or None,
            hypothesis=topic.hypothesis, hyp_id=hyp_id,
            case_props=dict(known),
            case_reasons=dict(seed if seed is not None else {}),
            semantics=semantics, **ak)
        if seed is not None:
            seed.update(rs)
        annotations[c["id"]] = ann
        # minted undercutter domains flow into node2domain (in place: the
        # repair closures share this dict)
        node2domain.update(_undercut_domain_maps(graph, topic))
        # extend `known` in the chunk's CALL order (not own-order): the
        # next chunk's case ledger must be an append-only extension of
        # this chunk's last call, or the cache prefix breaks at every
        # chunk boundary
        by_id_p = {p.node_id: p.proposition for p in ann.propositions}
        for nid in annotate._own_order_combined(graph, c):
            known[nid] = by_id_p[nid]
    return annotations, len(order)


def _build_glossary(chunks, annotations, topic, hyp_id):
    g = {}
    for c in chunks:
        for p in annotations[c["id"]].propositions:
            g[p.node_id] = p.proposition
    g[hyp_id] = topic.hypothesis
    return g


def _decorate(client, graph, chunks, topic, hyp_id, annotations, reannotate,
              workers, *, loadbearing, gates, qc_rounds=1, judge_client=None,
              preload=None, ckpt=None, fuzzy=True,
              semantics=C.DEFAULT_SEMANTICS, extras_out=None):
    """Decoration extras (see README "Decoration modes"): the
    deterministic negation check, the blind QC gates, the LLM-written edge
    reasons and prior blurbs, and the single-retry repair loop. Gate order is
    chosen so node-text repairs happen BEFORE reasons are generated (the
    negation check, the co-parent gate, and the restatement gate need only the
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
    co-parent gate, restatement gate, their repairs and healing), with no
    reason/blurb generation and none of their gates. The gold graph then
    carries template-only fuzzy text.

    `semantics` (calibration.SEMANTICS) is the reading of the graph's
    numbers every generated and judged text is framed under: the prompts
    that DEFINE a number for a judge (edge gate, prior gate), the blurb
    brief, and the combined-mode case ledger all render per mode.

    Mutates `annotations` in place when repairs re-annotate chunks. Returns
    (glossary, prior_reasons, lr_reasons, report, reporter_lines)."""
    C.check_semantics(semantics)
    jc = judge_client or client
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    by_id = {c["id"]: c for c in chunks}
    emap = {(e["source"], e["target"]): e for e in graph["edges"]}
    # every edge is narrated (written, regenerated, repaired) at ONE
    # endpoint: the source on the cause side, the target on the effect
    # side (pf_core.narrator); the hypothesis is never a narrator
    narr = chunking.narrators(graph)
    # (part, whole) keys of the constitutive / conjunction links — judged
    # by the restatement gate like edges, but repaired with definition
    # wording (a part is told about the whole it defines, never about an
    # "outcome it acts on")
    conj_pairs = {(s, g["target"]) for g in graph.get("conjunctions") or []
                  for s in g["sources"]}

    def _must_read(e):
        """The strength an edge's relation must land, in BAND WORDS only
        (ruling 2026-10-09: no writer-facing text names a magnitude): under
        the factors semantics both halves of the factor phrase, otherwise
        the 0.x odds-ratio word and phrase."""
        if semantics == "factors" and e.get("up") is not None:
            return ("the pair must read so that the cause "
                    + C.factor_phrase(e["up"], e["down"], "the outcome"))
        _, word = C.lr_to_phrase(e["lr"])
        return (f"the pair must read as {word} — if established, it "
                f"{C.odds_phrase(e['lr'])}")

    def _nrole(s, t):
        """(rewritten node, other, phrase for the other) of the (s, t)
        link, for repair feedback: the member to rewrite is the one bound
        to the least already-written decoration (`_repair_pick`); a cause
        is told about "the outcome it acts on", an effect about "the cause
        it is an effect of", a constituent about "the whole it is a part
        of"."""
        n = _repair_pick([s, t])
        if (s, t) in conj_pairs:
            return ((s, t, "the whole it is a part of") if n == s
                    else (t, s, "the part that helps define it"))
        return ((s, t, "the outcome it acts on") if n == s
                else (t, s, "the cause it is an effect of"))
    report = {"mode": "fuzzy" if fuzzy else "nonfuzzy",
              "semantics": semantics}
    lines = [f"number semantics: {semantics} — "
             + ("edge numbers read as odds ratios (cause -> effect), node "
                "numbers as baselines given none of the node's causes"
                if semantics == "odds" else
                "edges carry two q-corrected odds factors (up / down), "
                "node numbers are starting credences; evidence, gate and "
                "constituent text generated (probability-flow 1.2)"
                if semantics == "factors" else
                "edge numbers read as likelihood ratios, node numbers as "
                "priors (legacy wording)")]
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
        return _build_glossary(chunks, annotations, topic, hyp_id)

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
    # co-parent universe: conjunction members exempt (see qc.coparent_sets);
    # the blurb-variety net keeps the full multi_parent_targets sets
    mpt = qc_checks.coparent_sets(graph)
    ufam = qc_checks.undercut_families(graph)
    kids_of = {}
    for e in graph["edges"]:
        kids_of.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        kids_of.setdefault(c["target"], []).extend(c["sources"])
    judged = {"edge": {}, "coparent": {}, "undercut": {}, "coupling": {},
              "cluster": {}, "restatement": {}, "prior": {}, "blurb": {},
              "evidence": {}, "observation": {}, "gate_text": {}}
    # the observation gate's universe: every claim's linked claims (edges,
    # constitutive groups, gates); the blurb gates retire under "factors"
    linked_of = qc_checks.linked_claims(graph)
    blurb_gates_on = semantics != "factors"
    # a resume restores what every gate already signed off on (per item,
    # the fingerprint of the text it was judged against); each main-pass
    # gate then runs only on items whose current text is not yet judged
    for check, items in ((preload or {}).get("judged") or {}).items():
        if check in judged:
            judged[check].update(items)
    resumed_judged = sum(len(v) for v in judged.values())
    if resumed_judged:
        report["resumed"] = {"stage": (preload or {}).get("stage"),
                             "judged_items": resumed_judged,
                             "previous_report": (preload or {}).get("report") or {}}
    # probability-flow 1.2 documents (causal_graph.legacy_skeleton): extra
    # text families — evidence per node, gate text per gate, constituent
    # text per part — generated in step 3 and gated in steps 4b/5b
    is_cg = graph.get("schema") == causal_graph.SCHEMA_CAUSAL_GRAPH
    evidence_texts, gate_texts, constituent_texts = {}, {}, {}
    gate_keys = {(g["node"], g["source"], g["target"]): g
                 for g in graph.get("gates") or []}

    def _extras():
        return {"evidence_texts": evidence_texts, "gate_texts": gate_texts,
                "constituent_texts": constituent_texts,
                "judged": judged, "report": report}
    # cluster-gate membership is fixed once annotation is done (strand
    # map + minted undercutter strands); texts change under repair, so
    # membership is computed here over IDS only (dummy texts)
    _cl_pairs0 = _cluster_pairs(graph, topic,
                                {n["id"]: "" for n in graph["nodes"]},
                                hyp_id)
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
        if check == "coparent":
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
        if check == "evidence":
            return (gl.get(key), (evidence_texts.get(key) or {}).get("text"))
        if check == "observation":
            return (gl.get(key),
                    (evidence_texts.get(key) or {}).get("observation"),
                    tuple(gl.get(k) for k in linked_of.get(key, [])))
        if check == "gate_text":
            return (tuple(gl.get(k) for k in key),
                    (gate_texts.get(key) or {}).get("text"))
        return (prior_reasons.get(key),                     # blurb gate
                tuple(gl.get(c) for c in sorted(kids_of.get(key, []))))

    _ERRKEY = {"edge": lambda f: (f.get("source"), f.get("target")),
               "restatement": lambda f: (f.get("source"), f.get("target")),
               "coparent": lambda f: f.get("target"),
               "undercut": lambda f: tuple(f.get("edge") or ("?", "?")),
               "coupling": lambda f: tuple(f.get("nodes") or ("?", "?")),
               "cluster": lambda f: tuple(f.get("strands") or ("?", "?")),
               "prior": lambda f: f.get("node"),
               "blurb": lambda f: f.get("node"),
               "evidence": lambda f: f.get("node"),
               "observation": lambda f: f.get("node"),
               "gate_text": lambda f: (f.get("gate"), f.get("source"),
                                       f.get("target"))}

    def _mark_judged(check, keys, fails, gl, passed_only=False):
        """Record the text each judged item was judged against. A gate
        error marks nothing. `passed_only` (a main pass's FIRST judgment)
        leaves failed items unmarked, so a crash between a failure and its
        repair cannot resume past it; the recheck after the repair marks
        them. Every call persists the checkpoint: a resume then re-judges
        only what is not signed off against its current text."""
        errored = {_ERRKEY[check](f) for f in fails
                   if f.get("kind") == "gate_error"}
        # an advisory flag is reported, never repaired: it counts as judged
        skip = errored | ({_ERRKEY[check](f) for f in fails
                           if not f.get("advisory")}
                          if passed_only else set())
        for k in keys:
            if k not in skip:
                judged[check][k] = _fp(check, k, gl)
        if ckpt:
            ckpt(f"judged:{check}", lr_reasons, prior_reasons, extras=_extras())

    def _resume_only(check, keys):
        """The `only=` set for a main-pass gate: None on a fresh run (the
        gate decides its own universe); on a resume, the items of `keys`
        not yet judged against their current text."""
        if not judged[check]:
            return None
        return {k for k in keys if judged[check].get(k) != _fp(check, k, glossary)}

    lr_reasons, prior_reasons = {}, {}   # filled in step 3; the repair
    # closures below reference them from step 1 on (empty until then)

    def _case_block(exclude_nodes=(), exclude_edges=()):
        """Regeneration-time full-visibility ledger: the CURRENT case —
        every proposition and written edge text — minus the text being
        rewritten, so relation regeneration keeps the same whole-graph
        view the annotation calls had."""
        ex_n, ex_e = set(exclude_nodes), set(exclude_edges)
        case = {k: v for k, v in glossary.items() if k not in ex_n}
        lr = {k: v for k, v in lr_reasons.items()
              if k not in ex_e and k[0] not in ex_n and k[1] not in ex_n}
        return annotate.render_case_block(graph, case, lr, semantics)

    def repair_chunks(fb_by_chunk, nodes_by_chunk=None):
        """Rewrite FLAGGED NODES with QC feedback (targeted: the chunk's
        other propositions are preserved byte-identical), then re-enforce
        global uniqueness. `nodes_by_chunk` maps cid -> the flagged node
        ids; a cid missing from it falls back to rewriting every node of
        the chunk. A failed rewrite keeps the chunk's previous
        propositions. Each rewrite sees the current case ledger (minus the
        text being rewritten)."""
        nodes_by_chunk = nodes_by_chunk or {}
        for cid, fb in fb_by_chunk.items():
            only = nodes_by_chunk.get(cid) or set(by_id[cid]["own"])
            new = _try(f"re-annotation of {cid}",
                       lambda cid=cid, fb=fb, only=only:
                       reannotate(cid, only, fb, glossary_now(),
                                  dict(lr_reasons)))
            if new is not None:
                annotations[cid] = new
        fixed = _try("dedup after repair",
                     lambda: _dedup_glossary(
                         chunks, annotations, reannotate, workers,
                         case_reasons=dict(lr_reasons)))
        if fixed is not None:
            annotations.update(fixed[0])

    glossary = glossary_now()

    # ── 1. deterministic: negation/restatement across causal edges +
    #      dangling references (claims must stand alone) + verdict-shaped
    #      causal denials (the hypothesis is fixed input, exempt from both)
    setctx("decorate:1-deterministic")
    n_def = sum(1 for e in graph["edges"]
                if not qc_checks._is_legacy_strict(e))

    # prop-variety helpers: the topic's shared furniture is exempt, and a
    # collision pair repairs its LATER member (in chunk order — the same
    # first-wins convention as dedup), keeping the earlier text stable
    _pv_exempt = (topic.hypothesis, topic.world)

    # strand map: repair-feedback territory, and the cross-strand criterion
    # of the prop-variety net (pf's cluster tags when the document has them)
    _sm_strands, _sm_n2s = _strand_map(graph, topic)
    _sm_dom = {s["label"]: s["domain"] for s in _sm_strands}

    def _pv_check(gl):
        return qc_checks.prop_variety(gl, graph, hyp_id,
                                      exempt_texts=_pv_exempt,
                                      strand_of=_sm_n2s)

    cidx = {c["id"]: i for i, c in enumerate(chunks)}

    # ── which member of a flagged pair / set gets rewritten ──────────────
    # The one whose rewrite disturbs the LEAST already-written decoration:
    # the member with the fewest OTHER nodes bound to its current text.
    # A proposition rewrite invalidates every text that quoted or was
    # written against it — the propositions of chunks that saw it as a
    # boundary input or target, the relation on each of its edges, the
    # gate texts and constituent texts that name it — and those are what
    # the cascade below regenerates. Ties go to the LATER member in chunk
    # order (the earlier text keeps its wording, the old convention). The
    # hypothesis is fixed input and never a candidate.
    def _repair_cost(nid):
        if nid == hyp_id or nid not in owner:
            return float("inf")
        dep = set()
        for c in chunks:
            if nid in c["inputs"] or nid in c["targets"]:
                dep.update(c["own"])
        for s, t in lr_reasons:
            if nid == s:
                dep.add(t)
            elif nid == t:
                dep.add(s)
        for key in gate_texts:
            if nid in key:
                dep.update(key)
        for key in constituent_texts:
            if nid in key:
                dep.update(key)
        dep.discard(nid)
        return len(dep)

    def _repair_pick(nodes):
        """The member of a flagged pair/set to rewrite (see above)."""
        return min(nodes, key=lambda n: (_repair_cost(n),
                                         -cidx.get(owner.get(n), -1), n))

    def _repair_rest(nodes):
        """For a flagged SET: every rewritable member except the one most
        bound into the case (it keeps its text); the hypothesis is never
        rewritten."""
        nodes = list(dict.fromkeys(nodes))
        if not nodes:
            return []
        keep = max(nodes, key=lambda n: (_repair_cost(n),
                                         cidx.get(owner.get(n), -1), n))
        return [n for n in nodes if n != keep and n in owner]

    _pv_later = _repair_pick            # pair sites below

    # repair-feedback anchor: a flagged node's rewrite is steered back
    # inside its PLANNED strand territory instead of re-inventing at
    # random — appended to every "write different evidence" feedback line
    def _terr(nid):
        d = _sm_dom.get(_sm_n2s.get(nid))
        return (f" Stay inside this node's own strand territory: {d!r}."
                if d else "")

    neg = qc_checks.negation_pairs(graph, glossary)
    dang = qc_checks.dangling_refs(glossary, skip={hyp_id})
    verd = qc_checks.verdict_shaped(glossary, skip={hyp_id})
    pv_all = _pv_check(glossary)
    pv = [f for f in pv_all if f["level"] == "failure"]
    neg_rem, dang_rem, verd_rem, pv_rem = [], [], [], []
    if neg or dang or verd or pv:
        fb, fbn = defaultdict(list), defaultdict(set)
        for f in neg:
            nn, o, rel = _nrole(f["source"], f["target"])
            fbn[owner[nn]].add(nn)
            fb[owner[nn]].append(
                f"- your proposition for {nn} is a near-{f['kind']} "
                f"of {rel} ({glossary[o]!r}) — "
                + ("a cause must be a separate condition, act, or event; "
                   "write a genuinely different cause instead" if nn == f["source"]
                   else "an effect must be a separate consequence its cause "
                        "produces; write a genuinely different effect instead"))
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
                    f"question ({f['phrase']!r}) — a verdict, not a cause; "
                    f"state the condition, act, or event itself and leave "
                    f"what it does to the outcome to the edge's relation")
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
        dang_rem = qc_checks.dangling_refs(glossary, skip={hyp_id})
        verd_rem = qc_checks.verdict_shaped(glossary, skip={hyp_id})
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

    # ── 2. blind co-parent gate (glossary only — before reasons exist) ──────
    setctx("decorate:2-coparent-gate")
    if gates:
        ks, fails = qc_checks.run_coparent_gate(
            client, graph, glossary, workers,
            only=_resume_only("coparent",
                              [t for t, ss in mpt.items() if t in glossary
                               and all(s in glossary for s in ss)]),
            prime=_prime_once("coparent"))
        n = len(ks)
        _mark_judged("coparent", ks, fails, glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                retried.add(f["target"])
                # the most-bound offending channel keeps its text, the rest
                # are replaced; the hypothesis is never rewritten
                for nid in _repair_rest(f["offending"]):
                    if nid in owner:
                        fbn[owner[nid]].add(nid)
                        fb[owner[nid]].append(
                            f"- {nid} reads as correlated with a co-parent "
                            f"cause of the same outcome ({f['note']}); "
                            f"replace it with a genuinely different KIND of "
                            f"causal factor — different actor, mechanism, "
                            f"condition.{_terr(nid)}")
            if fb:
                repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                              dict(fbn))
                glossary = glossary_now()
            ks2, rem = qc_checks.run_coparent_gate(
                client, graph, glossary, workers, only=retried,
                prime=_prime_once("coparent"))
            _mark_judged("coparent", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["coparent_gate"] = {"checked": n, "failures": fails,
                                  "remaining": rem, "gate_errors": errs}
        lines.append(f"co-parent gate: {n} multi-parent targets, "
                     f"{len(fails)} flagged, {len(rem)} remaining, "
                     f"{len(errs)} judge-errors")

    # ── 2a. blind undercut gate (source x undercutters at the splice — the
    #      collider family the co-parent gate cannot see and the anchor nets
    #      deliberately exempt; see qc.undercut_families) ──────────────────
    setctx("decorate:2a-undercut-gate")
    if gates and ufam:
        ks, fails = qc_checks.run_undercut_gate(
            client, graph, glossary, workers,
            only=_resume_only("undercut", list(ufam)),
            prime=_prime_once("undercut"))
        n = len(ks)
        _mark_judged("undercut", ks, fails, glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                s, t = f["edge"]
                retried.add(tuple(f["edge"]))
                # the most-bound member of the family keeps its text (in
                # practice the source, which the main chain is written
                # against); the others are rewritten
                for nid in _repair_rest(f["offending"]):
                    if nid in owner:
                        fbn[owner[nid]].add(nid)
                        fb[owner[nid]].append(gating.repair_line(
                            nid, s, t, f["note"],
                            gating.effect_of(graph, nid, s, t)) + _terr(nid))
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
            client, graph, glossary, workers, hyp_id=hyp_id,
            exempt_texts=_pv_exempt,
            only=_resume_only("coupling", [
                (c["a"], c["b"]) for c in qc_checks.coupling_candidates(
                    glossary, graph, hyp_id, exempt_texts=_pv_exempt)]),
            prime=_prime_once("coupling"))
        n = len(ks)
        _mark_judged("coupling", ks, fails, glossary, passed_only=True)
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
                client, graph, glossary, workers, hyp_id=hyp_id,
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
            client, _cluster_pairs(graph, topic, glossary, hyp_id),
            glossary, workers, only=_resume_only("cluster", list(cl_ids)),
            prime=_prime_once("cluster"),
            geometry=qc_checks.pair_geometry(glossary, graph, hyp_id))
        n = len(ks)
        _mark_judged("cluster", ks, fails, glossary, passed_only=True)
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
                client, _cluster_pairs(graph, topic, glossary, hyp_id),
                glossary, workers, only=retried,
                prime=_prime_once("cluster"),
                geometry=qc_checks.pair_geometry(glossary, graph, hyp_id))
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
            only=_resume_only("restatement",
                              [(e["source"], e["target"]) for e in graph["edges"]]
                              + sorted(conj_pairs)),
            prime=_prime_once("restatement"))
        n = len(ks)
        _mark_judged("restatement", ks, fails, glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, fbn, retried = defaultdict(list), defaultdict(set), set()
            for f in fails:
                retried.add((f["source"], f["target"]))
                nn, o, rel = _nrole(f["source"], f["target"])
                fbn[owner[nn]].add(nn)
                if (f["source"], f["target"]) in conj_pairs:
                    fb[owner[nn]].append(
                        f"- your proposition for {nn} merely REWORDS {rel} "
                        f"({glossary[o]!r}) — {f['note']}; "
                        + ("write a PART of what that whole MEANS: one "
                           "concrete condition or way, more specific than "
                           "the whole and never a rewording of it"
                           if nn == f["source"] else
                           "write the whole as ONE claim settled by its "
                           "parts together, without restating any part"))
                elif f.get("kind") == "rewording":
                    fb[owner[nn]].append(
                        f"- your proposition for {nn} merely REWORDS the "
                        f"claim it is strictly joined to "
                        f"({glossary[o]!r}) — {f['note']}; "
                        f"restate it one level MORE CONCRETE: the specific "
                        f"document, record, measurement, or dated act "
                        + ("from which that claim follows with certainty"
                           if nn == f["source"] else
                           "that follows from that claim with certainty"))
                else:
                    fb[owner[nn]].append(
                        f"- your proposition for {nn} is "
                        f"essentially a restatement, negation, or verdict "
                        f"on {rel} "
                        f"({glossary[o]!r}) — {f['note']}; "
                        f"write a genuinely different "
                        f"{'cause' if nn == f['source'] else 'effect'} "
                        f"(different condition, actor, "
                        f"mechanism).{_terr(nn)}")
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
    g_after_coparent = dict(glossary)

    # ── 3. generate reasons + blurbs (FUZZY mode only) ────────────────────
    setctx("decorate:3-reasons")
    causal_keys = [k for k, e in emap.items() if not qc_checks._is_legacy_strict(e)]

    def _unreasoned():
        """Causal edges with no reason text at all — generation failed
        per-edge (or a whole chunk's call errored). These skip the edge gate,
        get template-only fuzzy, and are retried by healing rounds. In the
        NON-FUZZY mode nothing generates reasons, so nothing counts."""
        if not fuzzy:
            return []
        return sorted(k for k in causal_keys if k not in lr_reasons)

    if fuzzy:
        # A resumed run preloads checkpointed reasons/blurbs and generates
        # only what is missing (only= per chunk; covered chunks skipped).
        # Annotation seeds (relations written with the props) arrive the same way,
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
                       if narr[(e["source"], e["target"])] in cown
                       and not qc_checks._is_legacy_strict(e)} - set(lr_reasons)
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
        lines.append(f"edge reasons: {len(lr_reasons)} causal edges"
                     + (f" ({len(unre)} unreasoned after per-edge retry)"
                        if unre else ""))
        internal = reasons.internal_ids(graph)
        node_of = {n["id"]: n for n in graph["nodes"]}
        # resume: only nodes still missing a blurb are generated — a
        # partially-covered chunk keeps its checkpoint-preserved blurbs
        # (they join the used-source context) instead of being overwritten
        def _bmissing(c):
            return {nid for nid in c["own"]
                    if reasons.blurb_eligible(node_of[nid], semantics)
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
                    used=list(prior_reasons.values()) or None, only=m,
                    semantics=semantics),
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
                             only=_bmissing(c), semantics=semantics), {})
                prior_reasons.update(d)
                used.extend(d.values())
        lines.append(f"prior blurbs: {len(prior_reasons)} nodes"
                     + (f" ({len(chunks) - len(bchunks)} chunk(s) preloaded)"
                        if len(bchunks) < len(chunks) else ""))
        if is_cg:
            # ── 3c. evidence text (serial: observations join the used list),
            #        gate text, constituent text — a resume preloads the
            #        checkpointed texts and generates only what is missing ──
            setctx("decorate:3c-evidence")
            pl = preload or {}
            ev_ids = {nid for nid in graph.get("evidence") or {}
                      if nid in glossary
                      and graph["evidence"][nid].get("p_if") is not None}
            evidence_texts.update({k: v for k, v in
                                   (pl.get("evidence_texts") or {}).items()
                                   if k in ev_ids})
            gate_texts.update({k: v for k, v in
                               (pl.get("gate_texts") or {}).items()
                               if k in gate_keys})
            conj_keys = {(s, g["target"])
                         for g in graph.get("conjunctions") or []
                         if g.get("operator") for s in g["sources"]}
            constituent_texts.update({k: v for k, v in
                                      (pl.get("constituent_texts") or {}).items()
                                      if k in conj_keys})
            n_pre = len(evidence_texts) + len(gate_texts) + len(constituent_texts)
            used_obs = (list(prior_reasons.values())
                        + [v["observation"] for v in evidence_texts.values()])
            for c in chunks:
                miss = {nid for nid in c["own"]
                        if nid in ev_ids and nid not in evidence_texts}
                if not miss:
                    continue
                d = _try(f"evidence text for {c['id']}",
                         lambda c=c, m=miss: reasons.evidence_chunk(
                             client, graph, c, glossary, topic,
                             used=used_obs, only=m), {})
                evidence_texts.update(d)
                used_obs.extend(v["observation"] for v in d.values())
            lines.append(f"evidence text: {len(evidence_texts)} of "
                         f"{len(ev_ids)} evidence nodes"
                         + (f" ({n_pre} text(s) preloaded)" if n_pre else ""))
            gmiss = {k for k in gate_keys if k not in gate_texts}
            if gmiss:
                res = _parallel({c["id"]: (lambda c=c: _try(
                    f"gate text for {c['id']}",
                    lambda: reasons.gate_texts_chunk(client, graph, c,
                                                     glossary, topic,
                                                     only=gmiss), {}))
                    for c in chunks if any(k[0] in c["own"] for k in gmiss)},
                    workers)
                for d in res.values():
                    gate_texts.update(d)
            if gate_keys:
                lines.append(f"gate text: {len(gate_texts)} of "
                             f"{len(gate_keys)} gates")
            cmiss = {k for k in conj_keys if k not in constituent_texts}
            if cmiss:
                res = _parallel({c["id"]: (lambda c=c: _try(
                    f"constituent text for {c['id']}",
                    lambda: reasons.constituent_texts_chunk(
                        client, graph, c, glossary, topic, only=cmiss), {}))
                    for c in chunks if any(k[1] in c["own"] for k in cmiss)},
                    workers)
                for d in res.values():
                    constituent_texts.update(d)
            if conj_keys:
                lines.append(f"constituent text: {len(constituent_texts)} "
                             f"of {len(conj_keys)} parts")
    else:
        lines.append("mode: NON-FUZZY — reasons/blurbs and their gates "
                     "skipped (gold ships template-only fuzzy)")
    if ckpt:
        ckpt("post-generation", lr_reasons, prior_reasons, extras=_extras())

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
                    only=only, semantics=semantics), {}))

    def regen_evidence(fb_by_chunk, only_by_chunk):
        """Regenerate the evidence text of the flagged nodes (cid -> node
        ids), with every other observation as used-instrument context."""
        for cid, fb in fb_by_chunk.items():
            only = only_by_chunk.get(cid) or set()
            other = [v["observation"] for nid, v in evidence_texts.items()
                     if nid not in only] + list(prior_reasons.values())
            evidence_texts.update(_try(
                f"evidence regen for {cid}",
                lambda cid=cid, fb=fb, only=only, other=other:
                reasons.evidence_chunk(client, graph, by_id[cid], glossary,
                                       topic, used=other, feedback=fb,
                                       only=only), {}))

    def regen_gate_texts(fb_by_chunk, only_by_chunk):
        for cid, fb in fb_by_chunk.items():
            gate_texts.update(_try(
                f"gate text regen for {cid}",
                lambda cid=cid, fb=fb, only=only_by_chunk.get(cid):
                reasons.gate_texts_chunk(client, graph, by_id[cid], glossary,
                                         topic, feedback=fb, only=only), {}))

    # ── 3b. deterministic blurb source-variety net ────────────────────────
    # The first actual VERIFICATION of source variety — until now the
    # global no-shared-sources constraint rested on prompt trust plus the
    # serial used-list (which --batch drops entirely). Runs like the other
    # deterministic checks: always (gates or not), zero judge calls. On a
    # collision the LATER node's chunk regenerates with the collision
    # quoted; the earlier blurb keeps its text (mirrors dedup).
    # Under a 1.2 document the evidence OBSERVATIONS join the net (keyed
    # "<node>/evidence"): one instrument reporting on two claims, or on a
    # claim and vouching in another's blurb, correlates them the same way.
    _EV_SUFFIX = "/evidence"

    def _variety_sources():
        src = dict(prior_reasons)
        src.update({f"{nid}{_EV_SUFFIX}": v["observation"]
                    for nid, v in evidence_texts.items()})
        return src

    def _vbase(k):
        return k[:-len(_EV_SUFFIX)] if k.endswith(_EV_SUFFIX) else k

    def _variety_all():
        """The variety net over blurbs + observations, minus pairs that are
        one claim's own two texts (its blurb and its observation share the
        claim's subject by construction — no cross-claim correlation)."""
        return [f for f in qc_checks.blurb_variety(_variety_sources(), graph,
                                                   exempt_texts=_pv_exempt)
                if _vbase(f["nodes"][0]) != _vbase(f["nodes"][1])]

    if fuzzy and (prior_reasons or evidence_texts):
        setctx("decorate:3b-blurb-variety")
        vall = _variety_all()
        vfails = [f for f in vall if f["level"] == "failure"]
        vwarns = [f for f in vall if f["level"] == "warning"]
        vrem = []
        if vfails:
            order = {nid: i for i, c in enumerate(chunks)
                     for nid in c["own"]}
            _base = _vbase
            vfb, vonly = defaultdict(list), defaultdict(set)
            efb, eonly = defaultdict(list), defaultdict(set)
            for f in vfails:
                a, b = f["nodes"]
                # rewrite the entry whose claim is the less bound of the two
                later = min(a, b, key=lambda n: (_repair_cost(_base(n)),
                                                 -order.get(_base(n), 0), n))
                nid = _base(later)
                if nid not in owner:
                    continue
                if later.endswith(_EV_SUFFIX):
                    eonly[owner[nid]].add(nid)
                    efb[owner[nid]].append(
                        f"- your observation for {nid} shares the "
                        f"instrument or wording {f['phrase']!r} with "
                        f"another entry — use a clearly DIFFERENT "
                        f"instrument and source")
                else:
                    vonly[owner[nid]].add(nid)
                    vfb[owner[nid]].append(
                        f"- your blurb for {nid} shares the source or "
                        f"wording {f['phrase']!r} with another claim's "
                        f"blurb — attribute this claim to a clearly "
                        f"DIFFERENT source (different institution, person, "
                        f"and phrasing)")
            if vfb:
                regen_blurbs({cid: "\n".join(dict.fromkeys(v))
                              for cid, v in vfb.items()}, vonly)
            if efb:
                regen_evidence({cid: "\n".join(dict.fromkeys(v))
                                for cid, v in efb.items()}, eonly)
            vrem = [f for f in _variety_all() if f["level"] == "failure"]
        report["blurb_variety"] = {"checked": len(prior_reasons)
                                   + len(evidence_texts),
                                   "failures": vfails, "warnings": vwarns,
                                   "remaining": vrem}
        lines.append(f"blurb variety net: {len(prior_reasons)} blurbs"
                     + (f" + {len(evidence_texts)} observations"
                        if evidence_texts else "")
                     + f", {len(vfails)} collision(s), {len(vwarns)} "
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
            only=_resume_only("edge", list(lr_reasons)),
            prime=_prime_once("edge"), semantics=semantics)
        n = len(ks)
        _mark_judged("edge", ks, fails, glossary, passed_only=True)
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
                    nn, o, rel = _nrole(f["source"], f["target"])
                    fbn[owner[nn]].add(nn)
                    fb[owner[nn]].append(
                        f"- your proposition for {nn} is essentially "
                        f"a restatement or negation of {rel} "
                        f"({glossary[o]!r}) — write a genuinely "
                        f"different {'cause' if nn == f['source'] else 'effect'} "
                        f"(different condition, actor, mechanism)")
                repair_chunks({cid: "\n".join(v) for cid, v in fb.items()},
                              dict(fbn))
                glossary = glossary_now()
                changed = {nid for f in rest
                           for nid in by_id[owner[narr[(f["source"], f["target"])]]]["own"]}
                # the affected chunks' blurbs were generated against the old
                # propositions (their frames quote stale claim text) —
                # regenerate them; steps 5-6 gate the fresh ones as usual
                regen_blurbs({owner[narr[(f["source"], f["target"])]]:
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
                nc = owner[narr[(f["source"], f["target"])]]
                regen[nc].append(
                    f"- edge {f['source']} -> {f['target']}: {f['note']}; "
                    f"{_must_read(emap[(f['source'], f['target'])])}")
                regen_keys[nc].add((f["source"], f["target"]))
            for s, t in list(lr_reasons):
                if s in changed or t in changed:
                    regen.setdefault(owner[narr[(s, t)]], [])
                    regen_keys[owner[narr[(s, t)]]].add((s, t))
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
                prime=_prime_once("edge"), semantics=semantics)
            _mark_judged("edge", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
            rem, adv2 = _split_advisory(rem)
            advisory += adv2
        report["edge_gate"] = {
            "checked": n, "failures": fails, "remaining": rem,
            "advisory": advisory, "gate_errors": errs,
            "inhibiting_edges_checked": sum(
                1 for k in lr_reasons if k in emap
                and (emap[k].get("lr") or 1.0) < 1.0)}
        lines.append(f"edge gate: {n} edges, {len(fails)} flagged "
                     f"({len([f for f in fails if f.get('kind') == 'restatement'])} "
                     f"restatements, "
                     f"{len([f for f in fails if f.get('kind') == 'mismatch'])} "
                     f"as-stated mismatches), {len(advisory)} advisory, "
                     f"{len(rem)} remaining")

    # ── 5. blind prior gate (blurb alone → probability band) ──────────────
    # Under the factors semantics the blurb is a sourceless band stance, so
    # steps 5 and 6 retire (ruling 2026-10-08); the observation gate (5c)
    # takes the blurb gate's place on the virtual evidence.
    setctx("decorate:5-prior-gate")
    if gates and prior_reasons and blurb_gates_on:
        ks, fails = qc_checks.run_prior_gate(
            client, graph, prior_reasons, workers,
            only=_resume_only("prior", list(prior_reasons)),
            prime=_prime_once("prior"), semantics=semantics)
        n = len(ks)
        _mark_judged("prior", ks, fails, glossary, passed_only=True)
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
                prime=_prime_once("prior"), semantics=semantics)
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
    if gates and prior_reasons and blurb_gates_on:
        ks, fails = qc_checks.run_blurb_gate(
            client, graph, glossary, prior_reasons, workers,
            only=_resume_only("blurb", list(prior_reasons)),
            prime=_prime_once("blurb"), semantics=semantics)
        n = len(ks)
        _mark_judged("blurb", ks, fails, glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, ids = defaultdict(list), set()
            onl = defaultdict(set)
            for f in fails:
                ids.add(f["node"])
                onl[owner[f["node"]]].add(f["node"])
                fb[owner[f["node"]]].append(
                    f"- {f['node']}: {f['note']}; "
                    + ("restate as a plain starting-credence stance that "
                       "neither cites nor leans on any listed cause"
                       if semantics == "factors" else
                       "restate as a background rate that sets the case's "
                       "listed causes aside explicitly (how often such an "
                       "outcome comes about absent any of them)"))
            regen_blurbs({cid: "\n".join(v) for cid, v in fb.items()}, onl)
            ks2, rem = qc_checks.run_blurb_gate(
                client, graph, glossary, prior_reasons, workers, only=ids,
                prime=_prime_once("blurb"), semantics=semantics)
            _mark_judged("blurb", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["blurb_gate"] = {"checked": n, "failures": fails,
                                "remaining": rem, "gate_errors": errs}
        lines.append(f"blurb gate: {n} internal blurbs, {len(fails)} "
                     f"flagged, {len(rem)} remaining")

    # ── 5b. blind evidence gate (observation + two likelihoods → rows) ────
    if gates and evidence_texts:
        setctx("decorate:5b-evidence-gate")
        ks, fails = qc_checks.run_evidence_gate(
            client, graph, glossary, evidence_texts, workers,
            only=_resume_only("evidence", list(evidence_texts)),
            prime=_prime_once("evidence"))
        n = len(ks)
        _mark_judged("evidence", ks, fails, glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, ids, onl = defaultdict(list), set(), defaultdict(set)
            for f in fails:
                ids.add(f["node"])
                onl[owner[f["node"]]].add(f["node"])
                fb[owner[f["node"]]].append(f"- {f['node']}: {f['note']}")
            regen_evidence({cid: "\n".join(v) for cid, v in fb.items()}, onl)
            ks2, rem = qc_checks.run_evidence_gate(
                client, graph, glossary, evidence_texts, workers, only=ids,
                prime=_prime_once("evidence"))
            _mark_judged("evidence", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["evidence_gate"] = {"checked": n, "failures": fails,
                                   "remaining": rem, "gate_errors": errs}
        lines.append(f"evidence gate: {n} observations, {len(fails)} "
                     f"flagged, {len(rem)} remaining")

    # ── 5c. blind observation gate (the fact on file vs the claim's linked
    #      claims — the instrument must read on its own claim only) ───────
    if gates and evidence_texts:
        setctx("decorate:5c-observation-gate")
        ks, fails = qc_checks.run_observation_gate(
            client, graph, glossary, evidence_texts, workers,
            only=_resume_only("observation", list(evidence_texts)),
            prime=_prime_once("observation"))
        n = len(ks)
        _mark_judged("observation", ks, fails, glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        rem = []
        if fails:
            fb, ids, onl = defaultdict(list), set(), defaultdict(set)
            for f in fails:
                ids.add(f["node"])
                onl[owner[f["node"]]].add(f["node"])
                fb[owner[f["node"]]].append(
                    f"- your observation for {f['node']} rests on a LINKED "
                    f"claim ({f['note']}); the instrument must read on this "
                    f"claim's own condition through its own record — cite, "
                    f"presuppose or report nothing of its causes, effects, "
                    f"fellow parts or gates")
            regen_evidence({cid: "\n".join(v) for cid, v in fb.items()}, onl)
            ks2, rem = qc_checks.run_observation_gate(
                client, graph, glossary, evidence_texts, workers, only=ids,
                prime=_prime_once("observation"))
            _mark_judged("observation", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
        report["observation_gate"] = {"checked": n, "failures": fails,
                                      "remaining": rem, "gate_errors": errs}
        lines.append(f"observation gate: {n} observations, {len(fails)} "
                     f"flagged, {len(rem)} remaining")

    # ── 4b. blind gate-text gate (the gated factor pair) ──────────────────
    if gates and gate_texts:
        setctx("decorate:4b-gate-text-gate")
        ks, fails = qc_checks.run_gate_text_gate(
            client, graph, glossary, gate_texts, workers,
            only=_resume_only("gate_text", list(gate_texts)),
            prime=_prime_once("gate_text"))
        n = len(ks)
        _mark_judged("gate_text", ks, fails, glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        fails, advisory = _split_advisory(fails)
        rem = []
        if fails:
            fb, keys, onl = defaultdict(list), set(), defaultdict(set)
            for f in fails:
                key = (f["gate"], f["source"], f["target"])
                keys.add(key)
                onl[owner[f["gate"]]].add(key)
                g = gate_keys[key]
                fb[owner[f["gate"]]].append(
                    f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
                    f"{f['note']}; while the gate holds the cause "
                    f"{C.factor_phrase(g['up'], g['down'], 'the outcome')}")
            regen_gate_texts({cid: "\n".join(v) for cid, v in fb.items()}, onl)
            ks2, rem = qc_checks.run_gate_text_gate(
                client, graph, glossary, gate_texts, workers, only=keys,
                prime=_prime_once("gate_text"))
            _mark_judged("gate_text", ks2, rem, glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
            rem, adv2 = _split_advisory(rem)
            advisory += adv2
        report["gate_text_gate"] = {"checked": n, "failures": fails,
                                    "remaining": rem, "advisory": advisory,
                                    "gate_errors": errs}
        lines.append(f"gate-text gate: {n} gates, {len(fails)} flagged, "
                     f"{len(advisory)} advisory, {len(rem)} remaining")
    if ckpt:
        ckpt("post-gates", lr_reasons, prior_reasons, extras=_extras())

    # ── 7. verification — measure the final text ──────────────────────────
    # Same-gate re-checks only prove a repair satisfied the gate that
    # demanded it. Repairs made after a check has run are otherwise never
    # re-examined by that check (a step-4 re-annotation is invisible to the
    # deterministic checks and the co-parent gate; a step-6 blurb rewrite is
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
                    prev.get("coparent_recheck", {}).get("failures", [])}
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
               "dangling": qc_checks.dangling_refs(gl, skip={hyp_id}),
               "verdict": qc_checks.verdict_shaped(gl, skip={hyp_id}),
               "prop_variety": [f for f in _pv_check(gl)
                                if f["level"] == "failure"],
               "stale_blurb_frames": sorted(
                   nid for nid, b in prior_reasons.items()
                   if nid in gl and not reasons.frame_ok(b, gl[nid])),
               "blurb_variety": (
                   [f for f in _variety_all() if f["level"] == "failure"]
                   if (prior_reasons or evidence_texts) else [])}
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
            touched |= _uncovered("coparent",
                                  (t for t, ss in mpt.items() if t in gl
                                   and all(s in gl for s in ss)))
            if touched:
                ks_s, sib = qc_checks.run_coparent_gate(
                    client, graph, gl, workers, only=touched,
                    prime=_prime_once("coparent"))
                _mark_judged("coparent", ks_s, sib, gl)
                sib, verrs = _split_gate_errors(sib)
                ver["coparent_recheck"] = {"checked": len(ks_s),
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
                            gl, graph, hyp_id, exempt_texts=_pv_exempt)}
            ckeys = {k for k in cand_now
                     if k[0] in changed or k[1] in changed
                     or k in prev_coup}
            ckeys |= _uncovered("coupling", cand_now)
            if ckeys:
                ks_c, cf = qc_checks.run_coupling_gate(
                    client, graph, gl, workers, hyp_id=hyp_id,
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
                    client, _cluster_pairs(graph, topic, gl, hyp_id),
                    gl, workers, only=clkeys,
                    prime=_prime_once("cluster"),
                    geometry=qc_checks.pair_geometry(gl, graph, hyp_id))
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
                    prime=_prime_once("edge"), semantics=semantics)
                _mark_judged("edge", ks_e, ef, gl)
                ef, verrs = _split_gate_errors(ef)
                ef, vadv = _split_advisory(ef)
                ver["edge_recheck"] = {"checked": len(ks_e),
                                       "failures": ef, "advisory": vadv,
                                       "gate_errors": verrs}
            # restatement recheck (judge client): causal edges whose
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
            if recheck_b and blurb_gates_on:
                ks_p, pf = qc_checks.run_prior_gate(
                    client, graph, prior_reasons, workers, only=recheck_b,
                    prime=_prime_once("prior"), semantics=semantics)
                _mark_judged("prior", ks_p, pf, gl)
                pf, verrs = _split_gate_errors(pf)
                ver["prior_recheck"] = {"checked": len(ks_p),
                                        "failures": pf,
                                        "gate_errors": verrs}
                ks_b, bf = qc_checks.run_blurb_gate(
                    client, graph, gl, prior_reasons, workers,
                    only=recheck_b, prime=_prime_once("blurb"),
                    semantics=semantics)
                _mark_judged("blurb", ks_b, bf, gl)
                bf, verrs = _split_gate_errors(bf)
                ver["blurb_recheck"] = {"checked": len(ks_b),
                                        "failures": bf,
                                        "gate_errors": verrs}
            # evidence / gate-text rechecks (1.2 documents): an item whose
            # claim text or own text changed since it was judged, the
            # previous pass's flags, and never-judged items
            prev_ev = {f["node"] for f in
                       prev.get("evidence_recheck", {}).get("failures", [])}
            ekeys = {nid for nid in evidence_texts
                     if nid in changed or nid in prev_ev}
            ekeys |= _uncovered("evidence", evidence_texts)
            if ekeys:
                ks_v, vf = qc_checks.run_evidence_gate(
                    client, graph, gl, evidence_texts, workers, only=ekeys,
                    prime=_prime_once("evidence"))
                _mark_judged("evidence", ks_v, vf, gl)
                vf, verrs = _split_gate_errors(vf)
                ver["evidence_recheck"] = {"checked": len(ks_v),
                                           "failures": vf,
                                           "gate_errors": verrs}
            # observation recheck: a claim whose own text, observation, or
            # any linked claim's text changed since it was judged, the
            # previous pass's flags, and never-judged observations
            prev_ob = {f["node"] for f in
                       prev.get("observation_recheck", {}).get("failures", [])}
            okeys = {nid for nid in evidence_texts
                     if nid in changed or nid in prev_ob
                     or any(k in changed for k in linked_of.get(nid, []))}
            okeys |= _uncovered("observation", evidence_texts)
            if okeys:
                ks_o, of = qc_checks.run_observation_gate(
                    client, graph, gl, evidence_texts, workers, only=okeys,
                    prime=_prime_once("observation"))
                _mark_judged("observation", ks_o, of, gl)
                of, verrs = _split_gate_errors(of)
                ver["observation_recheck"] = {"checked": len(ks_o),
                                              "failures": of,
                                              "gate_errors": verrs}
            prev_gt = {(f["gate"], f["source"], f["target"]) for f in
                       prev.get("gate_text_recheck", {}).get("failures", [])}
            gkeys = {k for k in gate_texts
                     if any(n in changed for n in k) or k in prev_gt}
            gkeys |= _uncovered("gate_text", gate_texts)
            if gkeys:
                ks_g, gf = qc_checks.run_gate_text_gate(
                    client, graph, gl, gate_texts, workers, only=gkeys,
                    prime=_prime_once("gate_text"))
                _mark_judged("gate_text", ks_g, gf, gl)
                gf, verrs = _split_gate_errors(gf)
                gf, gadv = _split_advisory(gf)
                ver["gate_text_recheck"] = {"checked": len(ks_g),
                                            "failures": gf, "advisory": gadv,
                                            "gate_errors": verrs}
            # final-text coverage per gate family: an item is covered iff
            # its CURRENT text carries a successful judgment
            fams = {
                "edge_gate": ("edge", set(lr_reasons)),
                "restatement_gate": (
                    "restatement",
                    {(e["source"], e["target"]) for e in graph["edges"]
                     if e["source"] in gl and e["target"] in gl}),
                "coparent_gate": ("coparent",
                                 {t for t, ss in mpt.items() if t in gl
                                  and all(s in gl for s in ss)}),
                "undercut_gate": ("undercut", set(live_uf)),
                "coupling_gate": ("coupling", cand_now),
                "cluster_gate": ("cluster",
                                 {k for k, ids in cl_ids.items()
                                  if all(n in gl for n in ids)}),
                "prior_gate": ("prior", set(prior_reasons)
                               if blurb_gates_on else set()),
                "blurb_gate": ("blurb", {nid for nid in prior_reasons
                                         if kids_of.get(nid)}
                               if blurb_gates_on else set()),
                "evidence_gate": ("evidence", set(evidence_texts)),
                "observation_gate": ("observation",
                                     {nid for nid in evidence_texts
                                      if linked_of.get(nid)}),
                "gate_text_gate": ("gate_text", set(gate_texts)),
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
                      for k in ("coparent_recheck", "undercut_recheck",
                                "coupling_recheck", "cluster_recheck",
                                "edge_recheck", "prior_recheck",
                                "blurb_recheck", "restatement_recheck",
                                "evidence_recheck", "observation_recheck",
                                "gate_text_recheck")))

    # lr state the edge gate signed off on (unchanged since step 4: steps
    # 5-6 touch only blurbs), so the first sweep's reason-diff is empty.
    # The main gates' RESIDUALS seed the sweep: every still-flagged item
    # gets one independent re-judgment, and healing rounds can target it.
    prev0 = {
        "edge_recheck": {"failures":
                         report.get("edge_gate", {}).get("remaining", [])},
        "coparent_recheck": {"failures":
                            report.get("coparent_gate", {}).get("remaining",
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
        "evidence_recheck": {"failures":
                             report.get("evidence_gate",
                                        {}).get("remaining", [])},
        "observation_recheck": {"failures":
                                report.get("observation_gate",
                                           {}).get("remaining", [])},
        "gate_text_recheck": {"failures":
                              report.get("gate_text_gate",
                                         {}).get("remaining", [])},
    }
    ver, glossary = _verification(g_after_coparent, b_after_prior,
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
            nn, o, rel = _nrole(f["source"], f["target"])
            if nn not in owner:
                continue
            flagged.append((("prop", nn), "negation",
                f"- your proposition for {nn} is a near-{f['kind']} "
                f"of {rel} ({glossary[o]!r}) — write a genuinely different "
                f"{'cause' if nn == f['source'] else 'effect'}.{_terr(nn)}"))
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
                    f"question ({f['phrase']!r}) — state the condition, "
                    f"act, or event itself instead"))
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
        for f in ver.get("coparent_recheck", {}).get("failures", []):
            for nid in _repair_rest(f["offending"]):
                if nid in owner:
                    flagged.append((("prop", nid), "coparent",
                        f"- {nid} is correlated with a co-parent cause "
                        f"({f['note']}); replace it with a genuinely "
                        f"different KIND of causal factor, off that "
                        f"path.{_terr(nid)}"))
        for f in ver.get("undercut_recheck", {}).get("failures", []):
            s, t = f["edge"]
            # the most-bound family member keeps its text (main-pass rule)
            for nid in _repair_rest(f["offending"]):
                if nid in owner:
                    flagged.append((("prop", nid), "undercut",
                        gating.repair_line(
                            nid, s, t, f["note"],
                            gating.effect_of(graph, nid, s, t)) + _terr(nid)))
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
                nn, o, rel = _nrole(f["source"], f["target"])
                if nn not in owner:
                    continue
                flagged.append((("prop", nn), "restatement",
                    f"- your proposition for {nn} is essentially a "
                    f"restatement of {rel} — write a genuinely different "
                    f"{'cause' if nn == f['source'] else 'effect'}"))
            else:
                flagged.append(
                    (("reason", (f["source"], f["target"])),
                     f.get("kind", "edge"),
                     f"- edge {f['source']} -> {f['target']}: {f['note']}; "
                     f"{_must_read(emap[(f['source'], f['target'])])}"))
        for f in ver.get("restatement_recheck", {}).get("failures", []):
            nn, o, rel = _nrole(f["source"], f["target"])
            if nn not in owner:
                continue
            if (f["source"], f["target"]) in conj_pairs:
                flagged.append((("prop", nn), "restatement",
                    f"- your proposition for {nn} merely REWORDS {rel} "
                    f"({f.get('note', '')}) — "
                    + ("write a PART of what that whole MEANS: one concrete "
                       "condition or way, more specific than the whole and "
                       "never a rewording of it" if nn == f["source"] else
                       "write the whole as ONE claim settled by its parts "
                       "together, without restating any part")))
            elif f.get("kind") == "rewording":
                flagged.append((("prop", nn), "restatement",
                    f"- your proposition for {nn} merely REWORDS {rel} "
                    f"({f.get('note', '')}) — restate it one level MORE "
                    f"CONCRETE: the specific document, decision, "
                    f"arrangement, or dated act "
                    + ("from which that claim follows" if nn == f["source"]
                       else "that follows from that claim")))
            else:
                flagged.append((("prop", nn), "restatement",
                    f"- your proposition for {nn} is essentially a "
                    f"restatement, negation, or verdict on {rel} "
                    f"({f.get('note', '')}) — write a genuinely different "
                    f"{'cause' if nn == f['source'] else 'effect'}"))
        for nid in ver["stale_blurb_frames"]:
            if nid in owner:
                flagged.append((("blurb", nid), "stale_frame",
                    f"- the blurb frame for {nid} quotes outdated claim "
                    f"text; write a fresh blurb for the current claim"))
        for f in ver["blurb_variety"]:
            # repair the member whose claim is the less bound of the two
            # (the other keeps its text). An observation (key
            # "<node>/evidence") routes to the evidence family; a blurb to
            # the blurb family
            later = min(f["nodes"], key=lambda n: (
                _repair_cost(_vbase(n)),
                -cidx.get(owner.get(_vbase(n)), -1), n))
            other = next(x for x in f["nodes"] if x != later)
            if later.endswith(_EV_SUFFIX):
                nid = later[:-len(_EV_SUFFIX)]
                if nid in owner:
                    flagged.append((("evidence", nid), "variety",
                        f"- your observation for {nid} shares the "
                        f"instrument or wording {f['phrase']!r} with "
                        f"another entry ({other}) — use a clearly "
                        f"DIFFERENT instrument and source"))
            elif later in owner:
                flagged.append((("blurb", later), "variety",
                    f"- your blurb for {later} shares the source or wording "
                    f"{f['phrase']!r} with the blurb for {other} — "
                    f"attribute this claim to a clearly DIFFERENT source "
                    f"(different institution, person, and phrasing)"))
        for f in ver.get("prior_recheck", {}).get("failures", []):
            if f["node"] in owner:
                flagged.append((("blurb", f["node"]), "prior_gate",
                    f"- {f['node']}: {f['note']}"))
        for f in ver.get("blurb_recheck", {}).get("failures", []):
            if f["node"] in owner:
                flagged.append((("blurb", f["node"]), "blurb_gate",
                    f"- {f['node']}: {f['note']}; "
                    + ("restate as a plain starting-credence stance that "
                       "neither cites nor leans on any listed cause"
                       if semantics == "factors" else
                       "restate as a background rate that sets the case's "
                       "listed causes aside")))
        # 1.2 families: evidence text and gate text residuals
        for f in ver.get("evidence_recheck", {}).get("failures", []):
            if f["node"] in owner:
                flagged.append((("evidence", f["node"]), "evidence_gate",
                    f"- {f['node']}: {f['note']}"))
        for f in ver.get("observation_recheck", {}).get("failures", []):
            if f["node"] in owner:
                flagged.append((("evidence", f["node"]), "observation_gate",
                    f"- your observation for {f['node']} rests on a linked "
                    f"claim ({f['note']}); the instrument must read on this "
                    f"claim's own condition only"))
        for f in ver.get("gate_text_recheck", {}).get("failures", []):
            key = (f["gate"], f["source"], f["target"])
            if key in gate_keys and f["gate"] in owner:
                g = gate_keys[key]
                flagged.append((("gate_text", key), f.get("kind", "gate_text"),
                    f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
                    f"{f['note']}; while the gate holds the cause "
                    f"{C.factor_phrase(g['up'], g['down'], 'the outcome')}"))

        # ── ratchet: accumulate feedback per item; revert text when a
        # repair traded one violation kind for a new one
        cur = {"prop": lambda i: glossary.get(i),
               "reason": lambda i: lr_reasons.get(i),
               "blurb": lambda i: prior_reasons.get(i),
               "evidence": lambda i: evidence_texts.get(i),
               "gate_text": lambda i: gate_texts.get(i)}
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
                elif key[0] == "evidence":
                    evidence_texts[key[1]] = base
                elif key[0] == "gate_text":
                    gate_texts[key[1]] = base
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
        efb, eonly = defaultdict(list), defaultdict(set)
        gfb, gonly = defaultdict(list), defaultdict(set)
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
                regen_fb[owner[narr[ident]]].extend(fb_lines)
                regen_fb_keys[owner[narr[ident]]].add(ident)
            elif group == "evidence":
                eonly[owner[ident]].add(ident)
                efb[owner[ident]].extend(fb_lines)
            elif group == "gate_text":
                gonly[owner[ident[0]]].add(ident)
                gfb[owner[ident[0]]].extend(fb_lines)
            else:
                bonly[owner[ident]].add(ident)
                bfb[owner[ident]].extend(fb_lines)
        # nothing left to do (every remaining finding parked, no reverts,
        # no missing reasons): stop burning verify rounds on frozen text
        if (not (fb or regen_fb or bfb or efb or gfb or reverted)
                and not _unreasoned()):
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
                regen_fb.setdefault(owner[narr[(s, t)]], [])
                regen_fb_keys[owner[narr[(s, t)]]].add((s, t))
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
            gen_missing[owner[narr[(s, t)]]].add((s, t))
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
        # evidence whose own claim was rewritten this round, and gate texts
        # whose endpoints were, regenerate alongside the routed findings
        for nid in changed:
            if nid in owner and nid in evidence_texts:
                eonly[owner[nid]].add(nid)
                efb.setdefault(owner[nid], []).append(
                    f"- the claim for {nid} was rewritten; write a fresh "
                    f"observation for its current text")
        for key in list(gate_texts):
            if any(n in changed for n in key) and key[0] in owner:
                gonly[owner[key[0]]].add(key)
                gfb.setdefault(owner[key[0]], [])
        if efb:
            regen_evidence({cid: "\n".join(dict.fromkeys(v))
                            for cid, v in efb.items()}, eonly)
        if gfb:
            regen_gate_texts({cid: "\n".join(dict.fromkeys(v)) or None
                              for cid, v in gfb.items()}, gonly)
        # full before/after diff of everything this round touched — enough
        # to reconstruct exactly what a lower --qc-rounds run would have
        # shipped, and to study whether healing helped
        report.setdefault("healing_rounds", []).append({
            "round": rnd,
            "reannotated_chunks": sorted(fb),
            "reason_regen_chunks": sorted(regen_fb),
            "reason_gen_chunks": sorted(gen_missing),
            "blurb_regen_chunks": sorted(bfb),
            "evidence_regen_chunks": sorted(efb),
            "gate_text_regen_chunks": sorted(gfb),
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
            ckpt(f"post-heal-{rnd}", lr_reasons, prior_reasons,
                 extras=_extras())
        d_round = _delta(u_round, _usage())
        report["healing_rounds"][-1]["usage"] = d_round
        lines.append(f"qc round {rnd}: repaired {len(fb)} chunk(s), "
                     f"regenerated reasons in {len(regen_fb)} and blurbs "
                     f"in {len(bfb)}"
                     + (f", evidence in {len(efb)}, gate text in {len(gfb)}"
                        if is_cg else "")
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
    d_node = _delta(u0, u_after_node_qc)          # negation repair + co-parent gate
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
        ckpt("decorated", lr_reasons, prior_reasons, extras=_extras())
    if extras_out is not None:
        # the 1.2 text families (empty on a 0.x graph), for describe.enrich
        extras_out.update({"evidence_texts": dict(evidence_texts),
                           "gate_texts": dict(gate_texts),
                           "constituent_texts": dict(constituent_texts)})
    return glossary, prior_reasons, lr_reasons, report, lines


def _prepare(client, graph, *, seed_topic=None, domain_hint=None,
             tone_hint=None, concurrency=8,
             loadbearing_relations=False, min_node_words=None,
             max_node_words=None,
             negate_hypothesis=None, checkpoint_path=None, resume=False,
             log=print, semantics=C.DEFAULT_SEMANTICS):
    """The front half of the pipeline: chunk the graph, pick (or resume)
    the topic and hypothesis framing (stage 1), annotate + dedup (stage 2), and
    wire checkpointing. Returns the working set `run` decorates.
    `semantics` reaches the annotation calls (how edge numbers are spelled
    out in the ledger) and is recorded in the checkpoint."""
    from .schemas import ChunkAnnotation, NodeProp
    C.check_semantics(semantics)
    ann_kwargs = {"loadbearing": loadbearing_relations,
                  "min_words": min_node_words, "max_words": max_node_words}
    reason_seed = {}            # relations written by the annotation calls
    hyp_id, chunks = chunking.chunk_graph(graph)
    by_id = {c["id"]: c for c in chunks}
    ck = (_load_checkpoint(checkpoint_path, chunks, hyp_id)
          if (resume and checkpoint_path) else None)
    # Hypothesis framing (a judge-bias control): None flips a 50/50 coin —
    # deterministic when the caller has seeded the module RNG (--seed) or
    # passes an explicit bool per graph (make_benchmark). A resumed run
    # keeps the checkpointed framing.
    if ck is not None:
        negate_hypothesis = ck["negate_hypothesis"]
    elif negate_hypothesis is None:
        negate_hypothesis = random.random() < 0.5
    negate_hypothesis = bool(negate_hypothesis)
    rep = _Reporter(client, log)
    _setctx = getattr(client, "set_context", lambda *_: None)
    _setctx("topic")
    n_main = sum(c["kind"] == "main" for c in chunks)
    n_undercut = sum(c["kind"] == "gate" for c in chunks)

    # ── Stage 1: topic + branch subtopics ────────────────────────────────
    if ck is not None:
        from .schemas import Topic
        topic = Topic(**ck["topic"])
    else:
        topic = topic_select.select_topic(client, graph,
                                          seed_topic=seed_topic,
                                          domain_hint=domain_hint,
                                          tone_hint=tone_hint,
                                          negate_hypothesis=negate_hypothesis)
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
        f"hypothesis framing: {'negation' if negate_hypothesis else 'affirmative'}",
        f"hypothesis: {_trunc(topic.hypothesis, 120)}",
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

    # ── Stage 2: annotate (one node per call, hypothesis outward) + dedup ──
    base_strands, _ = _strand_map(graph, topic)
    branch_labels = {s["label"] for s in base_strands}
    if ck is not None:
        annotations = {cid: ChunkAnnotation(
            theme=a["theme"],
            propositions=[NodeProp(node_id=nid, proposition=p)
                          for nid, p in a["propositions"].items()])
            for cid, a in ck["annotations"].items()}
        reason_seed = None          # a resumed run preloads from checkpoint
        n = len(chunks) - 1
        mode_line = (f"mode: RESUMED from checkpoint "
                     f"(stage {ck['stage']!r} — annotation reused)")
        if ck.get("semantics") not in (None, semantics):
            # the reused texts never state the number semantics, but they
            # were generated (and their seeds judged) under other prompts
            mode_line += (f" — WARNING: checkpoint written under number "
                          f"semantics {ck['semantics']!r}, this run uses "
                          f"{semantics!r}")
    else:
        _setctx("annotate")
        annotations, n = _annotate_serial(
            client, graph, chunks, topic, hyp_id, node2domain, ann_kwargs,
            seed=reason_seed, semantics=semantics)
        mode_line = (f"annotated {n} chunk(s) one node per call, hypothesis "
                     f"outward, props + outgoing relations together")

    def reannotate(cid, only, feedback, case_props, case_reasons):
        """QC repair of the flagged nodes `only` of chunk `cid`, one node at
        a time in the chunk's call order, each against the CURRENT case
        (`case_props`: every proposition; `case_reasons`: the written
        relations) minus its own text. Unflagged chunkmates are preserved
        byte-identical. Returns the chunk's new ChunkAnnotation."""
        c = by_id[cid]
        props = {p.node_id: p.proposition
                 for p in annotations[cid].propositions}
        case = dict(case_props)
        case.setdefault(hyp_id, topic.hypothesis)
        for nid in annotate._own_order_combined(graph, c):
            if nid not in set(only) or nid == hyp_id:
                continue
            new = annotate.repair_node(
                client, graph, c, nid, topic, current=props[nid],
                feedback=feedback, case_props=case,
                case_reasons=case_reasons, strand_map=base_strands or None,
                node_strands=_node_strands_for(graph, topic, c,
                                               branch_labels) or None,
                hypothesis=topic.hypothesis, semantics=semantics,
                **ann_kwargs)
            props[nid] = case[nid] = new
        return ChunkAnnotation(theme=annotations[cid].theme,
                               propositions=[NodeProp(node_id=k,
                                                      proposition=props[k])
                                             for k in c["own"]])

    # the glossary the seeded edge texts were written against — step 3
    # keeps a seed only while BOTH its endpoint propositions still read
    # exactly like this (dedup/QC repairs invalidate; step 3 regenerates)
    seed_gl = (_build_glossary(chunks, annotations, topic, hyp_id)
               if reason_seed is not None else None)
    annotations, repaired = _dedup_glossary(chunks, annotations, reannotate,
                                            concurrency,
                                            case_reasons=reason_seed)
    glossary = _build_glossary(chunks, annotations, topic, hyp_id)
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
    def save_ckpt(stage, lr_reasons=None, prior_reasons=None, extras=None):
        if checkpoint_path:
            _write_checkpoint(checkpoint_path, stage, topic, negate_hypothesis,
                              annotations, lr_reasons, prior_reasons,
                              semantics=semantics, extras=extras)

    save_ckpt("annotated", lr_reasons=reason_seed or None)
    preload = None
    if ck is not None:
        preload = {"lr_reasons": {tuple(k.split("->", 1)): v
                                  for k, v in ck["lr_reasons"].items()},
                   "prior_reasons": dict(ck["prior_reasons"]),
                   **_checkpoint_extras(ck)}
    elif reason_seed:
        preload = {"lr_reasons": dict(reason_seed), "prior_reasons": {},
                   "lr_seed_glossary": seed_gl}
    return {"topic": topic, "negate_hypothesis": negate_hypothesis, "hyp_id": hyp_id,
            "chunks": chunks, "annotations": annotations,
            "reannotate": reannotate, "rep": rep,
            "save_ckpt": save_ckpt, "preload": preload,
            "semantics": semantics}


def run(client, graph, *, seed_topic=None, domain_hint=None, tone_hint=None,
        concurrency=8, fuzzy=True,
        lr_template=True, lr_reason=True,
        prior_template=True, prior_reason=True,
        loadbearing_relations=False, min_node_words=None, max_node_words=None,
        negate_hypothesis=None, qc=True, qc_rounds=1, judge_client=None,
        models=None, checkpoint_path=None, resume=False, log=print,
        semantics="auto", hypothesis=None, evidence_observed="true"):
    """The MAIN pipeline: graph → topic → annotate → decorate → enriched
    gold graph.

    INPUT SCHEMAS. A probability-flow 1.2 causal-graph document
    (`format: "probability-flow/causal-graph"`) is loaded through
    `nl_wrapper.causal_graph` and decorated under the "factors" semantics
    (starting-credence blurbs, two-factor relations, evidence / gate /
    constituent text); the result then also carries `document` — the
    input document with `name`/`description` written back through pf's
    writer — and `decorations`, the per-item field sidecar. `hypothesis`
    overrides the document's own. Anything else is the 0.x path (legacy
    dict or 0.x native payload) under "odds"/"lr". `semantics="auto"`
    (default) picks the schema's reading; an explicit value that does not
    fit the schema is an error.

    `semantics` (CLI `--semantics`) names what the input graph's `lr` and
    `prior` fields MEAN, and therefore how every worded rendering of them
    is phrased — see calibration.SEMANTICS. "odds" (default): `lr` is an
    odds ratio and `prior` the baseline probability given none of the
    node's causes, which is what probability-flow actually computes
    with them. "lr": the legacy likelihood-ratio / marginal-prior wording.
    The numbers themselves are never converted; the enriched gold graph
    and the QC report record the mode.

    `fuzzy=True` (default, CLI `--mode fuzzy`) is the FULL pipeline:
    propositions plus blurbs and reason pairs, all blind-QC-gated.
    `fuzzy=False` (CLI `--mode nonfuzzy`) is the NON-FUZZY pipeline:
    the proposition core only — no prior/LR text generation and none of
    the QC related to those two; the gold graph carries template-only
    fuzzy.

    `models` (optional) routes tasks to different models: a dict mapping
    task names (`client.TASK_KINDS` keys, plus "default") to an LLMClient
    instance or a "provider/model" spec string — see `client.ModelRouter`.
    `judge_client`, when given, takes precedence over a `models`
    "restatement_gate" entry (backward compatibility).

    `loadbearing_relations` (CLI `--loadbearing-relations`): node
    propositions stay strength-neutral and the edge RELATIONS carry the
    direction and strength.

    `evidence_observed` (1.x documents; CLI `--evidence-observed`): which
    outcome each virtual-evidence node's text is written for — "true" (the
    game's rule: a claim's report is on file and observed positive on its
    reveal; the default), "document" (the outcome the document records),
    or "none" (unknown: the text covers both outcomes)."""
    # Annotation is one node per call, hypothesis outward, proposition +
    # outgoing relations together (the only mode since 2026-09-03).
    if fuzzy and not (lr_template or lr_reason):
        raise ValueError("at least one of lr_template / lr_reason must be on")
    if fuzzy and not (prior_template or prior_reason):
        raise ValueError(
            "at least one of prior_template / prior_reason must be on")
    if models:
        client = ModelRouter(client, models)
    # schema dispatch: a 1.2 causal-graph document vs the 0.x shapes
    loaded = None
    native = None
    if causal_graph.detect_schema(graph) == causal_graph.SCHEMA_CAUSAL_GRAPH:
        loaded = causal_graph.load(graph, hypothesis=hypothesis)
        if loaded.hypothesis is None:
            raise ValueError("the document names no hypothesis; pass "
                             "hypothesis=<variable id>")
        graph = causal_graph.legacy_skeleton(loaded,
                                             evidence_observed=evidence_observed)
        if semantics in (None, "auto"):
            semantics = "factors"
        elif semantics != "factors":
            raise ValueError(f"a causal-graph document is read under the "
                             f"'factors' semantics, not {semantics!r}")
    else:
        if semantics in (None, "auto"):
            semantics = C.DEFAULT_SEMANTICS
        elif semantics == "factors":
            raise ValueError("'factors' is the reading of a probability-flow "
                             "1.2 causal-graph document; this input is the "
                             "0.x schema")
        # native ingestion: a probability-flow 0.x Argument.to_dict()
        # payload is accepted directly — converted to the legacy working
        # shape here, and the result then also carries `gold_native` (the
        # superset: the native graph with every decoration field grafted on)
        native = graph if pf_core.is_native(graph) else None
        if native:
            graph = pf_core.from_native(native)
        else:
            graph = pf_core.normalize_legacy(graph)   # pre-switch ntype "root"
    C.check_semantics(semantics)
    p = _prepare(client, graph, seed_topic=seed_topic,
                 domain_hint=domain_hint, tone_hint=tone_hint,
                 concurrency=concurrency,
                 loadbearing_relations=loadbearing_relations,
                 min_node_words=min_node_words,
                 max_node_words=max_node_words, negate_hypothesis=negate_hypothesis,
                 checkpoint_path=checkpoint_path, resume=resume, log=log,
                 semantics=semantics)
    # reasons + blurbs are always generated (and gated) — the four
    # fuzzy-composition flags only choose what `fuzzy` is composed from,
    # while the enriched gold stores the `*_template` variant and the raw
    # `*_reason` component whatever the flags say (fuzzy = the both-on
    # composition)
    extras = {}
    glossary, prior_reasons, lr_reasons, qc_report, dec_lines = _decorate(
        client, graph, p["chunks"], p["topic"], p["hyp_id"],
        p["annotations"], p["reannotate"], concurrency,
        loadbearing=loadbearing_relations, gates=qc, qc_rounds=qc_rounds,
        judge_client=judge_client, preload=p["preload"],
        ckpt=p["save_ckpt"], fuzzy=fuzzy, semantics=semantics,
        extras_out=extras)
    qc_report = _structure_qc_report(qc_report)
    gold = describe.enrich(graph, glossary,
                           prior_reasons=prior_reasons,
                           lr_reasons=lr_reasons,
                           prior_template=prior_template,
                           lr_template=lr_template,
                           prior_reason=prior_reason,
                           lr_reason=lr_reason,
                           semantics=semantics,
                           evidence_texts=extras.get("evidence_texts"),
                           gate_texts=extras.get("gate_texts"),
                           constituent_texts=extras.get("constituent_texts"))
    document = decorations = None
    if loaded is not None:
        document, decorations = _write_document(loaded, gold,
                                                evidence_observed=evidence_observed)
    p["rep"].stage(f"Stage 3 · decorate "
                   f"({'fuzzy' if fuzzy else 'non-fuzzy'} mode)", dec_lines)
    usage = client.usage_total()
    if hasattr(client, "usage_by_model"):        # per-task routing active
        usage["by_model"] = client.usage_by_model()
    p["rep"].stage("Done — decoration pipeline", [
        f"totals: {usage['calls']} calls, {usage['in']:,}+{usage['out']:,} "
        f"tokens, ${usage['cost']:.4f}",
    ])
    return {"topic": p["topic"], "hypothesis_negated": p["negate_hypothesis"],
            "semantics": semantics,
            "glossary": glossary, "gold": gold,
            "gold_native": (pf_core.graft_native(native, gold)
                            if native else None),
            "document": document, "decorations": decorations,
            "qc": qc_report, "usage": usage}


def _write_document(loaded, gold, evidence_observed=None):
    """The decorated 1.2 document (name/description written back through
    pf's writer) and the decoration SIDECAR — every field the schema has no
    slot for yet (docs/cpt-schema-mode-spec.md §2b), keyed by variable id,
    "source->target" edge key, and gate key. Returns (json text, dict)."""
    nodes = {n["id"]: n for n in gold["nodes"]}
    props = {nid: n["proposition"] for nid, n in nodes.items()}
    descs = {nid: n["fuzzy"] for nid, n in nodes.items()}
    side = {"schema": gold.get("schema"), "semantics": gold.get("semantics"),
            "hypothesis": gold.get("hypothesis"),
            "variables": {}, "evidence": {}, "edges": {}, "gates": [],
            "constitutive": []}
    for nid, n in nodes.items():
        side["variables"][nid] = {
            k: n[k] for k in ("proposition", "fuzzy", "prior_template",
                              "prior_reason", "prior", "credence_source")
            if k in n}
        side["variables"][nid]["credence_template"] = n.get("prior_template")
        side["variables"][nid]["credence_reason"] = n.get("prior_reason")
    for nid, ev in (gold.get("evidence") or {}).items():
        descs[ev["id"]] = ev["fuzzy"]
        side["evidence"][ev["id"]] = {
            "claim": nid, "observation": ev.get("observation"),
            "fuzzy": ev["fuzzy"],
            "observation_template": ev.get("observation_template"),
            "observation_reason": ev.get("observation_reason")}
    for e in gold["edges"]:
        side["edges"][f"{e['source']}->{e['target']}"] = {
            k: e[k] for k in ("proposition", "fuzzy", "lr_template",
                              "lr_reason", "up", "down")
            if k in e}
        side["edges"][f"{e['source']}->{e['target']}"].update(
            relation_template=e.get("lr_template"),
            relation_reason=e.get("lr_reason"))
    for g in gold.get("gates") or []:
        side["gates"].append({k: g.get(k) for k in
                              ("node", "source", "target", "effect",
                               "gate_template", "gate_reason", "fuzzy")})
    for c in gold.get("conjunctions") or []:
        if c.get("operator"):
            side["constitutive"].append(
                {"target": c["target"], "operator": c["operator"],
                 "leak": c.get("leak", 0.0), "parts": c.get("parts", {})})
    text = causal_graph.write_back(loaded, props, descs,
                                   evidence_observed=evidence_observed)
    return text, side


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
    """An oracle that derives correct outputs from the graph, so the whole
    decoration orchestration (topic, annotation, reasons, blurbs, gates)
    runs offline end to end."""
    import re

    if causal_graph.detect_schema(graph) == causal_graph.SCHEMA_CAUSAL_GRAPH:
        graph = causal_graph.legacy_skeleton(causal_graph.load(graph))
    elif pf_core.is_native(graph):        # mirror run()'s native ingestion
        graph = pf_core.from_native(graph)
    else:
        graph = pf_core.normalize_legacy(graph)

    from .schemas import (
        BlurbIndependence,
        BranchHint,
        BranchPlan,
        ChunkBlurbs,
        ChunkConstituentTexts,
        ChunkEdgeFactors,
        ChunkEdgeReasons,
        ChunkEvidence,
        ChunkGateTexts,
        ConstituentText,
        CouplingVerdict,
        EdgeFactors,
        EdgeReason,
        EvidenceEstimate,
        EvidenceFactorEstimate,
        FactorEstimate,
        GateText,
        IndependenceVerdict,
        LREstimate,
        NodeAnnotationWithEdges,
        NodeAnnotationWithFactors,
        NodeAnnotationWithFactorsUC,
        NodeBlurb,
        NodeEvidence,
        NodeProp,
        PriorEstimate,
        RestatementVerdict,
        TopicCore,
    )
    nmap = {n["id"]: n for n in graph["nodes"]}
    elr = {(e["source"], e["target"]): e.get("lr")
           for e in graph["edges"]}
    # 1.2 skeletons: the two factors per edge, the gated pairs, the
    # evidence rows — the mock's clauses carry them as markers
    efac = {(e["source"], e["target"]): (e.get("up"), e.get("down"))
            for e in graph["edges"]}
    egate = {(g["node"], g["source"], g["target"]): (g["up"], g["down"])
             for g in graph.get("gates") or []}
    eev = graph.get("evidence") or {}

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
            if schema is ChunkEdgeFactors:
                return ChunkEdgeFactors(reasons=_factor_reasons(pairs))
            return ChunkEdgeReasons(reasons=[
                EdgeReason(source=s, target=t,
                           mechanism=_mock_mechanism(elr[(s, t)]),
                           exception=_mock_exception(elr[(s, t)]))
                for s, t in pairs])
        if kind == "evidence":
            ids = re.findall(r"^\s+- (\S+): \"", user, flags=re.M)
            def _ev(i):
                e = eev[i]
                if e.get("factor") is not None:
                    return NodeEvidence(
                        node_id=i,
                        observation=f"{i} archive logs {i} report {i} filed",
                        effect=f"the odds of the claim move by a factor "
                               f"{e['factor']:.3f} given this report")
                return NodeEvidence(
                    node_id=i,
                    observation=f"{i} archive logs {i} report {i} filed",
                    effect=f"such a report is near {e['p_if'] * 100:.0f}% "
                           f"likely to appear if the claim holds",
                    effect_if_absent=f"such a report is near "
                                     f"{e['p_if_not'] * 100:.0f}% likely to appear "
                                     f"if it does not")
            return ChunkEvidence(evidence=[_ev(i) for i in ids if i in eev])
        if kind == "gate_texts":
            keys = re.findall(r"- gate (\S+): .*?\n\s+modulates the link from "
                              r"cause (\S+) .*? to outcome (\S+) ", user,
                              flags=re.S)
            return ChunkGateTexts(gates=[GateText(
                gate=g, source=s, target=t,
                if_true=_mock_factor_clause(egate[(g, s, t)][0], True),
                if_false=_mock_factor_clause(egate[(g, s, t)][1], False))
                for g, s, t in keys if (g, s, t) in egate])
        if kind == "constituent_texts":
            keys = re.findall(r"- part (\S+): .*?\n\s+of the whole (\S+) ",
                              user, flags=re.S)
            return ChunkConstituentTexts(constituents=[ConstituentText(
                source=s, target=t,
                text=f"{s} is one of the parts the whole {t} consists of here")
                for s, t in keys])
        if kind == "qc_factors":
            nums = re.findall(r"factor ([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
                              user.split("Account on file:", 1)[-1])
            up, down = (float(nums[0]), float(nums[1])) if len(nums) >= 2 \
                else (1.0, 1.0)
            return FactorEstimate(up=up, down=down)
        if kind == "qc_evidence":
            fac = re.search(r"factor ([0-9.]+) given", user)
            if fac:
                return EvidenceFactorEstimate(factor=float(fac.group(1)))
            nums = re.findall(r"near ([0-9.]+)%", user)
            p1, p0 = (float(nums[0]) / 100, float(nums[1]) / 100) \
                if len(nums) >= 2 else (0.5, 0.5)
            return EvidenceEstimate(p_if=p1, p_if_not=p0)
        if kind == "prior_blurbs":
            ids = re.findall(r"- (\S+) \((?:INTERNAL|ROOT)", user)
            return ChunkBlurbs(blurbs=[NodeBlurb(
                node_id=i, blurb=mock_blurb(i, nmap[i].get("prior", 0.5)))
                for i in ids])
        if kind == "qc_lr":
            m = re.search(r"odds factor ([0-9]+(?:\.[0-9]+)?"
                          r"(?:[eE][+-]?[0-9]+)?)", user)
            # the mock's mechanism clause names its direction, so the
            # lead-direction answer is read off the account's first clause
            lead = ("inhibits"
                    if 'Account on file: "With the cause holding, the '
                       'outcome is held off' in user
                    else "promotes")
            return LREstimate(lr=float(m.group(1)) if m else 1.0,
                              lead_direction=lead)
        if kind == "qc_prior":
            m = re.search(r"near ([0-9.]+)%", user)
            return PriorEstimate(
                probability=float(m.group(1)) / 100 if m else 0.5)
        if kind == "qc_restatement":
            return RestatementVerdict(restatement=False)
        if kind == "qc_coparents":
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
            return BlurbIndependence(based_on_causes=False)
        if kind == "qc_observation":
            from .schemas import ObservationIndependence
            return ObservationIndependence(leans_on_linked=False)
        if kind == "topic":
            # hypothesis follows the mock's "claim <id> holds" pattern like
            # every other node's proposition
            return TopicCore(hypothesis="claim hypothesis holds",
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
        if kind == "annotate_repair":
            # a QC repair rewrites ONE node against the case ledger; the
            # oracle hands back the node's canonical text (tests that need
            # a genuinely different rewrite stub this kind themselves)
            nid = re.search(r"proposition for (\S+)\s+ONLY", user).group(1)
            return NodeAnnotationWithEdges(
                propositions=[NodeProp(node_id=nid, proposition=prop(nid))],
                reasons=[])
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
            # split on the block HEADER, not the phrase: the YOUR NODE lines
            # say "see YOUR EDGES" too, and an undercut strict edge listed
            # after that phrase would otherwise be parsed as a pair
            header = "YOUR EDGES — write the RELATION"
            tail = user.split(header, 1)[1] if header in user else ""
            pairs = [(s2, t2) for s2, t2 in
                     re.findall(r"edge \S+ \[(\S+) -> (\S+)\]", tail)
                     if elr.get((s2, t2)) is not None]
            factors = "Factors" in schema.__name__
            rs = (_factor_reasons(pairs) if factors else
                  [EdgeReason(source=s2, target=t2,
                              mechanism=_mock_mechanism(elr[(s2, t2)]),
                              exception=_mock_exception(elr[(s2, t2)]))
                   for s2, t2 in pairs])
            if kind == "annotate_edges_uc":
                keys = re.findall(r'return key "([^"]+)"', user)
                cls = (NodeAnnotationWithFactorsUC if factors
                       else NodeAnnotationWithEdgesUC)
                return cls(
                    propositions=[NodeProp(node_id=nid,
                                           proposition=prop(nid))],
                    reasons=rs,
                    undercutter_domains=[
                        UndercutHint(edge=k,
                                     undercutter_domain=f"uc domain {k}")
                        for k in keys])
            cls = NodeAnnotationWithFactors if factors else NodeAnnotationWithEdges
            return cls(
                propositions=[NodeProp(node_id=nid, proposition=prop(nid))],
                reasons=rs)
        raise ValueError(kind)
    return stub


def _mock_mechanism(lr):
    """The oracle's mechanism clause: names its causal direction (read back
    by the qc_lr stub as lead_direction) and carries the gold number as an
    explicit marker (read back as the estimate)."""
    if lr >= 1.0:
        return (f"with the cause holding, the outcome follows by odds "
                f"factor {lr!r} overall")
    return (f"with the cause holding, the outcome is held off by odds "
            f"factor {lr!r} overall")


def _mock_exception(lr):
    return (f"the outcome can still go the other way despite the cause; "
            f"the factor stays {lr!r}")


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
    ap.add_argument("--world", dest="domain_hint", default=None)
    ap.add_argument("--tone", dest="tone_hint", default=None)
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
    ap.add_argument("--mode", choices=["fuzzy", "nonfuzzy"], default="fuzzy",
                    help="'fuzzy' (default): the full pipeline — blurbs and "
                         "reason pairs generated and blind-QC-gated on top "
                         "of the propositions. 'nonfuzzy': the proposition "
                         "core only — no prior/LR text generation and none "
                         "of the QC related to those two; the gold graph "
                         "carries template-only fuzzy")
    ap.add_argument("--hypothesis", default=None,
                    help="(probability-flow 1.2 documents) the variable id "
                         "under debate, when the document does not name "
                         "one in its `hypothesis` field")
    ap.add_argument("--evidence-observed", choices=("true", "document", "none"),
                    default="true",
                    help="(1.x documents) which outcome each virtual-evidence "
                         "text is written for: true = the report is on file "
                         "and observed positive (the game's rule; default); "
                         "document = the recorded outcome; none = unknown, "
                         "both outcomes worded")
    ap.add_argument("--semantics", choices=["auto", *C.SEMANTICS],
                    default="auto",
                    help="what the input graph's lr/prior numbers MEAN, "
                         "and so how every worded rendering of them is "
                         "phrased (README 'Number semantics'). 'odds' "
                         "(default): lr is an ODDS RATIO (the factor the "
                         "target's odds are multiplied by when the "
                         "cause holds vs when it does not) and prior "
                         "is the BASELINE probability given none of the "
                         "node's causes — the reading that matches "
                         "what probability-flow computes. 'lr': the "
                         "legacy likelihood-ratio / marginal-prior "
                         "wording (older artefacts reproduce under it). "
                         "Numbers are never converted")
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
                         "causal edge (lr_template / lr_reason) "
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
    ap.add_argument("--negate-hypothesis", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="force the hypothesis's framing: --negate-hypothesis = "
                         "a negation containing 'not', --no-negate-hypothesis = "
                         "affirmative. Default: a 50/50 coin per run "
                         "(deterministic under --seed). Bank topics use "
                         "their hand-written hypothesis_neg; invented "
                         "topics get the negation framing prompt")
    ap.add_argument("--loadbearing-relations",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="node propositions stay strength-neutral; the edge "
                         "relations carry direction and strength (ON by "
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
                         "edge_gate, prior_gate, coparent_gate, "
                         "coupling_gate, blurb_gate, "
                         "restatement_gate, default) to \"provider/model\" "
                         "specs, e.g. "
                         "'{\"coparent_gate\": \"anthropic/claude-sonnet-5\"}'"
                         ". Unlisted tasks use the main client. Ignored "
                         "under --mock and --batch.")
    ap.add_argument("--qc-rounds", type=int, default=1, metavar="N",
                    help="verify -> heal -> re-verify rounds (default 1; "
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
                         "(hypothesis/world/tone) is pinned — LLM outputs still vary "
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
    # superset gold); the legacy view drives the input-graph render. A 1.2
    # causal-graph document has no 0.x render path (see below).
    is_cg = (causal_graph.detect_schema(graph)
             == causal_graph.SCHEMA_CAUSAL_GRAPH)
    legacy_view = (None if is_cg else
                   pf_core.from_native(graph) if pf_core.is_native(graph)
                   else pf_core.normalize_legacy(graph))
    seed_topic = None
    if args.topic or args.seed is not None:
        from . import topics
        if args.topic:
            seed_topic = topics.get(args.topic)
        else:
            random.seed(args.seed)              # any future RNG, deterministic
            seed_topic = topics.pick(args.seed)
            print(f"[seed {args.seed}] debate: "
                  f"{seed_topic['hypothesis']}", flush=True)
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

    res = run(client, graph, seed_topic=seed_topic,
              domain_hint=args.domain_hint, tone_hint=args.tone_hint,
              concurrency=args.concurrency,
              fuzzy=(args.mode == "fuzzy"),
              lr_template=args.lr_template, lr_reason=args.lr_reason,
              prior_template=args.prior_template,
              prior_reason=args.prior_reason,
              loadbearing_relations=args.loadbearing_relations,
              min_node_words=args.min_node_text_length or None,
              max_node_words=args.max_node_text_length or None,
              negate_hypothesis=args.negate_hypothesis,
              qc=args.qc, qc_rounds=args.qc_rounds,
              judge_client=judge_client, models=models,
              checkpoint_path=checkpoint_path, resume=args.resume,
              log=stream, semantics=args.semantics,
              hypothesis=args.hypothesis,
              evidence_observed=args.evidence_observed)

    (out / "glossary.json").write_text(json.dumps(res["glossary"], indent=2))
    # enriched gold graph (built in run()): every node/edge carries `proposition`
    # (NL description) + `fuzzy` (worded, numbers->phrases), from the canonical
    # glossary wording. For a native input this is the SUPERSET — the native
    # payload with the decoration fields grafted on.
    (out / "gold-graph.json").write_text(json.dumps(
        res.get("gold_native") or res["gold"], indent=2))
    written_qc = []
    if res.get("qc") is not None:
        (out / "qc_report.json").write_text(json.dumps(res["qc"], indent=2))
        written_qc = ["qc_report.json"]
    if is_cg:
        # the decorated 1.2 document (pf's writer) + the field sidecar; the
        # 0.x renders and viewer do not apply
        (out / "decorated.causal-graph.json").write_text(res["document"])
        (out / "decorations.json").write_text(json.dumps(res["decorations"],
                                                         indent=2))
        written = ["glossary.json", "gold-graph.json", *written_qc,
                   "decorated.causal-graph.json", "decorations.json"]
        try:
            causal_graph.render_png(res["document"], out / "causal-graph.png",
                                    title=out.name)
            written.append("causal-graph.png")
        except Exception as e:  # noqa: BLE001
            print(f"(causal-graph.png skipped: {e})", flush=True)
        try:
            from . import cg_viewer
            cg_viewer.write_viewer({"gold": res["gold"],
                                    "document": res["document"]},
                                   out / "viewer.html", title=out.name)
            written.append("viewer.html")
        except Exception as e:  # noqa: BLE001
            print(f"viewer.html skipped: {e!r}", flush=True)
        u = res["usage"]
        print(f"\n=== DONE: decorated (causal-graph) | "
              f"{u['calls']} calls, {u['in']:,}+{u['out']:,} tok, "
              f"${u['cost']:.4f} ===", flush=True)
        print(f"Wrote {out}/: {', '.join(written)}")
        print(f"API log: {log_path}", flush=True)
        return

    from . import render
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

    for g, fname, brief, ttl in renders:
        try:
            render.render(g, out / fname, title=ttl, brief=brief)
        except Exception as e:
            print(f"({fname} skipped: {e})", flush=True)

    u = res["usage"]
    print(f"\n=== DONE: decorated | "
          f"{u['calls']} calls, {u['in']:,}+{u['out']:,} tok, "
          f"${u['cost']:.4f} ===", flush=True)
    print(f"Wrote {out}/: {', '.join(written)}")
    print(f"API log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
