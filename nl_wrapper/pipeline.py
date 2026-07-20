#!/usr/bin/env python3
"""
Orchestrator for the graph -> text -> graph round-trip pipeline (see README).

  graph -> topic -> per-chunk annotate (glossary) -> per-chunk story
        -> assemble -> blind reader extracts BN -> compare
        -> on failure, revise offending chunks and retry.

Run against a real model (needs ANTHROPIC_API_KEY):
    python -m nl_wrapper examples/example-graph.json -o out/ --world "a courtroom drama"

Or fully offline, to exercise the plumbing (schemas, chunking, calibration,
reconstruction, comparison) with a built-in oracle mock:
    python -m nl_wrapper examples/example-graph.json --mock -o out/
"""
import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from . import chunking
from . import calibration as C
from . import compare
from . import reader
from . import writer
from . import topic_select
from . import annotate
from . import describe
from .client import LLMClient, default_client


def _domain_for(chunk, node2domain):
    """The sub-topic domain of the top-level branch this chunk belongs to
    (None for undercutter side-debates, which aren't in any branch cone)."""
    for nid in chunk["own"]:
        if nid in node2domain:
            return node2domain[nid]
    return None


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


def _parallel(thunks, workers):
    """Run {key: callable} concurrently; return {key: result}. The client
    builds a fresh orchestral Agent per call (no shared model state) and the
    usage/CSV state is locked, so per-chunk calls fan out. Exceptions propagate
    on .result()."""
    if not thunks:
        return {}
    out = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(thunks)))) as ex:
        futs = {ex.submit(fn): k for k, fn in thunks.items()}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
    return out


def _norm(s):
    return " ".join(s.lower().split())


def _dedup_glossary(chunks, annotations, reannotate, workers, max_passes=2):
    """Global node-prose uniqueness across chunks. Parallel annotate can let two
    chunks emit the same proposition, and identical prose is unrecoverable for
    the reader. First chunk (in order) keeps a proposition; later chunks that
    clash are re-annotated via `reannotate(cid, taken)` (the caller binds each
    chunk's mode-specific boundary context). Raises if still colliding.
    Returns (annotations, n_chunks_reannotated)."""
    repaired = 0
    for _ in range(max_passes + 1):
        seen, colliding = {}, set()
        for c in chunks:                          # chunk order -> first wins
            for p in annotations[c["id"]].propositions:
                k = _norm(p.proposition)
                if k in seen and seen[k] != c["id"]:
                    colliding.add(c["id"])
                else:
                    seen.setdefault(k, c["id"])
        if not colliding:
            return annotations, repaired
        repaired += len(colliding)
        taken = sorted({p.proposition for c in chunks
                        if c["id"] not in colliding
                        for p in annotations[c["id"]].propositions})
        redo = _parallel({cid: (lambda cid=cid: reannotate(cid, taken))
                          for cid in colliding}, workers)
        annotations.update(redo)
    raise RuntimeError("could not make all node propositions unique after "
                       "re-annotation; tighten the dedup prompt or graph")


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


def _annotate_waves(client, graph, chunks, topic, root_id, node2domain, workers):
    """Waves mode: annotate chunks outward from Root. Each chunk is handed ONLY
    the propositions of the claims directly across its outgoing boundary (its
    `targets`, already written in earlier waves) — not the whole glossary — so
    its nodes connect to real neighbouring text without the prompt growing with
    graph size. Root's proposition is the fixed root_claim (its chunk isn't
    annotated). Returns (annotations, reannotate, n_waves)."""
    from .schemas import ChunkAnnotation, NodeProp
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
                context_props=boundary_ctx(c, snap))) for c in wave}, workers)
        annotations.update(res)
        for c in wave:
            for p in res[c["id"]].propositions:
                known[p.node_id] = p.proposition

    def reannotate(cid, taken):
        return annotate.annotate_chunk(
            client, graph, by_id[cid], topic,
            branch_domain=_domain_for(by_id[cid], node2domain),
            root_claim=topic.root_claim, root_id=root_id, taken=taken,
            context_props=boundary_ctx(by_id[cid], known))

    return annotations, reannotate, n_waves


def _annotate_plan(client, graph, chunks, topic, root_id, node2domain, workers):
    """Plan mode: plan chunk themes + seam descriptors in ONE call, then annotate
    every chunk in parallel with that coordination (seams get a shared link
    descriptor both sides honour). Returns (annotations, reannotate, n_seams)."""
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

    def _ann(c, taken=None):
        return annotate.annotate_chunk(
            client, graph, c, topic, branch_domain=_domain_for(c, node2domain),
            root_claim=topic.root_claim, root_id=root_id, taken=taken,
            chunk_theme=theme_of.get(c["id"]), seam_hints=hints.get(c["id"]))

    annotations = _parallel({c["id"]: (lambda c=c: _ann(c)) for c in chunks},
                            workers)

    def reannotate(cid, taken):
        return _ann(by_id[cid], taken=taken)

    return annotations, reannotate, len(seam_of)


def _build_glossary(chunks, annotations, topic, root_id):
    g = {}
    for c in chunks:
        for p in annotations[c["id"]].propositions:
            g[p.node_id] = p.proposition
    g[root_id] = topic.root_claim
    return g


def run(client, graph, *, seed_topic=None, domain_hint=None, tone_hint=None,
        tol=0.2, max_rounds=1, concurrency=8, no_story=False,
        annotate_mode="waves", cot=False, log=print):
    root_id, chunks = chunking.chunk_graph(graph)
    by_id = {c["id"]: c for c in chunks}
    owner = {nid: c["id"] for c in chunks for nid in c["own"]}
    rep = _Reporter(client, log)
    n_main = sum(c["kind"] == "main" for c in chunks)
    n_undercut = sum(c["kind"] == "undercut" for c in chunks)

    # ── Stage 1: topic + branch subtopics ────────────────────────────────
    topic = topic_select.select_topic(client, graph, seed_topic=seed_topic,
                                      domain_hint=domain_hint,
                                      tone_hint=tone_hint)
    # map every node to its top-level evidence strand's sub-topic domain, so
    # each chunk inherits the domain of the branch it belongs to
    dom_by_branch = {h.branch_id: h.domain for h in topic.branch_hints}
    node2domain = {nid: dom_by_branch[b["branch_id"]]
                   for b in chunking.top_level_branches(graph)
                   if b["branch_id"] in dom_by_branch for nid in b["cone"]}
    rep.stage("Stage 1/5 · topic + branch subtopics", [
        f"graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges → "
        f"{len(chunks)} chunks ({n_main} main, {n_undercut} undercut)",
        f"source: {'bank topic' if seed_topic else 'model-invented'}",
        f"root:  {_trunc(topic.root_claim, 120)}",
        f"world: {_trunc(topic.world, 110)}",
        f"tone:  {topic.tone}",
        "branch subtopics:",
        *(f"  {h.branch_id}: {_trunc(h.domain, 80)}"
          for h in topic.branch_hints),
    ])

    # ── Stage 2: annotate (mode-specific boundary coherence) + dedup ──────
    if annotate_mode == "waves":
        annotations, reannotate, n = _annotate_waves(
            client, graph, chunks, topic, root_id, node2domain, concurrency)
        mode_line = f"mode: waves — annotated Root→out in {n} wave(s)"
    elif annotate_mode == "plan":
        annotations, reannotate, n = _annotate_plan(
            client, graph, chunks, topic, root_id, node2domain, concurrency)
        mode_line = f"mode: plan — {n} seam descriptor(s), then parallel"
    else:
        raise ValueError(f"unknown annotate_mode {annotate_mode!r} "
                         f"(expected 'plan' or 'waves')")
    annotations, repaired = _dedup_glossary(chunks, annotations, reannotate,
                                            concurrency)
    glossary = _build_glossary(chunks, annotations, topic, root_id)
    # the gold graph is fully determined once the glossary exists (input graph +
    # canonical propositions + gold priors/LRs) — enrich it now, after annotate.
    gold = describe.enrich(graph, glossary)
    sample = [p.proposition for c in chunks
              for p in annotations[c["id"]].propositions][:3]
    rep.stage("Stage 2/5 · annotate chunks → glossary", [
        mode_line,
        f"annotated {len(chunks)} chunks → {len(glossary) - 1} node "
        f"propositions",
        (f"dedup: {repaired} chunk(s) re-annotated for uniqueness"
         if repaired else "dedup: all node prose globally unique"),
        *(f"e.g. {_trunc(s, 80)}" for s in sample),
    ])

    # --no-story: stop after annotation. The gold graph is complete; the story,
    # blind reader, and round-trip comparison (stages 3-5) are skipped.
    if no_story:
        usage = client.usage_total()
        rep.stage("Done — annotations only (--no-story)", [
            "skipped story + blind round trip (stages 3-5)",
            f"totals: {usage['calls']} calls, {usage['in']:,}+{usage['out']:,} "
            f"tokens, ${usage['cost']:.4f}",
        ])
        return {"topic": topic, "glossary": glossary, "gold": gold,
                "story": None, "recovered": None, "diagnostics": {},
                "ok": None, "report": [], "usage": usage}

    # explicit CoT (opt-in via `cot=True` / --cot): writer plans-then-writes and
    # the reader reasons before extracting — meant for models without adaptive
    # thinking. OFF by default; the default path is unchanged for every model.

    def _story(cid, feedback=None):
        return writer.write_chunk(
            client, graph, by_id[cid], glossary, topic, root_id=root_id,
            feedback=feedback, cot=cot)

    def _extract(cid):
        # the BLIND reader: only the section prose — discovers the claims.
        return reader.extract(client, sections[cid], cot=cot)

    def _align(cid):
        # scoring-side: map THIS chunk's discovered claims to gold nodes, cached
        # per chunk so rewriting one chunk doesn't re-roll the others' alignments.
        claims = [(f"{cid}::{c.label}", c.text) for c in extracts[cid].claims]
        return reader.align_to_gold(client, claims, glossary)

    # ── Stage 3: story (parallel) ─────────────────────────────────────────
    sections = _parallel({c["id"]: (lambda c=c: _story(c["id"]))
                          for c in chunks}, concurrency)
    wc = sorted(len(sections[c["id"]].split()) for c in chunks)
    rep.stage("Stage 3/5 · write chunk prose (parallel)", [
        f"CoT scaffolding: {'on (--cot)' if cot else 'off'}",
        f"{len(sections)} sections, {sum(wc)} words total "
        f"(min {wc[0]}, max {wc[-1]}, ~{sum(wc) // len(wc)} avg)",
    ])

    # --max-rounds 0: no round trip. Assemble the first-draft story and stop —
    # no blind reader, alignment, comparison, revision, or recovered graph.
    if max_rounds == 0:
        story = writer.assemble(client, topic,
                                [sections[c["id"]] for c in chunks],
                                root_claim=topic.root_claim)
        usage = client.usage_total()
        rep.stage("Done — story only (--max-rounds 0)", [
            f"final story: {len(story.split())} words",
            "skipped blind round trip (no recovered graph / verdict)",
            f"totals: {usage['calls']} calls, {usage['in']:,}+{usage['out']:,} "
            f"tokens, ${usage['cost']:.4f}",
        ])
        return {"topic": topic, "glossary": glossary, "gold": gold,
                "sections": sections, "story": story,
                "recovered": None, "diagnostics": {}, "ok": None,
                "report": [], "usage": usage}

    # ── Stage 4: blind extract + per-chunk align + compare ────────────────
    # Up to `max_rounds` localized revision rounds. Alignment is cached per
    # chunk; a best-of ratchet keeps the strongest round.
    extracts = _parallel({c["id"]: (lambda c=c: _extract(c["id"]))
                          for c in chunks}, concurrency)
    alignment = {}
    for amap in _parallel({c["id"]: (lambda c=c: _align(c["id"]))
                           for c in chunks}, concurrency).values():
        alignment.update(amap)

    best, ok, report, recovered = None, False, [], None
    rnd = revisions = 0
    while True:
        rnd += 1
        recovered = reader.recovered_from(extracts, alignment, glossary,
                                               root_id, owner)
        ok, report = compare.compare(graph, recovered, tol=tol)
        n_disc, n_match, undisc, invented = reader.alignment_stats(
            extracts, alignment, glossary)
        fails = [l for l in report if l.startswith("  FAIL")]
        # the root-posterior gate fails the run but does NOT trigger a revision
        # (exact priors/LRs aren't pinned, so a rewrite won't reliably move it).
        # Everything else — structure AND prior-bin misses — triggers a rewrite.
        delta_fails = [l for l in fails if "root posterior" in l]
        revise_fails = [l for l in fails if l not in delta_fails]
        dg = recovered.get("diagnostics", {})
        rep.stage(f"Stage 4/5 · blind extract + align + compare — round {rnd}", [
            f"{n_disc} claims discovered → aligned to {n_match}/{len(glossary)} "
            f"gold ({len(undisc)} undiscovered, {len(invented)} invented)",
            f"recovered {len(recovered['nodes'])} nodes "
            f"({dg.get('spurious_nodes', 0)} spurious), "
            f"{len(recovered['edges'])} edges; dangling "
            f"{dg.get('dangling_edges', 0)}, disconnected "
            f"{dg.get('disconnected_gold', 0)}g/"
            f"{dg.get('disconnected_invented', 0)}i",
            f"verdict: {'PASS' if ok else 'FAIL'}  ({len(fails)} failing "
            f"check(s); {len(revise_fails)} revision-triggering, "
            f"{len(delta_fails)} posterior)",
            *report,
        ])
        # ratchet: prefer PASS, then fewest (revision-triggering, posterior) fails
        score = (0 if ok else 1, len(revise_fails), len(delta_fails))
        if best is None or score < best["score"]:
            best = {"score": score, "ok": ok, "report": report,
                    "recovered": recovered, "sections": dict(sections)}
        if ok or not (revise_fails and revisions < max_rounds):
            break
        # one localized revision round
        revisions += 1
        bad_ids = {nid for line in revise_fails for nid in glossary
                   if nid in line}
        feedback = "\n".join(revise_fails)
        targets = [c["id"] for c in chunks if bad_ids & set(c["own"])] \
            or [c["id"] for c in chunks]
        rep.stage(f"   → revision: {len(targets)} chunk(s)",
                  [f"targets: {', '.join(targets)}",
                   f"issues: {len(revise_fails)}"])
        sections.update(_parallel(
            {cid: (lambda cid=cid: _story(cid, feedback=feedback))
             for cid in targets}, concurrency))
        extracts.update(_parallel(
            {cid: (lambda cid=cid: _extract(cid)) for cid in targets},
            concurrency))
        # re-align ONLY the rewritten chunks (their labels changed)
        for cid in targets:
            for k in [k for k in alignment if k.startswith(f"{cid}::")]:
                del alignment[k]
        for amap in _parallel({cid: (lambda cid=cid: _align(cid))
                               for cid in targets}, concurrency).values():
            alignment.update(amap)

    ok, report = best["ok"], best["report"]
    recovered_raw = best["recovered"]
    sections = best["sections"]

    # ── Stage 5: assemble final story ─────────────────────────────────────
    story = writer.assemble(client, topic,
                               [sections[c["id"]] for c in chunks],
                               root_claim=topic.root_claim)
    usage = client.usage_total()
    rep.stage("Stage 5/5 · assemble final story", [
        f"final story: {len(story.split())} words",
        f"VERDICT: {'PASS' if ok else 'FAIL'}  |  "
        f"{revisions} revision round(s); kept best of {rnd}",
        f"totals: {usage['calls']} calls, {usage['in']:,}+{usage['out']:,} "
        f"tokens, ${usage['cost']:.4f}",
    ])
    # the recovered graph is self-describing (every node carries the reader's
    # discovered text), so enrich it without a glossary.
    recovered = describe.enrich(recovered_raw)
    return {"topic": topic, "glossary": glossary, "sections": sections,
            "story": story, "gold": gold, "recovered": recovered,
            "diagnostics": recovered_raw.get("diagnostics", {}),
            "ok": ok, "report": report, "usage": usage}


# ── offline oracle mock (no API) ───────────────────────────────────────────

def oracle_mock(graph):
    """A perfect writer+reader that derives correct outputs from the graph, so
    the orchestration round-trips offline. The writer encodes each section as
    its node ids; the BLIND reader stub re-discovers those ids from the section
    text (labels == gold ids) and the alignment stub maps them back, so the
    discovery → align → recover plumbing is exercised end to end."""
    import re
    from .schemas import (TopicCore, BranchPlan, BranchHint, ChunkAnnotation,
                         NodeProp, DiscoveredGraph, DiscoveredClaim, Relation,
                         Alignment, ClaimMatch, AnnotationPlan, ChunkTheme,
                         SeamHint, StorySection, JointRelation)
    nmap = {n["id"]: n for n in graph["nodes"]}

    def prop(nid):
        return f"claim {nid} holds"

    def phr(nid):
        return C.prior_to_phrase(nmap[nid].get("prior", 0.5))

    def stub(kind, schema, system, user):
        if kind == "topic":
            # root_claim must match the mock's "claim <id> holds" pattern so
            # the writer/reader stubs encode/recover the root like any node
            return TopicCore(root_claim="claim root holds",
                             world="(mock world)", tone="neutral")
        if kind == "branches":
            return BranchPlan(branch_hints=[
                BranchHint(branch_id=b["branch_id"],
                           domain=f"domain {b['branch_id']}")
                for b in chunking.top_level_branches(graph)])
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
                if e.get("etype") == "strict" or e.get("lr") == C.STRICT_LR:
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
    ap.add_argument("--tol", type=float, default=0.2,
                    help="max |Δ| between original and recovered root posterior; "
                         "exceeding it FAILS the run but does NOT trigger a "
                         "revision (default 0.2)")
    ap.add_argument("--max-rounds", type=int, default=1,
                    help="0 = write story.md only, NO round trip (no reader / "
                         "compare / recovered graph); N>=1 = round trip with up "
                         "to N revision rounds (best-of is kept)")
    ap.add_argument("--no-story", action="store_true",
                    help="stop after annotation: write glossary + gold graph "
                         "(+ labeled gold PNG); skip the story and round trip "
                         "(no story.md / recovered-graph.json / recovered-graph.png)")
    ap.add_argument("--concurrency", type=int, default=8,
                    help="max parallel API calls per stage wave")
    ap.add_argument("--annotate-mode", choices=["waves", "plan"], default="waves",
                    help="how adjacent chunks are kept thematically connected: "
                         "'waves' (default) annotates Root→out, feeding each "
                         "chunk only its boundary neighbours' real text (exact); "
                         "'plan' pre-plans chunk themes + seam link descriptors "
                         "then annotates fully in parallel")
    ap.add_argument("--cot", action="store_true",
                    help="opt-in explicit chain-of-thought (writer plans first, "
                         "reader reasons first) for models without adaptive "
                         "thinking. OFF by default.")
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
                    default="anthropic",
                    help="LLM provider (native orchestral). anthropic → "
                         "claude-sonnet-4-6 (adaptive thinking); groq → "
                         "openai/gpt-oss-120b (cheap/fast open models). Reads "
                         "the provider's key from the env (ANTHROPIC_API_KEY / "
                         "GROQ_API_KEY); errors clearly if it's missing.")
    ap.add_argument("--model", default=None,
                    help="override the provider's default model id (e.g. "
                         "claude-haiku-4-5-20251001). Models without adaptive "
                         "thinking are called plainly.")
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
    client = (LLMClient(provider=args.provider, model=args.model,
                        mock=oracle_mock(graph), log_path=log_path)
              if args.mock else default_client(provider=args.provider,
                                               model=args.model,
                                               log_path=log_path))

    # flushing log so per-stage updates stream live (e.g. when backgrounded)
    def stream(m):
        print(m, flush=True)

    res = run(client, graph, seed_topic=seed_topic,
              domain_hint=args.domain_hint, tone_hint=args.tone_hint,
              tol=args.tol, max_rounds=args.max_rounds,
              concurrency=args.concurrency, no_story=args.no_story,
              annotate_mode=args.annotate_mode, cot=args.cot, log=stream)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "glossary.json").write_text(json.dumps(res["glossary"], indent=2))
    # enriched gold graph (built in run()): every node/edge carries `proposition`
    # (NL description) + `fuzzy` (worded, numbers->phrases), from the canonical
    # glossary wording.
    (out / "gold-graph.json").write_text(json.dumps(res["gold"], indent=2))

    from . import render
    # always render the input topology + the labeled gold graph (the input
    # topology with gold propositions as node labels). (graph, file, brief, title)
    renders = [(graph, "input-graph.png", False, "Input graph (generated)"),
               (res["gold"], "gold-graph.png", True, "Gold graph (labeled)")]
    written = ["glossary.json", "gold-graph.json", "input-graph.png",
               "gold-graph.png"]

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
    verdict = ("annotations only" if res["story"] is None
               else "story only (no round trip)" if res["recovered"] is None
               else ("PASS" if res["ok"] else "FAIL"))
    print(f"\n=== DONE: {verdict} | "
          f"{u['calls']} calls, {u['in']:,}+{u['out']:,} tok, "
          f"${u['cost']:.4f} ===", flush=True)
    print(f"Wrote {out}/: {', '.join(written)}")
    print(f"API log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
