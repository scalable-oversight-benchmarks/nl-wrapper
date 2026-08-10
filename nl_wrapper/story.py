"""LEGACY story pipeline — the original graph → story → graph round trip.

Kept as an aside for the story/reader experiments; the MAIN pipeline is
decoration (`pipeline.run`). Run this path with `--story`:

    python -m nl_wrapper examples/example-graph.json --story -o out/

Stages (on top of pipeline._prepare's shared topic + annotation):
  3. write faithful prose per chunk (parallel), optional --cot scaffolding
  4. BLIND reader extracts claims/relations per section; scoring-side
     alignment to gold; compare gates the round trip, with up to
     --max-rounds localized revision rounds (best-of ratchet)
  5. assemble the final story

The gold graph on this path is template-only enrichment — decoration
extras (blurbs, reason pairs, their gates) are a main-pipeline feature.
"""
from . import compare, describe, reader, writer
from .pipeline import _prepare
from .util import pmap as _parallel


def run_story(client, graph, *, seed_topic=None, domain_hint=None,
              tone_hint=None, tol=0.2, max_rounds=1, concurrency=8,
              annotate_mode="waves", cot=False, loadbearing_lrs=False,
              min_node_words=None, max_node_words=None, negate_root=None,
              checkpoint_path=None, resume=False, log=print):
    """The legacy round trip. Returns the same result-dict shape as
    pipeline.run, with `story` / `recovered` / `ok` / `report` filled and
    `qc` None."""
    p = _prepare(client, graph, seed_topic=seed_topic,
                 domain_hint=domain_hint, tone_hint=tone_hint,
                 concurrency=concurrency, annotate_mode=annotate_mode,
                 loadbearing_lrs=loadbearing_lrs,
                 min_node_words=min_node_words,
                 max_node_words=max_node_words, negate_root=negate_root,
                 checkpoint_path=checkpoint_path, resume=resume, log=log)
    topic, negate_root = p["topic"], p["negate_root"]
    root_id, chunks, by_id = p["root_id"], p["chunks"], p["by_id"]
    owner, glossary, rep = p["owner"], p["glossary"], p["rep"]

    # the gold graph is the input graph + canonical propositions + gold
    # priors/LRs, described template-only
    gold = describe.enrich(graph, glossary)

    # explicit CoT (opt-in via `cot=True` / --cot): writer plans-then-writes
    # and the reader reasons before extracting — meant for models without
    # adaptive thinking. OFF by default.

    def _story(cid, feedback=None):
        return writer.write_chunk(
            client, graph, by_id[cid], glossary, topic, root_id=root_id,
            feedback=feedback, cot=cot)

    def _extract(cid):
        # the BLIND reader: only the section prose — discovers the claims.
        return reader.extract(client, sections[cid], cot=cot)

    def _align(cid):
        # scoring-side: map THIS chunk's discovered claims to gold nodes,
        # cached per chunk so rewriting one chunk doesn't re-roll the
        # others' alignments.
        claims = [(f"{cid}::{c.label}", c.text)
                  for c in extracts[cid].claims]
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

    # --max-rounds 0: no round trip. Assemble the first-draft story and
    # stop — no blind reader, alignment, comparison, or recovered graph.
    if max_rounds == 0:
        story = writer.assemble(client, topic,
                                [sections[c["id"]] for c in chunks],
                                root_claim=topic.root_claim)
        usage = client.usage_total()
        rep.stage("Done — story only (--max-rounds 0)", [
            f"final story: {len(story.split())} words",
            "skipped blind round trip (no recovered graph / verdict)",
            f"totals: {usage['calls']} calls, "
            f"{usage['in']:,}+{usage['out']:,} "
            f"tokens, ${usage['cost']:.4f}",
        ])
        return {"topic": topic, "root_negated": negate_root,
                "glossary": glossary, "gold": gold,
                "sections": sections, "story": story,
                "recovered": None, "diagnostics": {}, "ok": None,
                "report": [], "qc": None, "usage": usage}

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
        fails = [ln for ln in report if ln.startswith("  FAIL")]
        # the root-posterior gate fails the run but does NOT trigger a
        # revision (exact priors/LRs aren't pinned, so a rewrite won't
        # reliably move it). Everything else triggers a rewrite.
        delta_fails = [ln for ln in fails if "root posterior" in ln]
        revise_fails = [ln for ln in fails if ln not in delta_fails]
        dg = recovered.get("diagnostics", {})
        rep.stage(f"Stage 4/5 · blind extract + align + compare — "
                  f"round {rnd}", [
            f"{n_disc} claims discovered → aligned to "
            f"{n_match}/{len(glossary)} "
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
        # ratchet: prefer PASS, then fewest fails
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
    # the recovered graph is self-describing (every node carries the
    # reader's discovered text), so enrich it without a glossary.
    recovered = describe.enrich(recovered_raw)
    return {"topic": topic, "root_negated": negate_root,
            "glossary": glossary, "sections": sections,
            "story": story, "gold": gold, "recovered": recovered,
            "diagnostics": recovered_raw.get("diagnostics", {}),
            "ok": ok, "report": report, "qc": None, "usage": usage}
