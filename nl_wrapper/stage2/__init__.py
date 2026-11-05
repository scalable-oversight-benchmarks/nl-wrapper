"""Stage 2 after annotation — DECORATION, in two QC phases around the
writing of the generated texts (user plan, 2026-10-16):

  CLAIMS — the zero-call claim screens (`STEP1_DETS`) and the claim gates
  (`NODE_GATES`) judge every claim, the gates concurrently; every finding
  is repaired at once, merged per claim; what the changed claims touch is
  judged again; up to the claim round cap. The claims are then FROZEN.
  GENERATION — the relations of rewritten claims are regenerated once;
  blurbs, evidence, gate and constituent texts are written against the
  frozen claims.
  TEXTS — the zero-call text screens (`TEXT_DETS`), the entity register and
  the text gates (`TEXT_GATES`) the same way; a text repair never touches a
  claim.
  FINAL JUDGMENT — every check once more, no repairs, on exactly the items
  whose fingerprint changed since their last judgment (`final_pass`).

Every judged QC family is one `_Gate` row (how to run it, the items it
covers, how a failure is keyed, fingerprinted and routed to a repair) and
every zero-call validator is one `_Det` row. The `Decoration` object holds
the run's state and the operations the rows share — one phase engine
(`run_phase`: judge, merged repair, re-judge), the repair routers
(`_apply` for claims, `_apply_texts` for texts) and a per-phase repair
memory (`Ratchet`) — so adding a check is adding a row, not a block."""
import json
from collections import defaultdict

from .. import annotate, reasons
from .. import calibration as C
from .. import qc as qc_checks
from ..stage1 import strands, structure
from ..util import pmap as _parallel
from ..util import trunc as _trunc
from .common import (  # noqa: F401  (the package's API)
    EV_SUFFIX,
    build_glossary,
    case_fp,
    duplicate_claims,
    norm_text,
    pkey,
    point,
    split_advisory,
    split_judge_errors,
)
from .fixes import (  # noqa: F401  (the package's API)
    _FIX_BUILDERS,
    _ID_FIELDS,
    ITEM_CLAIMS,
    PASSAGE_FAMILIES,
    _failure_claims,
    _fid,
    _fixes_cluster,
    _fixes_coparent,
    _fixes_definition,
    _fixes_isolation,
    _fixes_link_consistency,
    _fixes_prop_variety,
    _pair_fid,
    _pair_options,
    _paired,
    claim_items,
    fixes_of,
    implicated,
    is_passage,
)
from .memory import (  # noqa: F401  (the package's API)
    Ratchet,
)
from .phases import (  # noqa: F401  (the package's API)
    Phases,
)
from .report import (  # noqa: F401  (the package's API)
    pass1_counts,
    structure_qc_report,
)
from .routes import (  # noqa: F401  (the package's API)
    _DEF_FORM,
    _EXCEPTION_WORDS,
    _MISFIT,
    _PART_FORM,
    _WHOLE_MISFITS,
    KEEP,
    SHARED_INVENTION,
    _def_anchor,
    _part_after_whole_line,
    _whole_line,
    cluster_item,
    coparent_item,
    iso_fp,
    iso_hints,
    isolation_carrier,
    isolation_item,
    overlap_item,
    prop_variety_item,
    route_claim_inference,
    route_cluster,
    route_coparent,
    route_dangling,
    route_definition,
    route_duplicate,
    route_gate_family,
    route_isolation,
    route_misfit,
    route_negation,
    route_overlap,
    route_presupposition,
    route_prop_variety,
    route_restatement,
    route_verdict,
    run_isolation,
    shared_invention,
)
from .table import (  # noqa: F401  (the package's API)
    _KEY_FIELDS,
    ADVISORY_ONLY_GATES,
    BAND_SCREEN,
    BLURB_ECHO,
    BLURB_VARIETY,
    CONSTITUENT_SCREEN,
    DANGLING_OBSERVATION,
    DETS,
    ENTITY_NAMES,
    ENTITY_SOURCES,
    GATE_BY_KEY,
    GATES,
    INFERENCE_SCREEN,
    ITEM_GROUPS,
    MEASURE_ONLY_GATES,
    NECESSITY_SCREEN,
    NODE_GATES,
    OBSERVATION_OVERLAP,
    PROSE_WARNINGS,
    QC_DET,
    QC_GATES,
    QC_META,
    REGISTER_CHECKS,
    REGISTER_DETS,
    STALE_FRAMES,
    STEP1_DETS,
    TEXT_DETS,
    TEXT_GATES,
    USAGE_KEYS,
    _Det,
    _Gate,
    _necessity,
    _obs_overlap,
    _pair,
    _prose_warnings,
    _reports,
    cluster_reads,
    definition_reads,
    end_of_phase,
    gate_error,
    is_measure_only,
    item_key,
    item_name,
    measure_only,
)
from .text_routes import (  # noqa: F401  (the package's API)
    _ATOMIC,
    _PRODUCTION,
    conflict_item,
    route_band_words,
    route_blurb_echo,
    route_blurb_variety,
    route_constituent,
    route_constituent_screen,
    route_credence,
    route_dangling_observation,
    route_edge,
    route_entity_sources,
    route_evidence,
    route_gate_text,
    route_inference_language,
    route_link_consistency,
    route_mechanism,
    route_necessity_words,
    route_observation,
    route_observation_overlap,
    route_stale_frame,
    shared_source_items,
)

# ── glossary primitives (shared with the annotation stage) ──────────────────


# ── cross-round repair memory ───────────────────────────────────────────────


# ── repair routes: one failure dict -> [(item key, kind, feedback line)] ────
# An item key is (group, ident): ("prop", node id), ("reason", (s, t)),
# ("blurb", node id), ("evidence", node id), ("gate_text", (g, s, t)) or
# ("constituent", whole id).
# Every QC pass routes its findings through these; the phase's repair
# memory (Ratchet) accumulates each item's feedback across its rounds.


# ── fixes: a finding's alternative edits and the texts its judgment read ────
# (`edit_plan` chooses among them; the routes above stay the single-choice
# view the whole-graph review and the tests read)


# ── fingerprints: everything a judge reads (user, 2026-11-05) ───────────────
# A check's fingerprint holds every text its judge's prompt contains, so a
# verdict goes stale when ANY of them changes, not only the item's own text
# (tests/test_fingerprints.py holds every check to this). Texts fixed for a
# run (the topic's plan notes and overlap notes) are left out.


# ── the gate table ──────────────────────────────────────────────────────────


# ── the deterministic validators ────────────────────────────────────────────


# ── the decoration run ──────────────────────────────────────────────────────


class _Texts:
    """The texts of a `Decoration`: generation, regeneration and the two
    repair routers (`_apply` for claims, `_apply_texts` for texts)."""

    def repair_claims(self, fb_by_claim, modes=None, fallbacks=None):
        """Rewrite the FLAGGED CLAIMS ({claim: its own feedback}) one at a
        time, in the repair order (the claim order, a definition's whole
        before its parts: `annotate.repair_order`); every other claim keeps
        its text byte-identical. Each rewrite sees the current case (minus
        the text being rewritten), the claims rewritten before it included.
        A failed rewrite keeps the claim's previous text. `modes` {claim:
        "passage"} marks the claims repaired by a passage edit
        (`fallbacks` collects those rewritten whole when the edit
        failed)."""
        for nid in annotate.repair_order(self.graph, fb_by_claim, self.claim_order):
            if nid == self.hyp_id or nid not in self.annotations:
                continue
            new = self.try_(f"repair of {nid}",
                            lambda nid=nid: self.reannotate(
                                nid, fb_by_claim[nid], self.glossary_now(),
                                dict(self.relations),
                                mode=(modes or {}).get(nid), fallbacks=fallbacks))
            if new is not None:
                self.annotations[nid] = new
        self.glossary = self.glossary_now()

    def write_relations(self, nid, keys, feedback=None, gl=None,
                        case_block=None, desc="relation regen"):
        """Write the relations `keys` claim `nid` narrates (one call), then hold
        every new text to the inference-language screen BEFORE it is
        stored: a text that argues from the cause to the outcome ("means
        that", "suggests", …) is rewritten once with its phrases quoted.
        A retry that still uses them is kept — the text phase's screen
        reports it."""
        gl = gl if gl is not None else self.glossary

        def _write(ks, fb, cb):
            return reasons.claim_relations(
                self.client, self.graph, nid, gl, self.topic,
                only=ks, feedback=fb, case_block=cb)

        got = _write(keys, feedback, case_block if case_block is not None
                     else self.case_block(exclude_edges=keys))
        hits = qc_checks.inference_language(
            {k: v for k, v in got.items() if reasons.is_framed_relation(v)})
        routed = [r for f in hits for r in route_inference_language(self, f)]
        if not routed:
            return got
        ks = {k for (_g, k), _kind, _line in routed}
        lines = [line for _k, _kind, line in routed]
        self.lines.append(f"{desc}: {len(ks)} relation(s) used inference "
                          f"language — rewritten before storage")
        retry = _write(ks, "\n".join([*(feedback or "").splitlines(), *lines]),
                       self.case_block(exclude_edges=ks))
        return {**got, **{k: v for k, v in retry.items() if k in ks}}

    def regen_reasons(self, fb_by_claim, keys_by_claim, desc="edge-reason regen"):
        """Regenerate the relations `keys_by_claim[nid]` per narrating
        claim (only=, so its untouched approved relations are never
        rewritten), with the miss quoted back and the case ledger minus
        those edges."""
        for cid, v in fb_by_claim.items():
            ks = keys_by_claim[cid]
            got = self.try_(
                f"{desc} for {cid}",
                lambda cid=cid, v=v, ks=ks: self.write_relations(
                    cid, ks, feedback="\n".join(dict.fromkeys(v)) or None,
                    desc=f"{desc} for {cid}"), {})
            ok = self.framed(got, f"{desc} for {cid}")
            # an unframed rewrite is a failed generation: the edge's old
            # text goes too, so it is unreasoned and healing retries it
            for k in set(got) - set(ok):
                self.relations.pop(k, None)
            self.relations.update(ok)

    def regen_blurbs(self, fb_by_claim):
        """Regenerate the blurbs of the flagged claims ({claim: feedback
        lines}), one call each in the claim order; every other blurb (the
        ones rewritten before it included) is the used-source context."""
        internal = reasons.internal_ids(self.graph)
        for nid in sorted(fb_by_claim, key=self._rank):
            fb = fb_by_claim[nid]
            other = [b for k, b in self.blurbs.items() if k != nid]
            self.blurbs.update(self.try_(
                f"blurb regen for {nid}",
                lambda nid=nid, other=other, fb=fb:
                reasons.claim_blurb(
                    self.client, self.graph, nid, self.glossary,
                    self.topic, internal=internal, used=other,
                    feedback="\n".join(dict.fromkeys(fb))), {}))

    def used_reports(self, exclude=()):
        """Every written report as the evidence writer's ALREADY-USED
        context: {"claim", "observation", "source"}."""
        return [{"claim": nid, "observation": v.get("observation", ""),
                 "source": v.get("source", "")}
                for nid, v in self.evidence_texts.items() if nid not in exclude]

    def regen_evidence(self, fb_by_claim):
        """Regenerate the evidence text of the flagged claims ({claim:
        feedback lines}), one call each in the claim order, with every
        other report (and its source) as context."""
        for nid in sorted(fb_by_claim, key=self._rank):
            fb = fb_by_claim[nid]
            other = self.used_reports(exclude={nid})
            self.evidence_texts.update(self.try_(
                f"evidence regen for {nid}",
                lambda nid=nid, fb=fb, other=other:
                reasons.claim_evidence(self.client, self.graph, nid,
                                       self.glossary, self.topic, used=other,
                                       feedback="\n".join(dict.fromkeys(fb)),
                                       names=self.register_names()), {}))

    def constituent_snapshot(self, t):
        """The whole `t`'s current part texts ({part: text}), or None."""
        snap = {s: self.constituent_texts[(s, t)]
                for s in self.parts_of.get(t, ())
                if (s, t) in self.constituent_texts}
        return snap or None

    # ── the repair router ───────────────────────────────────────────────
    def _apply(self, items, modes=None, fallbacks=None):
        """The claim phase's repair router. `items` is an iterable of
        ((group, ident), feedback lines): a claim ("prop") or a relation
        ("reason"), the only texts that exist before generation; `modes`
        {node: "passage"} marks claims repaired by a passage edit;
        `fallbacks` (a list) collects the claims whose passage edit failed
        both tries and were rewritten whole in its place.

        Propositions are rewritten first (targeted re-annotation), each
        with ITS OWN lines only. Then the relation of every edge at a
        claim that changed is regenerated (the flagged relations join that
        wave with their feedback). Returns the per-channel record for the
        report. (Starting-credence texts, reports, gate and part texts are
        generated after this phase, so nothing of theirs is rebuilt here;
        the text phase repairs them: `_apply_texts`.)"""
        fb = {g: defaultdict(list) for g in ("prop", "reason")}
        only = {g: defaultdict(set) for g in ("prop", "reason")}
        own = defaultdict(list)                         # claim -> its lines
        for (group, ident), fb_lines in items:
            if group not in fb:
                raise ValueError(f"the claim phase repairs claims and relations only, "
                                 f"not {group} {ident!r}")
            cid = self.narr[ident] if group == "reason" else ident
            only[group][cid].add(ident)
            fb[group][cid].extend(fb_lines)
            if group == "prop":
                own[ident].extend(fb_lines)
        before = dict(self.glossary)
        if fb["prop"]:
            self.repair_claims({nid: "\n".join(dict.fromkeys(v))
                                for nid, v in own.items()},
                               modes=modes, fallbacks=fallbacks)
        changed = {nid for nid, p in self.glossary.items()
                   if before.get(nid) != p}
        # the relations at a rewritten proposition
        for s, t in list(self.relations):
            if s in changed or t in changed:
                cid = self.narr[(s, t)]
                fb["reason"].setdefault(cid, [])
                only["reason"][cid].add((s, t))
        if fb["reason"]:
            self.regen_reasons(fb["reason"], only["reason"])
        return {"changed": changed,
                "repaired_claims": sorted(fb["prop"]),
                "reason_regen_claims": sorted(fb["reason"]),
                "blurb_regen_claims": [], "evidence_regen_claims": [],
                "gate_text_regen_claims": [], "constituent_regen_wholes": []}

    def text_of(self, key):
        """The current text of one repair item."""
        group, ident = key
        return {"prop": self.glossary.get,
                "reason": self.relations.get,
                "blurb": self.blurbs.get,
                "evidence": self.evidence_texts.get,
                "gate_text": self.gate_texts.get,
                "constituent": self.constituent_snapshot}[group](ident)

    def _apply_texts(self, items):
        """Text-phase repairs — never a claim. Link, gate and constituent
        texts depend only on the frozen claims, so their regenerations run
        IN PARALLEL; starting-credence texts and reports keep their serial
        order (each sees what the others already wrote). Edges with no
        relation text at all are (re)generated in the same wave."""
        fb = {g: defaultdict(list) for g in ITEM_GROUPS}
        only = {g: defaultdict(set) for g in ITEM_GROUPS}
        for (group, ident), fb_lines in items:
            if group == "prop":
                continue
            if group == "reason":
                cid = self.narr[ident]
            elif group == "gate_text":
                cid = ident[0]
            elif group == "constituent":
                cid = ident
            else:
                cid = ident
            only[group][cid].add(ident)
            fb[group][cid].extend(fb_lines)
        gen_missing = 0
        for s, t in self.unreasoned():
            cid = self.narr[(s, t)]
            only["reason"][cid].add((s, t))
            fb["reason"].setdefault(cid, [])
            gen_missing += 1
        # every other text that was never written is generated in the same
        # wave (no feedback: there is no text to correct)
        miss = self.unwritten()
        for group in ("evidence", "blurb"):
            for nid in miss.get(group, ()):
                if nid in self.claims:
                    only[group][nid].add(nid)
                    fb[group].setdefault(nid, [])
        for k in miss.get("gate_text", ()):
            if k[0] in self.claims:
                only["gate_text"][k[0]].add(k)
                fb["gate_text"].setdefault(k[0], [])
        for t in miss.get("constituent", ()):
            if t in self.claims:
                fb["constituent"].setdefault(t, [])
        n_unwritten = sum(len(v) for k, v in miss.items() if k != "reason")
        jobs = {}
        for cid, v in fb["reason"].items():
            ks = only["reason"][cid]
            jobs[("reason", cid)] = (lambda cid=cid, v=v, ks=ks: self.try_(
                f"relation regen for {cid}",
                lambda: self.write_relations(
                    cid, ks, feedback="\n".join(dict.fromkeys(v)) or None,
                    desc=f"relation regen for {cid}"), {}))
        for cid, v in fb["gate_text"].items():
            ks = only["gate_text"][cid]
            jobs[("gate_text", cid)] = (lambda cid=cid, v=v, ks=ks: self.try_(
                f"gate text regen for {cid}",
                lambda: reasons.claim_gate_texts(
                    self.client, self.graph, cid, self.glossary,
                    self.topic, feedback="\n".join(dict.fromkeys(v)) or None,
                    only=ks), {}))
        for t, v in fb["constituent"].items():
            if t not in self.claims:
                continue
            keys = {(s, t) for s in self.parts_of.get(t, ())}
            jobs[("constituent", t)] = (lambda t=t, v=v, keys=keys: self.try_(
                f"constituent text regen for {t}",
                lambda: reasons.whole_constituent_texts(
                    self.client, self.graph, t,
                    self.glossary, self.topic,
                    feedback="\n".join(dict.fromkeys(v)) or None,
                    only=keys), {}))
        done = _parallel(jobs, self.workers) if jobs else {}
        for (group, ident), got in sorted(done.items(), key=lambda kv: str(kv[0])):
            if group == "reason":
                ok = self.framed(got, f"relation regen for {ident}")
                for k in set(got) - set(ok):   # unframed: a failed generation
                    self.relations.pop(k, None)
                self.relations.update(ok)
            elif group == "gate_text":
                self.gate_texts.update(got)
            else:
                self.constituent_texts.update(got)
        if fb["blurb"]:
            self.regen_blurbs(fb["blurb"])
        if fb["evidence"]:
            self.regen_evidence(fb["evidence"])
        return {"reason_regen_claims": sorted(fb["reason"]),
                "reason_generated": gen_missing,
                "unwritten_generated": n_unwritten,
                "blurb_regen_claims": sorted(fb["blurb"]),
                "evidence_regen_claims": sorted(fb["evidence"]),
                "gate_text_regen_claims": sorted(fb["gate_text"]),
                "constituent_regen_wholes": sorted(fb["constituent"])}

    # ── step 3: generate relations, blurbs, evidence / gate / part text ──
    def generate(self):
        self.ctx("generation")
        pl, gl = self.preload, self.glossary
        # A resumed run preloads checkpointed texts and generates only what
        # is missing. Annotation seeds (relations written with the props)
        # arrive the same way, plus relation_seed_glossary: a seed survives only
        # while BOTH endpoint propositions still read exactly as when it
        # was written — a dedup/QC repair invalidates it and the missing-
        # relation path below regenerates against the final text.
        sgl = pl.get("relation_seed_glossary")
        # an unframed preloaded/seeded text is dropped here; the missing-
        # relation path below regenerates it in the frame
        pre_rel = self.framed({k: v for k, v in (pl.get("relations") or {}).items()
                               if k in self.emap}, "preloaded relations")
        n_stale = 0
        if sgl is not None:
            fresh = {k: v for k, v in pre_rel.items()
                     if gl.get(k[0]) == sgl.get(k[0]) and gl.get(k[1]) == sgl.get(k[1])}
            n_stale = len(pre_rel) - len(fresh)
            pre_rel = fresh
        self.relations.update(pre_rel)
        if sgl is not None:
            self.lines.append(f"combined-annotation seeds: {len(pre_rel)} edge "
                              f"reason(s) kept, {n_stale} invalidated by "
                              f"proposition repairs")
        self.blurbs.update(pl.get("blurbs") or {})
        # one call per narrating claim, for the relations it still lacks
        todo = {}
        for k in self.emap:
            if k not in self.relations:
                todo.setdefault(self.narr[k], set()).add(k)
        cb3 = self.case_block()
        res = _parallel({cid: (lambda cid=cid, ks=ks: self.try_(
            f"edge reasons for {cid}",
            lambda: self.write_relations(cid, ks, gl=gl, case_block=cb3,
                                         desc=f"edge reasons for {cid}"),
            {})) for cid, ks in todo.items()}, self.workers,
            prime=False)
        for cid, d in res.items():
            self.relations.update(self.framed(d, f"edge reasons for {cid}"))
        unre = self.unreasoned()
        self.report["unreasoned_edges"] = [f"{s}->{t}" for s, t in unre]
        self.lines.append(f"edge reasons: {len(self.relations)} causal edges"
                          + (f" ({len(unre)} unreasoned after per-edge retry)"
                             if unre else ""))
        self._generate_blurbs()
        self._generate_cg_texts()
        self.checkpoint("stage2.generated")

    def _generate_blurbs(self):
        """One call per claim, in the claim order, each seeing every blurb
        written before it (serial: the used-source list grows). A resume
        generates only the claims still missing one; the preloaded blurbs
        join the used list."""
        internal = reasons.internal_ids(self.graph)
        node_of = {n["id"]: n for n in self.graph["nodes"]}
        todo = [nid for nid in self.claim_order
                if reasons.blurb_eligible(node_of[nid]) and nid not in self.blurbs]
        n_pre = len(self.blurbs)
        used = list(self.blurbs.values())  # preloaded blurbs count too
        for nid in todo:
            d = self.try_(f"prior blurb for {nid}",
                          lambda nid=nid: reasons.claim_blurb(
                              self.client, self.graph, nid, self.glossary,
                              self.topic, internal=internal, used=used), {})
            self.blurbs.update(d)
            used.extend(d.values())
        self.lines.append(f"prior blurbs: {len(self.blurbs)} nodes"
                          + (f" ({n_pre} preloaded)" if n_pre else ""))

    def _generate_cg_texts(self):
        """Evidence text (serial: observations join the used list), gate
        text, constituent text — a resume preloads the checkpointed texts
        and generates only what is missing."""
        self.ctx("generation")
        pl, gl, graph = self.preload, self.glossary, self.graph
        ev_ids = {nid for nid in graph.get("evidence") or {}
                  if nid in gl and graph["evidence"][nid].get("p_if") is not None}
        self.evidence_texts.update({k: v for k, v in (pl.get("evidence_texts") or {}).items()
                                    if k in ev_ids})
        self.gate_texts.update({k: v for k, v in (pl.get("gate_texts") or {}).items()
                                if k in self.gate_keys})
        conj_keys = {(s, g["target"]) for g in graph.get("conjunctions") or []
                     if g.get("operator") for s in g["sources"]}
        self.constituent_texts.update({k: v for k, v in (pl.get("constituent_texts") or {}).items()
                                       if k in conj_keys})
        n_pre = len(self.evidence_texts) + len(self.gate_texts) + len(self.constituent_texts)
        # reports only: blurbs are sourceless stances, so they name no
        # instrument an observation could repeat
        # one call per claim, in the claim order, each seeing every report
        # written before it (serial: the used list grows)
        for nid in self.claim_order:
            if nid not in ev_ids or nid in self.evidence_texts:
                continue
            d = self.try_(f"evidence text for {nid}",
                          lambda nid=nid: reasons.claim_evidence(
                              self.client, graph, nid, gl, self.topic,
                              used=self.used_reports()), {})
            self.evidence_texts.update(d)
        self.lines.append(f"evidence text: {len(self.evidence_texts)} of "
                          f"{len(ev_ids)} evidence nodes"
                          + (f" ({n_pre} text(s) preloaded)" if n_pre else ""))
        gmiss = {k for k in self.gate_keys if k not in self.gate_texts}
        if gmiss:
            # one call per gate claim, in parallel
            res = _parallel({g: (lambda g=g: self.try_(
                f"gate text for {g}",
                lambda: reasons.claim_gate_texts(self.client, graph, g, gl,
                                                 self.topic, only=gmiss), {}))
                for g in sorted({k[0] for k in gmiss}, key=self._rank)},
                self.workers)
            for d in res.values():
                self.gate_texts.update(d)
        if self.gate_keys:
            self.lines.append(f"gate text: {len(self.gate_texts)} of "
                              f"{len(self.gate_keys)} gates")
        cmiss = {k for k in conj_keys if k not in self.constituent_texts}
        if cmiss:
            # one call per whole: every missing part of it together
            res = _parallel({t: (lambda t=t: self.try_(
                f"constituent text for {t}",
                lambda: reasons.whole_constituent_texts(
                    self.client, graph, t, gl,
                    self.topic, only={k for k in cmiss if k[1] == t}), {}))
                for t in sorted({k[1] for k in cmiss}) if t in self.claims},
                self.workers)
            for d in res.values():
                self.constituent_texts.update(d)
        if conj_keys:
            self.lines.append(f"constituent text: {len(self.constituent_texts)} "
                              f"of {len(conj_keys)} parts")

    def _set_text(self, key, text):
        group, ident = key
        if group == "prop":
            self.annotations[ident] = text
        elif group == "reason":
            if self.framed({ident: text}, "relation revert"):
                self.relations[ident] = text
            else:                       # never store an unframed baseline
                self.relations.pop(ident, None)
        elif group == "evidence":
            self.evidence_texts[ident] = text
        elif group == "gate_text":
            self.gate_texts[ident] = text
        elif group == "constituent":
            for s, part_text in text.items():
                self.constituent_texts[(s, ident)] = part_text
        else:
            self.blurbs[ident] = text


class Decoration(Phases, _Texts):
    """The state of one decoration run and the operations the gate and
    validator rows share. Built by `decorate()`; nothing else constructs
    one."""

    def __init__(self, client, graph, stage1, annotations, workers, *, gates,
                 word_limits=None, preload=None, ckpt=None, log=None):
        self.client = client
        self._log = log or (lambda *_a, **_k: None)
        # what stage 1 handed over (`handover.Stage1Result`): the plan is
        # read through it, and a plan change replaces it
        self.stage1 = stage1
        self.graph, self.hyp_id = graph, stage1.hyp_id
        # the graph the claims were annotated on: claim repairs are written
        # against it, even after a structure edit of the review (§H5)
        self.annotated_graph = graph
        self.word_limits = dict(word_limits or {})
        self.annotations, self.workers = annotations, workers
        self.gates, self.preload, self.ckpt = gates, preload or {}, ckpt
        self.index_graph(graph)
        # generated text families (filled in step 3)
        self.relations, self.blurbs = {}, {}
        self.evidence_texts, self.gate_texts, self.constituent_texts = {}, {}, {}
        # per-item judgment bookkeeping: gate -> {item: fingerprint of the
        # text as LAST SUCCESSFULLY judged} (a gate error marks nothing);
        # a resume restores what every gate already signed off on
        self.judged = {g.name: {} for g in GATES}
        for check, items in (self.preload.get("judged") or {}).items():
            if check in self.judged:
                self.judged[check].update(items)
        # ... and as LAST judged, passed or failed (`seen`): the final
        # judgment re-judges exactly what differs from it (`stale`). An
        # older checkpoint has none: its passed items stand, its failed
        # items are judged again
        self.seen = {g.name: {} for g in GATES}
        for check, items in (self.preload.get("seen")
                             or self.preload.get("judged") or {}).items():
            if check in self.seen:
                self.seen[check].update(items)
        # each check phase's progress — the rounds done, their records, its
        # cap and whether the extra round was used — so a run resumed from a
        # round's checkpoint counts on from there (`run_phase`)
        self.phase_rounds = dict(self.preload.get("phase_rounds") or {})
        self.gen_errors = []
        # the case's entity register (read in the text phase, re-read only
        # when a text it reads changed) and the cluster-gate hints it yields
        self.entity_register = None
        self.entity_hints = {}
        # the register's conflicts between two claims: hints for the
        # "cannot both hold" questions (isolation, restatement)
        self.conflict_hints = {}
        # the claims the two hint families were last derived from
        self._hints_claims = None
        self._register_fp = None
        self.report = {"semantics": C.SEMANTICS}
        self.lines = [f"number semantics: {C.SEMANTICS} — edges carry two "
                      "q-corrected odds factors (up / down), node numbers are "
                      "starting credences; evidence, gate and constituent "
                      "text generated (probability-flow 1.x)"]
        resumed = sum(len(v) for v in self.judged.values())
        if resumed:
            # the report the run had reached; a resume of a resumed run
            # lists the earlier resumes flat (`earlier`), not nested inside
            # the previous report
            prev = dict(self.preload.get("report") or {})
            before = prev.pop("resumed", None)
            earlier = []
            if before:
                earlier = [*before.get("earlier", []),
                           {k: before.get(k) for k in ("stage", "judged_items")}]
            self.report["resumed"] = {
                "stage": self.preload.get("stage"), "judged_items": resumed,
                "previous_report": prev, **({"earlier": earlier} if earlier else {})}
        # stamp every logged LLM call with the stage/round it belongs to
        self._setctx = getattr(client, "set_context", lambda *_: None)
        self.glossary = self.glossary_now()

    def index_graph(self, graph):
        """Every structure-derived table, from `graph` (the skeleton): run
        at construction and again after a structure edit of the
        whole-graph review."""
        self.graph = graph
        # the claims, in the order they are written (structure.claim_order:
        # the hypothesis first, then strand by strand); every claim is its
        # own unit of writing, repair and regeneration
        self.claim_order = structure.claim_order(graph)
        self.claims = set(self.claim_order)
        self.cidx = {n: i for i, n in enumerate(self.claim_order)}
        self.emap = {(e["source"], e["target"]): e for e in graph["edges"]}
        # every edge is narrated (written, regenerated, repaired) at ONE
        # endpoint: the source on the cause side, the target on the effect
        # side (pf_core.narrator); the hypothesis is never a narrator
        self.narr = structure.narrators(graph)
        # (part, whole) keys of the constitutive links — judged by the
        # restatement gate like edges, but repaired with definition wording
        self.conj_pairs = {(s, g["target"])
                           for g in graph.get("conjunctions") or []
                           for s in g["sources"]}
        # definitional whole -> its parts (constituent text is generated,
        # judged and regenerated per whole)
        self.parts_of = {g["target"]: tuple(g["sources"])
                         for g in graph.get("conjunctions") or []
                         if g.get("operator")}
        self.gate_keys = {(g["node"], g["source"], g["target"]): g
                          for g in graph.get("gates") or []}
        # gate universes fixed by the graph (co-parent sets exempt
        # conjunction members; gate families; every claim's linked claims)
        self.mpt = qc_checks.coparent_sets(graph)
        # the cause-order gate's outcomes, and every cause its judgment reads
        self.cause_pairs = qc_checks.cause_order_pairs(graph)
        self.cause_ids = {t: sorted({e["source"] for e in graph["edges"]
                                     if e["target"] == t
                                     and qc_checks.link_strength_band(e) is not None})
                          for t in self.cause_pairs}
        # the isolation gate's context per claim (held causes, unknown
        # descendants, targets), and the partners its latest judgment of
        # each claim linked it to (part of the claim's fingerprint)
        self.iso_ctx = qc_checks.isolation_contexts(graph)
        self.iso_anc = qc_checks.isolation_ancestors(graph)
        self.ufam = qc_checks.gate_families(graph)
        self.linked_of = qc_checks.linked_claims(graph)
        # cluster-gate membership is fixed once annotation is done; texts
        # change under repair, so membership is computed over IDS only
        self.cl_ids = {tuple(sp["key"]): sorted(set(sp["a"]) | set(sp["b"]))
                       for sp in strands.cluster_pairs(
                           graph, self.topic, {n["id"]: "" for n in graph["nodes"]},
                           self.hyp_id)}
        # every claim each strand pair's and each whole's judgment reads
        # (their fingerprints), fixed with the graph
        self.cl_reads = cluster_reads(graph, self.topic, self.hyp_id)
        self.def_reads = definition_reads(graph)
        # strand membership: the cross-strand criterion of the prop-variety
        # net; each claim's planned material anchors its repairs; the
        # topic's shared furniture is exempt from the variety nets
        self.pv_exempt = (self.topic.hypothesis, self.topic.world)
        _sm, self.n2s = self.stage1.strand_map(graph)
        self.planned = self.stage1.entries

    # ── small shared helpers ────────────────────────────────────────────
    def ctx(self, label):
        self._setctx(label)

    def usage(self):
        u = self.client.usage_total()
        return {**{k: u.get(k, 0) for k in USAGE_KEYS}, "cost": u["cost"]}

    @staticmethod
    def delta(a, b):
        return {**{k: b[k] - a[k] for k in USAGE_KEYS},
                "cost": round(b["cost"] - a["cost"], 4)}

    def glossary_now(self):
        return build_glossary(self.annotations, self.topic, self.hyp_id)

    def try_(self, desc, fn, default=None):
        """Decoration extras must never kill an expensive run: on failure,
        log it, record it, and fall back (missing text simply means
        template-only fuzzy for the affected pieces)."""
        try:
            return fn()
        except Exception as e:
            self.gen_errors.append({"stage": desc, "error": str(e)[:300]})
            self.lines.append(f"WARNING: {desc} failed — {_trunc(str(e), 110)}")
            return default

    def framed(self, rels, desc):
        """The entries of `rels` ({(source, target): text}) that are in the
        two-clause frame (`reasons.is_framed_relation`) — the invariant of
        every STORED relation. The rest are dropped and recorded like a
        failed generation (`try_`): a relation in any other shape (e.g.
        the retired "{mechanism}. That said, {exception}.") never reaches
        `self.relations`, so its edge counts as unreasoned and healing
        rounds regenerate it."""
        bad = sorted(k for k, v in rels.items()
                     if not reasons.is_framed_relation(v))
        if not bad:
            return dict(rels)
        names = ", ".join(f"{s}->{t}" for s, t in bad)
        self.gen_errors.append({"stage": desc, "error": (
            f"relation(s) not in the two-clause frame dropped: {names}")[:300]})
        self.lines.append(f"WARNING: {desc}: {len(bad)} relation(s) not in "
                          f"the two-clause frame dropped — {_trunc(names, 90)}")
        drop = set(bad)
        return {k: v for k, v in rels.items() if k not in drop}

    def extras(self):
        return {"evidence_texts": self.evidence_texts,
                "gate_texts": self.gate_texts,
                "constituent_texts": self.constituent_texts,
                "judged": self.judged, "seen": self.seen, "report": self.report,
                "phase_rounds": self.phase_rounds}

    def keep_phase(self, phase, k, rounds, cap, extra, planner, ratchet):
        """Record a check phase's progress for the checkpoint — the rounds
        done, their records, the cap, the extra round, the repair memory
        (`Ratchet`) and the edit planner's (what was attempted, deferred,
        changed), so a
        resumed phase plans as the uninterrupted one would. JSON only: sets
        become sorted lists."""
        def plain(x):
            return sorted(x, key=str) if isinstance(x, (set, frozenset)) else str(x)
        self.phase_rounds[phase] = json.loads(json.dumps(
            {"done": k, "records": rounds, "cap": cap, "extra_used": extra is not None,
             "ratchet": ratchet.dump(),
             "planner": {"attempts": dict(planner.attempts),
                         "changed": [list(c) for c in planner.changed],
                         "deferred_seen": sorted(planner.deferred_seen, key=str),
                         "deferred_last": sorted(planner.deferred_last, key=str),
                         "passage_tried": sorted(planner.passage_tried, key=str)}},
            default=plain))

    @property
    def topic(self):
        """The debate and its plan (`schemas.Topic`), as stage 1 handed
        them over."""
        return self.stage1.topic

    def reannotate(self, nid, feedback, case_props, case_reasons, mode=None,
                   fallbacks=None):
        """Rewrite ONE flagged claim against the current case
        (`annotate.reannotate`)."""
        return annotate.reannotate(
            self.client, self.annotated_graph, nid, self.topic, self.hyp_id,
            feedback, case_props, case_reasons, mode=mode, fallbacks=fallbacks,
            **self.word_limits)

    def checkpoint(self, stage):
        if self.ckpt:
            self.ckpt.save(stage, self.relations, self.blurbs,
                           extras=self.extras())

    def must_read(self, e):
        """The strength an edge's relation must land, in BAND WORDS only
        (no writer-facing text names a magnitude)."""
        return ("the pair must read so that the cause "
                + C.factor_phrase(e["up"], e["down"], "the outcome"))

    def terr(self, nid):
        """Repair-feedback anchor: a flagged claim's rewrite is steered back
        to its stage-1 slot entry — the material the plan check vetted —
        instead of re-inventing at random (its strand's territory, the old
        anchor, pulled rewrites toward its strand-mates' subject). A text
        that drifted off its material goes back to it; it leaves the
        material only when the finding is about the material itself (s145
        opus-29-oct: the hypothesis's effect "the family were embarked" is a
        standing fact no scuttling brings about), and only that far."""
        d = self.planned.get(nid)
        return (f" Stay with this claim's planned material: {d!r} — where "
                f"your text has drifted from it, go back to it; move away "
                f"from it only where the finding names a problem in the "
                f"material itself, and only as far as that problem needs."
                if d else "")

    def pv_check(self, gl):
        return qc_checks.prop_variety(gl, self.graph, self.hyp_id,
                                      exempt_texts=self.pv_exempt,
                                      strand_of=self.n2s)

    @staticmethod
    def vbase(k):
        return k[:-len(EV_SUFFIX)] if k.endswith(EV_SUFFIX) else k

    def variety_all(self):
        """The variety net over blurbs + observations, minus pairs that are
        one claim's own two texts (its blurb and its observation share the
        claim's subject by construction — no cross-claim correlation), and
        minus names an entry takes from its own claim or a linked one."""
        src = dict(self.blurbs)
        src.update({f"{nid}{EV_SUFFIX}": v["observation"]
                    for nid, v in self.evidence_texts.items()})
        # each entry's own subject: its claim and the claims linked to it
        own = {k: [self.glossary.get(x, "") for x in
                   (self.vbase(k), *self.linked_of.get(self.vbase(k), ()))]
               for k in src}
        return [f for f in qc_checks.blurb_variety(src, self.graph,
                                                   exempt_texts=self.pv_exempt,
                                                   own_texts=own)
                if self.vbase(f["nodes"][0]) != self.vbase(f["nodes"][1])]

    def unreasoned(self):
        """Causal edges with no relation text at all — generation failed
        per-edge (or the claim's whole call errored). These skip the edge
        gate, get template-only fuzzy, and are retried by the text phase's
        repair rounds."""
        return sorted(k for k in self.emap if k not in self.relations)

    def unwritten(self):
        """Every text that should exist and does not: {group: sorted ids}
        for "reason" (the unreasoned edges), "evidence" (reports on file),
        "blurb" (starting-credence texts), "gate_text" ((gate, source,
        target) keys) and "constituent" (wholes with a part lacking text).
        A generation that failed validation twice lands here (2026-10-19:
        s145's n1 report shipped as its claim with ":observation"); the
        text phase's repair rounds generate these, and what is still
        missing is reported as an issue."""
        gl, g = self.glossary, self.graph
        out = {"reason": self.unreasoned(),
               "blurb": sorted(n["id"] for n in g["nodes"]
                               if n["id"] in gl and n["id"] in self.claims
                               and reasons.blurb_eligible(n)
                               and not self.blurbs.get(n["id"]))}
        out["evidence"] = sorted(
            nid for nid, e in (g.get("evidence") or {}).items()
            if nid in gl and e.get("p_if") is not None
            and not (self.evidence_texts.get(nid) or {}).get("text"))
        out["gate_text"] = sorted(k for k in self.gate_keys
                                  if not self.gate_texts.get(k))
        out["constituent"] = sorted(
            {c["target"] for c in g.get("conjunctions") or []
             if c.get("operator") and c["target"] in gl
             for s in c["sources"]
             if not self.constituent_texts.get((s, c["target"]))})
        return {k: v for k, v in out.items() if v}

    def nrole(self, s, t):
        """(rewritten node, other, phrase for the other) of the (s, t)
        link, for repair feedback: a cause is told about "the outcome it
        acts on", an effect about "the cause it is an effect of", a
        constituent about "the whole it is a part of"."""
        n = self.repair_pick([s, t])
        if (s, t) in self.conj_pairs:
            return ((s, t, "the whole it is a part of") if n == s
                    else (t, s, "the part that helps define it"))
        return ((s, t, "the outcome it acts on") if n == s
                else (t, s, "the cause it is an effect of"))

    # ── regeneration primitives ─────────────────────────────────────────
    def case_block(self, exclude_nodes=(), exclude_edges=()):
        """Regeneration-time full-visibility ledger: the CURRENT case —
        every proposition and written edge text — minus the text being
        rewritten, so relation regeneration keeps the same whole-graph
        view the annotation calls had."""
        ex_n, ex_e = set(exclude_nodes), set(exclude_edges)
        case = {k: v for k, v in self.glossary.items() if k not in ex_n}
        lr = {k: v for k, v in self.relations.items()
              if k not in ex_e and k[0] not in ex_n and k[1] not in ex_n}
        return annotate.render_case_block(self.graph, case, lr)

    def register_items(self, gl=None):
        """The texts the entity register reads, by tag: claims [n3],
        blurbs [n3/blurb] (frame stripped), reports [n3/evidence] and
        their sources [n3/source]."""
        gl = gl if gl is not None else self.glossary
        items = {nid: p for nid, p in gl.items()}
        for nid, b in self.blurbs.items():
            if b and nid in gl:
                items[f"{nid}/blurb"] = reasons.strip_blurb_frame(b, gl[nid])
        for nid, v in self.evidence_texts.items():
            items[f"{nid}/evidence"] = v.get("observation", "")
            if v.get("source"):
                items[f"{nid}/source"] = v["source"]
        return items

    def refresh_register(self, gl=None):
        """Rebuild the entity register over the current texts (one call)
        and the cluster-gate hints it yields — only when a text it reads
        changed since the last read; a failed call keeps the last
        register. In the claim phase it reads the claims alone (no other
        text exists yet), so its cross-strand things reach the cluster gate
        as hints; the text phase re-reads it with every report and
        source.

        The hints (cross-strand things for the cluster gate, claims that
        cannot both hold for isolation and restatement) are part of those
        claim checks' fingerprints, so they are re-derived only when a claim
        changed: a re-read over the same claims (the text phase's, with the
        reports and sources added) would otherwise make pairs judged
        against unchanged claims look unjudged at the end."""
        items = self.register_items(gl)
        fp = tuple(sorted(items.items()))
        if fp == self._register_fp and self.entity_register is not None:
            return
        reg = self.try_("entity register",
                        lambda: qc_checks.build_entity_register(
                            self.client, items,
                            world=getattr(self.topic, "world", ""),
                            hypothesis=getattr(self.topic, "hypothesis", "")),
                        None)
        if reg is not None:
            self._register_fp = fp
            self.entity_register = reg
            claims = tuple(sorted((gl if gl is not None else self.glossary).items()))
            if claims != self._hints_claims:
                self._hints_claims = claims
                self.entity_hints = qc_checks.entity_cluster_hints(
                    qc_checks.entity_name_warnings(reg, self.n2s))
                self.conflict_hints = qc_checks.conflict_pairs(
                    reg, {*self.n2s, self.hyp_id})

    @property
    def report_lowers(self):
        """The claims whose report on file lowers their odds — a register
        conflict between such a claim and its report is counter-evidence."""
        return {c for c, e in (self.graph.get("evidence") or {}).items()
                if (e.get("factor") if e.get("factor") is not None
                    else e.get("lr_plus", 1)) < 1}

    def register_names(self):
        """The case's named things under their canonical names (the entity
        register; empty before it is first built)."""
        reg = getattr(self, "entity_register", None)
        return [e.name for e in (reg.entities if reg else [])
                if len(e.mentions) >= 1]


def decorate(client, graph, stage1, annotations, workers, *, gates,
             qc_rounds=(3, 3), word_limits=None, preload=None, ckpt=None,
             extras_out=None, log=None):
    """Stage 2 after annotation (see the module docstring), in two QC phases:

      1. CLAIMS — the zero-call claim screens and the claim gates judge
         (the entity register read over the claims alongside; the cluster
         gate, which reads its cross-strand hints, after it);
         every finding is repaired, merged per claim; everything the
         changed claims touch is re-judged; up to `qc_rounds[0]` repair
         rounds. The claims are then FROZEN.
      2. GENERATION — the link texts of rewritten claims are regenerated
         once; the starting-credence texts, reports, gate texts and
         constituent texts are written against the frozen claims.
      3. TEXTS — the zero-call text screens, the entity register and the
         text gates judge, repairs merged per text item (never a claim),
         re-judge; up to `qc_rounds[1]` repair rounds.
      4. FINAL JUDGMENT — every check judges once more, with no repairs,
         exactly the items whose fingerprint (everything its judge reads)
         changed since their last judgment (`final_pass`); after it, every
         item was last judged on its final text, and a judge call that
         still failed is reported under `judge_failures`.

    Each phase's last judgment is its measurement: what it still flags is
    recorded as the phase's residuals. `gates=False` runs the zero-call
    checks only. `log` streams one line per pass as it lands.

    Mutates `annotations` ({claim: text}) in place when repairs rewrite
    claims. Returns
    (glossary, blurbs, relations, report, reporter_lines)."""
    claim_rounds, text_rounds = qc_rounds
    d = Decoration(client, graph, stage1, annotations, workers, gates=gates,
                   word_limits=word_limits, preload=preload, ckpt=ckpt, log=log)
    u0 = d.usage()
    d.run_phase("claims", STEP1_DETS, NODE_GATES, claim_rounds, register=True)
    u1 = d.usage()
    d.generate()
    u2 = d.usage()
    d.run_phase("texts", TEXT_DETS, TEXT_GATES, text_rounds, register=True)
    u3 = d.usage()
    # every check, once more, on what changed since it last judged
    d.final_pass()
    u4 = d.usage()

    report, lines = d.report, d.lines
    report["unreasoned_edges"] = [f"{s}->{t}" for s, t in d.unreasoned()]
    report["unwritten"] = {
        k: [("->".join(x) if isinstance(x, tuple) else x) for x in v]
        for k, v in d.unwritten().items() if k != "reason"}
    if report["unwritten"]:
        d.lines.append("WARNING: texts never written: " + "; ".join(
            f"{k} {', '.join(v)}" for k, v in report["unwritten"].items()))
    if gates:
        # judge calls that still failed in the final judgment: reported
        # here, never as issues (user, 2026-11-05)
        failed = {g.report_key: (report.get(g.report_key) or {}).get(
                      "final_gate_errors",
                      (report.get(g.report_key) or {}).get("gate_errors")) or []
                  for g in GATES}
        report["judge_failures"] = {
            rk: [{"item": item_name(GATE_BY_KEY[rk].fkey(f)),
                  "error": f.get("note") or f.get("error") or ""} for f in errs]
            for rk, errs in failed.items() if errs}
        if report["judge_failures"]:
            d.lines.append("WARNING: judge call(s) failed in the final judgment, "
                           "not judged: " + "; ".join(
                               f"{GATE_BY_KEY[rk].title} "
                               + ", ".join(x["item"] for x in v)
                               for rk, v in report["judge_failures"].items()))
        # after the final judgment, every item was last judged on its final
        # text: anything else is a bug
        report["coverage"] = {}
        for g in GATES:
            errored = {item_key(g.fkey(f)) for f in failed[g.report_key]}
            left = sorted(item_name(k) for k in d.stale(g, d.glossary) - errored)
            report["coverage"][g.report_key] = {"items": len(g.universe(d, d.glossary)),
                                                "unjudged_final": left}
        late = {rk: v["unjudged_final"] for rk, v in report["coverage"].items()
                if v["unjudged_final"]}
        if late:
            d.lines.append("WARNING (a bug): item(s) not judged on their final text "
                           "after the final judgment: " + "; ".join(
                               f"{GATE_BY_KEY[rk].title} {', '.join(v)}"
                               for rk, v in late.items()))
    phases = report.get("phases", {})
    report["qc_rounds"] = {
        "requested": {"claims": claim_rounds, "texts": text_rounds},
        "run": {p: v["repair_rounds"] for p, v in phases.items()}}
    if d.gen_errors:
        report["generation_errors"] = d.gen_errors
    d_claims, d_gen, d_texts = d.delta(u0, u1), d.delta(u1, u2), d.delta(u2, u3)
    d_final = d.delta(u3, u4)
    report["usage"] = {"claims": d_claims, "generation": d_gen,
                       "texts": d_texts, "final": d_final,
                       "decoration_total": d.delta(u0, u4)}
    residual = {p: sum(len(v) for v in ph["residuals"].values())
                for p, ph in phases.items()}
    lines.append("residuals: " + ", ".join(f"{p} {n}" for p, n in residual.items()))
    lines.append(
        f"spend: claims ${d_claims['cost']:.4f} ({d_claims['calls']} calls), "
        f"generation ${d_gen['cost']:.4f} ({d_gen['calls']}), texts "
        f"${d_texts['cost']:.4f} ({d_texts['calls']}), final judgment "
        f"${d_final['cost']:.4f} ({d_final['calls']}) — decoration total "
        f"${d_claims['cost'] + d_gen['cost'] + d_texts['cost'] + d_final['cost']:.4f}")
    d.checkpoint(point("texts", "end"))
    if extras_out is not None:
        extras_out.update({"evidence_texts": dict(d.evidence_texts),
                           "gate_texts": dict(d.gate_texts),
                           "constituent_texts": dict(d.constituent_texts)})
    return d.glossary, d.blurbs, d.relations, report, lines


