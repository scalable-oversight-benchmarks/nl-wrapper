"""The texts of stage 2 (`Texts`, a part of `Decoration`): generation of
the link accounts, starting credences, reports, gate and part texts against
the frozen claims; their regeneration (`regen_texts`, the one path for
link, gate and part texts); and the two repair routers (`_apply` for
claims, `_apply_texts` for texts), which share one grouping
(`group_items`)."""
from collections import defaultdict

from .. import annotate, reasons
from .. import qc as qc_checks
from ..util import pmap as _parallel
from .table import ITEM_GROUPS
from .text_routes import route_inference_language


class Texts:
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
        before = self.glossary_now()
        for nid in annotate.repair_order(self.graph, fb_by_claim, self.claim_order):
            if nid == self.hyp_id or nid not in self.annotations:
                continue
            fb = self._after_whole_fallback(fb_by_claim[nid], before)
            new = self.try_(f"repair of {nid}",
                            lambda nid=nid, fb=fb: self.reannotate(
                                nid, fb, self.glossary_now(),
                                dict(self.relations),
                                mode=(modes or {}).get(nid), fallbacks=fallbacks))
            if new is not None:
                self.annotations[nid] = new
        self.glossary = self.glossary_now()

    def _after_whole_fallback(self, fb, before):
        """A part's feedback with each "fit the whole's new wording" line
        replaced by its plain misfit line when that whole's rewrite did not
        change it (G9 MSG-46): the case still shows the judged wording."""
        now = self.glossary_now()
        for line, (whole, plain) in (getattr(self, "after_whole", None) or {}).items():
            if line in fb and now.get(whole) == before.get(whole):
                fb = fb.replace(line, plain)
        return fb

    def write_relations(self, nid, keys, feedback=None, gl=None,
                        case_block=None, desc="relation regen", previous=None):
        """Write the relations `keys` claim `nid` narrates (one call), then hold
        every new text to the inference-language screen BEFORE it is
        stored: a text that argues from the cause to the outcome ("means
        that", "suggests", …) is rewritten once with its phrases quoted
        (and the text just written as its previous text). A retry that
        still uses them is kept — the text phase's screen reports it.
        `previous` ({key: text}): the flagged links' current texts (P15)."""
        gl = gl if gl is not None else self.glossary

        def _write(ks, fb, cb, prev):
            return reasons.claim_relations(
                self.client, self.graph, nid, gl, self.topic,
                only=ks, feedback=fb, case_block=cb, previous=prev)

        got = _write(keys, feedback, case_block if case_block is not None
                     else self.case_block(exclude_edges=keys), previous)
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
                       self.case_block(exclude_edges=ks), {k: got[k] for k in ks})
        return {**got, **{k: v for k, v in retry.items() if k in ks}}

    #: the labels of one regeneration path's calls (the run's log and
    #: generation errors): {group: label}
    REGEN_LABELS = {"reason": "relation regen", "gate_text": "gate text regen",
                    "constituent": "constituent text regen"}

    def regen_texts(self, fb, only, *, parallel=True, labels=None, case_block=None,
                    previous=None):
        """The ONE regeneration path for link accounts ("reason"), gate texts
        ("gate_text") and part texts ("constituent"), in the claim phase,
        the text phase and generation (cleanup E24). `fb` {group: {owner:
        feedback lines}}, `only` {group: {owner: the items to write}}; the
        owner is a relation's narrating claim, a gate claim or a whole.

        `parallel`: the texts depend only on the frozen claims, so they are
        written together; otherwise one owner at a time, each stored before
        the next is written (the claim phase: each sees the accounts written
        before it). An account outside the two-clause frame is a failed
        generation: the edge's old text goes too, so the edge is unreasoned
        and healing retries it. `labels` {group: label} name the calls;
        `case_block`: one case ledger for every account (generation).
        `previous` {group: {item: its current text}}: the flagged items'
        texts, shown to their writer (`previous_of`, P15)."""
        labels = {**self.REGEN_LABELS, **(labels or {})}
        prev = previous or {}

        def mine(group, ks):
            return {k: v for k, v in (prev.get(group) or {}).items() if k in ks}
        jobs = {}
        for cid, v in (fb.get("reason") or {}).items():
            ks, note = only["reason"][cid], "\n".join(dict.fromkeys(v)) or None
            jobs[("reason", cid)] = (lambda cid=cid, ks=ks, note=note: self.try_(
                f"{labels['reason']} for {cid}",
                lambda: self.write_relations(cid, ks, feedback=note,
                                             case_block=case_block,
                                             desc=f"{labels['reason']} for {cid}",
                                             previous=mine("reason", ks)), {}))
        for cid, v in (fb.get("gate_text") or {}).items():
            ks, note = only["gate_text"][cid], "\n".join(dict.fromkeys(v)) or None
            jobs[("gate_text", cid)] = (lambda cid=cid, ks=ks, note=note: self.try_(
                f"{labels['gate_text']} for {cid}",
                lambda: reasons.claim_gate_texts(self.client, self.graph, cid, self.glossary,
                                                 self.topic, feedback=note, only=ks,
                                                 relations=self.relations,
                                                 previous=mine("gate_text", ks)), {}))
        for t, v in (fb.get("constituent") or {}).items():
            if t not in self.claims:
                continue
            ks, note = only["constituent"][t], "\n".join(dict.fromkeys(v)) or None
            jobs[("constituent", t)] = (lambda t=t, ks=ks, note=note: self.try_(
                f"{labels['constituent']} for {t}",
                lambda: reasons.whole_constituent_texts(self.client, self.graph, t,
                                                        self.glossary, self.topic,
                                                        feedback=note, only=ks,
                                                        previous=mine("constituent", ks)), {}))
        if not parallel:
            for key, job in jobs.items():
                self.store_regen(key, job(), labels)
            return
        done = _parallel(jobs, self.workers) if jobs else {}
        for key, got in sorted(done.items(), key=lambda kv: str(kv[0])):
            self.store_regen(key, got, labels)

    def store_regen(self, key, got, labels):
        group, owner = key
        if group == "reason":
            ok = self.framed(got, f"{labels['reason']} for {owner}")
            for k in set(got) - set(ok):        # unframed: a failed generation
                self.relations.pop(k, None)
            self.relations.update(ok)
        elif group == "gate_text":
            self.gate_texts.update(got)
        else:
            self.constituent_texts.update(got)

    def regen_blurbs(self, fb_by_claim, previous=None):
        """Regenerate the blurbs of the flagged claims ({claim: feedback
        lines}), one call each in the claim order; every other blurb (the
        ones rewritten before it included) is the used-source context.
        `previous` {claim: blurb}: the flagged ones' texts (P15)."""
        internal = reasons.internal_ids(self.graph)
        for nid in sorted(fb_by_claim, key=self.claim_rank):
            fb = fb_by_claim[nid]
            other = [b for k, b in self.blurbs.items() if k != nid]
            self.blurbs.update(self.try_(
                f"blurb regen for {nid}",
                lambda nid=nid, other=other, fb=fb:
                reasons.claim_blurb(
                    self.client, self.graph, nid, self.glossary,
                    self.topic, internal=internal, used=other,
                    feedback="\n".join(dict.fromkeys(fb)),
                    previous=(previous or {}).get(nid)), {}))

    def used_reports(self, exclude=()):
        """Every written report as the evidence writer's ALREADY-USED
        context: {"claim", "observation", "source"}."""
        return [{"claim": nid, "observation": v.get("observation", ""),
                 "source": v.get("source", "")}
                for nid, v in self.evidence_texts.items() if nid not in exclude]

    def regen_evidence(self, fb_by_claim, previous=None):
        """Regenerate the evidence text of the flagged claims ({claim:
        feedback lines}), one call each in the claim order, with every
        other report (and its source) as context. `previous` {claim:
        report}: the flagged ones' reports (P15)."""
        for nid in sorted(fb_by_claim, key=self.claim_rank):
            fb = fb_by_claim[nid]
            other = self.used_reports(exclude={nid})
            self.evidence_texts.update(self.try_(
                f"evidence regen for {nid}",
                lambda nid=nid, fb=fb, other=other:
                reasons.claim_evidence(self.client, self.graph, nid,
                                       self.glossary, self.topic, used=other,
                                       feedback="\n".join(dict.fromkeys(fb)),
                                       names=self.register_names(),
                                       previous=(previous or {}).get(nid)), {}))

    def constituent_snapshot(self, t):
        """The whole `t`'s current part texts ({part: text}), or None."""
        snap = {s: self.constituent_texts[(s, t)]
                for s in self.parts_of.get(t, ())
                if (s, t) in self.constituent_texts}
        return snap or None

    # ── the repair routers ──────────────────────────────────────────────
    def owner_of(self, group, ident):
        """Who a repair item's regeneration is asked of: a relation's
        narrating claim, a gate text's gate claim, else the item itself."""
        if group == "reason":
            return self.narr[ident]
        return ident[0] if group == "gate_text" else ident

    def previous_of(self, items):
        """{group: {item: its current text}} for the text items that carry
        feedback lines — the texts their writers are told to fix (P15); a
        whole's part texts by (part, whole)."""
        out = defaultdict(dict)
        for (group, ident), lines in items:
            if group == "prop" or not lines:
                continue
            cur = self.text_of((group, ident))
            if not cur:
                continue
            if group == "constituent":
                out[group].update({(s, ident): v for s, v in cur.items()})
            else:
                out[group][ident] = cur
        return dict(out)

    def group_items(self, items, groups):
        """Repair items ((group, ident), feedback lines) by group and owner:
        ({group: {owner: lines}}, {group: {owner: items}}) for `groups`."""
        fb = {g: defaultdict(list) for g in groups}
        only = {g: defaultdict(set) for g in groups}
        for (group, ident), fb_lines in items:
            cid = self.owner_of(group, ident)
            only[group][cid].add(ident)
            fb[group][cid].extend(fb_lines)
        return fb, only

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
        items = list(items)
        stray = [(g, i) for (g, i), _l in items if g not in ("prop", "reason")]
        if stray:
            raise ValueError(f"the claim phase repairs claims and relations only, "
                             f"not {stray[0][0]} {stray[0][1]!r}")
        fb, only = self.group_items(items, ("prop", "reason"))
        before = dict(self.glossary)
        if fb["prop"]:
            # a claim's owner is itself: each rewrite reads ITS OWN lines
            self.repair_claims({nid: "\n".join(dict.fromkeys(v))
                                for nid, v in fb["prop"].items()},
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
            self.regen_texts({"reason": fb["reason"]}, only, parallel=False,
                             labels={"reason": "edge-reason regen"},
                             previous=self.previous_of(items))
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
        items = [x for x in items if x[0][0] != "prop"]
        fb, only = self.group_items(items, ITEM_GROUPS)
        previous = self.previous_of(items)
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
        # a whole's part texts are written together: every part of it
        for t in fb["constituent"]:
            only["constituent"][t] = {(s, t) for s in self.parts_of.get(t, ())}
        self.regen_texts(fb, only, previous=previous)
        if fb["blurb"]:
            self.regen_blurbs(fb["blurb"], previous.get("blurb"))
        if fb["evidence"]:
            self.regen_evidence(fb["evidence"], previous.get("evidence"))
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
        self.regen_texts({"reason": {cid: [] for cid in todo}}, {"reason": todo},
                         labels={"reason": "edge reasons"}, case_block=self.case_block())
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
        # one call per gate claim, and one per whole for its missing parts,
        # in parallel
        gates = sorted({k[0] for k in gmiss}, key=self.claim_rank)
        self.regen_texts({"gate_text": {g: [] for g in gates}},
                         {"gate_text": {g: gmiss for g in gates}},
                         labels={"gate_text": "gate text"})
        if self.gate_keys:
            self.lines.append(f"gate text: {len(self.gate_texts)} of "
                              f"{len(self.gate_keys)} gates")
        cmiss = {k for k in conj_keys if k not in self.constituent_texts}
        wholes = sorted({k[1] for k in cmiss})
        self.regen_texts({"constituent": {t: [] for t in wholes}},
                         {"constituent": {t: {k for k in cmiss if k[1] == t} for t in wholes}},
                         labels={"constituent": "constituent text"})
        if conj_keys:
            self.lines.append(f"constituent text: {len(self.constituent_texts)} "
                              f"of {len(conj_keys)} parts")

    def restore_text(self, key, text):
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
