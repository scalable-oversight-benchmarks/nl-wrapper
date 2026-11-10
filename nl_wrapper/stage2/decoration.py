"""The state of one stage-2 run (`Decoration`) and `decorate`, stage 2
after annotation. A `Decoration` holds the claims and texts, what each
check last judged, the phases' progress and the entity register, and the
operations its check rows share; its check phases (`Phases`) and its texts
(`Texts`) are its two parts."""
import copy
import json

from .. import annotate, errors, reasons
from .. import calibration as C
from .. import qc as qc_checks
from ..stage1 import strands, structure
from ..util import trunc as _trunc
from .common import EV_SUFFIX, build_glossary, point
from .phases import Phases
from .report import add_final_judgment, add_rounds_and_spend, add_unwritten
from .table import (
    CHECK_ROWS,
    CLAIM_CHECKS,
    STEP1_DETS,
    TEXT_CHECKS,
    TEXT_DETS,
    USAGE_KEYS,
    cluster_reads,
    definition_reads,
)
from .texts import Texts


class Decoration(Phases, Texts):
    """The state of one decoration run and the operations the gate and
    validator rows share. Built by `decorate()`; nothing else constructs
    one."""

    def __init__(self, client, graph, stage1, annotations, workers, *, with_judges,
                 word_limits=None, preload=None, ckpt=None, log=None):
        self.client = client
        self._log = log or (lambda *_a, **_k: None)
        # what stage 1 handed over (`handover.Stage1Result`): the plan is
        # read through it, and a plan change replaces it
        self.stage1 = stage1
        self.graph, self.hyp_id = graph, stage1.hyp_id
        self.word_limits = dict(word_limits or {})
        self.annotations, self.workers = annotations, workers
        self.with_judges, self.preload, self.ckpt = with_judges, preload or {}, ckpt
        self.index_graph(graph)
        # generated text families (filled in step 3)
        self.relations, self.blurbs = {}, {}
        self.evidence_texts, self.gate_texts, self.constituent_texts = {}, {}, {}
        # per-item judgment bookkeeping: gate -> {item: (fingerprint of
        # the texts its LAST judgment read, whether it passed)} (a gate
        # error marks nothing; D-166). An item is covered when its last
        # judgment passed on its current texts (`uncovered`), stale when
        # its last judgment was on other texts (`stale`). A resume restores
        # every gate's last judgments
        self.judged = {g.name: {} for g in CHECK_ROWS}
        # the claims a repair round rewrote to state a missing fact, each
        # with its text before (`premise_repair`, D-200)
        self.premise_rewrites = {}
        # the links whose such rewrite was undone: recorded, not repaired again
        self.premise_undone = set()
        for check, items in (self.preload.get("judged") or {}).items():
            if check in self.judged:
                self.judged[check].update(items)
        # each check phase's progress — the rounds done, their records, its
        # cap and whether the extra round was used — so a run resumed from a
        # round's checkpoint counts on from there (`run_phase`)
        self.phase_rounds = dict(self.preload.get("phase_rounds") or {})
        self.gen_errors = []
        # each claim's blast radius in the current claim repair round
        # (`Phases._repair_round`, read by `plan_cost`)
        self._blast = {}
        # a part's "fit the whole's new wording" repair line -> (the whole,
        # the plain misfit line it falls back to when the whole's rewrite
        # fails), for `Texts.repair_claims` (G9 MSG-46)
        self.after_whole = {}
        # the items each check judges in a sweep (`rejudge`), else None
        self._rejudged = None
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
        resumed = sum(ok for v in self.judged.values() for _fp, ok in v.values())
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
        self.restore_register(self.preload.get("register"))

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
        # restatement check like edges, but repaired with definition wording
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
        # the isolation check's context per claim (held causes, unknown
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

    @property
    def cause_pairs(self):
        """The cause-order check's outcomes and pairs, from the numbers as
        they stand: a number edit (the review's) can take a pair out of the
        check or bring one in."""
        return qc_checks.cause_order_pairs(self.graph)

    @property
    def cause_ids(self):
        """{outcome: every cause the cause-order judgment of it reads}."""
        pairs = self.cause_pairs
        return {t: sorted({e["source"] for e in self.graph["edges"]
                           if e["target"] == t
                           and qc_checks.link_strength_band(e) is not None})
                for t in pairs}

    def try_(self, desc, fn, default=None):
        """Decoration extras must never kill an expensive run: on failure,
        log it, record it, and fall back (missing text simply means
        template-only fuzzy for the affected pieces)."""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — classified: a bug raises in a strict run
            if errors.internal(e, desc):
                # the text is missing all the same (a unit fails on it), but
                # the cause is a bug, recorded in summary.json, not a failure
                self.gen_errors.append({"stage": desc, "error": f"internal error: "
                                        f"{type(e).__name__}", "internal": True})
                self.lines.append(f"WARNING: {desc}: internal error "
                                  f"({type(e).__name__}), recorded")
                return default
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
                "judged": self.judged, "report": self.report,
                "phase_rounds": self.phase_rounds, "register": self.register_state()}

    def run_or_reuse(self, phase, dets, gates, max_rounds):
        """`run_phase`, unless a resumed run had finished this phase (its
        record is in the report it had reached) under a round cap no lower
        than this one: its records are put back and nothing is judged
        again, so a resume never re-judges a residual and rewrites its note
        (connected-1080, 2026-11-10). Returns the phase's residuals."""
        prev = (self.report.get("resumed") or {}).get("previous_report") or {}
        rec = (prev.get("phases") or {}).get(phase)
        cap = (self.phase_rounds.get(phase) or {}).get("cap", 0)
        if not rec or (rec.get("residuals") and cap < max_rounds):
            return self.run_phase(phase, dets, gates, max_rounds, register=True)
        self.report.setdefault("phases", {})[phase] = rec
        for key in [x.name for x in dets] + [g.report_key for g in gates]:
            if key in prev:
                self.report[key] = prev[key]
        self.say(f"{phase}: finished before the resume — its judgments kept, "
                 f"nothing judged again")
        return rec.get("residuals") or {}

    def register_state(self):
        """The entity register as the checkpoint keeps it: the register,
        the texts it read and the claims its hints came from (None before
        it is first read)."""
        if self.entity_register is None:
            return None
        return {"register": self.entity_register.model_dump(),
                "fp": self._register_fp, "claims": self._hints_claims}

    def restore_register(self, saved):
        """A resumed run's entity register, and the hints derived from it
        (deterministic): no register call on resume, and the claim checks
        whose fingerprints read the hints match what the run judged."""
        if not saved:
            return
        from ..schemas import EntityRegister
        reg = EntityRegister.model_validate(saved["register"])
        self.entity_register, self._register_fp = reg, saved["fp"]
        self._hints_claims = saved["claims"]
        self.entity_hints = qc_checks.entity_cluster_hints(qc_checks.entity_name_warnings(
            reg, self.n2s, gate_pairs=qc_checks.gate_link_end_pairs(self.graph)))
        self.conflict_hints = qc_checks.conflict_pairs(reg, {*self.n2s, self.hyp_id})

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

    # ── the stage-2 API stage 3 uses (cleanup D5) ──────────────────────────

    def snapshot(self):
        """The live decoration's state: the graph (it carries the claim
        order: `index_graph` rebuilds it) and every text family, copied."""
        return {"graph": self.graph,
                "annotations": dict(self.annotations), "glossary": dict(self.glossary),
                "relations": dict(self.relations),
                "blurbs": dict(self.blurbs),
                "evidence": copy.deepcopy(self.evidence_texts),
                "gate_texts": copy.deepcopy(self.gate_texts),
                "constituents": dict(self.constituent_texts),
                "world": getattr(self.topic, "world", None),
                "gen_errors": len(self.gen_errors)}

    def restore(self, snap, reindex=False):
        """The decoration as `snapshot` left it. The structure tables are
        rebuilt when the graph is another (a structure edit was staged), or
        always with `reindex`. Every text family is COPIED from the
        snapshot, which stays as it was taken: a snapshot is restored more
        than once (a review unit's two attempts), and a write after the
        first restore must not reach it."""
        if reindex or self.graph is not snap["graph"]:
            self.index_graph(snap["graph"])
        self.annotations.clear()
        self.annotations.update(snap["annotations"])
        self.relations, self.blurbs = dict(snap["relations"]), dict(snap["blurbs"])
        self.evidence_texts = copy.deepcopy(snap["evidence"])
        self.gate_texts = copy.deepcopy(snap["gate_texts"])
        self.constituent_texts = dict(snap["constituents"])
        if snap.get("world") is not None and self.topic is not None:
            self.topic.world = snap["world"]           # a setting edit undone (D-162)
        self.glossary = self.glossary_now()

    #: a text item's family: ("prop", claim), ("reason", (s, t)), ("blurb",
    #: claim), ("evidence", claim), ("gate_text", (g, s, t)), ("part", (s, whole))
    _FAMILY = {"prop": "annotations", "reason": "relations", "blurb": "blurbs",
               "evidence": "evidence_texts", "gate_text": "gate_texts",
               "part": "constituent_texts"}

    def set_text(self, item, value):
        """Store one text item as given (a report or gate text is its whole
        record); a claim's new text also refreshes the glossary."""
        group, ident = item
        getattr(self, self._FAMILY[group])[ident] = value
        if group == "prop":
            self.glossary = self.glossary_now()

    def drop_claim(self, x):
        """A deleted claim leaves the decoration: its proposition,
        starting-credence text, report and every link text at it."""
        self.annotations.pop(x, None)
        self.relations = {k: v for k, v in self.relations.items() if x not in k}
        self.blurbs = {k: v for k, v in self.blurbs.items() if k != x}
        self.evidence_texts = {k: v for k, v in self.evidence_texts.items() if k != x}

    def follow_structure(self, graph):
        """Every structure table rebuilt from an edited skeleton, the claim
        order included."""
        self.index_graph(graph)
        self.glossary = self.glossary_now()

    def set_plan(self, stage1):
        """A new stage-1 result (the review's plan follows): the plan
        entries the claim writer and the plan anchor read."""
        self.stage1 = stage1
        self.planned = stage1.entries

    def restore_judgments(self, judged):
        """Each check's last judgments as a saved state holds them (a
        resumed review round)."""
        self.judged = judged

    def detach_checkpoint(self):
        """Never write the run's checkpoint again (stage 3 edits a copy)."""
        self.ckpt = None

    @property
    def topic(self):
        """The debate and its plan (`schemas.Topic`), as stage 1 handed
        them over."""
        return self.stage1.topic

    def reannotate(self, nid, feedback, case_props, case_reasons, mode=None,
                   fallbacks=None, material=True):
        """Rewrite ONE flagged claim against the current case and the
        current graph (`annotate.reannotate`): after a review's structure
        edit, the claim's new neighbourhood (§H5). `material` off: no
        planned material in the message (a review's `replace_fact`)."""
        return annotate.reannotate(
            self.client, self.graph, nid, self.topic, self.hyp_id,
            feedback, case_props, case_reasons, mode=mode, fallbacks=fallbacks,
            material=material, **self.word_limits)

    def checkpoint(self, stage):
        if self.ckpt:
            self.ckpt.save(stage, self.relations, self.blurbs,
                           extras=self.extras())

    def must_read(self, e):
        """The strength an edge's relation must land, in BAND WORDS only
        (no writer-facing text names a magnitude)."""
        return ("the two clauses must read so that the cause "
                + C.factor_phrase(e["up"], e["down"], "the outcome"))

    def repair_anchor(self, nid, how):
        """A claim repair's ONE planned-material anchor (P16), by how the
        claim is repaired: "whole" — a rewrite goes back to its stage-1
        slot entry, the material the plan check vetted, and leaves it only
        when the finding is about the material itself (D-43, now whole
        rewrites only); "passage" — only the replacement words come from it
        (D-64's anchor, the review's too); "definition" — it keeps only its
        subject (D-45); "premise" — the claim adds the missing fact and
        keeps the rest (D-200). The material itself is printed bare in the repair
        message (`annotate.strand_lines`)."""
        return annotate.material_anchor(self.planned, nid, how)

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
        A generation that failed validation twice lands here (D-46); the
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
                    else (t, s, "its part, a condition of it"))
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
        return annotate.render_case_block(self.graph, case, lr,
                                          header=reasons.RELATION_CASE_HEADER)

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
        text exists yet), so its cross-strand things reach the cluster check
        as hints; the text phase re-reads it with every report and
        source.

        The hints (cross-strand things for the cluster check, claims that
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
                    qc_checks.entity_name_warnings(
                        reg, self.n2s, gate_pairs=qc_checks.gate_link_end_pairs(self.graph)))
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
        reg = self.entity_register
        return [e.name for e in (reg.entities if reg else [])
                if len(e.mentions) >= 1]


def decorate(client, graph, stage1, annotations, workers, *, with_judges,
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
         text checks judge, repairs merged per text item (never a claim),
         re-judge; up to `qc_rounds[1]` repair rounds.
      4. FINAL JUDGMENT — every check judges once more, with no repairs,
         exactly the items whose fingerprint (everything its judge reads)
         changed since their last judgment (`final_pass`); after it, every
         item was last judged on its final text, and a judge call that
         still failed is reported under `judge_failures`.

    Each phase's last judgment is its measurement: what it still flags is
    recorded as the phase's residuals. `with_judges=False` runs the zero-call
    checks only. `log` streams one line per pass as it lands.

    Mutates `annotations` ({claim: text}) in place when repairs rewrite
    claims. Returns
    (glossary, blurbs, relations, report, reporter_lines)."""
    claim_rounds, text_rounds = qc_rounds
    d = Decoration(client, graph, stage1, annotations, workers, with_judges=with_judges,
                   word_limits=word_limits, preload=preload, ckpt=ckpt, log=log)
    u0 = d.usage()
    d.run_or_reuse("claims", STEP1_DETS, CLAIM_CHECKS, claim_rounds)
    u1 = d.usage()
    d.generate()
    u2 = d.usage()
    d.run_or_reuse("texts", TEXT_DETS, TEXT_CHECKS, text_rounds)
    u3 = d.usage()
    # every check, once more, on what changed since it last judged
    d.final_pass()
    u4 = d.usage()

    report, lines = d.report, d.lines
    add_unwritten(d)
    if with_judges:
        add_final_judgment(d)
    add_rounds_and_spend(d, qc_rounds, (u0, u1, u2, u3, u4))
    d.checkpoint(point("texts", "end"))
    if extras_out is not None:
        extras_out.update({"evidence_texts": dict(d.evidence_texts),
                           "gate_texts": dict(d.gate_texts),
                           "constituent_texts": dict(d.constituent_texts)})
    return d.glossary, d.blurbs, d.relations, report, lines
