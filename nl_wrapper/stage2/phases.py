"""The check phases of stage 2 (`Phases`, a part of `Decoration`): judging
what is not signed off, the merged repair round, the phase engine
(`run_phase`: judge, repair, re-judge, up to the phase's round cap) and the
final judgment (`final_pass`). Which member of a flagged pair or set is
rewritten (`repair_pick`) is decided here too."""
import copy
from collections import defaultdict
from dataclasses import replace

from .. import edit_plan, errors
from .. import qc as qc_checks
from ..client import SharedSlots
from ..util import ThreadPool
from ..util import trunc as _trunc
from . import premise_repair
from .common import pkey, point, split_advisory, split_judge_errors
from .fixes import claim_items, fixes_of, implicated, is_passage
from .memory import Ratchet
from .report import structure_qc_report
from .table import (
    CHECK_BY_KEY,
    CHECK_ROWS,
    CLAIM_CHECKS,
    REGISTER_CHECKS,
    REGISTER_DETS,
    STEP1_DETS,
    TEXT_CHECKS,
    TEXT_DETS,
    end_of_phase,
    is_measure_only,
    item_key,
    judge_error,
    measure_only,
)


class Phases:
    """The check phases of a `Decoration`: judging, the merged repair round,
    the phase engine (`run_phase`) and the final judgment (`final_pass`)."""

    # ── which member of a flagged pair / set gets rewritten ─────────────
    # The one whose rewrite disturbs the LEAST already-written decoration.
    # `repair_cost` counts the OTHER nodes bound to a member's current text:
    # a proposition rewrite invalidates every text that quoted or was
    # written against it — the claims joined to it by a link, the relation
    # on each of its edges, the gate texts and constituent texts that name
    # it — and those are what `_apply` rebuilds. The hypothesis is fixed
    # input and never a candidate.
    #   ONE order decides every pick (ruling Q12, `repair_key`): the edit
    # plan's key — blast radius, `repair_cost`, then the LATER member in the
    # claim order (the earlier text keeps its wording), then the id. A pair
    # rewrites the first member; a set keeps only the last.
    def repair_cost(self, nid):
        if nid == self.hyp_id or nid not in self.claims:
            return float("inf")
        dep = set(self.linked_of.get(nid, ()))
        for s, t in self.relations:
            if nid == s:
                dep.add(t)
            elif nid == t:
                dep.add(s)
        for key in self.gate_texts:
            if nid in key:
                dep.update(key)
        for key in self.constituent_texts:
            if nid in key:
                dep.update(key)
        dep.discard(nid)
        return len(dep)

    def claim_rank(self, n):
        return self.cidx.get(n, -1)

    def repair_key(self, nid):
        """The one tie-break order (see above): lower is rewritten first."""
        return (*self.plan_cost(("prop", nid)), nid)

    def repair_pick(self, nodes):
        """The member of a flagged pair/set to rewrite (see above)."""
        return min(nodes, key=self.repair_key)

    def repair_keep(self, nodes):
        """The member of a flagged set that keeps its text: the one
        `repair_pick` would pick last."""
        return max(nodes, key=self.repair_key)

    def repair_rest(self, nodes):
        """For a flagged SET: every rewritable member but `repair_keep`'s;
        the hypothesis is never rewritten."""
        nodes = list(dict.fromkeys(nodes))
        if not nodes:
            return []
        keep = self.repair_keep(nodes)
        return [n for n in nodes if n != keep and n in self.claims]

    # ── the edit plan's cost order (see edit_plan) ──────────────────────
    def blast_radius(self, gates, gl):
        """{claim: how many claim-gate verdicts read its text} — the
        judgments a rewrite of it would make stale."""
        count = defaultdict(int)
        for g in gates:
            if not g.enabled(self):
                continue
            for k in g.universe(self, gl):
                for n in g.reads(self, k):
                    count[n] += 1
        return dict(count)

    def plan_cost(self, key):
        """One item's cost (lower is changed first): a claim's blast radius,
        then its dependent texts, then the later-written; a link account
        the weaker link first."""
        group, ident = key
        if group == "prop":
            return (self._blast.get(ident, 0),
                    self.repair_cost(ident), -self.claim_rank(ident))
        if group == "reason":
            band = qc_checks.link_strength_band(self.emap.get(ident) or {})
            return (0, band if band is not None else 0, 0)
        return (0, 0, 0)

    def plan_depth(self, key):
        """How far downstream an item sits (its claim's ancestor count):
        upstream fixes are accepted first."""
        group, ident = key
        n = ident if group == "prop" else (ident[0] if group == "reason" else None)
        return len(self.iso_anc.get(n, ())) if isinstance(n, str) else 0

    # ── judgment bookkeeping ────────────────────────────────────────────
    def uncovered(self, gate, gl, universe=None):
        """The items of `gate` whose last judgment did not pass on their
        CURRENT texts (a failure on unchanged texts is judged again)."""
        if universe is None:
            universe = gate.universe(self, gl)
        mine = self.judged.get(gate.name) or {}
        return {k for k in universe if mine.get(k) != (gate.fp(self, k, gl), True)}

    def mark_judged(self, gate, keys, fails, gl, passed_only=False):
        """Record the text each judged item was judged against. A gate
        error marks nothing. `passed_only` leaves failed items unmarked, so
        they are re-judged next pass (and a crash between a failure and its
        repair cannot resume past it); an advisory flag counts as judged.
        The phase checkpoints after every pass: a resume then re-judges only
        what is not signed off against its current text."""
        if self._rejudged is not None:      # a sweep records what it judged
            self._rejudged.setdefault(gate.report_key, set()).update(
                item_key(k) for k in keys)
        errored = {gate.fkey(f) for f in fails if errors.no_verdict(f)}
        skip = set(errored)
        if passed_only:        # an advisory flag counts as judged
            skip |= {gate.fkey(f) for f in fails if not f.get("advisory")}
        for k in keys:
            if k in errored:
                continue
            # the texts this verdict is on, and whether it passed (D-166)
            self.judged.setdefault(gate.name, {})[k] = (gate.fp(self, k, gl), k not in skip)

    def stale(self, gate, gl, universe=None):
        """The items of `gate` whose LAST judgment, passed or failed, was not
        on their current texts (`Check.fp`): something its judge reads
        changed since, it was never judged, or its judge call failed."""
        if universe is None:
            universe = gate.universe(self, gl)
        mine = self.judged.get(gate.name) or {}
        return {k for k in universe if (mine.get(k) or (None,))[0] != gate.fp(self, k, gl)}

    def _run_check(self, g, slots, gl, only, final=False):
        """Check `g`'s judgment of the items `only` (None: its whole
        universe): (keys judged, failures). A check that fails as a whole
        makes every item it was to judge a judge error: re-judged next pass,
        reported if it stays (in the final judgment, a judge failure,
        reported rather than left unjudged in silence)."""
        try:
            return g.run(self, slots, gl, only, False)
        except Exception as e:  # noqa: BLE001 — the run must go on (classified)
            if errors.internal(e, f"{g.title}{' (final judgment)' if final else ''}"):
                ks = sorted(g.universe(self, gl) if only is None else only, key=str)
                return ks, [{**judge_error(g, k, ""), "kind": errors.INTERNAL_ERROR}
                            for k in ks]
            note = f"the check failed: {_trunc(str(e), 200)}"
            if final:
                ks = sorted(only, key=str)
                self.gen_errors.append({"stage": f"final judgment: {g.title}",
                                        "error": str(e)[:300]})
                self.lines.append(f"WARNING: {g.title} failed in the final judgment — "
                                  f"{len(ks)} item(s) not judged: {_trunc(str(e), 110)}")
            else:
                ks = sorted(g.universe(self, gl) if only is None else only, key=str)
                self.gen_errors.append({"stage": g.title, "error": str(e)[:300]})
                self.lines.append(f"WARNING: {g.title} failed — {len(ks)} item(s) "
                                  f"not judged: {_trunc(str(e), 110)}")
            return ks, [judge_error(g, k, note) for k in ks]

    def _take(self, g, ks, fails, gl):
        """One check's judgment, taken in: a measure-only check's findings
        reported as such, the items marked judged, judge errors and
        advisory flags split off. Returns (failures, judge errors,
        advisory)."""
        if is_measure_only(g.name):
            fails = [x for f in fails for x in measure_only(g, f, self.hyp_id)]
        self.mark_judged(g, ks, fails, gl, passed_only=True)
        fails, errs = split_judge_errors(fails)
        fails, adv = split_advisory(fails)
        return fails, errs, adv

    def rejudge(self, full=(), label="review:sweep"):
        """Stage 3's sweep: every check once over the current texts, no
        repairs, on a fresh report (the run's own is put back after). A
        check re-judges its `stale` items, as the final judgment does
        (ruling H7): those whose LAST judgment, passed or failed, was not on
        their current texts. The checks in `full` re-judge every item. An
        item the sweep judged keeps its verdict (D-166). Returns (the QC
        report of this judgment, its unwritten
        texts, the enabled checks, {report key: every item}, {report key:
        the items judged})."""
        saved, signed, gl = copy.deepcopy(self.report), self.judged, self.glossary
        # the phase engine judges what is not covered: all but the stale
        held = {g.name: {} if g.name in full or not g.enabled(self) else {
            k: (g.fp(self, k, gl), True) for k in g.universe(self, gl) - self.stale(g, gl)}
            for g in CHECK_ROWS}
        self.judged = copy.deepcopy(held)
        self.report = {"semantics": saved.get("semantics")}
        self._rejudged = {}
        try:
            self.ctx(label)
            self.run_phase("claims", STEP1_DETS, CLAIM_CHECKS, 0, register=True)
            self.run_phase("texts", TEXT_DETS, TEXT_CHECKS, 0, register=True)
            self.report["unwritten"] = {k: [("->".join(x) if isinstance(x, tuple) else x)
                                            for x in v]
                                        for k, v in self.unwritten().items() if k != "reason"}
            out = structure_qc_report(self.report)
            live = [g for g in CHECK_ROWS if g.enabled(self)]
            universe = {g.report_key: {item_key(k) for k in g.universe(self, gl)}
                        for g in live}
            unwritten, rejudged = self.report["unwritten"], self._rejudged
        finally:
            self._rejudged = None
            for name, items in self.judged.items():       # the sweep's verdicts
                signed.setdefault(name, {}).update(
                    {k: v for k, v in items.items() if held.get(name, {}).get(k) != v})
            self.report, self.judged = saved, signed
        return out, unwritten, live, universe, rejudged

    def final_pass(self):
        """Stage 2's LAST judgment (D-41): every enabled check
        judges once more exactly its `stale` items, on the final texts,
        with no repairs. Its verdicts replace those items' entries in the
        check's residuals (`remaining`), advisory flags and judge errors
        (`final_gate_errors`); each finding it raises carries
        `final_pass: True` — nothing was left to repair it. Records
        report["final_pass"] (per check: items re-judged, findings,
        advisory flags, judge errors; the calls' usage)."""
        if not self.with_judges:
            return {}
        gl = self.glossary
        live = [g for g in CHECK_ROWS if g.enabled(self)]
        todo = {g.name: self.stale(g, gl) for g in live}
        gates = [g for g in live if todo[g.name]]
        if not gates:
            self.report["final_pass"] = {"checks": {}}
            self.say("final judgment: every item was last judged on its final text")
            return {}
        self.ctx("final")
        u0 = self.usage()
        slots = SharedSlots(self.client, self.workers)

        def judge(todo):
            mine = [g for g in gates if todo.get(g.name)]
            with ThreadPool(max_workers=len(mine)) as ex:
                futs = {g.name: ex.submit(self._run_check, g, slots, gl, todo[g.name], True)
                        for g in mine}
                return [(g, futs[g.name].result()) for g in mine]
        results = judge(todo)
        # a judge call that failed is asked once more, its item alone (D-179)
        lost = {g.name: {g.fkey(f) for f in fails if errors.no_verdict(f)}
                for g, (_ks, fails) in results}
        if any(lost.values()):
            again = {g.name: fails for g, (_ks, fails) in judge(lost)}
            results = [(g, (ks, [f for f in fails if not errors.no_verdict(f)]
                            + again[g.name]) if g.name in again else (ks, fails))
                       for g, (ks, fails) in results]
        checks = {}
        for g, (ks, fails) in results:
            fails, errs, adv = self._take(g, ks, fails, gl)
            fails = [{**f, "final_pass": True} for f in fails]
            adv = [{**f, "final_pass": True} for f in adv]
            again = {item_key(k) for k in ks}

            def keep(lst, again=again, g=g):
                return [f for f in lst or () if item_key(g.fkey(f)) not in again]
            e = self.report.setdefault(g.report_key, {"checked": 0, "failures": [],
                                                      "remaining": []})
            e["remaining"] = keep(e.get("remaining")) + fails
            e["advisory"] = keep(e.get("advisory")) + adv
            e["final_gate_errors"] = keep(e.get("final_gate_errors",
                                                e.get("gate_errors"))) + errs
            checks[g.report_key] = {"rejudged": len(ks), "failures": len(fails),
                                    "advisory": len(adv), "gate_errors": len(errs)}
        usage = self.delta(u0, self.usage())
        self.report["final_pass"] = {"checks": checks, "usage": usage}
        self.say("final judgment: re-judged on the final texts, no repairs — "
                 + ", ".join(f"{CHECK_BY_KEY[k].title} {v['rejudged']}"
                             + (f" ({v['failures']} finding(s))" if v["failures"] else "")
                             + (f" ({v['gate_errors']} judge error(s))"
                                if v["gate_errors"] else "")
                             for k, v in checks.items())
                 + f" — {usage.get('calls', 0)} call(s)")
        return checks

    # ── the QC phases (the two-phase plan, D-39) ─────────────────────────
    # Two phases, each closed before the next starts: CLAIMS (the zero-call
    # claim screens and the claim gates) runs before any generated text
    # exists; the claims are then frozen and the texts generated; then TEXTS
    # (the zero-call text screens, the entity register and the text checks).
    # A pass JUDGES everything not yet signed off against its current text
    # — every gate CONCURRENTLY, under one bound on calls in flight — then
    # REPAIRS every finding at once, merged per item (one rewrite carrying
    # all of an item's findings), and the next pass re-judges what changed.
    # At most `max_rounds` repair rounds; what the last judgment still flags
    # is the phase's residual.

    def say(self, line):
        """A report line, streamed live as well."""
        self.lines.append(line)
        self._log(f"    {line}")

    def _judge_pass(self, dets, gates, gl, first, register=False):
        """One judgment of a phase's checks on `gl`: the zero-call checks,
        then every enabled gate concurrently (the entity register re-read
        alongside when `register`; the register-reading checks after it).
        Returns {report key: {"checked", "failures", "advisory",
        "gate_errors", "warnings"}} in table order."""
        def det_entry(det):
            return {"checked": det.count(self, gl),
                    "failures": det.check(self, gl),
                    "warnings": det.warnings(self, gl) if det.warnings else []}

        out = {det.name: det_entry(det) for det in dets
               if det.name not in REGISTER_DETS}
        live = [g for g in gates if g.enabled(self)]
        slots = SharedSlots(self.client, self.workers)

        def run(g):
            only = (None if first and not self.judged[g.name]
                    else self.uncovered(g, gl))
            if only is not None and not only:
                return [], []
            return self._run_check(g, slots, gl, only)

        with ThreadPool(max_workers=len(live) + 1) as ex:
            reg = ex.submit(self.refresh_register, gl) if register else None
            futs = {g.name: ex.submit(run, g) for g in live
                    if reg is None or g.name not in REGISTER_CHECKS}
            if reg is not None:
                reg.result()
                for g in live:
                    if g.name in REGISTER_CHECKS:
                        futs[g.name] = ex.submit(run, g)
            results = [(g, futs[g.name].result()) for g in live]
        for g, (ks, fails) in results:
            fails, errs, adv = self._take(g, ks, fails, gl)
            out[g.report_key] = {"checked": len(ks), "failures": fails,
                                 "advisory": adv, "gate_errors": errs,
                                 "keys": list(ks)}
        for det in dets:
            if det.name in REGISTER_DETS:
                out[det.name] = det_entry(det)
        return out

    def fixes(self, phase, res, dets, gates):
        """(fixes, dropped): every finding of one judgment as edit-plan
        Fixes. A text phase never touches a claim: claim alternatives are
        dropped (and recorded), and a fix left with none is dropped."""
        fixes = []
        for det in dets:
            for f in res.get(det.name, {}).get("failures", []):
                fixes += fixes_of(self, det.name, det.route, f)
        for g in gates:
            for f in res.get(g.report_key, {}).get("failures", []):
                fixes += fixes_of(self, g.name, g.route, f)
        dropped = set()
        if phase == "texts":
            kept = []
            for fx in fixes:
                opts = []
                for o in fx.options:
                    dropped |= {pkey(k) for k, _, _ in o if k[0] == "prop"}
                    o = [x for x in o if x[0][0] != "prop"]
                    if o:
                        opts.append(o)
                if opts:
                    kept.append(replace(fx, options=opts))
            fixes = kept
        return fixes, sorted(dropped)

    def blamed(self, res, dets, gates):
        """The claim keys this judgment's findings blame (`implicated`) —
        the only claims a repair round may change."""
        out = set()
        for name in [det.name for det in dets] + [g.report_key for g in gates]:
            for f in res.get(name, {}).get("failures", []):
                out |= implicated(self, f)
        return claim_items(out)

    def _repair_round(self, phase, res, dets, gates, ratchet, planner=None,
                      only=None):
        """Repair one judgment's findings by the round's EDIT PLAN
        (`edit_plan`): each finding is fixed in one place, only claims a
        finding blames are ever changed, a text is changed or held but never
        both, and findings whose judged texts are changing wait (deferred).
        Each repaired item gets only its own feedback; the repair memory
        accumulates it across the phase and reverts a rewrite that traded
        one violation for another. A claim whose findings are all pair
        findings gets a PASSAGE EDIT; it is rewritten whole instead when the
        edit fails both tries (same round), when an earlier passage edit for
        the same finding did not clear it, or after a revert. `only`: repair
        just these fids (an extra round's deferred work)."""
        planner = planner or edit_plan.EditPlanner(self.plan_cost,
                                                   self.plan_depth)
        # the blast radius is part of every pick's order (`repair_key`), the
        # routes' included, so it is set before the findings are routed and
        # cleared when the round ends
        self._blast = (self.blast_radius(gates, self.glossary)
                       if phase == "claims" else {})
        fixes, dropped = self.fixes(phase, res, dets, gates)
        merged = {fx.fid: fx for fx in edit_plan.merge(fixes)}
        eligible = (self.blamed(res, dets, gates) if phase == "claims" else None)
        plan = planner.plan(fixes, only=only, eligible=eligible)
        ratchet.begin_round({k for fx in merged.values()
                             for o in fx.options for k, _, _ in o})
        reverted = []
        for key, kind, line in plan.items:
            if ratchet.observe(key, kind, line, self.text_of(key)):
                reverted.append(key)
                self.restore_text(key, ratchet.baseline(key))
        if any(k[0] == "prop" for k in reverted):
            self.glossary = self.glossary_now()
        # the kinds each item must NOT act on this round: findings deferred
        # (their verdicts are stale)
        mine = defaultdict(set)
        for key, kind, _l in plan.items:
            mine[key].add(kind)
        waiting = defaultdict(set)
        for fid, fx in merged.items():
            if fid in plan.accepted:
                continue
            for o in fx.options:
                for key, kind, _l in o:
                    waiting[key].add(kind)
        keys = list(dict.fromkeys(k for k, _, _ in plan.items))
        # a definition's whole is rewritten before its parts (stable: the
        # plan's order otherwise), so a part fits the whole's NEW wording
        props = {k[1] for k in keys if k[0] == "prop"}
        keys.sort(key=lambda k: not (k[0] == "prop" and props & set(
            self.parts_of.get(k[1], ()))))
        routed = [(key, ratchet.feedback(key, exclude=waiting[key] - mine[key]))
                  for key in keys]
        # escalation: a claim whose passage edit for a finding did not clear
        # it is rewritten whole this time
        escalated = sorted({k[1] for fid, ts in plan.accepted.items()
                            if fid in planner.passage_tried
                            for k in ts if k[0] == "prop"})
        modes = {key[1]: "passage" for key in keys
                 if key[0] == "prop" and key not in reverted
                 and key[1] not in escalated
                 and all(is_passage(k) for k in
                         ratchet.kinds(key, exclude=waiting[key] - mine[key]))}
        # each claim's ONE planned-material anchor, by how it is repaired
        # (P16): a definition misfit releases the material (D-45), a
        # passage edit takes only the replacement words from it (D-64), a
        # whole rewrite goes back to it (D-43)
        routed = [(key, fb + ([a] if key[0] == "prop" and (a := self.repair_anchor(
                      key[1], premise_repair.anchor_how(modes, key[1], ratchet.kinds(
                          key, exclude=waiting[key] - mine[key])))) else []))
                  for key, fb in routed]
        fallbacks = []
        before = self._text_families()
        rec = (self._apply(routed, modes=modes, fallbacks=fallbacks)
               if phase == "claims" else self._apply_texts(routed))
        premise_repair.note(self, plan.items, before)
        planner.record(plan)
        for fid, ts in plan.accepted.items():
            claims = [k[1] for k in ts if k[0] == "prop"]
            if (claims and all(n in modes and n not in fallbacks
                               and before["propositions"].get(n)
                               != self.glossary.get(n) for n in claims)):
                planner.passage_tried.add(fid)
        rec.pop("changed", None)
        out = {"repaired": rec, "items": len(routed),
               "reverted": sorted(pkey(k) for k in reverted),
               "changes": _changes(before, self._text_families()),
               "plan": _plan_record(plan, merged, keys, modes, fallbacks, escalated)}
        if dropped:
            out["claim_items_dropped"] = dropped
        self._blast = {}
        return out

    def _text_families(self):
        """Every text family as {item: text}: what a repair round diffs."""
        return {"propositions": dict(self.glossary),
                "reasons": dict(self.relations),
                "blurbs": dict(self.blurbs),
                "evidence": {k: v.get("text") for k, v in self.evidence_texts.items()},
                "gate_texts": {k: v.get("text") for k, v in self.gate_texts.items()},
                "constituents": dict(self.constituent_texts)}

    def run_phase(self, phase, dets, gates, max_rounds, register=False):
        """One QC phase: judge → repair → judge … up to `max_rounds` repair
        rounds, each by the phase's edit plan (`edit_plan`). At the cap,
        findings that were deferred and never attempted get ONE extra
        repair round of their own. Records every pass under
        report["phases"][phase] (with the plan at the end: findings deferred
        and never attempted, and how each changed claim was changed), each
        check's first judgment and phase-end residual under its report key
        (the `pass-1` view), and returns the residuals. The gates that never
        repair (`end_of_phase`) judge once, after the last pass, on the
        phase's final texts. `max_rounds` 0 judges once and never repairs
        (stage 3's sweep): a saved phase state is not resumed then, since
        its cap would allow repairs and its records are not this pass's."""
        run = _PhaseRun(self, phase, dets, gates, max_rounds, register)
        while run.one_pass():
            pass
        run.end_of_phase()
        return run.record()


def _changes(before, after):
    """{family: {item label: {"before", "after"}}} of every text a repair
    round changed."""
    def label(k):
        if isinstance(k, tuple) and len(k) == 3:      # a gate text
            return f"{k[0]}|{k[1]}->{k[2]}"
        if isinstance(k, tuple):
            return f"{k[0]}->{k[1]}"
        return k
    changes = {fam: {label(k): {"before": before[fam].get(k), "after": v}
                     for k, v in sorted(after[fam].items(), key=lambda kv: str(kv[0]))
                     if before[fam].get(k) != v}
               for fam in before}
    return {fam: c for fam, c in changes.items() if c}


def _plan_record(plan, merged, keys, modes, fallbacks, escalated):
    """A repair round's edit plan, as its record shows it."""
    return {"findings": len(merged),
            "targets": sorted(pkey(k) for k in keys),
            "passage": sorted(n for n in modes if n not in fallbacks),
            # whole rewrites: a passage edit that failed both tries
            # (cap or validation), a passage edit that did not
            # clear its finding, and every other rewrite
            "rewrite_fallback": sorted(fallbacks),
            "rewrite_escalated": escalated,
            "rewrite": sorted(k[1] for k in keys if k[0] == "prop"
                              and k[1] not in modes
                              and k[1] not in escalated),
            "deferred": sorted(plan.deferred),
            "ineligible": plan.ineligible,
            # gate overlap: findings more than one check raised
            "multi_check": {fid: sorted(fx.sources)
                            for fid, fx in sorted(merged.items())
                            if len(fx.sources) > 1}}


class _PhaseRun:
    """One run of a QC phase (`Phases.run_phase`): its checks, the rounds so
    far, the repair memory (`Ratchet`) and the edit planner. Each method is
    one step of the phase."""

    def __init__(self, d, phase, dets, gates, max_rounds, register):
        self.d, self.phase, self.dets = d, phase, dets
        self.max_rounds, self.register = max_rounds, register
        gates = gates if d.with_judges else ()
        self.end_gates = [g for g in gates if end_of_phase(g.name)]
        self.gates = [g for g in gates if not end_of_phase(g.name)]
        self.ratchet, self.rounds, self.first, self.last = Ratchet(), [], None, None
        saved = d.phase_rounds.get(phase) if max_rounds > 0 else None
        self.planner = edit_plan.EditPlanner(d.plan_cost, d.plan_depth)
        # each item's LATEST judgment decides whether it ships an advisory
        # flag: a re-judged item replaces (or clears) its earlier one
        self.adv_now = {}
        # the EXTRA round: at the cap, findings deferred and never attempted
        # get one more repair round of their own (once per phase)
        self.cap, self.extra = max_rounds, None
        self.k = 0
        if saved:
            self.resume(saved)
        # the gates that never repair (`end_of_phase`), judged on the final
        # texts; a claim judged before and not re-judged keeps its verdict
        self.end_res, self.end_usage, self.excl_done = {}, [], False

    def resume(self, saved):
        """A run resumed from a round's checkpoint: the rounds already done
        count against the cap, and their records stay in the report."""
        planner = self.planner
        self.k, self.rounds = saved["done"], list(saved["records"])
        self.cap = max(saved.get("cap", self.max_rounds), self.max_rounds)
        self.extra = frozenset() if saved.get("extra_used") else None
        pm = saved.get("planner") or {}
        planner.attempts.update(pm.get("attempts") or {})
        planner.changed |= {(g, tuple(i) if isinstance(i, list) else i)
                            for g, i in pm.get("changed") or ()}
        planner.deferred_seen |= set(pm.get("deferred_seen") or ())
        planner.deferred_last = set(pm.get("deferred_last") or ())
        planner.passage_tried |= set(pm.get("passage_tried") or ())
        self.ratchet.load(saved.get("ratchet"))
        self.d.say(f"{self.phase}: resumed after round {self.k} of at most {self.cap}")

    def judge_end(self):
        """The end-of-phase checks' judgment; an item judged before and not
        re-judged keeps its verdict."""
        d, end_res = self.d, self.end_res
        u0 = d.usage()
        r = d._judge_pass([], self.end_gates, d.glossary, True)
        for g in self.end_gates:
            v = r.get(g.report_key)
            if v is None:
                continue
            prev = end_res.get(g.report_key)
            if prev is not None:
                again = {item_key(x) for x in v.get("keys") or ()}
                for f in ("failures", "advisory", "gate_errors"):
                    v[f] = ([x for x in prev.get(f) or ()
                             if item_key(g.fkey(x)) not in again]
                            + list(v.get(f) or ()))
                v["keys"] = list({*map(item_key, prev.get("keys") or ()), *again})
                v["checked"] = len(v["keys"])
            end_res[g.report_key] = v
            self.adv_now[g.report_key] = {item_key(g.fkey(f)): f
                                          for f in v.get("advisory") or ()}
        self.end_usage.append(d.delta(u0, d.usage()))

    def track_advisory(self, res):
        """Each re-judged item's advisory flag replaces (or clears) its
        earlier one."""
        for g in self.gates:
            v = res.get(g.report_key)
            if v is None:
                continue
            cur = self.adv_now.setdefault(g.report_key, {})
            for item in v.get("keys") or ():
                cur.pop(item_key(item), None)
            for f in v.get("advisory") or ():
                cur[item_key(g.fkey(f))] = f

    def one_pass(self):
        """One judgment of the phase and, while findings remain under the
        cap, its repair round. False once the phase is done."""
        d, phase = self.d, self.phase
        self.k += 1
        k = self.k
        d.ctx(f"{phase}:{k}")
        u = d.usage()
        res = d._judge_pass(self.dets, self.gates, d.glossary, self.first is None,
                            register=self.register)
        self.first = self.first or res
        self.last = res
        self.track_advisory(res)
        found = {n: len(v["failures"]) for n, v in res.items() if v["failures"]}
        adv = sum(len(v.get("advisory") or []) for v in res.values())
        rec = {"pass": k, "findings": found,
               "advisory": {n: len(v["advisory"]) for n, v in res.items()
                            if v.get("advisory")}}
        errs = sum(len(v.get("gate_errors") or []) for v in res.values())
        # an errored judgment is no verdict: it is re-judged next pass
        todo = (bool(found) or bool(errs)
                or (phase == "texts" and bool(d.unwritten())))
        summary = ", ".join(f"{n} {c}" for n, c in found.items())
        if todo and k > self.cap and self.extra is None and self.max_rounds > 0 and found:
            waiting = self.planner.unattempted(d.fixes(phase, res, self.dets,
                                                       self.gates)[0])
            if waiting:
                self.extra, self.cap = waiting, self.cap + 1
                rec["extra_round"] = sorted(waiting)
        if not todo or k > self.cap:
            if self.end_gates and not self.excl_done and self.exclusion_round(
                    k, u, rec, found, summary, adv):
                return True
            rec["usage"] = d.delta(u, d.usage())
            self.rounds.append(rec)
            d.say(f"{phase} pass {k}: {sum(found.values())} finding(s)"
                  + (f" [{summary}]" if summary else "")
                  + f", {adv} advisory"
                  + (" — clean" if not todo else " — left as residuals"))
            return False
        extra, cap = self.extra, self.cap
        d.say(f"{phase} pass {k}: {sum(found.values())} finding(s)"
              + (f" [{summary}]" if summary else "")
              + f", {adv} advisory"
              + (f", {errs} judge error(s)" if errs else "")
              + (f" — extra round for {len(extra)} deferred finding(s)"
                 if k == cap and extra and cap > self.max_rounds else
                 " — repairing" if found or d.unwritten()
                 else " — re-judging"))
        if found or (phase == "texts" and d.unwritten()):
            d.ctx(f"{phase}:repair-{k}")
            rec.update(d._repair_round(
                phase, res, self.dets, self.gates, self.ratchet, self.planner,
                only=extra if cap > self.max_rounds and k == cap else None))
            pl = rec.get("plan") or {}
            if pl.get("targets"):
                d.say(f"{phase} plan {k}: {pl['findings']} finding(s), "
                      f"{len(pl['targets'])} text(s) changed — "
                      f"{len(pl.get('passage', []))} passage edit(s), "
                      f"{len(pl.get('rewrite_fallback', []))} rewrite(s) "
                      f"after a failed edit, "
                      f"{len(pl.get('rewrite_escalated', []))} escalated; "
                      f"{len(pl.get('deferred', []))} deferred")
        rec["usage"] = d.delta(u, d.usage())
        self.rounds.append(rec)
        d.keep_phase(phase, k, self.rounds, cap, extra, self.planner, self.ratchet)
        d.checkpoint(point(phase, k))
        return True

    def exclusion_round(self, k, u, rec, found, summary, adv):
        """The end-of-phase judgment; two claims it finds CANNOT BOTH HOLD,
        and a claim tied to the question in dispute beyond the case's links
        (`measure_only`), get one repair round of their own, then one more
        pass re-judges what changed. True when that round ran."""
        d, phase = self.d, self.phase
        self.excl_done = True
        d.ctx(f"{phase}:end")
        self.judge_end()
        ex = {n: v for n, v in self.end_res.items() if v["failures"]}
        if not (ex and self.max_rounds > 0):
            return False
        n_ex = sum(len(v["failures"]) for v in ex.values())
        d.say(f"{phase} pass {k}: {sum(found.values())} finding(s)"
              + (f" [{summary}]" if summary else "")
              + f", {adv} advisory — end of phase: {n_ex} "
                f"claim(s) that cannot both hold with another or are tied "
                f"to the question in dispute: repairing them")
        d.ctx(f"{phase}:repair-{k}")
        rec.update(d._repair_round(phase, ex, [], self.end_gates,
                                   self.ratchet, self.planner))
        rec["exclusion_round"] = True
        rec["usage"] = d.delta(u, d.usage())
        self.rounds.append(rec)
        d.keep_phase(phase, k, self.rounds, self.cap, self.extra, self.planner, self.ratchet)
        d.checkpoint(point(phase, k))
        return True

    def end_of_phase(self):
        """The checks that never repair judge on the final texts (again,
        after an exclusion round); their results join the phase's first and
        last judgments."""
        if not self.end_gates:
            return
        d, phase, rounds, end_usage = self.d, self.phase, self.rounds, self.end_usage
        d.ctx(f"{phase}:end")
        if any(r.get("exclusion_round") for r in rounds) or not self.excl_done:
            self.judge_end()       # after the exclusion round: what it changed
        res_end = self.end_res
        undone = (premise_repair.undo_ties(d, res_end.get("isolation_gate"))
                  if self.max_rounds > 0 else [])
        if undone:      # D-200: the final judgment reads the claims put back
            rounds[-1]["premise_undone"] = undone
            d.say(f"{phase} end: {len(undone)} claim(s) made to state a missing fact put "
                  f"back — the new words tied "
                  + "; ".join(f"{u['claim']} to {u['tied_to']}" for u in undone))
        self.first, self.last = {**self.first, **res_end}, {**self.last, **res_end}
        rounds[-1].setdefault("advisory", {}).update(
            {n: len(v["advisory"]) for n, v in res_end.items() if v.get("advisory")})
        rounds[-1]["end_of_phase"] = {
            "checks": [g.name for g in self.end_gates],
            "usage": ({k2: sum(x.get(k2, 0) for x in end_usage) for k2 in end_usage[0]}
                      if end_usage else {})}

        def end_line(v):
            return (f"{len(v.get('advisory') or [])} advisory"
                    + (f", {len(v['failures'])} that cannot both hold"
                       if v.get("failures") else "")
                    + (f" ({len(v['gate_errors'])} judge error(s))"
                       if v.get("gate_errors") else ""))
        d.say(f"{phase} end: judged on the final texts — "
              + ", ".join(f"{g.title} {end_line(res_end[g.report_key])}"
                          for g in self.end_gates if g.report_key in res_end))

    def record(self):
        """The phase's record in the report: every check's first judgment
        and residual, the rounds, the plan at the end. Returns the
        residuals."""
        d, phase, planner, rounds = self.d, self.phase, self.planner, self.rounds
        first, last = self.first, self.last
        final_fixes = (edit_plan.merge(d.fixes(phase, last, self.dets, self.gates)[0])
                       if last else [])
        plans = [r["plan"] for r in rounds if r.get("plan")]
        plan_end = {
            "deferred_unattempted": sorted(planner.unattempted(final_fixes)),
            "extra_round": bool(self.extra),
            # how each changed claim was changed, over the phase
            "passage_edits": sum(len(p.get("passage", [])) for p in plans),
            "rewrite_fallback": sum(len(p.get("rewrite_fallback", []))
                                    for p in plans),
            "rewrite_escalated": sum(len(p.get("rewrite_escalated", []))
                                     for p in plans),
            "rewrites": sum(len(p.get("rewrite", [])) for p in plans),
            "claims_changed": sorted(k[1] for k in planner.changed
                                     if k[0] == "prop")}
        residuals = {n: v["failures"] for n, v in last.items() if v["failures"]}
        for n, v in first.items():
            entry = {"checked": v["checked"], "failures": v["failures"],
                     "remaining": last.get(n, {}).get("failures", [])}
            if "gate_errors" in v:
                entry["gate_errors"] = v["gate_errors"]
                entry["final_gate_errors"] = last.get(n, v)["gate_errors"]
                # the advisory flags each item's latest judgment raised (on
                # the shipped text); the first pass's are kept for reference
                entry["advisory"] = list(self.adv_now.get(n, {}).values())
                entry["advisory_pass1"] = v["advisory"]
            if "warnings" in v:
                # a zero-call check re-reads every pass: its last reading is
                # the shipped text's
                entry["warnings"] = last.get(n, v).get("warnings", [])
                entry["warnings_pass1"] = v["warnings"]
            d.report[n] = entry
        d.report.setdefault("phases", {})[phase] = {
            "repair_rounds": sum(1 for r in rounds if "repaired" in r),
            "rounds": rounds, "residuals": residuals, "plan": plan_end}
        if plans:
            d.say(f"{phase} plan at the end: "
                  f"{len(plan_end['claims_changed'])} claim(s) changed "
                  f"({plan_end['passage_edits']} passage edit(s), "
                  f"{plan_end['rewrite_fallback']} rewrite(s) after a failed "
                  f"edit, {plan_end['rewrite_escalated']} escalated, "
                  f"{plan_end['rewrites']} other rewrite(s)); "
                  f"{len(plan_end['deferred_unattempted'])} deferred "
                  f"finding(s) never attempted")
        d.checkpoint(point(phase, "end"))
        return residuals
