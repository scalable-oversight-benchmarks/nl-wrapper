"""The check table: every judged QC family is one `Check` row (how to run
it, the items it covers, how a failure is keyed, fingerprinted and routed
to a repair) and every zero-call validator one `Det` row, so adding a
check is adding a row. With the fingerprint helpers the rows read.

A check's fingerprint holds every text its judge's prompt contains, so a
verdict goes stale when ANY of them changes, not only the item's own text
(tests/test_fingerprints.py holds every check to this; D-40). Texts fixed
for a run (the topic's plan notes and overlap notes) are left out. One
fingerprint serves the repair rounds and the final judgment alike (D-139).
"""
from dataclasses import dataclass, field

from .. import catalogue, errors, reasons
from .. import qc as qc_checks
from ..stage1 import strands
from .common import case_fp, duplicate_claims
from .routes import (
    iso_fp,
    route_claim_inference,
    route_cluster,
    route_coparent,
    route_dangling,
    route_definition,
    route_duplicate,
    route_gate_alone,
    route_gate_family,
    route_gate_strand,
    route_isolation,
    route_negation,
    route_prop_variety,
    route_restatement,
    route_verdict,
    run_isolation,
)
from .text_routes import (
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
    route_stale_frame,
)


def _cause_bands(d, k):
    """The strength band of every causal link into `k`, as the cause-order
    judge reads them (`qc.link_strength_band`)."""
    return tuple(sorted((e["source"], qc_checks.link_strength_band(e))
                        for e in d.graph["edges"] if e["target"] == k))


def _reports(d):
    """Every report on file as the observation judge reads it: its claim,
    its source and its observation."""
    return tuple(sorted((k, *_report(d, k)) for k in d.evidence_texts))


def _report(d, k):
    """One report's source and observation."""
    v = d.evidence_texts.get(k) or {}
    return (v.get("source", ""), v.get("observation", ""))


def cluster_reads(graph, topic, hyp_id):
    """{strand-pair key: every claim its judgments read}: both strands'
    claims; where they meet (the hypothesis, or for a gate strand with its
    host branch the gated link's outcome); and the meet of each cross pair
    the confirmation can judge (`PairGeometry.meet`)."""
    ids = {n["id"]: "" for n in graph["nodes"]}
    geo = qc_checks.pair_geometry(ids, graph, hyp_id)
    out = {}
    for sp in strands.cluster_pairs(graph, topic, ids, hyp_id):
        read = set(sp["a"]) | set(sp["b"])
        read.add(sp["gated"][1] if sp.get("host_pair") else hyp_id)
        for a in sp["a"]:
            for b in sp["b"]:
                if not geo.exempt(a, b) and geo.meet(a, b):
                    read.add(geo.meet(a, b))
        out[tuple(sp["key"])] = sorted(read)
    return out


def definition_reads(graph):
    """{whole: every claim its judgment reads}: the whole, its parts, the
    claims upstream that two parts share, and the claims of a connector
    between two parts (`qc.part_geometry`, D-137)."""
    out = {}
    for g in graph.get("conjunctions") or []:
        if not g.get("operator"):
            continue
        ups, linked = qc_checks.part_geometry(graph, {s: "" for s in g["sources"]})
        out[g["target"]] = sorted({g["target"], *g["sources"],
                                   *(u for us in ups.values() for u in us),
                                   *(m for _a, _b, mid in linked for m in mid)})
    return out


@dataclass(frozen=True)
class Check:
    """One judged QC family.

    `run(d, client, gl, only, prime)` -> (keys judged, failures);
    `universe(d, gl)` -> the item keys the gate covers on glossary `gl`
    (a phase's first-pass scope, and the final coverage report);
    `fkey(f)` -> a failure's item key; `fp(d, key, gl)` -> the fingerprint
    of every text the judgment of `key` depends on (an item is covered
    iff its CURRENT fingerprint carries a successful judgment — a phase's
    next pass re-judges exactly the uncovered items);
    `route(d, f)` -> repair items. `reads(d, key)` -> the claims a claim
    gate's judgment of `key` reads (`Phases.blast_radius`). `enabled(d)` gates the family. Every
    family splits unconfirmed flags out of its failures (advisory)."""
    name: str
    title: str
    run: object
    universe: object
    fkey: object
    fp: object
    route: object
    enabled: object = field(default=lambda d: True)
    # a measure-only check: which links of a confirmed finding get the one
    # end-of-phase repair round (`measure_only`); none by default (Q30, D-38)
    end_repair: object = field(default=lambda link, f, hyp: False)
    # the claims an item's judgment reads (a claim gate's): its blast
    # radius in the edit plan's cost order, since a rewrite of any of them
    # makes that verdict stale; none for a text gate
    reads: object = field(default=lambda d, k: ())

    @property
    def report_key(self):
        return f"{self.name}_gate"


def _pair(f):
    return (f.get("source"), f.get("target"))


CLAIM_CHECKS = (
    Check("coparent", "co-parent gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_coparent_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ss in d.mpt.items() if t in gl
                                  and all(s in gl for s in ss)},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              gl.get(s) for s in sorted(d.mpt.get(k, [])))),
          reads=lambda d, k: {k, *d.mpt.get(k, ())},
          route=route_coparent),
    # strand-pair screens, anchor-free — the general latent-coupling case;
    # screen-flagged node pairs confirmed by check_coupling
    Check("cluster", "cluster gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_cluster_check(
              cl, strands.cluster_pairs(d.graph, d.topic, gl, d.hyp_id,
                                        entity_hints=d.entity_hints),
              gl, d.workers, only=only, prime=prime,
              geometry=qc_checks.pair_geometry(gl, d.graph, d.hyp_id)),
          universe=lambda d, gl: {k for k, ids in d.cl_ids.items()
                                  if all(n in gl for n in ids)},
          fkey=lambda f: tuple(f.get("strands") or ("?", "?")),
          # the strands' claims, every meet its judgments read, and the
          # entity-register hint (a new hint re-judges the pair)
          fp=lambda d, k, gl: (tuple((n, gl.get(n)) for n in d.cl_reads.get(k, ())),
                               d.entity_hints.get(frozenset(k))),
          reads=lambda d, k: set(d.cl_reads.get(k, ())),
          route=route_cluster,
          enabled=lambda d: bool(d.cl_ids)),
    # propositions only: restatement, causal direction, near-entailment
    Check("restatement", "restatement gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_restatement_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {
              (e["source"], e["target"]) for e in d.graph["edges"]
              if e["source"] in gl and e["target"] in gl}
          | {k for k in d.conj_pairs if k[0] in gl and k[1] in gl},
          fkey=_pair,
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1])),
          reads=lambda d, k: set(k),
          route=route_restatement),
    # the collider family the co-parent check cannot see and the anchor
    # nets deliberately exempt (see qc.gate_families)
    Check("gate_family", "gate-family gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_family_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k, us in d.ufam.items()
                                  if k[0] in gl and k[1] in gl
                                  and all(u in gl for u in us)},
          fkey=lambda f: tuple(f.get("edge") or ("?", "?")),
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1]), tuple(
              gl.get(u) for u in d.ufam.get(k, []))),
          reads=lambda d, k: {*k, *d.ufam.get(k, ())},
          route=route_gate_family,
          enabled=lambda d: bool(d.ufam)),
    # a definition's CLAIMS: each part fits the whole's rule, and no two
    # parts are one fact beyond what they share upstream — judged with the
    # other claim checks, before any part text exists
    Check("definition", "definition gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_definition_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ps in d.parts_of.items()
                                  if t in gl and any(s in gl for s in ps)},
          fkey=lambda f: f.get("whole"),
          # the whole, its parts and the claims upstream two parts share
          fp=lambda d, k, gl: tuple((n, gl.get(n)) for n in d.def_reads.get(k, ())),
          reads=lambda d, k: set(d.def_reads.get(k, ())),
          route=route_definition,
          enabled=lambda d: bool(d.parts_of)),
    # the order of an outcome's causes, read from the claims, against the
    # order of their links' strengths — ADVISORY ONLY, never repaired: the
    # whole-case review reads it
    Check("cause_order", "cause-order gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_cause_order_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ps in d.cause_pairs.items()
                                  if t in gl and all(x in gl for a, b, _s in ps
                                                     for x in (a, b))},
          fkey=lambda f: f.get("target"),
          # the outcome, its causes, and each cause's strength band: the
          # judge reads the bands, and a number edit (the review's
          # shift_weight / swap_weights) changes the order it judges (D-141)
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (c, gl.get(c)) for c in d.cause_ids.get(k, ())), _cause_bands(d, k)),
          reads=lambda d, k: {k, *d.cause_ids.get(k, ())},
          route=lambda d, f: [],
          enabled=lambda d: bool(d.cause_pairs)),
    # each outcome's causes, read from the claims: can each act on it in
    # the case's direction without a fact neither claim states — ADVISORY
    # ONLY for now (D-147), never repaired: the whole-case review reads it
    Check("premise", "unstated-premise gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_premise_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime,
              setting=getattr(d.topic, "world", None)),
          universe=lambda d, gl: {t for t, cs in qc_checks.premise_links(d.graph).items()
                                  if t in gl and any(c in gl for c, _w in cs)},
          fkey=lambda f: f.get("target"),
          # the outcome, each cause with its direction, and the setting
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (c, gl.get(c), w) for c, w in qc_checks.premise_links(d.graph).get(k, ())),
              getattr(d.topic, "world", None)),
          reads=lambda d, k: {k, *(c for c, _w in qc_checks.premise_links(d.graph).get(k, ()))},
          route=lambda d, f: []),
    # each claim against every claim that is neither its cause nor
    # downstream of it, its causes known either way: by the local Markov
    # property they must not inform each other (qc.isolation_contexts). The
    # fingerprint is every claim (`iso_fp`)
    Check("isolation", "isolation gate",
          run=run_isolation,
          universe=lambda d, gl: {a for a, (held, _u, _t) in d.iso_ctx.items()
                                  if a in gl and all(p in gl for p in held)},
          fkey=lambda f: f.get("node"),
          fp=iso_fp,
          # its judge reads every claim, the same for every claim: its
          # ancestors stand in (a constant adds nothing to the cost order)
          reads=lambda d, k: {k, *d.iso_anc.get(k, ())},
          route=route_isolation,
          enabled=lambda d: bool(d.iso_ctx),
          # two claims that CANNOT BOTH HOLD (the judgments' majority)
          end_repair=lambda link, f, hyp: bool(link.get("excludes"))),
    # each claim against the question in dispute, its causes held: judged
    # every pass and repaired like any claim finding, the claim rewritten,
    # never the hypothesis (D-167). The judge reads the claim, its causes
    # and the hypothesis only
    Check("hyp_tie", "hypothesis-tie check",
          run=lambda d, cl, gl, only, prime: qc_checks.run_hyp_tie_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime,
              pairs=qc_checks.hyp_tie_pairs(d.graph, d.iso_ctx)),
          universe=lambda d, gl: {a for a, held in qc_checks.hyp_tie_pairs(
              d.graph, d.iso_ctx).items() if a in gl and all(p in gl for p in held)},
          fkey=lambda f: f.get("node"),
          fp=lambda d, k, gl: (gl.get(k), gl.get(d.hyp_id), tuple(
              (p, gl.get(p)) for p in (d.iso_ctx.get(k) or ((),))[0])),
          reads=lambda d, k: {k, *(d.iso_ctx.get(k) or ((),))[0]},
          route=route_isolation,
          enabled=lambda d: bool(d.iso_ctx)),
    # a gate against the outcome of the link it gates, on the written
    # claims: measure-only (D-48) — stage 1's plan check judges the
    # entries; this measures what still gets past it, and wording that
    # drifted from a sound plan
    Check("gate_alone", "gate-alone check",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_alone_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k in d.gate_keys if all(n in gl for n in k)},
          fkey=lambda f: tuple(f.get("key") or ()),
          fp=lambda d, k, gl: tuple(gl.get(n) for n in k),
          # repaired since 2026-11-10 (D-152): the gate claim is rewritten
          reads=lambda d, k: set(k),
          route=route_gate_alone,
          enabled=lambda d: bool(d.gate_keys)),
    # with the gate holding, a claim of its strand must not bear on the
    # gated link by itself: screening off (D-151)
    Check("gate_strand", "gate-strand check",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_strand_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k in d.gate_keys if all(n in gl for n in k)
                                  and any(m in gl for m in qc_checks.gate_strand_claims(
                                      d.graph, k[0]))},
          fkey=lambda f: tuple(f.get("key") or ()),
          fp=lambda d, k, gl: (tuple(gl.get(n) for n in k), tuple(
              (m, gl.get(m)) for m in qc_checks.gate_strand_claims(d.graph, k[0]))),
          reads=lambda d, k: {*k, *qc_checks.gate_strand_claims(d.graph, k[0])},
          route=route_gate_strand,
          enabled=lambda d: bool(d.gate_keys)),
)


TEXT_CHECKS = (
    # props + relation text; no template, no numbers
    Check("edge", "edge gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_edge_check(
              cl, d.graph, gl, d.relations, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.relations),
          fkey=_pair,
          # every claim rides in the judge's system prompt (the
          # screening-off question)
          fp=lambda d, k, gl: (case_fp(gl), d.relations.get(k)),
          route=route_edge,
          enabled=lambda d: bool(d.relations)),
    # each link account against its two claims as stated: a nearby version
    # of one of them, or no way the cause brings the outcome about
    Check("mechanism", "mechanism gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_mechanism_check(
              cl, gl, d.relations, d.workers, only=only, prime=prime,
              setting=getattr(d.topic, "world", None),
              marks=qc_checks.claim_marks(d.graph, gates=False)),
          universe=lambda d, gl: {k for k in d.relations
                                  if k[0] in gl and k[1] in gl},
          fkey=_pair,
          # every claim and the setting ride in the judge's system prompt
          fp=lambda d, k, gl: (case_fp(gl), getattr(d.topic, "world", None),
                               d.relations.get(k)),
          route=route_mechanism,
          enabled=lambda d: bool(d.relations)),
    # one outcome's link accounts read together: no two may take opposite
    # views of the same unstated fact
    Check("link_consistency", "link-consistency gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_link_consistency_check(
              cl, d.graph, gl, d.relations, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t in qc_checks.link_consistency_targets(
              d.graph, d.relations) if t in gl},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (s, gl.get(s), d.relations.get((s, k))) for s in
              qc_checks.link_consistency_targets(d.graph, d.relations).get(k, ()))),
          route=route_link_consistency,
          enabled=lambda d: bool(d.relations)),
    # claim + blurb -> the starting credence it conveys
    Check("credence", "credence gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_credence_check(
              cl, d.graph, gl, d.blurbs, d.workers, only=only, prime=prime,
              setting=getattr(d.topic, "world", None)),
          universe=lambda d, gl: {nid for nid, b in d.blurbs.items()
                                  if b and nid in gl},
          fkey=lambda f: f.get("node"),
          # every claim and the setting ride in the judge's system prompt
          fp=lambda d, k, gl: (case_fp(gl), getattr(d.topic, "world", None),
                               d.blurbs.get(k)),
          route=route_credence,
          enabled=lambda d: bool(d.blurbs)),
    # observation + the report's odds factor
    Check("evidence", "evidence gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_evidence_check(
              cl, d.graph, gl, d.evidence_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.evidence_texts),
          fkey=lambda f: f.get("node"),
          fp=lambda d, k, gl: (gl.get(k),
                               (d.evidence_texts.get(k) or {}).get("text")),
          route=route_evidence,
          enabled=lambda d: bool(d.evidence_texts)),
    # the fact on file vs the claim's linked claims — the instrument must
    # read on its own claim only — and vs the claim itself (no mere
    # re-assertion): EVERY observation, linked claims or not
    Check("observation", "observation gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_observation_check(
              cl, d.graph, gl, d.evidence_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: {nid for nid in d.evidence_texts
                                  if nid in gl},
          fkey=lambda f: f.get("node"),
          # the whole case its prompt shows, every claim and every report's
          # source and observation, its own included — a rewritten report
          # can change the verdict on another (a shared source, a
          # presupposition). Narrowed in the rounds by D-132 and reverted
          # (D-139): the narrow one shipped a final-pass finding unrepaired
          # in both of its first two real runs
          fp=lambda d, k, gl: (case_fp(gl), _reports(d)),
          route=route_observation,
          enabled=lambda d: bool(d.evidence_texts)),
    # the gated factor pair
    Check("gate_text", "gate-text gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_text_check(
              cl, d.graph, gl, d.gate_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.gate_texts),
          fkey=lambda f: (f.get("gate"), f.get("source"), f.get("target")),
          fp=lambda d, k, gl: (tuple(gl.get(x) for x in k),
                               (d.gate_texts.get(k) or {}).get("text")),
          route=route_gate_text,
          enabled=lambda d: bool(d.gate_texts)),
    # every part text of one whole, in one call: does any part's text
    # reveal anything about the whole's other parts?
    Check("constituent", "constituent gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_constituent_check(
              cl, d.graph, gl, d.constituent_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: {t for _s, t in d.constituent_texts if t in gl},
          fkey=lambda f: f.get("whole"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (s, gl.get(s), d.constituent_texts.get((s, k)))
              for s in d.parts_of.get(k, ()))),
          route=route_constituent,
          enabled=lambda d: bool(d.constituent_texts)),
)


CHECK_ROWS = CLAIM_CHECKS + TEXT_CHECKS


CHECK_BY_KEY = {g.report_key: g for g in CHECK_ROWS}


def item_key(k):
    """An item key, hashable (a key read back from JSON is a list)."""
    return tuple(item_key(x) for x in k) if isinstance(k, (list, tuple)) else k


#: the fields each check's failure records carry its item key in (its
#: `fkey` reads them back): one field holding the whole key, or one field
#: per part of a tuple key
_KEY_FIELDS = {"coparent": "target", "cluster": "strands",
               "restatement": ("source", "target"), "gate_family": "edge",
               "definition": "whole", "cause_order": "target", "premise": "target",
               "isolation": "node",
               "gate_alone": "key", "gate_strand": "key", "hyp_tie": "node",
               "edge": ("source", "target"),
               "mechanism": ("source", "target"), "link_consistency": "target",
               "credence": "node", "evidence": "node", "observation": "node",
               "gate_text": ("gate", "source", "target"), "constituent": "whole"}


def judge_error(gate, k, note):
    """A judge failure on item `k` of `gate`, shaped like the check's own
    gate errors (its `fkey` gives `k` back)."""
    f = _KEY_FIELDS[gate.name]
    k = item_key(k)
    fields = (dict(zip(f, k, strict=True)) if isinstance(f, tuple)
              else {f: list(k) if isinstance(k, tuple) else k})
    return {"check": gate.report_key, **fields, "kind": "gate_error", "note": note}


def item_name(k):
    """An item key as the report names it: "a->b" for a pair (a gate
    text's (gate, source, target): "gate->source->target")."""
    k = item_key(k)
    return "->".join(map(str, k)) if isinstance(k, tuple) else str(k)


#: checks judged and REPORTED but never repaired (nl_wrapper.catalogue):
#: measured only — every confirmed finding is an advisory flag marked
#: "measure_only" (D-48) — or advisory by design
MEASURE_ONLY_CHECKS = catalogue.MEASURE_ONLY_CHECKS


ADVISORY_ONLY_CHECKS = catalogue.ADVISORY_ONLY_CHECKS


def measure_only(g, f, hyp=None):
    """A confirmed finding of check `g`, which never repairs, as it is
    reported: an advisory flag marked "measure_only", except the links the
    row repairs at the end of its phase (`Check.end_repair`): isolation's two
    claims that CANNOT BOTH HOLD stay a finding of kind "exclusion" (a case
    that allows both is incoherent, D-38), and a claim tied to the question
    in dispute `hyp` one of kind "hypothesis_tie" (D-164)."""
    if errors.no_verdict(f) or f.get("advisory"):
        return [f]
    fix = [x for x in f.get("links") or () if g.end_repair(x, f, hyp)]
    rest = [x for x in f.get("links") or () if not g.end_repair(x, f, hyp)]
    ex = [x for x in fix if x.get("excludes")]
    tie = [x for x in fix if not x.get("excludes")]
    out = []
    if ex:
        out.append({**f, "links": ex, "kind": "exclusion",
                    "note": "; ".join(f"{f['node']} and {x['other']} cannot both hold "
                                      f"({x.get('inference', '')}): {x.get('carrier', '')!r} "
                                      f"in {x.get('carrier_in', f['node'])}" for x in ex)})
    if tie:
        out.append({**f, "links": tie, "kind": "hypothesis_tie",
                    "note": "; ".join(f"{f['node']} and {x['other']} inform each other "
                                      f"beyond the case's links, one of them the question in "
                                      f"dispute ({x.get('inference', '')})" for x in tie)})
    if rest or not fix:
        out.append({**f, **({"links": rest} if fix else {}),
                    "advisory": True, "measure_only": True})
    return out


def is_measure_only(name):
    """Whether the judged check `name` is measured, never repaired (its
    confirmed findings are advisory flags marked "measure_only")."""
    return name in MEASURE_ONLY_CHECKS


def end_of_phase(name):
    """Whether check `name` never repairs anything — a measure-only check
    or an advisory-only one — and so judges ONCE, at the end of its phase,
    on the final texts, when only the last verdict is reported (D-48)."""
    return name in MEASURE_ONLY_CHECKS or name in ADVISORY_ONLY_CHECKS


@dataclass(frozen=True)
class Det:
    """One zero-call validator: `check(d, gl)` -> the live failures,
    `warnings(d, gl)` -> advisory findings (levelled nets only),
    `count(d, gl)` -> how many items it looked at, `route(d, f)` -> the
    repair items for one failure."""
    name: str
    title: str
    check: object
    count: object
    route: object
    warnings: object = None


STEP1_DETS = (
    # identical claim prose (the annotation-order later one is rewritten)
    Det("duplicate", "duplicate-claim screen",
         check=lambda d, gl: duplicate_claims(gl, d.claim_order, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_duplicate),
    # negation/restatement across causal edges (the hypothesis is fixed
    # input, exempt)
    Det("negation", "negation check",
         check=lambda d, gl: qc_checks.negation_pairs(d.graph, gl),
         count=lambda d, gl: len(d.graph["edges"]),
         route=route_negation),
    # dangling references (claims must stand alone)
    Det("dangling", "dangling-ref check",
         check=lambda d, gl: qc_checks.dangling_refs(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_dangling),
    # verdict-shaped causal denials
    Det("verdict", "verdict check",
         check=lambda d, gl: qc_checks.verdict_shaped(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_verdict),
    # an inference built into a claim ("…, which marks …", "a sign that")
    Det("claim_inference", "claim-inference screen",
         check=lambda d, gl: qc_checks.claim_inference(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_claim_inference),
    # cross-strand proposition variety
    Det("prop_variety", "prop-variety net",
         check=lambda d, gl: [f for f in d.pv_check(gl)
                              if f["level"] == "failure"],
         warnings=lambda d, gl: [f for f in d.pv_check(gl)
                                 if f["level"] == "warning"],
         count=lambda d, gl: len(gl) - 1,
         route=route_prop_variety),
)


# blurb source variety: the first actual VERIFICATION of source variety —
# the global no-shared-sources constraint otherwise rests on prompt trust
# plus the serial used-list. Evidence
# OBSERVATIONS join the net (keyed "<node>/evidence"): one instrument
# reporting on two claims, or on a claim and vouching in another's blurb,
# correlates them the same way.
BLURB_VARIETY = Det(
    "blurb_variety", "blurb variety net",
    check=lambda d, gl: [f for f in d.variety_all() if f["level"] == "failure"],
    warnings=lambda d, gl: [f for f in d.variety_all()
                            if f["level"] == "warning"],
    count=lambda d, gl: len(d.blurbs) + len(d.evidence_texts),
    route=route_blurb_variety)


# a starting-credence text that says nothing beyond its band (the
# writer's fallback, or a blurb shrunk to the band alone)
BLURB_ECHO = Det(
    "blurb_echo", "starting-credence echo screen",
    check=lambda d, gl: qc_checks.blurb_echoes(
        {nid: reasons.strip_blurb_frame(b, gl[nid])
         for nid, b in d.blurbs.items() if b and nid in gl}),
    count=lambda d, gl: len(d.blurbs),
    route=route_blurb_echo)


# a blurb whose frame quotes a proposition that has since been rewritten
STALE_FRAMES = Det(
    "stale_blurb_frames", "stale blurb frames",
    check=lambda d, gl: [
        {"check": "stale_blurb_frames", "kind": "stale_frame", "node": nid,
         "note": "the starting-credence text quotes an outdated version of its claim"}
        for nid in sorted(nid for nid, b in d.blurbs.items()
                          if nid in gl and not reasons.frame_ok(b, gl[nid]))],
    count=lambda d, gl: len(d.blurbs),
    route=route_stale_frame)


# relation clauses that argue from the cause to the outcome ("suggests",
# "implies", "must be", …) instead of describing production; runs after
# generation, in every pass of the text phase
INFERENCE_SCREEN = Det(
    "inference_language", "inference-language screen",
    check=lambda d, gl: qc_checks.inference_language(d.relations),
    count=lambda d, gl: len(d.relations),
    route=route_inference_language)


# a generated text that uses a RESERVED band word of another band
# (calibration.RESERVED_FACTOR_WORDS / RESERVED_CREDENCE_WORDS): relation
# and gate clauses against their own factor's band, evidence effect
# sentences against the report's, blurbs against the claim's credence band;
# runs after generation, in every pass of the text phase
BAND_SCREEN = Det(
    "band_words", "band-word screen",
    check=lambda d, gl: qc_checks.band_word_screen(
        d.graph, gl, d.relations, d.gate_texts, d.evidence_texts, d.blurbs),
    count=lambda d, gl: (len(d.relations) + len(d.gate_texts)
                         + len(d.evidence_texts) + len(d.blurbs)),
    route=route_band_words)


def necessity(d, level):
    found = qc_checks.necessity_screen(d.graph, d.relations, d.gate_texts,
                                       d.evidence_texts)
    blocking = qc_checks.text_screens.NECESSITY_BLOCKING
    return found if (level == "failure") == blocking else []


# near-certainty wording ("requires", "only", "no ground exists") in a
# faint-to-moderate clause; blocking (qc.text_screens.NECESSITY_BLOCKING; off = warnings)
NECESSITY_SCREEN = Det(
    "necessity_words", "necessity-word screen",
    check=lambda d, gl: necessity(d, "failure"),
    warnings=lambda d, gl: necessity(d, "warning"),
    count=lambda d, gl: (len(d.relations) + len(d.gate_texts)
                         + len(d.evidence_texts)),
    route=route_necessity_words)


# the entity register's rules (one judged extraction, then zero calls): one
# source behind two reports FAILS; names / places / strands WARN
ENTITY_SOURCES = Det(
    "entity_sources", "entity-source check",
    check=lambda d, gl: qc_checks.entity_shared_sources(d.entity_register),
    count=lambda d, gl: len(d.evidence_texts),
    route=route_entity_sources)


ENTITY_NAMES = Det(
    "entity_names", "entity-name check",
    check=lambda d, gl: [],
    warnings=lambda d, gl: qc_checks.entity_name_warnings(
        d.entity_register, d.n2s, lowers=d.report_lowers,
        gate_pairs=qc_checks.gate_link_end_pairs(d.graph)),
    count=lambda d, gl: len(d.entity_register.entities) if d.entity_register else 0,
    route=lambda d, f: [])


def _prose_warnings(d, gl):
    """Model vocabulary in any generated text, and endings repeated across
    relation clauses or blurbs (warnings only)."""
    texts = {}
    for (s, t), r in d.relations.items():
        head, _, tail = r.partition("Should it not,")
        texts[f"{s}->{t}/if_true"] = head.replace("Should the cause hold,", "")
        texts[f"{s}->{t}/if_false"] = tail
    clauses = dict(texts)
    blurbs = {nid: reasons.strip_blurb_frame(b, gl.get(nid, ""))
              for nid, b in d.blurbs.items() if b}
    texts.update({f"{nid}/blurb": b for nid, b in blurbs.items()})
    for nid, v in d.evidence_texts.items():
        texts[f"{nid}/evidence"] = f"{v.get('observation', '')} {v.get('effect', '')}"
    for k, v in d.gate_texts.items():
        texts[f"{k[0]}|{k[1]}->{k[2]}/gate"] = v.get("text", "")
    for (s, t), v in d.constituent_texts.items():
        texts[f"{s}->{t}/part"] = v
    world = [*gl.values(), getattr(d.topic, "world", ""),
             getattr(d.topic, "hypothesis", "")]
    return (qc_checks.model_vocabulary(texts, world_texts=world)
            + qc_checks.repeated_endings(clauses, "relation clauses")
            + qc_checks.repeated_endings(blurbs, "blurbs")
            + qc_checks.repeated_closings(blurbs, "blurbs"))


# model vocabulary and repeated endings (r3 review): WARNINGS only
PROSE_WARNINGS = Det(
    "prose_warnings", "prose warnings",
    check=lambda d, gl: [],
    warnings=_prose_warnings,
    count=lambda d, gl: (len(d.relations) + len(d.blurbs)
                         + len(d.evidence_texts) + len(d.gate_texts)),
    route=lambda d, f: [])


# an observation whose demonstrative ("for that quarter", "those
# entries") neither it nor its own claim anchors (qc.dangling_observations)
# — the claims' dangling-reference screen, for reports; zero calls
DANGLING_OBSERVATION = Det(
    "dangling_observation", "dangling-observation screen",
    check=lambda d, gl: qc_checks.dangling_observations(
        {nid: v.get("observation") for nid, v in d.evidence_texts.items()}, gl),
    count=lambda d, gl: len(d.evidence_texts),
    route=route_dangling_observation)


# constituent text that points at the whole's other parts ("also",
# "another", "the other", "both", "one of the", …) — atomicity, zero calls
CONSTITUENT_SCREEN = Det(
    "constituent_screen", "constituent screen",
    check=lambda d, gl: qc_checks.constituent_leaks(d.constituent_texts, gl),
    count=lambda d, gl: len(d.constituent_texts),
    route=route_constituent_screen)


#: the text phase's zero-call checks, in the order their findings are
#: listed (and merged into repairs); the entity checks read the register
TEXT_DETS = (STALE_FRAMES, INFERENCE_SCREEN, BAND_SCREEN, NECESSITY_SCREEN,
             BLURB_ECHO, BLURB_VARIETY, DANGLING_OBSERVATION, CONSTITUENT_SCREEN,
             ENTITY_SOURCES, ENTITY_NAMES, PROSE_WARNINGS)


REGISTER_DETS = {"entity_sources", "entity_names"}


#: gates whose judgment reads the register (its cross-strand hints): in a
#: pass they start once the register read is done, the rest alongside it
REGISTER_CHECKS = {"cluster", "restatement"}


DETS = (*STEP1_DETS, *TEXT_DETS)


# the persisted qc_report layout (see structure_qc_report)
QC_DET = catalogue.SCREEN_CHECKS


QC_CHECKS = tuple(g.report_key for g in CHECK_ROWS)


QC_META = ("semantics", "usage", "qc_rounds", "generation_errors",
           "resumed")


USAGE_KEYS = ("calls", "in", "out", "cache_write", "cache_read")


ITEM_GROUPS = ("prop", "reason", "blurb", "evidence", "gate_text",
                "constituent")
