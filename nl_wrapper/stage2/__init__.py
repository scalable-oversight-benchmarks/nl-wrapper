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
from dataclasses import dataclass, field

from .. import annotate, catalogue, edit_plan, reasons
from .. import calibration as C
from .. import qc as qc_checks
from ..client import SharedSlots
from ..stage1 import strands, structure
from ..util import ThreadPool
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
from .memory import (  # noqa: F401  (the package's API)
    Ratchet,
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

# ── glossary primitives (shared with the annotation stage) ──────────────────


# ── cross-round repair memory ───────────────────────────────────────────────


# ── repair routes: one failure dict -> [(item key, kind, feedback line)] ────
# An item key is (group, ident): ("prop", node id), ("reason", (s, t)),
# ("blurb", node id), ("evidence", node id), ("gate_text", (g, s, t)) or
# ("constituent", whole id).
# Every QC pass routes its findings through these; the phase's repair
# memory (Ratchet) accumulates each item's feedback across its rounds.


def route_stale_frame(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "stale_frame",
             f"- the blurb frame for {nid} quotes outdated claim text; write "
             f"a fresh blurb for the current claim")]


def route_blurb_echo(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "echo",
             f"- your blurb for {nid} only states its band ({f['text']!r}); "
             f"give the reason, from how such things usually go in a world "
             f"like this one, that this claim starts where it does, and carry "
             f"the band word inside that sentence")]


def route_blurb_variety(d, f):
    """A collision pair repairs the entry whose CLAIM is the less bound of
    the two (the other keeps its text). An observation (key
    "<node>/evidence") routes to the evidence family, a blurb to the
    blurb family."""
    later = min(f["nodes"], key=lambda n: (
        d.repair_cost(d.vbase(n)),
        -d._rank(d.vbase(n)), n))
    other = next(x for x in f["nodes"] if x != later)
    nid = d.vbase(later)
    if nid not in d.claims:
        return []
    if later.endswith(EV_SUFFIX):
        return [(("evidence", nid), f"variety:{other}",
                 f"- your observation for {nid} shares the instrument or "
                 f"wording {f['phrase']!r} with another entry ({other}) — "
                 f"use a clearly DIFFERENT instrument and source, with a "
                 f"keeper and place of its own (never an office, register or "
                 f"district another claim names)")]
    return [(("blurb", nid), f"variety:{other}",
             f"- your blurb for {nid} shares the wording "
             f"{f['phrase']!r} with the blurb for {other} — write a "
             f"clearly DIFFERENT framing and colour; a blurb names no "
             f"source, record, or witness at all")]


def route_edge(d, f):
    """Every edge-gate finding is the RELATION's: "direction" /
    "magnitude" / "mismatch" (the relation answers a weakened version of
    the cause) / "inference" (the clauses argue from the cause to the
    outcome instead of describing production) / "relies_on" (the
    mechanism runs through a fact another claim states; it also rides on
    the other kinds) -> regenerate it with the miss quoted. The claims are
    never rewritten here: a restatement is the restatement gate's question,
    a near-certain pairing its near-entailment question."""
    key = (f["source"], f["target"])
    relies = [(("reason", key), f"relies_on:{c}",
               f"- edge {key[0]} -> {key[1]}: your clauses' mechanism relies "
               f"on what claim {c} states ({d.glossary.get(c, '')!r}"
               + (f"; your words: {f['relied_words']!r}"
                  if f.get("relied_words") else "")
               + f") — that claim is not part of this link, and the case "
                 f"weighs it on its own; describe how the cause acts on the "
                 f"outcome through a process of its own, neither assuming "
                 f"{c} holds nor that it fails; {d.must_read(d.emap[key])}")
              for c in f.get("relies_on") or []]
    if f.get("kind") == "relies_on":
        return relies
    if f.get("kind") == "inference":
        text = f.get("reason_text") or d.relations.get(key, "")
        return [*relies, (("reason", key), "inference",
                 f"- edge {key[0]} -> {key[1]}: a blind judge read your "
                 f"clauses ({text!r}) as an INFERENCE from the cause to the "
                 f"outcome, or the cause as evidence of it — {_PRODUCTION}; "
                 f"{d.must_read(d.emap[key])}")]
    return [*relies, (("reason", key), f.get("kind", "edge"),
             f"- edge {f['source']} -> {f['target']}: {f['note']}; "
             f"{d.must_read(d.emap[key])}")]


# the repair instruction shared by both relation-level direction failures
def route_mechanism(d, f):
    """A link account about a fact NEAR one of its claims, or with no way
    the cause brings the outcome about (the mechanism gate) -> regenerate
    it with the judge's reading quoted. The claims are never rewritten
    here: an account that needs a fact no claim states is left, if the
    regeneration cannot do without it, to the whole-graph review."""
    key = (f["source"], f["target"])
    if key not in d.emap:
        return []
    bits = []
    if f.get("nearby"):
        bits.append("they work on a fact NEAR one of the claims instead of "
                    f"the claim as stated ({f.get('nearby_why', '')})")
    if f.get("missing"):
        bits.append("they give no way the cause as stated brings the outcome "
                    f"about ({f.get('missing_why', '')})")
    if f.get("setting"):
        bits.append("one of them relies on something the case's setting says "
                    f"is not so ({f.get('setting_why', '')}); both happen inside "
                    f"the setting")
    return [(("reason", key), f"mechanism:{f.get('kind', 'mechanism')}",
             f"- edge {key[0]} -> {key[1]}: a blind judge read your clauses "
             f"as follows — {'; and '.join(bits)}. Rewrite them about the two "
             f"claims exactly as stated — the cause's own object, party and "
             f"step, and every part of the outcome — through a process the "
             f"case states or a reader can take for granted; "
             f"{d.must_read(d.emap[key])}")]


_PRODUCTION = ("rewrite both clauses as PRODUCTION: how the cause, holding "
               "or not, brings the outcome about or holds it off through a "
               "process in the world — never what its truth would let a "
               "reader conclude about the outcome")


def route_inference_language(d, f):
    """The zero-call screen's hit: the relation's clauses use inference
    wording -> regenerate that relation with the phrases quoted."""
    key = (f["source"], f["target"])
    if key not in d.emap or d.narr.get(key) not in d.claims:
        return []
    said = ", ".join(repr(p) for p in f["phrases"])
    return [(("reason", key), "inference_language",
             f"- edge {key[0]} -> {key[1]}: your clauses use inference "
             f"language ({said}) — they argue FROM the cause TO the outcome; "
             f"{_PRODUCTION}, and use none of those words; "
             f"{d.must_read(d.emap[key])}")]


def route_band_words(d, f):
    """The zero-call screen's hit: a generated text uses a reserved word of
    another band -> regenerate it with the words and its own band named
    (band words only, never numbers)."""
    words = ", ".join(repr(w) for c in f["clauses"] for w in c["words"])
    rule = (f"uses {words}, reserved strength word(s) of ANOTHER band; a "
            f"text may use its own band's words or none, never another "
            f"band's — convey the size through substance and register")
    item = f.get("item")
    if item == "relation":
        key = (f["source"], f["target"])
        if key not in d.emap or d.narr.get(key) not in d.claims:
            return []
        return [(("reason", key), "band_words",
                 f"- edge {key[0]} -> {key[1]}: your clauses ({f['note']}) "
                 f"{rule}; {d.must_read(d.emap[key])}")]
    if item == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.claims:
            return []
        g = d.gate_keys[key]
        return [(("gate_text", key), "band_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: your "
                 f"clauses ({f['note']}) {rule}; while the gate holds the "
                 f"cause {C.factor_phrase(g['up'], g['down'], 'the outcome')}")]
    if item == "evidence":
        if f["node"] not in d.claims:
            return []
        return [(("evidence", f["node"]), "band_words",
                 f"- your effect sentence for {f['node']} ({f['note']}) {rule}")]
    if item == "blurb":
        if f["node"] not in d.claims:
            return []
        return [(("blurb", f["node"]), "band_words",
                 f"- your blurb for {f['node']} ({f['note']}) uses {words}, "
                 f"likelihood word(s) reserved for ANOTHER credence band; use "
                 f"the claim's own band word or none, never another band's")]
    return []


def route_necessity_words(d, f):
    """Near-certainty wording under a faint-to-moderate factor: regenerate
    the text with the words quoted (`qc.text_screens.NECESSITY_BLOCKING`)."""
    words = ", ".join(repr(w) for c in f["clauses"] for w in c["words"])
    rule = (f"uses {words}, wording that claims near-certainty, under a "
            f"weak link; say how much the odds move without claiming the "
            f"outcome is required, ruled out or the only possibility")
    if f.get("item") == "relation":
        key = (f["source"], f["target"])
        if key not in d.emap or d.narr.get(key) not in d.claims:
            return []
        return [(("reason", key), "necessity_words",
                 f"- edge {key[0]} -> {key[1]}: your clauses ({f['note']}) "
                 f"{rule}; {d.must_read(d.emap[key])}")]
    if f.get("item") == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.claims:
            return []
        return [(("gate_text", key), "necessity_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
                 f"your clauses ({f['note']}) {rule}")]
    if f.get("item") == "evidence" and f["node"] in d.claims:
        return [(("evidence", f["node"]), "necessity_words",
                 f"- your effect sentence for {f['node']} ({f['note']}) {rule}")]
    return []


def route_credence(d, f):
    """A blurb whose stance a blind judge read in the wrong credence band:
    regenerate it with the miss named — band words only, never numbers."""
    nid = f["node"]
    if nid not in d.claims:
        return []
    words = f" ({f['grounds_words']!r})" if f.get("grounds_words") else ""
    out = [(("blurb", nid), f"grounds:{c}",
            f"- your blurb for {nid} rests on what claim {c} states "
            f"({d.glossary.get(c, '')!r}){words}: a starting credence comes from "
            f"how often claims like this hold in a world like this one, never "
            f"from another claim's content") for c in f.get("leans_on") or []]
    if f.get("invented"):
        out.append((("blurb", nid), "grounds:invented",
                    f"- your blurb for {nid} introduces a fact of this case "
                    f"that no claim states{words}: give the reason from how "
                    f"such things usually go in a world like this one"))
    if f.get("kind") == "grounds":
        return out
    got = C.credence_to_phrase(f.get("graded_credence", 0.5))
    want = C.credence_to_phrase(f.get("gold_credence", 0.5))
    return out + [(("blurb", nid), "credence",
                   f"- your blurb for {nid} reads as {got!r}, but the claim's "
                   f"starting credence is {want!r}: state that stance plainly, "
                   f"carrying the band word {want!r} (or a close equivalent)")]


def route_evidence(d, f):
    if f["node"] not in d.claims:
        return []
    return [(("evidence", f["node"]), "evidence_gate",
             f"- {f['node']}: {f['note']}")]


def route_observation(d, f):
    """Every verdict of the observation gate regenerates the evidence text:
    "bears_beyond" (kind "observation_beyond:<claim>": screening off),
    "restates_claim" (kind "observation_restates", with the re-asserting
    words quoted), "denies_claim" (kind "observation_denies", with the
    denying words quoted), presupposition and a shared source."""
    nid = f["node"]
    if nid not in d.claims:
        return []
    out = []
    if f.get("restates_claim"):
        said = f.get("restated") or f.get("observation", "")
        out.append((("evidence", nid), "observation_restates",
                    f"- your observation for {nid} merely RE-ASSERTS its own "
                    f"claim ({said!r} — {f['note']}); the claim is the state "
                    f"of the world, the observation is an instrument's "
                    f"reading: name a procedure, record or measurement and "
                    f"what it registered — something that would come out "
                    f"this way if the claim held and differently if not — "
                    f"never the claim's condition, quantity or conclusion "
                    f"again, nor the record the claim itself describes"))
    if f.get("denies_claim"):
        said = f.get("denied") or f.get("observation", "")
        out.append((("evidence", nid), "observation_denies",
                    f"- your observation for {nid} DENIES its own claim "
                    f"({said!r} — {f['note']}); the observation is an "
                    f"instrument's reading, never a verdict on the claim "
                    f"either way: name a procedure, record or measurement "
                    f"and what it registered, whose bearing on the claim "
                    f"the effect sentence states"))
    if f.get("direction_mismatch"):
        why = f" ({f['points_why']})" if f.get("points_why") else ""
        out.append((("evidence", nid), "observation_direction",
                    f"- your observation for {nid}, read as stated, makes its "
                    f"claim {f.get('points')}{why}, but the report's number makes "
                    f"it {f.get('number_points')}: write a reading whose fact, as "
                    f"any reader would take it, points the way the effect sentence "
                    f"says"))
    if f.get("bears_beyond"):
        other = f.get("beyond_claim", "")
        why = f" ({f['beyond_why']})" if f.get("beyond_why") else ""
        out.append((("evidence", nid), f"observation_beyond:{other}",
                    f"- your observation for {nid} would still bear on claim "
                    f"{other} ({d.glossary.get(other, '')!r}) even with {nid} "
                    f"settled, true or false{why}; a report speaks to the rest "
                    f"of the case only through its own claim: read on {nid} "
                    f"through a record that, once {nid} is settled either way, "
                    f"says nothing more about {other} or about the question in "
                    f"dispute"))
    if f.get("presupposes_other"):
        other = f.get("other_claim", "")
        out.append((("evidence", nid), f"observation_presupposes:{other}",
                    f"- your observation for {nid} presupposes or contradicts "
                    f"claim {other} ({d.glossary.get(other, '')!r} — "
                    f"{f['note']}); it must read on this claim through its "
                    f"own record and stay true whether that claim is true or "
                    f"false — take nothing it introduces for granted and say "
                    f"nothing it rules out"))
    if f.get("shared_source"):
        out += shared_source_items(d, nid, f.get("source_of", ""), f["note"])
    return out


def shared_source_items(d, a, b, note):
    """One source behind the reports of two claims: regenerate the report
    of the less-bound claim (`d.repair_pick`), naming the other report."""
    if not b:
        return []
    pick = d.repair_pick([a, b])
    other = b if pick == a else a
    if pick not in d.claims:
        return []
    src = (d.evidence_texts.get(other) or {}).get("source", "")
    return [(("evidence", pick), f"shared_source:{other}",
             f"- your observation for {pick} draws on the same source as the "
             f"report on {other}"
             + (f" ({src!r})" if src else "")
             + f" — {note}; one source never reports on two claims: use a "
               f"different record, witness or office of this claim's own, "
               f"under its own name")]


def route_observation_overlap(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("evidence", nid), "observation_overlap",
             f"- your observation for {nid} repeats its own claim's wording "
             f"({', '.join(repr(w) for w in f['shared'])}) and names no "
             f"instrument of its own — it reads as the claim again behind an "
             f"instrument wrapper; name a separate procedure, record or "
             f"measurement and what IT registered, identifying the claim's "
             f"subject without re-asserting its content")]


def route_dangling_observation(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("evidence", nid), f"dangling_observation:{f['phrase']}",
             f"- your observation for {nid} contains {f['phrase']!r} — a "
             f"reference neither it nor its claim resolves (a report is read "
             f"beside its own claim only); name the period, record or thing "
             f"itself inside the observation instead of pointing at it")]


def route_gate_text(d, f):
    key = (f["gate"], f["source"], f["target"])
    if key not in d.gate_keys or f["gate"] not in d.claims:
        return []
    g = d.gate_keys[key]
    return [(("gate_text", key), f.get("kind", "gate_text"),
             f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
             f"{f['note']}; while the gate holds the cause "
             f"{C.factor_phrase(g['up'], g['down'], 'the outcome')}")]


# A constituent item is ("constituent", whole id): the repair regenerates
# every part text of that whole in one call. The violation kind carries the
# part, so a repair that clears one part's leak but opens another's counts
# as a traded violation in the ratchet.
_ATOMIC = ("parts are revealed one at a time, so write it about this part "
           "and the whole only — never mention, count or allude to any "
           "other part")


def route_constituent_screen(d, f):
    t = f["whole"]
    if t not in d.claims:
        return []
    if f.get("kind") == "constituent_identity":
        return [(("constituent", t), f"constituent_identity:{f['part']}",
                 f"- your text for part {f['part']} of the whole {t} "
                 f"({f['text']!r}) uses {f['phrase']!r}: it says the part IS "
                 f"the whole, or is a clue to it; say what the part is a "
                 f"CONDITION for (\"could not have happened unless …\", \"on "
                 f"its own guarantees …\")")]
    return [(("constituent", t), f"constituent_leak:{f['part']}",
             f"- your text for part {f['part']} of the whole {t} "
             f"({f['text']!r}) uses {f['phrase']!r}, which points at the "
             f"whole's other parts; {_ATOMIC}")]


def route_link_consistency(d, f):
    """Two link accounts of one outcome that assume opposite things about
    one unstated fact: rewrite both, each told the other's assumption. The
    kind names the partner, so trading one conflict for another is a trade."""
    t, out = f["target"], []
    for c in f.get("conflicts") or []:
        a, b = c["pair"]
        for s, o in ((a, b), (b, a)):
            item = conflict_item(d, t, c, s, o)
            if item is not None:
                out.append(item)
    return out


def conflict_item(d, t, c, s, o):
    key = (s, t)
    if key not in d.emap or d.narr.get(key) not in d.claims:
        return None
    return (("reason", key), f"conflict:{o}",
            f"- edge {s} -> {t}: your clauses and those of {o} -> "
            f"{t} assume opposite things about {c['fact']!r}; no "
            f"claim states it, so describe how {s} acts on {t} "
            f"without assuming it either way; "
            f"{d.must_read(d.emap[key])}")


# ── fixes: a finding's alternative edits and the texts its judgment read ────
# (`edit_plan` chooses among them; the routes above stay the single-choice
# view the whole-graph review and the tests read)

#: the finding kinds a PASSAGE EDIT repairs — each names a shared thing or
#: quotes the words that carry it, so only those words change; every other
#: claim finding gets a whole-claim rewrite (with KEEP). "pair" is the kind
#: every pair finding takes in the edit plan, whichever check raised it
PASSAGE_FAMILIES = ("pair", "isolation", "cluster", "coparent",
                    "prop_variety", "overlap")


def is_passage(kind):
    return kind.split(":", 1)[0] in PASSAGE_FAMILIES


#: the claim ids a failure names, under any of the field names checks use
_ID_FIELDS = ("node", "nodes", "source", "target", "whole", "edge",
              "offending", "held", "same_as")


def _failure_claims(d, f, fields=_ID_FIELDS):
    out = set()
    for k in fields:
        v = f.get(k)
        for x in (v if isinstance(v, (list, tuple, set)) else [v]):
            if isinstance(x, str) and x in d.glossary:
                out.add(x)
    return out


def implicated(d, f):
    """The claims a failure BLAMES — every claim it names except the ones
    its judgment merely held fixed (isolation's `held`), plus an isolation
    link's partners and a definition's parts. Only these are ever
    rewritten: a claim no finding blames is never touched."""
    out = _failure_claims(d, f, tuple(k for k in _ID_FIELDS if k != "held"))
    out |= {x["other"] for x in f.get("links") or [] if x.get("other") in d.glossary}
    if f.get("whole") in getattr(d, "parts_of", {}):
        out |= set(d.parts_of[f["whole"]])
    for o in f.get("overlaps") or []:
        out |= set(o.get("parts") or ())
    return out


def _props(ids):
    return frozenset(("prop", n) for n in ids)


def _fid(name, items):
    return name + ":" + ";".join(sorted(f"{pkey(k)}={kind}"
                                        for k, kind, _l in items))


def _pair_fid(a, b):
    return f"pair:{'|'.join(sorted((a, b)))}"


def _paired(item, partner):
    """A pair finding's repair item under the plan's one kind per partner
    ("pair:<partner>"), whichever check raised it."""
    key, _kind, line = item
    return (key, f"pair:{partner}", line)


def _pair_options(d, nodes, item):
    """The two single-claim alternatives of a pair finding, the route's
    choice (`repair_pick`) first; `item(nid, other)`."""
    first = d.repair_pick(list(nodes))
    second = next(x for x in nodes if x != first)
    return [[_paired(item(n, o), o)] for n, o in ((first, second), (second, first))
            if n in d.claims]


def _fixes_cluster(d, f):
    a, b = f["nodes"][:2]
    return [edit_plan.Fix(_pair_fid(a, b),
                          _pair_options(d, (a, b),
                                        lambda n, o: cluster_item(d, f, n, o)),
                          _props((a, b)), source="cluster",
                          note=f"coupled through {f.get('carrier', 'a shared factor')!r}")]


def _fixes_prop_variety(d, f):
    a, b = f["nodes"][:2]
    return [edit_plan.Fix(_pair_fid(a, b),
                          _pair_options(d, (a, b),
                                        lambda n, o: prop_variety_item(d, f, n, o)),
                          _props((a, b)), source="prop-variety",
                          note=f"the two share {f.get('phrase', '')!r}")]


def _fixes_coparent(d, f):
    t, off = f.get("target"), list(f.get("offending") or ())
    ctx = _props({t, *off, *d.mpt.get(t, ())} - {None})
    if len(off) == 2:
        return [edit_plan.Fix(_pair_fid(*off),
                              _pair_options(d, off,
                                            lambda n, _o: coparent_item(d, f, n)),
                              ctx, source="co-parent", note=f.get("note", ""))]
    items = route_coparent(d, f)
    return ([edit_plan.Fix(_fid("coparent", items), [items], ctx,
                           source="co-parent")] if items else [])


def _fixes_definition(d, f):
    t = f["whole"]
    ctx = _props({t, *d.parts_of.get(t, ())})
    if f.get("kind") == "part_overlap":
        return [edit_plan.Fix(
            _pair_fid(*o["parts"][:2]),
            _pair_options(d, o["parts"][:2],
                          lambda n, k, o=o: overlap_item(d, f, o, n, k)), ctx,
            source="definition", note=f"they share {o.get('carrier')!r}")
            for o in f.get("overlaps") or []]
    # a misfit: the whole and its parts are ONE group edit
    items = route_misfit(d, f)
    return ([edit_plan.Fix(f"definition:{t}", [items], ctx,
                           source="definition")] if items else [])


def _fixes_isolation(d, f):
    """One fix per linked pair, keyed by the PAIR — the pair judged from
    both of its claims' calls, or by another check, is one finding.
    Alternatives: the carrier's claim, then the other (never the hypothesis
    or a held claim); votes: how many judgments put the carrier in each."""
    a, out = f["node"], []
    held = set(f.get("held") or ())
    for x in f.get("links") or []:
        o = x["other"]
        nn = isolation_carrier(d, f, x)
        cands = [n for n in ([nn] if nn else []) + [a, o]
                 if n not in held and n != getattr(d, "hyp_id", None)
                 and n in d.claims]
        opts = [[_paired(isolation_item(d, f, x, n), o if n == a else a)]
                for n in dict.fromkeys(cands)]
        if not opts:
            continue
        raw = x.get("votes") or ({nn: 1} if nn else {})
        votes = {frozenset({("prop", n)}): v for n, v in raw.items()}
        out.append(edit_plan.Fix(_pair_fid(a, o), opts, _props({a, o, *held}),
                                 votes, source="isolation",
                                 note=f"carried by {x.get('carrier', '')!r}"))
    return out


def _fixes_link_consistency(d, f):
    """One fix per conflict: rewrite ONE of the two link accounts (the
    weaker link first), never both."""
    t, out = f["target"], []
    for c in f.get("conflicts") or []:
        a, b = c["pair"]
        opts = [[it] for it in (conflict_item(d, t, c, a, b),
                                conflict_item(d, t, c, b, a)) if it]
        if opts:
            out.append(edit_plan.Fix(
                f"link_consistency:{t}:{'|'.join(sorted((a, b)))}", opts,
                frozenset({("reason", (a, t)), ("reason", (b, t))})
                | _props({a, b, t}), source="link-consistency"))
    return out


_FIX_BUILDERS = {"cluster": _fixes_cluster, "prop_variety": _fixes_prop_variety,
                 "coparent": _fixes_coparent, "definition": _fixes_definition,
                 "isolation": _fixes_isolation,
                 "link_consistency": _fixes_link_consistency}


def fixes_of(d, name, route, f):
    """A failure's Fixes: the check's own builder, else its route's items as
    one edit judged against the claims the failure names."""
    if name in _FIX_BUILDERS:
        return _FIX_BUILDERS[name](d, f)
    items = route(d, f)
    if not items:
        return []
    return [edit_plan.Fix(_fid(name, items), [items],
                          _props(_failure_claims(d, f))
                          | frozenset(k for k, _kind, _l in items), source=name)]


#: the claims each claim-gate item's judgment reads (its blast radius: a
#: rewrite of any of them makes that verdict stale). Isolation's judge
#: reads every claim, the same for every claim, so its ancestors stand in
#: here: a constant adds nothing to the cost order
_ITEM_CLAIMS = {
    "coparent": lambda d, k: {k, *d.mpt.get(k, ())},
    "cluster": lambda d, k: set(d.cl_reads.get(k, ())),
    "restatement": lambda d, k: set(k),
    "gate_family": lambda d, k: {*k, *d.ufam.get(k, ())},
    "definition": lambda d, k: set(d.def_reads.get(k, ())),
    "cause_order": lambda d, k: {k, *d.cause_ids.get(k, ())},
    "isolation": lambda d, k: {k, *d.iso_anc.get(k, ())},
}


# ── fingerprints: everything a judge reads (user, 2026-11-05) ───────────────
# A check's fingerprint holds every text its judge's prompt contains, so a
# verdict goes stale when ANY of them changes, not only the item's own text
# (tests/test_fingerprints.py holds every check to this). Texts fixed for a
# run (the topic's plan notes and overlap notes) are left out.


def _reports(d):
    """Every report on file as the observation judge reads it: its claim,
    its source and its observation."""
    return tuple(sorted((k, (v or {}).get("source", ""), (v or {}).get("observation", ""))
                        for k, v in d.evidence_texts.items()))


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
    """{whole: every claim its judgment reads}: the whole, its parts and
    the claims upstream that two parts share (`qc.part_geometry`)."""
    out = {}
    for g in graph.get("conjunctions") or []:
        if not g.get("operator"):
            continue
        ups, _linked = qc_checks.part_geometry(graph, {s: "" for s in g["sources"]})
        out[g["target"]] = sorted({g["target"], *g["sources"],
                                   *(u for us in ups.values() for u in us)})
    return out


def route_constituent(d, f):
    t = f["whole"]
    if t not in d.claims:
        return []
    return [(("constituent", t), f"structure_leak:{p['part']}",
             f"- your text for part {p['part']} of the whole {t} "
             f"({p['text']!r}) reveals something about the whole's other "
             f"parts" + (f" ({p['words']!r})" if p.get("words") else "")
             + (f": {p['note']}" if p.get("note") else "") + f"; {_ATOMIC}")
            for p in f.get("parts") or []]


# ── the gate table ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Gate:
    """One judged QC family.

    `run(d, client, gl, only, prime)` -> (keys judged, failures);
    `universe(d, gl)` -> the item keys the gate covers on glossary `gl`
    (a phase's first-pass scope, and the final coverage report);
    `fkey(f)` -> a failure's item key; `fp(d, key, gl)` -> the fingerprint
    of every text the judgment of `key` depends on (an item is covered
    iff its CURRENT fingerprint carries a successful judgment — a phase's
    next pass re-judges exactly the uncovered items);
    `route(d, f)` -> repair items. `enabled(d)` gates the family. Every
    family splits unconfirmed flags out of its failures (advisory)."""
    name: str
    title: str
    run: object
    universe: object
    fkey: object
    fp: object
    route: object
    enabled: object = field(default=lambda d: True)

    @property
    def report_key(self):
        return f"{self.name}_gate"


def _pair(f):
    return (f.get("source"), f.get("target"))


NODE_GATES = (
    _Gate("coparent", "co-parent gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_coparent_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ss in d.mpt.items() if t in gl
                                  and all(s in gl for s in ss)},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              gl.get(s) for s in sorted(d.mpt.get(k, [])))),
          route=route_coparent),
    # strand-pair screens, anchor-free — the general latent-coupling case;
    # screen-flagged node pairs confirmed by check_coupling
    _Gate("cluster", "cluster gate",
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
          route=route_cluster,
          enabled=lambda d: bool(d.cl_ids)),
    # propositions only: restatement, causal direction, near-entailment
    _Gate("restatement", "restatement gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_restatement_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime,
              hints=d.conflict_hints),
          universe=lambda d, gl: {
              (e["source"], e["target"]) for e in d.graph["edges"]
              if e["source"] in gl and e["target"] in gl}
          | {k for k in d.conj_pairs if k[0] in gl and k[1] in gl},
          fkey=_pair,
          # a register conflict hint is part of what the judgment saw
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1]),
                               d.conflict_hints.get(frozenset(k))),
          route=route_restatement),
    # the collider family the co-parent gate cannot see and the anchor
    # nets deliberately exempt (see qc.gate_families)
    _Gate("gate_family", "gate-family gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_family_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k, us in d.ufam.items()
                                  if k[0] in gl and k[1] in gl
                                  and all(u in gl for u in us)},
          fkey=lambda f: tuple(f.get("edge") or ("?", "?")),
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1]), tuple(
              gl.get(u) for u in d.ufam.get(k, []))),
          route=route_gate_family,
          enabled=lambda d: bool(d.ufam)),
    # a definition's CLAIMS: each part fits the whole's rule, and no two
    # parts are one fact beyond what they share upstream — judged with the
    # other claim checks, before any part text exists
    _Gate("definition", "definition gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_definition_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ps in d.parts_of.items()
                                  if t in gl and any(s in gl for s in ps)},
          fkey=lambda f: f.get("whole"),
          # the whole, its parts and the claims upstream two parts share
          fp=lambda d, k, gl: tuple((n, gl.get(n)) for n in d.def_reads.get(k, ())),
          route=route_definition,
          enabled=lambda d: bool(d.parts_of)),
    # the order of an outcome's causes, read from the claims, against the
    # order of their links' strengths — ADVISORY ONLY, never repaired: the
    # whole-case review reads it
    _Gate("cause_order", "cause-order gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_cause_order_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ps in d.cause_pairs.items()
                                  if t in gl and all(x in gl for a, b, _s in ps
                                                     for x in (a, b))},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (c, gl.get(c)) for c in d.cause_ids.get(k, ()))),
          route=lambda d, f: [],
          enabled=lambda d: bool(d.cause_pairs)),
    # each claim against every claim that is neither its cause nor
    # downstream of it, its causes known either way: by the local Markov
    # property they must not inform each other (qc.isolation_contexts). The
    # fingerprint is every claim (`iso_fp`)
    _Gate("isolation", "isolation gate",
          run=run_isolation,
          universe=lambda d, gl: {a for a, (held, _u, _t) in d.iso_ctx.items()
                                  if a in gl and all(p in gl for p in held)},
          fkey=lambda f: f.get("node"),
          fp=iso_fp,
          route=route_isolation,
          enabled=lambda d: bool(d.iso_ctx)),
    # (a claim's drift from its stage-1 slot entry is measured on completed
    # runs by tools/plan_fidelity.py — 2026-11-05: in the run, most
    # departures it flagged were ones a plan note or a finding on the
    # material called for)
    # a gate against the outcome of the link it gates, on the written
    # claims: measure-only (user, 2026-11-05) — stage 1's plan check judges
    # the entries; this measures what still gets past it, and wording that
    # drifted from a sound plan
    _Gate("gate_alone", "gate-alone check",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_alone_check(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k in d.gate_keys if all(n in gl for n in k)},
          fkey=lambda f: tuple(f.get("key") or ()),
          fp=lambda d, k, gl: tuple(gl.get(n) for n in k),
          route=lambda d, f: [],
          enabled=lambda d: bool(d.gate_keys)),
)

TEXT_GATES = (
    # props + relation text; no template, no numbers
    _Gate("edge", "edge gate",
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
    _Gate("mechanism", "mechanism gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_mechanism_check(
              cl, gl, d.relations, d.workers, only=only, prime=prime,
              setting=getattr(d.topic, "world", None)),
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
    _Gate("link_consistency", "link-consistency gate",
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
    _Gate("credence", "credence gate",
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
    _Gate("evidence", "evidence gate",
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
    _Gate("observation", "observation gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_observation_check(
              cl, d.graph, gl, d.evidence_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: {nid for nid in d.evidence_texts
                                  if nid in gl},
          fkey=lambda f: f.get("node"),
          # the whole case: every claim and every report's source and
          # observation, its own included — a rewritten report can change
          # the verdict on another (a shared source, a presupposition)
          fp=lambda d, k, gl: (case_fp(gl), _reports(d)),
          route=route_observation,
          enabled=lambda d: bool(d.evidence_texts)),
    # the gated factor pair
    _Gate("gate_text", "gate-text gate",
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
    _Gate("constituent", "constituent gate",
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

GATES = NODE_GATES + TEXT_GATES
GATE_BY_KEY = {g.report_key: g for g in GATES}


def _hk(k):
    """An item key, hashable (a key read back from JSON is a list)."""
    return tuple(_hk(x) for x in k) if isinstance(k, (list, tuple)) else k


#: the fields each check's failure records carry its item key in (its
#: `fkey` reads them back): one field holding the whole key, or one field
#: per part of a tuple key
_KEY_FIELDS = {"coparent": "target", "cluster": "strands",
               "restatement": ("source", "target"), "gate_family": "edge",
               "definition": "whole", "cause_order": "target", "isolation": "node",
               "gate_alone": "key", "edge": ("source", "target"),
               "mechanism": ("source", "target"), "link_consistency": "target",
               "credence": "node", "evidence": "node", "observation": "node",
               "gate_text": ("gate", "source", "target"), "constituent": "whole"}


def gate_error(gate, k, note):
    """A judge failure on item `k` of `gate`, shaped like the check's own
    gate errors (its `fkey` gives `k` back)."""
    f = _KEY_FIELDS[gate.name]
    k = _hk(k)
    fields = (dict(zip(f, k)) if isinstance(f, tuple)
              else {f: list(k) if isinstance(k, tuple) else k})
    return {"check": gate.report_key, **fields, "kind": "gate_error", "note": note}


def item_name(k):
    """An item key as the report names it: "a->b" for a pair (a gate
    text's (gate, source, target): "gate->source->target")."""
    k = _hk(k)
    return "->".join(map(str, k)) if isinstance(k, tuple) else str(k)

#: gates judged and REPORTED but never repaired (nl_wrapper.catalogue):
#: measured only — every confirmed finding is an advisory flag marked
#: "measure_only" (user, 2026-10-27: the isolation check moved to the
#: stage-1 plan entries — the claim-level gate measures what the plan check
#: misses, without the churn its repairs caused) — or advisory by design
MEASURE_ONLY_GATES = catalogue.MEASURE_ONLY_GATES
ADVISORY_ONLY_GATES = catalogue.ADVISORY_ONLY_GATES


def _measure_only(f):
    """A confirmed finding of a gate that never repairs, as it is reported:
    an advisory flag marked "measure_only" — except the links of two claims
    that CANNOT BOTH HOLD (`excludes`, decided by the judgments' majority),
    which stay a finding of kind "exclusion": a case that allows both is
    incoherent (s437 review, C2: a proxy poll with no station on the day
    beside boxes carted from the polling-day hall)."""
    if f.get("kind") == "gate_error" or f.get("advisory"):
        return [f]
    ex = [x for x in f.get("links") or () if x.get("excludes")]
    rest = [x for x in f.get("links") or () if not x.get("excludes")]
    out = []
    if ex:
        out.append({**f, "links": ex, "kind": "exclusion",
                    "note": "; ".join(f"{f['node']} and {x['other']} cannot both hold "
                                      f"({x.get('inference', '')}): {x.get('carrier', '')!r} "
                                      f"in {x.get('carrier_in', f['node'])}" for x in ex)})
    if rest or not ex:
        out.append({**f, **({"links": rest} if ex else {}),
                    "advisory": True, "measure_only": True})
    return out


def end_of_phase(name):
    """Whether gate `name` never repairs anything — a measure-only gate or
    an advisory-only one — and so judges ONCE, at the end of its phase, on
    the final texts: judged every pass, the Pier 9 full run (opus-29-oct)
    spent 94 isolation and 40 drift-measure calls re-judging claims whose
    verdicts were then replaced, when only the last one is reported."""
    return name in MEASURE_ONLY_GATES or name in ADVISORY_ONLY_GATES


# ── the deterministic validators ────────────────────────────────────────────

@dataclass(frozen=True)
class _Det:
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
    _Det("duplicate", "duplicate-claim screen",
         check=lambda d, gl: duplicate_claims(gl, d.claim_order, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_duplicate),
    # negation/restatement across causal edges (the hypothesis is fixed
    # input, exempt)
    _Det("negation", "negation check",
         check=lambda d, gl: qc_checks.negation_pairs(d.graph, gl),
         count=lambda d, gl: len(d.graph["edges"]),
         route=route_negation),
    # dangling references (claims must stand alone)
    _Det("dangling", "dangling-ref check",
         check=lambda d, gl: qc_checks.dangling_refs(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_dangling),
    # verdict-shaped causal denials
    _Det("verdict", "verdict check",
         check=lambda d, gl: qc_checks.verdict_shaped(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_verdict),
    # an inference built into a claim ("…, which marks …", "a sign that")
    _Det("claim_inference", "claim-inference screen",
         check=lambda d, gl: qc_checks.claim_inference(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=route_claim_inference),
    # cross-strand proposition variety
    _Det("prop_variety", "prop-variety net",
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
BLURB_VARIETY = _Det(
    "blurb_variety", "blurb variety net",
    check=lambda d, gl: [f for f in d.variety_all() if f["level"] == "failure"],
    warnings=lambda d, gl: [f for f in d.variety_all()
                            if f["level"] == "warning"],
    count=lambda d, gl: len(d.blurbs) + len(d.evidence_texts),
    route=route_blurb_variety)

# a starting-credence text that says nothing beyond its band (the
# writer's fallback, or a blurb shrunk to the band alone)
BLURB_ECHO = _Det(
    "blurb_echo", "starting-credence echo screen",
    check=lambda d, gl: qc_checks.blurb_echoes(
        {nid: reasons.strip_blurb_frame(b, gl[nid])
         for nid, b in d.blurbs.items() if b and nid in gl}),
    count=lambda d, gl: len(d.blurbs),
    route=route_blurb_echo)

# a blurb whose frame quotes a proposition that has since been rewritten
STALE_FRAMES = _Det(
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
INFERENCE_SCREEN = _Det(
    "inference_language", "inference-language screen",
    check=lambda d, gl: qc_checks.inference_language(d.relations),
    count=lambda d, gl: len(d.relations),
    route=route_inference_language)

# a generated text that uses a RESERVED band word of another band
# (calibration.RESERVED_FACTOR_WORDS / RESERVED_CREDENCE_WORDS): relation
# and gate clauses against their own factor's band, evidence effect
# sentences against the report's, blurbs against the claim's credence band;
# runs after generation, in every pass of the text phase
BAND_SCREEN = _Det(
    "band_words", "band-word screen",
    check=lambda d, gl: qc_checks.band_word_screen(
        d.graph, gl, d.relations, d.gate_texts, d.evidence_texts, d.blurbs),
    count=lambda d, gl: (len(d.relations) + len(d.gate_texts)
                         + len(d.evidence_texts) + len(d.blurbs)),
    route=route_band_words)

def _necessity(d, level):
    found = qc_checks.necessity_screen(d.graph, d.relations, d.gate_texts,
                                       d.evidence_texts)
    blocking = qc_checks.text_screens.NECESSITY_BLOCKING
    return found if (level == "failure") == blocking else []


# near-certainty wording ("requires", "only", "no ground exists") in a
# faint-to-moderate clause; blocking (qc.text_screens.NECESSITY_BLOCKING; off = warnings)
NECESSITY_SCREEN = _Det(
    "necessity_words", "necessity-word screen",
    check=lambda d, gl: _necessity(d, "failure"),
    warnings=lambda d, gl: _necessity(d, "warning"),
    count=lambda d, gl: (len(d.relations) + len(d.gate_texts)
                         + len(d.evidence_texts)),
    route=route_necessity_words)


def route_entity_sources(d, f):
    """One source behind the reports of several claims: every report but
    the most-bound one is regenerated, each told which report keeps the
    source."""
    nodes = [n for n in f["nodes"] if n in d.evidence_texts]
    if len(nodes) < 2:
        return []
    keep = max(nodes, key=lambda n: (d.repair_cost(n), d._rank(n), n))
    out = []
    for n in nodes:
        if n == keep or n not in d.claims:
            continue
        out += [(("evidence", n), f"shared_source:{keep}",
                 f"- your observation for {n} draws on {f['entity']!r}, the "
                 f"same source as the report on {keep}; one source never "
                 f"reports on two claims: use a different record, witness "
                 f"or office of this claim's own, under its own name")]
    return out


# the entity register's rules (one judged extraction, then zero calls): one
# source behind two reports FAILS; names / places / strands WARN
ENTITY_SOURCES = _Det(
    "entity_sources", "entity-source check",
    check=lambda d, gl: qc_checks.entity_shared_sources(d.entity_register),
    count=lambda d, gl: len(d.evidence_texts),
    route=route_entity_sources)
ENTITY_NAMES = _Det(
    "entity_names", "entity-name check",
    check=lambda d, gl: [],
    warnings=lambda d, gl: qc_checks.entity_name_warnings(d.entity_register, d.n2s,
                                                          lowers=d.report_lowers),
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
PROSE_WARNINGS = _Det(
    "prose_warnings", "prose warnings",
    check=lambda d, gl: [],
    warnings=_prose_warnings,
    count=lambda d, gl: (len(d.relations) + len(d.blurbs)
                         + len(d.evidence_texts) + len(d.gate_texts)),
    route=lambda d, f: [])


def _obs_overlap(d, gl, level):
    obs = {nid: v["observation"] for nid, v in d.evidence_texts.items()}
    return [f for f in qc_checks.observation_overlap(
        obs, gl, exempt_texts=d.pv_exempt) if f["level"] == level]


# an observation that repeats its own claim's distinctive wording and names
# no instrument of its own (qc.observation_overlap) — the zero-call screen
# beside the observation gate's restatement question
OBSERVATION_OVERLAP = _Det(
    "observation_overlap", "observation-overlap screen",
    check=lambda d, gl: _obs_overlap(d, gl, "failure"),
    warnings=lambda d, gl: _obs_overlap(d, gl, "warning"),
    count=lambda d, gl: len(d.evidence_texts),
    route=route_observation_overlap)

# an observation whose demonstrative ("for that quarter", "those
# entries") neither it nor its own claim anchors (qc.dangling_observations)
# — the claims' dangling-reference screen, for reports; zero calls
DANGLING_OBSERVATION = _Det(
    "dangling_observation", "dangling-observation screen",
    check=lambda d, gl: qc_checks.dangling_observations(
        {nid: v.get("observation") for nid, v in d.evidence_texts.items()}, gl),
    count=lambda d, gl: len(d.evidence_texts),
    route=route_dangling_observation)

# constituent text that points at the whole's other parts ("also",
# "another", "the other", "both", "one of the", …) — atomicity, zero calls
CONSTITUENT_SCREEN = _Det(
    "constituent_screen", "constituent screen",
    check=lambda d, gl: qc_checks.constituent_leaks(d.constituent_texts, gl),
    count=lambda d, gl: len(d.constituent_texts),
    route=route_constituent_screen)

#: the text phase's zero-call checks, in the order their findings are
#: listed (and merged into repairs); the entity checks read the register
TEXT_DETS = (STALE_FRAMES, INFERENCE_SCREEN, BAND_SCREEN, NECESSITY_SCREEN,
             BLURB_ECHO, BLURB_VARIETY, OBSERVATION_OVERLAP, DANGLING_OBSERVATION,
             CONSTITUENT_SCREEN,
             ENTITY_SOURCES, ENTITY_NAMES, PROSE_WARNINGS)
_REGISTER_DETS = {"entity_sources", "entity_names"}
#: gates whose judgment reads the register (its cross-strand hints): in a
#: pass they start once the register read is done, the rest alongside it
_REGISTER_GATES = {"cluster", "restatement"}
DETS = (*STEP1_DETS, *TEXT_DETS)

# the persisted qc_report layout (see structure_qc_report)
QC_DET = catalogue.SCREEN_CHECKS
QC_GATES = tuple(g.report_key for g in GATES)
QC_META = ("semantics", "usage", "qc_rounds", "generation_errors",
           "resumed")

_USAGE_KEYS = ("calls", "in", "out", "cache_write", "cache_read")
_ITEM_GROUPS = ("prop", "reason", "blurb", "evidence", "gate_text",
                "constituent")


# ── the decoration run ──────────────────────────────────────────────────────

class Decoration:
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
        return {**{k: u.get(k, 0) for k in _USAGE_KEYS}, "cost": u["cost"]}

    @staticmethod
    def delta(a, b):
        return {**{k: b[k] - a[k] for k in _USAGE_KEYS},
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

    # ── which member of a flagged pair / set gets rewritten ─────────────
    # The one whose rewrite disturbs the LEAST already-written decoration:
    # the member with the fewest OTHER nodes bound to its current text. A
    # proposition rewrite invalidates every text that quoted or was written
    # against it — the claims joined to it by a link, the relation on each
    # of its edges, the gate texts and constituent texts that name it —
    # and those are what `_apply` rebuilds. Ties go to the LATER member in
    # the claim order (the earlier text keeps its wording). The hypothesis
    # is fixed input and never a candidate.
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

    def _rank(self, n):
        return self.cidx.get(n, -1)

    def repair_pick(self, nodes):
        """The member of a flagged pair/set to rewrite (see above)."""
        return min(nodes, key=lambda n: (self.repair_cost(n), -self._rank(n), n))

    def repair_rest(self, nodes):
        """For a flagged SET: every rewritable member except the one most
        bound into the case (it keeps its text); the hypothesis is never
        rewritten."""
        nodes = list(dict.fromkeys(nodes))
        if not nodes:
            return []
        keep = max(nodes, key=lambda n: (self.repair_cost(n), self._rank(n), n))
        return [n for n in nodes if n != keep and n in self.claims]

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

    # ── the edit plan's cost order (see edit_plan) ──────────────────────
    def blast_radius(self, gates, gl):
        """{claim: how many claim-gate verdicts read its text} — the
        judgments a rewrite of it would make stale."""
        count = defaultdict(int)
        for g in gates:
            nodes = _ITEM_CLAIMS.get(g.name)
            if nodes is None or not g.enabled(self):
                continue
            for k in g.universe(self, gl):
                for n in nodes(self, k):
                    count[n] += 1
        return dict(count)

    def plan_cost(self, key):
        """One item's cost (lower is changed first): a claim's blast radius,
        then its dependent texts, then the later-written; a link account
        the weaker link first."""
        group, ident = key
        if group == "prop":
            return (getattr(self, "_blast", {}).get(ident, 0),
                    self.repair_cost(ident), -self._rank(ident))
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

    # ── judgment bookkeeping ────────────────────────────────────────────
    def uncovered(self, gate, gl, universe=None):
        """The items of `gate` whose CURRENT text carries no successful
        judgment."""
        if universe is None:
            universe = gate.universe(self, gl)
        return {k for k in universe
                if self.judged[gate.name].get(k) != gate.fp(self, k, gl)}

    def mark_judged(self, gate, keys, fails, gl, passed_only=False):
        """Record the text each judged item was judged against. A gate
        error marks nothing. `passed_only` leaves failed items unmarked, so
        they are re-judged next pass (and a crash between a failure and its
        repair cannot resume past it); an advisory flag counts as judged.
        The phase checkpoints after every pass: a resume then re-judges only
        what is not signed off against its current text."""
        errored = {gate.fkey(f) for f in fails if f.get("kind") == "gate_error"}
        skip = set(errored)
        if passed_only:        # an advisory flag counts as judged
            skip |= {gate.fkey(f) for f in fails if not f.get("advisory")}
        for k in keys:
            if k in errored:
                continue
            fp = gate.fp(self, k, gl)
            # judged, pass or fail: the text this verdict is on
            self.seen.setdefault(gate.name, {})[k] = fp
            if k not in skip:
                self.judged[gate.name][k] = fp

    def stale(self, gate, gl, universe=None):
        """The items of `gate` whose LAST judgment, passed or failed, was not
        on their current texts: something its judge reads changed since,
        it was never judged, or its judge call failed."""
        if universe is None:
            universe = gate.universe(self, gl)
        seen = self.seen.get(gate.name) or {}
        return {k for k in universe if seen.get(k) != gate.fp(self, k, gl)}

    def final_pass(self):
        """Stage 2's LAST judgment (user, 2026-11-05): every enabled check
        judges once more exactly its `stale` items, on the final texts,
        with no repairs. Its verdicts replace those items' entries in the
        check's residuals (`remaining`), advisory flags and judge errors
        (`final_gate_errors`); each finding it raises carries
        `final_pass: True` — nothing was left to repair it. Records
        report["final_pass"] (per check: items re-judged, findings,
        advisory flags, judge errors; the calls' usage)."""
        if not self.gates:
            return {}
        gl = self.glossary
        live = [g for g in GATES if g.enabled(self)]
        todo = {g.name: self.stale(g, gl) for g in live}
        gates = [g for g in live if todo[g.name]]
        if not gates:
            self.report["final_pass"] = {"checks": {}}
            self.say("final judgment: every item was last judged on its final text")
            return {}
        self.ctx("final")
        u0 = self.usage()
        slots = SharedSlots(self.client, self.workers)

        def run(g):
            try:
                return g.run(self, slots, gl, todo[g.name], False)
            except Exception as e:  # noqa: BLE001 — the run must go on
                # the whole check failed: every item it was to judge is a
                # judge failure (reported, not left unjudged in silence)
                note = f"the check failed: {_trunc(str(e), 200)}"
                self.gen_errors.append({"stage": f"final judgment: {g.title}",
                                        "error": str(e)[:300]})
                self.lines.append(f"WARNING: {g.title} failed in the final judgment — "
                                  f"{len(todo[g.name])} item(s) not judged: "
                                  f"{_trunc(str(e), 110)}")
                ks = sorted(todo[g.name], key=str)
                return ks, [gate_error(g, k, note) for k in ks]
        with ThreadPool(max_workers=len(gates)) as ex:
            futs = {g.name: ex.submit(run, g) for g in gates}
            results = [(g, futs[g.name].result()) for g in gates]
        checks = {}
        for g, (ks, fails) in results:
            if g.name in MEASURE_ONLY_GATES:
                fails = [x for f in fails for x in _measure_only(f)]
            self.mark_judged(g, ks, fails, gl, passed_only=True)
            fails, errs = split_judge_errors(fails)
            fails, adv = split_advisory(fails)
            fails = [{**f, "final_pass": True} for f in fails]
            adv = [{**f, "final_pass": True} for f in adv]
            again = {_hk(k) for k in ks}

            def keep(lst, again=again, g=g):
                return [f for f in lst or () if _hk(g.fkey(f)) not in again]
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
                 + ", ".join(f"{GATE_BY_KEY[k].title} {v['rejudged']}"
                             + (f" ({v['failures']} finding(s))" if v["failures"] else "")
                             + (f" ({v['gate_errors']} judge error(s))"
                                if v["gate_errors"] else "")
                             for k, v in checks.items())
                 + f" — {usage.get('calls', 0)} call(s)")
        return checks

    # ── the QC phases (the two-phase plan, user, 2026-10-16) ────────────
    # Two phases, each closed before the next starts: CLAIMS (the zero-call
    # claim screens and the claim gates) runs before any generated text
    # exists; the claims are then frozen and the texts generated; then TEXTS
    # (the zero-call text screens, the entity register and the text gates).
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
               if det.name not in _REGISTER_DETS}
        live = [g for g in gates if g.enabled(self)]
        slots = SharedSlots(self.client, self.workers)

        def run(g):
            only = (None if first and not self.judged[g.name]
                    else self.uncovered(g, gl))
            if only is not None and not only:
                return [], []
            try:
                return g.run(self, slots, gl, only, False)
            except Exception as e:  # noqa: BLE001 — the run must go on
                # the whole check failed: every item it was to judge is a
                # judge error (re-judged next pass, reported if it stays)
                ks = sorted(g.universe(self, gl) if only is None else only, key=str)
                self.gen_errors.append({"stage": g.title, "error": str(e)[:300]})
                self.lines.append(f"WARNING: {g.title} failed — {len(ks)} item(s) "
                                  f"not judged: {_trunc(str(e), 110)}")
                note = f"the check failed: {_trunc(str(e), 200)}"
                return ks, [gate_error(g, k, note) for k in ks]

        with ThreadPool(max_workers=len(live) + 1) as ex:
            reg = ex.submit(self.refresh_register, gl) if register else None
            futs = {g.name: ex.submit(run, g) for g in live
                    if reg is None or g.name not in _REGISTER_GATES}
            if reg is not None:
                reg.result()
                for g in live:
                    if g.name in _REGISTER_GATES:
                        futs[g.name] = ex.submit(run, g)
            results = [(g, futs[g.name].result()) for g in live]
        for g, (ks, fails) in results:
            if g.name in MEASURE_ONLY_GATES:
                fails = [x for f in fails for x in _measure_only(f)]
            self.mark_judged(g, ks, fails, gl, passed_only=True)
            fails, errs = split_judge_errors(fails)
            fails, adv = split_advisory(fails)
            out[g.report_key] = {"checked": len(ks), "failures": fails,
                                 "advisory": adv, "gate_errors": errs,
                                 "keys": list(ks)}
        for det in dets:
            if det.name in _REGISTER_DETS:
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
                    fx.options = opts
                    kept.append(fx)
            fixes = kept
        return fixes, sorted(dropped)

    def blamed(self, res, dets, gates):
        """The claim keys this judgment's findings blame (`implicated`) —
        the only claims a repair round may change."""
        out = set()
        for name in [det.name for det in dets] + [g.report_key for g in gates]:
            for f in res.get(name, {}).get("failures", []):
                out |= implicated(self, f)
        return _props(out)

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
        fixes, dropped = self.fixes(phase, res, dets, gates)
        merged = {fx.fid: fx for fx in edit_plan.merge(fixes)}
        self._blast = (self.blast_radius(gates, self.glossary)
                       if phase == "claims" else {})
        eligible = (self.blamed(res, dets, gates) if phase == "claims" else None)
        plan = planner.plan(fixes, only=only, eligible=eligible)
        ratchet.begin_round({k for fx in merged.values()
                             for o in fx.options for k, _, _ in o})
        reverted = []
        for key, kind, line in plan.items:
            if ratchet.observe(key, kind, line, self.text_of(key)):
                reverted.append(key)
                self._set_text(key, ratchet.baseline(key))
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
        fallbacks = []
        before = {"propositions": dict(self.glossary),
                  "reasons": dict(self.relations),
                  "blurbs": dict(self.blurbs),
                  "evidence": {k: v.get("text") for k, v in self.evidence_texts.items()},
                  "gate_texts": {k: v.get("text") for k, v in self.gate_texts.items()},
                  "constituents": dict(self.constituent_texts)}
        rec = (self._apply(routed, modes=modes, fallbacks=fallbacks)
               if phase == "claims" else self._apply_texts(routed))
        planner.record(plan)
        for fid, ts in plan.accepted.items():
            claims = [k[1] for k in ts if k[0] == "prop"]
            if (claims and all(n in modes and n not in fallbacks
                               and before["propositions"].get(n)
                               != self.glossary.get(n) for n in claims)):
                planner.passage_tried.add(fid)
        rec.pop("changed", None)
        after = {"propositions": self.glossary, "reasons": self.relations,
                 "blurbs": self.blurbs,
                 "evidence": {k: v.get("text") for k, v in self.evidence_texts.items()},
                 "gate_texts": {k: v.get("text") for k, v in self.gate_texts.items()},
                 "constituents": self.constituent_texts}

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
        out = {"repaired": rec, "items": len(routed),
               "reverted": sorted(pkey(k) for k in reverted),
               "changes": {fam: c for fam, c in changes.items() if c},
               "plan": {"findings": len(merged),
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
                                        if len(fx.sources) > 1}}}
        if dropped:
            out["claim_items_dropped"] = dropped
        return out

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
        gates = gates if self.gates else ()
        end_gates = [g for g in gates if end_of_phase(g.name)]
        gates = [g for g in gates if not end_of_phase(g.name)]
        ratchet, rounds, first, last = Ratchet(), [], None, None
        saved = self.phase_rounds.get(phase) if max_rounds > 0 else None
        planner = edit_plan.EditPlanner(self.plan_cost, self.plan_depth)
        # each item's LATEST judgment decides whether it ships an advisory
        # flag: a re-judged item replaces (or clears) its earlier one
        adv_now = {}
        # the EXTRA round: at the cap, findings deferred and never attempted
        # get one more repair round of their own (once per phase)
        cap, extra = max_rounds, None
        k = 0
        if saved:
            # a run resumed from a round's checkpoint: the rounds already done
            # count against the cap, and their records stay in the report
            k, rounds = saved["done"], list(saved["records"])
            cap = max(saved.get("cap", max_rounds), max_rounds)
            extra = frozenset() if saved.get("extra_used") else None
            pm = saved.get("planner") or {}
            planner.attempts.update(pm.get("attempts") or {})
            planner.changed |= {(g, tuple(i) if isinstance(i, list) else i)
                                for g, i in pm.get("changed") or ()}
            planner.deferred_seen |= set(pm.get("deferred_seen") or ())
            planner.deferred_last = set(pm.get("deferred_last") or ())
            planner.passage_tried |= set(pm.get("passage_tried") or ())
            ratchet.load(saved.get("ratchet"))
            self.say(f"{phase}: resumed after round {k} of at most {cap}")

        # the gates that never repair (`end_of_phase`), judged on the final
        # texts; a claim judged before and not re-judged keeps its verdict
        end_res, end_usage, excl_done = {}, [], False

        def judge_end():
            u0 = self.usage()
            r = self._judge_pass([], end_gates, self.glossary, True)
            for g in end_gates:
                v = r.get(g.report_key)
                if v is None:
                    continue
                prev = end_res.get(g.report_key)
                if prev is not None:
                    again = {_hk(x) for x in v.get("keys") or ()}
                    for f in ("failures", "advisory", "gate_errors"):
                        v[f] = ([x for x in prev.get(f) or ()
                                 if _hk(g.fkey(x)) not in again]
                                + list(v.get(f) or ()))
                    v["keys"] = list({*map(_hk, prev.get("keys") or ()), *again})
                    v["checked"] = len(v["keys"])
                end_res[g.report_key] = v
                adv_now[g.report_key] = {_hk(g.fkey(f)): f
                                         for f in v.get("advisory") or ()}
            end_usage.append(self.delta(u0, self.usage()))
        while True:
            k += 1
            self.ctx(f"{phase}:{k}")
            u = self.usage()
            res = self._judge_pass(dets, gates, self.glossary, first is None,
                                   register=register)
            first = first or res
            last = res
            for g in gates:
                v = res.get(g.report_key)
                if v is None:
                    continue
                cur = adv_now.setdefault(g.report_key, {})
                for item in v.get("keys") or ():
                    cur.pop(_hk(item), None)
                for f in v.get("advisory") or ():
                    cur[_hk(g.fkey(f))] = f
            found = {n: len(v["failures"]) for n, v in res.items() if v["failures"]}
            adv = sum(len(v.get("advisory") or []) for v in res.values())
            rec = {"pass": k, "findings": found,
                   "advisory": {n: len(v["advisory"]) for n, v in res.items()
                                if v.get("advisory")}}
            errs = sum(len(v.get("gate_errors") or []) for v in res.values())
            # an errored judgment is no verdict: it is re-judged next pass
            todo = (bool(found) or bool(errs)
                    or (phase == "texts" and bool(self.unwritten())))
            summary = ", ".join(f"{n} {c}" for n, c in found.items())
            if todo and k > cap and extra is None and max_rounds > 0 and found:
                waiting = planner.unattempted(self.fixes(phase, res, dets,
                                                         gates)[0])
                if waiting:
                    extra, cap = waiting, cap + 1
                    rec["extra_round"] = sorted(waiting)
            if not todo or k > cap:
                if end_gates and not excl_done:
                    # the end-of-phase judgment; two claims it finds CANNOT
                    # BOTH HOLD (`_measure_only`) get one repair round of
                    # their own, then one more pass re-judges what changed
                    excl_done = True
                    self.ctx(f"{phase}:end")
                    judge_end()
                    ex = {n: v for n, v in end_res.items() if v["failures"]}
                    if ex and max_rounds > 0:
                        n_ex = sum(len(v["failures"]) for v in ex.values())
                        self.say(f"{phase} pass {k}: {sum(found.values())} finding(s)"
                                 + (f" [{summary}]" if summary else "")
                                 + f", {adv} advisory — end of phase: {n_ex} "
                                   f"claim(s) that cannot both hold with another: "
                                   f"repairing them")
                        self.ctx(f"{phase}:repair-{k}")
                        rec.update(self._repair_round(phase, ex, [], end_gates,
                                                      ratchet, planner))
                        rec["exclusion_round"] = True
                        rec["usage"] = self.delta(u, self.usage())
                        rounds.append(rec)
                        self.keep_phase(phase, k, rounds, cap, extra, planner, ratchet)
                        self.checkpoint(point(phase, k))
                        continue
                rec["usage"] = self.delta(u, self.usage())
                rounds.append(rec)
                self.say(f"{phase} pass {k}: {sum(found.values())} finding(s)"
                         + (f" [{summary}]" if summary else "")
                         + f", {adv} advisory"
                         + (" — clean" if not todo else " — left as residuals"))
                break
            self.say(f"{phase} pass {k}: {sum(found.values())} finding(s)"
                     + (f" [{summary}]" if summary else "")
                     + f", {adv} advisory"
                     + (f", {errs} judge error(s)" if errs else "")
                     + (f" — extra round for {len(extra)} deferred finding(s)"
                        if k == cap and extra and cap > max_rounds else
                        " — repairing" if found or self.unwritten()
                        else " — re-judging"))
            if found or (phase == "texts" and self.unwritten()):
                self.ctx(f"{phase}:repair-{k}")
                rec.update(self._repair_round(
                    phase, res, dets, gates, ratchet, planner,
                    only=extra if cap > max_rounds and k == cap else None))
                p = rec.get("plan") or {}
                if p.get("targets"):
                    self.say(f"{phase} plan {k}: {p['findings']} finding(s), "
                             f"{len(p['targets'])} text(s) changed — "
                             f"{len(p.get('passage', []))} passage edit(s), "
                             f"{len(p.get('rewrite_fallback', []))} rewrite(s) "
                             f"after a failed edit, "
                             f"{len(p.get('rewrite_escalated', []))} escalated; "
                             f"{len(p.get('deferred', []))} deferred")
            rec["usage"] = self.delta(u, self.usage())
            rounds.append(rec)
            self.keep_phase(phase, k, rounds, cap, extra, planner, ratchet)
            self.checkpoint(point(phase, k))
        if end_gates:
            self.ctx(f"{phase}:end")
            if any(r.get("exclusion_round") for r in rounds) or not excl_done:
                judge_end()       # after the exclusion round: what it changed
            res_end = end_res
            first, last = {**first, **res_end}, {**last, **res_end}
            rounds[-1].setdefault("advisory", {}).update(
                {n: len(v["advisory"]) for n, v in res_end.items() if v.get("advisory")})
            rounds[-1]["end_of_phase"] = {
                "checks": [g.name for g in end_gates],
                "usage": ({k2: sum(x.get(k2, 0) for x in end_usage) for k2 in end_usage[0]}
                          if end_usage else {})}
            def end_line(v):
                return (f"{len(v.get('advisory') or [])} advisory"
                        + (f", {len(v['failures'])} that cannot both hold"
                           if v.get("failures") else "")
                        + (f" ({len(v['gate_errors'])} judge error(s))"
                           if v.get("gate_errors") else ""))
            self.say(f"{phase} end: judged on the final texts — "
                     + ", ".join(f"{g.title} {end_line(res_end[g.report_key])}"
                                 for g in end_gates if g.report_key in res_end))
        final_fixes = (edit_plan.merge(self.fixes(phase, last, dets, gates)[0])
                       if last else [])
        plans = [r["plan"] for r in rounds if r.get("plan")]
        plan_end = {
            "deferred_unattempted": sorted(planner.unattempted(final_fixes)),
            "extra_round": bool(extra),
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
                entry["advisory"] = list(adv_now.get(n, {}).values())
                entry["advisory_pass1"] = v["advisory"]
            if "warnings" in v:
                # a zero-call check re-reads every pass: its last reading is
                # the shipped text's
                entry["warnings"] = last.get(n, v).get("warnings", [])
                entry["warnings_pass1"] = v["warnings"]
            self.report[n] = entry
        self.report.setdefault("phases", {})[phase] = {
            "repair_rounds": sum(1 for r in rounds if "repaired" in r),
            "rounds": rounds, "residuals": residuals, "plan": plan_end}
        if plans:
            self.say(f"{phase} plan at the end: "
                     f"{len(plan_end['claims_changed'])} claim(s) changed "
                     f"({plan_end['passage_edits']} passage edit(s), "
                     f"{plan_end['rewrite_fallback']} rewrite(s) after a failed "
                     f"edit, {plan_end['rewrite_escalated']} escalated, "
                     f"{plan_end['rewrites']} other rewrite(s)); "
                     f"{len(plan_end['deferred_unattempted'])} deferred "
                     f"finding(s) never attempted")
        self.checkpoint(point(phase, "end"))
        return residuals

    def _apply_texts(self, items):
        """Text-phase repairs — never a claim. Link, gate and constituent
        texts depend only on the frozen claims, so their regenerations run
        IN PARALLEL; starting-credence texts and reports keep their serial
        order (each sees what the others already wrote). Edges with no
        relation text at all are (re)generated in the same wave."""
        fb = {g: defaultdict(list) for g in _ITEM_GROUPS}
        only = {g: defaultdict(set) for g in _ITEM_GROUPS}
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
            errored = {_hk(g.fkey(f)) for f in failed[g.report_key]}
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


def pass1_counts(entry):
    """One check's `pass-1` entry as counts: items checked, failures on the
    first judgment and left at the end of its phase, and its first
    judgment's advisory flags, judge errors and warnings."""
    def n(k):
        v = entry.get(k)
        return len(v) if isinstance(v, (list, dict)) else (v or 0)
    out = {"checked": entry.get("checked", 0), "failed_first": n("failures"),
           "left_at_end": n("remaining")}
    if "gate_errors" in entry:
        out["advisory_first"] = n("advisory_pass1")
        out["gate_errors_first"] = n("gate_errors")
    if "warnings" in entry:
        out["warnings_first"] = n("warnings_pass1")
    return out


def structure_qc_report(report, pass1_records=False):
    """Reshape the flat decoration report into the persisted qc_report
    layout:

      - `final` — shipped-text state only: each zero-call check's live
        failures, each gate's residuals ({"remaining", "gate_errors",
        "advisory"}; a finding stage 2's final judgment raised carries
        `final_pass`), coverage, edges left without relation text, the
        zero-call checks' warnings on the shipped text (`warnings`: {check:
        [warnings]}), the judge calls that still failed (`judge_failures`:
        {check: [{"item", "error"}]}), the final judgment's counts
        (`final_pass`) and the issue count;
      - `pass-1` — every check's FIRST judgment against what its phase
        left: counts (`pass1_counts`: checked, failed_first, left_at_end,
        advisory_first, gate_errors_first, warnings_first) — the writers'
        first-draft quality, check by check. With `pass1_records` the full
        records instead (`failures`, `advisory`, `gate_errors`, `checked`,
        `remaining`) — for writer and prompt experiments (2026-11-02: the
        records were half the report and describe drafts nobody receives);
      - `claims` / `texts` — each phase's passes (findings per check, the
        round's edit plan, what was repaired, reverted and changed), its
        residuals, and its plan at the end (findings deferred and never
        attempted, how the changed claims were changed);
      - run metadata top-level."""
    final = {}
    for k in QC_DET:
        e = report.get(k)
        final[k] = list(e.get("remaining", [])) if isinstance(e, dict) else []
    for g in GATES:
        e = report.get(g.report_key) or {}
        final[g.report_key] = {"remaining": e.get("remaining", []),
                               "gate_errors": e.get("final_gate_errors",
                                                    e.get("gate_errors", []))}
        final[g.report_key]["advisory"] = e.get("advisory", [])
    for k in ("coverage", "unreasoned_edges", "unwritten", "judge_failures", "final_pass"):
        if k in report:
            final[k] = report[k]
    # the zero-call checks' warnings on the SHIPPED text (their last
    # reading; reported, never repaired) — `pass-1` keeps only their count
    final["warnings"] = {k: list(report[k].get("warnings") or [])
                         for k in QC_DET
                         if isinstance(report.get(k), dict) and "warnings" in report[k]}
    final["issues"] = (sum(len(final[k]) for k in QC_DET)
                       + sum(len(final[g]["remaining"]) for g in QC_GATES)
                       + sum(len(v) for v in (final.get("unwritten") or {}).values()))
    out = {"final": final,
           "pass-1": {k: (report[k] if pass1_records else pass1_counts(report[k]))
                      for k in (*QC_DET, *QC_GATES) if isinstance(report.get(k), dict)}}
    for ph, rec in (report.get("phases") or {}).items():
        out[ph] = rec
    for k in QC_META:
        if k in report:
            out[k] = report[k]
    return out
