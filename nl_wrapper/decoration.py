"""Stage 3 of the pipeline — DECORATION: the deterministic validators, the
blind QC gates, the LLM-written relations / blurbs / evidence / gate /
constituent text, the verification sweep and the healing rounds.

Every judged QC family is one `_Gate` row in `GATES` (how to run it, the
items it covers, how a failure is keyed, fingerprinted and routed to a
repair) and every zero-call validator is one `_Det` row in `DETS`. The
`Decoration` object holds the run's state and the handful of operations
the rows share — one main-pass flow (judge, repair, re-judge, report), one
repair router (`_apply`: feedback to its channel, then the dependents of
every rewritten proposition rebuilt), one verification sweep, one healing
round — so adding a gate is adding a row, not a block.

Gate order is chosen so node-text repairs happen BEFORE reasons are
generated (the deterministic checks, the co-parent / gate-family /
coupling / cluster / restatement gates need only the glossary), so no
generated text is orphaned by a later proposition rewrite."""
import math
from collections import defaultdict
from dataclasses import dataclass, field

from . import annotate, causal_graph, chunking, gating, reasons, strands
from . import calibration as C
from . import qc as qc_checks
from .util import pmap as _parallel
from .util import trunc as _trunc

# ── glossary primitives (shared with the annotation stage) ──────────────────

def _norm(s):
    return " ".join(s.lower().split())


def build_glossary(chunks, annotations, topic, hyp_id):
    g = {}
    for c in chunks:
        for p in annotations[c["id"]].propositions:
            g[p.node_id] = p.proposition
    g[hyp_id] = topic.hypothesis
    return g


def dedup_glossary(chunks, annotations, reannotate, workers, max_passes=2,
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


# ── cross-round repair memory ───────────────────────────────────────────────

class Ratchet:
    """Cross-round repair memory for the healing loop.

    Per flagged item — a proposition ("prop", node_id), a reason pair
    ("reason", (source, target)), a blurb ("blurb", node_id), an
    observation ("evidence", node_id), a gate text ("gate_text", key) or a
    whole's constituent texts ("constituent", whole_id; its text is the
    {part: text} snapshot) — it remembers the ORIGINAL failing text and
    accumulates one crafted feedback line per DISTINCT violation kind. Feedback is never replaced
    round to round, only extended: a repair that trades one violation for
    a NEW kind gets the standing text REVERTED to the original, and the
    next repair prompt carries EVERY violation seen so far, so the
    generator must fix them all at once instead of oscillating. An item a
    verification pass stops flagging is considered healed and its ledger
    entry cleared.

    PARKING: an item that keeps failing the SAME violation kind after
    PARK_AFTER routed repairs is parked — no further repairs are attempted,
    it ships as a named residual (`parked_residuals` in the QC report)
    rather than burning rounds on judge-resistant text. A parked item whose
    text later changes INDEPENDENTLY (a collateral rewrite — its own
    repairs have stopped) is unparked with a clean ledger."""

    PARK_AFTER = 2       # same-kind repair attempts before an item parks

    def __init__(self, seed=None):
        # key -> {"baseline": text, "notes": {kind: line}}; `seed` carries
        # the main pass's findings (Decoration.main_flags)
        self._items = {k: {"baseline": v["baseline"], "notes": dict(v["notes"])}
                       for k, v in (seed or {}).items()}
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


def pkey(key):
    """Render a repair item key (group, ident) for reports."""
    g, i = key
    if g == "reason":
        return f"{g}:{i[0]}->{i[1]}"
    if isinstance(i, tuple):                  # a gate-text key (gate, s, t)
        return f"{g}:{i[0]}|{i[1]}->{i[2]}"
    return f"{g}:{i}"


def _split_gate_errors(fails):
    """Judge-call failures (kind='gate_error') are reported, never
    repaired — they say nothing about the text under test."""
    errs = [f for f in fails if f.get("kind") == "gate_error"]
    return [f for f in fails if f.get("kind") != "gate_error"], errs


def _split_advisory(fails):
    """Unconfirmed magnitude flags (advisory=True, see qc.check_factors)
    are reported, never repaired, never issue-counted."""
    adv = [f for f in fails if f.get("advisory")]
    return [f for f in fails if not f.get("advisory")], adv


# ── repair routes: one failure dict -> [(item key, kind, feedback line)] ────
# An item key is (group, ident): ("prop", node id), ("reason", (s, t)),
# ("blurb", node id), ("evidence", node id), ("gate_text", (g, s, t)) or
# ("constituent", whole id).
# The same routes serve the main pass (feedback applied directly) and the
# healing rounds (feedback accumulated by the ratchet).

def _route_negation(d, f):
    nn, o, rel = d.nrole(f["source"], f["target"])
    if nn not in d.owner:
        return []
    return [(("prop", nn), "negation",
             f"- your proposition for {nn} is a near-{f['kind']} of {rel} "
             f"({d.glossary[o]!r}) — "
             + ("a cause must be a separate condition, act, or event; "
                "write a genuinely different cause instead"
                if nn == f["source"] else
                "an effect must be a separate consequence its cause "
                "produces; write a genuinely different effect instead")
             + d.terr(nn))]


def _route_dangling(d, f):
    nid = f["node"]
    if nid not in d.owner:
        return []
    return [(("prop", nid), "dangling",
             f"- your proposition for {nid} contains {f['phrase']!r} — a "
             f"reference a reader cannot resolve from this claim alone "
             f"(claims are revealed in isolation); name the referent inside "
             f"the proposition itself (a named event, place, record, or "
             f"actor) instead of pointing at it")]


def _route_verdict(d, f):
    nid = f["node"]
    if nid not in d.owner:
        return []
    return [(("prop", nid), "verdict",
             f"- your proposition for {nid} rules on a causal question "
             f"({f['phrase']!r}) — a verdict, not a cause; state the "
             f"condition, act, or event itself and leave what it does to the "
             f"outcome to the edge's relation")]


def _route_claim_inference(d, f):
    nid = f["node"]
    if nid not in d.owner:
        return []
    return [(("prop", nid), "claim_inference",
             f"- your proposition for {nid} builds in an inference "
             f"({f['phrase']!r}): it says what its fact is a sign of, marks "
             f"or points to; state the fact alone, plainly, and leave what it "
             f"bears on to the relations")]


#: the cross-strand repair line for a shared invented thing (a district,
#: office, register, person): replace it, do not rename it
SHARED_INVENTION = ("if the shared thing is an invented place, institution, "
                    "register, instrument or person, replace it with one of "
                    "this strand's own — a new one, not a synonym or a sister "
                    "office of the same body")


def _route_prop_variety(d, f):
    nid = d.repair_pick(f["nodes"])
    other = next(n for n in f["nodes"] if n != nid)
    if nid not in d.owner:
        return []
    what = "the entity" if f["kind"] == "shared_entity" else "the wording"
    return [(("prop", nid), "prop_variety",
             f"- your proposition for {nid} shares {what} {f['phrase']!r} "
             f"with an UNRELATED claim in another part of the case "
             f"({d.glossary.get(other, '')!r}) — the two strands must be "
             f"independent; ground this claim in different facts (a "
             f"different entity, event, and wording) — {SHARED_INVENTION}."
             f"{d.terr(nid)}")]


def _route_stale_frame(d, nid):
    if nid not in d.owner:
        return []
    return [(("blurb", nid), "stale_frame",
             f"- the blurb frame for {nid} quotes outdated claim text; write "
             f"a fresh blurb for the current claim")]


def _route_blurb_variety(d, f):
    """A collision pair repairs the entry whose CLAIM is the less bound of
    the two (the other keeps its text). An observation (key
    "<node>/evidence") routes to the evidence family, a blurb to the
    blurb family."""
    later = min(f["nodes"], key=lambda n: (
        d.repair_cost(d.vbase(n)),
        -d.cidx.get(d.owner.get(d.vbase(n)), -1), n))
    other = next(x for x in f["nodes"] if x != later)
    nid = d.vbase(later)
    if nid not in d.owner:
        return []
    if later.endswith(_EV_SUFFIX):
        return [(("evidence", nid), "variety",
                 f"- your observation for {nid} shares the instrument or "
                 f"wording {f['phrase']!r} with another entry ({other}) — "
                 f"use a clearly DIFFERENT instrument and source, with a "
                 f"keeper and place of its own (never an office, register or "
                 f"district another claim names)")]
    return [(("blurb", nid), "variety",
             f"- your blurb for {nid} shares the wording "
             f"{f['phrase']!r} with the blurb for {other} — write a "
             f"clearly DIFFERENT framing and colour; a blurb names no "
             f"source, record, or witness at all")]


def _route_coparent(d, f):
    # the most-bound offending channel keeps its text, the rest are
    # replaced; the hypothesis is never rewritten
    return [(("prop", nid), "coparent",
             f"- {nid} reads as correlated with a co-parent cause of the "
             f"same outcome ({f['note']}); replace it with a genuinely "
             f"different KIND of causal factor — different actor, "
             f"mechanism, condition.{d.terr(nid)}")
            for nid in d.repair_rest(f["offending"]) if nid in d.owner]


def _route_gate_family(d, f):
    s, t = f["edge"]
    # the most-bound member of the family keeps its text (in practice the
    # source, which the main chain is written against)
    out = [(("prop", nid), "gate_family",
            gating.repair_line(nid, s, t, f["note"],
                               gating.effect_of(d.graph, nid, s, t))
            + d.terr(nid))
           for nid in (d.repair_rest(f["offending"]) if f.get("offending") else [])
           if nid in d.owner]
    # a gate that moves the outcome on its own (r3's n4, n16): rewrite it
    # so it bears on the outcome only through the link
    for g in f.get("moving") or []:
        if g in d.owner:
            out.append((("prop", g), "gate_moves_outcome",
                        f"- your gate claim {g} by itself makes the outcome "
                        f"{t} ({d.glossary.get(t, '')!r}) likelier or less "
                        f"likely ({f['note']}); a gate has no effect of its "
                        f"own on the outcome — rewrite it as a condition that "
                        f"changes only how {s} acts on {t}, and says nothing "
                        f"about {t} itself.{d.terr(g)}"))
    return out


def _route_coupling(d, f):
    late = d.repair_pick(f["nodes"])
    keep = next(x for x in f["nodes"] if x != late)
    if late not in d.owner:
        return []
    # the kind names the partner: a repair that clears this coupling but
    # opens one with another claim is a TRADE the ratchet reverts
    return [(("prop", late), f"coupling:{keep}",
             f"- {late} reads as coupled with an unrelated strand's claim "
             f"({d.glossary.get(keep, '')!r}) through "
             f"{f.get('carrier', 'a shared factor')!r} ({f['note']}); "
             f"rewrite it so nothing but the case's central question "
             f"connects the two — a different fact, instrument, and "
             f"mechanism; {SHARED_INVENTION}.{d.terr(late)}")]


def _route_cluster(d, f):
    late = d.repair_pick(f["nodes"])
    keep = next(x for x in f["nodes"] if x != late)
    if late not in d.owner:
        return []
    return [(("prop", late), f"cluster:{keep}",
             f"- {late} reads as coupled with a claim in the independent "
             f"strand [{f['strands'][0]}] ({d.glossary.get(keep, '')!r}) "
             f"through {f.get('carrier', 'a shared factor')!r} "
             f"({f['note']}); rewrite it so nothing but the case's central "
             f"question connects the two — {SHARED_INVENTION}.{d.terr(late)}")]


def _route_restatement(d, f):
    nn, o, rel = d.nrole(f["source"], f["target"])
    if nn not in d.owner:
        return []
    note = f.get("note", "")
    if f.get("kind") == "not_produced":
        # causal direction: the target is not something the source can
        # bring about (a standing fact, a sign of it, independent of it)
        if nn == f["source"]:
            line = (f"- your proposition for {nn} cannot bring about {rel} "
                    f"({d.glossary[o]!r}) — {note}; an outcome must be "
                    f"something its cause brings about or holds off, so "
                    f"write a cause that acts on it through a process in "
                    f"the world: a condition, act, or event upstream of it, "
                    f"never a sign, record, or consequence of it.{d.terr(nn)}")
        else:
            line = (f"- your proposition for {nn} is not something {rel} "
                    f"({d.glossary[o]!r}) can bring about — {note}; an "
                    f"effect must be something its cause brings about or "
                    f"holds off — a consequence, record, trace, or later "
                    f"event that comes about BECAUSE the cause holds — never "
                    f"a standing fact the world had all along, a sign one "
                    f"would merely infer from the cause, or something "
                    f"independent of it.{d.terr(nn)}")
        return [(("prop", nn), "not_produced", line)]
    if f.get("kind") == "direction_world":
        # ordinary knowledge runs against the link: rewrite the narrated
        # claim so its natural effect on the other runs the case's way
        line = (f"- your proposition for {nn} and {rel} ({d.glossary[o]!r}): "
                f"{note}; rewrite your claim so that, by ordinary knowledge "
                f"of how such things work, the cause makes the outcome "
                f"{f.get('gold')} — through a mechanism that needs only these "
                f"two claims, never one that works only if some other fact "
                f"of the case holds.{d.terr(nn)}")
        return [(("prop", nn), f"direction_world:{o}", line)]
    if (f["source"], f["target"]) in d.conj_pairs:
        line = (f"- your proposition for {nn} merely REWORDS {rel} "
                f"({d.glossary[o]!r}) — {note}; "
                + ("write the part as a DIFFERENT fact that is one concrete "
                   "condition of the whole (necessary under AND, sufficient "
                   "under OR), more specific than the whole and never a "
                   "rewording of it" if nn == f["source"] else
                   "write the whole as ONE fact of its own, tied to its "
                   "parts as conditions, without restating any part"))
    else:
        line = (f"- your proposition for {nn} is essentially a restatement, "
                f"negation, or verdict on {rel} ({d.glossary[o]!r}) — "
                f"{note}; write a genuinely different "
                f"{'cause' if nn == f['source'] else 'effect'} (different "
                f"condition, actor, mechanism).{d.terr(nn)}")
    return [(("prop", nn), "restatement", line)]


def _route_claims_strength(d, f):
    """The two claims alone imply a much tighter link than the case gives
    it, or one running the other way: rewrite the narrated claim (its
    relations are rebuilt with it). A weaker reading never routes (it is
    advisory: the relation carries the strength)."""
    key = (f["source"], f["target"])
    if f.get("kind") not in ("claims_stronger", "claims_direction") \
            or key not in d.emap:
        return []
    nn, o, rel = d.nrole(*key)
    if nn not in d.owner:
        return []
    if f["kind"] == "claims_direction":
        what = ("read on their own, the two claims make the outcome move "
                "AGAINST the link's direction")
    else:
        what = ("read on their own, the two claims imply a much tighter "
                "link than the case gives it — one nearly requires or rules "
                "out the other")
    return [(("prop", nn), f"{f['kind']}:{o}",
             f"- your proposition for {nn} and {rel} ({d.glossary.get(o, '')!r}): "
             f"{what} ({f.get('note', '')}); rewrite your claim so that the "
             f"pairing itself suggests the link's own strength and "
             f"direction — neither claim naming the other's instrument, "
             f"relationship or record, each holding or failing on its own, "
             f"by a mechanism that needs only these two claims; "
             f"{d.must_read(d.emap[key])}.{d.terr(nn)}")]


def _route_bearing(d, f):
    """A claim that, read alone, bears on the hypothesis far more than the
    case's links carry (or the other way): rewrite it so it states its own
    fact, bearing on the hypothesis only through its links."""
    nid = f.get("node")
    if nid not in d.owner or nid == d.hyp_id:
        return []
    return [(("prop", nid), "hypothesis_bearing",
             f"- your proposition for {nid}, read on its own, bears on the "
             f"question in dispute far more than the case's links carry "
             f"({f.get('note', '')}): it implies, insinuates or lets a reader "
             f"conclude something about the question directly (a collusion, "
             f"a forgery, a prepared escape). Rewrite it to state its own "
             f"plain fact, bearing on the question only through the claims it "
             f"is linked to.{d.terr(nid)}")]


def _route_edge(d, f):
    """"restatement" means the SOURCE PROPOSITION is the problem (a
    semantic paraphrase/negation the lexical negation check can't catch)
    -> rewrite it (its reasons are then rebuilt); "direction" /
    "magnitude" / "mismatch" (the relation answers a weakened version of
    the cause) / "inference" (the clauses argue from the cause to the
    outcome instead of describing production) mean the RELATION misled
    the judge -> regenerate it with the miss quoted."""
    key = (f["source"], f["target"])
    if f.get("kind") == "inference":
        text = f.get("reason_text") or d.relations.get(key, "")
        return [(("reason", key), "inference",
                 f"- edge {key[0]} -> {key[1]}: a blind judge read your "
                 f"clauses ({text!r}) as an INFERENCE from the cause to the "
                 f"outcome, or the cause as evidence of it — {_PRODUCTION}; "
                 f"{d.must_read(d.emap[key])}")]
    if f.get("kind") == "restatement":
        nn, o, rel = d.nrole(*key)
        if nn not in d.owner:
            return []
        return [(("prop", nn), "restatement",
                 f"- your proposition for {nn} is essentially a restatement "
                 f"or negation of {rel} ({d.glossary[o]!r}) — write a "
                 f"genuinely different "
                 f"{'cause' if nn == f['source'] else 'effect'} (different "
                 f"condition, actor, mechanism)")]
    if f.get("kind") == "magnitude" and _over_read(f) and "magnitude" in (
            d.main_flags.get(("reason", key)) or {}).get("notes", {}):
        # the relation was already rewritten for this miss and still reads
        # too strong: the CLAIMS carry the strength (one nearly requires
        # the other — r2 lighthouse n8 -> n9, whose template read 4 / 0.12
        # for a moderate pair), so the narrated claim is rewritten; its
        # relations are rebuilt with it
        nn, o, rel = d.nrole(*key)
        if nn in d.owner:
            return [(("prop", nn), "claims_overread",
                     f"- your proposition for {nn} and {rel} "
                     f"({d.glossary.get(o, '')!r}) read as a tighter link "
                     f"than their relation may state: a blind judge read "
                     f"the pair far stronger than it is, even after the "
                     f"relation was rewritten, because the two claims "
                     f"nearly require one another — rewrite your claim so "
                     f"that neither names the other's instrument, "
                     f"relationship or record and it holds or fails on "
                     f"its own; the link must stay a real tendency, and "
                     f"{d.must_read(d.emap[key])}.{d.terr(nn)}")]
    return [(("reason", key), f.get("kind", "edge"),
             f"- edge {f['source']} -> {f['target']}: {f['note']}; "
             f"{d.must_read(d.emap[key])}")]


def _over_read(f):
    """Whether an edge-gate miss read the link STRONGER than its numbers
    (separation |log2(up / down)|, the judge's against gold)."""
    try:
        got = abs(math.log2(f["guessed_up"] / f["guessed_down"]))
        gold = abs(math.log2(f["gold_up"] / f["gold_down"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return False
    return got > gold


# the repair instruction shared by both relation-level direction failures
_PRODUCTION = ("rewrite both clauses as PRODUCTION: how the cause, holding "
               "or not, brings the outcome about or holds it off through a "
               "process in the world — never what its truth would let a "
               "reader conclude about the outcome")


def _route_inference_language(d, f):
    """The zero-call screen's hit: the relation's clauses use inference
    wording -> regenerate that relation with the phrases quoted."""
    key = (f["source"], f["target"])
    if key not in d.emap or d.narr.get(key) not in d.owner:
        return []
    said = ", ".join(repr(p) for p in f["phrases"])
    return [(("reason", key), "inference_language",
             f"- edge {key[0]} -> {key[1]}: your clauses use inference "
             f"language ({said}) — they argue FROM the cause TO the outcome; "
             f"{_PRODUCTION}, and use none of those words; "
             f"{d.must_read(d.emap[key])}")]


def _route_band_words(d, f):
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
        if key not in d.emap or d.narr.get(key) not in d.owner:
            return []
        return [(("reason", key), "band_words",
                 f"- edge {key[0]} -> {key[1]}: your clauses ({f['note']}) "
                 f"{rule}; {d.must_read(d.emap[key])}")]
    if item == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.owner:
            return []
        g = d.gate_keys[key]
        return [(("gate_text", key), "band_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: your "
                 f"clauses ({f['note']}) {rule}; while the gate holds the "
                 f"cause {C.factor_phrase(g['up'], g['down'], 'the outcome')}")]
    if item == "evidence":
        if f["node"] not in d.owner:
            return []
        return [(("evidence", f["node"]), "band_words",
                 f"- your effect sentence for {f['node']} ({f['note']}) {rule}")]
    if item == "blurb":
        if f["node"] not in d.owner:
            return []
        return [(("blurb", f["node"]), "band_words",
                 f"- your blurb for {f['node']} ({f['note']}) uses {words}, "
                 f"likelihood word(s) reserved for ANOTHER credence band; use "
                 f"the claim's own band word or none, never another band's")]
    return []


def _route_necessity_words(d, f):
    """Near-certainty wording under a faint-to-moderate factor: regenerate
    the text with the words quoted (`qc.NECESSITY_BLOCKING`)."""
    words = ", ".join(repr(w) for c in f["clauses"] for w in c["words"])
    rule = (f"uses {words}, wording that claims near-certainty, under a "
            f"weak link; say how much the odds move without claiming the "
            f"outcome is required, ruled out or the only possibility")
    if f.get("item") == "relation":
        key = (f["source"], f["target"])
        if key not in d.emap or d.narr.get(key) not in d.owner:
            return []
        return [(("reason", key), "necessity_words",
                 f"- edge {key[0]} -> {key[1]}: your clauses ({f['note']}) "
                 f"{rule}; {d.must_read(d.emap[key])}")]
    if f.get("item") == "gate_text":
        key = (f["gate"], f["source"], f["target"])
        if key not in d.gate_keys or f["gate"] not in d.owner:
            return []
        return [(("gate_text", key), "necessity_words",
                 f"- gate {f['gate']} on {f['source']} -> {f['target']}: "
                 f"your clauses ({f['note']}) {rule}")]
    if f.get("item") == "evidence" and f["node"] in d.owner:
        return [(("evidence", f["node"]), "necessity_words",
                 f"- your effect sentence for {f['node']} ({f['note']}) {rule}")]
    return []


def _route_credence(d, f):
    """A blurb whose stance a blind judge read in the wrong credence band:
    regenerate it with the miss named — band words only, never numbers."""
    nid = f["node"]
    if nid not in d.owner:
        return []
    got = C.credence_to_phrase(f.get("graded_credence", 0.5))
    want = C.credence_to_phrase(f.get("gold_credence", 0.5))
    return [(("blurb", nid), "credence",
             f"- your blurb for {nid} reads as {got!r}, but the claim's "
             f"starting credence is {want!r}: state that stance plainly, "
             f"carrying the band word {want!r} (or a close equivalent)")]


def _route_evidence(d, f):
    if f["node"] not in d.owner:
        return []
    return [(("evidence", f["node"]), "evidence_gate",
             f"- {f['node']}: {f['note']}")]


def _route_observation(d, f):
    """Every verdict of the observation gate regenerates the evidence text:
    "leans_on_linked" (kind "observation_gate"), "restates_claim" (kind
    "observation_restates", with the re-asserting words quoted) and
    "denies_claim" (kind "observation_denies", with the denying words
    quoted). A failure dict without the flags (older shape) is a
    linked-claim one."""
    nid = f["node"]
    if nid not in d.owner:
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
    if f.get("leans_on_linked", not ({"restates_claim", "presupposes_other",
                                     "shared_source"} & set(f))):
        out.append((("evidence", nid), "observation_gate",
                    f"- your observation for {nid} rests on a LINKED claim "
                    f"({f['note']}); the instrument must read on this claim's "
                    f"own condition through its own record — cite, presuppose "
                    f"or report nothing of its causes, effects, fellow parts "
                    f"or gates"))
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
        out += _shared_source_items(d, nid, f.get("source_of", ""), f["note"])
    return out


def _shared_source_items(d, a, b, note):
    """One source behind the reports of two claims: regenerate the report
    of the less-bound claim (`d.repair_pick`), naming the other report."""
    if not b:
        return []
    pick = d.repair_pick([a, b])
    other = b if pick == a else a
    if pick not in d.owner:
        return []
    src = (d.evidence_texts.get(other) or {}).get("source", "")
    return [(("evidence", pick), f"shared_source:{other}",
             f"- your observation for {pick} draws on the same source as the "
             f"report on {other}"
             + (f" ({src!r})" if src else "")
             + f" — {note}; one source never reports on two claims: use a "
               f"different record, witness or office of this claim's own, "
               f"under its own name")]


def _route_observation_overlap(d, f):
    nid = f["node"]
    if nid not in d.owner:
        return []
    return [(("evidence", nid), "observation_overlap",
             f"- your observation for {nid} repeats its own claim's wording "
             f"({', '.join(repr(w) for w in f['shared'])}) and names no "
             f"instrument of its own — it reads as the claim again behind an "
             f"instrument wrapper; name a separate procedure, record or "
             f"measurement and what IT registered, identifying the claim's "
             f"subject without re-asserting its content")]


def _route_gate_text(d, f):
    key = (f["gate"], f["source"], f["target"])
    if key not in d.gate_keys or f["gate"] not in d.owner:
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


def _route_constituent_screen(d, f):
    t = f["whole"]
    if t not in d.owner:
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


_MISFIT = {
    "not_necessary": ("the whole could be true without it — under AND every "
                      "part must be a condition the whole cannot happen "
                      "without"),
    "not_sufficient": ("it could be true while the whole is false — under OR "
                       "every part must on its own guarantee the whole"),
    "contradicts": ("the part and the whole cannot both be true as written, "
                    "yet the definition makes them hold together"),
}


def _route_misfit(d, f):
    """A part whose CLAIM does not fit the whole's rule: rewrite the
    later-written member of the (part, whole) pair (`d.nrole`), with the
    rule stated as conditions between two different facts. The kind names
    the part, so trading one misfit for another is a trade."""
    t, out = f["whole"], []
    for m in f.get("misfits") or []:
        p = m["part"]
        nn, o, _rel = d.nrole(p, t)
        if nn not in d.owner:
            continue
        role = (f"the definitional claim {t}" if o == t
                else f"its part {p}")
        out.append((("prop", nn), f"definition:{p}:{m['kind']}",
                    f"- your proposition for {nn} and {role} "
                    f"({d.glossary.get(o, '')!r}) do not fit the definition: "
                    f"{_MISFIT.get(m['kind'], m['kind'])} ({m.get('note', '')}); "
                    f"rewrite it so that the part is a genuine "
                    f"{'necessary' if f.get('operator', 'and') == 'and' else 'sufficient'} "
                    f"condition of the whole — two different facts, neither "
                    f"presupposing nor contradicting the other.{d.terr(nn)}"))
    return out


def _route_constituent(d, f):
    t = f["whole"]
    if f.get("kind") == "definition_misfit":
        return _route_misfit(d, f)
    if t not in d.owner:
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
    (the main pass's resume scope, the verification sweep's coverage);
    `fkey(f)` -> a failure's item key; `fp(d, key, gl)` -> the fingerprint
    of every text the judgment of `key` depends on (an item is covered
    iff its CURRENT fingerprint carries a successful judgment);
    `route(d, f)` -> repair items. `enabled(d)` gates the main pass;
    `judge` runs the family on the separate judge client; `advisory`
    families split unconfirmed flags out of their failures."""
    name: str
    title: str
    noun: str
    ctx: str
    run: object
    universe: object
    fkey: object
    fp: object
    route: object
    enabled: object = field(default=lambda d: True)
    judge: bool = False
    advisory: bool = False

    @property
    def report_key(self):
        return f"{self.name}_gate"

    @property
    def recheck_key(self):
        return f"{self.name}_recheck"


def _pair(f):
    return (f.get("source"), f.get("target"))


NODE_GATES = (
    _Gate("coparent", "co-parent gate", "multi-parent targets",
          "decorate:2-coparent-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_coparent_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ss in d.mpt.items() if t in gl
                                  and all(s in gl for s in ss)},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              gl.get(s) for s in sorted(d.mpt.get(k, [])))),
          route=_route_coparent),
    # the collider family the co-parent gate cannot see and the anchor
    # nets deliberately exempt (see qc.gate_families)
    _Gate("gate_family", "gate-family gate", "gate families",
          "decorate:2a-gate-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_family_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k, us in d.ufam.items()
                                  if k[0] in gl and k[1] in gl
                                  and all(u in gl for u in us)},
          fkey=lambda f: tuple(f.get("edge") or ("?", "?")),
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1]), tuple(
              gl.get(u) for u in d.ufam.get(k, []))),
          route=_route_gate_family,
          enabled=lambda d: bool(d.ufam)),
    # cross-strand pairs the anchor pre-filter surfaces; candidates are
    # recomputed on the current text (a repair that removes the shared
    # anchor removes the pair)
    _Gate("coupling", "coupling gate", "cross-strand candidate pairs",
          "decorate:2c-coupling-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_coupling_gate(
              cl, d.graph, gl, d.workers, hyp_id=d.hyp_id,
              exempt_texts=d.pv_exempt, only=only, prime=prime),
          universe=lambda d, gl: {
              (c["a"], c["b"]) for c in qc_checks.coupling_candidates(
                  gl, d.graph, d.hyp_id, exempt_texts=d.pv_exempt)},
          fkey=lambda f: tuple(f.get("nodes") or ("?", "?")),
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1])),
          route=_route_coupling),
    # strand-pair screens, anchor-free — the general latent-coupling case;
    # screen-flagged node pairs confirmed by check_coupling
    _Gate("cluster", "cluster gate", "strand pairs screened",
          "decorate:2c-cluster-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_cluster_gate(
              cl, strands.cluster_pairs(d.graph, d.topic, gl, d.hyp_id,
                                        entity_hints=d.entity_hints),
              gl, d.workers, only=only, prime=prime,
              geometry=qc_checks.pair_geometry(gl, d.graph, d.hyp_id)),
          universe=lambda d, gl: {k for k, ids in d.cl_ids.items()
                                  if all(n in gl for n in ids)},
          fkey=lambda f: tuple(f.get("strands") or ("?", "?")),
          # an entity-register hint is part of what the judgment saw: a new
          # hint re-judges the pair in the next sweep
          fp=lambda d, k, gl: (tuple(gl.get(n) for n in d.cl_ids.get(k, ())),
                               d.entity_hints.get(frozenset(k))),
          route=_route_cluster,
          enabled=lambda d: bool(d.cl_ids)),
    # propositions only, on the judge client — the one sub-check the cheap
    # judge demonstrably cannot do
    _Gate("restatement", "restatement gate", "edges",
          "decorate:2b-restatement-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_restatement_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {
              (e["source"], e["target"]) for e in d.graph["edges"]
              if e["source"] in gl and e["target"] in gl}
          | {k for k in d.conj_pairs if k[0] in gl and k[1] in gl},
          fkey=_pair,
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1])),
          route=_route_restatement, judge=True, advisory=True),
    # the strength and direction the two CLAIMS imply, with no relation
    # text (r3 review): judged before any relation is written, so a
    # near-entailing pairing is rewritten at the claim
    _Gate("claims_strength", "claims-strength gate", "edges",
          "decorate:2c-claims-strength-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_claims_strength_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime,
              world=getattr(d.topic, "world", "")),
          universe=lambda d, gl: {
              (e["source"], e["target"]) for e in d.graph["edges"]
              if e["source"] in gl and e["target"] in gl
              and e.get("up") is not None and e.get("up") != e.get("down")},
          fkey=_pair,
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1])),
          route=_route_claims_strength, advisory=True),
    # each claim's bearing on the hypothesis, read ALONE, against the
    # claim's lever in the reveal game (`causal_graph.hypothesis_bearing`)
    _Gate("bearing", "hypothesis-bearing gate", "claims",
          "decorate:2d-bearing-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_bearing_gate(
              cl, d.graph, gl, d.hyp_id, d.workers, only=only, prime=prime,
              world=getattr(d.topic, "world", "")),
          universe=lambda d, gl: {n for n in (d.graph.get("bearing") or {})
                                  if n in gl and n != d.hyp_id},
          fkey=lambda f: f.get("node"),
          fp=lambda d, k, gl: (gl.get(k), gl.get(d.hyp_id)),
          route=_route_bearing, advisory=True,
          enabled=lambda d: bool(d.graph.get("bearing"))),
)

TEXT_GATES = (
    # props + relation text; no template, no numbers
    _Gate("edge", "edge gate", "edges", "decorate:4-edge-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_edge_gate(
              cl, d.graph, gl, d.relations, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.relations),
          fkey=_pair,
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1]),
                               d.relations.get(k)),
          route=_route_edge, advisory=True,
          enabled=lambda d: bool(d.relations)),
    # claim + blurb -> the starting credence it conveys
    _Gate("credence", "credence gate", "blurbs", "decorate:4d-credence-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_credence_gate(
              cl, d.graph, gl, d.blurbs, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {nid for nid, b in d.blurbs.items()
                                  if b and nid in gl},
          fkey=lambda f: f.get("node"),
          fp=lambda d, k, gl: (gl.get(k), d.blurbs.get(k)),
          route=_route_credence, advisory=True,
          enabled=lambda d: bool(d.blurbs)),
    # observation + two likelihoods -> rows
    _Gate("evidence", "evidence gate", "observations",
          "decorate:5b-evidence-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_evidence_gate(
              cl, d.graph, gl, d.evidence_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.evidence_texts),
          fkey=lambda f: f.get("node"),
          fp=lambda d, k, gl: (gl.get(k),
                               (d.evidence_texts.get(k) or {}).get("text")),
          route=_route_evidence,
          enabled=lambda d: bool(d.evidence_texts)),
    # the fact on file vs the claim's linked claims — the instrument must
    # read on its own claim only — and vs the claim itself (no mere
    # re-assertion): EVERY observation, linked claims or not
    _Gate("observation", "observation gate", "observations",
          "decorate:5c-observation-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_observation_gate(
              cl, d.graph, gl, d.evidence_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: {nid for nid in d.evidence_texts
                                  if nid in gl},
          fkey=lambda f: f.get("node"),
          fp=lambda d, k, gl: (
              gl.get(k), (d.evidence_texts.get(k) or {}).get("observation"),
              tuple(gl.get(x) for x in d.linked_of.get(k, []))),
          route=_route_observation,
          enabled=lambda d: bool(d.evidence_texts)),
    # the gated factor pair
    _Gate("gate_text", "gate-text gate", "gates", "decorate:4b-gate-text-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_text_gate(
              cl, d.graph, gl, d.gate_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.gate_texts),
          fkey=lambda f: (f.get("gate"), f.get("source"), f.get("target")),
          fp=lambda d, k, gl: (tuple(gl.get(x) for x in k),
                               (d.gate_texts.get(k) or {}).get("text")),
          route=_route_gate_text, advisory=True,
          enabled=lambda d: bool(d.gate_texts)),
    # every part text of one whole, in one call: does any part's text
    # reveal anything about the whole's other parts?
    _Gate("constituent", "constituent gate", "definitions",
          "decorate:4c-constituent-gate",
          run=lambda d, cl, gl, only, prime: qc_checks.run_constituent_gate(
              cl, d.graph, gl, d.constituent_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: {t for _s, t in d.constituent_texts if t in gl},
          fkey=lambda f: f.get("whole"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (s, gl.get(s), d.constituent_texts.get((s, k)))
              for s in d.parts_of.get(k, ()))),
          route=_route_constituent, advisory=True,
          enabled=lambda d: bool(d.constituent_texts)),
)

GATES = NODE_GATES + TEXT_GATES


# ── the deterministic validators ────────────────────────────────────────────

@dataclass(frozen=True)
class _Det:
    """One zero-call validator: `check(d, gl)` -> the live failures,
    `warnings(d, gl)` -> advisory findings (levelled nets only),
    `count(d, gl)` -> how many items it looked at, `route(d, f)` -> the
    repair items for one failure."""
    name: str
    title: str
    noun: str
    check: object
    count: object
    route: object
    warnings: object = None


_EV_SUFFIX = "/evidence"

STEP1_DETS = (
    # negation/restatement across causal edges (the hypothesis is fixed
    # input, exempt)
    _Det("negation", "negation check", "edges",
         check=lambda d, gl: qc_checks.negation_pairs(d.graph, gl),
         count=lambda d, gl: len(d.graph["edges"]),
         route=_route_negation),
    # dangling references (claims must stand alone)
    _Det("dangling", "dangling-ref check", "propositions",
         check=lambda d, gl: qc_checks.dangling_refs(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=_route_dangling),
    # verdict-shaped causal denials
    _Det("verdict", "verdict check", "propositions",
         check=lambda d, gl: qc_checks.verdict_shaped(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=_route_verdict),
    # an inference built into a claim ("…, which marks …", "a sign that")
    _Det("claim_inference", "claim-inference screen", "propositions",
         check=lambda d, gl: qc_checks.claim_inference(gl, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=_route_claim_inference),
    # cross-strand proposition variety
    _Det("prop_variety", "prop-variety net", "propositions",
         check=lambda d, gl: [f for f in d.pv_check(gl)
                              if f["level"] == "failure"],
         warnings=lambda d, gl: [f for f in d.pv_check(gl)
                                 if f["level"] == "warning"],
         count=lambda d, gl: len(gl) - 1,
         route=_route_prop_variety),
)

# blurb source variety: the first actual VERIFICATION of source variety —
# the global no-shared-sources constraint otherwise rests on prompt trust
# plus the serial used-list (which --batch drops entirely). Evidence
# OBSERVATIONS join the net (keyed "<node>/evidence"): one instrument
# reporting on two claims, or on a claim and vouching in another's blurb,
# correlates them the same way.
BLURB_VARIETY = _Det(
    "blurb_variety", "blurb variety net", "blurbs + observations",
    check=lambda d, gl: [f for f in d.variety_all() if f["level"] == "failure"],
    warnings=lambda d, gl: [f for f in d.variety_all()
                            if f["level"] == "warning"],
    count=lambda d, gl: len(d.blurbs) + len(d.evidence_texts),
    route=_route_blurb_variety)

# a blurb whose frame quotes a proposition that has since been rewritten
STALE_FRAMES = _Det(
    "stale_blurb_frames", "stale blurb frames", "blurbs",
    check=lambda d, gl: sorted(nid for nid, b in d.blurbs.items()
                               if nid in gl and not reasons.frame_ok(b, gl[nid])),
    count=lambda d, gl: len(d.blurbs),
    route=_route_stale_frame)

# relation clauses that argue from the cause to the outcome ("suggests",
# "implies", "must be", …) instead of describing production; runs after
# generation (step_inference_screen), in every verification sweep and in
# healing
INFERENCE_SCREEN = _Det(
    "inference_language", "inference-language screen", "relations",
    check=lambda d, gl: qc_checks.inference_language(d.relations),
    count=lambda d, gl: len(d.relations),
    route=_route_inference_language)

# a generated text that uses a RESERVED band word of another band
# (calibration.RESERVED_FACTOR_WORDS / RESERVED_CREDENCE_WORDS): relation
# and gate clauses against their own factor's band, evidence effect
# sentences against the report's, blurbs against the claim's credence band;
# runs after generation (step_band_screen), in every verification sweep and
# in healing
BAND_SCREEN = _Det(
    "band_words", "band-word screen", "texts",
    check=lambda d, gl: qc_checks.band_word_screen(
        d.graph, gl, d.relations, d.gate_texts, d.evidence_texts, d.blurbs),
    count=lambda d, gl: (len(d.relations) + len(d.gate_texts)
                         + len(d.evidence_texts) + len(d.blurbs)),
    route=_route_band_words)

def _necessity(d, level):
    found = qc_checks.necessity_screen(d.graph, d.relations, d.gate_texts,
                                       d.evidence_texts)
    blocking = qc_checks.NECESSITY_BLOCKING
    return found if (level == "failure") == blocking else []


# near-certainty wording ("requires", "only", "no ground exists") in a
# faint-to-moderate clause; blocking (qc.NECESSITY_BLOCKING; off = warnings)
NECESSITY_SCREEN = _Det(
    "necessity_words", "necessity-word screen", "texts",
    check=lambda d, gl: _necessity(d, "failure"),
    warnings=lambda d, gl: _necessity(d, "warning"),
    count=lambda d, gl: (len(d.relations) + len(d.gate_texts)
                         + len(d.evidence_texts)),
    route=_route_necessity_words)


def _route_entity_sources(d, f):
    """One source behind the reports of several claims: every report but
    the most-bound one is regenerated, each told which report keeps the
    source."""
    nodes = [n for n in f["nodes"] if n in d.evidence_texts]
    if len(nodes) < 2:
        return []
    keep = max(nodes, key=lambda n: (d.repair_cost(n), d._rank(n), n))
    out = []
    for n in nodes:
        if n == keep or n not in d.owner:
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
    "entity_sources", "entity-source check", "reports",
    check=lambda d, gl: qc_checks.entity_shared_sources(d.entity_register),
    count=lambda d, gl: len(d.evidence_texts),
    route=_route_entity_sources)
ENTITY_NAMES = _Det(
    "entity_names", "entity-name check", "entities",
    check=lambda d, gl: [],
    warnings=lambda d, gl: qc_checks.entity_name_warnings(d.entity_register, d.n2s),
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
    return (qc_checks.model_vocabulary(texts)
            + qc_checks.repeated_endings(clauses, "relation clauses")
            + qc_checks.repeated_endings(blurbs, "blurbs")
            + qc_checks.repeated_closings(blurbs, "blurbs"))


# model vocabulary and repeated endings (r3 review): WARNINGS only
PROSE_WARNINGS = _Det(
    "prose_warnings", "prose warnings", "texts",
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
    "observation_overlap", "observation-overlap screen", "observations",
    check=lambda d, gl: _obs_overlap(d, gl, "failure"),
    warnings=lambda d, gl: _obs_overlap(d, gl, "warning"),
    count=lambda d, gl: len(d.evidence_texts),
    route=_route_observation_overlap)

# constituent text that points at the whole's other parts ("also",
# "another", "the other", "both", "one of the", …) — atomicity, zero calls
CONSTITUENT_SCREEN = _Det(
    "constituent_screen", "constituent screen", "part texts",
    check=lambda d, gl: qc_checks.constituent_leaks(d.constituent_texts, gl),
    count=lambda d, gl: len(d.constituent_texts),
    route=_route_constituent_screen)

DETS = (*STEP1_DETS, STALE_FRAMES, BLURB_VARIETY, INFERENCE_SCREEN,
        BAND_SCREEN, NECESSITY_SCREEN, OBSERVATION_OVERLAP, CONSTITUENT_SCREEN,
        ENTITY_SOURCES, ENTITY_NAMES, PROSE_WARNINGS)

# the persisted qc_report layout (see structure_qc_report)
QC_DET = ("negation", "dangling", "verdict", "claim_inference", "prop_variety",
          "blurb_variety", "stale_blurb_frames", "inference_language",
          "band_words", "necessity_words", "observation_overlap",
          "constituent_screen", "entity_sources", "entity_names",
          "prose_warnings")
QC_GATES = tuple(g.report_key for g in GATES)
QC_META = ("mode", "semantics", "usage", "qc_rounds", "generation_errors",
           "resumed")

_USAGE_KEYS = ("calls", "in", "out", "cache_write", "cache_read")
_ITEM_GROUPS = ("prop", "reason", "blurb", "evidence", "gate_text",
                "constituent")


# ── the decoration run ──────────────────────────────────────────────────────

class Decoration:
    """The state of one decoration run and the operations the gate and
    validator rows share. Built by `decorate()`; nothing else constructs
    one."""

    def __init__(self, client, graph, chunks, topic, hyp_id, annotations,
                 reannotate, workers, *, gates, judge_client=None,
                 preload=None, ckpt=None, fuzzy=True):
        self.client, self.jc = client, judge_client or client
        self.graph, self.chunks, self.topic, self.hyp_id = graph, chunks, topic, hyp_id
        self.annotations, self.reannotate, self.workers = annotations, reannotate, workers
        self.gates, self.preload, self.ckpt, self.fuzzy = gates, preload or {}, ckpt, fuzzy
        self.owner = {nid: c["id"] for c in chunks for nid in c["own"]}
        self.by_id = {c["id"]: c for c in chunks}
        self.cidx = {c["id"]: i for i, c in enumerate(chunks)}
        self.emap = {(e["source"], e["target"]): e for e in graph["edges"]}
        # every edge is narrated (written, regenerated, repaired) at ONE
        # endpoint: the source on the cause side, the target on the effect
        # side (pf_core.narrator); the hypothesis is never a narrator
        self.narr = chunking.narrators(graph)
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
        self.is_cg = graph.get("schema") == causal_graph.SCHEMA_CAUSAL_GRAPH
        self.gate_keys = {(g["node"], g["source"], g["target"]): g
                          for g in graph.get("gates") or []}
        # gate universes fixed by the graph (co-parent sets exempt
        # conjunction members; gate families; every claim's linked claims)
        self.mpt = qc_checks.coparent_sets(graph)
        self.ufam = qc_checks.gate_families(graph)
        self.linked_of = qc_checks.linked_claims(graph)
        # cluster-gate membership is fixed once annotation is done; texts
        # change under repair, so membership is computed over IDS only
        self.cl_ids = {tuple(sp["key"]): sorted(set(sp["a"]) | set(sp["b"]))
                       for sp in strands.cluster_pairs(
                           graph, topic, {n["id"]: "" for n in graph["nodes"]},
                           hyp_id)}
        # strand map: repair-feedback territory and the cross-strand
        # criterion of the prop-variety net; the topic's shared furniture
        # is exempt from the variety nets
        self.pv_exempt = (topic.hypothesis, topic.world)
        sm_strands, self.n2s = strands.strand_map(graph, topic)
        self.sm_dom = {s["label"]: s["domain"] for s in sm_strands}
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
        self.warmed = set()
        self.gen_errors = []
        # main-pass findings, by repair item (see _items)
        self.main_flags = {}
        # the case's entity register (built after text writing, refreshed at
        # every verification sweep) and the cluster-gate hints it yields
        self.entity_register = None
        self.entity_hints = {}
        self.report = {"mode": "fuzzy" if fuzzy else "nonfuzzy",
                       "semantics": C.SEMANTICS}
        self.lines = [f"number semantics: {C.SEMANTICS} — edges carry two "
                      "q-corrected odds factors (up / down), node numbers are "
                      "starting credences; evidence, gate and constituent "
                      "text generated (probability-flow 1.x)"]
        resumed = sum(len(v) for v in self.judged.values())
        if resumed:
            self.report["resumed"] = {
                "stage": self.preload.get("stage"), "judged_items": resumed,
                "previous_report": self.preload.get("report") or {}}
        # stamp every logged LLM call with the stage/round it belongs to
        self._setctx = getattr(client, "set_context", lambda *_: None)
        self._setctx_judge = getattr(self.jc, "set_context", lambda *_: None)
        self.glossary = self.glossary_now()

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
        return build_glossary(self.chunks, self.annotations, self.topic,
                              self.hyp_id)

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
                "judged": self.judged, "report": self.report}

    def checkpoint(self, stage):
        if self.ckpt:
            self.ckpt(stage, self.relations, self.blurbs,
                      extras=self.extras())

    def prime_once(self, family):
        """Prime ONCE per prompt family per run: a fan-out's first call
        warms the prompt cache, but rechecks and verification sweeps reuse
        already-warm families — re-priming there is pure serial latency."""
        if family in self.warmed:
            return False
        self.warmed.add(family)
        return True

    def must_read(self, e):
        """The strength an edge's relation must land, in BAND WORDS only
        (no writer-facing text names a magnitude)."""
        return ("the pair must read so that the cause "
                + C.factor_phrase(e["up"], e["down"], "the outcome"))

    def terr(self, nid):
        """Repair-feedback anchor: a flagged node's rewrite is steered back
        inside its PLANNED strand territory instead of re-inventing at
        random."""
        d = self.sm_dom.get(self.n2s.get(nid))
        return (f" Stay inside this node's own strand territory: {d!r}."
                if d else "")

    def pv_check(self, gl):
        return qc_checks.prop_variety(gl, self.graph, self.hyp_id,
                                      exempt_texts=self.pv_exempt,
                                      strand_of=self.n2s)

    @staticmethod
    def vbase(k):
        return k[:-len(_EV_SUFFIX)] if k.endswith(_EV_SUFFIX) else k

    def variety_all(self):
        """The variety net over blurbs + observations, minus pairs that are
        one claim's own two texts (its blurb and its observation share the
        claim's subject by construction — no cross-claim correlation), and
        minus names an entry takes from its own claim or a linked one."""
        src = dict(self.blurbs)
        src.update({f"{nid}{_EV_SUFFIX}": v["observation"]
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
        per-edge (or a whole chunk's call errored). These skip the edge
        gate, get template-only fuzzy, and are retried by healing rounds.
        In the NON-FUZZY mode nothing generates relations, so nothing
        counts."""
        if not self.fuzzy:
            return []
        return sorted(k for k in self.emap if k not in self.relations)

    # ── which member of a flagged pair / set gets rewritten ─────────────
    # The one whose rewrite disturbs the LEAST already-written decoration:
    # the member with the fewest OTHER nodes bound to its current text. A
    # proposition rewrite invalidates every text that quoted or was written
    # against it — the propositions of chunks that saw it as a boundary
    # input or target, the relation on each of its edges, the gate texts
    # and constituent texts that name it — and those are what `_apply`
    # rebuilds. Ties go to the LATER member in chunk order (the earlier
    # text keeps its wording). The hypothesis is fixed input and never a
    # candidate.
    def repair_cost(self, nid):
        if nid == self.hyp_id or nid not in self.owner:
            return float("inf")
        dep = set()
        for c in self.chunks:
            if nid in c["inputs"] or nid in c["targets"]:
                dep.update(c["own"])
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
        return self.cidx.get(self.owner.get(n), -1)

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
        return [n for n in nodes if n != keep and n in self.owner]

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

    def repair_chunks(self, fb_by_chunk, nodes_by_chunk):
        """Rewrite FLAGGED NODES with QC feedback (targeted: the chunk's
        other propositions are preserved byte-identical), then re-enforce
        global uniqueness. A failed rewrite keeps the chunk's previous
        propositions. Each rewrite sees the current case ledger (minus the
        text being rewritten)."""
        for cid, fb in fb_by_chunk.items():
            only = nodes_by_chunk.get(cid) or set(self.by_id[cid]["own"])
            new = self.try_(f"re-annotation of {cid}",
                            lambda cid=cid, fb=fb, only=only:
                            self.reannotate(cid, only, fb, self.glossary_now(),
                                            dict(self.relations)))
            if new is not None:
                self.annotations[cid] = new
        fixed = self.try_("dedup after repair",
                          lambda: dedup_glossary(
                              self.chunks, self.annotations, self.reannotate,
                              self.workers, case_reasons=dict(self.relations)))
        if fixed is not None:
            self.annotations.update(fixed[0])
        self.glossary = self.glossary_now()

    def regen_reasons(self, fb_by_chunk, keys_by_chunk, desc="edge-reason regen"):
        """Regenerate the relations `keys_by_chunk[cid]` per chunk (only=,
        so untouched approved pairs in the same chunk are never rewritten),
        with the miss quoted back and the case ledger minus those edges."""
        for cid, v in fb_by_chunk.items():
            ks = keys_by_chunk[cid]
            got = self.try_(
                f"{desc} for {cid}",
                lambda cid=cid, v=v, ks=ks: reasons.edge_reasons_chunk(
                    self.client, self.graph, self.by_id[cid], self.glossary,
                    self.topic, only=ks,
                    feedback="\n".join(dict.fromkeys(v)) or None,
                    case_block=self.case_block(exclude_edges=ks)), {})
            ok = self.framed(got, f"{desc} for {cid}")
            # an unframed rewrite is a failed generation: the edge's old
            # text goes too, so it is unreasoned and healing retries it
            for k in set(got) - set(ok):
                self.relations.pop(k, None)
            self.relations.update(ok)

    def regen_blurbs(self, fb_by_chunk, only_by_chunk):
        """Regenerate the blurbs of the flagged nodes (cid -> node ids);
        chunkmates outside the set keep their text and are passed as
        used-source context instead of being rewritten."""
        internal = reasons.internal_ids(self.graph)
        for cid, fb in fb_by_chunk.items():
            only = only_by_chunk.get(cid) or set()
            other = [b for nid, b in self.blurbs.items() if nid not in only]
            self.blurbs.update(self.try_(
                f"blurb regen for {cid}",
                lambda cid=cid, other=other, fb=fb, only=only:
                reasons.blurbs_chunk(
                    self.client, self.graph, self.by_id[cid], self.glossary,
                    self.topic, internal=internal, used=other,
                    feedback="\n".join(dict.fromkeys(fb)), only=only), {}))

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
        and the cluster-gate hints it yields; a failed call keeps the last
        register."""
        if not (self.fuzzy and self.evidence_texts):
            return
        reg = self.try_("entity register",
                        lambda: qc_checks.build_entity_register(
                            self.client, self.register_items(gl),
                            world=getattr(self.topic, "world", ""),
                            hypothesis=getattr(self.topic, "hypothesis", "")),
                        None)
        if reg is not None:
            self.entity_register = reg
            self.entity_hints = qc_checks.entity_cluster_hints(
                qc_checks.entity_name_warnings(reg, self.n2s))

    def register_names(self):
        """The case's named things under their canonical names (the entity
        register; empty before it is first built)."""
        reg = getattr(self, "entity_register", None)
        return [e.name for e in (reg.entities if reg else [])
                if len(e.mentions) >= 1]

    def regen_evidence(self, fb_by_chunk, only_by_chunk):
        """Regenerate the evidence text of the flagged nodes (cid -> node
        ids), with every other report (and its source) as context."""
        for cid, fb in fb_by_chunk.items():
            only = only_by_chunk.get(cid) or set()
            other = self.used_reports(exclude=only)
            self.evidence_texts.update(self.try_(
                f"evidence regen for {cid}",
                lambda cid=cid, fb=fb, only=only, other=other:
                reasons.evidence_chunk(self.client, self.graph, self.by_id[cid],
                                       self.glossary, self.topic, used=other,
                                       feedback="\n".join(dict.fromkeys(fb)),
                                       only=only, names=self.register_names()), {}))

    def regen_gate_texts(self, fb_by_chunk, only_by_chunk):
        for cid, fb in fb_by_chunk.items():
            self.gate_texts.update(self.try_(
                f"gate text regen for {cid}",
                lambda cid=cid, fb=fb, only=only_by_chunk.get(cid):
                reasons.gate_texts_chunk(
                    self.client, self.graph, self.by_id[cid], self.glossary,
                    self.topic, feedback="\n".join(dict.fromkeys(fb)) or None,
                    only=only), {}))

    def regen_constituents(self, fb_by_whole):
        """Regenerate EVERY part text of each listed whole (whole id ->
        feedback lines), one call per whole, the problems quoted back."""
        for t, fb in fb_by_whole.items():
            if t not in self.owner:
                continue
            keys = {(s, t) for s in self.parts_of.get(t, ())}
            self.constituent_texts.update(self.try_(
                f"constituent text regen for {t}",
                lambda t=t, fb=fb, keys=keys: reasons.constituent_texts_chunk(
                    self.client, self.graph, self.by_id[self.owner[t]],
                    self.glossary, self.topic,
                    feedback="\n".join(dict.fromkeys(fb)) or None,
                    only=keys), {}))

    def constituent_snapshot(self, t):
        """The whole `t`'s current part texts ({part: text}), or None."""
        snap = {s: self.constituent_texts[(s, t)]
                for s in self.parts_of.get(t, ())
                if (s, t) in self.constituent_texts}
        return snap or None

    # ── the repair router ───────────────────────────────────────────────
    def _apply(self, items, since=None):
        """Route feedback to its repair channel, then rebuild the
        dependents of every rewritten proposition. `items` is an iterable
        of ((group, ident), feedback lines); `since` is the glossary
        snapshot the "rewritten" diff is taken against (default: now —
        pass the round's opening snapshot when reverts preceded the call).

        Propositions are rewritten first (targeted re-annotation + dedup).
        Then, for every proposition that changed: the relation of each of
        its edges is regenerated (the flagged relations join that wave
        with their feedback), its blurb and observation are rewritten for
        the current text, and every gate text naming it is regenerated, as
        are all the part texts of every definition it takes part in
        (constituent items are keyed and regenerated per whole).
        Returns the per-channel record for the report."""
        fb = {g: defaultdict(list) for g in _ITEM_GROUPS}
        only = {g: defaultdict(set) for g in _ITEM_GROUPS}
        for (group, ident), fb_lines in items:
            if group == "reason":
                cid = self.owner[self.narr[ident]]
            elif group == "gate_text":
                cid = self.owner[ident[0]]
            elif group == "constituent":
                cid = ident               # regenerated per whole
            else:
                cid = self.owner[ident]
            only[group][cid].add(ident)
            fb[group][cid].extend(fb_lines)
        before = since if since is not None else dict(self.glossary)
        if fb["prop"]:
            self.repair_chunks({cid: "\n".join(dict.fromkeys(v))
                                for cid, v in fb["prop"].items()},
                               dict(only["prop"]))
        changed = {nid for nid, p in self.glossary.items()
                   if before.get(nid) != p}
        # dependents of rewritten propositions
        for s, t in list(self.relations):
            if s in changed or t in changed:
                cid = self.owner[self.narr[(s, t)]]
                fb["reason"].setdefault(cid, [])
                only["reason"][cid].add((s, t))
        for nid in changed:
            if nid not in self.owner:
                continue
            if nid in self.blurbs:
                only["blurb"][self.owner[nid]].add(nid)
                fb["blurb"][self.owner[nid]].append(
                    f"- the claim for {nid} was rewritten; write a fresh "
                    f"blurb for its current text")
            if nid in self.evidence_texts:
                only["evidence"][self.owner[nid]].add(nid)
                fb["evidence"][self.owner[nid]].append(
                    f"- the claim for {nid} was rewritten; write a fresh "
                    f"observation for its current text")
        for key in list(self.gate_texts):
            if any(n in changed for n in key) and key[0] in self.owner:
                only["gate_text"][self.owner[key[0]]].add(key)
                fb["gate_text"].setdefault(self.owner[key[0]], [])
        for s, t in list(self.constituent_texts):
            if (s in changed or t in changed) and t in self.owner:
                only["constituent"][t].add(t)
                fb["constituent"].setdefault(t, [])
        if fb["reason"]:
            self.regen_reasons(fb["reason"], only["reason"])
        if fb["blurb"]:
            self.regen_blurbs(fb["blurb"], only["blurb"])
        if fb["evidence"]:
            self.regen_evidence(fb["evidence"], only["evidence"])
        if fb["gate_text"]:
            self.regen_gate_texts(fb["gate_text"], only["gate_text"])
        if fb["constituent"]:
            self.regen_constituents(fb["constituent"])
        return {"changed": changed,
                "reannotated_chunks": sorted(fb["prop"]),
                "reason_regen_chunks": sorted(fb["reason"]),
                "blurb_regen_chunks": sorted(fb["blurb"]),
                "evidence_regen_chunks": sorted(fb["evidence"]),
                "gate_text_regen_chunks": sorted(fb["gate_text"]),
                "constituent_regen_wholes": sorted(fb["constituent"])}

    def _items(self, routed):
        """Group routed (key, kind, line) triples into (key, lines), and
        remember each main-pass finding (`main_flags`: per item, its text
        before the first repair and one line per violation kind) — the
        healing ratchet starts from it, so a healing repair sees what the
        main pass already fixed and a trade back is caught."""
        out = {}
        for key, kind, line in routed:
            out.setdefault(key, []).append(line)
            rec = self.main_flags.setdefault(
                key, {"baseline": self.text_of(key), "notes": {}})
            rec["notes"].setdefault(kind, line)
        return list(out.items())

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
        error marks nothing. `passed_only` (a main pass's FIRST judgment)
        leaves failed items unmarked, so a crash between a failure and its
        repair cannot resume past it; the recheck after the repair marks
        them. Every call persists the checkpoint: a resume then re-judges
        only what is not signed off against its current text."""
        skip = {gate.fkey(f) for f in fails if f.get("kind") == "gate_error"}
        if passed_only:        # an advisory flag counts as judged
            skip |= {gate.fkey(f) for f in fails if not f.get("advisory")}
        for k in keys:
            if k not in skip:
                self.judged[gate.name][k] = gate.fp(self, k, gl)
        self.checkpoint(f"judged:{gate.name}")

    # ── the main-pass flow: judge, repair, re-judge, report ─────────────
    def run_gate(self, gate):
        if not self.gates or not gate.enabled(self):
            return
        self.ctx(gate.ctx)
        # None on a fresh run (the gate decides its own universe); on a
        # resume, the items not yet judged against their current text
        only = (self.uncovered(gate, self.glossary)
                if self.judged[gate.name] else None)
        cl = self.jc if gate.judge else self.client
        if gate.judge:
            self._setctx_judge(gate.ctx)
        ks, fails = gate.run(self, cl, self.glossary, only,
                             self.prime_once(gate.name))
        n = len(ks)
        self.mark_judged(gate, ks, fails, self.glossary, passed_only=True)
        fails, errs = _split_gate_errors(fails)
        fails, adv = _split_advisory(fails) if gate.advisory else (fails, [])
        rem = []
        if fails:
            self._apply(self._items(x for f in fails for x in gate.route(self, f)))
            # re-judge the failed items and whatever the repair touched
            retry = ({gate.fkey(f) for f in fails}
                     | self.uncovered(gate, self.glossary))
            ks2, rem = gate.run(self, cl, self.glossary, retry,
                                self.prime_once(gate.name))
            self.mark_judged(gate, ks2, rem, self.glossary)
            rem, errs2 = _split_gate_errors(rem)
            errs += errs2
            if gate.advisory:
                rem, adv2 = _split_advisory(rem)
                adv += adv2
        entry = {"checked": n, "failures": fails, "remaining": rem,
                 "gate_errors": errs}
        if gate.advisory:
            entry["advisory"] = adv
        self.report[gate.report_key] = entry
        self.lines.append(
            f"{gate.title}: {n} {gate.noun}, {len(fails)} flagged, "
            + (f"{len(adv)} advisory, " if gate.advisory else "")
            + f"{len(rem)} remaining, {len(errs)} judge-errors"
            + (" (separate judge)" if gate.judge and self.jc is not self.client
               else ""))

    # ── step 1: the deterministic validators ────────────────────────────
    def step_deterministic(self):
        self.ctx("decorate:1-deterministic")
        gl0 = dict(self.glossary)
        found = {det.name: det.check(self, gl0) for det in STEP1_DETS}
        warns = {det.name: det.warnings(self, gl0)
                 for det in STEP1_DETS if det.warnings}
        rem = {name: [] for name in found}
        if any(found.values()):
            self._apply(self._items(x for det in STEP1_DETS
                                    for f in found[det.name]
                                    for x in det.route(self, f)))
            rem = {det.name: det.check(self, self.glossary) for det in STEP1_DETS}
        for det in STEP1_DETS:
            n, fails = det.count(self, gl0), found[det.name]
            entry = {"checked": n, "failures": fails, "remaining": rem[det.name]}
            if det.name in warns:
                entry["warnings"] = warns[det.name]
            self.report[det.name] = entry
            self.lines.append(
                f"{det.title}: {n} {det.noun}, {len(fails)} flagged"
                + (f" ({len(warns[det.name])} warning(s))"
                   if det.name in warns else "")
                + f", {len(rem[det.name])} remaining after repair")

    # ── step 3: generate relations, blurbs, evidence / gate / part text ──
    def generate(self):
        self.ctx("decorate:3-reasons")
        if not self.fuzzy:
            self.lines.append("mode: NON-FUZZY — reasons/blurbs and their gates "
                              "skipped (gold ships template-only fuzzy)")
            self.checkpoint("post-generation")
            return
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
        todo = {}
        for c in self.chunks:
            cown = set(c["own"])
            missing = {k for k in self.emap
                       if self.narr[k] in cown} - set(self.relations)
            if missing:
                todo[c["id"]] = missing
        cb3 = self.case_block()
        res = _parallel({cid: (lambda cid=cid, ks=ks: self.try_(
            f"edge reasons for {cid}",
            lambda: reasons.edge_reasons_chunk(
                self.client, self.graph, self.by_id[cid], gl, self.topic,
                only=ks, case_block=cb3),
            {})) for cid, ks in todo.items()}, self.workers,
            prime=self.prime_once("reasons"))
        for cid, d in res.items():
            self.relations.update(self.framed(d, f"edge reasons for {cid}"))
        unre = self.unreasoned()
        self.report["unreasoned_edges"] = [f"{s}->{t}" for s, t in unre]
        self.lines.append(f"edge reasons: {len(self.relations)} causal edges"
                          + (f" ({len(unre)} unreasoned after per-edge retry)"
                             if unre else ""))
        self._generate_blurbs()
        if self.is_cg:
            self._generate_cg_texts()
        self.checkpoint("post-generation")

    def _generate_blurbs(self):
        internal = reasons.internal_ids(self.graph)
        node_of = {n["id"]: n for n in self.graph["nodes"]}

        # resume: only nodes still missing a blurb are generated — a
        # partially-covered chunk keeps its checkpoint-preserved blurbs
        # (they join the used-source context) instead of being overwritten
        def missing(c):
            return {nid for nid in c["own"]
                    if reasons.blurb_eligible(node_of[nid])
                    and nid not in self.blurbs}
        bchunks = [c for c in self.chunks if missing(c)]
        if getattr(self.client, "batched", False):
            # batch mode: one batch for all chunks. Forgoes the accumulated
            # cross-chunk used-sources list (which forces serial generation
            # and would cost one batch round trip PER CHUNK); within-chunk
            # source variety and the variety net still apply.
            res = _parallel({c["id"]: (lambda c=c, m=missing(c): self.try_(
                f"prior blurbs for {c['id']}",
                lambda: reasons.blurbs_chunk(
                    self.client, self.graph, c, self.glossary, self.topic,
                    internal=internal,
                    used=list(self.blurbs.values()) or None, only=m),
                {})) for c in bchunks}, self.workers)
            for d in res.values():
                self.blurbs.update(d)
        else:
            used = list(self.blurbs.values())  # preloaded blurbs count too
            for c in bchunks:            # serial: accumulate used sources
                d = self.try_(f"prior blurbs for {c['id']}",
                              lambda c=c: reasons.blurbs_chunk(
                                  self.client, self.graph, c, self.glossary,
                                  self.topic, internal=internal, used=used,
                                  only=missing(c)), {})
                self.blurbs.update(d)
                used.extend(d.values())
        self.lines.append(f"prior blurbs: {len(self.blurbs)} nodes"
                          + (f" ({len(self.chunks) - len(bchunks)} chunk(s) preloaded)"
                             if len(bchunks) < len(self.chunks) else ""))

    def _generate_cg_texts(self):
        """Evidence text (serial: observations join the used list), gate
        text, constituent text — a resume preloads the checkpointed texts
        and generates only what is missing."""
        self.ctx("decorate:3c-evidence")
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
        for c in self.chunks:
            miss = {nid for nid in c["own"]
                    if nid in ev_ids and nid not in self.evidence_texts}
            if not miss:
                continue
            d = self.try_(f"evidence text for {c['id']}",
                          lambda c=c, m=miss: reasons.evidence_chunk(
                              self.client, graph, c, gl, self.topic,
                              used=self.used_reports(), only=m), {})
            self.evidence_texts.update(d)
        self.lines.append(f"evidence text: {len(self.evidence_texts)} of "
                          f"{len(ev_ids)} evidence nodes"
                          + (f" ({n_pre} text(s) preloaded)" if n_pre else ""))
        gmiss = {k for k in self.gate_keys if k not in self.gate_texts}
        if gmiss:
            res = _parallel({c["id"]: (lambda c=c: self.try_(
                f"gate text for {c['id']}",
                lambda: reasons.gate_texts_chunk(self.client, graph, c, gl,
                                                 self.topic, only=gmiss), {}))
                for c in self.chunks if any(k[0] in c["own"] for k in gmiss)},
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
                lambda: reasons.constituent_texts_chunk(
                    self.client, graph, self.by_id[self.owner[t]], gl,
                    self.topic, only={k for k in cmiss if k[1] == t}), {}))
                for t in sorted({k[1] for k in cmiss}) if t in self.owner},
                self.workers)
            for d in res.values():
                self.constituent_texts.update(d)
        if conj_keys:
            self.lines.append(f"constituent text: {len(self.constituent_texts)} "
                              f"of {len(conj_keys)} parts")

    # ── step 3b: the blurb source-variety net ───────────────────────────
    def step_blurb_variety(self):
        """Runs like the other deterministic checks: always (gates or
        not), zero judge calls. On a collision the less-bound entry
        regenerates with the collision quoted; the other keeps its text."""
        if not (self.fuzzy and (self.blurbs or self.evidence_texts)):
            return
        det = BLURB_VARIETY
        self.ctx("decorate:3b-blurb-variety")
        fails, warns = det.check(self, self.glossary), det.warnings(self, self.glossary)
        rem = []
        if fails:
            self._apply(self._items(x for f in fails for x in det.route(self, f)))
            rem = det.check(self, self.glossary)
        n = det.count(self, self.glossary)
        self.report[det.name] = {"checked": n, "failures": fails,
                                 "warnings": warns, "remaining": rem}
        self.lines.append(f"{det.title}: {len(self.blurbs)} blurbs"
                          + (f" + {len(self.evidence_texts)} observations"
                             if self.evidence_texts else "")
                          + f", {len(fails)} collision(s), {len(warns)} "
                          f"warning(s), {len(rem)} remaining")

    # ── step 3a: the inference-language screen ──────────────────────────
    def step_inference_screen(self):
        """Zero judge calls, runs whether or not gates are on: relations
        whose clauses argue from the cause to the outcome regenerate with
        the phrases quoted (before the edge gate judges them)."""
        if not (self.fuzzy and self.relations):
            return
        det = INFERENCE_SCREEN
        self.ctx("decorate:3a-inference-screen")
        fails = det.check(self, self.glossary)
        rem = []
        if fails:
            self._apply(self._items(x for f in fails for x in det.route(self, f)))
            rem = det.check(self, self.glossary)
        n = det.count(self, self.glossary)
        self.report[det.name] = {"checked": n, "failures": fails,
                                 "remaining": rem}
        self.lines.append(f"{det.title}: {n} {det.noun}, {len(fails)} "
                          f"flagged, {len(rem)} remaining after repair")

    # ── step 3a': the reserved band-word screen ─────────────────────────
    def step_band_screen(self):
        """Zero judge calls, gates or not: a text that uses another band's
        reserved word regenerates with the words quoted and its own band
        named (before the gates judge it); survivors reach verification
        and healing."""
        if not (self.fuzzy and (self.relations or self.blurbs
                                or self.evidence_texts or self.gate_texts)):
            return
        det = BAND_SCREEN
        self.ctx("decorate:3a-band-screen")
        fails = det.check(self, self.glossary)
        rem = []
        if fails:
            self._apply(self._items(x for f in fails for x in det.route(self, f)))
            rem = det.check(self, self.glossary)
        n = det.count(self, self.glossary)
        self.report[det.name] = {"checked": n, "failures": fails,
                                 "remaining": rem}
        self.lines.append(f"{det.title}: {n} {det.noun}, {len(fails)} "
                          f"flagged, {len(rem)} remaining after repair")

    # ── step 3a'': the necessity-word screen ────────────────────────────
    def step_necessity_screen(self):
        """Zero calls: near-certainty wording under a faint-to-moderate
        factor; failures regenerate their text like the band-word screen
        (warnings only when `qc.NECESSITY_BLOCKING` is turned off)."""
        if not (self.fuzzy and (self.relations or self.gate_texts
                                or self.evidence_texts)):
            return
        det = NECESSITY_SCREEN
        self.ctx("decorate:3a-necessity-screen")
        fails, warns = det.check(self, self.glossary), det.warnings(self, self.glossary)
        rem = []
        if fails:
            self._apply(self._items(x for f in fails for x in det.route(self, f)))
            rem = det.check(self, self.glossary)
        n = det.count(self, self.glossary)
        self.report[det.name] = {"checked": n, "failures": fails,
                                 "warnings": warns, "remaining": rem}
        self.lines.append(f"{det.title}: {n} {det.noun}, {len(fails)} "
                          f"flagged, {len(warns)} warning(s), {len(rem)} "
                          f"remaining")

    # ── step 3e: the entity register ────────────────────────────────────
    def step_entity_register(self):
        """One extraction call over the written texts; a source behind two
        reports regenerates the less-bound report(s), then the register is
        rebuilt to re-check. Name, place and strand findings are reported
        as warnings; cross-strand things become cluster-gate hints."""
        if not (self.fuzzy and self.evidence_texts):
            return
        self.ctx("decorate:3e-entity-register")
        self.refresh_register()
        det = ENTITY_SOURCES
        fails = det.check(self, self.glossary)
        rem = []
        if fails:
            self._apply(self._items(x for f in fails for x in det.route(self, f)))
            self.refresh_register()
            rem = det.check(self, self.glossary)
        warns = ENTITY_NAMES.warnings(self, self.glossary)
        n = len(self.entity_register.entities) if self.entity_register else 0
        self.report[det.name] = {"checked": len(self.evidence_texts),
                                 "failures": fails, "remaining": rem}
        self.report[ENTITY_NAMES.name] = {"checked": n, "failures": [],
                                          "warnings": warns, "remaining": []}
        self.lines.append(f"entity register: {n} shared thing(s); "
                          f"{len(fails)} source(s) behind several reports, "
                          f"{len(rem)} remaining; {len(warns)} name/strand "
                          f"warning(s)")

    # ── step 3f: prose warnings (zero calls) ────────────────────────────
    def step_prose_warnings(self):
        """Model vocabulary and repeated endings, reported as warnings."""
        if not self.fuzzy:
            return
        warns = PROSE_WARNINGS.warnings(self, self.glossary)
        self.report[PROSE_WARNINGS.name] = {
            "checked": PROSE_WARNINGS.count(self, self.glossary),
            "failures": [], "warnings": warns, "remaining": []}
        self.lines.append(f"prose warnings: {len(warns)} (model vocabulary, "
                          f"repeated endings)")

    # ── step 3d: observations vs their own claims (zero calls) ──────────
    def step_observation_overlap(self):
        """The observation-overlap screen, run like the blurb variety net:
        a failing observation regenerates with the shared wording quoted,
        then the screen re-checks; warnings are reported only."""
        if not (self.fuzzy and self.evidence_texts):
            return
        det = OBSERVATION_OVERLAP
        self.ctx("decorate:3d-observation-overlap")
        fails, warns = det.check(self, self.glossary), det.warnings(self, self.glossary)
        rem = []
        if fails:
            self._apply(self._items(x for f in fails for x in det.route(self, f)))
            rem = det.check(self, self.glossary)
        n = det.count(self, self.glossary)
        self.report[det.name] = {"checked": n, "failures": fails,
                                 "warnings": warns, "remaining": rem}
        self.lines.append(f"{det.title}: {n} {det.noun}, {len(fails)} "
                          f"flagged, {len(warns)} warning(s), {len(rem)} "
                          f"remaining")

    # ── step 3c: the constituent atomicity screen ───────────────────────
    def step_constituent_screen(self):
        """Zero calls, gates or not: a part text that points at its whole's
        other parts regenerates that whole's texts once with the leak
        quoted; survivors reach verification and healing."""
        if not (self.fuzzy and self.constituent_texts):
            return
        det = CONSTITUENT_SCREEN
        self.ctx("decorate:3c-constituent-screen")
        fails, rem = det.check(self, self.glossary), []
        if fails:
            self._apply(self._items(x for f in fails for x in det.route(self, f)))
            rem = det.check(self, self.glossary)
        n = det.count(self, self.glossary)
        self.report[det.name] = {"checked": n, "failures": fails,
                                 "remaining": rem}
        self.lines.append(f"{det.title}: {n} {det.noun}, {len(fails)} "
                          f"flagged, {len(rem)} remaining after repair")

    # ── verification: measure the final text ────────────────────────────
    def verification(self, g_seen, b_seen, label, prev=None):
        """One measurement pass: re-judge anything not currently known-good.
        Same-gate re-checks only prove a repair satisfied the gate that
        demanded it; a repair made after a check has run is otherwise never
        re-examined by that check. This sweep re-measures: the free
        deterministic validators over the full final text, plus for every
        gate a scoped re-judgment of each item whose CURRENT text carries no
        successful judgment (its fingerprint covers every text the judgment
        depends on, so a changed endpoint, a regenerated relation or an
        errored call all surface here) and of every item the previous pass
        left flagged (`prev`: gate residuals, or the prior sweep's
        failures) — a claim of health must rest on a judgment of the
        current text. `g_seen` / `b_seen` are the glossary / blurb states
        the gates last signed off on (reported as what changed). Returns
        (ver dict, current glossary)."""
        self.ctx(label)
        prev = prev or {}
        gl = self.glossary_now()
        # the register is re-read from the CURRENT text before its rules run
        self.refresh_register(gl)
        ver = {det.name: det.check(self, gl) for det in DETS}
        ver["changed_propositions"] = sorted(
            nid for nid, p in gl.items() if g_seen.get(nid) != p)
        ver["changed_blurbs"] = sorted(
            nid for nid, b in self.blurbs.items() if b_seen.get(nid) != b)
        if self.gates:
            coverage = {}
            for gate in GATES:
                universe = gate.universe(self, gl)
                prev_keys = {gate.fkey(f) for f in
                             prev.get(gate.recheck_key, {}).get("failures", [])}
                keys = (prev_keys & universe) | self.uncovered(gate, gl, universe)
                if keys:
                    cl = self.jc if gate.judge else self.client
                    if gate.judge:
                        self._setctx_judge(label)
                    ks, fails = gate.run(self, cl, gl, keys,
                                         self.prime_once(gate.name))
                    self.mark_judged(gate, ks, fails, gl)
                    fails, errs = _split_gate_errors(fails)
                    entry = {"checked": len(ks), "failures": fails,
                             "gate_errors": errs}
                    if gate.advisory:
                        entry["failures"], entry["advisory"] = _split_advisory(fails)
                    ver[gate.recheck_key] = entry
                # final-text coverage: an item is covered iff its CURRENT
                # text carries a successful judgment
                coverage[gate.report_key] = {
                    "items": len(universe),
                    "unjudged_final": sorted(
                        f"{k[0]}->{k[1]}" if isinstance(k, tuple) else k
                        for k in self.uncovered(gate, gl, universe))}
            ver["coverage"] = coverage
        return ver, gl

    @staticmethod
    def issue_count(ver):
        return (sum(len(ver[det.name]) for det in DETS)
                + sum(len(ver.get(g.recheck_key, {}).get("failures", []))
                      for g in GATES))

    # ── healing rounds: repair what verification found ──────────────────
    def heal(self, rnd, ver, ratchet):
        """One healing round over the findings of `ver`. Returns the new
        verification (or None when the round halted: every remaining
        finding is parked, nothing reverted, nothing left to generate)."""
        self.ctx(f"heal:{rnd}")
        u_round = self.usage()
        g_seen, b_seen = dict(self.glossary), dict(self.blurbs)
        rel_seen = dict(self.relations)
        con_seen = dict(self.constituent_texts)
        # this round's findings as (item key, kind, crafted line)
        flagged = [x for det in DETS for f in ver[det.name]
                   for x in det.route(self, f)]
        flagged += [x for g in GATES
                    for f in ver.get(g.recheck_key, {}).get("failures", [])
                    for x in g.route(self, f)]
        cur = {g: (lambda i, g=g: self.text_of((g, i)))
               for g in ("prop", "reason", "blurb", "evidence", "gate_text",
                         "constituent")}
        # ratchet: accumulate feedback per item; revert text when a repair
        # traded one violation kind for a new one. A parked item whose text
        # changed through some OTHER repair gets a fresh start first.
        keys = {k for k, _, _ in flagged}
        for key in keys:
            ratchet.maybe_unpark(key, cur[key[0]](key[1]))
        ratchet.begin_round(keys)
        reverted = []
        for key, kind, line in flagged:
            if ratchet.observe(key, kind, line, cur[key[0]](key[1])):
                base = ratchet.baseline(key)
                if base is None:
                    continue
                reverted.append(key)
                self._set_text(key, base)
        if any(k[0] == "prop" for k in reverted):
            self.glossary = self.glossary_now()
        # route each item's ACCUMULATED feedback — unless the item PARKS:
        # every kind it is flagged with this round has already burned
        # PARK_AFTER repairs without clearing
        kinds_by_key = defaultdict(set)
        for key, kind, _ in flagged:
            kinds_by_key[key].add(kind)
        routed, parked_now = [], []
        for key in dict.fromkeys(k for k, _, _ in flagged):
            was_parked = ratchet.is_parked(key)
            if ratchet.route_or_park(key, kinds_by_key[key], cur[key[0]](key[1])):
                routed.append((key, ratchet.feedback(key)))
            elif not was_parked:
                parked_now.append(key)
        if not routed and not reverted and not self.unreasoned():
            # nothing left to do: stop burning verify rounds on frozen text
            self.report.setdefault("healing_rounds", []).append({
                "round": rnd, "halted": "all remaining findings parked",
                "parked": sorted(pkey(k) for k in parked_now)})
            return None
        rec = self._apply(routed, since=g_seen)
        # retry GENERATION for edges that still have no relation at all (a
        # failed initial chunk call, or pairs the per-edge retry dropped) —
        # fresh relations are re-judged by this round's verification like
        # any other regenerated pair
        gen_missing = defaultdict(set)
        for s, t in self.unreasoned():
            gen_missing[self.owner[self.narr[(s, t)]]].add((s, t))
        self.regen_reasons({cid: [] for cid in gen_missing}, gen_missing,
                           desc=f"edge-reason gen (round {rnd})")
        changed = rec.pop("changed")
        # full before/after diff of everything this round touched — enough
        # to reconstruct exactly what a lower --qc-rounds run would have
        # shipped, and to study whether healing helped
        self.report.setdefault("healing_rounds", []).append({
            "round": rnd, **rec,
            "reason_gen_chunks": sorted(gen_missing),
            "reverted": sorted(pkey(k) for k in reverted),
            "parked": sorted(pkey(k) for k in parked_now),
            "propositions": {nid: {"before": g_seen.get(nid),
                                   "after": self.glossary[nid]}
                             for nid in sorted(changed)},
            "reasons": {f"{s}->{t}": {"before": rel_seen.get((s, t)), "after": r}
                        for (s, t), r in sorted(self.relations.items())
                        if rel_seen.get((s, t)) != r},
            "blurbs": {nid: {"before": b_seen.get(nid), "after": b}
                       for nid, b in sorted(self.blurbs.items())
                       if b_seen.get(nid) != b},
            "constituents": {f"{s}->{t}": {"before": con_seen.get((s, t)),
                                           "after": c}
                             for (s, t), c in sorted(self.constituent_texts.items())
                             if con_seen.get((s, t)) != c}})
        ver, self.glossary = self.verification(g_seen, b_seen, f"verify:{rnd}",
                                               prev=ver)
        self.checkpoint(f"post-heal-{rnd}")
        d_round = self.delta(u_round, self.usage())
        self.report["healing_rounds"][-1]["usage"] = d_round
        self.lines.append(
            f"qc round {rnd}: repaired {len(rec['reannotated_chunks'])} "
            f"chunk(s), regenerated reasons in {len(rec['reason_regen_chunks'])} "
            f"and blurbs in {len(rec['blurb_regen_chunks'])}"
            + (f", evidence in {len(rec['evidence_regen_chunks'])}, gate text "
               f"in {len(rec['gate_text_regen_chunks'])}, constituent text "
               f"for {len(rec['constituent_regen_wholes'])} whole(s)"
               if self.is_cg else "")
            + (f", reverted {len(reverted)} traded rewrite(s)" if reverted else "")
            + f" — {self.issue_count(ver)} issue(s) remain "
            f"(${d_round['cost']:.4f}, {d_round['calls']} calls)")
        return ver

    def _set_text(self, key, text):
        group, ident = key
        if group == "prop":
            for p in self.annotations[self.owner[ident]].propositions:
                if p.node_id == ident:
                    p.proposition = text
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


def decorate(client, graph, chunks, topic, hyp_id, annotations, reannotate,
             workers, *, gates, qc_rounds=3, judge_client=None,
             preload=None, ckpt=None, fuzzy=True, extras_out=None):
    """Stage 3 (see the module docstring): the deterministic validators,
    the blind QC gates, the generated text families and the single-retry
    repair loop, then the verification sweep and `qc_rounds - 1` healing
    rounds (verify -> heal -> re-verify, each round re-checking only what
    its repairs touched — cost scales with defect count, not graph size).

    `judge_client` (optional) is a SEPARATE, typically stronger client for
    the restatement gate only. `fuzzy=False` runs the NON-FUZZY pipeline:
    the proposition core only (deterministic checks, the node gates, their
    repairs and healing), with no generated text and none of its gates.

    Mutates `annotations` in place when repairs re-annotate chunks. Returns
    (glossary, blurbs, relations, report, reporter_lines)."""
    d = Decoration(client, graph, chunks, topic, hyp_id, annotations,
                   reannotate, workers, gates=gates, judge_client=judge_client,
                   preload=preload, ckpt=ckpt, fuzzy=fuzzy)
    u0 = d.usage()
    d.step_deterministic()
    for gate in NODE_GATES:
        d.run_gate(gate)
    u_after_node_qc = d.usage()
    # the glossary state every node-text check has now signed off on — the
    # verification sweep reports the final text's changes against it
    g_signed = dict(d.glossary)
    d.generate()
    u_after_reasons = d.usage()
    d.step_inference_screen()
    d.step_band_screen()
    d.step_necessity_screen()
    d.step_entity_register()
    d.step_prose_warnings()
    d.step_blurb_variety()
    d.step_observation_overlap()
    d.step_constituent_screen()
    for gate in TEXT_GATES:
        d.run_gate(gate)
    d.checkpoint("post-gates")

    # the main gates' RESIDUALS seed the sweep: every still-flagged item
    # gets one independent re-judgment, and healing rounds can target it
    prev0 = {g.recheck_key: {"failures":
                             d.report.get(g.report_key, {}).get("remaining", [])}
             for g in GATES}
    ver, d.glossary = d.verification(g_signed, dict(d.blurbs),
                                     "verify:1", prev=prev0)
    ver_history = [{"round": 1, **ver}]
    d.lines.append(f"verification sweep: "
                   f"{len(ver['changed_propositions'])} proposition(s) and "
                   f"{len(ver['changed_blurbs'])} blurb(s) changed after "
                   f"sign-off, {d.issue_count(ver)} issue(s) on final text")
    # the ratchet starts from the main pass's findings: a healing repair
    # carries every violation the item was already repaired for, and a
    # repair that trades back into one of them reverts to the original
    ratchet = Ratchet(seed=d.main_flags)
    rounds_run = 1
    for rnd in range(2, max(1, qc_rounds) + 1):
        # unreasoned edges count as healable work: even with a clean
        # verification, a round runs to retry their generation
        if not gates or (d.issue_count(ver) == 0 and not d.unreasoned()):
            break
        nxt = d.heal(rnd, ver, ratchet)
        if nxt is None:
            break
        rounds_run, ver = rnd, nxt
        ver_history.append({"round": rnd, **ver})

    report, lines = d.report, d.lines
    if fuzzy:   # healing rounds may have filled some in
        report["unreasoned_edges"] = [f"{s}->{t}" for s, t in d.unreasoned()]
    parked = ratchet.parked_summary()
    if parked:
        report["parked_residuals"] = [{**p, "item": pkey(p["item"])}
                                      for p in parked]
        lines.append(f"parked residuals: {len(parked)} item(s) shipped after "
                     f"{Ratchet.PARK_AFTER} failed same-kind repair(s): "
                     + ", ".join(pkey(p["item"]) for p in parked))
    report["verification"] = ver
    if len(ver_history) > 1:
        # per-round history: ver_history[0] is exactly what a --qc-rounds 1
        # run would have reported as its final verification
        report["verification_rounds"] = ver_history
    if qc_rounds > 1:
        report["qc_rounds"] = {"requested": qc_rounds, "run": rounds_run}

    # decoration spend, by phase (persisted in qc_report.json)
    u_end = d.usage()
    d_node = d.delta(u0, u_after_node_qc)          # validators + node gates
    d_gen = d.delta(u_after_node_qc, u_after_reasons)
    d_gate = d.delta(u_after_reasons, u_end)       # text gates + repairs + healing
    if d.gen_errors:
        report["generation_errors"] = d.gen_errors
    report["usage"] = {"node_text_qc": d_node, "reasons": d_gen,
                       "reason_gates": d_gate,
                       "decoration_total": d.delta(u0, u_end)}
    if d.jc is not client:
        # the separate restatement judge's spend (not in the deltas above,
        # which track the main client only)
        ju = d.jc.usage_total()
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
    d.checkpoint("decorated")
    if extras_out is not None:
        extras_out.update({"evidence_texts": dict(d.evidence_texts),
                           "gate_texts": dict(d.gate_texts),
                           "constituent_texts": dict(d.constituent_texts)})
    return d.glossary, d.blurbs, d.relations, report, lines


def structure_qc_report(report):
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
    final = {k: last.get(k, []) for k in QC_DET}
    for g in GATES:
        rc = last.get(g.recheck_key) or {}
        final[g.report_key] = {"remaining": rc.get("failures", []),
                               "gate_errors": rc.get("gate_errors", [])}
        if "advisory" in rc:
            final[g.report_key]["advisory"] = rc["advisory"]
    for k in ("coverage", "changed_propositions", "changed_blurbs"):
        if k in last:
            final[k] = last[k]
    for k in ("unreasoned_edges", "parked_residuals"):
        if k in report:
            final[k] = report[k]
    final["issues"] = (sum(len(final[k]) for k in QC_DET)
                       + sum(len(final[g]["remaining"]) for g in QC_GATES))
    out = {"final": final}
    p1 = {k: report[k] for k in (*QC_DET, *QC_GATES) if k in report}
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
    for k in QC_META:
        if k in report:
            out[k] = report[k]
    return out
