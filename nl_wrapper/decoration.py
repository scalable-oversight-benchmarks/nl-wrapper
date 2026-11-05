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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import annotate, causal_graph, edit_plan, gating, reasons, slots, strands, structure
from . import calibration as C
from . import qc as qc_checks
from .client import warm_wait
from .util import pmap as _parallel
from .util import trunc as _trunc

# ── glossary primitives (shared with the annotation stage) ──────────────────

def _norm(s):
    return " ".join(s.lower().split())


def point(phase, event):
    """A check phase's checkpoint label — a run's start / end point
    (docs/master-config-plan.md §6): `stage2.claims.round2` after round 2's
    repairs, `stage2.claims.end` when the claims are frozen; the text
    phase's end is stage 2's end, `stage2.end`."""
    if event == "end":
        return "stage2.end" if phase == "texts" else f"stage2.{phase}.end"
    return f"stage2.{phase}.round{event}"


def build_glossary(annotations, topic, hyp_id):
    """{claim: its text}: the written claims (`annotations`, {nid: text})
    and the hypothesis, which is fixed input."""
    g = dict(annotations)
    g[hyp_id] = topic.hypothesis
    return g


def duplicate_claims(glossary, order, skip=()):
    """Claims whose prose is identical (whitespace and case aside) to an
    EARLIER claim in `order` (the annotation order): identical prose is
    unrecoverable for a reader. Zero calls — annotation and repair already
    refuse an exact duplicate at write time, so this is the backstop the
    claim screens run every round. Returns failure dicts naming the later
    claim and the earlier one it repeats."""
    seen, out = {}, []
    for nid in order:
        if nid in skip or nid not in glossary:
            continue
        k = _norm(str(glossary[nid]))
        if k in seen:
            out.append({"check": "duplicate", "node": nid, "same_as": seen[k],
                        "text": glossary[nid]})
        else:
            seen[k] = nid
    return out


# ── cross-round repair memory ───────────────────────────────────────────────

class Ratchet:
    """Repair memory within one QC phase (claims, or texts).

    Per flagged item — a proposition ("prop", node_id), a reason pair
    ("reason", (source, target)), a blurb ("blurb", node_id), an
    observation ("evidence", node_id), a gate text ("gate_text", key) or a
    whole's constituent texts ("constituent", whole_id; its text is the
    {part: text} snapshot) — it remembers the text before its first repair
    and accumulates one crafted feedback line per DISTINCT violation kind.
    Feedback is never replaced round to round, only extended: a repair that
    trades one violation for a NEW kind gets the standing text REVERTED to
    the original, and the next repair carries EVERY violation seen so far,
    so the writer must fix them all at once instead of oscillating. An item
    a later judgment stops flagging is healed and forgotten. A phase's
    round cap (--qc-rounds) is the parking rule: what is still flagged
    after its last round ships as a residual.

    Pair kinds ("pair:<partner>", and the isolation route's
    "isolation:<partner>") name their partner, but the judges re-read every
    pair each pass, so the partner set shifts on its own: a flag on a new
    partner is no trade (one family per claim), and only this round's pair
    lines are fed back — a partner no longer flagged is healed, and its line
    quotes words the claim may no longer hold."""

    def __init__(self):
        # key -> {"baseline": text, "notes": {kind: line}, "now": {kinds}}
        self._items = {}

    def dump(self):
        """The memory as JSON-able rows, for a phase's checkpoint."""
        return [[k[0], list(k[1]) if isinstance(k[1], tuple) else k[1],
                 v["baseline"], v["notes"], sorted(v.get("now") or ()),
                 bool(v.get("reverted"))]
                for k, v in self._items.items()]

    def load(self, rows):
        for g, i, base, notes, now, reverted in rows or ():
            key = (g, tuple(i) if isinstance(i, list) else i)
            self._items[key] = {"baseline": base, "notes": dict(notes), "now": set(now),
                                "reverted": reverted}

    #: the families whose partner set shifts pass to pass
    VOLATILE = ("pair", "isolation")

    @classmethod
    def family(cls, kind):
        head = kind.split(":", 1)[0]
        return "pair" if head in cls.VOLATILE and ":" in kind else kind

    def begin_round(self, flagged_keys):
        """Forget items the latest judgment no longer flags (healed)."""
        self._items = {k: v for k, v in self._items.items()
                       if k in flagged_keys}
        for v in self._items.values():
            v["now"] = set()

    def observe(self, key, kind, line, current_text):
        """Record one finding. Returns True when the standing text should be
        reverted to the original: the item was already tracked, its text has
        been rewritten since first flagged, and this violation is of a NEW
        family — i.e. the rewrite traded one violation for another."""
        it = self._items.get(key)
        if it is None:
            self._items[key] = {"baseline": current_text,
                                "notes": {kind: line}, "reverted": False,
                                "now": {kind}}
            return False
        revert = (self.family(kind) not in {self.family(k) for k in it["notes"]}
                  and current_text is not None
                  and current_text != it["baseline"])
        it["notes"][kind] = line
        it.setdefault("now", set()).add(kind)
        it["reverted"] = it.get("reverted", False) or revert
        return revert

    def baseline(self, key):
        return self._items[key]["baseline"]

    def kinds(self, key, exclude=()):
        """The kinds `feedback(key, exclude)` carries."""
        it = self._items[key]
        now = it.get("now", set())
        return [kind for kind in it["notes"] if kind not in exclude
                and (self.family(kind) != "pair" or kind in now)]

    def feedback(self, key, exclude=()):
        """The item's full accumulated feedback: one crafted line per
        distinct finding, from every check that flagged it, this round and
        the phase's earlier rounds; once a repair has traded violations
        (and the text was reverted), under a fix-all-at-once header.
        `exclude`: kinds whose findings wait this round (deferred — their
        verdict is stale); isolation lines from earlier rounds are left
        out."""
        it = self._items[key]
        notes = [it["notes"][kind] for kind in self.kinds(key, exclude)]
        if len(notes) <= 1 or not it.get("reverted"):
            return notes
        return (["- this item has been flagged for MULTIPLE distinct "
                 "problems across repair attempts (its text has been "
                 "reverted to the original version) — write a version that "
                 "avoids ALL of the following at once:"]
                + ["  " + n for n in notes])


class _Slots:
    """A client view whose calls share one bound of `n` in flight: the
    checks of a QC pass judge CONCURRENTLY, each fanning out on its own,
    and this keeps the whole pass within the run's concurrency (the harness
    backend bypasses nl_wrapper's own caps). A call whose system prompt
    has a first call still in flight waits for it BEFORE taking a slot
    (`client.warm_wait`), so calls held for the prompt cache never sit on
    slots another check could use. Everything else delegates."""

    def __init__(self, client, n):
        import threading
        self._client = client
        self._sem = threading.BoundedSemaphore(max(1, n))

    def __getattr__(self, name):
        return getattr(self._client, name)

    def structured(self, **kw):
        warm_wait(kw.get("system"))
        with self._sem:
            return self._client.structured(**kw)

    def text(self, **kw):
        warm_wait(kw.get("system"))
        with self._sem:
            return self._client.text(**kw)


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
# Every QC pass routes its findings through these; the phase's repair
# memory (Ratchet) accumulates each item's feedback across its rounds.

#: the smallest-change instruction every claim repair carries — except a
#: restatement or a claim that cannot bring its outcome about, which need a
#: genuinely different claim (user, 2026-10-16: repairs must not rewrite a
#: claim wholesale to chase a finding)
KEEP = (" Change only what this finding names — keep your claim's other "
        "facts, actors and records.")


def _route_negation(d, f):
    nn, o, rel = d.nrole(f["source"], f["target"])
    if nn not in d.claims:
        return []
    return [(("prop", nn), f"negation:{o}",
             f"- your proposition for {nn} is a near-{f['kind']} of {rel} "
             f"({d.glossary[o]!r}) — "
             + ("a cause must be a separate condition, act, or event; "
                "write a genuinely different cause instead"
                if nn == f["source"] else
                "an effect must be a separate consequence its cause "
                "produces; write a genuinely different effect instead")
             + d.terr(nn))]


def _route_duplicate(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), "duplicate",
             f"- your proposition for {nid} repeats another claim of the "
             f"case word for word ({d.glossary.get(f['same_as'], '')!r}) — "
             f"write genuinely different substance for this node (different "
             f"wording AND meaning){d.terr(nid)}")]


def _route_dangling(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), f"dangling:{f['phrase']}",
             f"- your proposition for {nid} contains {f['phrase']!r} — a "
             f"reference a reader cannot resolve from this claim alone "
             f"(claims are revealed in isolation); name the referent inside "
             f"the proposition itself (a named event, place, record, or "
             f"actor) instead of pointing at it.{KEEP}")]


def _route_verdict(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), f"verdict:{f['phrase']}",
             f"- your proposition for {nid} rules on a causal question "
             f"({f['phrase']!r}) — a verdict, not a cause; state the "
             f"condition, act, or event itself and leave what it does to the "
             f"outcome to the edge's relation.{KEEP}")]


def _route_claim_inference(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("prop", nid), "claim_inference",
             f"- your proposition for {nid} builds in an inference "
             f"({f['phrase']!r}): it says what its fact is a sign of, marks "
             f"or points to; state the fact alone, plainly, and leave what it "
             f"bears on to the relations.{KEEP}")]


#: the cross-strand repair line for a shared invented thing (a district,
#: office, register, person): replace it, do not rename it
SHARED_INVENTION = ("if the shared thing is an invented place, institution, "
                    "register, instrument or person, replace it with one of "
                    "this strand's own — a new one, not a synonym or a sister "
                    "office of the same body")


def shared_invention(d, nid):
    """SHARED_INVENTION for claim `nid`, with the things it must NOT replace:
    whatever it shares with a claim it is linked to (`qc.linked_claims`; for
    a gate, the ends of the link it gates) belongs to that link. s145
    opus-29-oct, Pier 9: the gate on "one clerk per pier -> the tally
    society bars helpers" swapped the tally society for "the Marrowgate
    weighers", and the gate on the bank's credit swapped the Dunmore banks
    for "the Teversall houses" — each then bound nothing on its link."""
    linked = list((getattr(d, "linked_of", None) or {}).get(nid, ()))
    if not linked:
        return SHARED_INVENTION
    ends = next((" — for a gate, the cause and outcome of the link it gates"
                 for k in getattr(d, "gate_keys", ()) if k[0] == nid), "")
    return (f"{SHARED_INVENTION}. Never replace one your claim shares with a "
            f"claim it is linked to ({', '.join(linked)}{ends}): that one "
            f"belongs to the link and stays — change instead the words that "
            f"tie your claim to the other claim")


def _prop_variety_item(d, f, nid, other):
    what = "the entity" if f["kind"] == "shared_entity" else "the wording"
    return (("prop", nid), "prop_variety",
            f"- your proposition for {nid} shares {what} {f['phrase']!r} "
            f"with an UNRELATED claim in another part of the case "
            f"({d.glossary.get(other, '')!r}) — the two strands must be "
            f"independent; replace that shared {what[4:]} with this claim's "
            f"own — {shared_invention(d, nid)}.{KEEP}{d.terr(nid)}")


def _route_prop_variety(d, f):
    nid = d.repair_pick(f["nodes"])
    other = next(n for n in f["nodes"] if n != nid)
    if nid not in d.claims:
        return []
    return [_prop_variety_item(d, f, nid, other)]


def _route_stale_frame(d, nid):
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "stale_frame",
             f"- the blurb frame for {nid} quotes outdated claim text; write "
             f"a fresh blurb for the current claim")]


def _route_blurb_echo(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("blurb", nid), "echo",
             f"- your blurb for {nid} only states its band ({f['text']!r}); "
             f"give the reason, from how such things usually go in a world "
             f"like this one, that this claim starts where it does, and carry "
             f"the band word inside that sentence")]


def _route_blurb_variety(d, f):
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
    if later.endswith(_EV_SUFFIX):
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


def _coparent_item(d, f, nid):
    return (("prop", nid), f"coparent:{f.get('target')}",
            f"- {nid} reads as correlated with a co-parent cause of the "
            f"same outcome ({f['note']}); remove what ties it to that "
            f"cause — the shared thing named — so the two causes hold or "
            f"fail independently.{KEEP}{d.terr(nid)}")


def _route_coparent(d, f):
    # the most-bound offending channel keeps its text, the rest are
    # replaced; the hypothesis is never rewritten
    return [_coparent_item(d, f, nid)
            for nid in d.repair_rest(f["offending"]) if nid in d.claims]


def _route_gate_family(d, f):
    s, t = f["edge"]
    # the most-bound member of the family keeps its text (in practice the
    # source, which the main chain is written against)
    out = [(("prop", nid), f"gate_family:{s}->{t}",
            gating.repair_line(nid, s, t, f["note"],
                               gating.effect_of(d.graph, nid, s, t))
            + KEEP + d.terr(nid))
           for nid in (d.repair_rest(f["offending"]) if f.get("offending") else [])
           if nid in d.claims]
    return out


def _cluster_item(d, f, late, keep):
    return (("prop", late), f"cluster:{keep}",
            f"- {late} reads as coupled with a claim in the independent "
            f"strand [{f['strands'][0]}] ({d.glossary.get(keep, '')!r}) "
            f"through {f.get('carrier', 'a shared factor')!r} "
            f"({f['note']}); remove that shared thing so nothing but the "
            f"case's central question connects the two — "
            f"{shared_invention(d, late)}.{KEEP}{d.terr(late)}")


def _route_cluster(d, f):
    late = d.repair_pick(f["nodes"])
    keep = next(x for x in f["nodes"] if x != late)
    if late not in d.claims:
        return []
    return [_cluster_item(d, f, late, keep)]


#: the restatement check's exception COMBINATIONS (qc._EXCEPTIONS), as the
#: repair feedback names them
_EXCEPTION_WORDS = {
    "X holds, and Y does not.": "the cause holds and the outcome still fails",
    "X does not hold, and Y does.": "the cause fails and the outcome still "
                                    "comes about",
    "X holds, and so does Y.": "the cause holds and the outcome still comes "
                               "about",
    "Neither X nor Y holds.": "the cause fails and the outcome still fails",
}


def _route_presupposition(d, f):
    """The outcome's wording takes for granted what its cause asserts:
    rewrite the OUTCOME claim (whichever was written later), so it stands
    whether or not the cause holds."""
    s, t = f["source"], f["target"]
    if t not in d.claims:
        return []
    said = f.get("presupposed") or ""
    words = f" (your words: {said!r})" if said else ""
    return [(("prop", t), f"presupposes:{s}",
             f"- your proposition for {t} takes for granted what its cause "
             f"{s} asserts ({d.glossary.get(s, '')!r}){words}: it could not "
             f"be stated if {s} were false, and its own truth would vouch "
             f"for {s}. Write it so that it stands whether or not {s} "
             f"holds — drop or replace only the words that assume it.{KEEP}"
             f"{d.terr(t)}")]


def _route_restatement(d, f):
    if f.get("kind") == "presupposes":
        return _route_presupposition(d, f)
    nn, o, rel = d.nrole(f["source"], f["target"])
    if nn not in d.claims:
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
        return [(("prop", nn), f"not_produced:{o}", line)]
    if f.get("kind") == "entailed":
        # the two claims leave a half of a probabilistic link no ordinary
        # exception: loosen the narrated claim, keeping its facts
        e = d.emap.get((f["source"], f["target"]))
        if e is None:
            return []
        gaps = "; ".join(_EXCEPTION_WORDS[h["combination"]]
                         for h in f.get("halves") or [])
        line = (f"- your proposition for {nn} and {rel} ({d.glossary[o]!r}) "
                f"leave the link no room to fail ({note}). The case gives it "
                f"a probabilistic strength — {d.must_read(e)} — so an "
                f"ordinary circumstance must exist in which {gaps}. Keep your "
                f"claim's facts, actors and records; change only what makes "
                f"the link certain (an absolute, an 'only', a built-in "
                f"guarantee, a definition that settles the other claim)."
                f"{d.terr(nn)}")
        extra = _route_presupposition(d, f) if f.get("presupposed") else []
        return [(("prop", nn), f"entailed:{o}", line), *extra]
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
    return [(("prop", nn), f"restatement:{o}", line)]


def _route_edge(d, f):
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
def _route_mechanism(d, f):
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


def _route_inference_language(d, f):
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


def _route_necessity_words(d, f):
    """Near-certainty wording under a faint-to-moderate factor: regenerate
    the text with the words quoted (`qc.NECESSITY_BLOCKING`)."""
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


def _route_credence(d, f):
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


def _route_evidence(d, f):
    if f["node"] not in d.claims:
        return []
    return [(("evidence", f["node"]), "evidence_gate",
             f"- {f['node']}: {f['note']}")]


def _route_observation(d, f):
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
        out += _shared_source_items(d, nid, f.get("source_of", ""), f["note"])
    return out


def _shared_source_items(d, a, b, note):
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


def _route_observation_overlap(d, f):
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


def _route_dangling_observation(d, f):
    nid = f["node"]
    if nid not in d.claims:
        return []
    return [(("evidence", nid), f"dangling_observation:{f['phrase']}",
             f"- your observation for {nid} contains {f['phrase']!r} — a "
             f"reference neither it nor its claim resolves (a report is read "
             f"beside its own claim only); name the period, record or thing "
             f"itself inside the observation instead of pointing at it")]


def _route_gate_text(d, f):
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


def _route_constituent_screen(d, f):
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


_MISFIT = {
    "not_necessary": ("the whole could be true without it — under AND every "
                      "part must be a condition the whole cannot happen "
                      "without"),
    "not_sufficient": ("it could be true while the whole is false — under OR "
                       "every part must on its own guarantee the whole"),
    "contradicts": ("the part and the whole cannot both be true as written, "
                    "yet the definition makes them hold together"),
}


#: misfits the PARTS alone cannot fix: the whole is rewritten too
_WHOLE_MISFITS = {"not_necessary", "not_sufficient", "not_settled"}


#: the two forms of a definition that passed both the definition judge and
#: the part-whole restatement check (2026-11-04, reworded gen-145 / gen-437
#: definitions), per operator, for the whole's repair line
_DEF_FORM = {
    "and": ("Name the concept its parts' combination makes, one level up from "
            "them, by what it does — a window, its two ends set by others "
            "(\"Barges reaching Hallam could be worked at the wharf only in "
            "the stretch between first light and midday\", over the lock "
            "keeper's first-light opening and the crane driver's noon "
            "stand-down) — never their own particulars strung together, and "
            "never a wider umbrella something else could also make true"),
    "or": ("Name what happened under a CLOSED set of kinds whose members are "
           "exactly its parts, each part a separate event (\"In 1890 the "
           "Merrow ferry broke one of the river act's two passenger rules: "
           "its licensed number or its daylight hours\", over an overloaded "
           "crossing and a crossing after dark) — never a wider umbrella "
           "(\"at least one of some wider sort\") something else could also "
           "make true, and never the parts' own particulars strung together"),
}

#: a part's side of `_DEF_FORM`: concrete at its own level, adding no
#: condition the whole does not need (gen-437 officers: "and went to Leith
#: as a dock gateman" left the whole holding with no part holding)
_PART_FORM = {
    "and": ("stated concretely at its own level, adding no further condition "
            "the whole does not need"),
    "or": ("the whole's fact under its own one kind, stated concretely at its "
           "own level, adding no further condition (no added event, place or "
           "sequel)"),
}


def _def_anchor(d, nid):
    """The planned-material anchor for a DEFINITION repair: unlike `terr`,
    it releases what the claim asserts and keeps only its subject. Stage 1's
    plan writes the definitions this gate finds (every planned definition
    the judge has read so far was broken: gen-145 AND n1 unresolved in 7 of
    8 runs, gen-437 OR n17 in both), so anchoring the rewrite to that
    material pins it to the misfit (2026-11-04)."""
    m = (getattr(d, "planned", None) or {}).get(nid)
    return (f" This claim's planned material ({m!r}) is where the definition "
            f"went wrong, so it does not bind what you assert: keep its "
            f"subject — its people, institution, place and period — and move "
            f"what it says as far as fitting the definition needs."
            if m else "")


def _whole_line(d, t, op, m):
    """The repair line for a definitional whole whose parts do not fit it:
    restate it so the parts settle it (s145, four runs: rewriting only the
    part written last never moved a whole written as a comparison split
    across its parts), in one of the forms that settle without reading as
    the parts' rewording (`_DEF_FORM`). It no longer holds the whole or its
    parts to their planned material (`_def_anchor`): until 2026-11-04 it
    did, to stop whole and parts chasing each other's latest wording (s145
    opus-29-oct), but that boxed both sides into the plan's misfit (gen-437
    n17, both runs). The whole still goes first, and its parts are told to
    fit its new wording."""
    parts = sorted(d.parts_of.get(t, ()))
    each = ("each one a condition it cannot hold without" if op == "and"
            else "each one enough on its own to make it hold")
    return (f"- your proposition for {t} is the definitional claim over "
            f"{', '.join(parts)} ({op.upper()}), and its parts do not fit it: "
            f"{_MISFIT.get(m['kind'], m['kind'])} ({m.get('note', '')}). Restate "
            f"it as one fact its parts settle fully, {each}, and that asserts "
            f"nothing they leave open. {_DEF_FORM.get(op, _DEF_FORM['and'])}. "
            f"When it compares "
            f"two quantities, ask whether the other side of the comparison "
            f"could be revealed false: if so, fix it in your own wording "
            f"(\"Bob broke the 30 mph limit on Mill Road\") — never leave it "
            f"to a part. Its parts are rewritten "
            f"after it, against your new wording.{_def_anchor(d, t)}")


def _part_after_whole_line(d, nn, t, op, m):
    """The repair line for a part rewritten in the same group edit as its
    whole. The whole is rewritten FIRST (`Decoration._repair_round` orders a
    whole before its parts), so the line never quotes the whole's judged
    wording — that text is gone by the time the part is written (s145
    opus-29-oct: 6 of 15 claim repairs quoted a whole rewritten moments
    earlier, and each part rewrote itself against it, off its planned
    material) — and the part changes only where its planned material
    cannot fit the new whole."""
    cond = "necessary" if op == "and" else "sufficient"
    settle = (" that, with its fellow parts, settles it fully"
              if m["part"] == "*" else "")
    gap = (_MISFIT.get(m["kind"], m["kind"]) if m["part"] != "*" else
           "with every part holding, the whole could still fail" if op == "and"
           else "with every part failing, the whole could still hold")
    return (f"- your proposition for {nn} is a part of the definitional claim "
            f"{t}, and they did not fit: {gap} (judged against {t}'s old "
            f"wording: {m.get('note', '')}). {t} is rewritten just before you "
            f"to settle this: fit your part to its NEW wording in THE CASE SO "
            f"FAR, never to the wording judged — a genuine {cond} condition "
            f"of it{settle}, a different fact, neither presupposing nor "
            f"contradicting it — {_PART_FORM.get(op, _PART_FORM['and'])}. If "
            f"your text already fits it, keep it; change it only where it "
            f"does not.{_def_anchor(d, nn)}")


def _route_misfit(d, f):
    """A part whose CLAIM does not fit the whole's rule: rewrite the
    later-written member of the (part, whole) pair (`d.nrole`), with the
    rule stated as conditions between two different facts. A misfit the
    parts alone cannot fix — not necessary, not sufficient, not settled —
    also rewrites the WHOLE (never the hypothesis), and the whole goes first:
    the part rewritten with it is told to fit its new wording, held to its
    own planned material (`_part_after_whole_line`). The kind names the
    part, so trading one misfit for another is a trade."""
    t, out = f["whole"], []
    op = f.get("operator", "and")
    whole_ok = t in d.claims and t != getattr(d, "hyp_id", None)
    for m in f.get("misfits") or []:
        p = m["part"]
        with_whole = m["kind"] in _WHOLE_MISFITS and whole_ok
        if with_whole:
            out.append((("prop", t), f"definition_whole:{p}:{m['kind']}",
                        _whole_line(d, t, op, m)))
        if p == "*":
            # the parts together do not settle the whole: rewrite the part
            # written last, to close the gap the exception names
            nn = d.repair_pick(list(d.parts_of.get(t, ())))
            if nn not in d.claims:
                continue
            if with_whole:
                out.append((("prop", nn), f"definition:*:{m['kind']}",
                            _part_after_whole_line(d, nn, t, op, m)))
                continue
            gap = ("with every part holding, the whole could still fail"
                   if op == "and" else
                   "with every part failing, the whole could still hold")
            out.append((("prop", nn), f"definition:*:{m['kind']}",
                        f"- your proposition for {nn} is a part of the "
                        f"definitional claim {t} ({d.glossary.get(t, '')!r}), "
                        f"and {gap} ({m.get('note', '')}). Joined by "
                        f"{op.upper()}, the parts must settle the whole fully: "
                        f"rewrite this part so that, with its fellow parts, it "
                        f"leaves nothing the whole asserts open — "
                        f"{_PART_FORM.get(op, _PART_FORM['and'])}."
                        f"{_def_anchor(d, nn)}"))
            continue
        nn, o, _rel = d.nrole(p, t)
        if with_whole:
            # the whole is already rewritten above: the part follows it
            if p in d.claims:
                out.append((("prop", p), f"definition:{p}:{m['kind']}",
                            _part_after_whole_line(d, p, t, op, m)))
            continue
        if nn not in d.claims:
            continue
        role = (f"the definitional claim {t}" if o == t
                else f"its part {p}")
        out.append((("prop", nn), f"definition:{p}:{m['kind']}",
                    f"- your proposition for {nn} and {role} "
                    f"({d.glossary.get(o, '')!r}) do not fit the definition: "
                    f"{_MISFIT.get(m['kind'], m['kind'])} ({m.get('note', '')}); "
                    f"rewrite it so that the part is a genuine "
                    f"{'necessary' if op == 'and' else 'sufficient'} "
                    f"condition of the whole — two different facts, neither "
                    f"presupposing nor contradicting the other.{KEEP}"
                    f"{_def_anchor(d, nn)}"))
    return out


def _route_overlap(d, f):
    """Two parts of one whole that are not separate facts: rewrite the
    later-written part, changing only the named shared thing. The kind
    names the partner, so trading one overlap for another is a trade."""
    out = []
    for o in f.get("overlaps") or []:
        late = d.repair_pick(o["parts"])
        keep = next(x for x in o["parts"] if x != late)
        if late not in d.claims:
            continue
        out.append(_overlap_item(d, f, o, late, keep))
    return out


def _overlap_item(d, f, o, late, keep):
    t = f["whole"]
    designed = (f" (what both share through "
                f"{', '.join(o['shared_upstream'])} is by design and may "
                f"stay)" if o.get("shared_upstream") else "")
    return (("prop", late), f"overlap:{keep}",
            f"- your proposition for {late} and the other part {keep} "
            f"of the definition {t} ({d.glossary.get(keep, '')!r}) are "
            f"not separate facts: they share {o.get('carrier')!r} "
            f"({o.get('note', '')}){designed}. The parts of a "
            f"definition hold or fail independently; change only that "
            f"shared thing — keep your claim's other facts, actors and "
            f"records, and keep it a genuine "
            f"{'necessary' if f.get('operator', 'and') == 'and' else 'sufficient'} "
            f"condition of the whole.{d.terr(late)}")


def _route_definition(d, f):
    if f.get("kind") == "part_overlap":
        return _route_overlap(d, f)
    return _route_misfit(d, f)


def _route_link_consistency(d, f):
    """Two link accounts of one outcome that assume opposite things about
    one unstated fact: rewrite both, each told the other's assumption. The
    kind names the partner, so trading one conflict for another is a trade."""
    t, out = f["target"], []
    for c in f.get("conflicts") or []:
        a, b = c["pair"]
        for s, o in ((a, b), (b, a)):
            item = _conflict_item(d, t, c, s, o)
            if item is not None:
                out.append(item)
    return out


def _conflict_item(d, t, c, s, o):
    key = (s, t)
    if key not in d.emap or d.narr.get(key) not in d.claims:
        return None
    return (("reason", key), f"conflict:{o}",
            f"- edge {s} -> {t}: your clauses and those of {o} -> "
            f"{t} assume opposite things about {c['fact']!r}; no "
            f"claim states it, so describe how {s} acts on {t} "
            f"without assuming it either way; "
            f"{d.must_read(d.emap[key])}")


def _route_isolation(d, f):
    """A claim and a non-descendant that inform each other beyond the
    claim's causes: a smallest-change rewrite of the claim whose text
    carries the link (`carrier_in`; the claim under test by default) —
    never a held claim, never the hypothesis (a carrier in the hypothesis
    rewrites the other claim). The kind names the partner, so trading one
    link for another is a trade."""
    out = []
    for x in f.get("links") or []:
        nn = _isolation_carrier(d, f, x)
        if nn is not None:
            out.append(_isolation_item(d, f, x, nn))
    return out


def _isolation_carrier(d, f, x):
    """The claim a link's repair rewrites: the carrier's (`carrier_in`; the
    claim under test by default), the other one when the carrier is the
    hypothesis; None when that is held or not rewritable."""
    a, o = f["node"], x["other"]
    nn = x.get("carrier_in") if x.get("carrier_in") in (a, o) else a
    if nn == getattr(d, "hyp_id", None):
        nn = o if nn == a else a
    if (nn == getattr(d, "hyp_id", None) or nn in (f.get("held") or ())
            or nn not in d.claims):
        return None
    return nn


def _isolation_item(d, f, x, nn):
    a, held = f["node"], list(f.get("held") or ())
    partner = x["other"] if nn == a else a
    if x.get("excludes"):
        return (("prop", nn), f"exclusion:{partner}",
                f"- your proposition for {nn} and the one for {partner} "
                f"({d.glossary.get(partner, '')!r}) cannot both hold: "
                f"{x.get('inference', '')} — carried by {x.get('carrier', '')!r}. "
                f"The case lets both hold together; change only the words that "
                f"rule the other out, so the two can both be true.{KEEP}{d.terr(nn)}")
    known = (f"with whether {', '.join(held)} "
             f"{'holds' if len(held) == 1 else 'hold'} already known "
             f"(either way), " if held else "even with nothing else known, ")
    return (("prop", nn), f"isolation:{partner}",
            f"- {known}your proposition for {nn} still tells a "
            f"reader something about {partner} "
            f"({d.glossary.get(partner, '')!r}): {x.get('inference', '')} "
            f"— carried by {x.get('carrier', '')!r}. The case links "
            f"the two only through the claims around them; change only "
            f"the words that carry it, so your claim says nothing about "
            f"{partner} beyond that.{KEEP}{d.terr(nn)}")


def _run_isolation(d, cl, gl, only, prime):
    """The isolation gate's run over the claims' fixed contexts. Records,
    per judged claim, the partners its judgment linked it to (part of its
    fingerprint: `_iso_fp`)."""
    keys, fails = qc_checks.run_isolation_gate(cl, d.graph, gl, d.workers,
                                               only=only, prime=prime,
                                               contexts=d.iso_ctx,
                                               hints=_iso_hints(d))
    errored = {f.get("node") for f in fails if f.get("kind") == "gate_error"}
    linked = defaultdict(set)
    for f in fails:
        for x in f.get("links") or ():
            linked[f.get("node")].add(x.get("other"))
    for k in keys:
        if k not in errored:
            d.iso_partners[k] = sorted(p for p in linked.get(k, ()) if p)
    return keys, fails


def _iso_fp(d, k, gl):
    """The isolation fingerprint: EVERY claim — the judge's prompt lists
    the whole case, its descendants included ("assume nothing about
    these"), so a rewrite anywhere can change its verdict (user,
    2026-11-05; it was the claim, its ancestors and its linked partners) —
    and the register's hints handed to its judgment."""
    return (_case(gl), tuple(sorted(_iso_hints(d).get(k, {}).items())))


def _iso_hints(d):
    """{claim: {target: note}} — the register's conflicts between a claim and
    one of its isolation targets, handed to that claim's judgment."""
    out = {}
    for pair, note in (getattr(d, "conflict_hints", None) or {}).items():
        a, b = sorted(pair)
        for x, y in ((a, b), (b, a)):
            if y in (d.iso_ctx.get(x) or ((), (), ()))[2]:
                out.setdefault(x, {})[y] = note
    return out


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
                                        lambda n, o: _cluster_item(d, f, n, o)),
                          _props((a, b)), source="cluster",
                          note=f"coupled through {f.get('carrier', 'a shared factor')!r}")]


def _fixes_prop_variety(d, f):
    a, b = f["nodes"][:2]
    return [edit_plan.Fix(_pair_fid(a, b),
                          _pair_options(d, (a, b),
                                        lambda n, o: _prop_variety_item(d, f, n, o)),
                          _props((a, b)), source="prop-variety",
                          note=f"the two share {f.get('phrase', '')!r}")]


def _fixes_coparent(d, f):
    t, off = f.get("target"), list(f.get("offending") or ())
    ctx = _props({t, *off, *d.mpt.get(t, ())} - {None})
    if len(off) == 2:
        return [edit_plan.Fix(_pair_fid(*off),
                              _pair_options(d, off,
                                            lambda n, _o: _coparent_item(d, f, n)),
                              ctx, source="co-parent", note=f.get("note", ""))]
    items = _route_coparent(d, f)
    return ([edit_plan.Fix(_fid("coparent", items), [items], ctx,
                           source="co-parent")] if items else [])


def _fixes_definition(d, f):
    t = f["whole"]
    ctx = _props({t, *d.parts_of.get(t, ())})
    if f.get("kind") == "part_overlap":
        return [edit_plan.Fix(
            _pair_fid(*o["parts"][:2]),
            _pair_options(d, o["parts"][:2],
                          lambda n, k, o=o: _overlap_item(d, f, o, n, k)), ctx,
            source="definition", note=f"they share {o.get('carrier')!r}")
            for o in f.get("overlaps") or []]
    # a misfit: the whole and its parts are ONE group edit
    items = _route_misfit(d, f)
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
        nn = _isolation_carrier(d, f, x)
        cands = [n for n in ([nn] if nn else []) + [a, o]
                 if n not in held and n != getattr(d, "hyp_id", None)
                 and n in d.claims]
        opts = [[_paired(_isolation_item(d, f, x, n), o if n == a else a)]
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
        opts = [[it] for it in (_conflict_item(d, t, c, a, b),
                                _conflict_item(d, t, c, b, a)) if it]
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

def _case(gl):
    """Every claim of the case: the judges whose prompt lists them all
    (isolation, edge, mechanism, credence, observation)."""
    return tuple(sorted(gl.items()))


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


def _route_constituent(d, f):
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
    `route(d, f)` -> repair items. `enabled(d)` gates the family;
    `advisory`
    families split unconfirmed flags out of their failures."""
    name: str
    title: str
    noun: str
    run: object
    universe: object
    fkey: object
    fp: object
    route: object
    enabled: object = field(default=lambda d: True)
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
          run=lambda d, cl, gl, only, prime: qc_checks.run_coparent_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ss in d.mpt.items() if t in gl
                                  and all(s in gl for s in ss)},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              gl.get(s) for s in sorted(d.mpt.get(k, [])))),
          route=_route_coparent, advisory=True),
    # strand-pair screens, anchor-free — the general latent-coupling case;
    # screen-flagged node pairs confirmed by check_coupling
    _Gate("cluster", "cluster gate", "strand pairs screened",
          run=lambda d, cl, gl, only, prime: qc_checks.run_cluster_gate(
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
          route=_route_cluster, advisory=True,
          enabled=lambda d: bool(d.cl_ids)),
    # propositions only: restatement, causal direction, near-entailment
    _Gate("restatement", "restatement gate", "edges",
          run=lambda d, cl, gl, only, prime: qc_checks.run_restatement_gate(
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
          route=_route_restatement, advisory=True),
    # the collider family the co-parent gate cannot see and the anchor
    # nets deliberately exempt (see qc.gate_families)
    _Gate("gate_family", "gate-family gate", "gate families",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_family_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k, us in d.ufam.items()
                                  if k[0] in gl and k[1] in gl
                                  and all(u in gl for u in us)},
          fkey=lambda f: tuple(f.get("edge") or ("?", "?")),
          fp=lambda d, k, gl: (gl.get(k[0]), gl.get(k[1]), tuple(
              gl.get(u) for u in d.ufam.get(k, []))),
          route=_route_gate_family, advisory=True,
          enabled=lambda d: bool(d.ufam)),
    # a definition's CLAIMS: each part fits the whole's rule, and no two
    # parts are one fact beyond what they share upstream — judged with the
    # other claim checks, before any part text exists
    _Gate("definition", "definition gate", "definitions",
          run=lambda d, cl, gl, only, prime: qc_checks.run_definition_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ps in d.parts_of.items()
                                  if t in gl and any(s in gl for s in ps)},
          fkey=lambda f: f.get("whole"),
          # the whole, its parts and the claims upstream two parts share
          fp=lambda d, k, gl: tuple((n, gl.get(n)) for n in d.def_reads.get(k, ())),
          route=_route_definition, advisory=True,
          enabled=lambda d: bool(d.parts_of)),
    # the order of an outcome's causes, read from the claims, against the
    # order of their links' strengths — ADVISORY ONLY, never repaired: the
    # whole-case review reads it
    _Gate("cause_order", "cause-order gate", "outcomes",
          run=lambda d, cl, gl, only, prime: qc_checks.run_cause_order_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t, ps in d.cause_pairs.items()
                                  if t in gl and all(x in gl for a, b, _s in ps
                                                     for x in (a, b))},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (c, gl.get(c)) for c in d.cause_ids.get(k, ()))),
          route=lambda d, f: [], advisory=True,
          enabled=lambda d: bool(d.cause_pairs)),
    # each claim against every claim that is neither its cause nor
    # downstream of it, its causes known either way: by the local Markov
    # property they must not inform each other (qc.isolation_contexts). The
    # fingerprint is every claim (`_iso_fp`)
    _Gate("isolation", "isolation gate", "claims",
          run=_run_isolation,
          universe=lambda d, gl: {a for a, (held, _u, _t) in d.iso_ctx.items()
                                  if a in gl and all(p in gl for p in held)},
          fkey=lambda f: f.get("node"),
          fp=_iso_fp,
          route=_route_isolation, advisory=True,
          enabled=lambda d: bool(d.iso_ctx)),
    # (a claim's drift from its stage-1 slot entry is measured on completed
    # runs by tools/plan_fidelity.py — 2026-11-05: in the run, most
    # departures it flagged were ones a plan note or a finding on the
    # material called for)
    # a gate against the outcome of the link it gates, on the written
    # claims: measure-only (user, 2026-11-05) — stage 1's plan check judges
    # the entries; this measures what still gets past it, and wording that
    # drifted from a sound plan
    _Gate("gate_alone", "gate-alone check", "gated links",
          run=lambda d, cl, gl, only, prime: qc_checks.run_gate_alone_gate(
              cl, d.graph, gl, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {k for k in d.gate_keys if all(n in gl for n in k)},
          fkey=lambda f: tuple(f.get("key") or ()),
          fp=lambda d, k, gl: tuple(gl.get(n) for n in k),
          route=lambda d, f: [], advisory=True,
          enabled=lambda d: bool(d.gate_keys)),
)

TEXT_GATES = (
    # props + relation text; no template, no numbers
    _Gate("edge", "edge gate", "edges",
          run=lambda d, cl, gl, only, prime: qc_checks.run_edge_gate(
              cl, d.graph, gl, d.relations, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.relations),
          fkey=_pair,
          # every claim rides in the judge's system prompt (the
          # screening-off question)
          fp=lambda d, k, gl: (_case(gl), d.relations.get(k)),
          route=_route_edge, advisory=True,
          enabled=lambda d: bool(d.relations)),
    # each link account against its two claims as stated: a nearby version
    # of one of them, or no way the cause brings the outcome about
    _Gate("mechanism", "mechanism gate", "link accounts",
          run=lambda d, cl, gl, only, prime: qc_checks.run_mechanism_gate(
              cl, gl, d.relations, d.workers, only=only, prime=prime,
              setting=getattr(d.topic, "world", None)),
          universe=lambda d, gl: {k for k in d.relations
                                  if k[0] in gl and k[1] in gl},
          fkey=_pair,
          # every claim and the setting ride in the judge's system prompt
          fp=lambda d, k, gl: (_case(gl), getattr(d.topic, "world", None),
                               d.relations.get(k)),
          route=_route_mechanism, advisory=True,
          enabled=lambda d: bool(d.relations)),
    # one outcome's link accounts read together: no two may take opposite
    # views of the same unstated fact
    _Gate("link_consistency", "link-consistency gate", "outcomes",
          run=lambda d, cl, gl, only, prime: qc_checks.run_link_consistency_gate(
              cl, d.graph, gl, d.relations, d.workers, only=only, prime=prime),
          universe=lambda d, gl: {t for t in qc_checks.link_consistency_targets(
              d.graph, d.relations) if t in gl},
          fkey=lambda f: f.get("target"),
          fp=lambda d, k, gl: (gl.get(k), tuple(
              (s, gl.get(s), d.relations.get((s, k))) for s in
              qc_checks.link_consistency_targets(d.graph, d.relations).get(k, ()))),
          route=_route_link_consistency, advisory=True,
          enabled=lambda d: bool(d.relations)),
    # claim + blurb -> the starting credence it conveys
    _Gate("credence", "credence gate", "blurbs",
          run=lambda d, cl, gl, only, prime: qc_checks.run_credence_gate(
              cl, d.graph, gl, d.blurbs, d.workers, only=only, prime=prime,
              setting=getattr(d.topic, "world", None)),
          universe=lambda d, gl: {nid for nid, b in d.blurbs.items()
                                  if b and nid in gl},
          fkey=lambda f: f.get("node"),
          # every claim and the setting ride in the judge's system prompt
          fp=lambda d, k, gl: (_case(gl), getattr(d.topic, "world", None),
                               d.blurbs.get(k)),
          route=_route_credence, advisory=True,
          enabled=lambda d: bool(d.blurbs)),
    # observation + two likelihoods -> rows
    _Gate("evidence", "evidence gate", "observations",
          run=lambda d, cl, gl, only, prime: qc_checks.run_evidence_gate(
              cl, d.graph, gl, d.evidence_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: set(d.evidence_texts),
          fkey=lambda f: f.get("node"),
          fp=lambda d, k, gl: (gl.get(k),
                               (d.evidence_texts.get(k) or {}).get("text")),
          route=_route_evidence, advisory=True,
          enabled=lambda d: bool(d.evidence_texts)),
    # the fact on file vs the claim's linked claims — the instrument must
    # read on its own claim only — and vs the claim itself (no mere
    # re-assertion): EVERY observation, linked claims or not
    _Gate("observation", "observation gate", "observations",
          run=lambda d, cl, gl, only, prime: qc_checks.run_observation_gate(
              cl, d.graph, gl, d.evidence_texts, d.workers, only=only,
              prime=prime),
          universe=lambda d, gl: {nid for nid in d.evidence_texts
                                  if nid in gl},
          fkey=lambda f: f.get("node"),
          # the whole case: every claim and every report's source and
          # observation, its own included — a rewritten report can change
          # the verdict on another (a shared source, a presupposition)
          fp=lambda d, k, gl: (_case(gl), _reports(d)),
          route=_route_observation, advisory=True,
          enabled=lambda d: bool(d.evidence_texts)),
    # the gated factor pair
    _Gate("gate_text", "gate-text gate", "gates",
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

#: gates judged and REPORTED but never repaired: every confirmed finding is
#: an advisory flag marked "measure_only" (user, 2026-10-27: the isolation
#: check moved to the stage-1 plan entries — the claim-level gate measures
#: what the plan check misses, without the churn its repairs caused)
MEASURE_ONLY_GATES = {"isolation", "gate_alone"}

#: gates that report advisories only, by design (never a repairable finding)
ADVISORY_ONLY_GATES = {"cause_order"}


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
    noun: str
    check: object
    count: object
    route: object
    warnings: object = None


_EV_SUFFIX = "/evidence"

STEP1_DETS = (
    # identical claim prose (the annotation-order later one is rewritten)
    _Det("duplicate", "duplicate-claim screen", "propositions",
         check=lambda d, gl: duplicate_claims(gl, d.claim_order, skip={d.hyp_id}),
         count=lambda d, gl: len(gl),
         route=_route_duplicate),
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
# plus the serial used-list. Evidence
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

# a starting-credence text that says nothing beyond its band (the
# writer's fallback, or a blurb shrunk to the band alone)
BLURB_ECHO = _Det(
    "blurb_echo", "starting-credence echo screen", "blurbs",
    check=lambda d, gl: qc_checks.blurb_echoes(
        {nid: reasons.strip_blurb_frame(b, gl[nid])
         for nid, b in d.blurbs.items() if b and nid in gl}),
    count=lambda d, gl: len(d.blurbs),
    route=_route_blurb_echo)

# a blurb whose frame quotes a proposition that has since been rewritten
STALE_FRAMES = _Det(
    "stale_blurb_frames", "stale blurb frames", "blurbs",
    check=lambda d, gl: sorted(nid for nid, b in d.blurbs.items()
                               if nid in gl and not reasons.frame_ok(b, gl[nid])),
    count=lambda d, gl: len(d.blurbs),
    route=_route_stale_frame)

# relation clauses that argue from the cause to the outcome ("suggests",
# "implies", "must be", …) instead of describing production; runs after
# generation, in every pass of the text phase
INFERENCE_SCREEN = _Det(
    "inference_language", "inference-language screen", "relations",
    check=lambda d, gl: qc_checks.inference_language(d.relations),
    count=lambda d, gl: len(d.relations),
    route=_route_inference_language)

# a generated text that uses a RESERVED band word of another band
# (calibration.RESERVED_FACTOR_WORDS / RESERVED_CREDENCE_WORDS): relation
# and gate clauses against their own factor's band, evidence effect
# sentences against the report's, blurbs against the claim's credence band;
# runs after generation, in every pass of the text phase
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
    "entity_sources", "entity-source check", "reports",
    check=lambda d, gl: qc_checks.entity_shared_sources(d.entity_register),
    count=lambda d, gl: len(d.evidence_texts),
    route=_route_entity_sources)
ENTITY_NAMES = _Det(
    "entity_names", "entity-name check", "entities",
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

# an observation whose demonstrative ("for that quarter", "those
# entries") neither it nor its own claim anchors (qc.dangling_observations)
# — the claims' dangling-reference screen, for reports; zero calls
DANGLING_OBSERVATION = _Det(
    "dangling_observation", "dangling-observation screen", "observations",
    check=lambda d, gl: qc_checks.dangling_observations(
        {nid: v.get("observation") for nid, v in d.evidence_texts.items()}, gl),
    count=lambda d, gl: len(d.evidence_texts),
    route=_route_dangling_observation)

# constituent text that points at the whole's other parts ("also",
# "another", "the other", "both", "one of the", …) — atomicity, zero calls
CONSTITUENT_SCREEN = _Det(
    "constituent_screen", "constituent screen", "part texts",
    check=lambda d, gl: qc_checks.constituent_leaks(d.constituent_texts, gl),
    count=lambda d, gl: len(d.constituent_texts),
    route=_route_constituent_screen)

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
QC_DET = ("duplicate", "negation", "dangling", "verdict", "claim_inference", "prop_variety",
          "blurb_echo", "blurb_variety", "stale_blurb_frames", "inference_language",
          "band_words", "necessity_words", "observation_overlap", "dangling_observation",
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

    def __init__(self, client, graph, topic, hyp_id, annotations,
                 reannotate, workers, *, gates,
                 preload=None, ckpt=None, log=None):
        self.client = client
        self._log = log or (lambda *_a, **_k: None)
        self.graph, self.topic, self.hyp_id = graph, topic, hyp_id
        self.annotations, self.reannotate, self.workers = annotations, reannotate, workers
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
        # the partners each claim's latest isolation judgment linked it to
        # (recorded with each judgment; no longer part of its fingerprint)
        self.iso_partners.update(self.preload.get("iso_partners") or {})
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
        self.report = {"mode": "fuzzy",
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
        self.is_cg = graph.get("schema") == causal_graph.SCHEMA_CAUSAL_GRAPH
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
        self.iso_partners = {}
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
        _sm, self.n2s = strands.strand_map(graph, self.topic)
        self.planned = slots.entries_of(self.topic)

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
                "iso_partners": self.iso_partners, "phase_rounds": self.phase_rounds}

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
                         "deferred_last": sorted(planner.deferred_last, key=str)}},
            default=plain))

    def checkpoint(self, stage):
        if self.ckpt:
            self.ckpt(stage, self.relations, self.blurbs,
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
        if self.is_cg:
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
        routed = [r for f in hits for r in _route_inference_language(self, f)]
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

    def regen_blurbs(self, fb_by_claim, only_by_claim=None):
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
        if not (self.is_cg or self.evidence_texts):
            return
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

    def regen_evidence(self, fb_by_claim, only_by_claim=None):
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

    def regen_gate_texts(self, fb_by_claim, only_by_claim):
        for nid, fb in fb_by_claim.items():
            self.gate_texts.update(self.try_(
                f"gate text regen for {nid}",
                lambda nid=nid, fb=fb, only=only_by_claim.get(nid):
                reasons.claim_gate_texts(
                    self.client, self.graph, nid, self.glossary,
                    self.topic, feedback="\n".join(dict.fromkeys(fb)) or None,
                    only=only), {}))

    def regen_constituents(self, fb_by_whole):
        """Regenerate EVERY part text of each listed whole (whole id ->
        feedback lines), one call per whole, the problems quoted back."""
        for t, fb in fb_by_whole.items():
            if t not in self.claims:
                continue
            keys = {(s, t) for s in self.parts_of.get(t, ())}
            self.constituent_texts.update(self.try_(
                f"constituent text regen for {t}",
                lambda t=t, fb=fb, keys=keys: reasons.whole_constituent_texts(
                    self.client, self.graph, t, self.glossary, self.topic,
                    feedback="\n".join(dict.fromkeys(fb)) or None,
                    only=keys), {}))

    def constituent_snapshot(self, t):
        """The whole `t`'s current part texts ({part: text}), or None."""
        snap = {s: self.constituent_texts[(s, t)]
                for s in self.parts_of.get(t, ())
                if (s, t) in self.constituent_texts}
        return snap or None

    # ── the repair router ───────────────────────────────────────────────
    def _apply(self, items, since=None, modes=None, fallbacks=None):
        """Route feedback to its repair channel, then rebuild the
        dependents of every rewritten proposition. `items` is an iterable
        of ((group, ident), feedback lines); `since` is the glossary
        snapshot the "rewritten" diff is taken against (default: now —
        pass the round's opening snapshot when reverts preceded the call);
        `modes` {node: "passage"} marks claims repaired by a passage edit;
        `fallbacks` (a list) collects the claims whose passage edit failed
        both tries and were rewritten whole in its place.

        Propositions are rewritten first (targeted re-annotation), each
        with ITS OWN lines only.
        Then, for every proposition that changed: the relation of each of
        its edges is regenerated (the flagged relations join that wave
        with their feedback), its blurb and observation are rewritten for
        the current text, and every gate text naming it is regenerated, as
        are all the part texts of every definition it takes part in
        (constituent items are keyed and regenerated per whole).
        Returns the per-channel record for the report."""
        fb = {g: defaultdict(list) for g in _ITEM_GROUPS}
        only = {g: defaultdict(set) for g in _ITEM_GROUPS}
        own = defaultdict(list)                         # claim -> its lines
        for (group, ident), fb_lines in items:
            if group == "reason":
                cid = self.narr[ident]
            elif group == "gate_text":
                cid = ident[0]
            elif group == "constituent":
                cid = ident               # regenerated per whole
            else:
                cid = ident
            only[group][cid].add(ident)
            fb[group][cid].extend(fb_lines)
            if group == "prop":
                own[ident].extend(fb_lines)
        before = since if since is not None else dict(self.glossary)
        if fb["prop"]:
            self.repair_claims({nid: "\n".join(dict.fromkeys(v))
                                for nid, v in own.items()},
                               modes=modes, fallbacks=fallbacks)
        changed = {nid for nid, p in self.glossary.items()
                   if before.get(nid) != p}
        # dependents of rewritten propositions
        for s, t in list(self.relations):
            if s in changed or t in changed:
                cid = self.narr[(s, t)]
                fb["reason"].setdefault(cid, [])
                only["reason"][cid].add((s, t))
        for nid in changed:
            if nid not in self.claims:
                continue
            if nid in self.blurbs:
                only["blurb"][nid].add(nid)
                fb["blurb"][nid].append(
                    f"- the claim for {nid} was rewritten; write a fresh "
                    f"blurb for its current text")
            if nid in self.evidence_texts:
                only["evidence"][nid].add(nid)
                fb["evidence"][nid].append(
                    f"- the claim for {nid} was rewritten; write a fresh "
                    f"observation for its current text")
        for key in list(self.gate_texts):
            if any(n in changed for n in key) and key[0] in self.claims:
                only["gate_text"][key[0]].add(key)
                fb["gate_text"].setdefault(key[0], [])
        for s, t in list(self.constituent_texts):
            if (s in changed or t in changed) and t in self.claims:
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
                "repaired_claims": sorted(fb["prop"]),
                "reason_regen_claims": sorted(fb["reason"]),
                "blurb_regen_claims": sorted(fb["blurb"]),
                "evidence_regen_claims": sorted(fb["evidence"]),
                "gate_text_regen_claims": sorted(fb["gate_text"]),
                "constituent_regen_wholes": sorted(fb["constituent"])}

    def _items(self, routed):
        """Group routed (key, kind, line) triples into (key, lines)."""
        out = {}
        for key, _kind, line in routed:
            out.setdefault(key, []).append(line)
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
        slots = _Slots(self.client, self.workers)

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
        with ThreadPoolExecutor(max_workers=len(gates)) as ex:
            futs = {g.name: ex.submit(run, g) for g in gates}
            results = [(g, futs[g.name].result()) for g in gates]
        checks = {}
        for g, (ks, fails) in results:
            if g.name in MEASURE_ONLY_GATES:
                fails = [x for f in fails for x in _measure_only(f)]
            self.mark_judged(g, ks, fails, gl, passed_only=True)
            fails, errs = _split_gate_errors(fails)
            fails, adv = _split_advisory(fails) if g.advisory else (fails, [])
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
        slots = _Slots(self.client, self.workers)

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

        with ThreadPoolExecutor(max_workers=len(live) + 1) as ex:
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
            fails, errs = _split_gate_errors(fails)
            fails, adv = _split_advisory(fails) if g.advisory else (fails, [])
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
        if not hasattr(planner, "passage_tried"):
            planner.passage_tried = set()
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
        phase's final texts."""
        gates = gates if self.gates else ()
        end_gates = [g for g in gates if end_of_phase(g.name)]
        gates = [g for g in gates if not end_of_phase(g.name)]
        ratchet, rounds, first, last = Ratchet(), [], None, None
        saved = self.phase_rounds.get(phase)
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
            ratchet.load(saved.get("ratchet"))
            self.say(f"{phase}: resumed after round {k} of at most {cap}")

        def _akey(k):
            return tuple(k) if isinstance(k, list) else k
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
                    again = {_akey(x) for x in v.get("keys") or ()}
                    for f in ("failures", "advisory", "gate_errors"):
                        v[f] = ([x for x in prev.get(f) or ()
                                 if _akey(g.fkey(x)) not in again]
                                + list(v.get(f) or ()))
                    v["keys"] = list({*map(_akey, prev.get("keys") or ()), *again})
                    v["checked"] = len(v["keys"])
                end_res[g.report_key] = v
                adv_now[g.report_key] = {_akey(g.fkey(f)): f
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
                    cur.pop(_akey(item), None)
                for f in v.get("advisory") or ():
                    cur[_akey(g.fkey(f))] = f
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
            self.regen_blurbs(fb["blurb"], only["blurb"])
        if fb["evidence"]:
            self.regen_evidence(fb["evidence"], only["evidence"])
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
        if self.is_cg:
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


def decorate(client, graph, topic, hyp_id, annotations, reannotate,
             workers, *, gates, qc_rounds=(3, 3), preload=None, ckpt=None,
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
    d = Decoration(client, graph, topic, hyp_id, annotations,
                   reannotate, workers, gates=gates,
                   preload=preload, ckpt=ckpt, log=log)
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
        # the live state, for the whole-graph review (stage 3)
        extras_out["decoration"] = d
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
        if g.advisory:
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
