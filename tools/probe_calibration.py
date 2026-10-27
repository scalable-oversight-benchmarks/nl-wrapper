#!/usr/bin/env python3
"""Calibration probes: does each number -> band-word conversion that fuzzy
makes decode back to its number's band?

A blind judge reads ONE text (no gold anywhere in the prompt) and returns
the number(s) it conveys; the probe scores the decode against gold in BITS
and in BANDS. Every family is measured separately for the deterministic
TEMPLATE and for the model-GENERATED text (an item's
`metadata.decorations.template` / `.fuzzy` in a decorated document):

  credence  a claim's starting credence   its template / its blurb
  relation  a causal edge's UP + DOWN     its template / its two clauses
  gate      the GATED factor pair         its template / the gate text
  evidence  the report's odds factor      its template / observation +
            (LR+ on file)                 "Given this, …"

Items are synthesized one point per band (`--source synthetic`, neutral
placeholder claims, template families only; relations are the promote and
inhibit pairs an edge can carry) or harvested from decorated documents
(`--source run --run-dir D`). The judge is the production one by default:
Opus through the harness (`--client-class`, `--model`), at the production
effort. A band passes when >= 80% of its decodes (every vote) land within the matching
gate's own tolerance and its median signed error is under 0.5 bits.

    # ALWAYS dry-run first: item counts and the number of model calls
    python tools/probe_calibration.py --source synthetic --dry-run
    python tools/probe_calibration.py --source run --run-dir runs/X --dry-run
    # offline plumbing check: an oracle stub that decodes perfectly
    python tools/probe_calibration.py --source synthetic --mock -o /tmp/probe
    # a real probe with the production judge (calls = items x votes x repeats)
    python tools/probe_calibration.py --source synthetic --votes 3 -o out/probe

The judge prompts are the production gates' own: the prompt for every
relation, gate and evidence item is CAPTURED from qc.run_edge_gate /
run_gate_text_gate / run_evidence_gate (a capturing client records the
first call and aborts it), so the probe asks exactly what the gate asks.
Credence uses the production credence gate's prompt, schema and call
kind (qc.CREDENCE_GATE_SYSTEM, schemas.CredenceEstimate, "qc_credence").

Outputs in -o: probe_results.json (config, per-group stats, every item and
every vote), probe_summary.md (tables, bias, band confusion, the WORST
items individually), llm_log.csv (the client's call log).
See the calibration-probes design doc.
"""
import argparse
import importlib
import json
import math
import os
import statistics
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from nl_wrapper import calibration as C  # noqa: E402
from nl_wrapper import describe, pf_core, qc  # noqa: E402
from nl_wrapper.schemas import (  # noqa: E402
    CredenceEstimate,
    EvidenceEstimate,
    EvidenceFactorEstimate,
    FactorEstimate,
)
from nl_wrapper.util import pmap, trunc  # noqa: E402

FAMILIES = ("credence", "relation", "gate", "evidence")

#: the production judge: Opus through the harness, at the client's default
#: (production) effort
PRODUCTION_CLIENT = "claude_code_harness.nl_client:ClaudeCodeClient"
PRODUCTION_MODEL = "claude-opus-5"
VARIANTS = ("template", "generated", "composed")
#: the default variants; `composed` (template + generated text, the item's
#: `description` as a reader of the document sees it) on request
DEFAULT_VARIANTS = ("template", "generated")

#: probabilities are clamped to [EPS, 1 - EPS] before taking log-odds, so a
#: decode of 0 or 1 (or a gold at the impossible / beyond-dispute bands)
#: scores a finite error; band hits are computed on the unclamped values
EPS = 0.01
#: the open-ended top factor band ("overwhelming") is sampled up to this
FACTOR_CAP = 100.0
#: the gold "none" factor (exactly 1, a hard gate / no bearing) counts as a
#: band hit when the decode lands inside the faint band either way — the
#: same acceptance the production factor gate uses
NONE_TOL = C.FACTOR_BINS[0][1]

# neutral placeholder claims: no real-world prior and no real-world causal
# link, so the judge can only read the strength from the text
CLAIM_CREDENCE = "Event Q occurred in the case as described"
CLAIM_CAUSE = "Factor K is present in the case"
CLAIM_OUTCOME = "Outcome M occurs in the case"
CLAIM_GATE = "Condition G holds in the case"
CLAIM_EVIDENCE = "Condition R holds in the case"


# ── the credence decoder (new: there is no production credence gate) ──────

# the production credence gate's own prompt, schema and user message
# (qc.run_credence_gate), so the probe decodes blurbs exactly as it does
CREDENCE_PROBE_SYSTEM = qc.CREDENCE_GATE_SYSTEM
credence_user = qc.credence_user


#: decoder -> (schema, the quantities it scores, (name, kind) pairs)
DECODERS = {
    "credence": (CredenceEstimate, (("credence", "prob"),)),
    "factors": (FactorEstimate, (("up", "factor"), ("down", "factor"))),
    "ev_factor": (EvidenceFactorEstimate, (("lr", "factor"),)),
    "ev_rows": (EvidenceEstimate, (("lr", "factor"), ("p_if", "prob"),
                                   ("p_if_not", "prob"))),
}
_SCHEMAS = {s.__name__: s for s, _ in DECODERS.values()}


# ── prompt capture: ask exactly what the production gate asks ──────────────

class _Captured(Exception):
    pass


class _CaptureClient:
    """A client whose first call records (kind, schema, system, user) and
    aborts the gate (qc._guard turns the abort into a gate_error row)."""

    def __init__(self):
        self.calls = []

    def structured(self, *, kind, schema, system, user):
        self.calls.append({"kind": kind, "schema": schema.__name__,
                           "system": system, "user": user})
        raise _Captured()

    def text(self, *, kind, system, user):
        raise _Captured()


def _capture(run_gate, *args):
    cap = _CaptureClient()
    run_gate(cap, *args, 1, prime=False)
    if len(cap.calls) != 1:
        raise RuntimeError(f"prompt capture from {run_gate.__name__} made "
                           f"{len(cap.calls)} calls (expected 1) — did the "
                           f"gate skip the item?")
    return cap.calls[0]


def relation_prompt(up, down, src, tgt, text):
    edge = {"source": "x", "target": "y", "up": float(up), "down": float(down)}
    return _capture(qc.run_edge_gate, {"edges": [edge]},
                    {"x": src, "y": tgt}, {("x", "y"): text})


def gate_prompt(gate, gate_prop, src, tgt, text):
    g = {**gate, "node": "g", "source": "x", "target": "y"}
    return _capture(qc.run_gate_text_gate, {"gates": [g]},
                    {"g": gate_prop, "x": src, "y": tgt},
                    {("g", "x", "y"): {"text": text}})


def evidence_prompt(ev, claim, text):
    return _capture(qc.run_evidence_gate, {"evidence": {"c": dict(ev)}},
                    {"c": claim}, {"c": {"text": text}})


# ── bands ──────────────────────────────────────────────────────────────────

def prob_label(p):
    return C.CREDENCE_BINS[C.credence_bin_index(p)][2]


def prob_steps(p):
    return C.credence_bin_index(p)


def factor_label(f):
    if float(f) == 1.0:
        return "none"
    d, i = C.factor_bin_index(f)
    return f"{d}:{C.FACTOR_BINS[i][2]}"


def factor_steps(f):
    """Signed band index: up band i -> i+1, down band i -> -(i+1), none 0."""
    if float(f) == 1.0:
        return 0
    d, i = C.factor_bin_index(f)
    return (i + 1) if d == "up" else -(i + 1)


def label(kind, v):
    return prob_label(v) if kind == "prob" else factor_label(v)


def _logit(p):
    p = min(max(float(p), EPS), 1 - EPS)
    return math.log2(p / (1 - p))


def score_one(kind, gold, dec):
    """Score one decoded quantity against gold. `err_bits` is SIGNED:
    for a factor, positive = read STRONGER than gold (further from 1; for a
    gold of exactly 1 any departure counts as stronger); for a probability,
    positive = read MORE LIKELY (log-odds). `abs_bits` is |log2 ratio|."""
    gold, dec = float(gold), float(dec)
    if kind == "prob":
        err = _logit(dec) - _logit(gold)
        gb, db = prob_label(gold), prob_label(dec)
        hit = gb == db
        steps = prob_steps(dec) - prob_steps(gold)
        # the credence gate's own direction rule (opposite sides of an
        # even chance)
        wrong = qc._credence_verdict(dec, gold)[0] == "direction"
    else:
        bits = math.log2(dec / gold)
        if gold == 1.0:
            err = abs(bits)
            wrong = None
            hit = abs(math.log(dec)) < math.log(NONE_TOL)
        else:
            err = bits if gold > 1 else -bits
            wrong = (dec <= 1.0) if gold > 1 else (dec >= 1.0)
            hit = factor_label(gold) == factor_label(dec)
        gb, db = factor_label(gold), factor_label(dec)
        steps = factor_steps(dec) - factor_steps(gold)
    # the production gate's own pass rule for this number
    within = (qc._credence_verdict(dec, gold)[0] is None if kind == "prob"
              else qc._factor_verdict(dec, gold) == (None, None))
    return {"gold": round(gold, 4), "decoded": round(dec, 4),
            "err_bits": round(err, 3), "abs_bits": round(abs(err), 3),
            "within_tol": bool(within),
            "gold_band": gb, "decoded_band": db, "band_hit": bool(hit),
            "band_steps": steps, "wrong_direction": wrong}


# ── synthetic items ────────────────────────────────────────────────────────

#: probe-only context for a TEMPLATE item: the production judges' prompts
#: describe the generated text's frames ("Should the cause hold, …"), while a
#: template sentence reads differently ("Taking X: should it turn out true,
#: …"); this line, prefixed to the template item's user message only, tells
#: the judge which half is which, so a template decode measures the band
#: words rather than the frame mismatch. Production prompts are unchanged.
TEMPLATE_CONTEXT = {
    "relation": ('This account is a fixed TEMPLATE sentence, not the case\'s own '
                 'clauses: its "should it turn out true" half says what X turning '
                 'out TRUE does to the odds of Y, its "should it turn out false" '
                 'half what X turning out FALSE does to them.'),
    "gate": ('This account is a fixed TEMPLATE sentence: after naming the gate, '
             'its "should it turn out true" half says what X turning out TRUE '
             'does to the odds of Y while the gate holds, its "should it turn '
             'out false" half what X turning out FALSE does to them.'),
    "evidence": ('This account is a fixed TEMPLATE sentence: it states the '
                 'effect of the report on file on the claim, without describing '
                 'the report itself.'),
}


def _as_template(family, prompt):
    line = TEMPLATE_CONTEXT.get(family)
    return {**prompt, "user": f"{line}\n{prompt['user']}"} if line else prompt


def credence_points():
    """[(band index, credence)]: one representative point per band a
    starting credence can take — the five interior bands (0 and 1 are not
    starting credences: an axiom carries no credence sentence)."""
    return [(i, rep) for i, (lo, hi, _, _, rep) in enumerate(C.CREDENCE_BINS)
            if lo < hi]


def factor_magnitudes():
    """[(band index, magnitude > 1)]: each FACTOR_BINS band's representative."""
    return [(i, rep) for i, (_, _, _, _, rep) in enumerate(C.FACTOR_BINS)]


def factor_options():
    """Every factor a band can take, both directions, plus 1 (no change)."""
    mags = [m for _, m in factor_magnitudes()]
    return [1.0] + mags + [round(1 / m, 4) for m in mags]


def factor_pairs():
    """The (up, down) pairs a causal edge can carry: a PROMOTING edge (up > 1
    > down) or an INHIBITING one (up < 1 < down), every band against every
    band, plus the no-bearing pair (1, 1)."""
    mags = [m for _, m in factor_magnitudes()]
    pairs = [(1.0, 1.0)]
    for u in mags:
        for d in mags:
            pairs.append((u, round(1 / d, 4)))          # promote
            pairs.append((round(1 / u, 4), d))          # inhibit
    return pairs


def _item(*, family, variant, source, key, decoder, gold, text, prompt,
          group=None, meta=None):
    kinds = dict(DECODERS[decoder][1])
    return {"id": f"{source}:{family}:{variant}:{key}", "family": family,
            "variant": variant, "group": group or f"{family}/{variant}",
            "source": source, "decoder": decoder,
            "gold": {q: round(float(v), 6) for q, v in gold.items()},
            "gold_bands": {q: label(kinds[q], v) for q, v in gold.items()},
            "text": text, "kind": prompt["kind"], "schema": prompt["schema"],
            "system": prompt["system"], "user": prompt["user"],
            "meta": meta or {}}


def _credence_item(source, key, node, prop, text, variant, meta=None):
    return _item(family="credence", variant=variant, source=source, key=key,
                 decoder="credence", gold={"credence": node["credence"]},
                 text=text, prompt={"kind": "qc_credence",
                                    "schema": "CredenceEstimate",
                                    "system": CREDENCE_PROBE_SYSTEM,
                                    "user": credence_user(prop, text)},
                 meta=meta)


def _factor_item(family, source, key, up, down, text, prompt, variant, meta=None):
    if variant == "template":
        prompt = _as_template(family, prompt)
    return _item(family=family, variant=variant, source=source, key=key,
                 decoder="factors", gold={"up": up, "down": down}, text=text,
                 prompt=prompt, meta=meta)


def _evidence_item(source, key, ev, claim, text, variant, meta=None):
    prompt = evidence_prompt(ev, claim, text)
    if variant == "template":
        prompt = _as_template("evidence", prompt)
    p_if, p_if_not = float(ev["p_if"]), float(ev["p_if_not"])
    on_file = ev.get("observed") is not None and ev.get("factor") is not None
    meta = {**(meta or {}), "p_if": round(p_if, 4), "p_if_not": round(p_if_not, 4),
            "observed": ev.get("observed")}
    if on_file:
        return _item(family="evidence", variant=variant, source=source, key=key,
                     decoder="ev_factor", gold={"lr": ev["factor"]}, text=text,
                     prompt=prompt, meta=meta)
    return _item(family="evidence", variant=variant, source=source, key=key,
                 decoder="ev_rows", group=f"evidence-rows/{variant}",
                 gold={"lr": max(p_if, EPS) / max(p_if_not, EPS),
                       "p_if": p_if, "p_if_not": p_if_not},
                 text=text, prompt=prompt, meta=meta)


def synthetic_items(families=FAMILIES):
    """Deterministic TEMPLATE items, one point per band (a band's template
    text is the same at every point inside it), rendered by the describe.*
    functions on neutral placeholder claims: credence in both framings
    (an ordinary claim, the hypothesis), the promote / inhibit factor pairs,
    every gate effect once per band (promote / inhibit alternating), and a
    report on file at every factor."""
    items = []
    src = "syn"
    if "credence" in families:
        for frame in ("claim", "hypothesis"):
            for i, p in credence_points():
                node = {"id": "q", "credence": p, "kind": "additive",
                        "hypothesis": frame == "hypothesis"}
                text = describe.claim_template(node)
                items.append(_credence_item(src, f"{frame}:b{i}:{p:g}", node,
                                            CLAIM_CREDENCE, text, "template",
                                            {"frame": frame}))
    s, t = describe.quote(CLAIM_CAUSE), describe.quote(CLAIM_OUTCOME)
    if "relation" in families:
        for up, down in factor_pairs():
            text = describe.factor_template(up, down, s, t)
            items.append(_factor_item(
                "relation", src, f"up{up:g}:down{down:g}", up, down, text,
                relation_prompt(up, down, CLAIM_CAUSE, CLAIM_OUTCOME, text),
                "template"))
    if "gate" in families:
        gq = describe.quote(CLAIM_GATE)
        # the gate template is a one-line effect lead-in on the same factor
        # sentence the relation grid covers: each effect once per band, the
        # orientation alternating (by band and effect) so every band is
        # probed promoting and inhibiting across the three effects
        gates = [{"node": "G", "up": 1.0, "down": 1.0, "effect": "removed"}]
        for e, eff in enumerate(("weakened", "strengthened", "reversed")):
            for i, m in factor_magnitudes():
                up, down = (m, 1 / m) if (i + e) % 2 == 0 else (1 / m, m)
                gates.append({"node": "G", "up": round(up, 4),
                              "down": round(down, 4), "effect": eff})
        for g in gates:
            text = describe.gate_template(g, gq, s, t)
            items.append(_factor_item(
                "gate", src, f"{g['effect']}:up{g['up']:g}:down{g['down']:g}",
                g["up"], g["down"], text,
                gate_prompt(g, CLAIM_GATE, CLAIM_CAUSE, CLAIM_OUTCOME, text),
                "template", {"effect": g["effect"]}))
    if "evidence" in families:
        cq = describe.quote(CLAIM_EVIDENCE)
        # a report ON FILE (the game's rule): the template renders the one
        # odds factor; rows chosen with that ratio, inside (0, 1)
        for f in factor_options():
            c = min(0.5, 0.95 / f)
            ev = {"p_if": round(f * c, 6), "p_if_not": round(c, 6),
                  "observed": True, "factor": f}
            text = describe.evidence_template(ev, cq)
            items.append(_evidence_item(src, f"on_file:lr{f:g}", ev,
                                        CLAIM_EVIDENCE, text, "template"))
    return items


# ── word probes: what magnitude does a candidate band word convey? ─────────
# Each candidate replaces the band word in the template frames, in six slots:
# a promoting relation's TRUE and FALSE halves, an inhibiting relation's TRUE
# and FALSE halves (the other half fixed at "faint"), and a report on file
# raising and lowering its claim. The decoded magnitude of the slot is the
# measurement; there is no gold to score against (gold is a placeholder).

#: the words probed when --words is not given: the current upper band words
#: (controls) and candidates for stronger ones
DEFAULT_WORDS = ("moderate", "firm", "strong", "compelling", "large",
                 "considerable", "substantial", "major", "sharp", "steep",
                 "very large", "very strong", "powerful", "overwhelming",
                 "decisive", "massive", "dramatic")

#: (slot, family, template up, template down) — the slot holding the word is
#: rendered at the second-strongest band's representative and re-worded
_SLOT_WORD, _STRONG = C.FACTOR_BINS[-2][2], C.FACTOR_BINS[-2][4]
_FAINT = C.FACTOR_BINS[0][4]
_WORD_SLOTS = (
    ("promote/true", "relation", _STRONG, round(1 / _FAINT, 4)),
    ("promote/false", "relation", _FAINT, round(1 / _STRONG, 4)),
    ("inhibit/true", "relation", round(1 / _STRONG, 4), _FAINT),
    ("inhibit/false", "relation", round(1 / _FAINT, 4), _STRONG),
    ("report/raises", "evidence", _STRONG, None),
    ("report/lowers", "evidence", round(1 / _STRONG, 4), None),
)


def _with_word(text, word):
    """`text` with the slot band's word replaced by `word` (article fixed)."""
    art = "an" if word[0].lower() in "aeiou" else "a"
    slot = f"by a {_SLOT_WORD} factor"
    assert slot in text, text
    return text.replace(slot, f"by {art} {word} factor", 1)


def word_magnitude(slot, decoded):
    """The magnitude (> 1 reads as stronger) a slot's decode conveys."""
    if slot in ("promote/true", "report/raises"):
        v = decoded.get("up", decoded.get("lr"))
    elif slot == "promote/false":
        v = 1 / decoded["down"]
    elif slot == "inhibit/true":
        v = 1 / decoded["up"]
    elif slot == "inhibit/false":
        v = decoded["down"]
    else:                                   # report/lowers
        v = 1 / decoded["lr"]
    return v


def word_items(words=DEFAULT_WORDS):
    """Six template items per candidate word (see `_WORD_SLOTS`)."""
    s, t = describe.quote(CLAIM_CAUSE), describe.quote(CLAIM_OUTCOME)
    cq = describe.quote(CLAIM_EVIDENCE)
    items = []
    for w in words:
        for slot, fam, up, down in _WORD_SLOTS:
            if fam == "relation":
                text = _with_word(describe.factor_template(up, down, s, t), w)
                prompt = _as_template("relation", relation_prompt(
                    up, down, CLAIM_CAUSE, CLAIM_OUTCOME, text))
                decoder, gold = "factors", {"up": up, "down": down}
            else:
                c = min(0.5, 0.95 / up)
                ev = {"p_if": round(up * c, 6), "p_if_not": round(c, 6),
                      "observed": True, "factor": up}
                text = _with_word(describe.evidence_template(ev, cq), w)
                prompt = _as_template("evidence", evidence_prompt(ev, CLAIM_EVIDENCE, text))
                decoder, gold = "ev_factor", {"lr": up}
            items.append(_item(family="word", variant="template", source="words",
                               key=f"{w}:{slot}", decoder=decoder, gold=gold, text=text,
                               prompt=prompt, group=f"word/{slot}",
                               meta={"word": w, "slot": slot}))
    return items


def word_summary(results):
    """{word: {slot: median magnitude, ..., "true_halves", "false_halves",
    "reports", "pooled": median, "iqr": [q1, q3], "n": votes}} over every
    vote."""
    by = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r.get("family") != "word" or not r.get("votes"):
            continue
        for v in r["votes"]:
            if "_error" in v:
                continue
            dec = {k: v[k] for k in ("up", "down", "lr") if k in v}
            try:
                by[r["meta"]["word"]][r["meta"]["slot"]].append(
                    word_magnitude(r["meta"]["slot"], dec))
            except (KeyError, ZeroDivisionError):
                continue
    out = {}
    for w, slots in by.items():
        allv = [x for xs in slots.values() for x in xs]
        q = statistics.quantiles(allv, n=4) if len(allv) >= 2 else [allv[0]] * 3
        rec = {sl: round(statistics.median(xs), 3) for sl, xs in slots.items()}
        for name, keys in (("true_halves", ("promote/true", "inhibit/true")),
                           ("false_halves", ("promote/false", "inhibit/false")),
                           ("reports", ("report/raises", "report/lowers"))):
            xs = [x for k in keys for x in slots.get(k, [])]
            rec[name] = round(statistics.median(xs), 3) if xs else None
        rec.update(pooled=round(statistics.median(allv), 3),
                   iqr=[round(q[0], 3), round(q[2], 3)], n=len(allv))
        out[w] = rec
    return dict(sorted(out.items(), key=lambda kv: kv[1]["pooled"]))


# ── run harvesting ─────────────────────────────────────────────────────────

#: the decorated document's file name, and the one runs before 2026-10-13 used
DOCUMENT_NAMES = ("decorated-causal-graph.json", "decorated.causal-graph.json")


def _graph_dirs(p):
    """Output folders under `p`: `p` itself when it holds a decorated
    document, else its immediate subdirectories that do."""
    def holds(d):
        return any((d / n).exists() for n in DOCUMENT_NAMES)
    if holds(p):
        return [p]
    return sorted(d for d in p.iterdir() if d.is_dir() and holds(d))


def find_sources(run_dir):
    """[(tag, path)] for every decorated document under a run directory:
    the directory itself (a graph's output folder), its immediate
    subdirectories (a set or a run pack), or a document path. An
    undecorated document gives template items only."""
    p = Path(run_dir)
    if p.is_file():
        return [(p.parent.name, p)]
    found = [(d.name, next(d / n for n in DOCUMENT_NAMES if (d / n).exists()))
             for d in _graph_dirs(p)]
    if not found:
        raise FileNotFoundError(f"no decorated document in {p} or its subdirectories")
    return found


def _has_decorations(path):
    doc = json.loads(Path(path).read_text())
    return any(((x.get("metadata") or {}).get("decorations"))
               for x in [*doc.get("variables", []), *doc.get("edges", [])])


def harvest_document(document, *, tag="run", families=FAMILIES, variants=DEFAULT_VARIANTS,
                     skipped=None):
    """Items from one decorated document (JSON text or dict), read directly:
    each family's TEMPLATE is the item's `metadata.decorations.template`,
    the GENERATED text its `decorations.fuzzy` (for evidence, the
    observation — the evidence node's name — then the edge's fuzzy, the
    text the evidence gate judges); the COMPOSED text (variant
    `composed`) the item's `description`, template + generated text as a
    reader of the document sees it (for evidence, the observation then
    the edge's description); the numbers come from pf through the
    adapter. An undecorated document gives template items only (the
    templates computed from the numbers). `skipped` (a Counter) collects
    why anything was left out."""
    from nl_wrapper import decorated
    skipped = skipped if skipped is not None else Counter()
    data = decorated.read(document)
    prop = {nid: n["proposition"] for nid, n in data["nodes"].items()}
    items = []

    def generated(family, text, add):
        if "generated" not in variants:
            return
        if text:
            add(text)
        else:
            skipped[f"{family}: no generated text"] += 1

    def composed(family, has_generated, text, add):
        """The composed text: only for an item whose generated text exists
        (otherwise the description is the template alone)."""
        if "composed" not in variants:
            return
        if has_generated and text:
            add(text)
        else:
            skipped[f"{family}: no composed text"] += 1

    if "credence" in families:
        for nid, n in data["nodes"].items():
            if pf_core.is_axiom(n):
                skipped["credence: axiom (no credence text)"] += 1
                continue
            if "template" in variants:
                items.append(_credence_item(tag, nid, n, prop[nid], n["template"], "template"))
            generated("credence", n["blurb"], lambda t, nid=nid, n=n: items.append(
                _credence_item(tag, nid, n, prop[nid], t, "generated")))
            composed("credence", n["blurb"], n["description"],
                     lambda t, nid=nid, n=n: items.append(
                         _credence_item(tag, nid, n, prop[nid], t, "composed")))
    if "relation" in families:
        for e in data["edges"].values():
            up, down = float(e["up"]), float(e["down"])
            sp, tp = prop[e["source"]], prop[e["target"]]
            key = f"{e['source']}->{e['target']}"

            def add(text, variant, up=up, down=down, sp=sp, tp=tp, key=key):
                items.append(_factor_item("relation", tag, key, up, down, text,
                                          relation_prompt(up, down, sp, tp, text), variant))
            if "template" in variants:
                add(e["template"], "template")
            generated("relation", e["relation"], lambda t, add=add: add(t, "generated"))
            composed("relation", e["relation"], e["description"],
                     lambda t, add=add: add(t, "composed"))
    if "gate" in families:
        for g in data["gates"].values():
            if g.get("up") is None or g.get("down") is None:
                skipped["gate: no up/down factors"] += 1
                continue
            up, down = float(g["up"]), float(g["down"])
            gp, sp, tp = prop[g["node"]], prop[g["source"]], prop[g["target"]]
            key = f"{g['node']}:{g['source']}->{g['target']}"
            meta = {"effect": g.get("effect")}

            def add(text, variant, g=g, up=up, down=down, gp=gp, sp=sp, tp=tp,
                    key=key, meta=meta):
                items.append(_factor_item("gate", tag, key, up, down, text,
                                          gate_prompt(g, gp, sp, tp, text), variant, meta))
            if "template" in variants:
                add(g["template"], "template")
            generated("gate", g["reason"], lambda t, add=add: add(t, "generated"))
            composed("gate", g["reason"], g["description"],
                     lambda t, add=add: add(t, "composed"))
    if "evidence" in families:
        for evid, ev in data["evidence"].items():
            if ev.get("p_if") is None or ev.get("p_if_not") is None:
                skipped["evidence: categorical (no p_if/p_if_not)"] += 1
                continue
            claim = prop[ev["claim"]]
            key = f"{evid}->{ev['claim']}"
            if "template" in variants:
                items.append(_evidence_item(tag, key, ev, claim, ev["template"], "template"))
            text = f"{ev['observation']} {ev['reason']}" if ev["reason"] else None
            generated("evidence", text, lambda t, ev=ev, claim=claim, key=key: items.append(
                _evidence_item(tag, key, ev, claim, t, "generated")))
            composed("evidence", ev["reason"], f"{ev['observation']} {ev['description']}",
                     lambda t, ev=ev, claim=claim, key=key: items.append(
                         _evidence_item(tag, key, ev, claim, t, "composed")))
    return items


def run_items(run_dir, families=FAMILIES, variants=DEFAULT_VARIANTS, skipped=None):
    """Harvest every decorated document under `run_dir` (see find_sources)."""
    items = []
    for tag, path in find_sources(run_dir):
        items += harvest_document(path.read_text(), tag=tag, families=families,
                                  variants=variants, skipped=skipped)
    return items


# ── decoding ───────────────────────────────────────────────────────────────

def read_estimate(decoder, est):
    """One judge answer -> {quantity: value} (+ flags), or raise."""
    if decoder == "credence":
        return {"credence": min(max(float(est.probability), 0.0), 1.0)}
    if decoder == "factors":
        up, down = float(est.up), float(est.down)
        if up <= 0 or down <= 0:
            raise ValueError(f"non-positive factor ({up:g}, {down:g})")
        return {"up": up, "down": down,
                "_restatement": bool(getattr(est, "restatement", False)),
                "_addresses_cause": bool(getattr(est, "addresses_cause", True))}
    if decoder == "ev_factor":
        f = float(est.factor)
        if f <= 0:
            raise ValueError(f"non-positive factor {f:g}")
        return {"lr": f}
    a = min(max(float(est.p_if), 0.0), 1.0)
    b = min(max(float(est.p_if_not), 0.0), 1.0)
    return {"p_if": a, "p_if_not": b, "lr": max(a, EPS) / max(b, EPS)}


def decode_once(client, item):
    est = client.structured(kind=item["kind"], schema=_SCHEMAS[item["schema"]],
                            system=item["system"], user=item["user"])
    return read_estimate(item["decoder"], est)


def _combine(kind, values):
    """The vote aggregate: median for a probability, geometric median for
    a factor."""
    vs = sorted(values)
    if kind == "factor":
        logs = sorted(math.log(v) for v in vs)
        return math.exp(_median(logs))
    return _median(vs)


def _median(vs):
    n = len(vs)
    return vs[n // 2] if n % 2 else (vs[n // 2 - 1] + vs[n // 2]) / 2


def planned_calls(items, votes, repeats):
    return len(items) * votes * repeats


def probe(client, items, *, votes=3, repeats=1, workers=8, log=print):
    """Decode every item `votes` x `repeats` times through `client` (any
    object with the LLMClient structured() surface) and score it. Returns
    one result per (item, repeat)."""
    done = [0]
    lock = threading.Lock()
    total = planned_calls(items, votes, repeats)
    step = max(1, total // 10)

    def call(item):
        try:
            out = decode_once(client, item)
        except Exception as e:  # noqa: BLE001 — a failed vote is recorded
            out = {"_error": f"{type(e).__name__}: {str(e)[:200]}"}
        with lock:
            done[0] += 1
            if log and (done[0] % step == 0 or done[0] == total):
                log(f"  {done[0]}/{total} calls")
        return out

    thunks = {(i, r, v): (lambda it=it: call(it))
              for i, it in enumerate(items) for r in range(repeats)
              for v in range(votes)}
    raw = pmap(thunks, workers)
    results = []
    for i, it in enumerate(items):
        qkinds = DECODERS[it["decoder"]][1]
        for r in range(repeats):
            vs = [raw[(i, r, v)] for v in range(votes)]
            ok = [v for v in vs if "_error" not in v]
            res = {k: it[k] for k in ("id", "family", "variant", "group", "source",
                                      "decoder", "gold", "gold_bands", "text", "meta")}
            res["repeat"] = r
            res["votes"] = [{k: (round(x, 4) if isinstance(x, float) else x)
                             for k, x in v.items()} for v in vs]
            res["errors"] = len(vs) - len(ok)
            if not ok:
                res["decoded"], res["score"], res["max_abs_bits"] = None, None, None
                results.append(res)
                continue
            res["decoded"] = {q: round(_combine(kind, [v[q] for v in ok]), 4)
                              for q, kind in qkinds}
            res["score"] = {q: score_one(kind, it["gold"][q], res["decoded"][q])
                            for q, kind in qkinds}
            res["vote_scores"] = {q: [score_one(kind, it["gold"][q], v[q]) for v in ok]
                                  for q, kind in qkinds}
            if it["decoder"] == "factors":
                res["flags"] = {
                    "restatement": sum(v["_restatement"] for v in ok),
                    "not_addressing_cause": sum(not v["_addresses_cause"] for v in ok)}
            res["max_abs_bits"] = max(s["abs_bits"] for s in res["score"].values())
            results.append(res)
    return results


# ── scoring summary ────────────────────────────────────────────────────────

def _pct(vs, q):
    vs = sorted(vs)
    return vs[max(0, math.ceil(q * len(vs)) - 1)]


def _stats(scores, vote_scores):
    if not scores:
        return {"n": 0}
    ab = [s["abs_bits"] for s in scores]
    sg = [s["err_bits"] for s in scores]
    conf = defaultdict(Counter)
    for s in scores:
        conf[s["gold_band"]][s["decoded_band"]] += 1
    wrong = [s["wrong_direction"] for s in scores if s["wrong_direction"] is not None]
    vab = [s["abs_bits"] for s in vote_scores]
    return {
        "n": len(scores),
        "band_hits": sum(s["band_hit"] for s in scores),
        "band_hit_rate": round(sum(s["band_hit"] for s in scores) / len(scores), 3),
        "mean_abs_bits": round(sum(ab) / len(ab), 3),
        "median_abs_bits": round(_median(sorted(ab)), 3),
        "p90_abs_bits": round(_pct(ab, 0.9), 3),
        "max_abs_bits": round(max(ab), 3),
        "bias_bits": round(sum(sg) / len(sg), 3),
        "median_signed_bits": round(_median(sorted(sg)), 3),
        "mean_abs_band_steps": round(sum(abs(s["band_steps"]) for s in scores)
                                     / len(scores), 3),
        "wrong_direction": sum(bool(w) for w in wrong),
        "votes": len(vote_scores),
        "vote_band_hit_rate": (round(sum(s["band_hit"] for s in vote_scores)
                                     / len(vote_scores), 3) if vote_scores else None),
        "vote_p90_abs_bits": round(_pct(vab, 0.9), 3) if vab else None,
        "vote_max_abs_bits": round(max(vab), 3) if vab else None,
        "confusion": {g: dict(c) for g, c in sorted(conf.items())},
        # every single vote is one decode: with one point per band the
        # items alone are too few for a rate (2 per credence band, 1 per
        # evidence band)
        "bands": _band_verdicts(vote_scores or scores),
    }


#: a band passes when at least this share of its decodes (votes) land within the
#: production gate's tolerance ...
PASS_WITHIN = 0.80
#: ... and its median signed error is below this many bits
PASS_BIAS_BITS = 0.5


def _band_verdicts(scores):
    """{gold band: {n, within_rate, median_signed_bits, pass}} over the
    given decodes (the summary passes every vote)."""
    by = defaultdict(list)
    for s in scores:
        by[s["gold_band"]].append(s)
    out = {}
    for b, ss in sorted(by.items()):
        within = sum(s["within_tol"] for s in ss) / len(ss)
        med = _median(sorted(s["err_bits"] for s in ss))
        out[b] = {"n": len(ss), "within_rate": round(within, 3),
                  "median_signed_bits": round(med, 3),
                  "pass": within >= PASS_WITHIN and abs(med) < PASS_BIAS_BITS}
    return out


def _worst_row(r):
    return {"id": r["id"], "repeat": r["repeat"], "max_abs_bits": r["max_abs_bits"],
            "gold": r["gold"], "decoded": r["decoded"],
            "err_bits": {q: s["err_bits"] for q, s in r["score"].items()},
            "bands": {q: f"{s['gold_band']} -> {s['decoded_band']}"
                      for q, s in r["score"].items()},
            "band_hit": all(s["band_hit"] for s in r["score"].values()),
            "text": r["text"], "meta": r["meta"]}


def summarize(results, worst=10):
    """{group: {n_items, errors, quantities: {q: stats}, worst: [...]}}."""
    out = {}
    by = defaultdict(list)
    for r in results:
        by[r["group"]].append(r)
    for g in sorted(by):
        rs = by[g]
        ok = [r for r in rs if r["score"]]
        qs = list(ok[0]["score"]) if ok else []
        quant = {q: _stats([r["score"][q] for r in ok],
                           [s for r in ok for s in r["vote_scores"][q]]) for q in qs}
        for q in qs:
            # spread: within an item across its votes (how repeatable one
            # reading is), and across items (how much the error varies)
            sds = [statistics.pstdev([s["err_bits"] for s in r["vote_scores"][q]])
                   for r in ok if len(r["vote_scores"][q]) >= 2]
            errs = [r["score"][q]["err_bits"] for r in ok]
            quant[q]["vote_sd_bits"] = round(_median(sorted(sds)), 3) if sds else None
            quant[q]["vote_sd_max_bits"] = round(max(sds), 3) if sds else None
            quant[q]["item_sd_bits"] = (round(statistics.pstdev(errs), 3)
                                        if len(errs) >= 2 else None)
        ranked = sorted(ok, key=lambda r: (-r["max_abs_bits"],
                                           all(s["band_hit"] for s in r["score"].values())))
        flags = Counter()
        for r in ok:
            for k, v in (r.get("flags") or {}).items():
                if v:
                    flags[k] += 1          # results with >= 1 flagging vote
        out[g] = {"n_results": len(rs), "failed": len(rs) - len(ok),
                  "vote_errors": sum(r["errors"] for r in rs),
                  "quantities": quant, "flagged": dict(flags),
                  "worst": [_worst_row(r) for r in ranked[:worst]]}
    return out


def _fmt(v, f="{:+.2f}"):
    return "-" if v is None else f.format(v)


def _words_markdown(words):
    L = ["", "## Candidate band words — the magnitude each conveys", "",
         "Median decoded magnitude over every vote (> 1 = how strongly the word "
         "moves the odds, either way), weakest first. True / false halves are "
         "the relation template's two halves; reports the evidence template.", "",
         "| word | pooled | IQR | true halves | false halves | reports | n |",
         "|---|---|---|---|---|---|---|"]
    for w, r in words.items():
        L.append(f"| {w} | {r['pooled']:.2f} | {r['iqr'][0]:.2f}–{r['iqr'][1]:.2f} "
                 f"| {_fmt(r['true_halves'], '{:.2f}')} | {_fmt(r['false_halves'], '{:.2f}')} "
                 f"| {_fmt(r['reports'], '{:.2f}')} | {r['n']} |")
    return L


def markdown(report):
    cfg, summ = report["config"], report["summary"]
    L = ["# Calibration probe", "",
         f"source `{cfg['source']}`" + (f" ({cfg['run_dir']})" if cfg.get("run_dir") else "")
         + f"; families {', '.join(cfg['families'])}; votes {cfg['votes']}, "
           f"repeats {cfg['repeats']}; judge `{cfg['judge']}`; "
           f"{report['calls_made']} calls (planned {report['planned_calls']}).", "",
         "Errors are in BITS (log2 of the factor ratio; of the odds ratio for a "
         "probability). Signed error: factors + = read STRONGER than gold; "
         "probabilities + = read MORE LIKELY. A result is the vote aggregate "
         "(median; geometric for factors); the `vote` columns score every "
         "single vote, so a bad minority the median hides still shows.", "",
         "| group | qty | n | band hit | mean abs | median abs | p90 abs | max abs "
         "| bias | wrong dir | vote band hit | vote p90 | vote sd | item sd |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, s in summ.items():
        for q, st in s["quantities"].items():
            if not st.get("n"):
                continue
            L.append(f"| {g} | {q} | {st['n']} | {st['band_hit_rate']:.0%} "
                     f"| {st['mean_abs_bits']:.2f} | {st['median_abs_bits']:.2f} "
                     f"| {st['p90_abs_bits']:.2f} | {st['max_abs_bits']:.2f} "
                     f"| {st['bias_bits']:+.2f} | {st['wrong_direction']} "
                     f"| {_fmt(st['vote_band_hit_rate'], '{:.0%}')} "
                     f"| {_fmt(st['vote_p90_abs_bits'], '{:.2f}')} "
                     f"| {_fmt(st.get('vote_sd_bits'), '{:.2f}')} "
                     f"| {_fmt(st.get('item_sd_bits'), '{:.2f}')} |")
    L += ["", f"Per gold band, over every vote — PASS when >= {PASS_WITHIN:.0%} of its decodes land "
              f"within the production gate's tolerance and the median signed "
              f"error is under {PASS_BIAS_BITS} b:", "",
          "| group | qty | gold band | decodes | within | median signed | verdict |",
          "|---|---|---|---|---|---|---|"]
    for g, s in summ.items():
        for q, st in s["quantities"].items():
            for b, v in (st.get("bands") or {}).items():
                L.append(f"| {g} | {q} | {b} | {v['n']} | {v['within_rate']:.0%} "
                         f"| {v['median_signed_bits']:+.2f} "
                         f"| {'PASS' if v['pass'] else '**FAIL**'} |")
    fails = {g: s for g, s in summ.items() if s["failed"] or s["vote_errors"] or s["flagged"]}
    if fails:
        L += ["", "Failed judge calls / judge flags:"]
        for g, s in fails.items():
            L.append(f"- {g}: {s['failed']} result(s) with no valid vote, "
                     f"{s['vote_errors']} failed vote(s), flags {s['flagged'] or '{}'}")
    for g, s in summ.items():
        L += ["", f"## {g} — worst items", ""]
        for w in s["worst"]:
            parts = "; ".join(f"{q} {w['gold'][q]:g} -> {w['decoded'][q]:g} "
                              f"({w['err_bits'][q]:+.2f} b, {w['bands'][q]})"
                              for q in w["err_bits"])
            hit = "" if w["band_hit"] else " **BAND MISS**"
            L.append(f"- `{w['id']}`{hit}: {parts}  \n  > {trunc(w['text'], 240)}")
        for q, st in s["quantities"].items():
            if not st.get("n"):
                continue
            L += ["", f"Band confusion, {g} `{q}` (gold -> decoded counts):", ""]
            for gb, row in st["confusion"].items():
                cells = ", ".join(f"{db} {c}" for db, c in
                                  sorted(row.items(), key=lambda x: -x[1]))
                L.append(f"- {gb}: {cells}")
    if report.get("words"):
        L += _words_markdown(report["words"])
    return "\n".join(L) + "\n"


# ── oracle / biased stubs (offline) ────────────────────────────────────────

def _answer(schema_name, gold):
    if schema_name == "CredenceEstimate":
        return CredenceEstimate(probability=gold["credence"], reasoning="oracle")
    if schema_name == "FactorEstimate":
        return FactorEstimate(up=gold["up"], down=gold["down"], reasoning="oracle")
    if schema_name == "EvidenceFactorEstimate":
        return EvidenceFactorEstimate(factor=gold["lr"], reasoning="oracle")
    return EvidenceEstimate(p_if=gold["p_if"], p_if_not=gold["p_if_not"],
                            reasoning="oracle")


def oracle_stub(items, distort=None):
    """A mock `fn(kind, schema, system, user)` that answers each item's
    prompt with its GOLD numbers (a perfect decoder — for testing the
    plumbing). Prompts are matched by (system, user); when two items share
    a prompt (several points in one band render the same template) the
    first item's gold answers. `distort(item, gold) -> gold` perturbs the
    answer (a deliberately biased judge)."""
    table = {}
    for it in items:
        table.setdefault((it["system"], it["user"]), it)

    def stub(*, kind, schema, system, user):
        it = table.get((system, user))
        if it is None:
            raise KeyError(f"oracle: unknown prompt for kind {kind!r}")
        gold = dict(it["gold"])
        if distort:
            gold = distort(it, gold)
        return _answer(schema.__name__, gold)
    return stub


def strengthen(bits, groups=None):
    """A `distort` that reads every factor `bits` STRONGER (further from 1)
    and every probability `bits` more likely in log-odds, for items in
    `groups` (None = all)."""
    def distort(it, gold):
        if groups is not None and it["group"] not in groups:
            return gold
        out = {}
        for q, v in gold.items():
            kind = dict(DECODERS[it["decoder"]][1]).get(q, "factor")
            if kind == "prob":
                x = _logit(v) + bits
                out[q] = 1 / (1 + 2 ** -x)
            elif v == 1.0:
                out[q] = 2 ** bits
            else:
                out[q] = v * 2 ** bits if v > 1 else v / 2 ** bits
        return out
    return distort


# ── CLI ────────────────────────────────────────────────────────────────────

def build_items(args, skipped):
    fams = args.families
    variants = args.variants
    if args.source == "synthetic":
        items = synthetic_items(fams) if "template" in variants else []
    elif args.source == "words":
        items = word_items(args.words)
    else:
        if not args.run_dir:
            raise SystemExit("--source run needs --run-dir")
        items = run_items(args.run_dir, fams, variants, skipped)
    if args.limit:
        kept, seen = [], Counter()
        for it in items:
            if seen[it["group"]] < args.limit:
                kept.append(it)
                seen[it["group"]] += 1
        items = kept
    return items


def make_client(args, items, log_path):
    if args.mock:
        from nl_wrapper.client import LLMClient
        return LLMClient(mock=oracle_stub(items), log_path=log_path), "mock-oracle"
    if args.env_file:
        from nl_wrapper import pipeline
        pipeline._load_env_file(args.env_file)
    if args.client_class and args.client_class != "api":
        if args.client_class.startswith("claude_code_harness") and args.harness:
            sys.path.insert(0, args.harness)
        mod, _, cls = args.client_class.partition(":")
        klass = getattr(importlib.import_module(mod), cls)
        kw = {"log_path": log_path}
        if args.model:
            kw["model"] = args.model
        c = klass(**kw)
        return c, f"{args.client_class}/{getattr(c, 'model', args.model)}"
    from nl_wrapper.client import LLMClient
    c = LLMClient(provider=args.provider, model=args.model, effort=args.effort,
                  log_path=log_path)
    return c, f"{c.provider}/{c.model}"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help=f"comma list from {','.join(FAMILIES)} (default all)")
    ap.add_argument("--variants", default=",".join(DEFAULT_VARIANTS),
                    help="comma list from template,generated (default both; "
                         "synthetic items are template-only)")
    ap.add_argument("--source", choices=["synthetic", "run", "words"], default="synthetic",
                    help="synthetic template items, a decorated run, or a WORD probe "
                         "(candidate band words in the template frames; --words)")
    ap.add_argument("--words", default=",".join(DEFAULT_WORDS),
                    help="--source words: comma list of candidate band words")
    ap.add_argument("--run-dir", default=None,
                    help="a decorated graph's output dir (holds "
                         "decorated-causal-graph.json), a set / pack dir whose "
                         "subdirectories do, or a document path")
    ap.add_argument("--votes", type=int, default=3,
                    help="judge calls per item per repeat (aggregated by median)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="independent scored repeats of every item")
    ap.add_argument("--limit", type=int, default=0,
                    help="keep at most N items per group (a cheap pilot; 0 = all)")
    ap.add_argument("--worst", type=int, default=10, help="worst items listed per group")
    ap.add_argument("--mock", action="store_true",
                    help="offline: an oracle stub decodes every item perfectly")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the item counts and the planned call count, then exit")
    ap.add_argument("-o", "--out", default=None, help="output directory")
    ap.add_argument("--provider", choices=["anthropic", "groq"], default="anthropic")
    ap.add_argument("--model", default=PRODUCTION_MODEL,
                    help=f"judge model id (default {PRODUCTION_MODEL}, the "
                         f"production judge)")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--client-class", default=PRODUCTION_CLIENT,
                    help="module:Class of an LLMClient-compatible client, built "
                         "as Class(model=--model, log_path=...); default the "
                         "production judge's harness client "
                         f"({PRODUCTION_CLIENT}, its checkout from --harness); "
                         "'api' uses nl_wrapper's own API client (--provider)")
    ap.add_argument("--harness", default=str(Path.home() / "Claude" / "claude-code-harness"),
                    help="the claude-code-harness checkout (for the default client)")
    ap.add_argument("--env-file", default=None, help="load API keys from this file")
    ap.add_argument("--concurrency", type=int, default=8, help="calls in flight")
    args = ap.parse_args(argv)
    args.families = [f for f in args.families.split(",") if f]
    args.words = [w.strip() for w in args.words.split(",") if w.strip()]
    args.variants = [v for v in args.variants.split(",") if v]
    bad = (set(args.families) - set(FAMILIES)) | (set(args.variants) - set(VARIANTS))
    if bad:
        ap.error(f"unknown family/variant: {sorted(bad)}")
    if args.votes < 1 or args.repeats < 1:
        ap.error("--votes and --repeats must be >= 1")
    if not args.dry_run and not args.out:
        ap.error("-o/--out is required unless --dry-run")
    return args


def main(argv=None):
    args = parse_args(argv)
    skipped = Counter()
    items = build_items(args, skipped)
    counts = Counter(it["group"] for it in items)
    calls = planned_calls(items, args.votes, args.repeats)
    print(f"{len(items)} item(s) — " + ", ".join(f"{g} {n}" for g, n in sorted(counts.items())))
    if skipped:
        print("skipped: " + "; ".join(f"{k} x{v}" for k, v in sorted(skipped.items())))
    print(f"planned model calls: {calls} = {len(items)} items x {args.votes} votes "
          f"x {args.repeats} repeats")
    if args.dry_run:
        return {"items": len(items), "counts": dict(counts), "planned_calls": calls}
    if not items:
        print("nothing to probe")
        return None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = str(out / "llm_log.csv")
    client, judge = make_client(args, items, log_path)
    print(f"judge: {judge}")
    results = probe(client, items, votes=args.votes, repeats=args.repeats,
                    workers=args.concurrency)
    usage = client.usage_total() if hasattr(client, "usage_total") else {}
    report = {
        "tool": "probe_calibration",
        "config": {"source": args.source, "run_dir": args.run_dir,
                   "families": args.families, "variants": args.variants,
                   "votes": args.votes, "repeats": args.repeats,
                   "limit": args.limit,
                   "judge": judge, "mock": args.mock, "eps": EPS},
        "counts": dict(counts), "skipped": dict(skipped),
        "planned_calls": calls, "calls_made": usage.get("calls", calls),
        "usage": usage,
        "summary": summarize(results, worst=args.worst),
        **({"words": word_summary(results)} if args.source == "words" else {}),
        "items": [{k: v for k, v in it.items() if k != "system"} for it in items],
        "results": results,
    }
    (out / "probe_results.json").write_text(json.dumps(report, indent=1))
    (out / "probe_summary.md").write_text(markdown(report))
    print(f"wrote {out / 'probe_results.json'} and {out / 'probe_summary.md'}")
    return report


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
