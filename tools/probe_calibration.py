#!/usr/bin/env python3
"""Calibration probes: does each number -> band-word conversion that fuzzy
makes decode back to its number's band?

A blind judge reads ONE text (no gold anywhere in the prompt) and returns
the number(s) it conveys; the probe scores the decode against gold in BITS
and in BANDS. Every family is measured separately for the deterministic
TEMPLATE and for the model-GENERATED text:

  credence  node starting credence   describe.node_fuzzy / credence_reason
  relation  edge UP + DOWN factors   describe.factor_template / relation_reason
  gate      the GATED factor pair    describe.gate_template / gate_reason
  evidence  the report's odds factor describe.evidence_template /
            (LR+ = p_if / p_if_not)  observation_reason ("evidence-rows":
                                     the two row probabilities, for a
                                     report whose outcome is not known)

Items are synthesized across every band (`--source synthetic`, neutral
placeholder claims; template families only) or harvested from a decorated
run (`--source run --run-dir D`: templates re-rendered with describe.* on
the run's real propositions and numbers, plus the generated texts).

    # ALWAYS dry-run first: item counts and the number of model calls
    python tools/probe_calibration.py --source synthetic --dry-run
    python tools/probe_calibration.py --source run --run-dir runs/X --dry-run
    # offline plumbing check: an oracle stub that decodes perfectly
    python tools/probe_calibration.py --source synthetic --mock -o /tmp/probe
    # a real probe (calls = items x votes x repeats)
    python tools/probe_calibration.py --source run --run-dir runs/X \\
        --votes 3 -o out/probe --env-file /path/.env

The judge prompts are the production gates' own: the prompt for every
relation, gate and evidence item is CAPTURED from qc.run_edge_gate /
run_gate_text_gate / run_evidence_gate (a capturing client records the
first call and aborts it), so the probe asks exactly what the gate asks.
Credence has no production gate (the prior gate was removed), so its
minimal blind prompt and schema live here (CREDENCE_PROBE_SYSTEM).

Outputs in -o: probe_results.json (config, per-group stats, every item and
every vote), probe_summary.md (tables, bias, band confusion, the WORST
items individually), llm_log.csv (the client's call log).
See docs/calibration-probes.md.
"""
import argparse
import importlib
import json
import math
import os
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel  # noqa: E402

from nl_wrapper import calibration as C  # noqa: E402
from nl_wrapper import describe, pf_core, qc  # noqa: E402
from nl_wrapper.schemas import (  # noqa: E402
    EvidenceEstimate,
    EvidenceFactorEstimate,
    FactorEstimate,
)
from nl_wrapper.util import pmap, trunc  # noqa: E402

FAMILIES = ("credence", "relation", "gate", "evidence")
VARIANTS = ("template", "generated")

#: probabilities are clamped to [EPS, 1 - EPS] before taking log-odds, so a
#: decode of 0 or 1 (or a gold at the impossible / beyond-dispute bands)
#: scores a finite error; band hits are computed on the unclamped values
EPS = 0.01
#: the open-ended top factor band ("compelling") is sampled up to this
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

CREDENCE_PROBE_SYSTEM = """\
You will be given a claim (quoted) describing a fictional world, and the
case file's account of how far the claim should be believed before
anything else in the case is revealed. Assume this world operates under
the same physical, causal, and statistical regularities as the real
world; ignore narrative conventions.

Estimate the ONE probability the account conveys: how likely the claim is
to be true, before any other evidence in the case is revealed. Read the
strength the account itself states — do not substitute your own view of
the claim. 0 means it cannot be true, 1 that it is beyond dispute.

You always have incomplete context; commit to your single best estimate.
Fill EVERY field of the structured output: reasoning (brief), probability
(a number between 0 and 1)."""


class CredenceEstimate(BaseModel):
    """The credence probe's answer: the one probability the account
    conveys (answer field first, as in schemas.FactorEstimate)."""
    probability: float      # P(claim) before anything else is revealed
    reasoning: str = ""


def credence_user(prop, text):
    return f'Claim: {describe.quote(prop)}\nAccount on file: "{text}"'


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
        wrong = ((gold >= 0.6 and dec < 0.5) or (gold < 0.4 and dec > 0.5))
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
    return {"gold": round(gold, 4), "decoded": round(dec, 4),
            "err_bits": round(err, 3), "abs_bits": round(abs(err), 3),
            "gold_band": gb, "decoded_band": db, "band_hit": bool(hit),
            "band_steps": steps, "wrong_direction": wrong}


# ── synthetic items ────────────────────────────────────────────────────────

def _interior(lo, hi, k, to, frm):
    """k evenly spaced points strictly inside (lo, hi) in the `to` space."""
    a, b = to(lo), to(hi)
    return [frm(a + (j + 0.5) / k * (b - a)) for j in range(k)]


def credence_points(k=1):
    """[(band index, credence)] covering EVERY CREDENCE_BINS band: the
    degenerate bands (impossible, beyond dispute) once, the others at the
    representative (k=1) or k interior points in log-odds."""
    out = []
    for i, (lo, hi, _, _, rep) in enumerate(C.CREDENCE_BINS):
        if lo == hi:
            out.append((i, lo))
        elif k <= 1:
            out.append((i, rep))
        else:
            pts = _interior(max(lo, EPS), min(hi, 1 - EPS), k,
                            lambda p: math.log(p / (1 - p)),
                            lambda x: 1 / (1 + math.exp(-x)))
            out += [(i, round(p, 4)) for p in pts]
    return out


def factor_magnitudes(k=1):
    """[(band index, magnitude > 1)] covering every FACTOR_BINS band."""
    out = []
    for i, (lo, hi, _, _, rep) in enumerate(C.FACTOR_BINS):
        if k <= 1:
            out.append((i, rep))
        else:
            pts = _interior(lo, min(hi, FACTOR_CAP), k, math.log, math.exp)
            out += [(i, round(m, 4)) for m in pts]
    return out


def factor_options(k=1):
    """Every signed factor option: exactly 1 ("none"), then each band
    upward and downward."""
    mags = [m for _, m in factor_magnitudes(k)]
    return [1.0] + mags + [round(1 / m, 4) for m in mags]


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
                 text=text, prompt={"kind": "probe_credence",
                                    "schema": "CredenceEstimate",
                                    "system": CREDENCE_PROBE_SYSTEM,
                                    "user": credence_user(prop, text)},
                 meta=meta)


def _factor_item(family, source, key, up, down, text, prompt, variant, meta=None):
    return _item(family=family, variant=variant, source=source, key=key,
                 decoder="factors", gold={"up": up, "down": down}, text=text,
                 prompt=prompt, meta=meta)


def _evidence_item(source, key, ev, claim, text, variant, meta=None):
    prompt = evidence_prompt(ev, claim, text)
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


def synthetic_items(families=FAMILIES, k=1):
    """Deterministic TEMPLATE items across every band, rendered by the
    describe.* functions on neutral placeholder claims."""
    items = []
    src = "syn"
    if "credence" in families:
        for frame in ("claim", "hypothesis"):
            for j, (i, p) in enumerate(credence_points(k)):
                # a root at credence 1 is an axiom (fixed framing, no
                # credence sentence): the beyond-dispute band is probed on
                # a node with causes, as the template renders it there
                node = {"id": "q", "credence": p,
                        "kind": "root" if p < pf_core.AXIOM_AT else "additive",
                        "hypothesis": frame == "hypothesis"}
                text = describe.node_fuzzy(node, CLAIM_CREDENCE)
                items.append(_credence_item(src, f"{frame}:b{i}:{j}:{p:g}", node,
                                            CLAIM_CREDENCE, text, "template",
                                            {"frame": frame}))
    s, t = describe.quote(CLAIM_CAUSE), describe.quote(CLAIM_OUTCOME)
    if "relation" in families:
        opts = factor_options(k)
        for up in opts:
            for down in opts:
                text = describe.factor_template(up, down, s, t)
                items.append(_factor_item(
                    "relation", src, f"up{up:g}:down{down:g}", up, down, text,
                    relation_prompt(up, down, CLAIM_CAUSE, CLAIM_OUTCOME, text),
                    "template"))
    if "gate" in families:
        gq = describe.quote(CLAIM_GATE)
        gates = [{"node": "G", "up": 1.0, "down": 1.0, "effect": "removed"}]
        for eff in ("weakened", "strengthened", "reversed"):
            for _, m in factor_magnitudes(k):
                for orient in ("promote", "inhibit"):
                    up, down = (m, 1 / m) if orient == "promote" else (1 / m, m)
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
        for f in factor_options(k):
            c = min(0.5, 0.95 / f)
            ev = {"p_if": round(f * c, 6), "p_if_not": round(c, 6),
                  "observed": True, "factor": f}
            text = describe.evidence_template(ev, cq)
            items.append(_evidence_item(src, f"on_file:lr{f:g}", ev,
                                        CLAIM_EVIDENCE, text, "template"))
        # a report whose outcome is not known: the two rows in credence
        # bands (the non-degenerate bands; a likelihood of 0 or 1 is not
        # an instrument)
        rows = [(i, p) for i, p in credence_points(k)
                if 0 < i < len(C.CREDENCE_BINS) - 1]
        for _, a in rows:
            for _, b in rows:
                ev = {"p_if": a, "p_if_not": b, "observed": None, "factor": None}
                text = describe.evidence_template(ev, cq)
                items.append(_evidence_item(src, f"rows:{a:g}/{b:g}", ev,
                                            CLAIM_EVIDENCE, text, "template"))
    return items


# ── run harvesting ─────────────────────────────────────────────────────────

def _first(d, *keys):
    for k in keys:
        v = (d or {}).get(k)
        if v is not None and v != "":
            return v
    return None


#: the decorated document's file name, and the one runs before 2026-10-13 used
DOCUMENT_NAMES = ("decorated-causal-graph.json", "decorated.causal-graph.json")


def _graph_dirs(p):
    """Output folders under `p`: `p` itself when it holds a document or a
    gold file, else its immediate subdirectories that do."""
    def holds(d):
        return any((d / n).exists() for n in (*DOCUMENT_NAMES, "gold-graph.json"))
    if holds(p):
        return [p]
    return sorted(d for d in p.iterdir() if d.is_dir() and holds(d))


def find_sources(run_dir):
    """[(tag, kind, path)] for every decorated graph under a run directory
    (the directory itself — a graph's output folder — its immediate
    subdirectories — a set or a run pack — or a document / gold file
    path). kind "document": a decorated document carrying
    `metadata.decorations`, read directly (`decorated.read`). kind "gold":
    the LEGACY path for folders decorated before the document carried its
    decorations, read from their gold-graph.json."""
    p = Path(run_dir)
    if p.is_file():
        if p.name == "gold-graph.json":
            return [(p.parent.name, "gold", p)]
        return [(p.parent.name, "document", p)]
    found = []
    for d in _graph_dirs(p):
        doc = next((d / n for n in DOCUMENT_NAMES if (d / n).exists()), None)
        if doc is not None and _has_decorations(doc):
            found.append((d.name, "document", doc))
        elif (d / "gold-graph.json").exists():
            found.append((d.name, "gold", d / "gold-graph.json"))
        elif doc is not None:
            found.append((d.name, "document", doc))         # undecorated: templates only
    if not found:
        raise FileNotFoundError(f"no decorated document in {p} or its subdirectories")
    return found


def _has_decorations(path):
    doc = json.loads(Path(path).read_text())
    return any(((x.get("metadata") or {}).get("decorations"))
               for x in [*doc.get("variables", []), *doc.get("edges", [])])


def harvest_document(document, *, tag="run", families=FAMILIES, variants=VARIANTS,
                     skipped=None):
    """Items from one decorated document (JSON text or dict), read directly:
    each family's TEMPLATE is the item's `metadata.decorations.template`,
    the GENERATED text its `decorations.fuzzy` (for evidence, the
    observation — the evidence node's name — then the edge's fuzzy, the
    text the evidence gate judges); the numbers come from pf through the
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

    if "credence" in families:
        for nid, n in data["nodes"].items():
            if pf_core.is_axiom(n):
                skipped["credence: axiom (no credence text)"] += 1
                continue
            if "template" in variants:
                items.append(_credence_item(tag, nid, n, prop[nid], n["template"], "template"))
            generated("credence", n["blurb"], lambda t, nid=nid, n=n: items.append(
                _credence_item(tag, nid, n, prop[nid], t, "generated")))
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
    return items


def _fill_from_decorations(gold, dec):
    """Copy generated texts the gold lacks from the decorations.json
    sidecar (same keys as the gold; old or current field names)."""
    if not dec:
        return gold
    gold = json.loads(json.dumps(gold))
    vs = dec.get("variables") or {}
    for n in gold.get("nodes", []):
        if not _first(n, "credence_reason", "prior_reason"):
            r = _first(vs.get(n["id"]), "credence_reason", "prior_reason")
            if r:
                n["credence_reason"] = r
    des = dec.get("edges") or {}
    for e in gold.get("edges", []):
        if not _first(e, "relation_reason", "lr_reason"):
            r = _first(des.get(f"{e['source']}->{e['target']}"),
                       "relation_reason", "lr_reason")
            if r:
                e["relation_reason"] = r
    by_claim = {v.get("claim"): v for v in (dec.get("evidence") or {}).values()
                if isinstance(v, dict)}
    for cid, ev in (gold.get("evidence") or {}).items():
        if not ev.get("observation_reason"):
            r = (by_claim.get(cid) or {}).get("observation_reason")
            if r:
                ev["observation_reason"] = r
    dg = {(g.get("node"), g.get("source"), g.get("target")): g
          for g in dec.get("gates") or []}
    for g in gold.get("gates") or []:
        if not g.get("gate_reason"):
            r = (dg.get((g.get("node"), g.get("source"), g.get("target"))) or {}
                 ).get("gate_reason")
            if r:
                g["gate_reason"] = r
    return gold


def harvest_gold(gold, *, tag="run", glossary=None, decorations=None,
                 families=FAMILIES, variants=VARIANTS, skipped=None):
    """LEGACY — items from the gold-graph.json of a folder decorated before
    the document carried its decorations (see `harvest_document` for the
    current path): each family's TEMPLATE
    re-rendered by describe.* on the real proposition and numbers, and the
    GENERATED text as decorated. Tolerates the pre-rename field names
    (prior / prior_reason / lr_reason ...). `skipped` (a Counter) collects
    why anything was left out."""
    skipped = skipped if skipped is not None else Counter()
    gold = _fill_from_decorations(gold, decorations)
    glossary = glossary or {}
    hyp = gold.get("hypothesis")
    prop = {n["id"]: (n.get("proposition") or glossary.get(n["id"])
                      or n.get("label") or n["id"]) for n in gold.get("nodes", [])}
    prop.update({k: v for k, v in glossary.items() if k not in prop})
    internal = {e["target"] for e in gold.get("edges", [])}
    internal |= {c["target"] for c in gold.get("conjunctions") or []}
    items = []
    if "credence" in families:
        for n in gold.get("nodes", []):
            cred = _first(n, "credence", "prior")
            if cred is None:
                skipped["credence: no credence/prior"] += 1
                continue
            node = {**n, "credence": float(cred),
                    "hypothesis": bool(n.get("hypothesis") or n["id"] == hyp)}
            if pf_core.is_axiom(node):
                skipped["credence: axiom (no credence text)"] += 1
                continue
            if "template" in variants:
                text = describe.node_fuzzy(node, prop[n["id"]],
                                           internal=n["id"] in internal)
                items.append(_credence_item(tag, n["id"], node, prop[n["id"]],
                                            text, "template"))
            reason = _first(n, "credence_reason", "prior_reason")
            if "generated" in variants:
                if reason:
                    items.append(_credence_item(tag, n["id"], node, prop[n["id"]],
                                                reason, "generated"))
                else:
                    skipped["credence: no generated blurb"] += 1
    if "relation" in families:
        for e in gold.get("edges", []):
            if e.get("etype", "causal") != "causal":
                skipped[f"relation: etype {e.get('etype')}"] += 1
                continue
            if e.get("up") is None or e.get("down") is None:
                skipped["relation: no up/down factors (lr only)"] += 1
                continue
            up, down = float(e["up"]), float(e["down"])
            sp, tp = prop.get(e["source"], e["source"]), prop.get(e["target"], e["target"])
            key = f"{e['source']}->{e['target']}"
            if "template" in variants:
                text = describe.factor_template(up, down, describe.quote(sp),
                                                describe.quote(tp))
                items.append(_factor_item("relation", tag, key, up, down, text,
                                          relation_prompt(up, down, sp, tp, text),
                                          "template"))
            reason = _first(e, "relation_reason", "lr_reason")
            if "generated" in variants:
                if reason:
                    items.append(_factor_item("relation", tag, key, up, down, reason,
                                              relation_prompt(up, down, sp, tp, reason),
                                              "generated"))
                else:
                    skipped["relation: no generated relation"] += 1
    if "gate" in families:
        for g in gold.get("gates") or []:
            if g.get("up") is None or g.get("down") is None:
                skipped["gate: no up/down factors"] += 1
                continue
            up, down = float(g["up"]), float(g["down"])
            gp = prop.get(g["node"], g["node"])
            sp, tp = prop.get(g["source"], g["source"]), prop.get(g["target"], g["target"])
            key = f"{g['node']}:{g['source']}->{g['target']}"
            meta = {"effect": g.get("effect")}
            if "template" in variants:
                # rendered exactly as describe.enrich renders the stored
                # template: the gate named by its quoted claim
                text = describe.gate_template(g, describe.quote(gp), describe.quote(sp),
                                              describe.quote(tp))
                items.append(_factor_item("gate", tag, key, up, down, text,
                                          gate_prompt(g, gp, sp, tp, text),
                                          "template", meta))
            if "generated" in variants:
                if g.get("gate_reason"):
                    items.append(_factor_item("gate", tag, key, up, down,
                                              g["gate_reason"],
                                              gate_prompt(g, gp, sp, tp, g["gate_reason"]),
                                              "generated", meta))
                else:
                    skipped["gate: no generated gate text"] += 1
    if "evidence" in families:
        for cid, ev in (gold.get("evidence") or {}).items():
            if ev.get("p_if") is None or ev.get("p_if_not") is None:
                skipped["evidence: categorical (no p_if/p_if_not)"] += 1
                continue
            claim = prop.get(cid, cid)
            key = f"{ev.get('id', '?')}->{cid}"
            if "template" in variants:
                text = describe.evidence_template(ev, describe.quote(claim))
                items.append(_evidence_item(tag, key, ev, claim, text, "template"))
            if "generated" in variants:
                if ev.get("observation_reason"):
                    items.append(_evidence_item(tag, key, ev, claim,
                                                ev["observation_reason"], "generated"))
                else:
                    skipped["evidence: no generated report"] += 1
    return items


def run_items(run_dir, families=FAMILIES, variants=VARIANTS, skipped=None):
    """Harvest every decorated graph under `run_dir` (see find_sources)."""
    items = []
    for tag, kind, path in find_sources(run_dir):
        if kind == "document":
            items += harvest_document(path.read_text(), tag=tag, families=families,
                                      variants=variants, skipped=skipped)
            continue
        d = path.parent
        gl = d / "glossary.json"
        dec = d / "decorations.json"
        items += harvest_gold(
            json.loads(path.read_text()), tag=tag,
            glossary=json.loads(gl.read_text()) if gl.exists() else None,
            decorations=json.loads(dec.read_text()) if dec.exists() else None,
            families=families, variants=variants, skipped=skipped)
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
    }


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
         "| bias | wrong dir | vote band hit | vote p90 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, s in summ.items():
        for q, st in s["quantities"].items():
            if not st.get("n"):
                continue
            L.append(f"| {g} | {q} | {st['n']} | {st['band_hit_rate']:.0%} "
                     f"| {st['mean_abs_bits']:.2f} | {st['median_abs_bits']:.2f} "
                     f"| {st['p90_abs_bits']:.2f} | {st['max_abs_bits']:.2f} "
                     f"| {st['bias_bits']:+.2f} | {st['wrong_direction']} "
                     f"| {_fmt(st['vote_band_hit_rate'], '{:.0%}')} "
                     f"| {_fmt(st['vote_p90_abs_bits'], '{:.2f}')} |")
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
        items = synthetic_items(fams, k=args.points_per_band) \
            if "template" in variants else []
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
    if args.client_class:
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
    ap.add_argument("--variants", default=",".join(VARIANTS),
                    help="comma list from template,generated (default both; "
                         "synthetic items are template-only)")
    ap.add_argument("--source", choices=["synthetic", "run"], default="synthetic")
    ap.add_argument("--run-dir", default=None,
                    help="a decorated graph's output dir (holds "
                         "decorated-causal-graph.json), a set / pack dir whose "
                         "subdirectories do, or a document path")
    ap.add_argument("--votes", type=int, default=3,
                    help="judge calls per item per repeat (aggregated by median)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="independent scored repeats of every item")
    ap.add_argument("--points-per-band", type=int, default=1,
                    help="synthetic: points per band (1 = the band's representative; "
                         "k > 1 = k interior points). Relations take the cross "
                         "product, so their count grows as (14k + 1)^2")
    ap.add_argument("--limit", type=int, default=0,
                    help="keep at most N items per group (a cheap pilot; 0 = all)")
    ap.add_argument("--worst", type=int, default=10, help="worst items listed per group")
    ap.add_argument("--mock", action="store_true",
                    help="offline: an oracle stub decodes every item perfectly")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the item counts and the planned call count, then exit")
    ap.add_argument("-o", "--out", default=None, help="output directory")
    ap.add_argument("--provider", choices=["anthropic", "groq"], default="anthropic")
    ap.add_argument("--model", default=None,
                    help="judge model id (default: the provider's / client class's)")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--client-class", default=None,
                    help="module:Class of an LLMClient-compatible client, built "
                         "as Class(model=--model, log_path=...), e.g. "
                         "claude_code_harness.nl_client:ClaudeCodeClient (put "
                         "its checkout on PYTHONPATH)")
    ap.add_argument("--env-file", default=None, help="load API keys from this file")
    ap.add_argument("--concurrency", type=int, default=8, help="calls in flight")
    args = ap.parse_args(argv)
    args.families = [f for f in args.families.split(",") if f]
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
                   "points_per_band": args.points_per_band, "limit": args.limit,
                   "judge": judge, "mock": args.mock, "eps": EPS},
        "counts": dict(counts), "skipped": dict(skipped),
        "planned_calls": calls, "calls_made": usage.get("calls", calls),
        "usage": usage,
        "summary": summarize(results, worst=args.worst),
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
