"""Generate probability-flow 1.3 causal-graph documents for decoration runs,
through pf's own generator (`probability_flow.generate`): real structures
around the hypothesis (cause cones, effect cones, loopy structures), gates,
virtual evidence on every node but the hypothesis, explicit implicit priors,
and a sampled ground-truth world. Reveal-legal by pf's own check. Nothing
here invents numbers.

The generator's "conjunction" / "disjunction" families are NOISY And / Or,
which this mode refuses by ruling (no noisy CPDs yet), so the presets keep
both probabilities at 0 and every caused node is additive (independent
evidence, possibly gated). A definitional node (`logical` and/or over
constitutive edges) is not something pf's generator emits today; the
hand-built showcase (tools/make_showcase_graph.py) covers that structure.

    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seed 42
    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seeds 1-20 --preset medium
    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seed 7 --spec '{"gate_prob": 0.5}'

Each document lands at `<out>/gen-<seed>.causal-graph.json` (plus a skeleton
viewer.html when --viewer). The ground truth stays inside the document's
metadata, as pf stores it; nl_wrapper.causal_graph strips it before any prompt
is built and `write_back` carries it through untouched.

Presets (every knob can still be overridden by --spec JSON):
  small    1 loopy structure of 4 — the generator's own default
  medium   loopy 5 + cause cone 4 + effect cone 3, gates on
  large    two loopy structures, two cause cones, one effect cone (~25 claims)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PRESETS = {
    "small": {},
    "medium": {
        "structures": [{"n": 1, "m": 1, "size": 5},
                       {"n": 2, "m": 0, "size": 4},
                       {"n": 0, "m": 1, "size": 3}],
        "share_prob": 0.25, "gate_prob": 0.4,
    },
    "large": {
        "structures": [{"n": 1, "m": 1, "size": 6},
                       {"n": 1, "m": 1, "size": 5},
                       {"n": 2, "m": 0, "size": 5},
                       {"n": 1, "m": 0, "size": 4},
                       {"n": 0, "m": 2, "size": 4}],
        "share_prob": 0.3, "gate_prob": 0.4,
    },
}


def make_spec(preset="small", overrides=None):
    """A `GraphSpec` from a preset name plus JSON-shaped overrides
    (`structures` as a list of {n, m, size} dicts)."""
    from probability_flow.generate import GraphSpec, StructureSpec
    knobs = dict(PRESETS[preset])
    knobs.update(overrides or {})
    if "structures" in knobs:
        knobs["structures"] = tuple(StructureSpec(**s) for s in knobs["structures"])
    for k in ("gate_weight_bits_range", "prior_range", "baseline_range",
              "weight_bits_range", "activation_range", "leak_range",
              "evidence_fpr_range", "evidence_bits_range"):
        if k in knobs:
            knobs[k] = tuple(knobs[k])
    return GraphSpec(**knobs)


def _undirected_reach(start, links, nodes):
    seen, stack = set(), [start]
    adj = {n: set() for n in nodes}
    for s, t in links:
        if s in adj and t in adj:
            adj[s].add(t)
            adj[t].add(s)
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(adj[n] - seen)
    return seen


def _upstream(start, links):
    seen, stack = set(), [start]
    pred = {}
    for s, t in links:
        pred.setdefault(t, []).append(s)
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(pred.get(n, []))
    return seen


def disjoint_gates(doc, *, log=print):
    """Work around two generator bugs (ruling 2026-10-07) on a 1.3 document
    dict, in place, and return it:

    1. A gate source carries NO evidential edge into the gated edge's
       target: its own weight there is set to 0 (pf requires the gate
       source to remain a parent topologically — it "joins at weight 0" —
       so the structural edge stays; nl-wrapper reads a zero-weight gate
       edge as a pure gate and pf's renderer draws it as inert).
    2. Each gate's sub-graph is DISJOINT from the rest, like a 0.x
       undercutter's: the gate source keeps no other children, and it keeps
       an incoming edge only when that parent's whole upstream cone touches
       neither the main graph nor another gate's kept cone. A gate source
       left with no parents becomes a root whose prior is its starting
       credence on the ORIGINAL graph (pf reveal), so its number keeps its
       meaning. Nodes no longer connected to the hypothesis are dropped,
       with their evidence nodes.
    Implicit priors are left as written (0 on gate sources). The sampled
    world and the drawn observations are left untouched."""
    import probability_flow as pf
    from probability_flow import reveal
    from probability_flow.evidence import Evidence
    original = pf.CausalGraph.from_json(json.dumps(doc))
    credence = {v.id: float(reveal.starting_credence(v)) for v in original.variables
                if not isinstance(v, Evidence)}

    ev_ids = {v["id"] for v in doc["variables"] if "evidence_for" in v}
    claims = [v["id"] for v in doc["variables"] if v["id"] not in ev_ids]
    cpd_of = {c["variable"]: c for c in doc["cpds"]}
    gates = [(g["source"], g["modulates"], c["variable"])
             for c in doc["cpds"] for g in c["cpd"].get("gates", [])]
    hyp = doc["hypothesis"]
    for src, _mod, tgt in gates:
        if src == hyp:
            raise ValueError(f"the hypothesis {hyp} is a gate source (on the "
                             f"edge into {tgt}); its sub-graph cannot be made "
                             "disjoint — drop that gate instead")

    def links():
        return [(e["source"], e["target"]) for e in doc["edges"]
                if e["target"] not in ev_ids]

    def drop_edge(s, t):
        doc["edges"] = [e for e in doc["edges"] if not (e["source"] == s and e["target"] == t)]
        c = cpd_of.get(t)
        if c and c["cpd"]["type"] == "independent_evidence":
            c["cpd"]["parents"] = [p for p in c["cpd"]["parents"] if p != s]
            c["cpd"]["weights"].pop(s, None)
            c["cpd"]["gates"] = [g for g in c["cpd"].get("gates", [])
                                 if s not in (g["source"], g["modulates"])]
        log(f"  dropped edge {s} -> {t}")

    # 1. no evidential edge from the gate source into the target
    sources = {src for src, _m, _t in gates}
    for src, _mod, tgt in gates:
        w = cpd_of[tgt]["cpd"]["weights"].get(src, 0.0)
        if abs(w) > 1e-12:
            cpd_of[tgt]["cpd"]["weights"][src] = 0.0
            log(f"  {src} -> {tgt}: own weight {w:+.2f} bits -> 0 (pure gate)")
        # no other children either
        for s, t in links():
            if s == src and t != tgt:
                drop_edge(s, t)

    # 2. disjoint sub-arguments: the main graph is what the hypothesis
    #    reaches once every gate source is cut out of it
    main = _undirected_reach(hyp, [(s, t) for s, t in links()
                                   if s not in sources and t not in sources],
                             [n for n in claims if n not in sources])
    taken = set(main)
    for src, _mod, tgt in gates:
        kept = set()
        for s, t in list(links()):
            if t != src:
                continue
            cone = _upstream(s, [(a, b) for a, b in links() if b != src or a == s])
            if cone & taken:
                drop_edge(s, src)
            else:
                kept |= cone
        taken |= kept | {src}

    # a gate source left without parents becomes a root at its original
    # starting credence
    for src in sources:
        c = cpd_of[src]
        if c["cpd"]["type"] == "independent_evidence" and not c["cpd"]["parents"]:
            p = min(0.999, max(0.001, credence[src]))
            c["cpd"] = {"type": "table", "parents": [], "rows": [1.0 - p, p]}
            log(f"  {src}: now a root, prior {p:.3f} (its starting credence before)")

    # 3. drop whatever the hypothesis no longer reaches, evidence included
    reach = _undirected_reach(hyp, links(), claims)
    gone = [n for n in claims if n not in reach]
    for n in gone:
        gone += [v["id"] for v in doc["variables"] if v.get("evidence_for") == n]
    if gone:
        log(f"  dropped unreachable: {', '.join(sorted(set(gone)))}")
        gone_set = set(gone)
        doc["variables"] = [v for v in doc["variables"] if v["id"] not in gone_set]
        doc["edges"] = [e for e in doc["edges"]
                        if e["source"] not in gone_set and e["target"] not in gone_set]
        doc["cpds"] = [c for c in doc["cpds"] if c["variable"] not in gone_set]
    doc.setdefault("metadata", {})["gate_fix"] = "disjoint-gates (nl-wrapper tools/generate_cg.py)"
    return doc


def parse_seeds(text):
    """'7' -> [7]; '1-5' -> [1..5]; '1,4,9' -> [1, 4, 9]."""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def generate_documents(seeds, spec, out_dir, *, viewer=False, disjoint=False,
                       log=print):
    """Generate one document per seed into `out_dir`; returns the paths
    written. A seed the generator cannot satisfy is reported and skipped.
    `disjoint` applies `disjoint_gates` (gate sources carry no evidential
    edge and own a disjoint sub-graph); a seed whose hypothesis is a gate
    source is skipped under it."""
    import probability_flow as pf
    from probability_flow.generate import GenerationError, check_reveal_legal, generate
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for seed in seeds:
        try:
            g = generate(spec, seed=seed)
        except (GenerationError, ValueError) as e:
            log(f"seed {seed}: skipped ({type(e).__name__}: {e})")
            continue
        check_reveal_legal(g)
        if disjoint:
            try:
                fixed = disjoint_gates(json.loads(g.to_json()), log=log)
            except ValueError as e:
                log(f"seed {seed}: skipped ({e})")
                continue
            g = pf.CausalGraph.from_json(json.dumps(fixed))
            check_reveal_legal(g)
        path = out_dir / f"gen-{seed}.causal-graph.json"
        path.write_text(g.to_json())
        doc = json.loads(path.read_text())
        n_ev = sum("evidence_for" in v for v in doc["variables"])
        n_gates = sum(len(c["cpd"].get("gates", [])) for c in doc["cpds"])
        n_def = sum(1 for v in doc["variables"] if v.get("definitional"))
        log(f"seed {seed}: {len(doc['variables']) - n_ev} claims + {n_ev} evidence, "
            f"{len(doc['edges'])} edges, {n_gates} gate(s), {n_def} definition(s) "
            f"-> {path.name}")
        written.append(path)
        if viewer:
            try:
                from nl_wrapper import viewer as _viewer
                _viewer.write_viewer(str(path), path.with_suffix("").with_suffix(".viewer.html"),
                                     title=path.stem)
            except Exception as e:  # noqa: BLE001 — a convenience
                log(f"seed {seed}: viewer skipped ({e!r})")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-o", "--out", required=True, help="output directory")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--seeds", default=None, help="e.g. 1-20 or 3,5,8")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="small")
    ap.add_argument("--spec", default=None,
                    help="JSON overrides for GraphSpec knobs (see "
                         "probability_flow.generate.GraphSpec)")
    ap.add_argument("--viewer", action="store_true",
                    help="also write a skeleton viewer.html per document")
    ap.add_argument("--disjoint-gates", action="store_true",
                    help="work around the generator's gate bugs: a gate source "
                         "carries no evidential edge into the gated edge's "
                         "target and owns a sub-graph disjoint from the rest "
                         "(see disjoint_gates)")
    args = ap.parse_args(argv)
    seeds = parse_seeds(args.seeds) if args.seeds else [args.seed if args.seed is not None else 0]
    spec = make_spec(args.preset, json.loads(args.spec) if args.spec else None)
    paths = generate_documents(seeds, spec, args.out, viewer=args.viewer,
                               disjoint=args.disjoint_gates)
    print(f"{len(paths)} document(s) in {args.out}")


if __name__ == "__main__":
    main()
