"""Generate probability-flow 1.3 causal-graph documents for decoration runs,
through pf's own generator (`probability_flow.generate`): real structures
around the hypothesis (cause cones, effect cones, loopy structures), gates,
virtual evidence on every node but the hypothesis, explicit implicit priors,
and a sampled ground-truth world. Reveal-legal by pf's own check. Nothing
here invents numbers.

pf's generator (2026-10-08) grows every structure the mode decorates: cause
and effect cones, loopy structures, GATES as closed components of their own
(a gate source carries no weight into the gated target and its component
meets the rest of the graph only at the edge it modulates — the 2026-10-07
ruling, now the generator's rule), and DEFINITIONAL nodes with constitutive
edges under logical and / or / at_least / exactly / at_most with a small
leak. Its "conjunction" / "disjunction" families are NOISY And / Or on
ORDINARY nodes, which this mode still refuses, so the presets keep both at 0.

    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seed 42
    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seeds 1-20 --preset medium
    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seed 7 --spec '{"gate_prob": 0.5}'

Each document lands at `<out>/gen-<seed>.causal-graph.json` (plus a skeleton
viewer.html when --viewer). The ground truth stays inside the document's
metadata, as pf stores it; nl_wrapper.causal_graph strips it before any prompt
is built and `write_back` carries it through untouched.

Presets (every knob can still be overridden by --spec JSON):
  small    1 loopy structure of 4 — the generator's own default
  medium   loopy 5 + cause cone 4 + effect cone 3, gate components and definitions on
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
        "share_prob": 0.25, "gate_prob": 0.4, "gate_size_range": [1, 3],
        "definitional_prob": 0.4,
        # no noisy CPD families (the mode refuses them); uniform anchoring
        "conjunction_prob": 0.0, "disjunction_prob": 0.0, "anchor_rule": "uniform",
    },
    "large": {
        "structures": [{"n": 1, "m": 1, "size": 6},
                       {"n": 1, "m": 1, "size": 5},
                       {"n": 2, "m": 0, "size": 5},
                       {"n": 1, "m": 0, "size": 4},
                       {"n": 0, "m": 2, "size": 4}],
        "share_prob": 0.3, "gate_prob": 0.4, "gate_size_range": [1, 3],
        "definitional_prob": 0.4,
        "conjunction_prob": 0.0, "disjunction_prob": 0.0, "anchor_rule": "uniform",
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
    for k in ("gate_weight_bits_range", "gate_size_range", "prior_range",
              "baseline_range", "weight_bits_range", "activation_range", "leak_range",
              "definitional_leak_range", "evidence_baseline_range",
              "evidence_weight_bits_range"):
        if k in knobs:
            knobs[k] = tuple(knobs[k])
    return GraphSpec(**knobs)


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


OBSERVATIONS = ("all-true", "drawn")


def observe_all_true(graph):
    """Pin every evidence node to a POSITIVE report (the reveal game's rule:
    a claim's virtual evidence is on file and true at its reveal). pf's
    generator draws each report from the sampled world instead — about
    three in four come back negative — and offers no knob for it, so the
    document is corrected here before it is written. Returns the graph."""
    from probability_flow.evidence import Evidence
    for v in graph.variables:
        if isinstance(v, Evidence):
            v.observe(True)
    return graph


def generate_documents(seeds, spec, out_dir, *, viewer=False, log=print,
                       observations="all-true"):
    """Generate one document per seed into `out_dir`; returns the paths
    written. A seed the generator cannot satisfy is reported and skipped.
    `observations`: "all-true" (default; see `observe_all_true`) or
    "drawn" (pf's world-sampled outcomes, kept as generated)."""
    from probability_flow.generate import GenerationError, check_reveal_legal, generate
    if observations not in OBSERVATIONS:
        raise ValueError(f"observations must be one of {OBSERVATIONS}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for seed in seeds:
        try:
            g = generate(spec, seed=seed)
        except (GenerationError, ValueError) as e:
            log(f"seed {seed}: skipped ({type(e).__name__}: {e})")
            continue
        if observations == "all-true":
            observe_all_true(g)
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
    ap.add_argument("--observations", choices=OBSERVATIONS, default="all-true",
                    help="every report on file and positive (the game's rule, "
                         "default) or pf's world-drawn outcomes")
    args = ap.parse_args(argv)
    seeds = parse_seeds(args.seeds) if args.seeds else [args.seed if args.seed is not None else 0]
    spec = make_spec(args.preset, json.loads(args.spec) if args.spec else None)
    paths = generate_documents(seeds, spec, args.out, viewer=args.viewer,
                               observations=args.observations)
    print(f"{len(paths)} document(s) in {args.out}")


if __name__ == "__main__":
    main()
