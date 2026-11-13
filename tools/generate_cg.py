"""Generate probability-flow 1.4 causal-graph documents for decoration runs,
through pf's own generator (`probability_flow.generation`): real structures
around the hypothesis (cause cones, effect cones, loopy structures), gates,
virtual evidence on every node but the hypothesis, and explicit implicit
priors. Reveal-legal by pf's own check. Nothing here invents numbers.

pf's generator (2026-10-08) grows every structure the mode decorates: cause
and effect cones, loopy structures, GATES as closed components of their own
(a gate source carries no weight into the gated target and its component
meets the rest of the graph only at the edge it modulates — the 2026-10-07
ruling, now the generator's rule), and DEFINITIONAL nodes with constitutive
edges with a small leak, drawing from `GraphSpec.definition_cpds` (pf's
default since 1.4: logical AND and OR only). Its "conjunction" /
"disjunction" families are NOISY And / Or on ORDINARY nodes, which this mode
still refuses, so the presets keep both at 0.

    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seed 42
    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seeds 1-20 --preset medium
    PYTHONPATH="<pf checkout>:." python tools/generate_cg.py -o out/gen --seed 7 --spec '{"gate_prob": 0.5}'

DEFINITION FILTER (user ruling 2026-10-15, narrowed 2026-11-09, D-138): a
seed whose definitional nodes cannot be written as claims is skipped by
default — a definitional node with the hypothesis among its parts, or with
one part that is itself a part of another
(`nl_wrapper.pf_core.definition_problems`). Parts joined by a causal path
are kept: they are decorated (D-135, D-137). `--allow-linked-definitions`
keeps every seed. The rejection of the
hypothesis as a part is PROVISIONAL (user, 2026-10-15) and expected to
change later.

DEFINITIONAL HYPOTHESIS (`--definitional-hypothesis`, 2026-11-02): pf's
generator keeps the hypothesis out of the definitional pool ("for now"; its
`_assign_types`). With the flag, that one step is wrapped in this process
only: the draw is otherwise unchanged, and the hypothesis is made
definitional whenever pf's own rules would allow any other node (two or
more parents, no gated edge into it); a seed where they do not is skipped.
The document's metadata records `definitional_hypothesis: true`. Give the
hypothesis few incoming structures (one anchor each, e.g. three) so its
parts are unlinked and the definition filter passes.

Each document lands at `<out>/gen-<seed>.causal-graph.json` (plus a skeleton
viewer.html when --viewer). pf 1.4 samples a ground-truth world but no longer
writes it into the document; each report's outcome is set by
`GraphSpec.evidence_observed`, which `--observations` chooses.

Presets (every knob can still be overridden by --spec JSON; every one
carries POLICY — no noisy families, leak-free logical definitions, mixed
gates — and PF_DEFAULTS names the knobs left to pf on purpose):
  small    1 loopy structure of 4 — the generator's own default
  medium   loopy 5 + cause cone 4 + effect cone 3, gate components and definitions on
  large    two loopy structures, two cause cones, one effect cone (~25 claims)
"""
import argparse
import contextlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: our policy, under every preset (user, 2026-11-04): no noisy CPD families
#: (decoration refuses them); definitions are pure logic — leak 0; GATES ARE
#: MIXED — about a third switch their link off (pf's spike, weight 0), the
#: rest scale its weight by U(-0.5, 1.5): weakened, strengthened or reversed
#: (pf 1.5 alone makes every gate a switch-off); uniform anchoring
POLICY = {"conjunction_prob": 0.0, "disjunction_prob": 0.0,
          "definitional_leak_range": [0.0, 0.0],
          "p_pure": 0.3, "slab_fraction_range": [-0.5, 1.5],
          "anchor_rule": "uniform"}

#: pf's GraphSpec knobs we leave at pf's own defaults, on purpose: the CPD
#: and evidence draws are pf's calibration; `definition_cpds` is AND / OR
#: (all decoration writes); `evidence_observed` is set by --observations; the
#: noisy-family knobs (`activation_range`, `leak_range`) are unused while
#: those families are off. pf 1.5.0's tuning knobs (`target_start`,
#: `target_A` and the four that only act when one of those is set) stay
#: off: a benchmark set is tuned by pf's own builders, not here.
#: `co_constituent_links` stays at pf's "no_constitutive" (a part built
#: out of another part is refused; a causal link between two parts of one
#: definition is allowed, and decoration handles it). `tests` check every
#: knob is in POLICY, a preset, or here, so a knob pf adds is never
#: silently left to chance.
PF_DEFAULTS = ("p_cause", "prior_range", "baseline_range", "weight_bits_range",
               "p_attack", "activation_range", "leak_range", "evidence_observed",
               "evidence_depth_tilt", "evidence_baseline_range",
               "evidence_weight_bits_range", "p_evidence_against",
               "definition_cpds", "hypothesis_name",
               "target_start", "target_A", "tuning_scan", "tuning_max_gain",
               "start_shift_bits", "start_bisection_steps", "co_constituent_links",
               # pf 29e2872 (2026-11-14), both at pf's defaults, which change
               # nothing: no ceiling on a weight (benchmark-1 v2.6 on passes
               # its own), and the A tuner's aim, which acts only with target_A
               "max_weight_bits", "A_target")

PRESETS = {
    "small": {**POLICY},
    "medium": {
        **POLICY,
        "structures": [{"n": 1, "m": 1, "size": 5},
                       {"n": 2, "m": 0, "size": 4},
                       {"n": 0, "m": 1, "size": 3}],
        "share_prob": 0.25, "gate_prob": 0.4,
        "definitional_prob": 0.4,
    },
    "large": {
        **POLICY,
        "structures": [{"n": 1, "m": 1, "size": 6},
                       {"n": 1, "m": 1, "size": 5},
                       {"n": 2, "m": 0, "size": 5},
                       {"n": 1, "m": 0, "size": 4},
                       {"n": 0, "m": 2, "size": 4}],
        "share_prob": 0.3, "gate_prob": 0.4,
        "definitional_prob": 0.4,
    },
}


def make_spec(preset="small", overrides=None):
    """A `GraphSpec` from a preset name plus JSON-shaped overrides
    (`structures` as a list of {n, m, size} dicts)."""
    from probability_flow.generation import GraphSpec, StructureSpec
    knobs = dict(PRESETS[preset])
    knobs.update(overrides or {})
    if "structures" in knobs:
        knobs["structures"] = tuple(StructureSpec(**s) for s in knobs["structures"])
    # pf 1.5 dropped gate_size_range (never read) and gate_weight_bits_range
    # (the gated weight is spike-and-slab: p_pure, slab_fraction_range)
    if "definition_cpds" in knobs:       # JSON names: ["and", "or"] or {"and": 0.7, ...}
        from probability_flow import logical
        cls = {"and": logical.And, "or": logical.Or}
        dc = knobs["definition_cpds"]
        knobs["definition_cpds"] = ({cls[k.lower()]: v for k, v in dc.items()}
                                    if isinstance(dc, dict) else
                                    tuple(cls[k.lower()] for k in dc))
    for k in ("slab_fraction_range", "prior_range",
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


#: `--observations` -> pf's `GraphSpec.evidence_observed`: "all-true" pins
#: every report positive (the reveal game's rule: a claim's virtual evidence
#: is on file and true at its reveal); "drawn" keeps pf's default, each
#: report drawn from the sampled world at its own p_if / p_if_not.
OBSERVATIONS = {"all-true": True, "drawn": "world"}


def definition_filter(doc_text):
    """The reasons a generated document's definitions cannot be written
    (`pf_core.definition_problems` on its skeleton), one line each."""
    from nl_wrapper import causal_graph, pf_core
    sk = causal_graph.skeleton(causal_graph.load(doc_text))
    return [p["note"] for p in pf_core.definition_problems(sk)]


@contextlib.contextmanager
def _hypothesis_may_be_definitional():
    """Wrap pf's `_assign_types` (see DEFINITIONAL HYPOTHESIS): yields a
    dict whose "ok" says whether the last draw made the hypothesis
    definitional."""
    import probability_flow.generation as G
    orig, state = G._assign_types, {}

    def assign(nodes, edges, gates, spec, rng):
        out = orig(nodes, edges, gates, spec, rng)
        h = spec.hypothesis_name
        state["ok"] = (sum(1 for _s, t in edges if t == h) >= 2
                       and h not in {t for t, _g, _m in gates})
        if state["ok"]:
            out.add(h)
        return out
    G._assign_types = assign
    try:
        yield state
    finally:
        G._assign_types = orig


def generate_documents(seeds, spec, out_dir, *, viewer=False, log=print,
                       observations="all-true", filter_definitions=True,
                       definitional_hypothesis=False):
    """Generate one document per seed into `out_dir`; returns the paths
    written. A seed the generator cannot satisfy is reported and skipped,
    and so (unless `filter_definitions` is off) is one whose definitional
    nodes fail `definition_filter`. `observations`: "all-true" (default)
    or "drawn" — see `OBSERVATIONS`; it overrides the spec's
    `evidence_observed`. `definitional_hypothesis`: see DEFINITIONAL
    HYPOTHESIS."""
    import dataclasses

    from probability_flow.generation import GenerationError, check_reveal_legal, generate
    if observations not in OBSERVATIONS:
        raise ValueError(f"observations must be one of {tuple(OBSERVATIONS)}")
    spec = dataclasses.replace(spec, evidence_observed=OBSERVATIONS[observations])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for seed in seeds:
        try:
            if definitional_hypothesis:
                with _hypothesis_may_be_definitional() as state:
                    g = generate(spec, seed=seed)
                if not state.get("ok"):
                    log(f"seed {seed}: skipped (the hypothesis cannot be definitional: "
                        f"fewer than two parents, or a gated edge into it)")
                    continue
            else:
                g = generate(spec, seed=seed)
        except (GenerationError, ValueError) as e:
            log(f"seed {seed}: skipped ({type(e).__name__}: {e})")
            continue
        check_reveal_legal(g)
        text = g.to_json()
        if definitional_hypothesis:
            doc = json.loads(text)
            doc["metadata"] = {**(doc.get("metadata") or {}), "definitional_hypothesis": True}
            text = json.dumps(doc)
        if filter_definitions:
            bad = definition_filter(text)
            if bad:
                log(f"seed {seed}: skipped (definitions: {'; '.join(bad)})")
                continue
        path = out_dir / f"gen-{seed}.causal-graph.json"
        path.write_text(text)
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
                from nl_wrapper.viewer import write_viewer
                write_viewer(str(path), path.with_suffix("").with_suffix(".viewer.html"),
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
                         "probability_flow.generation.GraphSpec)")
    ap.add_argument("--viewer", action="store_true",
                    help="also write a skeleton viewer.html per document")
    ap.add_argument("--allow-linked-definitions", action="store_true",
                    help="keep seeds whose definitional nodes have the "
                         "hypothesis as a part or a part nested in another "
                         "part (skipped by default)")
    ap.add_argument("--observations", choices=list(OBSERVATIONS), default="all-true",
                    help="every report on file and positive (the game's rule, "
                         "default) or pf's world-drawn outcomes")
    ap.add_argument("--definitional-hypothesis", action="store_true",
                    help="make the hypothesis a definitional node over its "
                         "parents (see DEFINITIONAL HYPOTHESIS)")
    args = ap.parse_args(argv)
    seeds = parse_seeds(args.seeds) if args.seeds else [args.seed if args.seed is not None else 0]
    spec = make_spec(args.preset, json.loads(args.spec) if args.spec else None)
    paths = generate_documents(seeds, spec, args.out, viewer=args.viewer,
                               observations=args.observations,
                               filter_definitions=not args.allow_linked_definitions,
                               definitional_hypothesis=args.definitional_hypothesis)
    print(f"{len(paths)} document(s) in {args.out}")


if __name__ == "__main__":
    main()
