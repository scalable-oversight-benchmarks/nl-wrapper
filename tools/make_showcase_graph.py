"""A 20-claim probability-flow 1.2 skeleton showcasing every structure the
causal-graph mode decorates, written to examples/showcase-20.causal-graph.json.

    PYTHONPATH="<pf 1.2 checkout>:." python tools/make_showcase_graph.py

Built through pf's own API (a valid 1.3 document: weights in BITS, gates by
`weight_when_gated`), and reveal-legal by pf's own `check_reveal_legal`:
every claim carries virtual evidence EXCEPT the hypothesis (it is what we
infer), and every claim writes its implicit prior explicitly — 0.5 by
prescription, 0 on a GATE node (an unrevealed gate is as good as absent: the
edge it gates decorates at its own weight until the gate is revealed). The
reveal-game numbers (starting credence, composite baseline) are NOT written
anywhere: pf's `probability_flow.reveal` computes them from the document.
The hypothesis's baseline is tuned so its starting credence — the number told
to the judge before any reveal, `reveal.starting_credence(H)` — is 0.5.

Topology (radial: everything meets at the hypothesis H):
  strand A  A0 -> A1 -> A2 -> H            depth-3 chain; A2 -> H HARD-gated by G1
  strand B  B = and(B1, B2) -> H           definitional AND; part B2 is also a cause of C2
  strand C  C1 (+), C3 (-), B2 (+) -> C2 -> H   a three-parent additive claim with an
                                           inhibiting co-parent; C2 -> H STRENGTHENED by
                                           gate G2, which also carries its own weight
  strand D  D = or(D1, D2) -> H (inhibits) definitional OR, an inhibiting edge into H
  effects   H -> E1 <- K                   an effect with a co-cause (collider)
            H -> E2 -> E3                  an effect chain; H -> E2 REVERSED by gate G3
Every claim has one binary evidence node with its own instrument label.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import probability_flow as pf  # noqa: E402
from probability_flow import Gate, IndependentEvidence, logical  # noqa: E402

Q_DEFAULT = 0.5
Q_GATE = 0.0            # pf reveal's rule for a gate source
GATES = ("G1", "G2", "G3")
H_TARGET = 0.5          # the hypothesis's starting credence (what the judge
                        # is told before any reveal)


def bits(ratio):
    """A weight in bits from the odds ratio the showcase was designed in."""
    return math.log2(ratio)


def h_starting_credence(g):
    """`reveal.starting_credence(H)`: H's marginal with every parent at q."""
    from probability_flow import reveal
    return float(reveal.starting_credence(g["H"]))


def tune_h_baseline(target=H_TARGET, iters=60):
    """The H baseline that puts H's starting credence at `target`
    (bisection; it is monotone in the baseline)."""
    lo, hi = 1e-6, 1 - 1e-6
    for _ in range(iters):
        mid = (lo + hi) / 2
        if h_starting_credence(build(h_baseline=mid)) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def build(h_baseline=None):
    """The skeleton; `h_baseline=None` tunes H's baseline for H_TARGET."""
    if h_baseline is None:
        h_baseline = tune_h_baseline()
    g = pf.CausalGraph("Showcase: twenty claims, every structure")

    def var(vid, name):
        return g.add(pf.Variable(name, id=vid))

    def definition(vid, name):
        return g.add(pf.Definition(name, id=vid))

    # ── strand A: a depth-3 chain with a hard gate on the last edge ──
    a0 = var("A0", "A0 — root of strand A")
    a1 = var("A1", "A1 — intermediate claim, caused by A0")
    a2 = var("A2", "A2 — the claim that acts on H")
    g1 = var("G1", "G1 — hard gate on A2 -> H (an undercutter)")
    # ── strand B: a definitional AND whose part B2 is also a cause elsewhere ──
    b1 = var("B1", "B1 — first part of B")
    b2 = var("B2", "B2 — second part of B; also a cause of C2")
    b = definition("B", "B — holds exactly when B1 AND B2 hold")
    # ── strand C: three co-parents, one inhibiting; a strengthening gate with
    #    its own weight ──
    c1 = var("C1", "C1 — promoting cause of C2")
    c3 = var("C3", "C3 — inhibiting cause of C2")
    c2 = var("C2", "C2 — outcome of C1, C3 and B2; acts on H")
    g2 = var("G2", "G2 — strengthening gate on C2 -> H, with a weight of its own")
    # ── strand D: a definitional OR, inhibiting H ──
    d1 = var("D1", "D1 — first way D can hold")
    d2 = var("D2", "D2 — second way D can hold")
    d = definition("D", "D — holds when D1 OR D2 holds")
    # ── the hypothesis ──
    h = var("H", "H — the question under debate")
    # ── effects ──
    k = var("K", "K — a co-cause of the effect E1 (collider with H)")
    e1 = var("E1", "E1 — an effect of H, also caused by K")
    e2 = var("E2", "E2 — an effect of H; H -> E2 reversed by gate G3")
    e3 = var("E3", "E3 — an effect of E2 (depth-2 effect chain)")
    g3 = var("G3", "G3 — reversing gate on H -> E2")

    # roots
    for v, p in ((a0, .55), (g1, .30), (b1, .60), (b2, .45), (c1, .35),
                 (c3, .40), (g2, .25), (d1, .20), (d2, .30), (k, .35), (g3, .20)):
        v.set_prior(p)
    # definitional nodes
    b1.constitutes(b)
    b2.constitutes(b)
    b.set_cpd(logical.And(over=[b1, b2]))
    d1.constitutes(d)
    d2.constitutes(d)
    d.set_cpd(logical.Or(over=[d1, d2]))
    # additive claims
    a0.causes(a1)
    a1.set_cpd(IndependentEvidence(baseline=.25, weights={a0: bits(3.0)}))
    a1.causes(a2)
    a2.set_cpd(IndependentEvidence(baseline=.20, weights={a1: bits(6.0)}))
    c1.causes(c2)
    c3.causes(c2)
    b2.causes(c2)
    c2.set_cpd(IndependentEvidence(baseline=.30,
                                   weights={c1: bits(4.0), c3: bits(0.2), b2: bits(2.0)}))
    a2.causes(h)
    g1.causes(h)
    b.causes(h)
    c2.causes(h)
    g2.causes(h)
    d.causes(h)
    h.set_cpd(IndependentEvidence(
        baseline=h_baseline,
        weights={a2: bits(9.0), b: bits(12.0), c2: bits(5.0), d: bits(0.125),
                 g2: bits(1.5)},
        gates=[Gate(g1, modulates=a2, weight_when_gated=0.0),          # removed
               Gate(g2, modulates=c2, weight_when_gated=bits(40.0))]))  # strengthened
    h.causes(e1)
    k.causes(e1)
    e1.set_cpd(IndependentEvidence(baseline=.10, weights={h: bits(10.0), k: bits(3.0)}))
    h.causes(e2)
    g3.causes(e2)
    e2.set_cpd(IndependentEvidence(baseline=.15, weights={h: bits(7.0)},
                                   gates=[Gate(g3, modulates=h,
                                               weight_when_gated=bits(0.25))]))  # reversed
    e2.causes(e3)
    e3.set_cpd(IndependentEvidence(baseline=.20, weights={e2: bits(5.0)}))

    # one binary evidence node per claim, each with its own instrument
    evidence = {
        "A0": ("ledger", .85, .20), "A1": ("witness", .70, .30),
        "A2": ("survey", .90, .10), "G1": ("registry", .80, .25),
        "B1": ("inspection", .75, .20), "B2": ("log", .65, .35),
        "B": ("assay", .80, .15), "C1": ("deposition", .70, .25),
        "C3": ("audit", .85, .30), "C2": ("memo", .60, .40),
        "G2": ("photograph", .90, .20), "D1": ("receipt", .75, .25),
        "D2": ("roster", .65, .30), "D": ("manifest", .80, .20),
        "K": ("affidavit", .80, .20),                 # H: none — it is what we infer
        "E1": ("gauge", .90, .15), "E2": ("sample", .75, .25),
        "E3": ("letter", .60, .35), "G3": ("minutes", .85, .25),
    }
    for vid, (label, p_if, p_if_not) in evidence.items():
        g[vid].add_evidence(label, p_if=p_if, p_if_not=p_if_not)

    g.hypothesis = h
    g.produced_by = {"library": f"probability-flow {pf.__version__}",
                     "generator": "nl-wrapper tools/make_showcase_graph.py",
                     "note": "hand-built showcase skeleton; names are placeholders "
                             "awaiting decoration"}

    # ── implicit priors, written explicitly (reveal-legality rule 9) ──
    from probability_flow.evidence import Evidence
    for v in g.variables:
        if isinstance(v, Evidence):
            continue
        v.metadata = {"implicit_prior": Q_GATE if v.id in GATES else Q_DEFAULT}
    return g


if __name__ == "__main__":
    from probability_flow import reveal
    from probability_flow.generate import check_reveal_legal
    graph = build()
    graph.check()
    check_reveal_legal(graph)                  # pf's own legality checklist
    out = ROOT / "examples" / "showcase-20.causal-graph.json"
    out.write_text(graph.to_json())
    doc = json.loads(out.read_text())
    n_ev = sum("evidence_for" in v for v in doc["variables"])
    print(f"Wrote {out}: {len(doc['variables']) - n_ev} claims + {n_ev} evidence "
          f"nodes, {len(doc['edges'])} edges, "
          f"{sum(len(c['cpd'].get('gates', [])) for c in doc['cpds'])} gates, "
          f"hypothesis {doc['hypothesis']}")
    print("starting credences (reveal):",
          {v.id: round(reveal.starting_credence(v), 3) for v in graph.variables
           if "evidence_for" not in {x["id"]: x for x in doc["variables"]}[v.id]
           and v.parents})
