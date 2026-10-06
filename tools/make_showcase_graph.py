"""A 20-claim probability-flow 1.2 skeleton showcasing every structure the
causal-graph mode decorates, written to examples/showcase-20.causal-graph.json.

    PYTHONPATH="<pf 1.2 checkout>:." python tools/make_showcase_graph.py

Built through pf's own API (so it is a valid 1.2.0 document), then the
reveal-game numbers the schema does not carry yet are added where the format
allows them today — each variable's `metadata`:
  implicit_prior      q, the parent's assumed value while unrevealed (0.5 by
                      prescription; one node at 0.35 to exercise asymmetric
                      up/down factors)
  composite_baseline  β̃ in bits = logit2(baseline) + Σ_i q_i·w_i over the
                      UNGATED weights (a root: logit2(prior); a definitional
                      node: logit2 of the operator over its parts at their
                      priors)
  starting_credence   σ(β̃)
and the weights stay in the branch's current field (`likelihood_ratios`, as
ratios; the adapter takes log2). When pf lands the real fields, only
nl_wrapper.causal_graph's accessors move.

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


def logit2(p):
    return math.log2(p / (1 - p))


def sigmoid2(x):
    return 1 / (1 + 2 ** (-x))


def build():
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
    c1 = var("C1", "C1 — promoting cause of C2 (implicit prior 0.35)")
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
    a1.set_cpd(IndependentEvidence(baseline=.25, likelihood_ratios={a0: 3.0}))
    a1.causes(a2)
    a2.set_cpd(IndependentEvidence(baseline=.20, likelihood_ratios={a1: 6.0}))
    c1.causes(c2)
    c3.causes(c2)
    b2.causes(c2)
    c2.set_cpd(IndependentEvidence(baseline=.30,
                                   likelihood_ratios={c1: 4.0, c3: 0.2, b2: 2.0}))
    a2.causes(h)
    g1.causes(h)
    b.causes(h)
    c2.causes(h)
    g2.causes(h)
    d.causes(h)
    h.set_cpd(IndependentEvidence(
        baseline=.08,
        likelihood_ratios={a2: 9.0, b: 12.0, c2: 5.0, d: 0.125, g2: 1.5},
        gates=[Gate(g1, modulates=a2, lr_when_gated=1.0),     # removed
               Gate(g2, modulates=c2, lr_when_gated=40.0)]))  # strengthened
    h.causes(e1)
    k.causes(e1)
    e1.set_cpd(IndependentEvidence(baseline=.10, likelihood_ratios={h: 10.0, k: 3.0}))
    h.causes(e2)
    g3.causes(e2)
    e2.set_cpd(IndependentEvidence(baseline=.15, likelihood_ratios={h: 7.0},
                                   gates=[Gate(g3, modulates=h, lr_when_gated=0.25)]))  # reversed
    e2.causes(e3)
    e3.set_cpd(IndependentEvidence(baseline=.20, likelihood_ratios={e2: 5.0}))

    # one binary evidence node per claim, each with its own instrument
    evidence = {
        "A0": ("ledger", .85, .20), "A1": ("witness", .70, .30),
        "A2": ("survey", .90, .10), "G1": ("registry", .80, .25),
        "B1": ("inspection", .75, .20), "B2": ("log", .65, .35),
        "B": ("assay", .80, .15), "C1": ("deposition", .70, .25),
        "C3": ("audit", .85, .30), "C2": ("memo", .60, .40),
        "G2": ("photograph", .90, .20), "D1": ("receipt", .75, .25),
        "D2": ("roster", .65, .30), "D": ("manifest", .80, .20),
        "H": ("certificate", .70, .30), "K": ("affidavit", .80, .20),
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

    # ── the reveal-game numbers, in metadata (interim contract) ──
    q = {v.id: Q_DEFAULT for v in g.variables}
    q["C1"] = 0.35
    from probability_flow.evidence import Evidence
    from probability_flow.variable import Definition
    for v in g.variables:
        if isinstance(v, Evidence):
            continue
        cpd = g._cpd(v)
        if isinstance(cpd, IndependentEvidence):
            bt = logit2(cpd.baseline) + sum(
                q[p.id] * math.log2(cpd.likelihood_ratio(p)) for p in cpd.parents
                if not any(gt.source is p and cpd.likelihood_ratio(p) == 1.0
                           for gt in cpd.gates))
        elif isinstance(v, Definition):
            parts = [g[pid] for pid in [p.id for p in g._parents(v)]]
            pr = [g._cpd(p).distribution(())[1] for p in parts]
            if cpd.operator == "and":
                prob = math.prod(pr)
            else:
                prob = 1 - math.prod(1 - x for x in pr)
            bt = logit2(prob)
        else:                                   # a root: its prior
            bt = logit2(cpd.distribution(())[1])
        v.metadata = {"implicit_prior": q[v.id],
                      "composite_baseline": round(bt, 6),
                      "starting_credence": round(sigmoid2(bt), 6)}
    return g


if __name__ == "__main__":
    graph = build()
    graph.check()
    out = ROOT / "examples" / "showcase-20.causal-graph.json"
    out.write_text(graph.to_json())
    doc = json.loads(out.read_text())
    n_ev = sum("evidence_for" in v for v in doc["variables"])
    print(f"Wrote {out}: {len(doc['variables']) - n_ev} claims + {n_ev} evidence "
          f"nodes, {len(doc['edges'])} edges, "
          f"{sum(len(c['cpd'].get('gates', [])) for c in doc['cpds'])} gates, "
          f"hypothesis {doc['hypothesis']}")
