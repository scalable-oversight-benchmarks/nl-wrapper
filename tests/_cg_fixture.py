"""A probability-flow 1.3 fixture document, built through pf's own API:
hypothesis H with a root cause A (gated by G), a definitional cause
B = and(C, D), one effect E, virtual evidence on every node EXCEPT the
hypothesis (the generator's rule: H is what we infer), explicit implicit
priors (0.5 everywhere, 0 on the gate source, one root at 0.25 to exercise
asymmetric factors). Weights are in BITS. Shared by the causal-graph tests
(import `build`); examples/causal-graph-fixture.json was written from it."""
import probability_flow as pf
from probability_flow import Gate, IndependentEvidence, logical


def build():
    g = pf.CausalGraph("Did the mill burn by design?")
    a = g.add_variable("A root cause")
    a.set_prior(0.3)
    c = g.add_variable("C part")
    c.set_prior(0.6)
    d = g.add_variable("D part")
    d.set_prior(0.4)
    b = g.add_definition("B definitional")
    c.constitutes(b)
    d.constitutes(b)
    b.set_cpd(logical.And(over=[c, d]))
    gate = g.add_variable("G gate")
    gate.set_prior(0.2)
    h = g.add_variable("H hypothesis")
    a.causes(h)
    b.causes(h)
    gate.causes(h)
    h.set_cpd(IndependentEvidence(baseline=0.1, weights={a: 3.0, b: 2.0},   # bits
                                  gates=[Gate(gate, modulates=a, weight_when_gated=0.0)]))
    e = g.add_variable("E effect")
    h.causes(e)
    e.set_cpd(IndependentEvidence(baseline=0.05, weights={h: 4.0}))
    for v in (a, c, d, b, gate, e):          # not H: it is what we infer
        v.add_evidence("report", p_if=0.9, p_if_not=0.3)
    e.evidence.observe(True)
    g.hypothesis = h
    for v in (a, c, d, b, gate, h, e):
        v.metadata["implicit_prior"] = 0.0 if v is gate else 0.5
    a.metadata["implicit_prior"] = 0.25
    return g


def ids(g):
    """{'A': id, 'B': id, ...} by the first word of each skeleton name."""
    return {v.name.split()[0]: v.id for v in g.variables if ":" not in v.name}
