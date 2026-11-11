"""Shared test helpers: tests that need probability-flow 1.x skip without it."""
import os

import pytest

try:
    import probability_flow as pf
    HAVE_PF = hasattr(pf, "CausalGraph")
except ImportError:          # pragma: no cover - depends on the environment
    pf, HAVE_PF = None, False

needs_pf = pytest.mark.skipif(not HAVE_PF, reason="needs probability-flow 1.x")

#: probability-flow's own hand-authored examples, beside its package ("" without pf)
PF_EXAMPLES = (os.path.join(os.path.dirname(pf.__file__), "..", "examples")
               if pf else "")


# ── clients (cleanup F6: one copy each) ────────────────────────────────────
def scripted_client(*answers, seen=None):
    """A mock client answering each call with the next of `answers`;
    `seen` collects (kind, system, user)."""
    from nl_wrapper.client import LLMClient
    it = iter(answers)

    def stub(kind, schema, system, user):
        if seen is not None:
            seen.append((kind, system, user))
        return next(it)
    return LLMClient(mock=stub)


# ── a stage-2 run, as a route reads it (cleanup F5) ────────────────────────
class FakeView:
    """A stand-in for a `Decoration` where a route or fix builder reads one
    (`stage2.view.RepairView`): the fields a test gives, every other one of
    the Protocol's state empty. A method the test does not give is absent,
    so a route that calls it fails loudly."""
    _EMPTY = {"graph": dict, "glossary": dict, "claims": dict, "planned": dict,
              "relations": dict, "evidence_texts": dict, "emap": dict, "narr": dict,
              "gate_keys": dict, "parts_of": dict, "conj_pairs": set, "mpt": list,
              "ufam": dict, "iso_ctx": dict, "iso_anc": dict, "linked_of": dict,
              "cl_reads": dict, "def_reads": dict, "cause_ids": dict,
              "conflict_hints": dict}

    def __init__(self, **given):
        for name, empty in self._EMPTY.items():
            setattr(self, name, empty())
        self.hyp_id, self.workers = "H", 1
        for name, value in given.items():
            setattr(self, name, value)


# ── named graphs (cleanup F3): skeletons for the shapes tests keep needing ─
def two_causes():
    """y with two causes a and b, both raising it; y raises the hypothesis."""
    return {"nodes": [{"id": i, "credence": 0.5, "hypothesis": i == "H"}
                      for i in ("H", "a", "b", "y")],
            "edges": [{"source": "a", "target": "y", "up": 3.0, "down": 0.5},
                      {"source": "b", "target": "y", "up": 2.0, "down": 0.7},
                      {"source": "y", "target": "H", "up": 4.0, "down": 0.4}]}


def gated_link():
    """s -> t gated by g (switched off while g holds); t raises H."""
    return {"nodes": [{"id": i, "credence": 0.5, "hypothesis": i == "H"}
                      for i in ("H", "g", "s", "t")],
            "edges": [{"source": "s", "target": "t", "up": 3.0, "down": 0.5, "gate_id": "g"},
                      {"source": "t", "target": "H", "up": 2.0, "down": 0.6}],
            "gates": [{"node": "g", "source": "s", "target": "t", "up": 1.0, "down": 1.0,
                       "effect": "removed"}]}


def definition(op="and"):
    """w defined by its parts p and q (`op`: "and" or "or"); w raises H."""
    return {"nodes": [{"id": i, "credence": 0.5, "hypothesis": i == "H"}
                      for i in ("H", "p", "q", "w")],
            "edges": [{"source": "w", "target": "H", "up": 3.0, "down": 0.5}],
            "conjunctions": [{"target": "w", "sources": ["p", "q"], "operator": op}]}


def hypothesis_with_reports():
    """a raises H; a and H's effect e each carry a report (H does not)."""
    return {"nodes": [{"id": i, "credence": 0.5, "hypothesis": i == "H"}
                      for i in ("H", "a", "e")],
            "edges": [{"source": "a", "target": "H", "up": 3.0, "down": 0.5},
                      {"source": "H", "target": "e", "up": 4.0, "down": 0.3}],
            "evidence": {"a": {"p_if": 0.8, "p_if_not": 0.3, "factor": 0.8 / 0.3},
                         "e": {"p_if": 0.9, "p_if_not": 0.2, "factor": 4.5}}}
