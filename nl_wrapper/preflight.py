"""Input refusals: every reason a graph cannot be decorated, found before
any model call (`pipeline.run`) or before a set run starts (`runner`,
`set_runner`)."""
import json
from pathlib import Path

from . import causal_graph, describe


def refuse_unsupported_definitions(defs):
    """Raise a ValueError naming every definitional node (`defs`: (node
    id, operator) pairs) whose logical operator is not AND / OR — the only
    definitions decoration writes text for (pf's generator draws only
    these by default). Called by `run` before any work."""
    bad = [(nid, op) for nid, op in defs
           if op not in describe.DEFINITION_OPERATORS]
    if not bad:
        return
    which = ", ".join(f"{nid} uses the {op!r} operator" for nid, op in bad)
    raise ValueError(
        f"cannot decorate this document: definitional "
        f"node{'s' if len(bad) > 1 else ''} {which} — "
        f"decoration supports only logical 'and' / 'or' definitions. The "
        f"document still loads and views; regenerate it with AND / OR "
        f"definitions (pf's generator default) to decorate it.")


def decoration_problems(loaded):
    """Every reason a loaded causal-graph document cannot be decorated, one
    line each (empty when it can): no hypothesis; a definition whose
    operator is not logical AND / OR; a claim that is not binary; a claim
    with a TABLE CPD over parents (its causal edges carry no odds factors
    to word — pf's generator never writes one: an unrevealed parent has no
    additive baseline to fold into); a categorical (non-binary) evidence
    node (decoration words binary reports only)."""
    out = []
    if loaded.hypothesis is None:
        out.append("the document names no hypothesis (pass "
                   "hypothesis=<variable id>)")
    for n in loaded.nodes.values():
        if n.operator is not None and n.operator not in describe.DEFINITION_OPERATORS:
            out.append(f"definitional node {n.id} uses the {n.operator!r} "
                       f"operator (decoration supports logical 'and' / 'or' "
                       f"only)")
        if len(n.states) != 2:
            out.append(f"claim {n.id} is not binary ({len(n.states)} states)")
        if n.kind == "table" and n.parents:
            out.append(f"claim {n.id} has a table CPD over its parents "
                       f"({', '.join(n.parents)}): its causal edges carry no "
                       f"odds factors to word")
    for claim, ev in loaded.evidence.items():
        if ev.p_if is None:
            out.append(f"evidence node {ev.id} on {claim} is categorical "
                       f"({len(ev.states)} outcomes)")
    return out


def refuse_undecoratable(loaded):
    """Raise one ValueError listing every `decoration_problems` line.
    Called by `run` after loading, before any model call."""
    problems = decoration_problems(loaded)
    if problems:
        raise ValueError(
            "cannot decorate this document:\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\nRegenerate it with pf's generator (binary claims, additive "
              "causal CPDs, AND / OR definitions, binary evidence) to "
              "decorate it.")


def preflight(graph, hypothesis=None, *, documents_only=False):
    """Every reason `run` would refuse `graph` (a causal-graph document as
    a dict or JSON text, or a hand-built skeleton dict), without decorating
    anything; [] when it can be decorated. `documents_only` refuses
    anything but a probability-flow causal-graph document."""
    try:
        if causal_graph.detect_schema(graph) == causal_graph.SCHEMA_CAUSAL_GRAPH:
            return decoration_problems(causal_graph.load(graph, hypothesis=hypothesis))
        if documents_only:
            return ["not a probability-flow causal-graph document"]
        g = causal_graph.coerce_skeleton(graph)
        refuse_unsupported_definitions(
            (c["target"], c["operator"]) for c in g.get("conjunctions") or []
            if c.get("operator"))
        return []
    except ValueError as e:
        return [str(e)]


def preflight_files(paths, hypothesis=None, *, documents_only=False):
    """{path: problems} for every input file that cannot be decorated
    (unreadable JSON included) — what a set run checks before it starts."""
    bad = {}
    for p in paths:
        try:
            graph = json.loads(Path(p).read_text())
        except (OSError, ValueError) as e:
            bad[p] = [f"unreadable: {e}"]
            continue
        problems = preflight(graph, hypothesis, documents_only=documents_only)
        if problems:
            bad[p] = problems
    return bad


def preflight_report(bad):
    """The refusal text for `preflight_files`' result."""
    lines = [f"{len(bad)} input(s) cannot be decorated — nothing was started:"]
    for p, problems in bad.items():
        lines.append(f"  {p}:")
        lines += [f"    {ln}" for pr in problems for ln in str(pr).splitlines()]
    return "\n".join(lines)
