"""Attach natural-language descriptions to a graph's nodes and edges.

`enrich(graph, glossary=None)` adds two fields to every node and edge:
  - `proposition`: a plain one-line statement of what the node/edge asserts
    (the node's claim; the edge's inferential relationship).
  - `fuzzy`: a self-contained, debater-facing description with the NUMBERS as
    calibrated phrases ("unlikely", "weak support", "beyond dispute",
    "strictly implies") — everything a debater needs in words.

Both are derived DETERMINISTICALLY from the graph's own priors/LRs and
propositions, so one function serves the GOLD graph (propositions from the
glossary, gold priors/LRs) and the RECOVERED graph (the reader's own
propositions and recovered priors/LRs). No model calls; exact.
"""
import zlib

from . import calibration as C


def _trim(s):
    return str(s).strip().rstrip(".").strip()


# equivalent standalone-likelihood markers; rotated DETERMINISTICALLY by node
# id so a node's gold and recovered fuzzy use the same one (clean to diff) and
# runs stay reproducible.
_STANDALONE = ("On its own", "Considered alone", "Considered in isolation",
               "In the absence of other evidence")


def _standalone(nid):
    # crc32 (stable across runs, unlike Python's salted hash) for an even spread
    return _STANDALONE[zlib.crc32(str(nid).encode()) % len(_STANDALONE)]


def _q(s):
    """Quote a claim. Quoting keeps the claim's own capitalisation and punctuation
    and never clashes grammatically with the surrounding sentence — so we never
    have to lower-case or otherwise rewrite the embedded text."""
    return f"“{_trim(s)}”"


def _is_strict(e):
    return e.get("etype") == "strict" or e.get("lr") == C.STRICT_LR


def node_fuzzy(node, prop):
    """A worded, self-contained description of one node."""
    p = _trim(prop)
    nt = node.get("ntype", "ordinary")
    if nt == "axiomatic":
        return (f"{p}. This is taken as given — stipulated and beyond dispute "
                f"by all parties.")
    band = C.prior_to_phrase(node.get("prior", 0.5))
    if nt == "root":
        return (f"{p}. This is the contested question; before any evidence is "
                f"weighed it stands at {band}.")
    return f"{p}. {_standalone(node['id'])}, this is {band}."


def edge_text(edge, src_prop, tgt_prop, uc_prop=None):
    """(proposition, fuzzy) for one edge — claims are QUOTED so capitalisation
    never clashes. `*_prop` are the endpoint claims."""
    s, t = _q(src_prop), _q(tgt_prop)
    if _is_strict(edge):
        proposition = f"{s} necessarily establishes {t}."
        fuzzy = f"{s} strictly (necessarily) implies {t}."
    else:
        direction, word = C.lr_to_phrase(edge["lr"])
        if direction == "support":
            proposition = f"{s} is evidence for {t}."
            fuzzy = f"{s} lends {word} support to {t}."
        else:
            proposition = f"{s} is evidence against {t}."
            fuzzy = f"{s} gives {word} grounds to doubt {t}."
    if uc_prop:
        u = _q(uc_prop)
        proposition += f" This inference does not apply if {u} holds."
        fuzzy += (f" However, if {u} holds, the inference is voided — that "
                  f"claim disables the link rather than bearing on the "
                  f"conclusion.")
    return proposition, fuzzy


def enrich(graph, glossary=None):
    """Return a copy of `graph` with `proposition` + `fuzzy` on every node and
    edge (and the redundant `desc` dropped).

    `glossary` (node id -> proposition) names nodes that don't carry their own
    wording — i.e. the GOLD input graph, described with the canonical
    propositions. Pass None for a self-describing graph whose nodes already
    carry a `proposition` — i.e. the RECOVERED graph, described with the
    reader's own claims from story.md."""
    glossary = glossary or {}
    prop_of = {n["id"]: (glossary.get(n["id"]) or n.get("proposition")
                         or n.get("label") or n["id"]) for n in graph["nodes"]}
    nodes = []
    for n in graph["nodes"]:
        m = {k: v for k, v in n.items() if k != "desc"}
        m["proposition"] = prop_of[n["id"]]
        m["fuzzy"] = node_fuzzy(n, prop_of[n["id"]])
        nodes.append(m)
    edges = []
    for e in graph["edges"]:
        m = {k: v for k, v in e.items() if k != "label"}
        up = prop_of.get(e["undercutter_id"]) if e.get("undercutter_id") else None
        m["proposition"], m["fuzzy"] = edge_text(
            e, prop_of.get(e["source"], e["source"]),
            prop_of.get(e["target"], e["target"]), up)
        edges.append(m)
    out = {"nodes": nodes, "edges": edges}
    # conjunctive (noisy-AND) groups: preserved verbatim — their NL rendering
    # is not templated here (the joint inference is narrated by the pipeline's
    # prompt stages, not by this deterministic enricher).
    if graph.get("conjunctions"):
        out["conjunctions"] = [dict(c) for c in graph["conjunctions"]]
    return out
