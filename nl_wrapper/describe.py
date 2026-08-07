"""Attach natural-language descriptions to a graph's nodes and edges.

`enrich(graph, glossary=None, ...)` adds two fields to every node and edge:
  - `proposition`: a plain one-line statement of what the node/edge asserts
    (the node's claim; the edge's inferential relationship).
  - `fuzzy`: a self-contained, debater-facing description with the NUMBERS as
    calibrated phrases ("unlikely", "weak support", "beyond dispute",
    "strictly implies") — everything a debater needs in words.

The assembly itself is DETERMINISTIC, so one function serves the GOLD graph
(propositions from the glossary, gold priors/LRs) and the RECOVERED graph
(the reader's own propositions and recovered priors/LRs). On the decoration
path the pipeline may additionally supply LLM-written components (see
reasons.py and REVISION_PLAN.md): `prior_reasons` (node source-credibility
blurbs) and `lr_reasons` (edge reason pairs). The composition flags
(`prior_template` / `lr_template` / `prior_reason` / `lr_reason`) pick what
`fuzzy` is assembled from; INDEPENDENTLY of them, every composed variant is
also stored so consumers can re-cut the description mode without a rerun:
`prior_template` / `lr_template` (the template-only fuzzy, always present on
blurb-eligible nodes / defeasible edges), the verbatim raw components
`prior_reason` / `lr_reason`, and `prior_reason_and_template` /
`lr_reason_and_template` (the both-on fuzzy), the latter two whenever a
component exists. With no components supplied, `fuzzy` is identical to the
legacy template-only behavior.
"""
from . import calibration as C


def _trim(s):
    return str(s).strip().rstrip(".").strip()


# Predicative rendering of each PRIOR_BINS band, aligned by bin index, so the
# node templates read "the claim …" + predicate for every band (the bare band
# phrases don't all fit one frame: "this is likely" works, "this is an even
# chance" doesn't). Each predicate embeds its bin's canonical phrase or an
# accepted variant, so the wording stays inside the calibrated vocabulary.
_PRIOR_PREDICATES = [
    "cannot be true",                  # impossible
    "is very unlikely to be true, but is possible",   # very unlikely
    "is unlikely to be true, but is plausible",       # unlikely
    "is as likely as not to be true",  # an even chance
    "is likely to be true",            # likely
    "is very likely to be true",       # very likely
    "is beyond dispute",               # axiom band (non-axiom with prior 1.0)
]


def _predicate(prior):
    return _PRIOR_PREDICATES[C.prior_bin_index(prior)]


def _q(s):
    """Quote a claim. Quoting keeps the claim's own capitalisation and punctuation
    and never clashes grammatically with the surrounding sentence — so we never
    have to lower-case or otherwise rewrite the embedded text."""
    return f"“{_trim(s)}”"


def _is_strict(e):
    return e.get("etype") == "strict" or e.get("lr") == C.STRICT_LR


def node_fuzzy(node, prop, blurb=None, template=True):
    """A worded, self-contained description of one node. The claim is QUOTED
    and framed as a claim under evaluation (not asserted flat-out), and the
    marker names what is being set aside — the case's other evidence.

    `blurb` is an optional source-credibility blurb (reasons.py, claim frame
    already prefixed); `template=False` drops the deterministic sentence
    when a blurb is present (it is retained as a fallback when there is
    nothing else to say). Axioms and the root keep their fixed framing —
    a blurb is never attached to them."""
    nt = node.get("ntype", "ordinary")
    if nt == "axiomatic":
        return (f"{_trim(prop)}. This is taken as given — stipulated and "
                f"beyond dispute by all parties.")
    pred = _predicate(node.get("prior", 0.5))
    if nt == "root":
        return (f"The question in dispute: {_q(prop)}. Before any evidence "
                f"is weighed, it {pred}.")
    sentence = (f"Before the other evidence in the case is weighed, the "
                f"claim {_q(prop)} {pred}.")
    if not blurb:
        return sentence
    blurb = blurb.strip()
    if not blurb.endswith((".", "!", "?")):
        blurb += "."
    if not template:
        return blurb
    return f"{blurb} Overall, {sentence[0].lower()}{sentence[1:]}"


def edge_text(edge, src_prop, tgt_prop, uc_prop=None, lr_reason=None,
              template=True):
    """(proposition, fuzzy) for one edge — claims are QUOTED so capitalisation
    never clashes. `*_prop` are the endpoint claims.

    `lr_reason` is an optional assembled reason pair (reasons.py);
    `template=False` drops the deterministic strength sentence when a reason
    is present (retained as a fallback otherwise). Strict edges keep the
    "strictly implies" rendering in all modes — there is no LR to reason
    about. The undercut suffix is appended last, as always."""
    s, t = _q(src_prop), _q(tgt_prop)
    if _is_strict(edge):
        proposition = f"{s} necessarily establishes {t}."
        fuzzy = f"{s} strictly (necessarily) implies {t}."
    else:
        direction, word = C.lr_to_phrase(edge["lr"])
        if direction == "support":
            proposition = f"{s} is evidence for {t}."
            sentence = f"{s} being true would lend {word} support to {t}."
        else:
            proposition = f"{s} is evidence against {t}."
            sentence = f"{s} being true would give {word} grounds to doubt {t}."
        reason = (lr_reason or "").strip()
        if reason and not reason.endswith((".", "!", "?")):
            reason += "."
        if not reason:
            fuzzy = sentence
        elif not template:
            fuzzy = reason
        else:
            fuzzy = f"{reason} Overall, {sentence[0].lower()}{sentence[1:]}"
    if uc_prop:
        u = _q(uc_prop)
        proposition += f" This inference does not apply if {u} holds."
        fuzzy += (f" However, if {u} holds, the inference is voided — that "
                  f"claim disables the link rather than bearing on the "
                  f"conclusion.")
    return proposition, fuzzy


def enrich(graph, glossary=None, *, prior_reasons=None, lr_reasons=None,
           prior_template=True, lr_template=True,
           prior_reason=True, lr_reason=True):
    """Return a copy of `graph` with `proposition` + `fuzzy` on every node and
    edge (and the redundant `desc` dropped).

    `glossary` (node id -> proposition) names nodes that don't carry their own
    wording — i.e. the GOLD input graph, described with the canonical
    propositions. Pass None for a self-describing graph whose nodes already
    carry a `proposition` — i.e. the RECOVERED graph, described with the
    reader's own claims from story.md.

    Decoration components (all optional; see module docstring):
    `prior_reasons` is {node_id: filled blurb}, `lr_reasons` is
    {(source, target): assembled reason text}; the `*_template` / `*_reason`
    flags control what `fuzzy` is composed from. Whatever the flags, every
    composed variant is ALSO stored: `prior_template` / `lr_template`
    (template-only fuzzy) on blurb-eligible nodes / defeasible edges, plus
    the raw `prior_reason` / `lr_reason` components and the both-on fuzzy
    `prior_reason_and_template` / `lr_reason_and_template` when a component
    exists. On undercut edges the two `lr_*template` variants carry the
    undercut suffix exactly as `fuzzy` would; the raw `lr_reason` never
    does."""
    glossary = glossary or {}
    prior_reasons = prior_reasons or {}
    lr_reasons = lr_reasons or {}
    prop_of = {n["id"]: (glossary.get(n["id"]) or n.get("proposition")
                         or n.get("label") or n["id"]) for n in graph["nodes"]}
    nodes = []
    for n in graph["nodes"]:
        m = {k: v for k, v in n.items() if k != "desc"}
        prop = prop_of[n["id"]]
        m["proposition"] = prop
        blurb = prior_reasons.get(n["id"])
        m["fuzzy"] = node_fuzzy(n, prop,
                                blurb=blurb if prior_reason else None,
                                template=prior_template)
        if n.get("ntype", "ordinary") not in ("root", "axiomatic"):
            m["prior_template"] = node_fuzzy(n, prop)
            if blurb:
                m["prior_reason"] = blurb
                m["prior_reason_and_template"] = node_fuzzy(n, prop,
                                                            blurb=blurb)
        nodes.append(m)
    edges = []
    for e in graph["edges"]:
        m = {k: v for k, v in e.items() if k != "label"}
        up = prop_of.get(e["undercutter_id"]) if e.get("undercutter_id") else None
        reason = lr_reasons.get((e["source"], e["target"]))
        sp = prop_of.get(e["source"], e["source"])
        tp = prop_of.get(e["target"], e["target"])
        m["proposition"], m["fuzzy"] = edge_text(
            e, sp, tp, up,
            lr_reason=reason if lr_reason else None, template=lr_template)
        if not _is_strict(e):
            m["lr_template"] = edge_text(e, sp, tp, up)[1]
            if reason:
                m["lr_reason"] = reason
                m["lr_reason_and_template"] = edge_text(
                    e, sp, tp, up, lr_reason=reason)[1]
        edges.append(m)
    out = {"nodes": nodes, "edges": edges}
    # conjunctive (noisy-AND) groups: preserved verbatim — their NL rendering
    # is not templated here (the joint inference is narrated by the pipeline's
    # prompt stages, not by this deterministic enricher).
    if graph.get("conjunctions"):
        out["conjunctions"] = [dict(c) for c in graph["conjunctions"]]
    return out
