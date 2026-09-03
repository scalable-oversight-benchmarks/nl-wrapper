"""Attach natural-language descriptions to a graph's nodes and edges.

`enrich(graph, glossary=None, ...)` adds two fields to every node and edge:
  - `proposition`: a plain one-line statement of what the node/edge asserts
    (the node's claim; the edge's inferential relationship).
  - `fuzzy`: a self-contained, debater-facing description with the NUMBERS as
    calibrated phrases ("unlikely", "weak support", "beyond dispute",
    "strictly implies") — everything a debater needs in words.

The assembly itself is DETERMINISTIC (propositions from the glossary, gold
priors/LRs), so the template-only text is reproducible from the graph
alone. The pipeline may additionally supply LLM-written components (see
reasons.py): `prior_reasons` (node source-credibility
blurbs) and `lr_reasons` (edge reason pairs). The composition flags
(`prior_template` / `lr_template` / `prior_reason` / `lr_reason`) pick what
`fuzzy` is assembled from; INDEPENDENTLY of them, every composed variant is
also stored so consumers can re-cut the description mode without a rerun:
`prior_template` / `lr_template` (the template-only fuzzy, always present on
blurb-eligible nodes / defeasible edges), the verbatim raw components
`prior_reason` / `lr_reason` (the both-on composition is `fuzzy` itself),
the raw components whenever a
component exists. With no components supplied, `fuzzy` is identical to the
legacy template-only behavior.

NUMBER SEMANTICS: every sentence that states what a node's number means is
rendered per `semantics` (calibration.SEMANTICS): "odds" (default) reads it
as the BASELINE probability — how likely the claim is when none of the
evidence bearing on it holds — and "lr" as the legacy "before the other
evidence is weighed" prior. The edge template names only direction and
band word, so it is identical in both modes. The enriched graph records the
mode under a top-level `semantics` key.
"""
from . import calibration as C


def trim(s):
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


# The same bands in the CONDITIONAL mood, for the odds-semantics sentence
# "if none of the causes the case puts forward for it held, the claim …
# would be …".
_PRIOR_PREDICATES_COND = [
    "could not be true",                                  # impossible
    "would be very unlikely to be true, but possible",    # very unlikely
    "would be unlikely to be true, but plausible",        # unlikely
    "would be as likely as not to be true",               # an even chance
    "would be likely to be true",                         # likely
    "would be very likely to be true",                    # very likely
    "would be beyond dispute",                            # axiom band
]


def _predicate(prior):
    return _PRIOR_PREDICATES[C.prior_bin_index(prior)]


def _predicate_cond(prior):
    return _PRIOR_PREDICATES_COND[C.prior_bin_index(prior)]


def quote(s):
    """Quote a claim. Quoting keeps the claim's own capitalisation and punctuation
    and never clashes grammatically with the surrounding sentence — so we never
    have to lower-case or otherwise rewrite the embedded text."""
    return f"“{trim(s)}”"


_is_strict = C.is_strict


def node_fuzzy(node, prop, blurb=None, template=True, *,
               semantics=C.DEFAULT_SEMANTICS, internal=None):
    """A worded, self-contained description of one node. The claim is QUOTED
    and framed as a claim under evaluation (not asserted flat-out), and the
    marker names what is being set aside — the case's other evidence.

    `blurb` is an optional source-credibility blurb (reasons.py, claim frame
    already prefixed); `template=False` drops the deterministic sentence
    when a blurb is present (it is retained as a fallback when there is
    nothing else to say). Axioms and the hypothesis keep their fixed framing —
    a blurb is never attached to them.

    `semantics` picks the reading of the node's number. Under "odds" it
    is the baseline given none of the node's causes (arrows run cause ->
    effect): "If none of the causes the case puts forward for it held,
    the claim … would be likely to be true" — or, for a root (a node with
    no causes, `internal=False`; the engine's baseline is then just its
    probability), "Taken on its own, the claim … is likely to be true".
    `internal=None` (unknown) uses the conditional form, which is true of
    a root as well. Under "lr" the legacy prior sentence ("Before the
    other evidence in the case is weighed, …") is rendered
    byte-for-byte."""
    C.check_semantics(semantics)
    nt = node.get("ntype", "ordinary")
    if nt == "axiomatic":
        return (f"{trim(prop)}. This is taken as given — stipulated and "
                f"beyond dispute by all parties.")
    prior = node.get("prior", 0.5)
    if semantics == "odds":
        cond = _predicate_cond(prior)
        if nt == "hypothesis":
            return (f"The question in dispute: {quote(prop)}. If none of "
                    f"the causes the case puts forward held, it {cond}.")
        if internal is False:
            sentence = (f"Taken on its own, the claim {quote(prop)} "
                        f"{_predicate(prior)}.")
        else:
            sentence = (f"If none of the causes the case puts forward for "
                        f"it held, the claim {quote(prop)} {cond}.")
    else:
        pred = _predicate(prior)
        if nt == "hypothesis":
            return (f"The question in dispute: {quote(prop)}. Before any "
                    f"evidence is weighed, it {pred}.")
        sentence = (f"Before the other evidence in the case is weighed, the "
                    f"claim {quote(prop)} {pred}.")
    if not blurb:
        return sentence
    blurb = blurb.strip()
    if not blurb.endswith((".", "!", "?")):
        blurb += "."
    if not template:
        return blurb
    return f"{blurb} Overall, {sentence[0].lower()}{sentence[1:]}"


def edge_text(edge, src_prop, tgt_prop, lr_reason=None,
              template=True, *, semantics=C.DEFAULT_SEMANTICS):
    """(proposition, fuzzy) for one edge — claims are QUOTED so capitalisation
    never clashes. `*_prop` are the endpoint claims.

    Arrows run in the causal direction — the source is a cause acting on
    the target — so the proposition reads "X makes Y more/less likely".
    `lr_reason` is an optional assembled relation (reasons.py);
    `template=False` drops the deterministic strength sentence when a
    relation is present (retained as a fallback otherwise). `semantics` is
    accepted for symmetry with `node_fuzzy`: the template states only the
    direction and the calibrated band word, never what the number is a
    ratio OF, so it reads identically under both modes. (The band words
    were calibrated in exactly these two frames — "lend X support" / "X
    grounds to doubt" — so the frames stay; both name the direction of
    X's influence on Y.) Strict edges keep the "necessarily brings about"
    rendering in all modes — there is no number to reason about.
    Undercut edges render exactly like ordinary ones: the old
    "This inference does not apply if …" suffix quoted the undercutter's
    ENTIRE proposition, leaking an unrevealed node the moment the edge was
    revealed (removed 2026-08-22). The undercut relationship is conveyed by
    revealing the undercutting node and its undercut link, not by edge
    text."""
    C.check_semantics(semantics)
    s, t = quote(src_prop), quote(tgt_prop)
    if _is_strict(edge):
        proposition = f"{s} necessarily brings about {t}."
        fuzzy = f"{s} strictly (necessarily) brings about {t}."
    else:
        direction, word = C.lr_to_phrase(edge["lr"])
        if direction == "support":
            proposition = f"{s} makes {t} more likely."
            sentence = f"{s} being true would lend {word} support to {t}."
        else:
            proposition = f"{s} makes {t} less likely."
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
    return proposition, fuzzy


def enrich(graph, glossary=None, *, prior_reasons=None, lr_reasons=None,
           prior_template=True, lr_template=True,
           prior_reason=True, lr_reason=True,
           semantics=C.DEFAULT_SEMANTICS):
    """Return a copy of `graph` with `proposition` + `fuzzy` on every node and
    edge (and the redundant `desc` dropped), plus a top-level `semantics`
    key naming the number reading the text was rendered under (nodes with
    an incoming edge or conjunction feed get the conditional baseline
    sentence under "odds"; roots the standalone one).

    `glossary` (node id -> proposition) supplies each node's canonical
    wording; a node absent from it falls back to its own `proposition` /
    `label` field.

    Decoration components (all optional; see module docstring):
    `prior_reasons` is {node_id: filled blurb}, `lr_reasons` is
    {(source, target): assembled reason text}; the `*_template` / `*_reason`
    flags control what `fuzzy` is composed from. Whatever the flags, every
    composed variant is ALSO stored: `prior_template` / `lr_template`
    (template-only fuzzy) on blurb-eligible nodes / defeasible edges, plus
    the raw `prior_reason` / `lr_reason` components when they exist (the
    both-on composition is `fuzzy` itself). Undercut edges carry no
    undercut text in ANY field (suffix removed 2026-08-22 — it quoted the
    undercutter's whole proposition, leaking an unrevealed node on edge
    reveal); `undercutter_ids` remains the machine-readable link."""
    C.check_semantics(semantics)
    glossary = glossary or {}
    prior_reasons = prior_reasons or {}
    lr_reasons = lr_reasons or {}
    prop_of = {n["id"]: (glossary.get(n["id"]) or n.get("proposition")
                         or n.get("label") or n["id"]) for n in graph["nodes"]}
    # nodes with causes (an edge or a conjunction feed): their number is the
    # baseline GIVEN those causes absent; a root's is just its own
    internal = {e["target"] for e in graph["edges"]}
    internal |= {c["target"] for c in graph.get("conjunctions") or []}
    nodes = []
    for n in graph["nodes"]:
        m = {k: v for k, v in n.items() if k != "desc"}
        prop = prop_of[n["id"]]
        m["proposition"] = prop
        blurb = prior_reasons.get(n["id"])
        kw = {"semantics": semantics, "internal": n["id"] in internal}
        m["fuzzy"] = node_fuzzy(n, prop,
                                blurb=blurb if prior_reason else None,
                                template=prior_template, **kw)
        if n.get("ntype", "ordinary") not in ("hypothesis", "axiomatic"):
            m["prior_template"] = node_fuzzy(n, prop, **kw)
            if blurb:
                m["prior_reason"] = blurb
        nodes.append(m)
    edges = []
    for e in graph["edges"]:
        m = {k: v for k, v in e.items() if k != "label"}
        reason = lr_reasons.get((e["source"], e["target"]))
        sp = prop_of.get(e["source"], e["source"])
        tp = prop_of.get(e["target"], e["target"])
        m["proposition"], m["fuzzy"] = edge_text(
            e, sp, tp,
            lr_reason=reason if lr_reason else None, template=lr_template,
            semantics=semantics)
        if not _is_strict(e):
            m["lr_template"] = edge_text(e, sp, tp, semantics=semantics)[1]
            if reason:
                m["lr_reason"] = reason
        edges.append(m)
    out = {"nodes": nodes, "edges": edges, "semantics": semantics}
    # conjunctive (noisy-AND) groups: preserved verbatim — their NL rendering
    # is not templated here (the joint inference is narrated by the pipeline's
    # prompt stages, not by this deterministic enricher).
    if graph.get("conjunctions"):
        out["conjunctions"] = [dict(c) for c in graph["conjunctions"]]
    return out
