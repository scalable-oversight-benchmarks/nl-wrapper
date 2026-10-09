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
blurb-eligible nodes / causal edges), the verbatim raw components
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


_is_legacy_strict = C.is_legacy_strict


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
    if semantics == "factors":
        # the STARTING credence (probability-flow 1.2): what to believe
        # before anything else is revealed; it already prices what is not
        # shown, so nothing is set aside and no cause is named
        pred = _predicate(prior)
        if nt == "hypothesis":
            # the hypothesis lands a starting credence like any node: its
            # blurb, when present, precedes the fixed framing sentence
            sentence = (f"The question in dispute: {quote(prop)}. Before "
                        f"anything else is revealed, it {pred}.")
            if not blurb:
                return sentence
            b = blurb.strip()
            if not b.endswith((".", "!", "?")):
                b += "."
            return b if not template else f"{b} {sentence}"
        sentence = (f"Before anything else in the case is revealed, the "
                    f"claim {quote(prop)} {pred}.")
    elif semantics == "odds":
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
    if _is_legacy_strict(edge):
        proposition = f"{s} necessarily brings about {t}."
        fuzzy = f"{s} strictly (necessarily) brings about {t}."
    else:
        if semantics == "factors":
            sentence = factor_template(edge["up"], edge["down"], s, t)
            up, down = float(edge["up"]), float(edge["down"])
            if up == down:
                proposition = f"{s} has no bearing on {t}."
            elif up > down:
                proposition = f"{s} makes {t} more likely."
            else:
                proposition = f"{s} makes {t} less likely."
        else:
            direction, word = C.lr_to_phrase(edge["lr"])
            if direction == "support":
                proposition = f"{s} makes {t} more likely."
                sentence = f"{s} being true would lend {word} support to {t}."
            else:
                proposition = f"{s} makes {t} less likely."
                sentence = (f"{s} being true would give {word} grounds to "
                            f"doubt {t}.")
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


def _factor_half_template(factor, when, t):
    direction, word = C.factor_to_phrase(factor)
    if direction == "none":
        return f"should it turn out {when}, the odds of {t} would be unchanged"
    verb = "rise" if direction == "up" else "fall"
    return (f"should it turn out {when}, the odds of {t} would {verb} by a "
            f"{word} factor")


def factor_template(up, down, s, t):
    """The deterministic factors-semantics edge sentence: both halves, band
    words only (PROVISIONAL banding — see calibration.factor_to_phrase).
    `s`/`t` are the QUOTED endpoint claims."""
    up, down = float(up), float(down)
    if up == 1.0 and down == 1.0:
        return f"Whether or not {s} holds, the odds of {t} would be unchanged."
    first = _factor_half_template(up, "true", t)
    second = _factor_half_template(down, "false", t)
    return f"Taking {s}: {first}; {second}."


def evidence_template(ev, claim_q):
    """The deterministic evidence sentence, BAND WORDS ONLY — the fuzzy
    field is what the game reveals, and a number in it would hand the
    reader the gold (ruling 2026-10-09). For a report ON FILE (the
    skeleton's `factor`, LR+ under the game's rule): 'Given the report on
    file, the odds of “claim” rise by a noticeable factor.' — the same
    wording as the edge template. For a report whose outcome is not known:
    the two row probabilities in prior bands."""
    fac = ev.get("factor")
    if fac is not None:
        direction, word = C.factor_to_phrase(fac)
        if direction == "none":
            return f"Given the report on file, the odds of {claim_q} are unchanged."
        verb = "rise" if direction == "up" else "fall"
        return (f"Given the report on file, the odds of {claim_q} {verb} by a "
                f"{word} factor.")
    p_if, p_if_not = ev.get("p_if"), ev.get("p_if_not")
    if p_if is None or p_if_not is None:
        return f"An observation on file reads on {claim_q}."
    return (f"Were {claim_q} true, such a report would be "
            f"{C.prior_to_phrase(p_if)}; were it false, it would be "
            f"{C.prior_to_phrase(p_if_not)}.")


def evidence_text(ev, claim_prop, texts=None, template=True):
    """(observation proposition, fuzzy) for one evidence node. `texts` is
    the generated {"observation", "effect", "effect_if_absent", "text"}
    (reasons.evidence_chunk); without it the template alone is returned."""
    cq = quote(claim_prop)
    tmpl = evidence_template(ev, cq)
    if not texts:
        return f"An observation on file reads on {cq}.", tmpl
    obs = texts["observation"].rstrip(".") + "."
    obs = obs[0].upper() + obs[1:]
    reason = texts["text"]
    if not template:
        return obs, reason
    return obs, f"{reason} Overall, {tmpl[0].lower()}{tmpl[1:]}"


def gate_template(gate, s, t):
    """The deterministic gate sentence: what the modulated link becomes
    while the gate holds (gate = {node, source, target, up, down, effect})."""
    eff = gate.get("effect")
    if eff == "removed":
        return (f"While {gate['node']} holds, {s} has no bearing on {t}: "
                f"whether or not it holds, the odds of {t} are unchanged.")
    body = factor_template(gate["up"], gate["down"], s, t)
    return (f"While {gate['node']} holds, the link is "
            f"{eff or 'changed'}. {body}")


def constituent_template(operator, s, t, k=None, n=None, leak=0.0):
    """The deterministic constituent sentence for one part of a definitional
    whole, per pf 1.x's five logical operators (and / or / at_least k /
    exactly k / at_most k) and the whole's leak when it is not negligible."""
    count = f"{k} of its {n}" if (k is not None and n) else str(k if k is not None else "k")
    if operator == "or":
        body = f"{s} is one of the ways {t} can hold: on its own it suffices."
    elif operator == "at_least":
        body = (f"{s} is one of the parts counted toward {t}: {t} holds exactly "
                f"when at least {count} parts hold, and this part contributes to "
                f"that count.")
    elif operator == "exactly":
        body = (f"{s} is one of the parts counted toward {t}: {t} holds exactly "
                f"when exactly {count} parts hold, so this part counts and too "
                f"many holding breaks it.")
    elif operator == "at_most":
        body = (f"{s} is one of the parts counted against {t}'s ceiling: {t} holds "
                f"exactly when at most {count} parts hold, and this part holding "
                f"uses part of that allowance.")
    else:
        body = (f"{s} is one of the conditions {t} requires: {t} cannot hold "
                f"without it, and it alone does not settle {t}.")
    if leak and leak >= 0.005:
        # band word only: the fuzzy field is revealed, the leak is gold
        body += f" Rarely, {t} holds regardless."
    return body


def enrich(graph, glossary=None, *, prior_reasons=None, lr_reasons=None,
           prior_template=True, lr_template=True,
           prior_reason=True, lr_reason=True,
           semantics=C.DEFAULT_SEMANTICS, evidence_texts=None,
           gate_texts=None, constituent_texts=None):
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
    (template-only fuzzy) on blurb-eligible nodes / causal edges, plus
    the raw `prior_reason` / `lr_reason` components when they exist (the
    both-on composition is `fuzzy` itself). Undercut edges carry no
    undercut text in ANY field (suffix removed 2026-08-22 — it quoted the
    undercutter's whole proposition, leaking an unrevealed node on edge
    reveal); `gate_id` remains the machine-readable link."""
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
        from .reasons import blurb_eligible
        if blurb_eligible(n, semantics):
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
        if not _is_legacy_strict(e):
            m["lr_template"] = edge_text(e, sp, tp, semantics=semantics)[1]
            if reason:
                m["lr_reason"] = reason
        edges.append(m)
    out = {"nodes": nodes, "edges": edges, "semantics": semantics}
    for k in ("schema", "topology", "hypothesis"):
        if k in graph:
            out[k] = graph[k]
    # conjunctive groups: preserved verbatim; a 1.2 constitutive group
    # (operator-bearing) additionally gets per-part text — the template
    # from its operator, the generated constituent text when present
    if graph.get("conjunctions"):
        groups = []
        for c in graph["conjunctions"]:
            g = dict(c)
            if c.get("operator"):
                parts = {}
                for s in c["sources"]:
                    sp, tp = quote(prop_of.get(s, s)), quote(prop_of.get(c["target"], c["target"]))
                    tmpl = constituent_template(c["operator"], sp, tp, c.get("k"),
                                                len(c["sources"]), c.get("leak") or 0.0)
                    gen = (constituent_texts or {}).get((s, c["target"]))
                    parts[s] = {"template": tmpl, "reason": gen,
                                "fuzzy": (f"{gen} {tmpl}" if gen and lr_template
                                          else gen or tmpl)}
                g["parts"] = parts
            groups.append(g)
        out["conjunctions"] = groups
    # probability-flow 1.2 attachments: evidence nodes and gates
    if graph.get("evidence"):
        ev_out = {}
        for nid, ev in graph["evidence"].items():
            texts = (evidence_texts or {}).get(nid)
            obs, fz = evidence_text(ev, prop_of.get(nid, nid), texts,
                                    template=lr_template)
            rec = {**ev, "observation": obs, "fuzzy": fz,
                   "observation_template": evidence_text(
                       ev, prop_of.get(nid, nid))[1]}
            if texts:
                rec["observation_reason"] = texts["text"]
            ev_out[nid] = rec
        out["evidence"] = ev_out
    if graph.get("gates"):
        gs = []
        for g in graph["gates"]:
            sp = quote(prop_of.get(g["source"], g["source"]))
            tp = quote(prop_of.get(g["target"], g["target"]))
            tmpl = gate_template(g, sp, tp)
            gen = (gate_texts or {}).get((g["node"], g["source"], g["target"]))
            rec = {**g, "gate_template": tmpl}
            if gen:
                rec["gate_reason"] = gen["text"]
                rec["fuzzy"] = (f"{gen['text']} Overall, {tmpl[0].lower()}{tmpl[1:]}"
                                if lr_template else gen["text"])
            else:
                rec["fuzzy"] = tmpl
            gs.append(rec)
        out["gates"] = gs
    return out
