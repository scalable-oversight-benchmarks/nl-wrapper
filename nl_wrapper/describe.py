"""Attach natural-language descriptions to a graph's nodes and edges.

`enrich(graph, glossary=None, ...)` adds two fields to every node and edge:
  - `proposition`: a plain one-line statement of what the node/edge asserts
    (the node's claim; the edge's causal relationship).
  - `fuzzy`: a self-contained, debater-facing description with the NUMBERS as
    calibrated phrases ("unlikely", "weak support", "beyond dispute",
    "strictly implies") — everything a debater needs in words.

The assembly itself is DETERMINISTIC (propositions from the glossary, the
skeleton's credences and factors), so the template-only text is reproducible
from the graph alone. The pipeline may additionally supply LLM-written
components (see reasons.py): `blurbs` (node starting-credence blurbs) and
`relations` (edge two-clause relations). The composition flags
(`credence_template` / `relation_template` / `credence_reason` /
`relation_reason`) pick what `fuzzy` is assembled from; INDEPENDENTLY of
them, every composed variant is also stored so consumers can re-cut the
description mode without a rerun: `credence_template` / `relation_template`
(the template-only fuzzy, always present on blurb-eligible nodes / causal
edges) and the verbatim raw components `credence_reason` / `relation_reason`
(the both-on composition is `fuzzy` itself). With no components supplied,
`fuzzy` is the template-only text.

NUMBERS: a node's number is its BASELINE probability — how likely the
claim is when none of its causes hold — and an edge carries two q-corrected
odds factors (`up` / `down`). Every rendering uses band words only; the
enriched graph records the reading under a top-level `semantics` key
(always "factors").
"""
import re

from . import calibration as C
from . import pf_core


def trim(s):
    return str(s).strip().rstrip(".").strip()


# Predicative rendering of each CREDENCE_BINS band, aligned by bin index, so the
# node templates read "the claim …" + predicate for every band (the bare band
# phrases don't all fit one frame: "this is likely" works, "this is an even
# chance" doesn't). Each predicate embeds its bin's canonical phrase or an
# accepted variant, so the wording stays inside the calibrated vocabulary.
_CREDENCE_PREDICATES = [
    "cannot be true",                  # impossible
    "is very unlikely to be true, but is possible",   # very unlikely
    "is unlikely to be true, but is plausible",       # unlikely
    "is as likely as not to be true",  # an even chance
    "is likely to be true",            # likely
    "is very likely to be true",       # very likely
    "is beyond dispute",               # axiom band (non-axiom at 1.0)
]


def _predicate(credence):
    return _CREDENCE_PREDICATES[C.credence_bin_index(credence)]


def quote(s):
    """Quote a claim. Quoting keeps the claim's own capitalisation and punctuation
    and never clashes grammatically with the surrounding sentence — so we never
    have to lower-case or otherwise rewrite the embedded text."""
    return f"“{trim(s)}”"


def node_fuzzy(node, prop, blurb=None, template=True, *, internal=None):
    """A worded, self-contained description of one node. The claim is QUOTED
    and framed as a claim under evaluation (not asserted flat-out), and the
    marker names what is being set aside — the case's other evidence.

    `blurb` is an optional source-credibility blurb (reasons.py, claim frame
    already prefixed); `template=False` drops the deterministic sentence
    when a blurb is present (it is retained as a fallback when there is
    nothing else to say). Axioms and the hypothesis keep their fixed framing —
    a blurb is never attached to them.
"""
    if pf_core.is_axiom(node):
        return (f"{trim(prop)}. This is taken as given — stipulated and "
                f"beyond dispute by all parties.")
    # the STARTING credence (probability-flow 1.x): what to believe before
    # anything else is revealed; it already prices what is not shown, so
    # nothing is set aside and no cause is named
    pred = _predicate(node.get("credence", 0.5))
    if node.get("hypothesis"):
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
    if not blurb:
        return sentence
    blurb = blurb.strip()
    if not blurb.endswith((".", "!", "?")):
        blurb += "."
    if not template:
        return blurb
    return f"{blurb} Overall, {sentence[0].lower()}{sentence[1:]}"


def edge_text(edge, src_prop, tgt_prop, relation=None, template=True):
    """(proposition, fuzzy) for one edge — claims are QUOTED so capitalisation
    never clashes. `*_prop` are the endpoint claims.

    Arrows run in the causal direction — the source is a cause acting on
    the target — so the proposition reads "X makes Y more/less likely".
    `relation` is an optional assembled relation (reasons.py);
    `template=False` drops the deterministic strength sentence when a
    relation is present (retained as a fallback otherwise).
    Undercut edges render exactly like ordinary ones: the old
    "This inference does not apply if …" suffix quoted the gate node's
    ENTIRE proposition, leaking an unrevealed node the moment the edge was
    revealed (removed 2026-08-22). The gate relationship is conveyed by
    revealing the gating node and its gate link, not by edge
    text."""
    s, t = quote(src_prop), quote(tgt_prop)
    sentence = factor_template(edge["up"], edge["down"], s, t)
    up, down = float(edge["up"]), float(edge["down"])
    if up == down:
        proposition = f"{s} has no bearing on {t}."
    elif up > down:
        proposition = f"{s} makes {t} more likely."
    else:
        proposition = f"{s} makes {t} less likely."
    reason = (relation or "").strip()
    if reason and not reason.endswith((".", "!", "?")):
        reason += "."
    if not reason:
        fuzzy = sentence
    elif not template:
        fuzzy = reason
    else:
        fuzzy = f"{reason} Overall, {sentence[0].lower()}{sentence[1:]}"
    return proposition, fuzzy


def _factor_half_template(factor, when, odds):
    """One half of the edge sentence. `odds` is the subject the half's
    change is predicated of: "the odds of “T”" for the first half, "they"
    for the second, so the (full-sentence) target claim is quoted once."""
    direction, word = C.factor_to_phrase(factor)
    if direction == "none":
        return f"should it turn out {when}, {odds} would be unchanged"
    verb = "rise" if direction == "up" else "fall"
    return (f"should it turn out {when}, {odds} would {verb} by a "
            f"{word} factor")


def factor_template(up, down, s, t):
    """The deterministic factors-semantics edge sentence: both halves, band
    words only (PROVISIONAL banding — see calibration.factor_to_phrase).
    `s`/`t` are the QUOTED endpoint claims; each is quoted exactly once —
    the second half refers back to the target's odds as "they"."""
    up, down = float(up), float(down)
    if up == 1.0 and down == 1.0:
        return f"Whether or not {s} holds, the odds of {t} would be unchanged."
    first = _factor_half_template(up, "true", f"the odds of {t}")
    second = _factor_half_template(down, "false", "they")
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
            f"{C.credence_to_phrase(p_if)}; were it false, it would be "
            f"{C.credence_to_phrase(p_if_not)}.")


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


#: how a composed gate text refers back to a gate claim its reason already
#: states (see `gate_mentions`)
GATE_BACK_REF = "the gate"


def _norm_claim(s):
    """Lower-case, quotes and punctuation dropped, whitespace collapsed —
    the form `gate_mentions` compares claims in."""
    return " ".join(re.findall(r"[a-z0-9']+", str(s).lower().replace("’", "'")))


def gate_mentions(text, gate_prop):
    """Does `text` already state the gate claim `gate_prop` (normalised,
    case-insensitive)? Then a template composed after it refers back to it
    (`GATE_BACK_REF`) instead of quoting it a second time."""
    p = _norm_claim(trim(gate_prop))
    return bool(p) and f" {p} " in f" {_norm_claim(text)} "


def gate_template(gate, g, s, t):
    """The deterministic gate sentence: what the modulated link becomes
    while the gate holds (gate = {source, target, up, down, effect}). `g`
    is the QUOTED gate claim — or `GATE_BACK_REF` when the surrounding
    text already states it; never the gate node's id. The target claim `t`
    is quoted once, as in factor_template."""
    eff = gate.get("effect")
    if eff == "removed":
        return (f"While {g} holds, the odds of {t} are unchanged "
                f"whether or not {s} holds.")
    body = factor_template(gate["up"], gate["down"], s, t)
    return (f"While {g} holds, the link is "
            f"{eff or 'changed'}. {body}")


#: the logical operators a definition may use (pf's generator draws only
#: these by default; a document with another operator is refused at
#: decoration, see pipeline.run)
DEFINITION_OPERATORS = ("and", "or")


#: how a constituent sentence refers back to its whole after naming it once
WHOLE_BACK_REF = "that claim"


def constituent_template(operator, s, t, leak=0.0):
    """The deterministic constituent sentence for one part of a definitional
    whole, under a logical AND or OR, plus the whole's leak when it is not
    negligible. ATOMIC: it speaks of its own part `s` and the whole `t`
    only — nothing in it mentions, counts or alludes to any other part
    (what the part does and does not settle is said of THIS part). The
    whole is quoted ONCE; later mentions refer back to it as
    `WHOLE_BACK_REF`."""
    w = WHOLE_BACK_REF
    if operator == "or":
        body = (f"{s} is sufficient for {t}: if it holds, so does {w}, "
                f"which can still hold without it.")
    elif operator == "and":
        body = (f"{s} is required for {t}: {w} cannot hold without it, and "
                f"it does not by itself make {w} true.")
    else:
        # never decorated (pipeline.run refuses the document); the viewer
        # still renders an undecorated one, so name the rule plainly
        body = (f"{s} is a constituent of {t} under the {operator!r} rule, "
                f"which decoration does not support.")
    if leak and leak >= 0.005:
        # band word only: the fuzzy field is revealed, the leak is gold
        body += f" Rarely, {WHOLE_BACK_REF} holds regardless."
    return body


# ── the decorated document: per-item {numeric, template, fuzzy} ─────────────
# (user design, 2026-10-13; docs/document-format.md). `template` states an
# item's numbers in band words, `numeric` is the same sentence with the band
# words replaced by the exact numbers, `fuzzy` is the model-written text. A
# claim's template never restates its proposition (the proposition is the
# claim's `name`).

def fmt_number(x):
    """An exact number for a numeric sentence: up to four decimals, no
    trailing zeros."""
    s = f"{float(x):.4f}".rstrip("0").rstrip(".")
    return s or "0"


def claim_template(node):
    """A claim's starting credence in band words, without its proposition."""
    if pf_core.is_axiom(node):
        return "This is taken as given — stipulated and beyond dispute by all parties."
    pred = _predicate(node.get("credence", 0.5))
    if node.get("hypothesis"):
        return (f"This is the question in dispute. Before anything else is "
                f"revealed, it {pred}.")
    return f"Before anything else in the case is revealed, this claim {pred}."


def claim_numeric(node):
    """`claim_template` with the band phrase replaced by the exact
    starting credence."""
    pred = f"has a probability of {fmt_number(node.get('credence', 0.5))} of being true"
    if pf_core.is_axiom(node):
        return f"This is taken as given: it {pred}."
    if node.get("hypothesis"):
        return (f"This is the question in dispute. Before anything else is "
                f"revealed, it {pred}.")
    return f"Before anything else in the case is revealed, this claim {pred}."


def _factor_half_numeric(factor, when, odds):
    f = float(factor)
    if f == 1.0:
        return f"should it turn out {when}, {odds} would be unchanged, multiplied by 1"
    verb = "rise" if f > 1.0 else "fall"
    return f"should it turn out {when}, {odds} would {verb}, multiplied by {fmt_number(f)}"


def factor_numeric(up, down, s, t):
    """`factor_template` with the band words replaced by the exact factors."""
    up, down = float(up), float(down)
    if up == 1.0 and down == 1.0:
        return f"Whether or not {s} holds, the odds of {t} would be unchanged, multiplied by 1."
    return (f"Taking {s}: {_factor_half_numeric(up, 'true', f'the odds of {t}')}; "
            f"{_factor_half_numeric(down, 'false', 'they')}.")


def gate_numeric(gate, g, s, t):
    """`gate_template` with the gated factors exact."""
    if gate.get("effect") == "removed":
        return (f"While {g} holds, the odds of {t} are unchanged, multiplied by 1, "
                f"whether or not {s} holds.")
    return (f"While {g} holds, the link is {gate.get('effect') or 'changed'}. "
            f"{factor_numeric(gate['up'], gate['down'], s, t)}")


def evidence_numeric(ev, claim_q):
    """`evidence_template` with the band phrase replaced by the exact factor
    of the report on file (LR+ under the game's rule), or — for a report
    whose outcome is not known — the two exact likelihoods."""
    fac = ev.get("factor")
    if fac is not None:
        f = float(fac)
        if f == 1.0:
            return (f"Given the report on file, the odds of {claim_q} are "
                    f"unchanged, multiplied by 1.")
        verb = "rise" if f > 1.0 else "fall"
        return (f"Given the report on file, the odds of {claim_q} {verb}, "
                f"multiplied by {fmt_number(f)}.")
    p_if, p_if_not = ev.get("p_if"), ev.get("p_if_not")
    if p_if is None or p_if_not is None:
        return evidence_template(ev, claim_q)
    return (f"Were {claim_q} true, such a report would be on file with probability "
            f"{fmt_number(p_if)}; were it false, with probability {fmt_number(p_if_not)}.")


def constituent_numeric(operator, s, t, leak=0.0):
    """`constituent_template` with the leak sentence exact."""
    text = constituent_template(operator, s, t, leak)
    rarely = f" Rarely, {WHOLE_BACK_REF} holds regardless."
    if rarely in text:
        text = text.replace(rarely, f" With probability {fmt_number(leak)}, "
                                    f"{WHOLE_BACK_REF} holds regardless.")
    return text


def compose_description(template, fuzzy, *, use_template=True, use_fuzzy=True):
    """An item's document `description`: its template then its fuzzy text,
    each kept per the composition flags; the template alone when there is no
    fuzzy text."""
    fuzzy = (fuzzy or "").strip()
    parts = [template if (use_template or not fuzzy) else "",
             fuzzy if use_fuzzy else ""]
    return " ".join(p for p in parts if p).strip()


def enrich(graph, glossary=None, *, blurbs=None, relations=None,
           credence_template=True, relation_template=True,
           credence_reason=True, relation_reason=True, evidence_texts=None,
           gate_texts=None, constituent_texts=None):
    """Return a copy of `graph` with `proposition` + `fuzzy` on every node and
    edge (and the redundant `desc` dropped), plus a top-level `semantics`
    key naming the number reading the text was rendered under (nodes with
    an incoming edge or conjunction feed get the conditional baseline
    sentence under "odds"; roots the standalone one).

    `glossary` (node id -> proposition) supplies each node's canonical
    wording; a node absent from it falls back to its own `proposition` /
    `name` field.

    Decoration components (all optional; see module docstring):
    `blurbs` is {node_id: filled blurb}, `relations` is
    {(source, target): assembled reason text}; the `*_template` / `*_reason`
    flags control what `fuzzy` is composed from. Whatever the flags, every
    composed variant is ALSO stored: `credence_template` / `relation_template`
    (template-only fuzzy) on blurb-eligible nodes / causal edges, plus
    the raw `credence_reason` / `relation_reason` components when they exist (the
    both-on composition is `fuzzy` itself). Undercut edges carry no
    gate text in ANY field (suffix removed 2026-08-22 — it quoted the
    gate node's whole proposition, leaking an unrevealed node on edge
    reveal); `gate_id` remains the machine-readable link."""
    glossary = glossary or {}
    blurbs = blurbs or {}
    relations = relations or {}
    prop_of = {n["id"]: (glossary.get(n["id"]) or n.get("proposition")
                         or n.get("name") or n["id"]) for n in graph["nodes"]}
    # nodes with causes (an edge or a conjunction feed): their number is the
    # baseline GIVEN those causes absent; a root's is just its own
    internal = {e["target"] for e in graph["edges"]}
    internal |= {c["target"] for c in graph.get("conjunctions") or []}
    nodes = []
    for n in graph["nodes"]:
        m = {k: v for k, v in n.items() if k != "desc"}
        prop = prop_of[n["id"]]
        m["proposition"] = prop
        blurb = blurbs.get(n["id"])
        kw = {"internal": n["id"] in internal}
        m["fuzzy"] = node_fuzzy(n, prop,
                                blurb=blurb if credence_reason else None,
                                template=credence_template, **kw)
        from .reasons import blurb_eligible
        if blurb_eligible(n):
            m["credence_template"] = node_fuzzy(n, prop, **kw)
            if blurb:
                m["credence_reason"] = blurb
        nodes.append(m)
    edges = []
    for e in graph["edges"]:
        m = dict(e)
        reason = relations.get((e["source"], e["target"]))
        from .reasons import is_framed_relation
        if reason and not is_framed_relation(reason):
            # decoration drops unframed relations; one here is a pipeline bug
            raise ValueError(f"relation for edge {e['source']}->{e['target']} "
                             f"is not in the two-clause frame: {reason!r}")
        sp = prop_of.get(e["source"], e["source"])
        tp = prop_of.get(e["target"], e["target"])
        m["proposition"], m["fuzzy"] = edge_text(
            e, sp, tp,
            relation=reason if relation_reason else None, template=relation_template)
        m["relation_template"] = edge_text(e, sp, tp)[1]
        if reason:
            m["relation_reason"] = reason
        edges.append(m)
    out = {"nodes": nodes, "edges": edges, "semantics": C.SEMANTICS}
    for k in ("schema", "hypothesis"):
        if k in graph:
            out[k] = graph[k]
    # conjunctive groups: preserved verbatim; a constitutive group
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
                    tmpl = constituent_template(c["operator"], sp, tp,
                                                c.get("leak") or 0.0)
                    gen = (constituent_texts or {}).get((s, c["target"]))
                    parts[s] = {"template": tmpl, "reason": gen,
                                "fuzzy": (f"{gen} {tmpl}" if gen and relation_template
                                          else gen or tmpl)}
                g["parts"] = parts
            groups.append(g)
        out["conjunctions"] = groups
    # probability-flow attachments: evidence nodes and gates
    if graph.get("evidence"):
        ev_out = {}
        for nid, ev in graph["evidence"].items():
            texts = (evidence_texts or {}).get(nid)
            obs, fz = evidence_text(ev, prop_of.get(nid, nid), texts,
                                    template=relation_template)
            rec = {**ev, "observation": obs, "fuzzy": fz,
                   "observation_template": evidence_text(
                       ev, prop_of.get(nid, nid))[1]}
            if texts:
                rec["observation_reason"] = texts["text"]
                # the report's bearing on its claim, without the observation
                # (the claim -> evidence edge's fuzzy in the document)
                from .reasons import evidence_effect_sentence
                rec["observation_effect"] = evidence_effect_sentence(
                    texts["effect"], texts.get("effect_if_absent") or None)
            ev_out[nid] = rec
        out["evidence"] = ev_out
    if graph.get("gates"):
        gs = []
        for g in graph["gates"]:
            sp = quote(prop_of.get(g["source"], g["source"]))
            tp = quote(prop_of.get(g["target"], g["target"]))
            gprop = prop_of.get(g["node"], g["node"])
            # the stored template always names the gate by its claim
            tmpl = gate_template(g, quote(gprop), sp, tp)
            gen = (gate_texts or {}).get((g["node"], g["source"], g["target"]))
            rec = {**g, "gate_template": tmpl}
            if gen:
                rec["gate_reason"] = gen["text"]
                # composed after a reason that already states the gate
                # claim, the template refers back to it
                ctmpl = (gate_template(g, GATE_BACK_REF, sp, tp)
                         if gate_mentions(gen["text"], gprop) else tmpl)
                rec["fuzzy"] = (f"{gen['text']} Overall, {ctmpl[0].lower()}{ctmpl[1:]}"
                                if relation_template else gen["text"])
            else:
                rec["fuzzy"] = tmpl
            gs.append(rec)
        out["gates"] = gs
    return out
