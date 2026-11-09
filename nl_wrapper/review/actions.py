"""The review's action REGISTRY (cleanup E23): one record per action of the
catalogue, holding everything the review needs to know about it.

- `kind`: its family (`catalogue`: number, edge_text, restricted,
  structure, record), which sets its round limit and who may ask for it.
- `arity`: how many items it takes (None: its own check says).
- `legal(st, a)`: its legality on the current graph, past the item count
  (None: legal).
- `touches(st, a)`: (the items it touches, for merging; {number quantity:
  type} it changes, for contradictions).
- `size(st, a)`: the changes it makes, cascade included (spec §7.2).
- `describe(a)`: what the permission check is told it does.
- `primary`: the kind of text element it rewrites itself (the rewrite cap
  is checked on it before any call).
- `band_target(st, a)`: {quantity: the band it leaves it at}.
- `stage(st, graph, a)`: number and executed structure edits: apply it to
  the pf graph and return the edit record.

Before this, each of those was a switch on the action type in its own
module (`legality`, `permission`, `stage`). The order the unit writer
writes texts in (claims first, then links, gates, parts, reports and
starting credences) is a property of the unit, not of an action: it stays
in `commit._UnitTexts`, one step per text family.
"""
import re
from dataclasses import dataclass
from typing import Callable, Optional

from .. import causal_graph
from .bands import (
    band_factor,
    band_index,
    current_band,
    item_rng,
    link_band,
    report_band,
    weight_for_factor,
)
from .catalogue import (
    ALL_ACTIONS,
    BAND_NAMES,
    EDGE_TEXT_ACTIONS,
    K_SHIFT,
    K_SHIFT_REPORT,
    NUMBER_ACTIONS,
    RESTRICTED_ACTIONS,
    SETTING_MAX_WORDS,
    STRUCTURE_ACTIONS,
    STRUCTURE_SIZE,
    W_CLAIM_SIDE,
    W_EDGE,
    W_NUMBER,
)
from .state import UnitFailed, gate_cluster, gate_key, hyp_of, links_at, whole_of


def _none(*_a):
    return None


def _no_touch(_st, _a):
    return set(), {}


def _nothing(_st, _a):
    return {}


@dataclass(frozen=True)
class Action:
    name: str
    arity: Optional[int]
    describe: Callable
    legal: Callable = _none
    touches: Callable = _no_touch
    size: Callable = lambda _st, _a: 0                     # noqa: E731
    primary: Optional[str] = None
    band_target: Callable = _nothing
    stage: Optional[Callable] = None

    @property
    def kind(self):
        return kind_of(self.name)


def kind_of(name):
    """An action's family (`catalogue`), "record", or "unknown"."""
    for kind, names in (("number", NUMBER_ACTIONS), ("edge_text", EDGE_TEXT_ACTIONS),
                        ("restricted", RESTRICTED_ACTIONS), ("structure", STRUCTURE_ACTIONS)):
        if name in names:
            return kind
    return "record" if name == "record" else "unknown"


def has_report(st, x):
    return ((st.d.graph.get("evidence") or {}).get(x) or {}).get("lr_plus") is not None


# ── links: shift, flip, rewrite ────────────────────────────────────────────
def _link_legal(st, a):
    k = tuple(a.items)
    if k not in st.d.emap:
        return f"no causal link {k[0]}->{k[1]}"
    if a.type == "shift_weight":
        bi, cur = band_index(a.to_band), link_band(st.d.emap[k])
        if bi is None:
            return f"unknown scale word {a.to_band!r}"
        if cur is None or bi == cur:
            return "the target band equals the current band"
        if abs(bi - cur) > K_SHIFT:
            return f"{BAND_NAMES[cur]} → {a.to_band} is more than {K_SHIFT} steps"
    return None


def _link_touches(st, a):
    it = list(a.items)
    if len(it) != 2:
        return set(), {}
    keys, quants = {("link", it[0], it[1])}, {}
    if a.type == "flip_sign":
        keys |= {("gate",) + k for k in st.d.gate_keys if (k[1], k[2]) == tuple(it)}
    if a.type != "regen_relation":
        quants[("w", it[0], it[1])] = a.type
    return keys, quants


def _shift_target(st, a):
    it = list(a.items)
    if len(it) == 2 and tuple(it) in st.d.emap:
        bi = band_index(a.to_band)
        return {} if bi is None else {("w", it[0], it[1]): bi}
    return {}


def _flip_size(st, a):
    gated = any((k[1], k[2]) == tuple(a.items) for k in st.d.gate_keys)
    return W_NUMBER + W_EDGE + (W_EDGE if gated else 0)


def gate_follows(st, links, *, fitted):
    """A gate on an edited link has its gated weight scaled with it: it is
    edited too and, under a shift or swap (texts kept), number-fitted like
    the link, so its band-word hits are left by design."""
    for k in st.d.gate_keys:
        if (k[1], k[2]) in links:
            st.edited.add(("edge", (k[0], k[2])))
            if fitted:
                st.fitted.add(("edge", (k[0], k[2])))


def _stage_link(st, graph, a):
    x, y = a.items
    w = causal_graph.edge_weight(graph, x, y)
    if a.type == "flip_sign":
        new = -w
    else:
        q = st.q.get(x, causal_graph.Q_DEFAULT)
        fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"w:{x}->{y}"))
        new = weight_for_factor(fac, q, w)
    rec = causal_graph.set_edge_weights(graph, y, {x: new})
    st.edited.add(("edge", (x, y)))
    if a.type == "shift_weight":
        st.fitted.add(("edge", (x, y)))
    gate_follows(st, [(x, y)], fitted=(a.type == "shift_weight"))
    return rec


# ── two causes of one outcome: swap, align ─────────────────────────────────
def _swap_legal(st, a):
    d, (y, x1, x2) = st.d, a.items
    if x1 == x2 or (x1, y) not in d.emap or (x2, y) not in d.emap:
        return f"{x1} and {x2} are not two causes of {y}"
    if (d.emap[(x1, y)]["up"] > 1) != (d.emap[(x2, y)]["up"] > 1):
        return "the two links run in opposite directions"
    return None


def _align_legal(st, a):
    d, (y, x1, x2) = st.d, a.items
    if x1 == x2 or (x1, y) not in d.relations or (x2, y) not in d.relations:
        return f"{x1} and {x2} are not two causes of {y} with written accounts"
    if not (a.shared_fact or "").strip():
        return "align_links needs the shared fact both accounts take as given"
    return None


def _pair_touches(st, a):
    if len(a.items) != 3:
        return set(), {}
    y, x1, x2 = a.items
    keys = {("link", x1, y), ("link", x2, y)}
    quants = ({("w", x1, y): a.type, ("w", x2, y): a.type} if a.type == "swap_weights"
              else {})
    return keys, quants


def _swap_target(st, a):
    if len(a.items) != 3:
        return {}
    d, (y, x1, x2) = st.d, a.items
    if (x1, y) in d.emap and (x2, y) in d.emap:
        return {("w", x1, y): current_band(st, ("w", x2, y)),
                ("w", x2, y): current_band(st, ("w", x1, y))}
    return {}


def _stage_swap(st, graph, a):
    y, x1, x2 = a.items
    w1, w2 = causal_graph.edge_weight(graph, x1, y), causal_graph.edge_weight(graph, x2, y)
    rec = causal_graph.set_edge_weights(graph, y, {x1: w2, x2: w1})
    st.edited |= {("edge", (x1, y)), ("edge", (x2, y))}
    st.fitted |= {("edge", (x1, y)), ("edge", (x2, y))}
    gate_follows(st, [(x1, y), (x2, y)], fitted=True)
    return rec


# ── reports ────────────────────────────────────────────────────────────────
def _report_legal(st, a):
    ev, x = st.d.graph.get("evidence") or {}, a.items[0]
    if x not in ev or ev[x].get("p_if") is None:
        return f"{x} has no report"
    if a.type == "shift_report":
        bi = band_index(a.to_band)
        _dr, cur = report_band(ev[x]["lr_plus"])
        if bi is None:
            return f"unknown scale word {a.to_band!r}"
        if bi == cur:
            return "the target band equals the current band"
        if abs(bi - cur) > K_SHIFT_REPORT:
            return f"more than {K_SHIFT_REPORT} steps"
    if a.type == "regen_observation" and x == hyp_of(st.d):
        return "no restricted edit on the hypothesis"
    return None


def _report_touches(_st, a):
    keys = {("report", a.items[0])}
    quants = ({("r", a.items[0]): a.type} if a.type in ("shift_report", "flip_report")
              else {})
    return keys, quants


def _shift_report_target(st, a):
    it = list(a.items)
    if len(it) == 1 and has_report(st, it[0]):
        bi = band_index(a.to_band)
        return {} if bi is None else {("r", it[0]): bi}
    return {}


def _stage_report(st, graph, a):
    x = a.items[0]
    p1, p0 = causal_graph.report_rows(graph, x)
    if a.type == "flip_report":
        rec = causal_graph.set_report_rows(graph, x, p0, p1)
    else:
        lr = p1 / p0
        fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"r:{x}"))
        lr_new = fac if lr >= 1 else 1.0 / fac
        n1, n0 = lr_new * p0, p0
        if not n1 < 0.999:
            n1, n0 = p1, p1 / lr_new
        if not (0.0 < n0 < 1.0 and 0.0 < n1 < 1.0):
            raise UnitFailed(f"report of {x}: no probabilities give LR+ {lr_new:.3g}")
        rec = causal_graph.set_report_rows(graph, x, n1, n0)
        st.fitted.add(("evidence", x))
    st.edited.add(("evidence", x))
    return rec


# ── gate and part texts, starting credences ────────────────────────────────
def _gate_text_legal(st, a):
    return None if gate_key(st.d, *a.items) else (
        f"no gate {a.items[0]} on a link into {a.items[1]}")


def _gate_text_touches(st, a):
    k = gate_key(st.d, *a.items)
    return ({("gate",) + k, ("link", k[1], k[2])} if k else set()), {}


def _part_text_legal(st, a):
    return None if tuple(a.items) in st.d.conj_pairs else (
        f"{a.items[0]} is not a part of {a.items[1]}")


# ── claims ─────────────────────────────────────────────────────────────────
_CLAIM_ID = re.compile(r"\b[a-z]\d+\b")


def _setting_legal(st, a):
    """A setting edit (D-162): one sentence of at most SETTING_MAX_WORDS
    words, naming no claim by its id and never the question in dispute's
    own wording."""
    fact = " ".join(str(a.shared_fact or "").split())
    if not fact:
        return "add_setting_fact needs the sentence to add (shared_fact)"
    if len(fact.split()) > SETTING_MAX_WORDS:
        return f"the sentence is over {SETTING_MAX_WORDS} words"
    if _CLAIM_ID.search(fact):
        return "the sentence names a claim by its id"
    hyp = " ".join(str(getattr(st.d.topic, "hypothesis", "") or "").split()).lower()
    if hyp and hyp.rstrip(".") in fact.lower():
        return "the sentence restates the question in dispute"
    return None


def _claim_legal(st, a):
    d, x = st.d, a.items[0]
    if x not in {n["id"] for n in d.graph["nodes"]}:
        return f"no claim {x}"
    if x == hyp_of(d):
        return "no edit of the hypothesis's own claim or starting-credence text"
    if a.type == "replace_fact":
        # gate claims alone in their cluster only (D-70): a new fact on a
        # claim with causes and effects can break every link it sits in
        # while the numbers stay, and the cascade's writers would explain
        # the broken links away
        if not any(k[0] == x for k in d.gate_keys):
            return "replace_fact is for a gate claim only"
        if gate_cluster(d, x) != {x}:
            return "replace_fact is for a gate claim alone in its cluster"
    return None


def _definition_legal(st, a):
    d, x = st.d, a.items[0]
    if x == hyp_of(d):
        return "no restricted edit on the hypothesis"
    if x not in d.parts_of and whole_of(d, x) is None:
        return f"{x} is neither a definition's whole nor one of its parts"
    return None


def _claim_touches(st, a):
    d, x = st.d, a.items[0]
    targets = [x]
    if a.type == "rewrite_definition":
        targets = [x, x if x in d.parts_of else whole_of(d, x)]
    keys = set()
    for c in targets:
        keys |= {("claim", c), ("cred", c), ("report", c)}
        keys |= {("link",) + k for k in links_at(d, c)}
        keys |= {("gate",) + k for k in d.gate_keys if c in k}
        keys |= {("part", s, t) for s, t in d.conj_pairs if c in (s, t)}
    return keys, {}


def _cascade(st, x, all_parts=False):
    """A claim rewrite's size: the claim, every text at it, its starting
    credence and its observation."""
    d = st.d
    n = len(links_at(d, x)) + sum(1 for k in d.gate_keys if (k[1], k[2]) in links_at(d, x))
    if all_parts and x in d.parts_of:
        n += len(d.parts_of[x])
    elif whole_of(d, x):
        n += 1
    n += 1 if x in (d.graph.get("evidence") or {}) else 0       # its effect clause
    return W_CLAIM_SIDE + n * W_EDGE + 2 * W_CLAIM_SIDE          # + credence + observation


# ── structure ──────────────────────────────────────────────────────────────
def _add_edge_touches(st, a):
    it = list(a.items)
    if len(it) != 2:
        return set(), {}
    keys = {("link", it[0], it[1]), ("cred", it[1])}
    # the outcome's other link accounts: rewritten in this unit when they
    # lean on the new cause
    keys |= {("link", z, it[1]) for z, t in st.d.relations if t == it[1]}
    return keys, {("w", it[0], it[1]): a.type}


def _delete_node_touches(st, a):
    if len(a.items) != 1:
        return set(), {}
    d, x = st.d, a.items[0]
    keys = {("claim", x), ("cred", x), ("report", x)}
    keys |= {("link",) + k for k in links_at(d, x)}
    keys |= {("cred", k[1]) for k in links_at(d, x) if k[0] == x}
    quants = {("w",) + k: a.type for k in links_at(d, x)}
    quants[("r", x)] = a.type
    return keys, quants


def _stage_add_edge(st, graph, a):
    x, y = a.items
    fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"w:{x}->{y}"))
    bits = weight_for_factor(fac, st.q.get(x, causal_graph.Q_DEFAULT),
                             1 if a.direction == "promotes" else -1)
    return causal_graph.add_link(graph, x, y, bits)


def _stage_delete_node(_st, graph, a):
    return causal_graph.remove_claim(graph, a.items[0])


def _structure_size(_st, a):
    return STRUCTURE_SIZE.get(a.type, 0)


# ── the registry ───────────────────────────────────────────────────────────
def _edge_text(_st, _a):
    return W_EDGE


#: what a claim edit's description says it rewrites with the claim: the
#: permission check judges the whole edit, and on G4 5.5 refused a
#: definition rewrite for texts it thought would stay stale # D-128
AROUND_IT = ("every text around it is then written again for its new wording: the "
             "accounts of its links, the gate texts on them, its part texts, its "
             "starting-credence text and its report")

_REGISTRY = (
    Action("shift_weight", 2, legal=_link_legal, touches=_link_touches,
           size=lambda _st, _a: W_NUMBER + W_EDGE,            # + its strength words
           band_target=_shift_target, stage=_stage_link,
           describe=lambda a: (f"move the link {a.items[0]}->{a.items[1]} to {a.to_band} "
                               "(same direction); its strength words are then rewritten to "
                               "the new step, its account kept")),
    Action("swap_weights", 3, legal=_swap_legal, touches=_pair_touches,
           size=lambda _st, _a: 2 * (W_NUMBER + W_EDGE),      # + both links' strength words
           band_target=_swap_target, stage=_stage_swap,
           describe=lambda a: (f"exchange the strengths of {a.items[1]}->{a.items[0]} and "
                               f"{a.items[2]}->{a.items[0]}; each link's strength words are "
                               "then rewritten to its new strength, its account kept")),
    Action("shift_report", 1, legal=_report_legal, touches=_report_touches,
           size=lambda _st, _a: W_NUMBER + W_EDGE,            # + its strength clause
           band_target=_shift_report_target, stage=_stage_report,
           describe=lambda a: (f"move the report of {a.items[0]} to {a.to_band} (same "
                               "direction); its observation stays, and its 'Given this, …' "
                               "sentence is rewritten for the new number, carrying strength "
                               "only (any fact of its own dropped)")),
    Action("flip_sign", 2, legal=_link_legal, touches=_link_touches, size=_flip_size,
           stage=_stage_link,
           describe=lambda a: (f"reverse the direction of {a.items[0]}->{a.items[1]} at the "
                               "same strength; its direction words follow")),
    Action("flip_report", 1, legal=_report_legal, touches=_report_touches,
           size=lambda _st, _a: W_NUMBER + W_EDGE, stage=_stage_report,
           describe=lambda a: (f"make the report of {a.items[0]} count the other way at the "
                               "same strength; its observation stays, and its 'Given this, "
                               "…' sentence is rewritten bare for the new direction")),
    Action("regen_relation", 2, legal=_link_legal, touches=_link_touches, size=_edge_text,
           primary="link",
           describe=lambda a: f"rewrite the account of {a.items[0]}->{a.items[1]}"),
    Action("regen_gate_text", 2, legal=_gate_text_legal, touches=_gate_text_touches,
           size=_edge_text, primary="gate",
           describe=lambda a: f"rewrite gate {a.items[0]}'s text about the link into "
                              f"{a.items[1]}"),
    Action("regen_part_text", 2, legal=_part_text_legal,
           touches=lambda _st, a: ({("part", *a.items)}, {}), size=_edge_text, primary="part",
           describe=lambda a: f"rewrite part {a.items[0]}'s text for the whole {a.items[1]}"),
    Action("regen_report_effect", 1, legal=_report_legal, touches=_report_touches,
           size=_edge_text, primary="report",
           describe=lambda a: f"rewrite the 'Given this, …' clause of {a.items[0]}'s report"),
    Action("align_links", 3, legal=_align_legal, touches=_pair_touches,
           size=lambda _st, _a: 2 * W_EDGE,
           describe=lambda a: (f"rewrite the accounts of {a.items[1]}->{a.items[0]} and "
                               f"{a.items[2]}->{a.items[0]} together, both taking as given: "
                               f"{a.shared_fact!r}; each keeps its mechanism and its "
                               "strength")),
    Action("regen_credence", 1, legal=_claim_legal,
           touches=lambda _st, a: ({("cred", a.items[0])}, {}),
           size=lambda _st, _a: W_CLAIM_SIDE, primary="cred",
           describe=lambda a: f"rewrite {a.items[0]}'s starting-credence text"),
    Action("add_setting_fact", None, legal=_setting_legal,
           touches=lambda _st, _a: ({("setting",)}, {}),
           size=lambda _st, _a: 2 * W_CLAIM_SIDE, primary="setting",
           describe=lambda a: (f"add one sentence to the case's setting (the World line "
                               f"every text and several judges read): {a.shared_fact!r}; "
                               f"nothing in the setting is removed, and every check that "
                               f"reads it is judged again")),
    Action("regen_observation", 1, legal=_report_legal, touches=_report_touches,
           size=lambda _st, _a: W_CLAIM_SIDE + W_EDGE, primary="report",
           describe=lambda a: (f"rewrite {a.items[0]}'s report (its observation and its "
                               "'Given this, …' sentence)")),
    Action("rewrite_claim", 1, legal=_claim_legal, touches=_claim_touches,
           size=lambda st, a: _cascade(st, a.items[0]), primary="claim",
           describe=lambda a: (f"rewrite claim {a.items[0]} (smallest change); "
                               + AROUND_IT)),
    Action("replace_fact", 1, legal=_claim_legal, touches=_claim_touches,
           size=lambda st, a: _cascade(st, a.items[0]), primary="claim",
           describe=lambda a: (f"replace the fact at fault in claim {a.items[0]} (only the "
                               "words the finding names) with a different fact that carries "
                               "no tie to the other claims; " + AROUND_IT
                               + " (its report written anew for the new fact)")),
    Action("rewrite_definition", 1, legal=_definition_legal, touches=_claim_touches,
           # + a possible second fix
           size=lambda st, a: _cascade(st, a.items[0], all_parts=True) + W_CLAIM_SIDE,
           primary="claim",
           describe=lambda a: (f"rewrite definition member {a.items[0]}; " + AROUND_IT
                               + ", and the whole definition is checked again")),
    # structure: legality is `legality.check_proposal` (G1–G5)
    Action("add_edge", None, touches=_add_edge_touches, size=_structure_size,
           stage=_stage_add_edge,
           describe=lambda a: (f"ADD the causal link {a.items[0]}->{a.items[1]} "
                               f"({a.direction}, {a.to_band}) and write its account; every "
                               "starting credence is kept")),
    Action("delete_edge", None, size=_structure_size, describe=lambda a: a.type),
    Action("delete_node", None, touches=_delete_node_touches, size=_structure_size,
           stage=_stage_delete_node,
           describe=lambda a: (f"DELETE claim {a.items[0]} with its report and every link "
                               "at it; every other starting credence is kept")),
    Action("delete_part", None, size=_structure_size, describe=lambda a: a.type),
    Action("delete_gate", None, size=_structure_size, describe=lambda a: a.type),
    Action("record", 0, describe=lambda a: a.type),
)

ACTIONS = {a.name: a for a in _REGISTRY}
assert tuple(ACTIONS) == tuple(sorted(ACTIONS, key=ALL_ACTIONS.index)) \
    and set(ACTIONS) == set(ALL_ACTIONS), "the registry and the catalogue disagree"


def action_of(a):
    """The registry's record of `a`'s type, or None for an unknown type."""
    return ACTIONS.get(a.type)
