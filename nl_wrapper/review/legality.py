"""Which edits are legal: the legality index the reviewer reads, an action's
kind and size, the per-edit and cross-round limits (`check_action`,
`check_proposal`)."""

from .actions import action_of, has_report, kind_of
from .bands import band_index, current_band, link_band, report_band
from .catalogue import (
    BAND_NAMES,
    DEAD_END_CAP,
    K_SHIFT,
    K_SHIFT_REPORT,
    K_SHIFT_TOTAL,
    MODEL_MAX_TOTAL_BITS,
    REWRITE_CAP,
)
from .state import gate_cluster, gate_key, hyp_of, whole_of


def legality(d):
    """Per-item legality facts the reviewer's plan must respect (and the
    pre-screen enforces): {"claims": {...}, "links": {...}, "reports": {...},
    "definitions": {...}, "gates": {...}}."""
    hyp = hyp_of(d)
    nodes = {n["id"]: n for n in d.graph["nodes"]}
    parents, children = {n: [] for n in nodes}, {n: [] for n in nodes}
    for (s, t) in d.emap:
        parents[t].append(s)
        children[s].append(t)
    gate_nodes = {k[0] for k in d.gate_keys}
    gated = {(k[1], k[2]): k[0] for k in d.gate_keys}
    claims = {}
    for nid, n in nodes.items():
        role = ("hypothesis" if nid == hyp else
                "gate condition on " + ", ".join(
                    f"{k[1]}->{k[2]}" for k in d.gate_keys if k[0] == nid)
                if nid in gate_nodes else
                f"definition whole ({', '.join(d.parts_of[nid])})" if nid in d.parts_of else
                f"part of {whole_of(d, nid)}" if whole_of(d, nid) else "claim")
        claims[nid] = {"branch": n.get("cluster", ""), "role": role,
                       "parents": sorted(parents[nid]), "children": sorted(children[nid]),
                       "restricted_ok": nid != hyp}
    links = {}
    for (s, t), e in d.emap.items():
        b = link_band(e)
        same_sign = [x for x in parents[t] if x != s and (s, t) in d.emap
                     and (x, t) in d.emap
                     and (d.emap[(x, t)]["up"] > 1) == (e["up"] > 1)]
        links[(s, t)] = {"band": BAND_NAMES[b] if b is not None else None,
                         "direction": "promotes" if e["up"] > 1 else "inhibits",
                         "swap_with": sorted(same_sign),
                         "align_with": sorted(x for x in parents[t] if x != s
                                              and (s, t) in d.relations
                                              and (x, t) in d.relations),
                         "gated_by": gated.get((s, t)),
                         "touches_hypothesis": hyp in (s, t)}
    reports = {}
    for nid, ev in (d.graph.get("evidence") or {}).items():
        if ev.get("p_if") is None or nid not in nodes:
            continue
        dr, bi = report_band(ev["lr_plus"])
        reports[nid] = {"band": BAND_NAMES[bi], "direction":
                        "supports its claim" if dr == "up" else "counts against its claim"}
    defs = {w: {"operator": next((c.get("operator") for c in d.graph.get("conjunctions") or []
                                  if c["target"] == w), None),
                "parts": list(ps), "delete_part_proposable": len(ps) >= 3}
            for w, ps in d.parts_of.items()}
    gates = {k[0]: {"link": f"{k[1]}->{k[2]}", "cluster": sorted(gate_cluster(d, k[0])),
                    "delete_gate_proposable": len(gate_cluster(d, k[0])) == 1}
             for k in d.gate_keys}
    return {"claims": claims, "links": links, "reports": reports,
            "definitions": defs, "gates": gates}


def legality_text(leg):
    out = ["CLAIMS (id: branch; role; parents → children):"]
    for nid, c in leg["claims"].items():
        extra = ("" if c["restricted_ok"]
                 else "; NO restricted edits and no regen_credence (the hypothesis)")
        out.append(f"  {nid}: branch {c['branch'] or '-'}; {c['role']}; "
                   f"{', '.join(c['parents']) or '-'} → {', '.join(c['children']) or '-'}{extra}")
    out.append(f"CAUSAL LINKS (number edits allowed on every one, the hypothesis's included; "
               f"shift_weight at most {K_SHIFT} steps, and at most {K_SHIFT_TOTAL} from "
               f"its step before the review, every round together):")
    for (s, t), lk in leg["links"].items():
        sw = (f"; swap_weights with {', '.join(lk['swap_with'])}" if lk["swap_with"]
              else "; no swap partner (no same-direction co-cause)")
        gt = f"; controlled by gate {lk['gated_by']} (cannot be deleted)" if lk["gated_by"] else ""
        al = (f"; align_links with {', '.join(lk['align_with'])}"
              if lk.get("align_with") else "")
        out.append(f"  {s}->{t}: {lk['direction']}, {lk['band']}{sw}{al}{gt}")
    out.append(f"REPORTS (shift_report / flip_report on every one; shift_report at most "
               f"{K_SHIFT_REPORT} steps, and at most {K_SHIFT_TOTAL} from its step "
               f"before the review, every round together):")
    for nid, r in leg["reports"].items():
        out.append(f"  report of {nid}: {r['direction']}, {r['band']}")
    if leg["definitions"]:
        out.append("DEFINITIONS:")
        for w, df in leg["definitions"].items():
            out.append(f"  {w} = {df['operator']}({', '.join(df['parts'])}); "
                       + ("delete_part may be proposed" if df["delete_part_proposable"]
                          else "delete_part NOT legal (two parts)"))
    if leg["gates"]:
        out.append("GATES:")
        for g, gi in leg["gates"].items():
            out.append(f"  {g} on {gi['link']}; side branch {', '.join(gi['cluster'])}; "
                       + ("delete_gate may be proposed" if gi["delete_gate_proposable"]
                          else "delete_gate NOT legal (other claims in its side branch)"))
    out.append("NUMBER EDITS: critical or major findings only.")
    out.append("STRUCTURE EDITS: add_edge and delete_node are CARRIED OUT (critical or "
               "major findings; legality is checked in code); delete_edge, delete_part "
               "and delete_gate are proposals only.")
    out.append(f"NUMBER AND STRUCTURE EDITS together (earlier rounds' included) may move "
               f"the hypothesis's credence once every item is revealed by at most "
               f"{MODEL_MAX_TOTAL_BITS} bits; an edit beyond that is refused and the text "
               f"is fitted to the number instead.")
    return "\n".join(out)


def action_kind(a):
    """An action's family (`actions.kind_of`)."""
    return kind_of(a.type)


def _need(a, n):
    if len(a.items) != n:
        return f"{a.type} takes {n} item(s), got {list(a.items)}"
    return None


def check_action(st, a):
    """Legality of one action on the current graph, then against what
    earlier rounds did (`_across_rounds`): None (legal) or the reason it is
    refused."""
    return _check_static(st, a) or _across_rounds(st, a)


def _primary_keys(st, a):
    """The text elements an action rewrites itself (the registry's
    `primary`): `align_links(y; x1, x2)` rewrites both links' accounts."""
    if a.type == "align_links" and len(a.items) == 3:
        y, x1, x2 = a.items
        return [("link", x1, y), ("link", x2, y)]
    rec, it = action_of(a), list(a.items)
    kind = rec.primary if rec else None
    if kind in ("link", "part") and len(it) == 2:
        return [(kind, *it)]
    if kind == "gate" and len(it) == 2:
        k = gate_key(st.d, *it)
        return [("gate", *k)] if k else []
    if kind and len(it) == 1:
        return [(kind, it[0])]
    return []


def move_sign(st, a, q):
    """+1 when the action makes quantity q stronger, -1 weaker, 0 neither
    (a flip, a swap, a structure edit)."""
    if a.type in ("shift_weight", "shift_report"):
        return 1 if (band_index(a.to_band) or 0) > current_band(st, q) else -1
    return 0


def _across_rounds(st, a):
    """What earlier rounds settled (D-69): no edit reverses an
    earlier round's number edit (a shift back the other way, a second flip,
    the same swap again); no text is rewritten more than `REWRITE_CAP`
    times; an edit refused or failed in `DEAD_END_CAP` earlier rounds is not
    tried again. None, or the reason the action is refused."""
    h = st.history
    if a.type == "record":
        return None
    dead = h.dead_ends.get(edit_sig(a)) or []
    if len(dead) >= DEAD_END_CAP:
        return (f"the same edit was refused or failed in {len(dead)} earlier rounds "
                f"(rounds {', '.join(str(r) for r, _w in dead)})")
    again = _persisted_rewrite(st, a)
    if again:
        return again
    for k in _primary_keys(st, a):
        if h.rewrites.get(k, 0) >= REWRITE_CAP:
            return (f"{_key_label(k)} was already rewritten {h.rewrites[k]} times "
                    f"(at most {REWRITE_CAP})")
    for q in touch_keys(st, a)[1]:
        if (q[0] == "w" and (q[1], q[2]) in st.d.emap) or (q[0] == "r" and has_report(st, q[1])):
            h.bands0.setdefault(q, current_band(st, q))
    for q, to in _band_targets(st, a).items():
        b0 = h.bands0.get(q)
        if b0 is not None and abs(to - b0) > K_SHIFT_TOTAL:
            return (f"{_quantity_label(q)} would end {abs(to - b0)} steps from its band "
                    f"before the review ({BAND_NAMES[b0]}); at most {K_SHIFT_TOTAL} over "
                    f"every round")
    for q, t in touch_keys(st, a)[1].items():
        for r, t0, s0, pair in h.moves.get(q) or []:
            if t == t0 and t in ("flip_sign", "flip_report"):
                return f"round {r} already flipped it; a second flip would undo that"
            if t == t0 == "swap_weights" and tuple(sorted(a.items[1:])) == pair:
                return f"round {r} already swapped these two links; a second swap would undo that"
            s = move_sign(st, a, q)
            if s and s0 and s != s0:
                return (f"round {r} moved it {'stronger' if s0 > 0 else 'weaker'}; moving it "
                        f"back would undo that")
    return None


def _band_targets(st, a):
    """{quantity: the band the action leaves it at}, for the links
    ("w", x, y) and reports ("r", x) whose band it changes (the registry's
    `band_target`)."""
    rec = action_of(a)
    return rec.band_target(st, a) if rec else {}


def _quantity_label(q):
    return f"{q[1]}->{q[2]}" if q[0] == "w" else f"the report of {q[1]}"


def edit_sig(a):
    return f"{a.type}|{','.join(a.items)}|{a.to_band or ''}"


#: the text edits that rewrite a link's own texts: a link account, a gate
#: text, a part text
_LINK_REWRITES = ("regen_relation", "align_links", "regen_gate_text", "regen_part_text")


def _persisted_rewrite(st, a):
    """An earlier round rewrote this link's text for a finding, and its
    re-check found the same problem still there ("persisting", D-182): the
    text was not the fault, so the same kind of rewrite is not tried again (D-161;
    G2: n0→n3 rewritten in both rounds, still against the setting). None, or
    the reason."""
    if a.type not in _LINK_REWRITES:
        return None
    mine = {_text_label(k) for k in _primary_keys(st, a)}
    for r in st.history.rounds:
        for g in r["findings"]:
            if (g["outcome"] == "persisting" and g.get("action") in _LINK_REWRITES
                    and mine & {norm_item(i) for i in g["items"]}):
                return (f"round {r['round']} rewrote it for the same problem and the "
                        f"problem was judged still there after the edit: the text is not "
                        f"the fault (edit a claim instead, or record it)")
    return None


def _text_label(k):
    """A link-text key as findings name the item: "s->t", "g|s->t", "p->w"."""
    if k[0] == "gate":
        return f"{k[1]}|{k[2]}->{k[3]}"
    return "->".join(str(x) for x in k[1:])


def norm_item(i):
    """An item as findings name it, one spelling for a link: "n5→n3" and
    "n5-n3" read "n5->n3" (connected-1080's cold read wrote links with a
    hyphen, 2026-11-10). A hyphen joins a link only between two claim ids
    (each with a digit); a report id ("n16-ve") keeps its hyphen."""
    head, bar, link = str(i).replace("→", "->").replace(" ", "").rpartition("|")
    parts = link.split("-")
    if "->" not in link and len(parts) == 2 and all(any(c.isdigit() for c in x)
                                                     for x in parts):
        link = "->".join(parts)
    return head + bar + link


def _key_label(k):
    return f"the {k[0]} text of {'/'.join(str(x) for x in k[1:])}"


def record_round_moves(st, unit):
    """On commit: the unit's number moves and rewritten texts go into the
    history, so later rounds neither undo nor churn them."""
    h = st.history
    for p in unit:
        if action_kind(p.action) not in ("number", "structure"):
            continue
        for q, t in p.moved.items():
            h.moves.setdefault(q, []).append(t)
    for k in st._unit_written:
        h.rewrites[k] = h.rewrites.get(k, 0) + 1


def _check_static(st, a):
    """An action's legality on the current graph (the registry's `legal`,
    after its item count); a structure edit's is `check_proposal`."""
    rec = action_of(a)
    if rec is None:
        return f"unknown action {a.type!r}"
    if rec.arity and (bad := _need(a, rec.arity)):
        return bad
    return rec.legal(st, a)


def action_direction(a):
    """An added link's direction, "promotes" or "inhibits" ("promoting",
    "raises", … are read the same way by the schema); "" when neither."""
    return a.direction


def _parts_joined(d, edges):
    """The definitions whose parts `edges` join by a directed path."""
    down = {}
    for e in edges:
        down.setdefault(e["source"], []).append(e["target"])
    out = set()
    for w, ps in d.parts_of.items():
        for p in ps:
            seen, stack = set(), list(down.get(p, []))
            while stack:
                v = stack.pop()
                if v in seen:
                    continue
                seen.add(v)
                if v in ps:
                    out.add(w)
                stack += down.get(v, [])
    return out


def check_proposal(st, a):
    """Legality of a STRUCTURE edit (G1–G5, spec §6.3) on the current
    graph — carried out for `STRUCTURE_EXECUTED`, recorded for the rest —
    plus, for the carried-out ones: an added link has a direction and a
    scale word and ends at a claim with causal weights, and no gated link
    is touched."""
    d, hyp = st.d, hyp_of(st.d)
    t, it = a.type, list(a.items)
    nodes = {n["id"]: n for n in d.graph["nodes"]}
    undirected = {n: set() for n in nodes}
    for (s, tt) in d.emap:
        undirected[s].add(tt)
        undirected[tt].add(s)
    for c in d.graph.get("conjunctions") or []:
        for s in c["sources"]:
            undirected[s].add(c["target"])
            undirected[c["target"]].add(s)
    for g, s, tt in d.gate_keys:
        undirected[g].add(tt)
        undirected[tt].add(g)

    def connected_without(drop_nodes=(), drop_pairs=()):
        drop_nodes, drop_pairs = set(drop_nodes), {frozenset(p) for p in drop_pairs}
        seen, stack = set(), [hyp]
        while stack:
            v = stack.pop()
            if v in seen or v in drop_nodes:
                continue
            seen.add(v)
            stack += [w for w in undirected[v] if w not in seen and w not in drop_nodes
                      and frozenset((v, w)) not in drop_pairs]
        return seen == set(nodes) - drop_nodes

    if t == "add_edge":
        return _add_edge_why(d, hyp, nodes, a)
    if t == "delete_edge":
        if len(it) != 2 or tuple(it) not in d.emap:
            return "no such causal link"
        if any((k[1], k[2]) == tuple(it) for k in d.gate_keys):
            return "a gate-controlled link cannot be deleted"
        return None if connected_without(drop_pairs=[it]) else "the deletion would cut claims off"
    if t in ("delete_node", "delete_part", "delete_gate"):
        if len(it) != 1 or it[0] not in nodes:
            return f"{t} takes one claim"
        x = it[0]
        if x == hyp:
            return "the hypothesis cannot be deleted"
        if t == "delete_node" and (x in d.parts_of or whole_of(d, x)
                                   or any(k[0] == x for k in d.gate_keys)):
            return "use delete_part / delete_gate for definitions and gates"
        if t == "delete_node" and any(x in (k[1], k[2]) for k in d.gate_keys):
            return "the claim is an end of a gate-controlled link"
        if t == "delete_part":
            w = whole_of(d, x)
            if w is None:
                return f"{x} is not a definition part"
            if len(d.parts_of[w]) < 3:
                return "the whole would keep fewer than two parts"
        if t == "delete_gate":
            if not any(k[0] == x for k in d.gate_keys):
                return f"{x} is not a gate"
            if len(gate_cluster(d, x)) != 1:
                return "the gate's cluster has other claims"
        drop = gate_cluster(d, x) if t == "delete_gate" else {x}
        return None if connected_without(drop_nodes=drop) else "the deletion would cut claims off"
    return "not a structure action"


def touch_keys(st, a):
    """The items an action touches (for merging), plus the number quantities
    it changes (for contradictions): the registry's `touches`."""
    rec = action_of(a)
    return rec.touches(st, a) if rec else (set(), {})


def action_size(st, a):
    """The individual changes an action makes, cascade included (spec §7.2,
    dynamic: counted on the current graph): the registry's `size`."""
    rec = action_of(a)
    return rec.size(st, a) if rec else 0


def _add_edge_why(d, hyp, nodes, a):
    """Why `add_edge` x -> y is illegal on the current graph, or None
    (`check_proposal`'s G1–G5 for a new link)."""
    it = list(a.items)
    if len(it) != 2 or any(x not in nodes for x in it):
        return "add_edge takes two claims"
    x, y = it
    if hyp in (x, y):
        return "no link may be added at the hypothesis"
    cx, cy = nodes[x].get("cluster"), nodes[y].get("cluster")
    if cx is None or cx != cy:
        return "a link may be added only within one cluster"
    if (x, y) in d.emap or (y, x) in d.emap:
        return "the two claims are already linked"
    # a gate claim takes links in its own side branch like any claim: the
    # cluster rule above keeps them there (D-157)
    if y in d.parts_of:
        return "a definition's whole takes no causal link (its parts settle it)"
    # a claim with no causes keeps a fixed prior and has no causal weights
    # for a new link to join (D-158)
    if nodes[y].get("kind") != "additive":
        return f"{y} has no causes of its own: it takes no new causal link"
    if not action_direction(a):
        return "add_edge needs direction \"promotes\" or \"inhibits\""
    if band_index(a.to_band) is None:
        return f"add_edge needs a scale word (got {a.to_band!r})"
    edges = [*d.graph["edges"], {"source": x, "target": y}]
    if _parts_joined(d, edges) - _parts_joined(d, d.graph["edges"]):
        return "the link would join two parts of one definition"
    # G1: y must not already reach x
    down = {s: [] for s in nodes}
    for (s, tt) in d.emap:
        down[s].append(tt)
    seen, stack = set(), [y]
    while stack:
        v = stack.pop()
        if v == x:
            return "the link would close a directed cycle"
        if v not in seen:
            seen.add(v)
            stack += down.get(v, [])
    return None
