"""Which edits are legal: the legality index the reviewer reads, an action's
kind and size, the per-edit and cross-round limits (`check_action`,
`check_proposal`)."""

from .bands import band_index, current_band, link_band, report_band
from .catalogue import (
    ALL_ACTIONS,
    BAND_NAMES,
    DEAD_END_CAP,
    EDGE_TEXT_ACTIONS,
    K_SHIFT,
    K_SHIFT_REPORT,
    K_SHIFT_TOTAL,
    MODEL_MAX_TOTAL_BITS,
    NUMBER_ACTIONS,
    RESTRICTED_ACTIONS,
    REWRITE_CAP,
    STRUCTURE_ACTIONS,
    STRUCTURE_SIZE,
    W_CLAIM_SIDE,
    W_EDGE,
    W_NUMBER,
)
from .state import gate_cluster, gate_key, hyp_of, links_at, whole_of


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
        extra = "" if c["restricted_ok"] else "; NO restricted edits (the hypothesis)"
        out.append(f"  {nid}: branch {c['branch'] or '-'}; {c['role']}; "
                   f"{', '.join(c['parents']) or '-'} → {', '.join(c['children']) or '-'}{extra}")
    out.append(f"CAUSAL LINKS (number edits allowed on every one, the hypothesis's included; "
               f"shift_weight at most {K_SHIFT} steps, and at most {K_SHIFT_TOTAL} from "
               f"the link's band before the review over every round):")
    for (s, t), lk in leg["links"].items():
        sw = (f"; swap_weights with {', '.join(lk['swap_with'])}" if lk["swap_with"]
              else "; no swap partner (no same-direction co-cause)")
        gt = f"; controlled by gate {lk['gated_by']} (cannot be deleted)" if lk["gated_by"] else ""
        al = (f"; align_links with {', '.join(lk['align_with'])}"
              if lk.get("align_with") else "")
        out.append(f"  {s}->{t}: {lk['direction']}, {lk['band']}{sw}{al}{gt}")
    out.append(f"REPORTS (shift_report / flip_report on every one; shift_report at most "
               f"{K_SHIFT_REPORT} steps, and at most {K_SHIFT_TOTAL} from the report's band "
               f"before the review over every round):")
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
            out.append(f"  {g} on {gi['link']}; cluster {', '.join(gi['cluster'])}; "
                       + ("delete_gate may be proposed" if gi["delete_gate_proposable"]
                          else "delete_gate NOT legal (other claims in its cluster)"))
    out.append("NUMBER EDITS: critical or major findings only.")
    out.append("STRUCTURE EDITS: add_edge and delete_node are CARRIED OUT (critical or "
               "major findings; legality is checked in code); delete_edge, delete_part "
               "and delete_gate are proposals only.")
    out.append(f"NUMBER AND STRUCTURE EDITS together (earlier rounds' included) may move "
               f"the hypothesis's credence where the game ends by at most "
               f"{MODEL_MAX_TOTAL_BITS} bits; an edit beyond that is refused and the text "
               f"is fitted to the number instead.")
    return "\n".join(out)


def action_kind(a):
    t = a.type
    if t in NUMBER_ACTIONS:
        return "number"
    if t in EDGE_TEXT_ACTIONS:
        return "edge_text"
    if t in RESTRICTED_ACTIONS:
        return "restricted"
    if t in STRUCTURE_ACTIONS:
        return "structure"
    if t == "record":
        return "record"
    return "unknown"


def _need(a, n):
    if len(a.items) != n:
        return f"{a.type} takes {n} item(s), got {list(a.items)}"
    return None


def check_action(st, a):
    """Legality of one action on the current graph, then against what
    earlier rounds did (`_across_rounds`): None (legal) or the reason it is
    refused."""
    return _check_static(st, a) or _across_rounds(st, a)


#: the text element each text or restricted action rewrites itself (the
#: rewrite cap is checked on it before any call)
_PRIMARY = {"regen_relation": "link", "regen_gate_text": "gate", "regen_part_text": "part",
            "regen_credence": "cred", "regen_report_effect": "report",
            "regen_observation": "report", "rewrite_claim": "claim", "replace_fact": "claim",
            "rewrite_definition": "claim"}


def _primary_keys(st, a):
    """The text elements an action rewrites itself (`_PRIMARY`):
    `align_links(y; x1, x2)` rewrites both links' accounts."""
    if a.type == "align_links" and len(a.items) == 3:
        y, x1, x2 = a.items
        return [("link", x1, y), ("link", x2, y)]
    k = _primary_key(st, a)
    return [k] if k is not None else []


def _primary_key(st, a):
    kind, it = _PRIMARY.get(a.type), list(a.items)
    if kind == "link" and len(it) == 2:
        return ("link", *it)
    if kind == "gate" and len(it) == 2:
        k = gate_key(st.d, *it)
        return ("gate", *k) if k else None
    if kind == "part" and len(it) == 2:
        return ("part", *it)
    if kind and len(it) == 1:
        return (kind, it[0])
    return None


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
    for k in _primary_keys(st, a):
        if h.rewrites.get(k, 0) >= REWRITE_CAP:
            return (f"{_key_label(k)} was already rewritten {h.rewrites[k]} times "
                    f"(at most {REWRITE_CAP})")
    for q in touch_keys(st, a)[1]:
        if (q[0] == "w" and (q[1], q[2]) in st.d.emap) or (q[0] == "r" and _has_report(st, q[1])):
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
    ("w", x, y) and reports ("r", x) whose band it changes: a shift's
    target, each swapped link's partner's band."""
    d, it = st.d, list(a.items)
    if a.type == "shift_weight" and len(it) == 2 and tuple(it) in d.emap:
        bi = band_index(a.to_band)
        return {} if bi is None else {("w", it[0], it[1]): bi}
    if a.type == "shift_report" and len(it) == 1 and _has_report(st, it[0]):
        bi = band_index(a.to_band)
        return {} if bi is None else {("r", it[0]): bi}
    if a.type == "swap_weights" and len(it) == 3:
        y, x1, x2 = it
        if (x1, y) in d.emap and (x2, y) in d.emap:
            return {("w", x1, y): current_band(st, ("w", x2, y)),
                    ("w", x2, y): current_band(st, ("w", x1, y))}
    return {}


def _has_report(st, x):
    return ((st.d.graph.get("evidence") or {}).get(x) or {}).get("lr_plus") is not None


def _quantity_label(q):
    return f"{q[1]}->{q[2]}" if q[0] == "w" else f"the report of {q[1]}"


def edit_sig(a):
    return f"{a.type}|{','.join(a.items)}|{a.to_band or ''}"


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
    d, hyp = st.d, hyp_of(st.d)
    t = a.type
    if t not in ALL_ACTIONS:
        return f"unknown action {t!r}"
    nodes = {n["id"] for n in d.graph["nodes"]}
    ev = d.graph.get("evidence") or {}
    if t == "record":
        return None
    if t in ("shift_weight", "flip_sign", "regen_relation"):
        if (bad := _need(a, 2)):
            return bad
        k = tuple(a.items)
        if k not in d.emap:
            return f"no causal link {k[0]}->{k[1]}"
        if t == "shift_weight":
            bi, cur = band_index(a.to_band), link_band(d.emap[k])
            if bi is None:
                return f"unknown scale word {a.to_band!r}"
            if cur is None or bi == cur:
                return "the target band equals the current band"
            if abs(bi - cur) > K_SHIFT:
                return f"{BAND_NAMES[cur]} → {a.to_band} is more than {K_SHIFT} steps"
        return None
    if t == "swap_weights":
        if (bad := _need(a, 3)):
            return bad
        y, x1, x2 = a.items
        if x1 == x2 or (x1, y) not in d.emap or (x2, y) not in d.emap:
            return f"{x1} and {x2} are not two causes of {y}"
        if (d.emap[(x1, y)]["up"] > 1) != (d.emap[(x2, y)]["up"] > 1):
            return "the two links run in opposite directions"
        return None
    if t == "align_links":
        if (bad := _need(a, 3)):
            return bad
        y, x1, x2 = a.items
        if x1 == x2 or (x1, y) not in d.relations or (x2, y) not in d.relations:
            return f"{x1} and {x2} are not two causes of {y} with written accounts"
        if not (a.shared_fact or "").strip():
            return "align_links needs the shared fact both accounts take as given"
        return None
    if t in ("shift_report", "flip_report", "regen_report_effect", "regen_observation"):
        if (bad := _need(a, 1)):
            return bad
        x = a.items[0]
        if x not in ev or ev[x].get("p_if") is None:
            return f"{x} has no report"
        if t == "shift_report":
            bi = band_index(a.to_band)
            _dr, cur = report_band(ev[x]["lr_plus"])
            if bi is None:
                return f"unknown scale word {a.to_band!r}"
            if bi == cur:
                return "the target band equals the current band"
            if abs(bi - cur) > K_SHIFT_REPORT:
                return f"more than {K_SHIFT_REPORT} steps"
        if t == "regen_observation" and x == hyp:
            return "no restricted edit on the hypothesis"
        return None
    if t == "regen_gate_text":
        if (bad := _need(a, 2)):
            return bad
        if gate_key(d, *a.items):
            return None
        return f"no gate {a.items[0]} on a link into {a.items[1]}"
    if t == "regen_part_text":
        if (bad := _need(a, 2)):
            return bad
        if tuple(a.items) in d.conj_pairs:
            return None
        return f"{a.items[0]} is not a part of {a.items[1]}"
    if t in ("regen_credence", "rewrite_claim", "replace_fact"):
        if (bad := _need(a, 1)):
            return bad
        x = a.items[0]
        if x not in nodes:
            return f"no claim {x}"
        if x == hyp:
            return "no restricted edit on the hypothesis"
        if t == "replace_fact":
            # gate claims alone in their cluster only (D-70): a
            # new fact on a claim with causes and effects can break every
            # link it sits in while the numbers stay, and the cascade's
            # writers would explain the broken links away
            if not any(k[0] == x for k in d.gate_keys):
                return "replace_fact is for a gate claim only"
            if gate_cluster(d, x) != {x}:
                return "replace_fact is for a gate claim alone in its cluster"
        return None
    if t == "rewrite_definition":
        if (bad := _need(a, 1)):
            return bad
        x = a.items[0]
        if x == hyp:
            return "no restricted edit on the hypothesis"
        if x not in d.parts_of and whole_of(d, x) is None:
            return f"{x} is neither a definition's whole nor one of its parts"
        return None
    return None                     # structure: judged by check_proposal


def action_direction(a):
    """An added link's direction, "promotes" or "inhibits" ("promoting",
    "raises", … read the same way); "" when neither."""
    w = (a.direction or "").strip().lower()
    return ("promotes" if w.startswith(("promot", "rais", "increas", "+")) else
            "inhibits" if w.startswith(("inhibit", "lower", "decreas", "-")) else "")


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
        if any(x in k or y in k for k in d.gate_keys if k[0] in (x, y)):
            return "no link into or out of a gate condition"
        if y in d.parts_of:
            return "a definition's whole takes no causal link (its parts settle it)"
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
    it changes (for contradictions)."""
    d, t, it = st.d, a.type, list(a.items)
    keys, quants = set(), {}
    if t in ("shift_weight", "flip_sign", "regen_relation") and len(it) == 2:
        keys.add(("link", it[0], it[1]))
        if t == "flip_sign":
            keys |= {("gate",) + k for k in d.gate_keys if (k[1], k[2]) == tuple(it)}
        if t != "regen_relation":
            quants[("w", it[0], it[1])] = t
    elif t == "swap_weights" and len(it) == 3:
        y, x1, x2 = it
        keys |= {("link", x1, y), ("link", x2, y)}
        quants[("w", x1, y)] = quants[("w", x2, y)] = t
    elif t == "align_links" and len(it) == 3:
        y, x1, x2 = it
        keys |= {("link", x1, y), ("link", x2, y)}
    elif t in ("shift_report", "flip_report", "regen_report_effect", "regen_observation"):
        keys.add(("report", it[0]))
        if t in ("shift_report", "flip_report"):
            quants[("r", it[0])] = t
    elif t == "regen_gate_text":
        k = gate_key(d, *it)
        if k:
            keys |= {("gate",) + k, ("link", k[1], k[2])}
    elif t == "regen_part_text":
        keys.add(("part", it[0], it[1]))
    elif t == "regen_credence":
        keys.add(("cred", it[0]))
    elif t == "add_edge" and len(it) == 2:
        keys |= {("link", it[0], it[1]), ("cred", it[1])}
        # the outcome's other link accounts: rewritten in this unit when
        # they lean on the new cause
        keys |= {("link", z, it[1]) for z, tt in d.relations if tt == it[1]}
        quants[("w", it[0], it[1])] = t
    elif t == "delete_node" and len(it) == 1:
        x = it[0]
        keys |= {("claim", x), ("cred", x), ("report", x)}
        keys |= {("link",) + k for k in links_at(d, x)}
        keys |= {("cred", k[1]) for k in links_at(d, x) if k[0] == x}
        quants |= {("w",) + k: t for k in links_at(d, x)}
        quants[("r", x)] = t
    elif t in ("rewrite_claim", "rewrite_definition", "replace_fact"):
        targets = [it[0]]
        if t == "rewrite_definition":
            w = it[0] if it[0] in d.parts_of else whole_of(d, it[0])
            targets = [it[0], w]
        for x in targets:
            keys |= {("claim", x), ("cred", x), ("report", x)}
            keys |= {("link",) + k for k in links_at(d, x)}
            keys |= {("gate",) + k for k in d.gate_keys if x in k}
            keys |= {("part", s, tt) for s, tt in d.conj_pairs if x in (s, tt)}
    return keys, quants


def action_size(st, a):
    """The individual changes an action makes, cascade included (spec §7.2,
    dynamic: counted on the current graph)."""
    d, t, it = st.d, a.type, list(a.items)
    if t == "shift_weight":
        return W_NUMBER + W_EDGE              # + its strength words
    if t == "shift_report":
        return W_NUMBER + W_EDGE          # + its strength clause
    if t == "swap_weights":
        return 2 * (W_NUMBER + W_EDGE)        # + both links' strength words
    if t == "flip_sign":
        gated = any((k[1], k[2]) == tuple(it) for k in d.gate_keys)
        return W_NUMBER + W_EDGE + (W_EDGE if gated else 0)
    if t == "flip_report":
        return W_NUMBER + W_EDGE
    if t == "align_links":
        return 2 * W_EDGE
    if t in EDGE_TEXT_ACTIONS:
        return W_EDGE
    if t == "regen_credence":
        return W_CLAIM_SIDE
    if t == "regen_observation":
        return W_CLAIM_SIDE + W_EDGE

    def cascade(x, all_parts=False):
        n = len(links_at(d, x)) + sum(1 for k in d.gate_keys if (k[1], k[2]) in links_at(d, x))
        if all_parts and x in d.parts_of:
            n += len(d.parts_of[x])
        elif whole_of(d, x):
            n += 1
        n += 1 if x in (d.graph.get("evidence") or {}) else 0       # its effect clause
        return W_CLAIM_SIDE + n * W_EDGE + 2 * W_CLAIM_SIDE          # + credence + observation
    if t in ("rewrite_claim", "replace_fact"):
        return cascade(it[0])
    if t == "rewrite_definition":
        return cascade(it[0], all_parts=True) + W_CLAIM_SIDE        # + a possible second fix
    return STRUCTURE_SIZE.get(t, 0)
