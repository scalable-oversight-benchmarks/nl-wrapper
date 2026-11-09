"""The repair options per finding (`fixes_of`): which items a finding
implicates (`implicated`), and for the pair and set families the
alternative rewrites the edit plan chooses between (`edit_plan`).

The routes stay the single-choice view the whole-graph review and the
tests read; `edit_plan` chooses among a finding's alternatives here.
"""

from .. import edit_plan
from .. import qc as qc_checks
from .common import pkey, q
from .routes import (
    cluster_item,
    coparent_item,
    isolation_carrier,
    isolation_item,
    overlap_item,
    prop_variety_item,
    route_coparent,
    route_misfit,
)
from .text_routes import conflict_item
from .view import RepairView

#: the finding kinds a PASSAGE EDIT repairs — each names a shared thing or
#: quotes the words that carry it, so only those words change; every other
#: claim finding gets a whole-claim rewrite (with KEEP). "pair" is the kind
#: every pair finding takes in the edit plan, whichever check raised it
PASSAGE_FAMILIES = ("pair", "isolation", "cluster", "coparent",
                    "prop_variety", "overlap")


def is_passage(kind):
    return kind.split(":", 1)[0] in PASSAGE_FAMILIES


#: the claim ids a failure names, under any of the field names checks use
_ID_FIELDS = ("node", "nodes", "source", "target", "whole", "edge",
              "offending", "held", "same_as")


def _failure_claims(d: RepairView, f, fields=_ID_FIELDS):
    out = set()
    for k in fields:
        v = f.get(k)
        for x in (v if isinstance(v, (list, tuple, set)) else [v]):
            if isinstance(x, str) and x in d.glossary:
                out.add(x)
    return out


def implicated(d: RepairView, f):
    """The claims a failure BLAMES — every claim it names except the ones
    its judgment merely held fixed (isolation's `held`), plus an isolation
    link's partners and a definition's parts. Only these are ever
    rewritten: a claim no finding blames is never touched."""
    out = _failure_claims(d, f, tuple(k for k in _ID_FIELDS if k != "held"))
    out |= {x["other"] for x in f.get("links") or [] if x.get("other") in d.glossary}
    if f.get("whole") in d.parts_of:
        out |= set(d.parts_of[f["whole"]])
    for o in f.get("overlaps") or []:
        out |= set(o.get("parts") or ())
    return out


def claim_items(ids):
    return frozenset(("prop", n) for n in ids)


def _fid(name, items):
    return name + ":" + ";".join(sorted(f"{pkey(k)}={kind}"
                                        for k, kind, _l in items))


def _pair_fid(a, b):
    return f"pair:{'|'.join(sorted((a, b)))}"


def _paired(item, partner):
    """A pair finding's repair item under the plan's one kind per partner
    ("pair:<partner>"), whichever check raised it."""
    key, _kind, line = item
    return (key, f"pair:{partner}", line)


def _pair_options(d: RepairView, nodes, item):
    """The two single-claim alternatives of a pair finding, the route's
    choice (`repair_pick`) first; `item(nid, other)`."""
    first = d.repair_pick(list(nodes))
    second = next(x for x in nodes if x != first)
    return [[_paired(item(n, o), o)] for n, o in ((first, second), (second, first))
            if n in d.claims]


def _fixes_cluster(d: RepairView, f):
    a, b = f["nodes"][:2]
    return [edit_plan.Fix(_pair_fid(a, b),
                          _pair_options(d, (a, b),
                                        lambda n, o: cluster_item(d, f, n, o)),
                          claim_items((a, b)), source="cluster",
                          note=f"coupled through {q(f.get('carrier', 'a shared factor'))}")]


def _fixes_prop_variety(d: RepairView, f):
    a, b = f["nodes"][:2]
    return [edit_plan.Fix(_pair_fid(a, b),
                          _pair_options(d, (a, b),
                                        lambda n, o: prop_variety_item(d, f, n, o)),
                          claim_items((a, b)), source="prop-variety",
                          note=f"the two share {q(f.get('phrase', ''))}")]


def _fixes_coparent(d: RepairView, f):
    t, off = f.get("target"), list(f.get("offending") or ())
    ctx = claim_items({t, *off, *d.mpt.get(t, ())} - {None})
    if len(off) == 2:
        return [edit_plan.Fix(_pair_fid(*off),
                              _pair_options(d, off,
                                            lambda n, _o: coparent_item(d, f, n)),
                              ctx, source="co-parent", note=f.get("note", ""))]
    items = route_coparent(d, f)
    return ([edit_plan.Fix(_fid("coparent", items), [items], ctx,
                           source="co-parent")] if items else [])


def _fixes_definition(d: RepairView, f):
    t = f["whole"]
    ctx = claim_items({t, *d.parts_of.get(t, ())})
    if f.get("kind") == "part_overlap":
        return [edit_plan.Fix(
            _pair_fid(*o["parts"][:2]),
            _pair_options(d, o["parts"][:2],
                          lambda n, k, o=o: overlap_item(d, f, o, n, k)), ctx,
            source="definition", note=f"they share {q(o.get('carrier'))}")
            for o in f.get("overlaps") or []]
    # a misfit: the whole and its parts are ONE group edit
    items = route_misfit(d, f)
    return ([edit_plan.Fix(f"definition:{t}", [items], ctx,
                           source="definition")] if items else [])


def fixes_isolation(d: RepairView, f):
    """One fix per linked pair, keyed by the PAIR — the pair judged from
    both of its claims' calls, or by another check, is one finding.
    Alternatives: the carrier's claim, then the other (never the hypothesis
    or a held claim); votes: how many judgments put the carrier in each."""
    a, out = f["node"], []
    held = set(f.get("held") or ())
    for x in f.get("links") or []:
        o = x["other"]
        nn = isolation_carrier(d, f, x)
        cands = [n for n in ([nn] if nn else []) + [a, o]
                 if n not in held and n != d.hyp_id
                 and n in d.claims]
        opts = [[_paired(isolation_item(d, f, x, n), o if n == a else a)]
                for n in dict.fromkeys(cands)]
        if not opts:
            continue
        raw = x.get("votes") or ({nn: 1} if nn else {})
        votes = {frozenset({("prop", n)}): v for n, v in raw.items()}
        out.append(edit_plan.Fix(_pair_fid(a, o), opts, claim_items({a, o, *held}),
                                 votes, source="isolation",
                                 note=f"carried by {q(x.get('carrier', ''))}"))
    return out


def _fixes_link_consistency(d: RepairView, f):
    """One fix per conflict: rewrite ONE of the two link accounts (the
    weaker link first), never both."""
    t, out = f["target"], []
    for c in f.get("conflicts") or []:
        a, b = c["pair"]
        opts = [[it] for it in (conflict_item(d, t, c, a, b),
                                conflict_item(d, t, c, b, a)) if it]
        if opts:
            out.append(edit_plan.Fix(
                f"link_consistency:{t}:{'|'.join(sorted((a, b)))}", opts,
                frozenset({("reason", (a, t)), ("reason", (b, t))})
                | claim_items({a, b, t}), source="link-consistency"))
    return out


_FIX_BUILDERS = {"cluster": _fixes_cluster, "prop_variety": _fixes_prop_variety,
                 "coparent": _fixes_coparent, "definition": _fixes_definition,
                 "isolation": fixes_isolation,
                 "link_consistency": _fixes_link_consistency}


def fixes_of(d: RepairView, name, route, f):
    """A failure's Fixes: the check's own builder, else its route's items as
    one edit judged against the claims the failure names."""
    if name in _FIX_BUILDERS:
        return _FIX_BUILDERS[name](d, f)
    items = route(d, f)
    if not items:
        return []
    return [edit_plan.Fix(_fid(name, items), [items],
                          claim_items(_failure_claims(d, f))
                          | frozenset(k for k, _kind, _l in items), source=name)]


#: the claims each claim-gate item's judgment reads (its blast radius: a
#: rewrite of any of them makes that verdict stale). Isolation's judge
#: reads every claim, the same for every claim, so its ancestors stand in
#: here: a constant adds nothing to the cost order
ITEM_CLAIMS = {
    "coparent": lambda d, k: {k, *d.mpt.get(k, ())},
    "cluster": lambda d, k: set(d.cl_reads.get(k, ())),
    "restatement": lambda d, k: set(k),
    "gate_family": lambda d, k: {*k, *d.ufam.get(k, ())},
    "definition": lambda d, k: set(d.def_reads.get(k, ())),
    "cause_order": lambda d, k: {k, *d.cause_ids.get(k, ())},
    "premise": lambda d, k: {k, *(c for c, _w in qc_checks.premise_links(d.graph).get(k, ()))},
    "isolation": lambda d, k: {k, *d.iso_anc.get(k, ())},
    "gate_alone": lambda d, k: set(k),
    "gate_strand": lambda d, k: {*k, *qc_checks.gate_strand_claims(d.graph, k[0])},
}
