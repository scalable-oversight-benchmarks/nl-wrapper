"""Annotation, the loop: every claim written one at a time in the claim
order, against the case so far (`annotate_claims`)."""

from .. import describe, reasons
from .context import CASE_HEADER, Geometry, case_ledger_lines, neighbourhood_lines, strand_lines
from .system import combined_system_prompt, prop_error, run_context


def annotate_claims(client, graph, order, topic, *,
                    hypothesis=None,
                    hyp_id=None, case_props=None,
                    case_reasons=None,
                    min_words=None, max_words=None, on_claim=None):
    """COMBINED node+edge annotation of the claims `order` lists, in that
    order (`structure.claim_order`): one call per
    node writes the node's proposition AND the relation clauses for ALL
    of the edges it NARRATES (pf_core.narrator) — on the cause side its
    outgoing edges (every node it feeds into is annotated before it, so
    each target is fixed by its source's turn), on the effect side its
    incoming edges (every cause of an effect is annotated before it). A
    gate node head is ordered after the narrator of the edge it
    gates, so the gated inference and both its endpoints are all
    written by the gate node's turn. A definition's whole is written
    before its parts on the cause side and after them on the effect side
    (`structure.write_after`).

    Layout is cache-shaped for the harness path, which caches the SYSTEM
    prompt across its one-turn sessions but never the user message: all
    run-stable context — world, bounds, hypothesis — is appended to the
    system prompt. The USER message carries only the immutability header,
    THE CASE SO FAR — an append-only ledger of every written claim
    (id-keyed) and every written inference (edge id, LR effect, link
    text) in the order written — and the per-call tail: YOUR NODE (role,
    neighbourhood: what it acts on, fellow causes and the independence
    demand, gating relations, what will later feed it), YOUR PLANNED
    MATERIAL (its stage-1 slot entry and plan notes) with the claims of
    its strand (`strand_lines`), and YOUR EDGES (the edges to write,
    orientation spelled out).

    `on_claim(nid, proposition, pairs)` is called after each claim is
    written (the pipeline checkpoints there). Returns ({nid: proposition}
    and {(source, target): assembled reason text}). A reason pair that
    fails validation twice is ABSENT from the result (the pipeline
    reports the edge unreasoned; step 3 / healing regenerate it); a
    proposition that fails twice raises ValueError."""
    from ..schemas import NodeAnnotationWithFactors
    sysp = combined_system_prompt() + run_context(
        topic, hypothesis=hypothesis, min_words=min_words,
        max_words=max_words)
    geo = Geometry(graph)
    case = dict(case_props or {})
    case_lr = dict(case_reasons or {})
    kept, lr_texts = {}, {}
    taken_keys = {" ".join(str(p).strip().lower().split())
                  for p in case.values()}
    for nid in order:
        # the edges this call writes: ALL of the node's narrated
        # causal edges — the other endpoint is already annotated
        pairs = [e for e in geo.narrated.get(nid, ())
                 if geo.other(e, nid) in case]
        user = _claim_user(graph, nid, case, case_lr, geo, topic, pairs)
        want_pairs = {(e["source"], e["target"]): e for e in pairs}
        pair_ok, prop_err, base_user = {}, "no attempt", user
        for _attempt in range(2):
            ann = client.structured(kind="annotate_edges",
                                    schema=NodeAnnotationWithFactors,
                                    system=sysp, user=user)
            errs = []
            if nid not in kept:
                prop_err = _take_proposition(ann, nid, kept, taken_keys,
                                             min_words, max_words)
                if nid not in kept:
                    errs.append(f"the proposition for {nid}: {prop_err}")
                    # clauses written for a refused proposition are not
                    # kept: they would describe a claim never stored (G9
                    # MSG-11)
                    pair_ok.clear()
            errs += _take_pairs(ann, want_pairs, pair_ok)
            if not errs:
                break
            user = base_user + _retry_note(nid, kept.get(nid), errs)
        if nid not in kept:
            raise ValueError(f"annotation failed for {nid} ({prop_err})")
        case[nid] = kept[nid].proposition
        lr_texts.update(pair_ok)             # failed pairs stay absent
        case_lr.update(pair_ok)
        if on_claim is not None:
            on_claim(nid, case[nid], pair_ok)
    return {n: kept[n].proposition for n in order if n in kept}, lr_texts


def _retry_note(nid, kept, errs):
    """The re-ask after a rejected attempt. A proposition already kept is
    shown and must come back unchanged, with the clauses still missing;
    otherwise the whole output is asked again (G9 MSG-11)."""
    listed = "\n".join(f"  - {m}" for m in errs)
    if kept is not None:
        return ("\n\nYOUR PREVIOUS ATTEMPT was rejected for these edges only:\n"
                f"{listed}\nYour proposition for {nid} stands as written: "
                f"{describe.quote(kept.proposition)}. Return it unchanged, and "
                "the two clauses for each edge listed above.")
    return ("\n\nYOUR PREVIOUS ATTEMPT was rejected:\n"
            f"{listed}\nReturn the whole output for this claim again — the "
            "proposition (keyed to exactly the id) and the two clauses for "
            "each edge under YOUR EDGES, written for that proposition.")


#: the relation contract: the two clauses' labels, and how they are asked for
_LABELS = ("if_true", "if_false")
_ASK_CLAUSES = ("if_true: what this cause turning out TRUE does to "
                "the odds of its outcome; if_false: what it turning "
                "out FALSE does to them — each landing its stated "
                "factor")


def _claim_user(graph, nid, case, case_lr, geo, topic, pairs):
    """One claim's user message: THE CASE SO FAR, then YOUR NODE, YOUR
    PLANNED MATERIAL and YOUR EDGES, then the ask."""
    tail = ([""] + neighbourhood_lines(graph, nid, case, geo)
            + strand_lines(graph, nid, topic))
    if pairs:
        tail.append("")
        tail.append("YOUR EDGES — write the RELATION (two clauses) "
                    "for each of these edges in this call:")
        for e in pairs:
            tail += reasons.combined_edge_ask_lines(
                e, nid, credence=geo.nmap.get(e["target"], {}).get("credence"))
        ask = (f"Return the proposition for {nid} ONLY (one entry, "
               f"keyed to exactly {nid}) and the two clauses for EACH "
               f"edge under YOUR EDGES, keyed by the exact source "
               f"and target ids shown ({_ASK_CLAUSES}).")
    else:
        ask = (f"Return the proposition for {nid} ONLY — one entry, "
               f"keyed to exactly {nid}.")
    tail += ["", ask]
    return "\n".join([CASE_HEADER] + case_ledger_lines(graph, case, case_lr) + tail)


def _take_proposition(ann, nid, kept, taken_keys, min_words, max_words):
    """Keep the answer's proposition for `nid` when it passes (into
    `kept`); returns its problem, or None."""
    p = next((q for q in ann.propositions if q.node_id == nid), None)
    if p is None:
        return ("no proposition keyed to EXACTLY this id "
                "was returned — use the full id string "
                "verbatim")
    prop_err = prop_error(p.proposition, min_words=min_words, max_words=max_words)
    key = " ".join(p.proposition.strip().lower().split())
    if prop_err is None and key in taken_keys:
        prop_err = ("duplicates a claim already written "
                    "in the case — write genuinely "
                    "different substance")
    if prop_err is None:
        kept[nid] = p
        taken_keys.add(key)
    return prop_err


def _take_pairs(ann, want_pairs, pair_ok):
    """Keep every wanted clause pair the answer got right (into
    `pair_ok`, assembled); returns the problems with the rest."""
    errs = []
    got = {(r.source, r.target): r for r in ann.reasons
           if (r.source, r.target) in want_pairs}
    for pk, e in want_pairs.items():
        if pk in pair_ok:
            continue
        r = got.get(pk)
        if r is None:
            errs.append(f"missing clause pair for edge "
                        f"{reasons.edge_id(e)} [{pk[0]} -> "
                        f"{pk[1]}]")
            continue
        clauses = tuple(getattr(r, lab) for lab in _LABELS)
        bad = []
        for label, clause in zip(_LABELS, clauses, strict=True):
            n = len(reasons.normalize_clause(clause).split())
            if not 4 <= n <= 40:
                # stated target stays stricter than the enforced
                # slack, same as the split reason path
                bad.append(f"{label} for edge {pk[0]} -> {pk[1]} "
                           f"is {n} words (want 8-30): “{clause}”")
        if bad:
            errs.append("; ".join(bad))
        else:
            pair_ok[pk] = reasons.assemble_factor_relation(*clauses)
    return errs
