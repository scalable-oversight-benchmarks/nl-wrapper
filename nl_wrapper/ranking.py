"""Link ranking: does a claim's strongest link READ strongest?

A claim with two or more causes (or two or more outcomes) carries one
number per link. The claims themselves suggest a strength too — some
pairings read as a tight, obvious connection, others as a stretch — so the
link whose claims fit best can read strongest even when its numbers are
weaker. The ranking judge reads one claim and its linked claims and ranks
the links strongest first; scoring compares that order with the numbers.

A link's strength is its separation |log2(UP / DOWN)| in bits: how far the
outcome's odds differ between the cause turning out true and turning out
false, in either direction. A pair of links is SCORED when their strengths
differ by at least `MIN_GAP_BITS`; closer pairs are reported but not
counted, since the text cannot be expected to order them.

Three reading modes (`MODES`):

  claims    the claims alone — the strength the pairing itself implies
  text      the claims and each link's generated relation text (the
            edge's `decorations.fuzzy`) — what a reader of the document sees
  template  the claims and each link's template rendered at the CURRENT
            band words — a control: what the band words alone can carry

`ranking_sets(read)` takes `decorated.read(...)` output."""
import hashlib
import math
import random

from . import describe

#: two links are scored when their strengths differ by at least this many
#: bits (about two thirds of a factor band)
MIN_GAP_BITS = 0.5

MODES = ("claims", "text", "template")

RANKING_SYSTEM = """\
You will be given one claim from a case file describing a fictional world
(the FOCUS claim) and two or more links, each joining it to another claim:
either each other claim is a possible CAUSE of the focus claim, or the
focus claim is a possible cause of each other claim (its OUTCOMES).
Assume this world operates under the same physical, causal, and
statistical regularities as the real world; ignore narrative conventions.

Rank the links from STRONGEST to WEAKEST. A link's strength is how much
the outcome's chance differs between the cause turning out true and
turning out false — how far learning the cause would move the odds of the
outcome. Direction does not matter: a cause that makes its outcome less
likely counts by how much it lowers it.

{mode}

Use every label exactly once, with no ties: when two links seem equal, put
first the one you judge even slightly stronger.

Fill EVERY field of the structured output: reasoning (brief), order (the
labels, strongest first)."""

MODE_TEXT = {
    "claims": ("Judge from the claims themselves: how strongly, in a world\n"
               "like ours, each cause would bear on its outcome."),
    "text": ("Each link comes with the case file's account of it. The case\n"
             "file is authoritative about this world."),
    "template": ("Each link comes with the case file's account of it. The case\n"
                 "file is authoritative about this world."),
}


def system(mode):
    return RANKING_SYSTEM.format(mode=MODE_TEXT[mode])


def strength(up, down):
    """A link's separation in bits: |log2(UP / DOWN)|."""
    return abs(math.log2(up / down))


def ranking_sets(read, min_gap=MIN_GAP_BITS):
    """Every claim with two or more causes, or two or more outcomes, that has
    at least one SCORED pair (strengths at least `min_gap` bits apart). One
    record per (claim, side): its links strongest first by the numbers."""
    N, E = read["nodes"], read["edges"]
    out = []
    for nid, n in N.items():
        for side, ids, other in (("causes", n["in"], "source"),
                                 ("outcomes", n["out"], "target")):
            if len(ids) < 2:
                continue
            links = sorted(({"edge": eid, "other": E[eid][other],
                             "source": E[eid]["source"], "target": E[eid]["target"],
                             "up": E[eid]["up"], "down": E[eid]["down"],
                             "bits": strength(E[eid]["up"], E[eid]["down"])}
                            for eid in ids), key=lambda x: -x["bits"])
            pairs = [(a["edge"], b["edge"], a["bits"] - b["bits"])
                     for i, a in enumerate(links) for b in links[i + 1:]]
            if any(g >= min_gap for _, _, g in pairs):
                out.append({"node": nid, "side": side, "links": links,
                            "pairs": pairs})
    return out


def _shuffled(links, seed):
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:12], 16))
    links = list(links)
    rng.shuffle(links)
    return links


def ranking_user(rset, read, mode, vote=0):
    """The judge's user message for one set. The links are shown in a seeded
    shuffled order rotated by `vote`, so successive votes put a different
    link first (position must not decide the rank). Returns
    (user, {label: edge id})."""
    N, E = read["nodes"], read["edges"]
    focus = N[rset["node"]]["proposition"]
    shown = _shuffled(rset["links"], f"{rset['node']}|{rset['side']}|{mode}")
    k = vote % len(shown)
    shown = shown[k:] + shown[:k]
    head = (f"Focus claim: {describe.quote(focus)}\n\n"
            + ("Its possible causes (each link: cause -> the focus claim):"
               if rset["side"] == "causes" else
               "Its possible outcomes (each link: the focus claim -> outcome):"))
    lines, labels = [head], {}
    for i, lk in enumerate(shown):
        lab = chr(ord("A") + i)
        labels[lab] = lk["edge"]
        role = "Cause" if rset["side"] == "causes" else "Outcome"
        lines.append(f"\n{lab}. {role}: {describe.quote(N[lk['other']]['proposition'])}")
        if mode == "text":
            lines.append(f'   Account on file: "{E[lk["edge"]]["relation"] or ""}"')
        elif mode == "template":
            e = E[lk["edge"]]
            tmpl = describe.factor_template(e["up"], e["down"],
                                            describe.quote(N[e["source"]]["proposition"]),
                                            describe.quote(N[e["target"]]["proposition"]))
            lines.append(f'   Account on file: "{tmpl}"')
    return "\n".join(lines), labels


def score(rset, order, labels, min_gap=MIN_GAP_BITS):
    """One judgment against the numbers. `order` is the judge's labels,
    strongest first. Returns None for an unusable order (a label missing,
    repeated or unknown), else {"rank": [edge ids], "pairs": [...],
    "scored": n, "inverted": n}: each pair (stronger, weaker by the
    numbers, gap bits, inverted?), scored when the gap is >= min_gap."""
    order = [str(x).strip().rstrip(".").upper() for x in order]
    if sorted(order) != sorted(labels):
        return None
    pos = {labels[lab]: i for i, lab in enumerate(order)}
    pairs = [{"stronger": a, "weaker": b, "gap": round(g, 3),
              "scored": g >= min_gap, "inverted": pos[a] > pos[b]}
             for a, b, g in rset["pairs"]]
    return {"rank": [labels[lab] for lab in order], "pairs": pairs,
            "scored": sum(p["scored"] for p in pairs),
            "inverted": sum(p["scored"] and p["inverted"] for p in pairs)}
