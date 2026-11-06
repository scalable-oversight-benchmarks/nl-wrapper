"""The case's entity register: one judged extraction of the case's named
things, then deterministic rules over it (shared report sources, conflict
pairs, name warnings, the cluster check's hints).

A name-matching net cannot see that three names are one group, or that one
source sourced three reports under three names (D-25). One call lists every
named or specifically described thing with its aliases merged; the rules
here then read the register.
"""
import re

ENTITY_REGISTER_SYSTEM = """\
You are given every text of a fictional case file, each tagged with its
item: [n3] a claim, [n3/evidence] the report on file for claim n3,
[n3/source] who or what produced that report, [n3/blurb] the
starting-credence text for claim n3 (how likely it is going in). The
WORLD and HYPOTHESIS lines set the shared scene.

List every PERSON, GROUP of people, VESSEL, INSTITUTION or OFFICE, PLACE
and RECORD or DOCUMENT that is mentioned in TWO OR MORE items, by name or
by a specific description, and give each entry its kind, one of: person,
group, vessel, institution, place, record. MERGE ALIASES: one thing mentioned under
different names or descriptions is ONE entry with one canonical name —
"the ferrymen", "the boat crews" and "the river families" when they are
the same people; a boat called a barge in one item and a lighter in
another when it is the same boat. Never merge two different things that
merely share a kind (two different ledgers stay two). Mark `setting`
true for things of the shared scene: those the WORLD or HYPOTHESIS line
names.

For every entry give its mentions: the item tag exactly as given and the
words used there.

Also list CONFLICTS: one thing given incompatible names or attributes in
different items (two home ports, two different vessel types, two ranks
for one person).

Fill EVERY field of the structured output, in this order: entities
(name, kind, setting, mentions), conflicts (entity, items — the tags of
the items in conflict, exactly as given —, note; empty when none), then
reasoning (brief)."""


def build_entity_register(client, items, world="", hypothesis=""):
    """One judged extraction over the case's texts (`items`: {tag: text},
    tags as in ENTITY_REGISTER_SYSTEM). Returns an EntityRegister whose
    mentions name known tags only."""
    from ..schemas import EntityRegister
    lines = [f"WORLD: {world}", f"HYPOTHESIS: {hypothesis}", ""]
    lines += [f"[{tag}] {text}" for tag, text in items.items() if text]
    reg = client.structured(kind="entity_register", schema=EntityRegister,
                            system=ENTITY_REGISTER_SYSTEM, user="\n".join(lines))
    for e in reg.entities:
        e.mentions = [m for m in e.mentions if m.item.strip() in items]
        for m in e.mentions:
            m.item = m.item.strip()
    reg.entities = [e for e in reg.entities if e.mentions]
    return reg


def _tag_node(tag):
    return tag.split("/", 1)[0]


def entity_shared_sources(register):
    """One failure per entity (not of the shared scene) that is the SOURCE
    of reports on two or more claims ([nX/source] mentions). A PLACE is
    where a source is, never the source itself (D-25)."""
    out = []
    for e in (register.entities if register else []):
        if e.setting or str(e.kind or "").strip().lower() == "place":
            continue
        nodes = sorted({_tag_node(m.item) for m in e.mentions
                        if m.item.endswith("/source")})
        if len(nodes) >= 2:
            out.append({"check": "entity_sources", "kind": "shared_source",
                        "entity": e.name, "nodes": nodes,
                        "note": f"{e.name!r} is the source of the reports on "
                                + ", ".join(nodes)})
    return out


_TAG_RE = re.compile(r"[\w-]+(?:/(?:evidence|source|blurb))?")


def conflict_tags(c, ids):
    """The item tags a register conflict involves: its `items`, else the
    tags its note names (a register read before `items` existed) — only
    those of the case's claims `ids`."""
    tags = list(getattr(c, "items", None) or []) or _TAG_RE.findall(getattr(c, "note", "") or "")
    return [t for t in dict.fromkeys(tags) if _tag_node(t) in ids]


def own_report_counter(c, ids, lowers):
    """Whether a register conflict is a claim against its OWN report where
    that report lowers the claim (`lowers`: the claims whose report on file
    lowers their odds) — counter-evidence by design, no conflict (D-25).
    One whose report should raise its claim stays."""
    tags = conflict_tags(c, ids)
    claims = {_tag_node(t) for t in tags}
    return (len(claims) == 1 and any(t.endswith("/evidence") for t in tags)
            and next(iter(claims)) in lowers)


def conflict_pairs(register, ids):
    """{frozenset of two claims: note} for every register conflict that
    sets two DIFFERENT claims (or their reports) against each other — the
    hints the "cannot both hold" questions get (the isolation check for an
    unlinked pair, the restatement check for a linked one). D-25."""
    out = {}
    for c in (register.conflicts if register else []):
        claims = sorted({_tag_node(t) for t in conflict_tags(c, ids)})
        for i, a in enumerate(claims):
            for b in claims[i + 1:]:
                line = f"{c.entity}: {c.note}".strip()
                k = frozenset((a, b))
                out[k] = f"{out[k]}; {line}" if k in out else line
    return out


def entity_name_warnings(register, strand_of=None, lowers=(), gate_pairs=()):
    """Warnings from the register: every conflict it lists (one thing under
    incompatible names or attributes) but a claim against its own report
    that lowers it (`own_report_counter`), and every invented thing (not of
    the shared scene) mentioned in items of two or more strands
    (`strand_of`: node id -> strand label). A gate shares its link's
    names with that link's two ends by design (P2, D-44): a pair in
    `gate_pairs` (`geometry.gate_link_end_pairs`) puts no two strands
    together."""
    ids = set(strand_of or ()) | {_tag_node(t) for c in (register.conflicts if register else [])
                                  for t in (getattr(c, "items", None) or [])}
    out = [{"check": "entity_names", "kind": "name_conflict", "entity": c.entity,
            "items": conflict_tags(c, ids),
            "note": c.note or "incompatible names or attributes"}
           for c in (register.conflicts if register else [])
           if not own_report_counter(c, ids, set(lowers))]
    gate_pairs = set(gate_pairs)
    for e in (register.entities if register else []):
        if e.setting or not strand_of:
            continue
        at = sorted({_tag_node(m.item) for m in e.mentions if _tag_node(m.item) in strand_of})
        labels = sorted({strand_of[x] for i, a in enumerate(at) for b in at[i + 1:]
                         if strand_of[a] != strand_of[b]
                         and frozenset((a, b)) not in gate_pairs for x in (a, b)})
        if len(labels) >= 2:
            out.append({"check": "entity_names", "kind": "cross_strand",
                        "entity": e.name, "strands": labels,
                        "nodes": sorted({_tag_node(m.item) for m in e.mentions}),
                        "note": f"{e.name!r} appears in strands "
                                + ", ".join(labels)})
    return out


def entity_cluster_hints(warnings):
    """{frozenset of two strand labels: hint} for the cluster check, from
    the register's cross-strand entities."""
    hints = {}
    for w in warnings:
        if w.get("kind") != "cross_strand":
            continue
        labs = w["strands"]
        for i, a in enumerate(labs):
            for b in labs[i + 1:]:
                key = frozenset((a, b))
                line = (f"the same invented thing, {w['entity']!r}, appears in "
                        f"both strands ({', '.join(w['nodes'])}) — check "
                        f"whether it ties their claims together")
                hints[key] = f"{hints[key]}; {line}" if key in hints else line
    return hints
