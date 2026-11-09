"""Findings the confirmation step rejected, carried across rounds (D-130).

A critical or major finding of the editing review that independent
judgments did not confirm is recorded, never edited. The next round's
reviewers often raise it again, and confirming it again costs two or three
calls for the same answer (G4: n7/n9, n0→n3, n0→n19 re-raised and rejected
every round; on Opus 5.5 n1/n5→n2 in every round of two runs).

A rejected finding is remembered by the claims it names, with a
fingerprint of what it reads. A later finding on the same claims (whatever
its category) is taken as rejected again, with no call, while nothing in
that fingerprint has changed. Any change to a related text reconfirms it
(user, 2026-11-09), and only those (D-140, after D-130's first fingerprint,
which took in every link at a named claim and the texts at its far ends,
reset every round on unrelated edits and carried nothing on
connected-1080):
- the claims it names: their text, starting-credence texts and reports;
- the links between those claims: their accounts and gate texts;
- the claims each named claim is held against when its isolation is judged
  (`iso_anc`, the held sets): their text;
- the part texts linking those claims to a definition among them.
"""
import hashlib


def claims_of(d, f):
    """The claims a finding names: link ends, gate and its link, report
    owners, bare claim ids."""
    ev_of = {(e or {}).get("id"): c for c, e in (d.graph.get("evidence") or {}).items()}
    out = set()
    for item in f.items:
        item = item.strip()
        if item.startswith("report of "):
            item = item[len("report of "):]
        for part in item.replace("|", "->").split("->"):
            part = part.strip()
            if part in d.glossary:
                out.add(part)
            elif part in ev_of:
                out.add(ev_of[part])
    return frozenset(out)


def reads_fingerprint(d, claims):
    """A hash of every text a confirmation of a finding on `claims` could
    turn on (the module docstring's list)."""
    texts = []
    for c in sorted(claims):
        texts.append(("claim", c, d.glossary.get(c)))
        texts.append(("cred", c, str(d.blurbs.get(c))))
        texts.append(("report", c, str(d.evidence_texts.get(c))))
    for k in sorted(k for k in d.relations if k[0] in claims and k[1] in claims):
        texts.append(("link", k, str(d.relations.get(k))))
    for g in sorted(gk for gk in d.gate_keys if gk[1] in claims and gk[2] in claims):
        texts.append(("gate", g, str(d.gate_texts.get(g))))
    held = sorted({h for c in claims for h in d.iso_anc.get(c, ())} - set(claims))
    texts += [("held", h, d.glossary.get(h)) for h in held]
    for w, parts in sorted(d.parts_of.items()):
        for s in sorted(parts):
            if w in claims and s in claims:
                texts.append(("part", s, w, str(d.constituent_texts.get((s, w)))))
    return hashlib.sha1(repr(texts).encode()).hexdigest()


def _table(st):
    """The history's table {claims: {"round", "fp"}} (made on first use: a
    review saved before D-130 has none)."""
    if not hasattr(st.history, "rejected"):
        st.history.rejected = {}
    return st.history.rejected


def carried(st, f):
    """The round in which a finding on the same claims was rejected, while
    nothing it reads has changed since; else None."""
    cl = claims_of(st.d, f)
    rec = _table(st).get(cl) if cl else None
    if rec and rec["fp"] == reads_fingerprint(st.d, cl):
        return rec["round"]
    return None


def remember(st, findings, out):
    """After a confirmation: a finding judged not real is remembered (with
    the round and the fingerprint as it now stands); one judged real is
    forgotten, so its claims are judged again next time."""
    table = _table(st)
    for f in findings:
        rec = out.get(f.id)
        cl = claims_of(st.d, f)
        if rec is None or not cl or rec.get("carried_from"):
            continue
        if rec["real"]:
            table.pop(cl, None)
        else:
            table[cl] = {"round": st.history.round, "fp": reads_fingerprint(st.d, cl)}
