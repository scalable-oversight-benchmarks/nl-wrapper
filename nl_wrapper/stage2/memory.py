"""Stage 2's repair memory within one QC phase (`Ratchet`): per flagged
item, the text before its first repair and one feedback line per distinct
violation kind, so repairs accumulate instead of oscillating. It is dumped
into the phase's checkpoint record, so a resumed phase repairs as the
uninterrupted one would."""


class Ratchet:
    """Repair memory within one QC phase (claims, or texts).

    Per flagged item — a proposition ("prop", node_id), a reason pair
    ("reason", (source, target)), a blurb ("blurb", node_id), an
    observation ("evidence", node_id), a gate text ("gate_text", key) or a
    whole's constituent texts ("constituent", whole_id; its text is the
    {part: text} snapshot) — it remembers the text before its first repair
    and accumulates one crafted feedback line per DISTINCT violation kind.
    Feedback is never replaced round to round, only extended: a repair that
    trades one violation for a NEW kind gets the standing text REVERTED to
    the original, and the next repair carries EVERY violation seen so far,
    so the writer must fix them all at once instead of oscillating. An item
    a later judgment stops flagging is healed and forgotten. A phase's
    round cap (--qc-rounds) is the parking rule: what is still flagged
    after its last round ships as a residual.

    Pair kinds ("pair:<partner>", and the isolation route's
    "isolation:<partner>") name their partner, but the judges re-read every
    pair each pass, so the partner set shifts on its own: a flag on a new
    partner is no trade (one family per claim), and only this round's pair
    lines are fed back — a partner no longer flagged is healed, and its line
    quotes words the claim may no longer hold."""

    def __init__(self):
        # key -> {"baseline": text, "notes": {kind: line}, "now": {kinds}}
        self._items = {}

    def dump(self):
        """The memory as JSON-able rows, for a phase's checkpoint."""
        return [[k[0], list(k[1]) if isinstance(k[1], tuple) else k[1],
                 v["baseline"], v["notes"], sorted(v.get("now") or ()),
                 bool(v.get("reverted"))]
                for k, v in self._items.items()]

    def load(self, rows):
        for g, i, base, notes, now, reverted in rows or ():
            key = (g, tuple(i) if isinstance(i, list) else i)
            self._items[key] = {"baseline": base, "notes": dict(notes), "now": set(now),
                                "reverted": reverted}

    #: the families whose partner set shifts pass to pass
    VOLATILE = ("pair", "isolation")

    @classmethod
    def family(cls, kind):
        head = kind.split(":", 1)[0]
        return "pair" if head in cls.VOLATILE and ":" in kind else kind

    def begin_round(self, flagged_keys):
        """Forget items the latest judgment no longer flags (healed)."""
        self._items = {k: v for k, v in self._items.items()
                       if k in flagged_keys}
        for v in self._items.values():
            v["now"] = set()

    def observe(self, key, kind, line, current_text):
        """Record one finding. Returns True when the standing text should be
        reverted to the original: the item was already tracked, its text has
        been rewritten since first flagged, and this violation is of a NEW
        family — i.e. the rewrite traded one violation for another."""
        it = self._items.get(key)
        if it is None:
            self._items[key] = {"baseline": current_text,
                                "notes": {kind: line}, "reverted": False,
                                "now": {kind}}
            return False
        revert = (self.family(kind) not in {self.family(k) for k in it["notes"]}
                  and current_text is not None
                  and current_text != it["baseline"])
        it["notes"][kind] = line
        it.setdefault("now", set()).add(kind)
        it["reverted"] = it.get("reverted", False) or revert
        return revert

    def baseline(self, key):
        return self._items[key]["baseline"]

    def kinds(self, key, exclude=()):
        """The kinds `feedback(key, exclude)` carries."""
        it = self._items[key]
        now = it.get("now", set())
        return [kind for kind in it["notes"] if kind not in exclude
                and (self.family(kind) != "pair" or kind in now)]

    def feedback(self, key, exclude=()):
        """The item's full accumulated feedback: one crafted line per
        distinct finding, from every check that flagged it, this round and
        the phase's earlier rounds; once a repair has traded violations
        (and the text was reverted), under a fix-all-at-once header.
        `exclude`: kinds whose findings wait this round (deferred — their
        verdict is stale); isolation lines from earlier rounds are left
        out."""
        it = self._items[key]
        notes = [it["notes"][kind] for kind in self.kinds(key, exclude)]
        if len(notes) <= 1 or not it.get("reverted"):
            return notes
        return (["- this item has been flagged for MULTIPLE distinct "
                 "problems across repair attempts (its text has been "
                 "reverted to the original version) — write a version that "
                 "avoids ALL of the following at once:"]
                + ["  " + n for n in notes])
