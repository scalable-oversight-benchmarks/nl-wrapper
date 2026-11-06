"""The repair round's edit plan: which text each finding is fixed in, and
which findings wait.

Every finding of a QC pass becomes a `Fix`: its alternative edits (each a
list of repair items — usually one, the claim to change; a group edit such
as a definition's whole and parts changes several at once), the texts its
judgment read (`context`), and how many judgments named each alternative as
the carrier (`votes`). A pair of claims flagged by several checks, or from
both of its claims' calls, is ONE finding (one fid). Per round the planner

  1. keeps only alternatives that change claims the round's findings NAME
     (`eligible`): a claim no finding names is never rewritten;
  2. COVERS greedily: repeatedly the target that fixes the most remaining
     findings, ties broken by the cost order — not changed earlier this
     phase, then the fewest verdicts holding its text (blast radius), then
     the fewest dependent texts, then the later-written;
  3. FREEZES: walking the fixes — those deferred last round first, then
     upstream first — a fix is accepted only when no text its judgment read
     is changing this round and its own target is no accepted fix's
     context; else it tries its other alternatives, else it is DEFERRED:
     re-judged next pass against the new texts, never repaired on a stale
     verdict. A finding deferred one round goes first the next, so a claim
     flagged every round cannot starve the findings that hold it.

Within a round each text is either changed or held, never both. Nothing is
given up early: a finding is repaired every round it is flagged, up to the
phase's round cap (and the one extra round for deferred work)."""
from collections import Counter
from dataclasses import dataclass, field, replace


@dataclass
class Fix:
    """One finding's repair choices. `options` are alternative edits in
    preference order, each a list of (item key, kind, line); `context` the
    item keys its judgment read; `votes` {frozenset of targets: judgments
    naming that alternative as the carrier}; `source` the check that raised
    it and `note` a short gist, for the "also flagged by" line when another
    check raised the same finding."""
    fid: str
    options: list
    context: frozenset = frozenset()
    votes: dict = field(default_factory=dict)
    source: str = ""
    note: str = ""
    sources: tuple = ()          # every check that raised it (set by merge)


def targets(option):
    return frozenset(k for k, _kind, _line in option)


def _also(line, fx):
    """A line another check also raised: the second check's gist, never its
    name (G9 MSG-22)."""
    gist = f" ({fx.note})" if fx.note else ""
    return f"{line} A second check found the same{gist}."


def merge(fixes):
    """One Fix per fid, in first-seen order: a pair flagged from both of its
    claims' calls, or by several checks, is ONE finding — alternatives,
    contexts and votes pooled; an alternative another check also raised
    keeps the first check's line with an "also flagged by" note."""
    out, seen = {}, {}
    for fx in fixes:
        cur = out.get(fx.fid)
        if cur is None:
            out[fx.fid] = Fix(fx.fid, [list(o) for o in fx.options],
                              frozenset(fx.context), dict(fx.votes),
                              fx.source, fx.note, (fx.source,))
            seen[fx.fid] = {fx.source}
            continue
        new_source = fx.source not in seen[fx.fid]
        seen[fx.fid].add(fx.source)
        if new_source:
            cur.sources = cur.sources + (fx.source,)
        by_t = {targets(o): o for o in cur.options}
        for o in fx.options:
            have = by_t.get(targets(o))
            if have is None:
                cur.options.append(list(o))
            elif new_source and len(have) == 1:
                k, kind, line = have[0]
                have[0] = (k, kind, _also(line, fx))
        cur.context = cur.context | fx.context
        for t, v in fx.votes.items():
            cur.votes[t] = cur.votes.get(t, 0) + v
    return list(out.values())


def allowed(fx):
    """The alternatives in play: when the judgments put the carrier in ONE
    alternative only, that one; on a split, every alternative they named;
    with no votes at all, every alternative."""
    named = {t for t, v in fx.votes.items() if v > 0}
    opts = [o for o in fx.options if targets(o) in named] if named else []
    return opts or list(fx.options)


@dataclass
class Plan:
    items: list                 # [(item key, kind, line)] to repair now
    accepted: dict              # fid -> frozenset of targets changed
    deferred: list              # fids waiting for their context to settle
    ineligible: list            # fids with no alternative on a named claim


class EditPlanner:
    """One QC phase's edit planning. `cost(key)` -> a sortable tuple (the
    blast radius, dependent texts, writing order of one item); `depth(key)`
    -> how far downstream the item sits (upstream fixes are accepted
    first)."""

    def __init__(self, cost, depth):
        self.cost, self.depth = cost, depth
        self.attempts = Counter()       # fid -> rounds it was repaired in
        self.changed = set()            # item keys changed this phase
        self.deferred_seen = set()      # fids deferred at least once
        self.deferred_last = set()      # fids deferred by the latest plan
        self.passage_tried = set()      # fids whose claims had a passage edit

    def _set_cost(self, ts):
        ts = sorted(ts, key=str)
        parts = [self.cost(t) for t in ts]
        summed = tuple(sum(p[i] for p in parts) for i in range(len(parts[0])))
        return (sum(1 for t in ts if t in self.changed), *summed,
                tuple(str(t) for t in ts))

    def unattempted(self, fixes):
        """The fids among `fixes` deferred earlier and never attempted —
        the work an extra round exists for."""
        return {fx.fid for fx in merge(fixes)
                if fx.fid in self.deferred_seen and not self.attempts[fx.fid]}

    def plan(self, fixes, only=None, eligible=None):
        """The round's plan over this pass's `fixes` (`only`: restrict to
        these fids — an extra round's deferred work; `eligible`: the claim
        keys a finding names — no other claim is ever a target)."""
        live, ineligible = {}, []
        for fx in merge(fixes):
            if only is not None and fx.fid not in only:
                continue
            if eligible is not None:          # a copy: the caller's Fix stays
                fx = replace(fx, options=[o for o in fx.options
                                          if all(k[0] != "prop" or k in eligible
                                                 for k in targets(o))])
            if fx.options:
                live[fx.fid] = fx
            else:
                ineligible.append(fx.fid)

        # cover: the target fixing the most remaining findings, then cost
        assign, pool = {}, dict(live)
        while pool:
            tally = {}
            for fid, fx in pool.items():
                for o in allowed(fx):
                    tally.setdefault(targets(o), []).append(fid)
            best = min(tally, key=lambda ts: (-len(tally[ts]), self._set_cost(ts)))
            for fid in tally[best]:
                assign[fid] = best
                pool.pop(fid)

        # freeze: last round's deferred first, then upstream first; a text is
        # changed or held, never both
        def order(fid):
            ts = assign[fid]
            return (fid not in self.deferred_last,
                    min(self.depth(t) for t in ts), self._set_cost(ts), fid)

        moving, held = set(), set()
        accepted, deferred, items = {}, [], []
        for fid in sorted(assign, key=order):
            fx = live[fid]
            tries = [assign[fid]] + sorted(
                (targets(o) for o in allowed(fx) if targets(o) != assign[fid]),
                key=self._set_cost)
            for ts in tries:
                ctx = fx.context - ts
                if ctx & moving or ts & held:
                    continue
                accepted[fid] = ts
                moving |= ts
                held |= ctx
                items += next(o for o in fx.options if targets(o) == ts)
                break
            else:
                deferred.append(fid)
        self.deferred_seen.update(deferred)
        self.deferred_last = set(deferred)
        return Plan(items, accepted, deferred, sorted(ineligible))

    def record(self, plan):
        """Count the round's edits: one per accepted finding."""
        for fid, ts in plan.accepted.items():
            self.attempts[fid] += 1
            self.changed |= set(ts)
