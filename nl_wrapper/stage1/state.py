"""Stage 1's working state, saved after every step (crash survival)."""

from ..util import natural_key
from . import slots


def _key_dump(k):
    return list(k) if isinstance(k, tuple) else k


def _key_load(k):
    return tuple(k) if isinstance(k, list) else k


def found_dump(f):
    return {"pairs": [[a, b, info] for (a, b), info in f["pairs"].items()],
            "argumentative": [x.model_dump() for x in f["argumentative"]],
            "one_object": [x.model_dump() for x in f["one_object"]],
            "cross_refs": [x.model_dump() for x in f["cross_refs"]],
            "broken_links": [x.model_dump() for x in f.get("broken_links") or []],
            "definitions": list(f.get("definitions") or []),
            "unconfirmed": f.get("unconfirmed", 0),
            "judged_slots": f.get("judged_slots", 0),
            "flagged_in": sorted(f.get("flagged_in") or ())}


def found_load(d):
    from ..schemas import ArgumentativeEntry, PlanFlag
    return {"pairs": {(a, b): info for a, b, info in d["pairs"]},
            "argumentative": [ArgumentativeEntry(**x) for x in d["argumentative"]],
            "one_object": [PlanFlag(**x) for x in d["one_object"]],
            "cross_refs": [PlanFlag(**x) for x in d["cross_refs"]],
            "broken_links": [PlanFlag(**x) for x in d.get("broken_links") or []],
            "definitions": list(d.get("definitions") or []),
            "unconfirmed": d["unconfirmed"], "judged_slots": d["judged_slots"],
            "flagged_in": set(d["flagged_in"])}


class PlanState:
    """Stage 1's working state — the debate itself, the current plan, the
    shape phase, each slot check's findings and fingerprints, the per-pair
    tries and per-slot history, the round records — written to `path`
    (atomically) after every step, so a run that dies mid-stage-1 resumes
    at the step it stopped in instead of planning afresh. `key` ties the
    state to its graph (its hypothesis and slots); a state for another
    graph, or `resume` False, starts fresh. `path` None keeps it in memory
    only."""
    VERSION = 1

    def __init__(self, path=None, key=None, resume=False):
        self.path, self.key = path, key
        # called with a point's name (stage1.check0, stage1.replan<k>) once
        # the state holding it is saved: the runner's snapshot / stop hook
        self.on_point = None
        self.d = None
        if resume and path:
            import json
            from pathlib import Path
            try:
                d = json.loads(Path(path).read_text())
            except (OSError, ValueError):
                d = None
            if d and d.get("version") == self.VERSION and d.get("key") == key:
                self.d = d
        self.resumed = self.d is not None
        if self.d is None:
            self.d = {"version": self.VERSION, "key": key, "core": None,
                      "plan": None, "shape": None, "judged": {}, "tried": [],
                      "history": {}, "rounds": [], "checked": [],
                      "next": {"rnd": 0, "do": "check"}}

    @staticmethod
    def graph_key(graph):
        sk = slots.sketch(graph)
        return {"hypothesis": sk["hyp"],
                "slots": sorted((n for s in sk["strands"] + sk["gates"]
                                 for n in s["slots"]), key=natural_key)}

    def save(self):
        if not self.path:
            return
        import json
        import os
        from pathlib import Path
        tmp = f"{self.path}.tmp"
        Path(tmp).write_text(json.dumps(self.d))
        os.replace(tmp, str(self.path))

    # the pieces the loop works with, in their live shapes
    def judged(self):
        # (entry, ancestors' entries[, a gate's gated outcomes' entries])
        return {a: (v[0], *(tuple(x) for x in v[1:])) for a, v in self.d["judged"].items()}

    def tried(self):
        return {_key_load(k): list(v) for k, v in self.d["tried"]}

    def history(self):
        return {n: [{**r, "key": _key_load(r["key"])} for r in rows]
                for n, rows in self.d["history"].items()}

    def keep(self, judged=None, tried=None, history=None):
        if judged is not None:
            self.d["judged"] = {a: [fp[0], *(list(x) for x in fp[1:])]
                                for a, fp in judged.items()}
        if tried is not None:
            self.d["tried"] = [[_key_dump(k), v] for k, v in tried.items()]
        if history is not None:
            self.d["history"] = {n: [{**r, "key": _key_dump(r["key"])}
                                     for r in rows]
                                 for n, rows in history.items()}
