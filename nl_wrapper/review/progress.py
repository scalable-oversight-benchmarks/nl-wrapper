"""Saved progress and resume (`Progress`): each round's state, put back on a
resumed review."""
import copy
import json
from pathlib import Path

from .. import contracts, errors
from .. import layout as L
from .stage import refresh_numbers


class Progress:
    """The review's own checkpoint (D-72), in its output folder —
    never the run's. `review_progress.json` keeps the round-1 result (with
    its ledger) and every permission verdict as it arrives;
    `review_state.pkl` keeps the live state after the edits, then the sweep
    and the cold review as each finishes. A resumed review skips what is
    there: a crash in the sweep costs neither the review call nor the
    edits. A crash INSIDE the edits re-runs every edit (the permission
    verdicts are kept). `key` ties the files to one input and its options;
    a mismatch refuses to resume."""

    def __init__(self, out, key, resume=False, log=print):
        import threading
        self.json_path = Path(out) / L.REVIEW_PROGRESS_FILE
        self.pkl_path = Path(out) / L.REVIEW_STATE_FILE
        self.lock = threading.Lock()
        self.data, self.state = {"key": key}, {}
        if not resume:
            for p in (self.json_path, self.pkl_path):
                p.unlink(missing_ok=True)
            return
        if self.json_path.exists():
            data = json.loads(self.json_path.read_text())
            if data.get("key") != key:
                raise errors.InputError(f"{self.json_path}: saved for a different input "
                                        f"or options; run without --resume to start over")
            self.data = data
        if self.pkl_path.exists():
            import pickle
            with open(self.pkl_path, "rb") as fh:
                self.state = pickle.load(fh)
        done = [k for k in ("step1", "permission") if self.data.get(k)] + list(self.state)
        log(f"review: resuming — saved: {', '.join(done) or 'nothing'}")

    def put(self, k, v):
        with self.lock:
            self.data[k] = v
            tmp = self.json_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, default=str))
            tmp.replace(self.json_path)

    def put_verdict(self, k, v):
        with self.lock:
            self.data.setdefault("permission", {})[k] = v
        self.put("permission", self.data["permission"])

    def put_state(self, k, v):
        import pickle
        with self.lock:
            self.state[k] = v
            tmp = self.pkl_path.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(self.state, fh)
            tmp.replace(self.pkl_path)


#: the bookkeeping of ReviewState that the edits change (saved with the
#: post-edit state)
ST_SAVED = ("doc", "edits", "edited", "fitted", "written", "claim_modes", "claim_checks",
             "h_start", "h_now", "notes", "history", "gate_checks")


def _apply_plan_edits(d, plan_edits):
    """Put the review's plan entries back into a reloaded topic (a resumed
    review: the topic comes from the run's checkpoint)."""
    d.set_plan(d.stage1.with_entries({x: v["after"] for x, v in plan_edits.items()}))


def restore_saved(st, saved):
    """Put the live decoration and the review's bookkeeping back as they
    were after the edits (a resumed review)."""
    for k in ST_SAVED:
        if k == "history":           # in place: the round loop holds this object
            st.history.__dict__.update(copy.deepcopy(saved["st"][k]).__dict__)
        else:
            setattr(st, k, saved["st"][k])
    restore_decoration(st.d, saved["snap"], st.history)
    refresh_numbers(st, st.doc)


def restore_decoration(d, snap, history):
    """The live decoration as a snapshot left it, with the review's plan
    entries put back into the topic."""
    d.restore(snap, reindex=True)
    _apply_plan_edits(d, history.plan_edits)


def plan_from_review(path):
    """`plan_from`: step 1's result from an earlier review of the SAME run
    (its review.json; the runner's `run.start = "stage3.round1.review"`
    reads <run.from>/review/review.json), so the edits run on a plan already
    read — the
    test then measures the edit machinery, not a new sample of findings.
    Its own ledger comes with it (the stances are numbered against it). An
    older review.json names step 1 "round1" (D-72)."""
    j = contracts.check_stamp(json.loads(Path(path).read_text()), contracts.REVIEW_FORMAT,
                              contracts.REVIEW_VERSION, path)
    if "step1" not in j:
        raise errors.InputError(f"{path}: no step-1 result (a review.json from before 2026-11-04 "
                         "names it round1; upgrade it first)")
    r = j["step1"]
    return {"result": {k: r[k] for k in ("verdict", "case_map_notes", "findings_list",
                                         "findings")},
            "ledger": r["ledger"], "stances_missing": r.get("stances_missing") or [],
            "hybrid": r.get("hybrid"), "source": str(path)}
