"""Golden files: outputs pinned as they are, so a refactor that changes
behaviour fails (tests/golden/README.md).

`check_json` / `check_text` compare against tests/golden/<rel>. With
NLW_UPDATE_GOLDEN=1 in the environment they write the file instead; an
update is a deliberate behaviour change, to be read in the diff."""
import difflib
import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parent / "golden"
UPDATE = os.environ.get("NLW_UPDATE_GOLDEN") == "1"

#: keys whose values change from run to run (clock, machine)
VOLATILE = {"wall_s", "timestamp", "duration_s", "waited_s"}


def normalize(x, subs=()):
    """`x` with the volatile keys dropped and every (old, new) of `subs`
    replaced in strings (absolute paths of a run's folder, say)."""
    if isinstance(x, dict):
        return {k: normalize(v, subs) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        out = [normalize(v, subs) for v in x]
        # a check's findings come in the order its concurrent judges
        # finished: compared as a set (a cleanup item: sort them at source)
        if out and all(isinstance(v, dict) and "check" in v for v in out):
            out.sort(key=lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False))
        return out
    if isinstance(x, str):
        for old, new in subs:
            x = x.replace(old, new)
    return x


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def check_text(rel, text):
    path = GOLDEN / rel
    if UPDATE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return
    if not path.exists():
        pytest.fail(f"no golden file {rel}: run with NLW_UPDATE_GOLDEN=1 to write it")
    want = path.read_text()
    if text != want:
        diff = list(difflib.unified_diff(want.splitlines(), text.splitlines(),
                                         f"golden/{rel}", "now", lineterm="", n=2))
        more = f"\n... {len(diff) - 80} more diff lines" if len(diff) > 80 else ""
        pytest.fail(f"{rel} changed (NLW_UPDATE_GOLDEN=1 rewrites it if the change is "
                    f"meant):\n" + "\n".join(diff[:80]) + more, pytrace=False)


def check_json(rel, obj, subs=()):
    check_text(rel, dumps(normalize(obj, subs)))


def shape(x, depth=3):
    """The structure of `x` without its values: dict keys (sorted), the
    shape of a list's first element, the type name of a leaf. For large
    state files (checkpoints) whose layout, not content, is the contract."""
    if depth == 0:
        return type(x).__name__
    if isinstance(x, dict):
        return {k: shape(v, depth - 1) for k, v in sorted(x.items())}
    if isinstance(x, list):
        return [shape(x[0], depth - 1)] if x else []
    return type(x).__name__


def sha(text):
    return hashlib.sha1((text or "").encode()).hexdigest()[:12]


def load_input(rel):
    """A recorded input (tests/golden/<rel>, gzipped JSON or plain text)."""
    path = GOLDEN / rel
    raw = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return json.loads(raw) if ".json" in path.name else raw
