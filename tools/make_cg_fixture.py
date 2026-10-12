"""Write the probability-flow 1.x fixture document (tests/_cg_fixture.py)
to examples/causal-graph-fixture.json. Needs the 1.x package on the path:

    PYTHONPATH="<pf 1.x checkout>:." python tools/make_cg_fixture.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from _cg_fixture import build  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "examples" / "causal-graph-fixture.json"
    out.write_text(build().to_json())
    print(f"Wrote {out}")
