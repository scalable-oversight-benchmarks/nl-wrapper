"""Shared test setup: the dev tools in tools/ are importable as modules."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
