"""Shared test helpers: tests that need probability-flow 1.x skip without it."""
import pytest

try:
    import probability_flow as pf
    HAVE_PF = hasattr(pf, "CausalGraph")
except ImportError:          # pragma: no cover - depends on the environment
    pf, HAVE_PF = None, False

needs_pf = pytest.mark.skipif(not HAVE_PF, reason="needs probability-flow 1.x")
