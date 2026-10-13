"""The deterministic edge / gate templates quote the target claim ONCE
(the second half refers back to its odds) and carry band words only."""
import re

import pytest

from nl_wrapper import calibration as C
from nl_wrapper import describe as D

S, T, G = "“the levee is breached”", "“the lower town floods”", "“the pumps are running”"

# (up, down) per case: promoting, inhibiting, mixed with an unchanged half
# either way round, and no bearing.
CASES = {
    "promoting": (3.0, 0.5),
    "inhibiting": (0.5, 2.0),
    "mixed_up_unchanged": (2.5, 1.0),
    "mixed_unchanged_down": (1.0, 0.4),
    "no_bearing": (1.0, 1.0),
}


@pytest.mark.parametrize("case", CASES)
def test_factor_template_quotes_target_once(case):
    up, down = CASES[case]
    text = D.factor_template(up, down, S, T)
    assert text.count(T) == 1, text
    assert text.count(S) == 1, text
    assert not re.search(r"\d", text), text


@pytest.mark.parametrize("case", CASES)
def test_gate_template_quotes_target_once(case):
    up, down = CASES[case]
    gate = {"node": "g7", "up": up, "down": down, "effect": "weakened"}
    text = D.gate_template(gate, G, S, T)
    assert text.count(T) == 1, text
    assert text.count(G) == 1, text
    assert not re.search(r"\d", text), text


def test_removed_gate_quotes_target_once():
    text = D.gate_template({"node": "g7", "effect": "removed"}, G, S, T)
    assert text.count(T) == 1 and text.count(S) == 1, text
    assert "unchanged" in text


def test_factor_template_exact_wording():
    _, w_up = C.factor_to_phrase(3.0)
    _, w_down = C.factor_to_phrase(0.5)
    assert D.factor_template(3.0, 0.5, S, T) == (
        f"Taking {S}: should it turn out true, the odds of {T} would rise by a "
        f"{w_up} factor; should it turn out false, they would fall by a "
        f"{w_down} factor.")
    _, w = C.factor_to_phrase(0.4)
    assert D.factor_template(1.0, 0.4, S, T) == (
        f"Taking {S}: should it turn out true, the odds of {T} would be "
        f"unchanged; should it turn out false, they would fall by a {w} factor.")
    assert D.factor_template(2.5, 1.0, S, T).endswith(
        "; should it turn out false, they would be unchanged.")
    assert D.factor_template(1, 1, S, T) == (
        f"Whether or not {S} holds, the odds of {T} would be unchanged.")
