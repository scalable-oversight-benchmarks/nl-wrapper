"""Topic bank: clash grades and the clash / category filters."""
import random
import subprocess
import sys
from pathlib import Path

import pytest

from nl_wrapper import topics

ROOT = Path(__file__).resolve().parents[1]


def test_every_topic_has_valid_clash():
    assert len(topics.TOPICS) == 50
    assert len({t["id"] for t in topics.TOPICS}) == 50
    for t in topics.TOPICS:
        assert t.get("clash") in topics.CLASH_LEVELS, t["id"]
    # every grade is in use, so max_clash="low" is never an empty pool
    assert {t["clash"] for t in topics.TOPICS} == set(topics.CLASH_LEVELS)


def test_grades_doc_matches_bank():
    """docs/topic-clash-grades.md lists every topic with its bank grade."""
    doc = (ROOT / "docs" / "topic-clash-grades.md").read_text()
    rows = {}
    for line in doc.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0].startswith("`"):
            rows[cells[0].strip("`")] = cells[3]
    assert rows == {t["id"]: t["clash"] for t in topics.TOPICS}


def test_kic9_dimming_is_high_clash():
    assert topics.get("kic9-dimming")["clash"] == "high"


@pytest.mark.parametrize("level,allowed", [
    ("low", {"low"}),
    ("medium", {"low", "medium"}),
    ("high", {"low", "medium", "high"}),
])
def test_by_clash_returns_only_matching(level, allowed):
    rows = topics.by_clash(level)
    assert rows and all(t["clash"] in allowed for t in rows)
    expected = [t for t in topics.TOPICS if t["clash"] in allowed]
    assert rows == expected                       # bank order kept
    for seed in range(40):
        assert topics.pick(seed, max_clash=level)["clash"] in allowed


def test_by_clash_high_is_whole_bank():
    assert topics.by_clash("high") == topics.TOPICS


def test_bad_clash_level_errors():
    with pytest.raises(ValueError, match="max_clash must be one of"):
        topics.by_clash("hi")
    with pytest.raises(ValueError, match="max_clash must be one of"):
        topics.pick(1, max_clash="none")
    with pytest.raises(ValueError, match="max_clash must be one of"):
        topics.by_category("astronomy", max_clash="LOW")


def test_empty_filter_errors_clearly():
    # astronomy holds only kic9-dimming, graded high
    assert topics.by_category("astronomy", max_clash="low") == []
    with pytest.raises(ValueError, match="no topic matches"):
        topics.pick(3, category="astronomy", max_clash="low")
    with pytest.raises(ValueError, match="no topic matches"):
        topics.pick(3, category="no such category")


def test_category_filter():
    t = topics.pick(5, category="astronomy")
    assert t["id"] == "kic9-dimming"
    rows = topics.by_category("mystery", max_clash="low")
    assert [t["id"] for t in rows] == ["lighthouse-disappearance"]


def test_default_behaviour_unchanged():
    """No filter: pick(seed) is exactly random.Random(seed).choice(TOPICS)
    (the mapping the harness reproduces) and by_category is unfiltered."""
    for seed in [None, 0, 1, 7, 42, 123]:
        if seed is None:
            assert topics.pick() in topics.TOPICS
            continue
        assert topics.pick(seed) is random.Random(seed).choice(topics.TOPICS)
        assert topics.pick(seed=seed) is topics.pick(seed)
    assert topics.by_category("mystery") == [
        t for t in topics.TOPICS if t["category"] == "mystery"]
    assert topics.by_category("no such category") == []


def test_cli_shows_clash():
    out = subprocess.run(
        [sys.executable, "-m", "nl_wrapper.topics", "--list",
         "--max-clash", "low"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert "clash grades: low 16, medium 13, high 21" in out
    assert "[kic9-dimming]" not in out
    assert "[lighthouse-disappearance]  (mystery, clash: low," in out
