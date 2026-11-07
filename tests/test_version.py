"""The version, in the three places it is written (CHANGELOG.md, "How
versions work"): pyproject.toml, nl_wrapper.__version__ and the changelog's
newest entry. The `release`-marked checks (deselected by default; run them
with `pytest -m release` when tagging) hold the tag to HEAD."""
import re
import subprocess
from pathlib import Path

import pytest

import nl_wrapper

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def _pyproject_version():
    m = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
    return m and m.group(1)


def _changelog_versions():
    return re.findall(r"^## (\d+\.\d+\.\d+)\b", (ROOT / "CHANGELOG.md").read_text(), re.M)


def test_the_version_is_the_same_everywhere_and_semantic():
    v = nl_wrapper.__version__
    assert SEMVER.match(v), v
    assert _pyproject_version() == v
    assert _changelog_versions()[0] == v, "add the CHANGELOG.md entry for this version"


def test_the_changelog_is_newest_first_with_no_repeats():
    vs = [tuple(map(int, v.split("."))) for v in _changelog_versions()]
    assert vs == sorted(vs, reverse=True) and len(set(vs)) == len(vs)


def _git(*args):
    return subprocess.run(("git", "-C", str(ROOT), *args), capture_output=True, text=True)


@pytest.mark.release
def test_the_tag_for_this_version_points_at_head():
    """At release: `vX.Y.Z` names this commit. Skipped when the tag does not
    exist yet (the normal state between releases)."""
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    tag = f"v{nl_wrapper.__version__}"
    found = _git("rev-list", "-n", "1", tag)
    if found.returncode != 0:
        pytest.skip(f"{tag} does not exist yet")
    head = _git("rev-parse", "HEAD").stdout.strip()
    assert found.stdout.strip() == head, (
        f"{tag} points at {found.stdout.strip()[:9]}, HEAD is {head[:9]}: about to "
        "release, move the tag to HEAD; carrying on after one, bump the version")


@pytest.mark.release
def test_the_package_files_are_committed():
    if _git("rev-parse", "--git-dir").returncode != 0:
        pytest.skip("not a git checkout")
    dirty = [ln for ln in _git("status", "--porcelain").stdout.splitlines()
             if ln[3:].startswith(("nl_wrapper/", "pyproject.toml", "CHANGELOG.md"))]
    assert not dirty, f"uncommitted package files: {dirty}"
