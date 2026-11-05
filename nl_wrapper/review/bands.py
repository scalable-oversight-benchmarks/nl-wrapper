"""The review's band arithmetic: a link's or a report's band, the factor a
band stands for, and the weight a factor needs."""
import hashlib
import math
import random

from .. import calibration as C
from .. import qc as qc_checks
from .catalogue import BAND_NAMES


def band_index(name):
    """The FACTOR_BINS index of a scale word, or None."""
    name = (name or "").strip().lower()
    for i, n in enumerate(BAND_NAMES):
        if n == name:
            return i
    return None


def link_band(edge):
    """The band index of a skeleton edge's stronger half (qc's definition)."""
    return qc_checks.link_strength_band(edge)


def report_band(lr):
    """(direction, band index) of a report's LR+."""
    return C.factor_bin_index(lr)


def band_factor(index, rng):
    """A factor NEAR the band's median (its measured representative), with
    noise drawn uniformly in log space within ±1/2 of the distance from the
    median to the nearer band edge (user, 2026-10-23), so it never leaves the
    band. The open top band draws within ×0.8–×1.25 of its median."""
    lo, hi, _name, _words, rep = C.FACTOR_BINS[index]
    if math.isinf(hi):
        f = rep * math.exp(rng.uniform(math.log(0.8), math.log(1.25)))
        return max(f, lo * 1.0001)
    dist = min(math.log(rep) - math.log(lo), math.log(hi) - math.log(rep))
    f = rep * math.exp(rng.uniform(-0.5, 0.5) * dist)
    return min(max(f, lo * 1.0001), hi * 0.9999)


def item_rng(seed, key):
    """A per-item RNG seeded by the run's seed and the item (reproducible)."""
    h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def weight_for_factor(factor, q, sign):
    """The weight (bits) whose STRONGER half is `factor` for a cause of
    implicit prior `q`: up = 2^((1−q)w), 1/down = 2^(qw)."""
    m = max(q, 1.0 - q) or 1.0
    return math.copysign(math.log2(factor) / m, sign)


def current_band(st, q):
    d = st.d
    if q[0] == "w":
        return link_band(d.emap[(q[1], q[2])]) or 0
    return report_band((d.graph.get("evidence") or {})[q[1]]["lr_plus"])[1]
