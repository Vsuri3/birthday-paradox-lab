"""The small amount of statistics needed to judge a simulation, on whole arrays."""

from __future__ import annotations

from statistics import NormalDist
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Interval(NamedTuple):
    low: NDArray[np.float64]
    high: NDArray[np.float64]


def wilson_interval(hits: ArrayLike, trials: int, confidence: float = 0.95) -> Interval:
    """Wilson score interval for each entry of ``hits``.

    The textbook interval shrinks to nothing when every trial agrees, and that happens
    here: a room of 80 people almost always has a match.
    """
    if trials <= 0:
        raise ValueError("an interval needs at least one trial")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between 0 and 1")
    hits = np.asarray(hits, dtype=float)
    if np.any((hits < 0) | (hits > trials)):
        raise ValueError("hits must lie between 0 and trials")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = hits / trials
    scale = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / scale
    margin = z / scale * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return Interval(np.where(hits == 0, 0.0, centre - margin),
                    np.where(hits == trials, 1.0, centre + margin))


def z_score(hits: ArrayLike, trials: int, expected: ArrayLike) -> NDArray[np.float64]:
    """Standard errors between each observed rate and the ``expected`` one."""
    expected = np.asarray(expected, dtype=float)
    gap = np.asarray(hits, dtype=float) / trials - expected
    error = np.sqrt(expected * (1 - expected) / trials)
    impossible = np.where(gap == 0, 0.0, np.copysign(np.inf, gap))
    return np.where(error > 0, gap / np.where(error > 0, error, 1.0), impossible)
