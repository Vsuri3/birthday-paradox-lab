"""Exact answers, with every room size worked out at once.

There are no loops in this file. Each function builds an array holding every step of the
calculation, then reduces it along one axis. ``tests/test_no_loops.py`` keeps it that way.
"""

from __future__ import annotations

from math import ceil, lgamma, log
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]


class Bounds(NamedTuple):
    low: Floats
    high: Floats


def match_curve(most: int, days: ArrayLike = 365) -> Floats:
    """Chance that somebody shares a birthday, for rooms of 0, 1, ..., ``most`` people.

    Person ``i`` (counting from 0) avoids everyone before them with chance ``1 - i/days``.
    Adding up the logs of those chances gives every room size in one pass. If ``days`` is
    an array, the result has one row for each entry.
    """
    if most < 0:
        raise ValueError("a room cannot hold a negative number of people")
    days = np.asarray(days, dtype=float)
    if np.any(days < 1):
        raise ValueError("a year needs at least one day")
    taken = np.minimum(np.arange(most) / days[..., None], 1.0)
    with np.errstate(divide="ignore"):  # log(0) is right once every day is taken
        no_match = np.cumsum(np.log1p(-taken), axis=-1)
    empty_room = np.zeros(days.shape + (1,))
    return np.abs(np.expm1(np.concatenate([empty_room, no_match], axis=-1)))


def people_needed(chance: float, days: int = 365) -> int:
    """The smallest room where a match has at least this ``chance``."""
    enough = ceil(float(items_for(chance, days))) + 1
    return int(np.argmax(match_curve(enough, days) >= chance))


def mean_first_match(days: int = 365) -> float:
    """Average number of people who have arrived when the first match happens.

    The average of a count is the sum of the chances that it has not happened yet.
    """
    return float(np.sum(1 - match_curve(days, days)))


def expected_pairs(people: ArrayLike, days: ArrayLike = 365) -> Floats:
    """Average number of pairs who share a birthday."""
    people = np.asarray(people, dtype=float)
    return people * (people - 1) / 2 / np.asarray(days, dtype=float)


def uneven_match(people: int, weights: ArrayLike) -> float:
    """Exact chance of a match when some birthdays are more common than others.

    With day chances ``p``, the chance of *no* match is ``n!`` times the coefficient of
    ``x^n`` in the product of ``(1 + p x)``. The coefficient is read off by evaluating that
    product around a circle in the complex plane, which is one matrix with a row for each
    point and a column for each day. See ``docs/MATH.md``.
    """
    p = np.asarray(weights, dtype=float)
    if p.ndim != 1 or np.any(p < 0) or not p.sum() > 0:
        raise ValueError("weights must be a list of non-negative numbers, not all zero")
    if people < 2:
        return 0.0
    if people > np.count_nonzero(p):
        return 1.0
    p = p / p.sum()
    points = p.size + 1
    turns = np.arange(points) / points
    circle = people * np.exp(2j * np.pi * turns)
    products = np.prod(1 + circle[:, None] * p[None, :], axis=1)
    coefficient = np.mean(products * np.exp(-2j * np.pi * turns * people)).real
    return float(1 - coefficient * np.exp(lgamma(people + 1) - people * log(people)))


def items_for(chance: ArrayLike, space: ArrayLike) -> Floats:
    """How many items give at least this ``chance`` of a collision among ``space`` values.

    Comes from the lower bound in :func:`collision_bounds`, so it can only be slightly too
    big. It works for any size of space, including ones far too big to list.
    """
    chance = np.asarray(chance, dtype=float)
    if np.any((chance <= 0) | (chance >= 1)):
        raise ValueError("chance must lie strictly between 0 and 1")
    return 0.5 + np.sqrt(0.25 - 2 * np.asarray(space, dtype=float) * np.log1p(-chance))


def collision_bounds(items: ArrayLike, space: ArrayLike) -> Bounds:
    """Two simple formulas that always trap the exact answer between them."""
    pairs = expected_pairs(items, space)
    return Bounds(-np.expm1(-pairs), np.minimum(pairs, 1.0))
