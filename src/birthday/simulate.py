"""Fill rooms with random people and look for shared birthdays.

A whole experiment is one matrix: each row is a room, each column is a person, and each
number is a birthday. There are no loops, because sorting or comparing the matrix answers
the question for every room together.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

Ints = NDArray[np.int64]


def fill_rooms(rooms: int, people: int, days: int = 365, seed: int = 2026,
               weights: Optional[ArrayLike] = None) -> NDArray:
    """A ``rooms`` by ``people`` matrix of random birthdays.

    ``weights`` makes some days more common. It needs one number for each day, and
    ``days`` is then ignored. Birthdays are stored in 16 bits when they fit, because NumPy
    sorts those several times faster.
    """
    if rooms <= 0 or people <= 0:
        raise ValueError("rooms and people must be positive")
    if days < 1:
        raise ValueError("a year needs at least one day")
    rng = np.random.default_rng(seed)
    if weights is None:
        kind = np.uint16 if days <= 2**16 else np.int64
        return rng.integers(0, days, size=(rooms, people), dtype=kind)
    edges = np.cumsum(np.asarray(weights, dtype=float))
    picks = np.searchsorted(edges, rng.random((rooms, people)) * edges[-1], side="right")
    return picks.astype(np.uint16) if edges.size <= 2**16 else picks


def first_match(birthdays: NDArray) -> Ints:
    """How many people had arrived when each room got its first match.

    People arrive from left to right. A stable sort puts equal birthdays side by side and
    keeps them in order of arrival, so the second of any equal neighbours is the person who
    made that match. The earliest of those is the answer. Rooms with no match get one more
    than the number of people they hold.
    """
    people = birthdays.shape[-1]
    order = np.argsort(birthdays, axis=-1, kind="stable")
    ranked = np.take_along_axis(birthdays, order, axis=-1)
    same = ranked[..., 1:] == ranked[..., :-1]
    arrival = np.where(same, order[..., 1:] + 1, people + 1)
    return arrival.min(axis=-1, initial=people + 1)


def matched_by(firsts: Ints, most: int) -> Ints:
    """Number of rooms that already had a match at 0, 1, ..., ``most`` people."""
    return np.cumsum(np.bincount(firsts.ravel(), minlength=most + 1))[: most + 1]


def shared_by(birthdays: NDArray, same: int = 2) -> NDArray[np.bool_]:
    """Whether each room has at least ``same`` people with one birthday."""
    people = birthdays.shape[-1]
    if same < 2:
        raise ValueError("a match needs at least two people")
    if same > people:
        return np.zeros(birthdays.shape[:-1], dtype=bool)
    ranked = np.sort(birthdays, axis=-1)
    return (ranked[..., same - 1:] == ranked[..., : people - same + 1]).any(axis=-1)


def pair_matrix(birthdays: NDArray) -> NDArray[np.bool_]:
    """Compare everybody with everybody: entry ``(i, j)`` is true if they match.

    Only the part above the diagonal is kept, so each pair is counted once and nobody is
    compared with themselves.
    """
    return np.triu(birthdays[..., :, None] == birthdays[..., None, :], k=1)
