"""The birthday paradox with hash values instead of birthdays.

The items are people and the possible hash values are days. Everything here works on whole
arrays of items, using a real 64-bit hash cut down to however many bits are wanted.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .simulate import Ints, first_match

Tags = NDArray[np.uint64]

# Real identifiers and how many random bits each one has.
SPACES = {
    "CRC-32 checksum": 32,
    "7-digit git commit": 28,
    "64-bit hash": 64,
    "random UUID (v4)": 122,
    "MD5": 128,
    "SHA-256": 256,
}


def mix64(items: ArrayLike) -> Tags:
    """The SplitMix64 hash of every item: multiply, shift, repeat.

    Unsigned 64-bit arithmetic wraps around, which is exactly what the hash wants.
    """
    x = np.atleast_1d(np.asarray(items, dtype=np.uint64)) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def short_hash(items: ArrayLike, bits: ArrayLike) -> Tags:
    """The first ``bits`` bits of each item's hash."""
    bits = np.asarray(bits)
    if np.any((bits < 1) | (bits > 64)):
        raise ValueError("bits must lie between 1 and 64")
    return mix64(items) >> (64 - bits).astype(np.uint64)


def race(bits: ArrayLike, runs: int = 2_000, seed: int = 2026) -> Ints:
    """Hash new items until two collide, ``runs`` times for each size of hash.

    All the sizes share one block of shape ``(sizes, runs, items)``. The rows are long
    enough that a run finishing without a collision has a chance of about 1 in 65 million.
    """
    bits = np.atleast_1d(np.asarray(bits))
    if runs <= 0:
        raise ValueError("runs must be positive")
    if np.any((bits < 1) | (bits > 20)):
        raise ValueError("race needs between 1 and 20 bits, or the block gets too big")
    items = int(np.ceil(6 * 2 ** (bits.max() / 2))) + 1
    starts = np.random.default_rng(seed).integers(0, 2**62, size=(bits.size, runs, 1))
    return first_match(short_hash(starts + np.arange(items), bits[:, None, None]))


def growth_rate(bits: ArrayLike, firsts: Ints) -> float:
    """Slope of log2(average items) against bits. Theory says it should be close to 1/2."""
    return float(np.polyfit(np.asarray(bits), np.log2(firsts.mean(axis=-1)), 1)[0])
