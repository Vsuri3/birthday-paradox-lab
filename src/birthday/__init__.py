"""Birthday Paradox Lab: shared birthdays and hash collisions, in NumPy with no loops."""

from .exact import (
    Bounds,
    collision_bounds,
    expected_pairs,
    items_for,
    match_curve,
    mean_first_match,
    people_needed,
    uneven_match,
)
from .hashes import SPACES, growth_rate, mix64, race, short_hash
from .simulate import fill_rooms, first_match, matched_by, pair_matrix, shared_by
from .stats import wilson_interval, z_score

__version__ = "1.0.0"

__all__ = [
    "SPACES",
    "Bounds",
    "collision_bounds",
    "expected_pairs",
    "fill_rooms",
    "first_match",
    "growth_rate",
    "items_for",
    "match_curve",
    "matched_by",
    "mean_first_match",
    "mix64",
    "pair_matrix",
    "people_needed",
    "race",
    "shared_by",
    "short_hash",
    "uneven_match",
    "wilson_interval",
    "z_score",
]
