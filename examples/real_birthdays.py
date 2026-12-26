"""Drop the assumption that every birthday is equally likely.

Two changes to the textbook year: February 29 comes around once every four years, and
some seasons have more births than others. The seasonal swing here is a made-up smooth
wave, not real data, so change SWING or swap in real daily counts if you have them.

Run from the project root:  PYTHONPATH=src python examples/real_birthdays.py
"""

import numpy as np

from birthday import fill_rooms, match_curve, shared_by, uneven_match, wilson_interval

SWING = 0.10  # the busiest day has 10% more births than average
PEOPLE, ROOMS = 23, 200_000


def show(name, weights):
    exact = uneven_match(PEOPLE, weights)
    hits = shared_by(fill_rooms(ROOMS, PEOPLE, weights=weights)).sum()
    low, high = wilson_interval(hits, ROOMS)
    print(f"{name:<20}{exact:>8.4f}{hits / ROOMS:>11.4f}   [{low:.4f}, {high:.4f}]")


if __name__ == "__main__":
    even = np.ones(365)
    leap = np.append(np.full(365, 4), 1)
    seasons = 1 + SWING * np.sin(2 * np.pi * np.arange(365) / 365)

    print(f"Chance of a shared birthday with {PEOPLE} people\n")
    print(f"{'year':<20}{'exact':>8}{'simulated':>11}   95% interval")
    show("365 equal days", even)
    show("with leap years", leap)
    show("with busy seasons", seasons)
    print(f"\nThe textbook answer is {match_curve(PEOPLE)[-1]:.4f}, so equal days is fine.")
