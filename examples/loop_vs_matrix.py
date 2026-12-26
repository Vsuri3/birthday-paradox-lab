"""Time the matrix version against the same experiment written with ordinary loops.

The loop has one real advantage: it can leave a room as soon as it finds a match, while
the matrix version always looks at everybody.

Run from the project root:  PYTHONPATH=src python examples/loop_vs_matrix.py
"""

from random import Random
from time import perf_counter

from birthday import fill_rooms, first_match, mean_first_match

ROOMS, PEOPLE, DAYS = 200_000, 80, 365


def with_loops():
    rng = Random(2026)
    firsts = []
    for _ in range(ROOMS):
        seen = set()
        for arrived in range(1, PEOPLE + 1):
            day = rng.randrange(DAYS)
            if day in seen:
                break
            seen.add(day)
        else:
            arrived = PEOPLE + 1
        firsts.append(arrived)
    return sum(firsts) / ROOMS


def with_a_matrix():
    return first_match(fill_rooms(ROOMS, PEOPLE, DAYS)).mean()


if __name__ == "__main__":
    print(f"First match in {ROOMS:,} rooms. The exact average is {mean_first_match(DAYS):.3f}.\n")
    for name, run in (("loops", with_loops), ("matrix", with_a_matrix)):
        started = perf_counter()
        average = run()
        print(f"{name:<8}{perf_counter() - started:>6.2f}s   average {average:.3f}")
