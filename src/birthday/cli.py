"""Command line interface: ``python -m birthday <command>``."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter
from typing import Optional, Sequence

import numpy as np

from . import __version__
from .charts import write_figures
from .exact import (collision_bounds, expected_pairs, items_for, match_curve, mean_first_match,
                    people_needed)
from .hashes import SPACES, growth_rate, race
from .simulate import fill_rooms, first_match, matched_by, pair_matrix
from .stats import wilson_interval, z_score

SIZES = (5, 10, 20, 23, 30, 40, 50, 70)


def _report(args: argparse.Namespace) -> None:
    sizes = np.unique(args.people or SIZES)
    most = int(sizes[-1])
    if sizes[0] < 1:
        raise ValueError("a room needs at least one person")

    started = perf_counter()
    exact = match_curve(most, args.days)[sizes]
    firsts = first_match(fill_rooms(args.rooms, most, args.days, args.seed))
    hits = matched_by(firsts, most)[sizes]
    low, high = wilson_interval(hits, args.rooms)
    z = z_score(hits, args.rooms, exact)
    took = perf_counter() - started

    print(f"\n{args.days} days in the year. {args.rooms:,} random rooms, seed {args.seed}.\n")
    header = f"{'people':>6}{'pairs':>8}{'exact':>10}{'simulated (95% CI)':>29}{'z':>8}"
    print(header)
    print("-" * len(header))
    for i, people in enumerate(sizes):
        measured = f"{hits[i] / args.rooms:.4f} [{low[i]:.4f}, {high[i]:.4f}]"
        pairs = people * (people - 1) // 2
        print(f"{people:>6}{pairs:>8,}{exact[i]:>10.4f}{measured:>29}{z[i]:>+8.2f}")
    print(f"\nA match becomes more likely than not at {people_needed(0.5, args.days)} people.")
    print(f"On average it takes {mean_first_match(args.days):.2f} people to get the first one.")
    print(f"Finished in {took:.1f}s. z is the gap between the two in standard errors.")


def _room(args: argparse.Namespace) -> None:
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 2**32)
    birthdays = fill_rooms(1, args.people, seed=seed)[0]
    print(f"\n{args.people} people walk in (seed {seed}).\n")
    for i, day in enumerate(birthdays):
        print(f"{_date(day):>8}", end="\n" if i % 8 == 7 else "")
    pairs = np.argwhere(pair_matrix(birthdays))
    print(f"\n\nMatching pairs: {len(pairs)}. "
          f"The average for this many people is {float(expected_pairs(args.people)):.2f}.")
    for a, b in pairs:
        print(f"  people {a + 1} and {b + 1} were both born on {_date(birthdays[a])}")


def _date(day: int) -> str:
    when = date(2026, 1, 1) + timedelta(days=int(day))
    return f"{when:%b} {when.day}"


def _hash(args: argparse.Namespace) -> None:
    if args.bits is not None:
        if args.bits < 1 or args.items < 0:
            raise ValueError("bits must be at least 1 and items cannot be negative")
        low, high = collision_bounds(args.items, 2.0 ** args.bits)
        print(f"\n{args.items:,} items with a {args.bits}-bit hash.")
        print(f"Chance that two collide: between {low:.6g} and {high:.6g}")
        return

    print("\nRandom items needed before two of them collide\n")
    header = f"{'identifier':<20}{'bits':>5}{'1 in a million':>17}{'1%':>12}{'50%':>12}"
    print(header)
    print("-" * len(header))
    for name, bits in SPACES.items():
        rare, small, half = items_for([1e-6, 0.01, 0.5], 2.0 ** bits)
        print(f"{name:<20}{bits:>5}{rare:>17.3g}{small:>12.3g}{half:>12.3g}")

    bits = np.arange(8, 17, 2)
    firsts = race(bits, args.runs, args.seed)
    print(f"\nHashing until something collides, {args.runs:,} times for each size\n")
    print(f"{'bits':>4}{'hash values':>13}{'theory':>10}{'measured':>10}")
    print("-" * 37)
    for size, mean in zip(bits, firsts.mean(axis=1)):
        values = 2 ** int(size)
        print(f"{size:>4}{values:>13,}{mean_first_match(values):>10.1f}{mean:>10.1f}")
    print(f"\nItems needed grow like the number of hash values to the power "
          f"{growth_rate(bits, firsts):.3f}. Theory: 0.5.")


def _figures(args: argparse.Namespace) -> None:
    for path in write_figures(args.out, args.seed):
        print(f"wrote {path}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="birthday", description="Shared birthdays and hash collisions, exact and simulated.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    report = commands.add_parser("report", help="compare theory and simulation")
    report.add_argument("--people", type=int, nargs="+", help="room sizes to show")
    report.add_argument("--days", type=int, default=365)
    report.add_argument("--rooms", type=int, default=200_000)
    report.add_argument("--seed", type=int, default=2026)
    report.set_defaults(run=_report)

    room = commands.add_parser("room", help="fill one room and list who matches")
    room.add_argument("--people", type=int, default=23)
    room.add_argument("--seed", type=int, help="leave out for a different room every time")
    room.set_defaults(run=_room)

    hashes = commands.add_parser("hash", help="the same problem with hash values")
    hashes.add_argument("--bits", type=int, help="check one size of hash")
    hashes.add_argument("--items", type=int, default=100_000, help="used with --bits")
    hashes.add_argument("--runs", type=int, default=2_000)
    hashes.add_argument("--seed", type=int, default=2026)
    hashes.set_defaults(run=_hash)

    figures = commands.add_parser("figures", help="regenerate the SVG charts")
    figures.add_argument("--out", type=Path, default=Path("docs/figures"))
    figures.add_argument("--seed", type=int, default=2026)
    figures.set_defaults(run=_figures)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        print()
    return 0
