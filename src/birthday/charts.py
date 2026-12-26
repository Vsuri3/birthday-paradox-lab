"""SVG charts, drawn from scratch.

Every number here comes straight from the solver or the simulator, so running
``python -m birthday figures`` regenerates the README images. The maths is still done on
whole arrays; the loops in this file only place shapes on the page.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np

from .exact import expected_pairs, match_curve, mean_first_match
from .hashes import growth_rate, race
from .simulate import fill_rooms, first_match, matched_by

SURFACE, INK, MUTED = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
        "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

SUPER = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

Point = Tuple[float, float]


class Canvas:
    """A minimal SVG builder: just the marks these charts need."""

    def __init__(self, width: int, height: int, title: str, subtitle: str) -> None:
        self.width, self.height, self.title = width, height, title
        self.parts: List[str] = []
        self.text(32, 40, title, size=19, weight=600)
        self.text(32, 63, subtitle, size=13, fill=MUTED)

    def text(self, x: float, y: float, body: str, size: int = 12, fill: str = INK,
             anchor: str = "start", weight: int = 400) -> None:
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(body)}</text>'
        )

    def line(self, a: Point, b: Point, stroke: str = GRID, width: float = 1,
             dash: str = "") -> None:
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{dashed}/>'
        )

    def path(self, points: Sequence[Point], stroke: str) -> None:
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def area(self, points: Sequence[Point], fill: str) -> None:
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(f'<polygon points="{d}" fill="{fill}" fill-opacity="0.12"/>')

    def rect(self, x: float, y: float, w: float, h: float, fill: str, radius: int = 0) -> None:
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" rx="{radius}"/>'
        )

    def dot(self, x: float, y: float, fill: str) -> None:
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{fill}" '
            f'stroke="{SURFACE}" stroke-width="2"/>'
        )

    def render(self) -> str:
        body = "\n  ".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'role="img" aria-label="{escape(self.title)}" '
            'font-family="system-ui, -apple-system, Segoe UI, sans-serif">\n'
            f'  <rect width="{self.width}" height="{self.height}" fill="{SURFACE}"/>\n'
            f"  {body}\n</svg>\n"
        )


def curve_chart(rooms: int = 200_000, seed: int = 2026) -> str:
    """The famous curve, with simulated rooms landing on top of it."""
    most = 70
    exact = match_curve(most)
    rates = matched_by(first_match(fill_rooms(rooms, most, seed=seed)), most) / rooms

    c = Canvas(860, 440, "23 people is enough for a coin flip",
               "Chance that somebody shares a birthday. "
               f"Line: exact. Dots: {rooms:,} random rooms.")
    left, right, top, bottom = 72, 800, 92, 376

    def x(n: float) -> float:
        return left + (right - left) * n / most

    def y(p: float) -> float:
        return bottom - (bottom - top) * p

    for tick in (0, 0.25, 0.5, 0.75, 1):
        c.line((left, y(tick)), (right, y(tick)), AXIS if tick == 0 else GRID)
        c.text(left - 10, y(tick) + 4, f"{tick:.0%}", fill=MUTED, anchor="end")
    for n in range(0, most + 1, 10):
        c.text(x(n), bottom + 22, str(n), fill=MUTED, anchor="middle")
    c.text((left + right) / 2, bottom + 46, "People in the room", fill=MUTED, anchor="middle")

    c.path([(x(n), y(p)) for n, p in enumerate(exact)], BLUE)
    for n in range(5, most + 1, 5):
        c.dot(x(n), y(rates[n]), ORANGE)
    c.line((x(23), bottom), (x(23), y(exact[23])), MUTED, 1.5, "6 4")
    c.dot(x(23), y(rates[23]), ORANGE)
    c.text(x(23) + 16, y(exact[23]) + 22, f"23 people: {exact[23]:.1%}", size=14, weight=600)
    c.text(x(23) + 16, y(exact[23]) + 40, f"simulated: {rates[23]:.1%}", fill=MUTED)
    return c.render()


def pairs_chart(people: int = 23) -> str:
    """Why 23 is enough: every square is one pair of people who could match."""
    pairs = people * (people - 1) // 2
    c = Canvas(860, 520, f"{people} people make {pairs} pairs",
               "Every square is two people who might share a birthday. "
               "The orange row is just you.")
    left, top, step = 72, 96, 17
    for i in range(people):
        c.text(left - 10, top + i * step + 12, str(i + 1), size=11, fill=MUTED, anchor="end")
        for j in range(i):
            c.rect(left + j * step, top + i * step, step - 2, step - 2,
                   ORANGE if i == people - 1 else BLUE, 2)
    notes = ((f"{people - 1} chances to match you", "the number most people think of"),
             (f"{pairs} chances to match anyone", "the number that matters"),
             (f"{float(expected_pairs(people)):.2f} matching pairs on average",
              f"{pairs} pairs, each matching 1 time in 365"))
    for i, (big, small) in enumerate(notes):
        c.text(490, 150 + i * 62, big, size=17, weight=600)
        c.text(490, 172 + i * 62, small, size=13, fill=MUTED)
    return c.render()


def scaling_chart(runs: int = 2_000, seed: int = 2026) -> str:
    """Items needed for a collision grow with the square root of the hash space."""
    bits = np.arange(6, 17, 2)
    firsts = race(bits, runs, seed)
    means = firsts.mean(axis=1)
    c = Canvas(860, 460, "Four times the hash values, only twice the items",
               f"Average items hashed before two collide, {runs:,} runs per dot. "
               f"Measured growth: values to the power {growth_rate(bits, firsts):.2f}.")
    left, right, top, bottom = 84, 690, 92, 396
    low, high = 5.0, 17.0

    def x(b: float) -> float:
        return left + (right - left) * (b - low) / (high - low)

    def y(items: float) -> float:
        return bottom - (bottom - top) * np.log2(items) / high

    for power in range(0, 17, 4):
        c.line((left, y(2 ** power)), (right, y(2 ** power)), AXIS if power == 0 else GRID)
        c.text(left - 10, y(2 ** power) + 4, f"{2 ** power:,}", fill=MUTED, anchor="end")
    for b in bits:
        c.text(x(b), bottom + 22, f"{2 ** int(b):,}", fill=MUTED, anchor="middle")
    c.text((left + right) / 2, bottom + 46, "Possible hash values (log scale)", fill=MUTED,
           anchor="middle")

    c.line((x(low), y(2 ** low)), (x(high), y(2 ** high)), MUTED, 1.5, "6 4")
    c.path([(x(b), y(mean_first_match(2 ** int(b)))) for b in range(5, 18)], BLUE)
    for b, mean in zip(bits, means):
        c.dot(x(b), y(mean), ORANGE)
        c.text(x(b), y(mean) + 24, f"{mean:,.0f}", size=13, weight=600, anchor="middle")
    c.text(right + 12, y(2 ** high) + 5, "One item per value", size=14, weight=600)
    c.text(right + 12, y(2 ** high) + 22, "what you might guess", fill=MUTED)
    c.text(right + 12, y(mean_first_match(2 ** 17)) + 1, "Birthday theory", size=14, weight=600)
    c.text(right + 12, y(mean_first_match(2 ** 17)) + 18, "about 1.25 times the root", fill=MUTED)
    return c.render()


def _chance(p: float) -> str:
    """A readable label for chances from tiny to certain."""
    if p > 0.9999:
        return "certain"
    if p >= 0.0095:
        return f"{p:.0%}"
    digit, power = f"{p:.0e}".split("e")
    return f"{digit}×10{str(int(power)).translate(SUPER)}"


def bits_chart() -> str:
    """Chance of a collision for different amounts of data and sizes of hash."""
    bits = np.arange(16, 129, 16)
    powers = np.arange(2, 21, 2)
    chance = -np.expm1(-expected_pairs(10.0 ** powers[:, None], 2.0 ** bits[None, :]))

    c = Canvas(860, 520, "Doubling the bits squares the room you have",
               "Chance that at least two items collide, by number of items and size of hash.")
    left, top, width, height = 130, 104, 86, 34
    for i, power in enumerate(powers):
        gy = top + i * height
        c.text(left - 14, gy + height / 2 + 4, f"10{str(power).translate(SUPER)}",
               fill=MUTED, anchor="end")
        for j in range(bits.size):
            p = chance[i, j]
            step = min(len(RAMP) - 1, int(p * len(RAMP)))
            c.rect(left + j * width, gy, width - 2, height - 2, RAMP[step], 3)
            c.text(left + (j + 0.5) * width - 1, gy + height / 2 + 4, _chance(p),
                   fill="#ffffff" if step >= 7 else "#0b0b0b", anchor="middle")
    bottom = top + powers.size * height
    for j, b in enumerate(bits):
        c.text(left + (j + 0.5) * width - 1, bottom + 18, str(b), fill=MUTED, anchor="middle")
    c.text(left + bits.size * width / 2, bottom + 44, "Bits in the hash", fill=MUTED,
           anchor="middle")
    c.text(32, top - 12, "Items", fill=MUTED)
    return c.render()


def write_figures(folder: Path, seed: int = 2026) -> List[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    figures = {
        "curve.svg": curve_chart(seed=seed),
        "pairs.svg": pairs_chart(),
        "scaling.svg": scaling_chart(seed=seed),
        "bits.svg": bits_chart(),
    }
    written = []
    for name, svg in figures.items():
        path = folder / name
        path.write_text(svg, encoding="utf-8")
        written.append(path)
    return written
