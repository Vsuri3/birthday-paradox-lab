<p align="center"><img src="docs/figures/banner.svg" alt="Birthday Paradox Lab. People land on a calendar one at a time until two of them share a day." width="100%"></p>

[![tests](https://github.com/Vsuri3/birthday-paradox-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Vsuri3/birthday-paradox-lab/actions/workflows/ci.yml)

People walk into a room one at a time. **How many do you need before two of them probably share a birthday?**

Only **23**. There are 365 days to choose from, so most people guess something closer to 180. The same surprise decides how long a hash has to be: with a 32-bit hash there are 4.3 billion possible values, but about **77,000** items are enough for a coin-flip chance that two of them collide.

This project solves the problem exactly, then checks the answers by simulation, first with birthdays and then with a real hash function. All of the maths is done on **NumPy matrices with no for loops**, and a test fails if one sneaks in.

![Chance of a shared birthday by number of people, exact and simulated](docs/figures/curve.svg)

## Try it

You need Python 3.9 or newer.

```bash
git clone https://github.com/Vsuri3/birthday-paradox-lab.git
cd birthday-paradox-lab
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m birthday report
```

```text
people   pairs     exact           simulated (95% CI)       z
-------------------------------------------------------------
     5      10    0.0271      0.0268 [0.0261, 0.0275]   -0.94
    10      45    0.1169      0.1163 [0.1149, 0.1177]   -0.89
    20     190    0.4114      0.4111 [0.4089, 0.4132]   -0.34
    23     253    0.5073      0.5070 [0.5048, 0.5092]   -0.29
    30     435    0.7063      0.7048 [0.7028, 0.7068]   -1.53
    40     780    0.8912      0.8907 [0.8893, 0.8920]   -0.79
    50   1,225    0.9704      0.9704 [0.9697, 0.9711]   +0.11
    70   2,415    0.9992      0.9992 [0.9991, 0.9993]   +1.16
```

The interval comes from 200,000 simulated rooms, and `z` is the gap between theory and simulation in standard errors.

After `source .venv/bin/activate`, plain `birthday` works too:

| Command | What it does |
|---|---|
| `birthday report --days 687 --people 32` | Compare theory and simulation on any planet (that one is Mars) |
| `birthday room --people 23` | Fill one room and list who matches |
| `birthday hash` | How many items real hashes can take, and a race to a collision |
| `birthday hash --bits 32 --items 50000` | Chance of a collision for your own numbers |
| `birthday figures` | Rebuild every chart in this README |

There is also a **playable version**: open [`docs/index.html`](docs/index.html) in a browser after cloning, or [play it on my website](https://vanshsuri.tech/birthday-paradox.html).

## The reasoning in one minute

1. The question is not whether someone matches *you*. It is whether *any two people* match, so count pairs. 23 people make 23 × 22 / 2 = **253 pairs**.
2. Go the other way and find the chance that nobody matches. The second person has to avoid 1 day, the third has to avoid 2, and so on: 364/365 × 363/365 × ... × 343/365 = **0.493**.
3. So somebody matches with chance 1 − 0.493 = **50.7%**.

"23 out of 365 is only 6%" fails because that is the chance of matching one particular person. Everybody in the room is also being compared with everybody else.

![23 people make 253 pairs](docs/figures/pairs.svg)

## From birthdays to hashes

A hash turns any item into one of a fixed number of values. Items are people, hash values are days, and a collision is a shared birthday.

Pairs grow with the *square* of the number of items, so the items you need grow with the *square root* of the number of values. Making a hash four times bigger only lets you store twice as much:

![Items needed for a collision grow with the square root of the number of hash values](docs/figures/scaling.svg)

| Random identifier | Bits | Items for a 1 in a million chance | Items for a 50% chance |
|---|---|---|---|
| 7-digit git commit | 28 | 24 | 19,300 |
| CRC-32 checksum | 32 | 93 | 77,200 |
| 64-bit hash | 64 | 6.1 million | 5.1 billion |
| Random UUID (v4) | 122 | 3.3 × 10¹⁵ | 2.7 × 10¹⁸ |
| SHA-256 | 256 | 4.8 × 10³⁵ | 4.0 × 10³⁸ |

## Assumptions, and what breaks without them

| Assumption | If it fails |
|---|---|
| Every birthday is equally likely | Uneven birthdays only make a match **more** likely. A 10% seasonal swing moves 50.7% to 50.9% |
| The year has 365 days | With leap years the chance at 23 people is 50.69% instead of 50.73% |
| People are independent | Twins at the party make a match certain |
| The hash spreads items evenly | A lopsided hash collides sooner, for the same reason as uneven birthdays |
| Nobody is *trying* to cause a collision | An attacker can use weaknesses in the hash. MD5 is broken this way, whatever its 128 bits suggest |

[**docs/MATH.md**](docs/MATH.md) has the full derivations: the exact formula, why it is a square root, uneven birthdays, the hash bounds, and how each matrix trick works.

## How it works

```text
src/birthday/
├── exact.py      every room size at once, uneven birthdays, and bounds for huge hashes
├── simulate.py   rooms as a matrix: find first matches, triples and pairs
├── hashes.py     a real 64-bit hash on whole arrays, and the race to a collision
├── stats.py      Wilson intervals and z-scores
├── charts.py     draws the SVG charts from scratch
└── cli.py        command line interface
```

**Two independent routes to each answer.** The solver multiplies chances and never makes a random number. The simulator fills rooms and looks for matches, and never sees the formula. A mistake in either one shows up as a disagreement, and the tests fail.

**No loops.** 200,000 rooms are one matrix with a row for each room. Sorting every row puts equal birthdays next to each other, so one comparison finds every match in every room:

```python
order = np.argsort(birthdays, axis=-1, kind="stable")
ranked = np.take_along_axis(birthdays, order, axis=-1)
same = ranked[..., 1:] == ranked[..., :-1]
arrival = np.where(same, order[..., 1:] + 1, people + 1)
return arrival.min(axis=-1, initial=people + 1)
```

[`tests/test_no_loops.py`](tests/test_no_loops.py) reads the source of the four maths files and fails if it finds a `for`, a `while`, a comprehension or a NumPy function that is secretly a loop. The command line and charts do use loops, but only to print rows and place shapes.

**Faster, but not for free.** On my laptop the matrix version runs 200,000 rooms in about 0.35 seconds, against 2.2 seconds for loops. A loop can stop as soon as it finds a match and the matrix can't, so the gain is about 6 times and not 100. [`examples/loop_vs_matrix.py`](examples/loop_vs_matrix.py) times both.

**Easy to extend.** [`examples/real_birthdays.py`](examples/real_birthdays.py) swaps in leap years and busy seasons, and still gets an exact answer to check the simulation against.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

They compare the solver with exact fractions and known answers, the simulator with the solver, the matrix tricks with a plain loop, and the hash with its published values.

In VS Code, <kbd>Cmd/Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd> runs the report, and *Tasks: Run Task* lists the rest.

## License

[MIT](LICENSE)
