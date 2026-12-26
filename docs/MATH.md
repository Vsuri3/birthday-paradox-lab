# The mathematics

This page derives every number the code produces, starting from the assumptions.

**Contents:** [Assumptions](#1-assumptions) · [Exact solution](#2-the-exact-solution) · [Pairs](#3-the-same-answer-from-counting-pairs) · [Square root](#4-why-it-is-a-square-root) · [Uneven birthdays](#5-when-birthdays-are-uneven) · [Hashes](#6-from-birthdays-to-hashes) · [Matrices](#7-doing-it-without-loops) · [Simulation](#8-how-far-to-trust-the-simulation) · [Limits](#9-what-this-does-not-model)

## 1. Assumptions

"23 people is enough" is not a fact about people. It follows from these assumptions.

| # | Assumption | What happens without it |
|---|---|---|
| A1 | There are $d$ possible birthdays, and $d = 365$. | More days need more people, but only as $\sqrt d$. |
| A2 | Every day is equally likely. | A match can only become more likely ([section 5](#5-when-birthdays-are-uneven)). |
| A3 | Birthdays are independent. | Twins, or a party for people born in May, change everything. |
| A4 | Any shared day counts. | Matching *your* birthday is a different and much harder target. |

A4 is where intuition goes wrong. For somebody to match you in particular, with chance at least 1/2, you need

$$1 - \left(\tfrac{364}{365}\right)^{m} \ge \tfrac12 \quad\Longrightarrow\quad m = 253 \text{ other people.}$$

## 2. The exact solution

Let $Q(n)$ be the chance that $n$ people all have different birthdays. Let them arrive one at a time. When person $i$ arrives (counting from 0), $i$ days are taken, so they miss all of them with chance $1 - i/d$:

$$Q(n) = \prod_{i=0}^{n-1}\left(1 - \frac{i}{d}\right), \qquad P(n) = 1 - Q(n).$$

For $d = 365$ this gives $P(22) = 0.4757$ and $P(23) = 0.5073$, so 23 is the smallest room where a match is more likely than not. At 57 people the chance passes 99%. At 366 it is exactly 1, because there are not enough days to go around.

`match_curve()` in [`exact.py`](../src/birthday/exact.py) works with logarithms, which turn the product into a running total:

$$\ln Q(n) = \sum_{i=0}^{n-1} \ln\left(1 - \frac{i}{d}\right).$$

One cumulative sum gives every room size at once. It also keeps full precision when $P(n)$ is tiny, because `log1p` and `expm1` avoid subtracting two numbers that are nearly equal.

**The average.** Let $T$ be the number of people who have arrived when the first match happens. A count that is never negative has mean $\sum_{n \ge 0} P(T > n)$, and $T > n$ means exactly that $n$ people have no match:

$$E[T] = \sum_{n=0}^{d} Q(n) = 24.617 \quad \text{for } d = 365.$$

![Chance of a match, exact and simulated](figures/curve.svg)

## 3. The same answer from counting pairs

Among $n$ people there are $\binom n2 = n(n-1)/2$ pairs, and each pair matches with chance $1/d$. By linearity of expectation, which does not need the pairs to be independent, the average number of matching pairs is

$$\lambda = \frac{n(n-1)}{2d}.$$

For 23 people that is $253/365 = 0.693$. If the pairs *were* independent, and $d$ is large, the number of matches would be close to a Poisson variable with mean $\lambda$, so

$$P(n) \approx 1 - e^{-\lambda} = 1 - e^{-0.693} = 0.5000.$$

The true value is 0.5073. The small gap is there because pairs are not quite independent: if A matches B and B matches C, then A has to match C.

![23 people make 253 pairs](figures/pairs.svg)

## 4. Why it is a square root

Because $1 - x \le e^{-x}$, every factor of $Q(n)$ is at most $e^{-i/d}$. Multiplying them together,

$$Q(n) \le e^{-n(n-1)/2d}.$$

So a chance of at least $p$ is guaranteed as soon as $n(n-1) \ge 2d \ln\frac1{1-p}$, which solves to

$$n = \frac12 + \sqrt{\frac14 + 2d \ln\frac{1}{1-p}} \approx \sqrt{2d\ln\tfrac{1}{1-p}}.$$

For $p = 1/2$ this is about $1.18\sqrt d$, and it gives 23.0 for $d = 365$. The average is close to $\sqrt{\pi d/2} + \frac23 \approx 1.25\sqrt d$. In both cases, four times as many days need only twice as many people.

The simulation measures this directly. On a log-log plot the points should lie on a line with slope 1/2. The fit in `birthday hash` gives 0.494. The extra $\frac23$ matters a little for small $d$, which is why it lands just under.

![Items needed grow with the square root](figures/scaling.svg)

## 5. When birthdays are uneven

Let day $i$ have probability $p_i$.

**Uneven days only help.** Two people match with chance $\sum p_i^2$. By the Cauchy–Schwarz inequality,

$$1 = \Big(\sum_{i=1}^d p_i \cdot 1\Big)^2 \le d\sum_{i=1}^d p_i^2,$$

so $\sum p_i^2 \ge 1/d$, with equality only when all days are equal. The same is true for any number of people, so the usual answer is a worst case for matches and 23 is always enough on a 365-day calendar.

**An exact answer.** The chance of no match adds up every way of giving $n$ people different days. That is $n!$ times an elementary symmetric polynomial, which is a coefficient of a product:

$$Q(n) = n!\, e_n(p_1, \dots, p_d), \qquad \prod_{i=1}^{d}(1 + p_i x) = \sum_{n=0}^{d} e_n x^n.$$

Expanding the product would need a loop. Instead, evaluate it at $M = d + 1$ points around a circle of radius $r$, $x_j = r e^{2\pi i j/M}$, and average:

$$e_n = \frac{1}{M r^n} \sum_{j=0}^{M-1} e^{-2\pi i jn/M} \prod_{i=1}^{d}(1 + p_i x_j).$$

Every other power of $x$ cancels over the full circle, and since the degree is $d < M$ nothing else can sneak in. In NumPy this is one $M \times d$ matrix, a product along the rows and a mean. The code uses $r = n$, which makes the $n$-th term about as large as the terms around it, so very little precision is lost. With equal days it agrees with section 2 to 12 decimal places.

| 23 people | Exact chance of a match |
|---|---|
| 365 equal days | 0.5073 |
| With February 29 at a quarter weight | 0.5069 |
| With a 10% seasonal swing | 0.5090 |

The leap year lowers the chance because it adds a day. The swing in the last row is a smooth made-up wave and not real birth data. [`real_birthdays.py`](../examples/real_birthdays.py) runs both and is easy to change.

## 6. From birthdays to hashes

A $b$-bit hash has $d = 2^b$ values. If it spreads items evenly, collisions follow the same formula, but $d$ can be $2^{256}$ and listing every step is impossible. Two bounds replace it.

- **Lower bound.** From section 4, $P(n) \ge 1 - e^{-\lambda}$.
- **Upper bound.** The chance that *any* pair matches is at most the sum over all pairs, so $P(n) \le \lambda$.

Together,

$$1 - e^{-\lambda} \;\le\; P(n) \;\le\; \min(\lambda, 1), \qquad \lambda = \frac{n(n-1)}{2^{b+1}}.$$

When $\lambda$ is small the two sides differ by less than $\lambda^2/2$, so for any safe system they are the same number. `collision_bounds()` returns both, and the tests check that the exact answer sits between them.

**Half the bits.** A 50% collision needs about $1.18 \cdot 2^{b/2}$ items. That is why a $b$-bit hash is said to have $b/2$ bits of collision resistance, and why SHA-256 is used where 128 bits of security are wanted.

![Chance of a collision by number of items and size of hash](figures/bits.svg)

**Testing it on a real hash.** `race()` does not draw random hash values. It takes consecutive whole numbers, hashes them with SplitMix64, and keeps the first $b$ bits. The inputs are as regular as they can be, so if the results match the theory, the hash is doing its job.

## 7. Doing it without loops

Each trick swaps a loop for one extra axis on an array.

| Question | Loop version | Matrix version |
|---|---|---|
| Chance for every room size | multiply one person at a time | cumulative sum of logs along a row |
| When is the first match? | keep a set of days seen so far | stable sort, then compare neighbours |
| Do three people share a day? | count each day | sort, then compare with the entry two places along |
| Which pairs match? | two nested loops | compare a column with a row, keep the upper triangle |
| Uneven birthdays | build a polynomial term by term | points on a circle × days |
| Several sizes of hash | repeat for each size | one block of shape sizes × runs × items |

**Why the sort finds the first match.** A stable sort keeps equal birthdays in order of arrival. If people 3, 9 and 14 share a day they end up as neighbours in that order. The second person in each neighbouring pair (9, then 14) is somebody who made a match when they arrived. The smallest of these over the whole row is the first match in the room. One matrix therefore answers the question for *every* room size, since a room had a match by $n$ people exactly when its first match came at or before $n$.

**The cost.** Sorting looks at everybody, even in rooms where the third person already matched. The matrix version does more work than a loop and wins because each step is so much cheaper.

## 8. How far to trust the simulation

If $N$ rooms each have a match with chance $p$, the measured rate has standard error

$$\text{SE} = \sqrt{\frac{p(1-p)}{N}}.$$

With $N = 200{,}000$ and $p \approx 1/2$ that is 0.11 percentage points, which is enough to tell 23 people (50.7%) from 22 (47.6%) without any doubt.

**Choice of interval.** The usual $\hat p \pm 1.96\,\text{SE}$ has zero width when every room has a match, which really happens for big rooms. The code uses the Wilson score interval, which does not have that problem.

**The rows are related.** Every line of the report comes from the same rooms, so the $z$ values are not independent. If one is a bit low, its neighbours probably are too. That saves a lot of work, but it is one experiment and not eight.

**What a simulation can prove.** Nothing, on its own. Agreement shows that the program matches the algebra, not that real birthdays are even or that a real hash is random. That is why the solver and the simulator share no code, and why the hash gets its own test.

## 9. What this does not model

- **Attackers.** These are chances for accidental collisions. Finding one on purpose can be far easier if the hash has a weakness, as MD5 and SHA-1 do.
- **Real birth data.** The seasonal example is made up. Real data also has weekday and holiday effects.
- **Near misses.** Birthdays within a day of each other are much more common. Only exact matches count here.
- **True randomness.** NumPy's PCG64 generator is pseudo-random. That is ample for this, but not for cryptography.

## Further reading

- R. von Mises, "Über Aufteilungs- und Besetzungswahrscheinlichkeiten", 1939. An early study of the problem.
- P. Diaconis and F. Mosteller, "Methods for Studying Coincidences", *Journal of the American Statistical Association* 84(408), 1989. Triples, near misses and more.
- G. L. Steele, D. Lea and C. H. Flood, "Fast Splittable Pseudorandom Number Generators", *OOPSLA*, 2014. Where SplitMix64 comes from.
