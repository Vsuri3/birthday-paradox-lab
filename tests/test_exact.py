import unittest
from fractions import Fraction
from math import prod

import numpy as np

from birthday import (collision_bounds, expected_pairs, items_for, match_curve,
                      mean_first_match, people_needed, uneven_match)


def by_hand(people, days):
    """The textbook product in exact fractions, one person at a time."""
    return 1 - prod((Fraction(days - i, days) for i in range(people)), start=Fraction(1))


class MatchCurve(unittest.TestCase):
    def test_agrees_with_exact_fractions(self):
        for days in (1, 7, 88, 365):
            with self.subTest(days=days):
                truth = [float(by_hand(n, days)) for n in range(101)]
                np.testing.assert_allclose(match_curve(100, days), truth, atol=1e-13)

    def test_famous_values(self):
        curve = match_curve(70)
        self.assertAlmostEqual(curve[22], 0.475695, places=6)
        self.assertAlmostEqual(curve[23], 0.507297, places=6)
        self.assertAlmostEqual(curve[70], 0.999160, places=6)
        self.assertEqual(people_needed(0.5), 23)
        self.assertEqual(people_needed(0.99), 57)

    def test_small_rooms_and_full_years(self):
        curve = match_curve(12, 10)
        self.assertEqual(curve[0], 0)
        self.assertEqual(curve[1], 0)
        self.assertLess(curve[10], 1)
        self.assertEqual(curve[11], 1)

    def test_many_years_at_once(self):
        together = match_curve(40, [88, 365, 687])
        apart = np.stack([match_curve(40, 88), match_curve(40, 365), match_curve(40, 687)])
        self.assertEqual(together.shape, (3, 41))
        np.testing.assert_array_equal(together, apart)

    def test_people_needed_is_the_smallest_room(self):
        for days in (2, 10, 365, 10_000):
            for chance in (0.01, 0.5, 0.9, 0.999):
                with self.subTest(days=days, chance=chance):
                    n = people_needed(chance, days)
                    curve = match_curve(n, days)
                    self.assertGreaterEqual(curve[n], chance)
                    self.assertLess(curve[n - 1], chance)

    def test_mean_first_match(self):
        self.assertAlmostEqual(mean_first_match(365), 24.616586, places=6)
        self.assertAlmostEqual(mean_first_match(1), 2)

    def test_bad_input(self):
        for call in (lambda: match_curve(-1), lambda: match_curve(5, 0),
                     lambda: items_for(0, 365), lambda: items_for(1, 365),
                     lambda: uneven_match(5, [0, 0]), lambda: uneven_match(5, [1, -1])):
            with self.assertRaises(ValueError):
                call()


class UnevenBirthdays(unittest.TestCase):
    def test_equal_weights_give_the_usual_answer(self):
        curve = match_curve(100)
        for people in (2, 23, 60, 100):
            with self.subTest(people=people):
                self.assertAlmostEqual(uneven_match(people, np.ones(365)), curve[people], places=12)

    def test_two_people_match_with_the_sum_of_squares(self):
        weights = np.array([5, 3, 2]) / 10
        self.assertAlmostEqual(uneven_match(2, weights), float(np.sum(weights ** 2)))

    def test_more_people_than_days(self):
        self.assertEqual(uneven_match(4, [1, 2, 3]), 1)
        self.assertEqual(uneven_match(3, [1, 2, 0]), 1)

    def test_uneven_days_only_make_matches_more_likely(self):
        season = 1 + 0.5 * np.sin(2 * np.pi * np.arange(365) / 365)
        self.assertGreater(uneven_match(23, season), match_curve(23)[23])


class Collisions(unittest.TestCase):
    def test_bounds_trap_the_exact_answer(self):
        items = np.arange(201)
        for space in (365, 5_000, 1_000_000):
            with self.subTest(space=space):
                low, high = collision_bounds(items, space)
                exact = match_curve(200, space)
                self.assertTrue(np.all(low <= exact + 1e-12))
                self.assertTrue(np.all(exact <= high + 1e-12))

    def test_items_for_is_the_inverse_of_the_lower_bound(self):
        chances = np.array([0.001, 0.5, 0.99])
        low = collision_bounds(items_for(chances, 2.0 ** 128), 2.0 ** 128).low
        np.testing.assert_allclose(low, chances)

    def test_expected_pairs(self):
        self.assertAlmostEqual(float(expected_pairs(23)), 253 / 365)


if __name__ == "__main__":
    unittest.main()
