import unittest
from xml.etree import ElementTree

import numpy as np

from birthday import (expected_pairs, fill_rooms, first_match, match_curve, matched_by,
                      mean_first_match, pair_matrix, shared_by, uneven_match, wilson_interval,
                      z_score)
from birthday.charts import bits_chart, curve_chart, pairs_chart, scaling_chart


def slow_first_match(room):
    """The obvious version with a loop, to check the matrix version against."""
    seen = set()
    for arrived, day in enumerate(room, start=1):
        if day in seen:
            return arrived
        seen.add(day)
    return len(room) + 1


class Simulation(unittest.TestCase):
    def test_simulation_agrees_with_theory(self):
        """Within 4 standard errors. The seed is fixed, so it is never flaky."""
        sizes = np.array([5, 10, 23, 40, 60])
        for days in (88, 365, 687):
            with self.subTest(days=days):
                firsts = first_match(fill_rooms(60_000, 60, days))
                z = z_score(matched_by(firsts, 60)[sizes], 60_000, match_curve(60, days)[sizes])
                self.assertLess(np.abs(z).max(), 4)

    def test_uneven_birthdays_agree_with_theory(self):
        weights = 1 + 0.5 * np.sin(2 * np.pi * np.arange(365) / 365)
        hits = shared_by(fill_rooms(60_000, 23, weights=weights)).sum()
        self.assertLess(abs(z_score(hits, 60_000, uneven_match(23, weights))), 4)

    def test_average_first_match(self):
        firsts = first_match(fill_rooms(60_000, 120))
        error = firsts.std() / np.sqrt(firsts.size)
        self.assertLess(abs(firsts.mean() - mean_first_match()) / error, 4)

    def test_three_people_sharing_needs_88(self):
        """A known result: 88 people give a 51.1% chance that three share a birthday."""
        hits = shared_by(fill_rooms(60_000, 88), same=3).sum()
        self.assertLess(abs(z_score(hits, 60_000, 0.5111)), 4)

    def test_average_number_of_pairs(self):
        pairs = pair_matrix(fill_rooms(20_000, 23)).sum(axis=(1, 2))
        error = pairs.std() / np.sqrt(pairs.size)
        self.assertLess(abs(pairs.mean() - float(expected_pairs(23))) / error, 4)

    def test_seeds_matter(self):
        np.testing.assert_array_equal(fill_rooms(50, 23, seed=1), fill_rooms(50, 23, seed=1))
        self.assertFalse(np.array_equal(fill_rooms(50, 23, seed=1), fill_rooms(50, 23, seed=2)))


class MatrixTricks(unittest.TestCase):
    def test_first_match_by_hand(self):
        rooms = np.array([[4, 7, 4, 7], [1, 2, 3, 4], [5, 5, 5, 5], [1, 9, 8, 1]])
        np.testing.assert_array_equal(first_match(rooms), [3, 5, 2, 4])

    def test_first_match_agrees_with_a_loop(self):
        rooms = fill_rooms(2_000, 50)
        np.testing.assert_array_equal(first_match(rooms), [slow_first_match(r) for r in rooms])

    def test_three_ways_to_spot_a_match_agree(self):
        rooms = fill_rooms(2_000, 23)
        by_order = first_match(rooms) <= 23
        np.testing.assert_array_equal(by_order, shared_by(rooms))
        np.testing.assert_array_equal(by_order, pair_matrix(rooms).any(axis=(1, 2)))

    def test_matched_by(self):
        np.testing.assert_array_equal(matched_by(np.array([2, 4, 4, 6]), 5), [0, 0, 1, 1, 3, 3])

    def test_tiny_rooms(self):
        self.assertEqual(first_match(np.array([[3]]))[0], 2)
        self.assertFalse(shared_by(np.array([[3, 3]]), same=3)[0])

    def test_bad_input(self):
        for call in (lambda: fill_rooms(0, 5), lambda: fill_rooms(5, 0),
                     lambda: shared_by(np.array([[1, 1]]), same=1)):
            with self.assertRaises(ValueError):
                call()


class Statistics(unittest.TestCase):
    def test_wilson_interval_reference_value(self):
        low, high = wilson_interval(8, 10)
        self.assertAlmostEqual(float(low), 0.4902, places=4)
        self.assertAlmostEqual(float(high), 0.9433, places=4)

    def test_wilson_interval_has_width_at_the_extremes(self):
        low, high = wilson_interval([0, 50], 50)
        self.assertGreater(high[0], 0)
        self.assertLess(low[1], 1)

    def test_z_score_when_the_answer_is_certain(self):
        np.testing.assert_array_equal(z_score([10, 9], 10, [1, 1]), [0, -np.inf])


class Charts(unittest.TestCase):
    def test_charts_are_well_formed(self):
        for svg in (curve_chart(500), pairs_chart(), scaling_chart(50), bits_chart()):
            self.assertTrue(ElementTree.fromstring(svg).tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
