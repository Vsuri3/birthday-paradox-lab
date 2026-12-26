import unittest

import numpy as np

from birthday import growth_rate, mean_first_match, mix64, race, short_hash


class Hashing(unittest.TestCase):
    def test_published_values(self):
        """The first outputs of SplitMix64 started from 0."""
        step = 0x9E3779B97F4A7C15
        states = np.array([0, step, 2 * step % 2 ** 64], dtype=np.uint64)
        expected = [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
        self.assertEqual([int(h) for h in mix64(states)], expected)

    def test_short_hash_keeps_the_first_bits(self):
        items = np.arange(1_000)
        np.testing.assert_array_equal(short_hash(items, 64), mix64(items))
        self.assertLess(int(short_hash(items, 10).max()), 1_024)
        np.testing.assert_array_equal(short_hash(items, 10), short_hash(items, 12) >> np.uint64(2))

    def test_values_are_spread_evenly(self):
        """Chi-squared over 256 buckets: mean 255, standard deviation about 22.6."""
        counts = np.bincount(short_hash(np.arange(256_000), 8).astype(np.int64), minlength=256)
        chi_squared = np.sum((counts - 1_000) ** 2 / 1_000)
        self.assertLess(abs(chi_squared - 255) / np.sqrt(510), 4)

    def test_bad_sizes(self):
        for call in (lambda: short_hash([1], 0), lambda: short_hash([1], 65),
                     lambda: race([30]), lambda: race([8], runs=0)):
            with self.assertRaises(ValueError):
                call()


class Race(unittest.TestCase):
    def test_a_real_hash_behaves_like_birthdays(self):
        bits = np.array([6, 8, 10, 12])
        firsts = race(bits, 3_000)
        self.assertEqual(firsts.shape, (4, 3_000))
        theory = np.array([mean_first_match(64), mean_first_match(256),
                           mean_first_match(1_024), mean_first_match(4_096)])
        error = firsts.std(axis=1) / np.sqrt(3_000)
        self.assertLess(np.abs((firsts.mean(axis=1) - theory) / error).max(), 4)

    def test_growth_is_a_square_root(self):
        bits = np.arange(8, 15, 2)
        self.assertAlmostEqual(growth_rate(bits, race(bits)), 0.5, delta=0.02)


if __name__ == "__main__":
    unittest.main()
