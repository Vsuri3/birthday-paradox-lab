"""The rule for this project: the maths is done on whole arrays, never in a loop."""

import ast
import unittest
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "src" / "birthday"
MATHS = ("exact.py", "simulate.py", "hashes.py", "stats.py")
LOOPS = (ast.For, ast.AsyncFor, ast.While, ast.comprehension)
# NumPy helpers and builtins that look vectorized but call Python once per item.
DISGUISED = {"map", "vectorize", "apply_along_axis", "apply_over_axes", "fromiter",
             "frompyfunc", "fromfunction", "nditer", "ndenumerate", "ndindex", "reduce"}


def loops_in(code):
    found = []
    for node in ast.walk(ast.parse(code)):
        name = getattr(node, "attr", getattr(node, "id", None))
        if isinstance(node, LOOPS) or name in DISGUISED:
            found.append(node)
    return found


class NoLoops(unittest.TestCase):
    def test_maths_files_have_no_loops(self):
        for name in MATHS:
            with self.subTest(file=name):
                self.assertEqual(loops_in((SOURCE / name).read_text(encoding="utf-8")), [])

    def test_the_check_can_spot_a_loop(self):
        for code in ("for x in y: pass", "while x: pass", "[x for x in y]", "sum(x for x in y)",
                     "list(map(f, y))", "np.vectorize(f)(y)"):
            with self.subTest(code=code):
                self.assertTrue(loops_in(code))


if __name__ == "__main__":
    unittest.main()
