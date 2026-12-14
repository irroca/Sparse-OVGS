import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distractors import assess, distractor


class Distractors(unittest.TestCase):
    def test_exact_queries(self):
        for a, b in (("rubber duck with hat", "rubber duck with buoy"), ("red apple", "green apple"),
                     ("red toy chair", "green toy chair"), ("dark cup", "frog cup"),
                     ("large clamp", "extra large clamp")):
            self.assertEqual(distractor(a), b)
            self.assertEqual(distractor(b), a)
        self.assertIsNone(distractor("red cup"))
        self.assertIsNone(distractor("apple"))

    def test_exclusive_and_area(self):
        field = np.array([[.9, .8, .6, .5, .1, .1]])
        base = np.array([[0, .8, .5, 0, 0, 0]])
        target = np.array([[1, 1, 1, 0, 0, 0]], bool)
        neighbor = np.array([[0, 0, 1, 1, 1, 0]], bool)
        r = assess(field, base, target, neighbor)
        self.assertEqual((r["area"], r["base_area"]), (4, 2))
        self.assertEqual((r["target_pixels"], r["neighbor_pixels"]), (2, 2))
        self.assertEqual((r["target_recall"], r["neighbor_coverage"]), (1, .5))
        self.assertEqual((r["equal_target_recall"], r["equal_neighbor_coverage"]), (1, 0))

    def test_tie_expected_fraction(self):
        field = np.array([[.9, .4, .4, .4, .1]])
        base = np.array([[.8, .4, 0, 0, 0]])
        target = np.array([[1, 1, 0, 0, 0]], bool)
        neighbor = np.array([[0, 0, 1, 1, 0]], bool)
        r = assess(field, base, target, neighbor)
        self.assertEqual(r["area_tie"], 1)
        self.assertAlmostEqual(r["equal_target_recall"], 2/3)
        self.assertAlmostEqual(r["equal_neighbor_coverage"], 1/3)
        self.assertEqual(r, assess(*(a[:, ::-1] for a in (field, base, target, neighbor))))

    def test_empty_and_floor(self):
        zero = np.zeros((1, 4))
        a = np.array([[.15, .149, .11, .13]])
        target = np.array([[1, 1, 0, 0]], bool)
        neighbor = ~target
        r = assess(a, zero, target, neighbor)
        self.assertEqual((r["area"], r["base_area"]), (1, 0))
        self.assertEqual((r["equal_target_recall"], r["equal_neighbor_coverage"]), (0, 0))
        r = assess(zero, a, target, neighbor)
        self.assertEqual((r["target_recall"], r["neighbor_coverage"]), (0, 0))
        self.assertEqual((r["equal_target_recall"], r["equal_neighbor_coverage"]), (.25, .25))
        r = assess(a, a, target, target)
        self.assertIsNone(r["equal_target_recall"])
        self.assertIsNone(r["neighbor_coverage"])

    def test_full_and_invalid(self):
        a = np.ones((2, 2))
        mask = np.eye(2, dtype=bool)
        r = assess(a, a, mask, ~mask)
        self.assertEqual((r["area_tie"], r["equal_target_recall"], r["equal_neighbor_coverage"]), (0, 1, 1))
        with self.assertRaises(ValueError):
            assess(a, a, mask, mask[1:])
        with self.assertRaises(ValueError):
            assess(a * np.nan, a, mask, ~mask)


if __name__ == "__main__":
    unittest.main()
