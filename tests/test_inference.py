"""Regression checks against stored reference draws and algebraic edge cases."""
import json
from pathlib import Path
import unittest
import numpy as np
from inference import intervals

ROOT = Path(__file__).resolve().parents[1]


class InferenceTests(unittest.TestCase):
    def test_reference_draws(self):
        fixtures = json.loads((ROOT/"tests"/"reference_draws.json").read_text(encoding="utf-8"))
        for case in fixtures:
            actual = intervals([case["y"]], [case["f"]], [case["u"]])
            for method, expected in case["expected"].items():
                with self.subTest(dataset=case["dataset"], method=method):
                    np.testing.assert_allclose(actual[method][0], expected, rtol=1e-12, atol=1e-12)

    def test_constant_predictions(self):
        y = np.array([[0., 1., 0., 1.]])
        result = intervals(y, np.full_like(y, .4), np.full((1, 8), .4))
        self.assertEqual(result["ppi_pp"][0, 3], 0.)
        for arr in result.values():
            self.assertTrue(np.isfinite(arr).all())
            self.assertAlmostEqual(arr[0, 0], .5)

    def test_shared_prediction_offset_cancels(self):
        y = np.array([[0., 1., 0., 1.]])
        f = np.array([[.2, .7, .3, .8]])
        u = np.array([[.1, .4, .6, .9, .2, .8]])
        before, after = intervals(y, f, u), intervals(y, f+2, u+2)
        for name in before:
            np.testing.assert_allclose(before[name], after[name], rtol=1e-12, atol=1e-12)

    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):
            intervals([[1.]], [[1.]], [[1., 2.]])
        with self.assertRaises(ValueError):
            intervals([[0., float("nan")]], [[0., 1.]], [[0., 1.]])

    def test_weight_clipping(self):
        f = np.array([[0., 1., 2., 3.]])
        u = np.tile(f, (1, 2))
        low = intervals(-f, f, u)
        self.assertEqual(low["ppi_pp"][0, 3], 0.)
        self.assertAlmostEqual(low["ppi_pp"][0, 0], -1.5)
        high = intervals(10*f, f, u)
        self.assertEqual(high["ppi_pp"][0, 3], 1.)
        np.testing.assert_allclose(high["ppi_pp"], high["ppi_fixed"])


if __name__ == "__main__":
    unittest.main()
