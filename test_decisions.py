"""Small formula checks plus checks on the case-study outputs."""

import unittest

import numpy as np
from scipy.special import ndtri

from decisions import OUT, escape, moments, moving, pod, prepare
from model import grow, inputs


class Study(unittest.TestCase):
    def test_ties_and_horizon(self):
        for t in (
            np.array([0.1, 0.1, 1.1, 1.5, 2.0, 39.5, 39.6]),
            np.array([39.3, 39.7]),
            np.array([0.5, 1.5, 2.5]),
        ):
            w = np.linspace(0.1, 0.8, len(t))
            ans, s = moving(prepare(t), w, len(t))
            exact = max(
                w[(t >= l) & (t < l + 1)].sum() for l in np.r_[0, t[t <= 39], 39]
            ) / len(t)
            self.assertAlmostEqual(ans, exact)
            self.assertTrue(0 <= s <= 39)

    def test_shared_detection(self):
        p = np.array([[0.4, 0.6, 0.7], [0.3, 0.5, 0.0]])
        np.testing.assert_allclose(escape(p, 1, "independent"), [0.072, 0.35])
        np.testing.assert_allclose(escape(p, 1, "shared"), [0.3, 0.5])
        np.testing.assert_allclose(escape(p, -1, "independent"), [0.6, 0.7])

    def test_probability_anchors(self):
        self.assertAlmostEqual(float(pod(0.00318, 0.020)), 0.81, places=4)
        self.assertAlmostEqual(float(pod(0.00318, 0.020, z=ndtri(np.sqrt(0.9)))), 0.90)

    def test_scaling(self):
        x = inputs(np.random.default_rng(974).normal(size=(30, 6)))
        t = grow(x)[0]
        x[:, 3] *= 1.5
        np.testing.assert_allclose(t, grow(x)[0] * 1.5, rtol=1.0e-10)

    def test_entry(self):
        x = inputs(np.zeros((1, 6)))
        x[0, 0] = 0.013
        t, f, a, c = grow(x, times=[0.0, 1.0])
        self.assertEqual(t[0], 1 / 1460)
        self.assertEqual(f[0], 2)
        self.assertTrue(np.isnan(a[0, 1]))

    def test_nominal_peak(self):
        rows = np.genfromtxt(
            OUT / "pooled.csv", names=True, dtype=None, encoding="utf-8", delimiter=","
        )
        self.assertTrue(np.all(rows["rolling"] >= rows["peak"] - 1.0e-12))
        (row,) = rows[(rows["anchor"] == "nominal") & (rows["period"] == 2.5)]
        self.assertLess(row["peak"], 0.001)
        self.assertGreater(row["rolling"], 0.001)

    def test_adaptive(self):
        data = np.genfromtxt(OUT / "ode.csv", names=True, delimiter=",")
        self.assertEqual(len(data), 512)
        self.assertTrue(max(data["error"]) < 2.0e-5)
        np.testing.assert_array_equal(data["event"], data["heun_event"])

    def test_year_boundaries(self):
        a, b = moments(np.array([0.5, 1.0, 1.1]), np.ones(3), 4)
        np.testing.assert_allclose(a[:2], [0.25, 0.5])
        self.assertAlmostEqual(b[0], 0.25)

    def test_archive(self):
        data = np.genfromtxt(OUT / "archive_comparison.csv", names=True, delimiter=",")
        self.assertEqual(len(data), 336)
        self.assertLess(np.max(data["absolute_error"]), 1.0e-9)

    def test_repair(self):
        data = np.genfromtxt(OUT / "repair_check.csv", names=True, delimiter=",")
        self.assertLess(
            abs(data["conditional"] - data["direct"]), 4 * data["random_se"]
        )
