"""Small independent checks on the model-law audit and the source trace."""

import unittest
import numpy as np
from audit import covers, score, Q, profile, prepare
from growth_check import prediction, rates


class AuditTests(unittest.TestCase):
    def test_expanded_cells_against_direct_sums(self):
        T = np.array([0.0, 0.2, 0.4, 0.7, 1.0, 1.1, 1.5, 2.1, 39.0, 39.9, 39.999])
        W = np.linspace(0.03, 0.85, len(T))
        n = 1000
        starts, ends, mu, e = covers(T, W, 8, n)
        for u, v, m, z in zip(starts, ends, mu, e):
            y = np.r_[W * ((T >= u) & (T < v)), np.zeros(n - len(T))]
            self.assertAlmostEqual(m, y.mean(), places=14)
            self.assertAlmostEqual(z, np.log(1 - 0.1 * (y - Q)).sum(), places=11)
            for s in np.linspace(u, min(u + 0.125, 39), 7):
                self.assertLessEqual(W[(T >= s) & (T < s + 1)].sum() / n, m + 1e-14)

    def test_likelihood_product(self):
        a = np.array([0.2, 0.3, 0.9, 1.0])
        for b in (-0.1, 0.18):
            y = np.r_[a, np.zeros(500)]
            self.assertAlmostEqual(
                np.exp(score(a, b, len(y))), np.prod(1 + b * (y - Q)), places=12
            )

    def test_nonnegative_mixture(self):
        p = np.random.default_rng(42).uniform(size=(1000, 25))
        dep = 1 - p.max(axis=1)
        ind = (1 - p).prod(axis=1)
        self.assertTrue(np.all(dep >= ind))
        self.assertTrue(np.all(0.97 * ind + 0.03 * dep <= dep))

    def test_trace_units(self):
        self.assertAlmostEqual(rates(37.5) * 1e5, 1)
        self.assertAlmostEqual(rates(521.5) * 1e10, 1)
        self.assertAlmostEqual(float(prediction(10)) * 1e8, 9.07492890487358, places=10)

    def test_product_expectation_at_null(self):
        for b in [-0.1, 0.18]:
            vals = 1 + b * (np.array([0.0, 1.0]) - Q)
            self.assertGreater(vals.min(), 0)
            self.assertAlmostEqual((1 - Q) * vals[0] + Q * vals[1], 1.0)


if __name__ == "__main__":
    unittest.main()
