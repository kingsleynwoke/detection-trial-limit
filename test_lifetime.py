"""Check paired uncertainty and the fixed initial-flaw denominator."""

import unittest
import numpy as np
from lifetime import paired_se


class LifetimeTests(unittest.TestCase):
    def test_non_events(self):
        w = np.array([0.21, 0.53, 0.34])
        all_paths = np.r_[w, np.zeros(7)]
        self.assertAlmostEqual(paired_se(w, 10), all_paths.std(ddof=1) / np.sqrt(10))

    def test_pairing(self):
        a, b = np.array([0.3, 0.12, 0.13]), np.array([0.2, 0.4, 0.3])
        cov = np.cov(np.vstack([np.r_[a, 0, 0], np.r_[b, 0, 0]]))
        self.assertAlmostEqual(
            paired_se(a - b, 5) ** 2, (cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]) / 5
        )
        self.assertEqual(paired_se(a - a, 5), 0)


if __name__ == "__main__":
    unittest.main()
