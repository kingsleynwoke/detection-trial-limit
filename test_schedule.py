"""Exhaustive comparison on small non-periodic scheduling problems."""

import itertools
import unittest
import numpy as np
from schedule import construct
from field_check import compare


def risk(t, w):
    return max(w[(t >= start) & (t < start + 1)].sum() for start in t) / len(t)


class Schedule(unittest.TestCase):
    def test_exhaustive(self):
        # 64 distinct examples, each with 7 optional visits and 128 subsets.
        grid = np.arange(8) * 0.5
        choices = [
            (0,) + s for n in range(8) for s in itertools.combinations(range(1, 8), n)
        ]
        checks = 0
        for seed in range(64):
            rng = np.random.default_rng(seed)
            t = np.sort(np.r_[rng.uniform(0.1, 4, 16), 0.5, 1.5, 2.5])
            p = np.minimum(
                0.98,
                rng.uniform(0.05, 0.4, (len(t), 1))
                + grid * rng.uniform(0.02, 0.35, (len(t), 1)),
            )
            p[grid >= t[:, None]] = 0.0
            peaks = np.array([risk(t, np.prod(1 - p[:, s], axis=1)) for s in choices])
            cap = 0.5 * (peaks.min() + peaks.max())
            good = [s for k, s in enumerate(choices) if peaks[k] <= cap]
            slots, steps, w = construct(t, p, len(t), cap, grid)
            for s in good:
                self.assertGreaterEqual(len(s), len(slots))
                self.assertTrue(all(i <= j for i, j in zip(s, slots)))
            if risk(t, w) <= cap:
                self.assertEqual(len(slots), min(map(len, good)))
                checks += 1
        self.assertGreater(checks, 0)

    def test_tied_visit(self):
        # A visit at the event itself cannot remove it.
        t = np.array([1.0, 1.0, 2.0])
        grid = np.arange(6) / 2
        p = np.where(grid < t[:, None], np.array([0.1, 0.7, 0.8, 0.9, 0.95, 0.98]), 0.0)
        slots, steps, _ = construct(t, p, len(t), 0.4, grid)
        self.assertEqual(slots, [0, 1])
        self.assertEqual(steps[0][2], 1.0)

    def test_thresholds(self):
        r = compare()
        self.assertEqual([x["lost"] for x in r[:3]], [0, 2, 7])
        self.assertEqual(r[0]["under"], 17)
        self.assertEqual([x["min_lost"] for x in r[:3]], [0, 1, 6])
        self.assertEqual([x["max_lost"] for x in r[:3]], [0, 2, 7])
        self.assertEqual(r[2]["true_eligible"], 14)


if __name__ == "__main__":
    unittest.main()
