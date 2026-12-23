import unittest
import numpy as np
from spectral_slices.core import (
    profile,
    references,
    halves,
    render,
    inspect_signal,
    excursion,
    RATE,
    edges,
)
from spectral_slices.contrast import tilt, ratio
from spectral_slices.guard import guard


class Tests(unittest.TestCase):
    def setUp(self):
        t = np.arange(RATE + 47) / RATE
        self.x = (
            0.2 * np.sin(2 * np.pi * 160 * t) + 0.05 * np.sin(2 * np.pi * 2100 * t)
        )[:, None]

    def test_rank_identity(self):
        for n in [1, 2, 3, 10, 11, 12]:
            a = (np.arange(n) % 3)[:, None]
            np.testing.assert_allclose(halves(a).mean(0), a.mean(0))

    def test_resolution(self):
        z, valid, _ = profile(self.x[:, 0])
        self.assertEqual(z.shape, (401, 85))
        self.assertEqual(len(edges), 86)
        for s in [0.5, 1, 2]:
            q, n, fb = references(z, valid, s)
            self.assertTrue(fb.all())
            self.assertEqual(n.sum(), valid.sum())
            self.assertEqual(q.shape, (2, int(400 * s), 85))
            np.testing.assert_allclose(
                q.mean(0)[0], z[valid].astype(float).mean(0), atol=0.0001
            )

    def test_probe(self):
        z = np.arange(2400)[:, None] * np.ones((1, 85))
        q, n, fb = references(z, np.ones(2400, bool), 0.5)
        self.assertFalse(fb.any())
        self.assertEqual(n[124], 12)
        self.assertAlmostEqual(q[:, 124, 49].mean(), z[124::200, 49].mean())

    def test_gate(self):
        with self.assertRaises(ValueError):
            inspect_signal(self.x * 0)
        v = np.array([-3.0, 0, 1, 2, 3])
        np.testing.assert_allclose(
            excursion(v, 0, 2, 0.1, "edge")[0], [2.8, 0, 0, 0, -0.8]
        )

    def test_zero_control(self):
        x = np.tile(self.x, (1, 2))
        np.testing.assert_array_equal(x, render(x, np.zeros((201, 86))))
        np.testing.assert_array_equal(x, guard(x, x)[0])
        y = render(x, np.ones((201, 86)))
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(y[:, 0], y[:, 1])

    def test_target(self):
        for r in [0.3, 0.7, 1.3]:
            y = tilt(self.x, r)
            self.assertEqual(self.x.shape, y.shape)
            self.assertAlmostEqual(ratio(y) / ratio(self.x), r, places=6)

    def test_short_last_slice(self):
        m = inspect_signal(self.x)
        self.assertEqual(m["control_db"].shape, (201, 85))
        self.assertTrue(np.isfinite(m["control_db"]).all())
        self.assertLessEqual(abs(m["control_db"]).max(), 4.5001)


if __name__ == "__main__":
    unittest.main()
