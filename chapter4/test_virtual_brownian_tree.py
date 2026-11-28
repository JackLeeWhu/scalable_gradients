import unittest
import numpy as np
from virtual_brownian_tree import VirtualBrownianTree, brownian_bridge

class BrownianTests(unittest.TestCase):
    def test_order_and_fresh_object(self):
        times = [0, .125, .3, .5, .731, 1]
        bm = VirtualBrownianTree(shape=(8,), seed=42)
        expected = {t: bm(t) for t in times}
        fresh = VirtualBrownianTree(shape=(8,), seed=42)
        for t in reversed(times):
            np.testing.assert_array_equal(expected[t], fresh(t))
            np.testing.assert_array_equal(expected[t], bm(t))

    def test_increment_algebra_and_endpoints(self):
        bm = VirtualBrownianTree(shape=(32,), seed=7)
        np.testing.assert_array_equal(bm(0), np.zeros(32))
        np.testing.assert_array_equal(bm.dW(.8, .2), -bm.dW(.2, .8))
        np.testing.assert_allclose(bm.dW(.1,.4)+bm.dW(.4,.9), bm.dW(.1,.9), atol=1e-15)
        np.testing.assert_array_equal(bm.dW(.2,.2), np.zeros(32))

    def test_invalid_queries(self):
        bm = VirtualBrownianTree()
        for t in [-.1, 1.1, float('nan')]:
            with self.assertRaises(ValueError): bm(t)
        for kwargs in [dict(tol=0), dict(t1=0), dict(shape=(0,))]:
            with self.assertRaises(ValueError): VirtualBrownianTree(**kwargs)

    def test_bridge_conditional_distribution(self):
        n = 30000
        x = brownian_bridge(0, np.zeros(n), 1, np.full(n, 2.), .25, 81)
        self.assertLess(abs(x.mean() - .5), .015)
        self.assertLess(abs(x.var() - .1875), .01)

    def test_brownian_covariance(self):
        bm = VirtualBrownianTree(shape=(30000,), seed=19)
        w = np.array([bm(t) for t in [.25,.5,.75,1.]])
        expected = np.minimum.outer([.25,.5,.75,1.], [.25,.5,.75,1.])
        np.testing.assert_allclose(np.cov(w, ddof=0), expected, atol=.035, rtol=0)
        self.assertLess(np.abs(w.mean(axis=1)).max(), .025)

if __name__ == '__main__': unittest.main(verbosity=2)
