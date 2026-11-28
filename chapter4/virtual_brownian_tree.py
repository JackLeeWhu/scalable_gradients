"""Educational NumPy reproduction of Li et al. (2020), Section 4 / Algorithm 1.

No node cache. Keys depend on tree position, not the order of queries.
Not a drop-in TorchSDE Brownian object; no Levy-area simulation.
"""
from __future__ import annotations
import math
import numpy as np

_MASK = (1 << 64) - 1


def _mix64(x: int) -> int:
    """SplitMix64-style integer mixing (fixed-width, independent of Python hash)."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return (x ^ (x >> 31)) & _MASK


def split_seed(seed: int) -> tuple[int, int]:
    return _mix64(seed ^ 0x243F6A8885A308D3), _mix64(seed ^ 0x13198A2E03707344)


def brownian_bridge(a, wa, b, wb, t, seed):
    """Conditional Brownian marginal on (a,b); independent vector coordinates."""
    if not (a < t < b):
        raise ValueError('Bridge time must lie strictly inside its interval')
    wa, wb = np.asarray(wa, dtype=float), np.asarray(wb, dtype=float)
    mean = ((b - t) * wa + (t - a) * wb) / (b - a)
    variance = (b - t) * (t - a) / (b - a)
    z = np.random.Generator(np.random.Philox(int(seed))).standard_normal(mean.shape)
    return mean + math.sqrt(variance) * z


class VirtualBrownianTree:
    """W(t) for one fixed interval, root seed and fixed batch shape.

    tol is a TIME tolerance. Non-dyadic queries return the first midpoint
    within tol, not the exact W(t). Increments are differences of these values.
    Memory is O(prod(shape)) independent of the number of queries or steps.
    Reproducibility assumes the same NumPy implementation and configuration.
    """
    def __init__(self, t0=0.0, t1=1.0, shape=(), seed=5600, tol=1e-9):
        self.t0, self.t1, self.tol = float(t0), float(t1), float(tol)
        if not all(map(math.isfinite, (self.t0, self.t1, self.tol))):
            raise ValueError('Times and tolerance must be finite')
        if self.t1 <= self.t0 or self.tol <= 0:
            raise ValueError('Require t1 > t0 and tol > 0')
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if any(not isinstance(n, int) or n <= 0 for n in self.shape):
            raise ValueError('Shape dimensions must be positive integers')
        self.seed = int(seed) & _MASK
        self._tree_seed, end_seed = split_seed(self.seed)
        self._w0 = np.zeros(self.shape, dtype=float)
        self._w1 = math.sqrt(self.t1 - self.t0) * np.random.Generator(
            np.random.Philox(end_seed)).standard_normal(self.shape)

    def value(self, t):
        t = float(t)
        if not math.isfinite(t) or not self.t0 <= t <= self.t1:
            raise ValueError('Query must be finite and inside [t0,t1]')
        if t == self.t0:
            return self._w0.copy()
        if t == self.t1:
            return self._w1.copy()
        a, b, wa, wb, key = self.t0, self.t1, self._w0, self._w1, self._tree_seed
        while True:
            mid = a + (b - a) / 2
            if not a < mid < b:
                raise ValueError('Tolerance is below floating-point time resolution')
            wm = brownian_bridge(a, wa, b, wb, mid, key)
            if abs(t - mid) <= self.tol:
                return np.asarray(wm)
            left, right = split_seed(key)
            if t < mid:
                b, wb, key = mid, wm, left
            else:
                a, wa, key = mid, wm, right

    __call__ = value

    def increment(self, a, b):
        """W(b)-W(a), including reversed or zero-length intervals."""
        return self.value(b) - self.value(a)

    dW = increment
