"""Array backend: numpy on the CPU, or CuPy on an NVIDIA GPU.

All simulation code takes its array module from here as `xp`, so the same code
runs on either device. Only the random-number methods CuPy also provides are used.
"""

from __future__ import annotations

import numpy as np


class Backend:
    def __init__(self, gpu: bool = False, seed: int | None = None):
        if gpu:
            try:
                import cupy
            except ImportError as e:
                raise SystemExit(
                    "GPU mode needs CuPy: pip install -r requirements-gpu.txt"
                ) from e
            self.xp = cupy
        else:
            self.xp = np
        self.gpu = gpu
        self._rng = self.xp.random.default_rng(seed)

    # ------------------------------------------------------------- randomness

    def random(self, shape) -> np.ndarray:
        """Uniform floats in [0, 1)."""
        return self._rng.random(shape, dtype=self.xp.float32)

    def random64(self, shape) -> np.ndarray:
        return self._rng.random(shape)

    def normal(self, shape) -> np.ndarray:
        return self._rng.standard_normal(shape, dtype=self.xp.float32)

    def integers(self, low: int, high: int, shape) -> np.ndarray:
        """Uniform integers in [low, high)."""
        return self._rng.integers(low, high, shape, dtype=self.xp.int64)

    def shuffled(self, a: np.ndarray) -> np.ndarray:
        return a[self.xp.argsort(self.random64(len(a)))]

    # ---------------------------------------------------------------- helpers

    def to_numpy(self, a) -> np.ndarray:
        return a.get() if self.gpu else a

    def sync(self) -> None:
        """Wait for queued GPU work to finish (for timing)."""
        if self.gpu:
            self.xp.cuda.Device().synchronize()
