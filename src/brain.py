"""The neural network each entity uses to decide what to do."""

from __future__ import annotations

import numpy as np

from config import EntityConfig


class Brain:
    """A feed-forward network with tanh activations.

    Outputs are rounded, so every decision is -1, 0 or 1.
    """

    def __init__(self, layers: list[np.ndarray]):
        self.layers = layers

    @classmethod
    def random(cls, sizes: tuple[int, ...], cfg: EntityConfig, rng: np.random.Generator) -> Brain:
        """A sparse random network with layer sizes `sizes` (inputs first, outputs last)."""
        layers = []
        for n_in, n_out in zip(sizes, sizes[1:]):
            shape = (n_in, n_out)
            connected = rng.random(shape) < cfg.p_edge
            sign = np.where(rng.random(shape) < cfg.p_neg_weight, -1.0, 1.0)
            magnitude = rng.uniform(0, cfg.max_weight, shape)
            layers.append(np.where(connected, sign * magnitude, 0.0))
        return cls(layers)

    @classmethod
    def crossover(cls, a: Brain, b: Brain, cfg: EntityConfig, rng: np.random.Generator) -> Brain:
        """Interleave the parents' weights in a checkerboard pattern, then mutate."""
        layers = []
        for wa, wb in zip(a.layers, b.layers):
            rows, cols = np.indices(wa.shape)
            child = np.where((rows + cols) % 2 == 0, wa, wb)
            mutate = rng.random(child.shape) < cfg.mutation_rate
            child = child + mutate * rng.normal(0, cfg.mutation_scale, child.shape)
            layers.append(np.clip(child, -cfg.max_weight, cfg.max_weight))
        return cls(layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        for weights in self.layers:
            x = np.tanh(x @ weights)
        return np.rint(x).astype(int)
