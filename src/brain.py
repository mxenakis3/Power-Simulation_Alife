"""The neural networks entities use to decide what to do, all evaluated at once.

A population's brains are stored as one weight array per layer, shaped
(entities, inputs, outputs), so a single batched matrix multiply runs every brain.
"""

from __future__ import annotations

from backend import Backend
from config import EntityConfig

BATCH = 1 << 17  # entities per batch when generating brains


def random_brains(n: int, sizes: tuple[int, ...], cfg: EntityConfig, be: Backend, capacity: int | None = None) -> list:
    """`n` sparse random networks with layer sizes `sizes` (inputs first, outputs last).

    Each layer is allocated with room for `capacity` entities (default n); the rest is unset.
    """
    xp, layers = be.xp, []
    for n_in, n_out in zip(sizes, sizes[1:]):
        layer = xp.empty((max(n, capacity or 0), n_in, n_out), dtype=xp.float32)
        # Filled in batches so the temporaries stay small next to the weights themselves.
        for lo in range(0, n, BATCH):
            shape = (min(BATCH, n - lo), n_in, n_out)
            w = be.random(shape) * cfg.max_weight
            w *= be.random(shape) < cfg.p_edge
            w *= 1 - 2 * (be.random(shape) < cfg.p_neg_weight).astype(xp.float32)
            layer[lo : lo + len(w)] = w
        layers.append(layer)
    return layers


def crossover(parent_a: list, parent_b: list, cfg: EntityConfig, be: Backend) -> list:
    """Children whose weights interleave their parents' in a checkerboard, then mutate.

    parent_a[l][i] and parent_b[l][i] are layer l of child i's two parents.
    """
    xp, layers = be.xp, []
    for wa, wb in zip(parent_a, parent_b):
        rows, cols = xp.indices(wa.shape[1:])
        child = xp.where((rows + cols) % 2 == 0, wa, wb)
        mutate = be.random(child.shape) < cfg.mutation_rate
        child = child + mutate * be.normal(child.shape) * cfg.mutation_scale
        layers.append(xp.clip(child, -cfg.max_weight, cfg.max_weight).astype(xp.float32))
    return layers


def think(brains: list, observations, be: Backend):
    """Run every brain on its own observation row. Returns (entities, outputs) of -1/0/1."""
    xp = be.xp
    x = observations
    for weights in brains:
        x = xp.tanh(xp.matmul(x[:, None, :], weights)[:, 0, :])
    return xp.rint(x).astype(xp.int8)
