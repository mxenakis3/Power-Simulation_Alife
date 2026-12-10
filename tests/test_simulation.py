"""Run with: python -m pytest tests  (GPU cases run only if CuPy and a GPU are available)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from backend import Backend  # noqa: E402
from config import EntityConfig, SimConfig  # noqa: E402
from interactions import choose_mates, play_games  # noqa: E402
from population import OUTPUTS  # noqa: E402
from knn import knn, reference_knn  # noqa: E402
from population import Population  # noqa: E402
from simulation import Simulation  # noqa: E402


def _gpu_available() -> bool:
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


DEVICES = [False] + ([True] if _gpu_available() else [])


@pytest.mark.parametrize("gpu", DEVICES)
@pytest.mark.parametrize("wrap", [False, True])
@pytest.mark.parametrize("exclude_self", [False, True])
def test_knn_matches_brute_force(gpu, wrap, exclude_self):
    xp = Backend(gpu).xp
    rng = np.random.default_rng(0)
    for _ in range(100):
        w, h = int(rng.integers(1, 120)), int(rng.integers(1, 90))
        cells = rng.choice(w * h, int(rng.integers(0, min(w * h, 300) + 1)), replace=False)
        points = np.stack([cells % w, cells // w], axis=1)
        queries = np.stack([rng.integers(0, w, 40), rng.integers(0, h, 40)], axis=1)
        k = int(rng.integers(1, 5))
        idx, d2 = knn(xp, xp.asarray(points), xp.asarray(queries), k, w, h, wrap, exclude_self)
        idx, d2 = Backend(gpu).to_numpy(idx), Backend(gpu).to_numpy(d2)
        assert np.array_equal(d2, reference_knn(points, queries, k, w, h, wrap, exclude_self))
        assert ((idx < len(points)) == (d2 <= w * w + h * h)).all()


def _pair(coop_a, coop_b, mate_a=0, mate_b=0):
    be = Backend(False, seed=0)
    cfg = EntityConfig(theft=0.2, conflict_cost=2.0)  # values the expected numbers below assume
    pop = Population.founders(np.arange(2), np.zeros(2, int), np.zeros(2, int), (33, 6), cfg, be)
    pop.wealth[:] = [100, 50]
    pop.decisions[:, OUTPUTS.index("coop")] = [coop_a, coop_b]
    pop.decisions[:, OUTPUTS.index("mate")] = [mate_a, mate_b]
    return pop, cfg, be


@pytest.mark.parametrize(
    "choices, wealth, reputation",
    [
        ((1, 1), ("gain", "gain"), (0.6, 0.6)),
        ((1, -1), (80, 70), (0.6, 0.4)),  # b steals 20% of a's 100
        ((-1, 1), (110, 40), (0.4, 0.6)),  # a steals 20% of b's 50
        ((-1, -1), (98, 48), (0.4, 0.4)),
        ((0, 1), (100, 50), (0.5, 0.5)),  # abstaining means no game
    ],
)
def test_game(choices, wealth, reputation):
    pop, cfg, be = _pair(*choices)
    play_games(pop, np.array([0]), np.array([1]), cfg, be)
    expected = [w if not isinstance(w, str) else 0 for w in wealth]
    if choices == (1, 1):
        expected = [100 + cfg.coop_gain, 50 + cfg.coop_gain]
    assert np.allclose(pop.wealth, expected)
    assert np.allclose(pop.reputation, reputation)


def test_defecting_strips_the_mask():
    pop, cfg, be = _pair(-1, 1)
    pop.mask[:] = 0.4
    play_games(pop, np.array([0]), np.array([1]), cfg, be)
    assert np.allclose(pop.mask, [0.4 * (1 - cfg.exposure), 0.4])


def test_mating_needs_both_to_accept():
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            pop, _, _ = _pair(0, 0, a, b)
            assert bool(choose_mates(pop, np.array([0]), np.array([1]))[0]) == (a == b == 1)


@pytest.mark.parametrize("gpu", DEVICES)
@pytest.mark.parametrize("wrap", [False, True])
def test_step_invariants(gpu, wrap):
    cfg = SimConfig(width=60, height=40, initial_entities=300, wrap_edges=wrap)
    sim = Simulation(cfg, EntityConfig(), seed=1, gpu=gpu)
    to_np = sim.be.to_numpy
    for _ in range(40):
        sim.step()
        pop = sim.pop
        ids, x, y = to_np(pop.id), to_np(pop.x), to_np(pop.y)
        assert len(np.unique(ids)) == len(ids)
        assert ((0 <= x) & (x < cfg.width) & (0 <= y) & (y < cfg.height)).all()
        assert (to_np(pop.wealth) > 0).all()
        assert all(len(layer) == len(pop) for layer in pop.brain.layers)
        # Nobody is left standing on uneaten food.
        assert not to_np(sim.food)[y * cfg.width + x].any()


def test_seed_is_reproducible():
    runs = []
    for _ in range(2):
        frames = []
        Simulation(SimConfig(initial_entities=200, width=50, height=40), EntityConfig(), seed=3).run(
            30, on_frame=frames.append, log_every=0
        )
        runs.append(frames)
    assert all((a == b).all() for a, b in zip(*runs))
