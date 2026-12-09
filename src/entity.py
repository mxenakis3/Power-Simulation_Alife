"""Entities: their traits, how they are born, and how they decide."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brain import Brain
from config import EntityConfig

# What an entity sees each tick, in order (see Simulation._observe_all).
# With wrap_edges on, x/y are zero and the res_*/nbr_* coordinates are offsets from the entity.
INPUTS = (
    "x", "y",
    "R", "G", "B",
    "hp", "age",
    "coop_rate",
    "res_1_x", "res_1_y", "res_2_x", "res_2_y", "res_3_x", "res_3_y",
    "nbr_1_x", "nbr_1_y", "nbr_2_x", "nbr_2_y", "nbr_3_x", "nbr_3_y",
    "nbr_1_R", "nbr_1_G", "nbr_1_B",
    "nbr_2_R", "nbr_2_G", "nbr_2_B",
    "nbr_3_R", "nbr_3_G", "nbr_3_B",
)  # fmt: skip

# What it decides, each -1, 0 or 1.
OUTPUTS = ("dx", "dy", "coop", "reproduce")

# z-score that leaves 99% of a normal distribution inside its range.
_Z_99 = 2.5758293035489004


@dataclass(eq=False)
class Entity:
    id: int
    x: int
    y: int
    r: float  # sexual fitness
    g: float  # economic fitness (wealth)
    b: float  # trustworthiness
    brain: Brain = field(repr=False)
    hp: float = 0
    age: int = 0
    num_coop: int = 0
    num_def: int = 0

    # Latest decisions
    dx: int = 0
    dy: int = 0
    coop: int = 0
    reproduce: int = 0

    @property
    def pos(self) -> tuple[int, int]:
        return self.x, self.y

    @property
    def color(self) -> tuple[float, float, float]:
        return self.r, self.g, self.b

    @property
    def coop_rate(self) -> float:
        games = self.num_coop + self.num_def
        return self.num_coop / games if games else 0.0

    def decide(self, observation: np.ndarray) -> None:
        self.dx, self.dy, self.coop, self.reproduce = self.brain.forward(observation)

    @classmethod
    def founder(
        cls, id: int, x: int, y: int, brain_sizes: tuple[int, ...], cfg: EntityConfig, rng: np.random.Generator
    ) -> Entity:
        """A member of the initial population, with random traits and brain."""
        r = _clipped_normal(*cfg.r_range, rng)
        g = int(rng.integers(*cfg.g_range, endpoint=True))
        b = _clipped_normal(*cfg.b_range, rng)
        brain = Brain.random(brain_sizes, cfg, rng)
        return cls(id, x, y, r, g, b, brain, hp=_initial_hp(r, g, cfg))

    @classmethod
    def child(cls, id: int, a: Entity, b: Entity, cfg: EntityConfig, rng: np.random.Generator) -> Entity:
        """Offspring of `a` and `b`, with averaged traits and a crossed-over brain.

        Its position is set when it is placed on the grid.
        """
        r = (a.r + b.r) / 2
        g = (a.g + b.g) / 2
        trust = (a.b + b.b) / 2
        brain = Brain.crossover(a.brain, b.brain, cfg, rng)
        return cls(id, -1, -1, r, g, trust, brain, hp=_initial_hp(r, g, cfg))


def _initial_hp(r: float, g: float, cfg: EntityConfig) -> float:
    return min(cfg.max_hp, round(0.5 * r) + g)


def _clipped_normal(lo: float, hi: float, rng: np.random.Generator) -> int:
    """A normal draw centred on [lo, hi] with 99% of its mass inside, clipped to it."""
    mean, sd = (lo + hi) / 2, (hi - lo) / (2 * _Z_99)
    return round(float(np.clip(rng.normal(mean, sd), lo, hi)))
