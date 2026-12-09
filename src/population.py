"""The population, stored as one array per attribute (entity i is index i of each)."""

from __future__ import annotations

from dataclasses import dataclass, fields

from backend import Backend
from brain import crossover, random_brains
from config import EntityConfig

# What an entity sees each tick, in order (see Simulation._observe).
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


@dataclass
class Population:
    id: object  # int64
    x: object  # int64 cell column
    y: object  # int64 cell row
    r: object  # float32 sexual fitness
    g: object  # float32 economic fitness (wealth)
    b: object  # float32 trustworthiness
    hp: object  # float32
    age: object  # int32
    num_coop: object  # int32
    num_def: object  # int32
    dx: object  # int8, latest decisions...
    dy: object
    coop: object
    reproduce: object
    brain: Brains

    def __len__(self) -> int:
        return len(self.id)

    def keep(self, mask, be: Backend) -> None:
        """Keep only the entities where `mask` is True, in order (in place)."""
        index = be.xp.flatnonzero(mask)
        for name in _ARRAYS:
            setattr(self, name, getattr(self, name)[index])
        self.brain.keep(index)

    def keep_first(self, n: int) -> None:
        for name in _ARRAYS:
            setattr(self, name, getattr(self, name)[:n])
        self.brain.n = n

    def append(self, other: Population, be: Backend) -> None:
        for name in _ARRAYS:
            setattr(self, name, be.xp.concatenate([getattr(self, name), getattr(other, name)]))
        self.brain.append(other.brain.layers)

    def colors(self, be: Backend):
        return be.xp.stack([self.r, self.g, self.b], axis=1)

    def coop_rate(self, be: Backend):
        games = self.num_coop + self.num_def
        return be.xp.where(games > 0, self.num_coop / be.xp.maximum(games, 1), 0).astype(be.xp.float32)

    # ------------------------------------------------------------ construction

    @classmethod
    def founders(cls, ids, x, y, brain_sizes, cfg: EntityConfig, be: Backend) -> Population:
        """The initial population, with random traits and brains."""
        xp, n = be.xp, len(ids)
        r = _clipped_normal(*cfg.r_range, n, be)
        g = be.integers(cfg.g_range[0], cfg.g_range[1] + 1, n).astype(xp.float32)
        b = _clipped_normal(*cfg.b_range, n, be)
        # Room to grow before the brain buffers need reallocating.
        capacity = int(n * Brains.GROWTH) + 1024
        brain = Brains(random_brains(n, brain_sizes, cfg, be, capacity), n, be)
        return cls._new(ids, x, y, r, g, b, brain, cfg, be)

    @classmethod
    def children(cls, ids, parents: Population, a, b, cfg: EntityConfig, be: Backend) -> Population:
        """Offspring of the pairs (a[i], b[i]): averaged traits, crossed-over brains.

        Positions are set when they are placed on the grid.
        """
        avg = lambda attr: (getattr(parents, attr)[a] + getattr(parents, attr)[b]) / 2  # noqa: E731
        layers = parents.brain.layers
        brain = Brains(crossover([w[a] for w in layers], [w[b] for w in layers], cfg, be), len(ids), be)
        unplaced = be.xp.full(len(ids), -1, dtype=be.xp.int64)
        return cls._new(ids, unplaced, unplaced.copy(), avg("r"), avg("g"), avg("b"), brain, cfg, be)

    @classmethod
    def empty(cls, brain_sizes, be: Backend) -> Population:
        xp = be.xp
        none = xp.zeros(0, dtype=xp.int64)
        nothing = xp.zeros(0, dtype=xp.float32)
        brain = Brains([xp.zeros((0, i, o), dtype=xp.float32) for i, o in zip(brain_sizes, brain_sizes[1:])], 0, be)
        return cls._new(none, none, none, nothing, nothing, nothing, brain, None, be)

    @classmethod
    def _new(cls, ids, x, y, r, g, b, brain, cfg, be: Backend) -> Population:
        xp, n = be.xp, len(ids)
        hp = xp.minimum(cfg.max_hp, xp.rint(0.5 * r) + g) if cfg else xp.zeros(n)
        zeros = lambda dtype: xp.zeros(n, dtype=dtype)  # noqa: E731
        return cls(
            id=ids, x=x, y=y,
            r=r.astype(xp.float32), g=g.astype(xp.float32), b=b.astype(xp.float32),
            hp=hp.astype(xp.float32), age=zeros(xp.int32),
            num_coop=zeros(xp.int32), num_def=zeros(xp.int32),
            dx=zeros(xp.int8), dy=zeros(xp.int8), coop=zeros(xp.int8), reproduce=zeros(xp.int8),
            brain=brain,
        )  # fmt: skip


_ARRAYS = tuple(f.name for f in fields(Population) if f.name != "brain")


class Brains:
    """Every entity's weights: per layer, one buffer of shape (capacity, inputs, outputs).

    Entities 0..n-1 are live. Deaths compact the buffers in place and births fill
    the spare capacity, so the weights (most of the memory) are never copied whole.
    """

    GROWTH = 1.25
    CHUNK = 1 << 16  # entities moved per step when compacting

    def __init__(self, buffers: list, n: int, be: Backend):
        self.buffers, self.n, self.be = buffers, n, be

    @property
    def layers(self) -> list:
        return [buf[: self.n] for buf in self.buffers]

    def keep(self, index) -> None:
        """Keep entities `index` (ascending), moving them to the front."""
        m = len(index)
        for buf in self.buffers:
            # Each destination slot is at or before its source, and sources ahead of
            # the current chunk are untouched, so moving chunk by chunk is safe.
            for lo in range(0, m, self.CHUNK):
                hi = min(lo + self.CHUNK, m)
                buf[lo:hi] = buf[index[lo:hi]]
        self.n = m

    def append(self, layers: list) -> None:
        extra = len(layers[0]) if layers else 0
        if self.n + extra > len(self.buffers[0]):
            capacity = max(self.n + extra, int(len(self.buffers[0]) * self.GROWTH) + 1024)
            grown = []
            for buf in self.buffers:
                new = self.be.xp.empty((capacity, *buf.shape[1:]), dtype=buf.dtype)
                new[: self.n] = buf[: self.n]
                grown.append(new)
            self.buffers = grown
        for buf, layer in zip(self.buffers, layers):
            buf[self.n : self.n + extra] = layer
        self.n += extra


def _clipped_normal(lo: float, hi: float, n: int, be: Backend):
    """Normal draws centred on [lo, hi] with 99% of their mass inside, clipped and rounded."""
    mean, sd = (lo + hi) / 2, (hi - lo) / (2 * _Z_99)
    return be.xp.rint(be.xp.clip(mean + sd * be.normal(n), lo, hi))
