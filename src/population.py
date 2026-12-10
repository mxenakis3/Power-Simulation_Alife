"""The population, stored as one array per attribute (entity i is index i of each).

Each entity has three attributes, each a real value and the signal others see:

    fitness    (genetic)              -> attractiveness (fitness plus noise)
    wealth     (energy to survive)    -> status (recent spending on display)
    character  (the brain's choices)  -> shown reputation (its record, plus any cover-up)
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from backend import Backend
from brain import crossover, random_brains
from config import EntityConfig

# What an entity sees each tick, in order (see Simulation._observe).
# With wrap_edges on, x/y are zero and the food_*/nbr_* coordinates are offsets from the entity.
INPUTS = (
    "x", "y",
    "wealth", "age", "attractiveness", "status", "reputation", "mask", "fertile",
    "has_partner", "partner_attractiveness", "partner_status", "partner_reputation",
    "food_1_x", "food_1_y", "food_2_x", "food_2_y", "food_3_x", "food_3_y",
    "nbr_1_x", "nbr_1_y", "nbr_2_x", "nbr_2_y", "nbr_3_x", "nbr_3_y",
    "nbr_1_attractiveness", "nbr_1_status", "nbr_1_reputation",
    "nbr_2_attractiveness", "nbr_2_status", "nbr_2_reputation",
    "nbr_3_attractiveness", "nbr_3_status", "nbr_3_reputation",
)  # fmt: skip

# What it decides, each -1, 0 or 1:
#   dx, dy   step to take
#   coop     cooperate (1), abstain (0) or defect (-1) if it meets someone
#   mate     accept (1) the entity it meets as a mate
#   display  spend on showing off status (1) or not
#   cover    spend on covering up its record (1) or not
OUTPUTS = ("dx", "dy", "coop", "mate", "display", "cover")

# The real attributes and their signals, as tracked in statistics and colours.
TRAITS = ("fitness", "attractiveness", "wealth", "status", "character", "reputation", "mask")


@dataclass
class Population:
    id: object  # int64
    x: object  # int64 cell column
    y: object  # int64 cell row
    fitness: object  # float32, 0-1, genetic
    looks: object  # float32, 0-1, attractiveness: fitness plus noise
    wealth: object  # float32
    status: object  # float32, recent display spending
    reputation: object  # float32, 0-1, public record of cooperating
    mask: object  # float32, cover-up added to the reputation others see
    age: object  # int32
    num_coop: object  # int32
    num_def: object  # int32
    last_partner: object  # int64 id of the last entity met (-1 if none)
    n_children: object  # int32, born so far
    last_birth: object  # int32, tick of the latest child
    # Running sums over the entity's life, for lifetime averages (divide by age).
    life_wealth: object  # float32
    life_status: object  # float32
    life_reputation: object  # float32, shown reputation
    life_mask: object  # float32
    decisions: object  # int8, (entities, len(OUTPUTS)), latest decisions
    brain: Brains

    def __len__(self) -> int:
        return len(self.id)

    def decision(self, name: str):
        return self.decisions[:, OUTPUTS.index(name)]

    # ----------------------------------------------------------- derived values

    def lifespan(self, cfg: EntityConfig):
        return cfg.max_age * (0.5 + self.fitness)

    def metabolism(self, cfg: EntityConfig):
        return cfg.metabolism * (1.5 - self.fitness)

    def fertile(self, cfg: EntityConfig, tick: int):
        """Able to have a child now: under the lifetime limit, rested, and rich enough."""
        return (
            (self.n_children < cfg.max_children)
            & (tick - self.last_birth >= cfg.birth_cooldown)
            & (self.wealth >= cfg.min_breeding_wealth)
        )

    def lifetime_traits(self, be: Backend):
        """(entities, len(TRAITS)): fitness and attractiveness, and lifetime averages of the rest."""
        xp = be.xp
        ticks = xp.maximum(self.age, 1)
        columns = [
            self.fitness, self.looks, self.life_wealth / ticks, self.life_status / ticks,
            self.character(be), self.life_reputation / ticks, self.life_mask / ticks,
        ]  # fmt: skip
        return xp.stack([c.astype(xp.float32) for c in columns], axis=1)

    def shown_reputation(self, be: Backend):
        return be.xp.clip(self.reputation + self.mask, 0, 1)

    def character(self, be: Backend):
        """Share of games cooperated in; NaN before the first game."""
        xp = be.xp
        games = self.num_coop + self.num_def
        return xp.where(games > 0, self.num_coop / xp.maximum(games, 1), xp.nan).astype(xp.float32)

    def signals(self, cfg: EntityConfig, be: Backend):
        """What others see, each scaled to 0-1: attractiveness, status, shown reputation."""
        xp = be.xp
        status = xp.clip(self.status / cfg.max_status, 0, 1)
        return xp.stack([self.looks, status, self.shown_reputation(be)], axis=1)

    def truths(self, cfg: EntityConfig, be: Backend):
        """The real attributes, each scaled to 0-1: fitness, wealth, character (unknown = 0.5)."""
        xp = be.xp
        wealth = xp.clip(self.wealth / cfg.wealth_scale, 0, 1)
        character = xp.nan_to_num(self.character(be), nan=0.5)
        return xp.stack([self.fitness, wealth, character], axis=1)

    def traits(self, be: Backend):
        """(entities, len(TRAITS)) in natural units, for statistics."""
        xp = be.xp
        columns = [
            self.fitness, self.looks, self.wealth, self.status,
            self.character(be), self.shown_reputation(be), self.mask,
        ]  # fmt: skip
        return xp.stack([c.astype(xp.float32) for c in columns], axis=1)

    # ------------------------------------------------------------ in-place edits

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

    # ------------------------------------------------------------ construction

    @classmethod
    def founders(cls, ids, x, y, brain_sizes, cfg: EntityConfig, be: Backend) -> Population:
        """The initial population, with random fitness, wealth and brains."""
        xp, n = be.xp, len(ids)
        fitness = xp.clip(cfg.fitness_mean + cfg.fitness_sd * be.normal(n), 0, 1)
        lo, hi = cfg.founder_wealth
        wealth = lo + (hi - lo) * be.random(n)
        capacity = int(n * Brains.GROWTH) + 1024  # room to grow before reallocating
        brain = Brains(random_brains(n, brain_sizes, cfg, be, capacity), n, be)
        return cls._new(ids, x, y, fitness, wealth, brain, cfg, be)

    @classmethod
    def children(cls, ids, wealth, parents: Population, a, b, cfg: EntityConfig, be: Backend) -> Population:
        """Offspring of the pairs (a[i], b[i]), starting with `wealth`.

        Fitness is the parents' average plus a mostly harmful mutation; the brain is a crossover of
        theirs. Status, reputation and mask start fresh. Positions are set when
        they are placed on the grid.
        """
        xp = be.xp
        fitness = (parents.fitness[a] + parents.fitness[b]) / 2
        fitness = xp.clip(fitness + cfg.mutation_bias + cfg.fitness_mutation * be.normal(len(ids)), 0, 1)
        layers = parents.brain.layers
        brain = Brains(crossover([w[a] for w in layers], [w[b] for w in layers], cfg, be), len(ids), be)
        unplaced = xp.full(len(ids), -1, dtype=xp.int64)
        return cls._new(ids, unplaced, unplaced.copy(), fitness, wealth, brain, cfg, be)

    @classmethod
    def empty(cls, brain_sizes, cfg: EntityConfig, be: Backend) -> Population:
        xp = be.xp
        none, nothing = xp.zeros(0, dtype=xp.int64), xp.zeros(0, dtype=xp.float32)
        layers = [xp.zeros((0, i, o), dtype=xp.float32) for i, o in zip(brain_sizes, brain_sizes[1:])]
        return cls._new(none, none, none, nothing, nothing, Brains(layers, 0, be), cfg, be)

    @classmethod
    def _new(cls, ids, x, y, fitness, wealth, brain, cfg: EntityConfig, be: Backend) -> Population:
        xp, n = be.xp, len(ids)
        f32 = lambda value: xp.full(n, value, dtype=xp.float32)  # noqa: E731
        looks = xp.clip(fitness + cfg.looks_noise * be.normal(n), 0, 1)
        return cls(
            id=ids, x=x, y=y,
            fitness=fitness.astype(xp.float32), looks=looks.astype(xp.float32),
            wealth=wealth.astype(xp.float32), status=f32(0),
            reputation=f32(0.5), mask=f32(0),  # reputation starts neutral: nothing known yet
            age=xp.zeros(n, dtype=xp.int32),
            num_coop=xp.zeros(n, dtype=xp.int32), num_def=xp.zeros(n, dtype=xp.int32),
            last_partner=xp.full(n, -1, dtype=xp.int64),
            n_children=xp.zeros(n, dtype=xp.int32), last_birth=xp.full(n, -(10**6), dtype=xp.int32),
            life_wealth=f32(0), life_status=f32(0), life_reputation=f32(0), life_mask=f32(0),
            decisions=xp.zeros((n, len(OUTPUTS)), dtype=xp.int8),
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
