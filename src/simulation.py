"""The world: a grid of entities and resources, advanced one tick at a time.

Every step works on the whole population at once as arrays, on numpy (CPU) or
CuPy (GPU); see backend.py.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from backend import Backend
from brain import think
from config import EntityConfig, SimConfig
from interactions import play_games, wants_to_reproduce
from knn import knn
from population import INPUTS, OUTPUTS, Population

BACKGROUND = 245
RESOURCE_COLOR = 255
COLOR_OFFSET = 10  # keeps entities with low trait values from vanishing into black
COLOR_SCALE = 225  # nominal maximum of a trait, used to normalise brain inputs

N_NEIGHBORS = 3
N_RESOURCES = 3


class Simulation:
    def __init__(self, sim_cfg: SimConfig, ent_cfg: EntityConfig, seed: int | None = None, gpu: bool = False):
        self.cfg = sim_cfg
        self.ent_cfg = ent_cfg
        self.be = Backend(gpu=gpu, seed=seed)
        self.xp = self.be.xp

        w, h = sim_cfg.width, sim_cfg.height
        self.resources = self.xp.zeros(w * h, dtype=self.xp.float32)  # value per cell, 0 = none
        self.population: list[int] = []  # population at the start of each tick
        self.tick = 0
        self._next_id = 0

        self.brain_sizes = (len(INPUTS), *sim_cfg.hidden_layers, len(OUTPUTS))
        self._input_scale = self.xp.asarray(self._make_input_scale())

        n = sim_cfg.initial_entities
        if n > w * h:
            raise ValueError(f"{n} entities do not fit on a {w}x{h} grid")
        self.pop = Population.empty(self.brain_sizes, self.be)
        x, y = self._free_cells(n)
        self.pop = Population.founders(self._new_ids(n), x, y, self.brain_sizes, ent_cfg, self.be)

    # ------------------------------------------------------------------ running

    def run(
        self,
        iterations: int | None = None,
        on_frame: Callable[[np.ndarray], None] | None = None,
        log_every: int = 10,
    ) -> None:
        """Advance up to `iterations` ticks, passing each rendered frame to `on_frame`."""
        iterations = self.cfg.iterations if iterations is None else iterations
        for _ in range(iterations):
            if not len(self.pop):
                print(f"tick {self.tick}: population died out")
                break
            self.step(on_frame)
            if log_every and self.tick % log_every == 0:
                n_res = int((self.resources > 0).sum())
                print(f"tick {self.tick}: {len(self.pop)} entities, {n_res} resources")

    def step(self, on_frame: Callable[[np.ndarray], None] | None = None) -> None:
        """Advance the world by one tick."""
        xp, be, cfg = self.xp, self.be, self.cfg
        self.population.append(len(self.pop))

        # Where entities share a square, a random two of them meet and the rest are crowded out.
        pop = self.pop
        cell = pop.y * cfg.width + pop.x
        order = xp.argsort(cell + be.random64(len(pop)))  # by cell, random within a cell
        sorted_cell = cell[order]
        rank_sorted = xp.arange(len(pop)) - xp.searchsorted(sorted_cell, sorted_cell, side="left")
        second = xp.flatnonzero(rank_sorted == 1)
        rank = xp.empty_like(rank_sorted)
        rank[order] = rank_sorted
        keep = rank < 2
        new_index = xp.cumsum(keep) - 1
        a, b = new_index[order[second - 1]], new_index[order[second]]
        pop.keep(keep, be)

        self._spawn_resources()
        if on_frame is not None:
            on_frame(be.to_numpy(self.render()))

        # Everyone observes the same snapshot of the world, then decides.
        decisions = think(pop.brain.layers, self._observe(), be)
        pop.dx, pop.dy, pop.coop, pop.reproduce = (decisions[:, i] for i in range(len(OUTPUTS)))

        play_games(pop, a, b, be)
        breeding = wants_to_reproduce(pop.reproduce[a], pop.reproduce[b])
        pa, pb = a[breeding], b[breeding]
        births = Population.children(self._new_ids(len(pa)), pop, pa, pb, self.ent_cfg, be)

        # Move, collect resources, age.
        w, h = cfg.width, cfg.height
        if cfg.wrap_edges:
            pop.x = (pop.x + pop.dx) % w
            pop.y = (pop.y + pop.dy) % h
        else:
            pop.x = xp.clip(pop.x + pop.dx, 0, w - 1)
            pop.y = xp.clip(pop.y + pop.dy, 0, h - 1)
        self._collect_resources()
        pop.age += 1
        pop.hp -= 1
        pop.keep(pop.hp > 0, be)

        # Newborns appear on random empty squares, as long as there are any.
        x, y = self._free_cells(len(births))
        if len(x):
            births.keep_first(len(x))
            births.x, births.y = x, y
            pop.append(births, be)

        self.tick += 1

    # ---------------------------------------------------------------- rendering

    def render(self):
        """The grid as an RGB image (on the simulation's device): R, G, B are each entity's traits."""
        xp, cfg, pop = self.xp, self.cfg, self.pop
        frame = xp.full((cfg.width * cfg.height, 3), BACKGROUND, dtype=xp.uint8)
        frame[self.resources > 0] = RESOURCE_COLOR
        colors = xp.clip(xp.rint(pop.colors(self.be) + COLOR_OFFSET), 0, 255).astype(xp.uint8)
        frame[pop.y * cfg.width + pop.x] = colors
        return frame.reshape(cfg.height, cfg.width, 3)

    # --------------------------------------------------------------- perception

    def _observe(self):
        """One normalised input row per entity (see population.INPUTS).

        On a bounded grid, positions are absolute. On a wrapped grid every cell is
        equivalent, so the entity's own position is withheld (zero) and neighbours and
        resources are given as offsets from it. Absolute coordinates would jump at the
        seam and trap entities flipping back and forth across it.
        """
        xp, be, cfg, pop = self.xp, self.be, self.cfg, self.pop
        w, h, n = cfg.width, cfg.height, len(pop)
        pos = xp.stack([pop.x, pop.y], axis=1)

        # Occupied cells and who is on them (at most two per cell after crowding).
        cell = pop.y * w + pop.x
        order = xp.argsort(cell)
        cells = xp.unique(cell)
        start = xp.searchsorted(cell[order], cells, side="left")
        count = xp.searchsorted(cell[order], cells, side="right") - start
        first = order[start]
        second = xp.where(count > 1, order[xp.minimum(start + 1, n - 1)], -1)
        occupied = xp.stack([cells % w, cells // w], axis=1)
        nbr, _ = knn(xp, occupied, pos, N_NEIGHBORS, w, h, cfg.wrap_edges, exclude_self=True)

        res_cells = xp.flatnonzero(self.resources > 0)
        res_points = xp.stack([res_cells % w, res_cells // w], axis=1)
        res, _ = knn(xp, res_points, pos, N_RESOURCES, w, h, cfg.wrap_edges)

        # Colours of the first few entities found on the neighbouring squares, in order.
        has_nbr = nbr < len(cells)
        nbr_safe = xp.where(has_nbr, nbr, 0)
        seen_ids = xp.stack([first[nbr_safe], second[nbr_safe]], axis=2)
        seen_ids = xp.where(has_nbr[:, :, None], seen_ids, -1).reshape(n, -1)
        present = seen_ids >= 0
        nth = xp.cumsum(present, axis=1)
        colors = pop.colors(be)
        seen = xp.zeros((n, N_NEIGHBORS, 3), dtype=xp.float32)
        for j in range(N_NEIGHBORS):
            hit = present & (nth == j + 1)
            who = seen_ids[xp.arange(n), xp.argmax(hit, axis=1)]
            seen[:, j] = xp.where(hit.any(axis=1)[:, None], colors[xp.maximum(who, 0)], 0)

        own = xp.zeros_like(pos) if cfg.wrap_edges else pos
        columns = [
            own,
            colors,
            pop.hp[:, None],
            pop.age[:, None],
            pop.coop_rate(be)[:, None],
            self._sensed(pos, res_points, res).reshape(n, -1),
            self._sensed(pos, occupied, nbr).reshape(n, -1),
            seen.reshape(n, -1),
        ]
        return xp.concatenate([c.astype(xp.float32) for c in columns], axis=1) * self._input_scale

    def _sensed(self, pos, points, nearest):
        """How each entity perceives its nearest `points` (indices `nearest`; len(points) = none).

        Bounded grid: absolute coordinates; nothing to see means the grid centre.
        Wrapped grid: the shortest offset, going around edges if that is closer;
        nothing to see means (0, 0).
        """
        xp, cfg = self.xp, self.cfg
        found = (nearest < len(points))[:, :, None]
        if not len(points):
            target = xp.zeros((*nearest.shape, 2), dtype=pos.dtype)
        else:
            target = points[xp.where(found[:, :, 0], nearest, 0)]
        if not cfg.wrap_edges:
            center = xp.asarray([cfg.width // 2, cfg.height // 2])
            return xp.where(found, target, center)
        size = xp.asarray([cfg.width, cfg.height])
        offset = (target - pos[:, None, :] + size // 2) % size - size // 2
        return xp.where(found, offset, 0)

    def _make_input_scale(self) -> np.ndarray:
        w, h, age = 1 / self.cfg.width, 1 / self.cfg.height, 1 / self.ent_cfg.max_age
        trait = 1 / COLOR_SCALE
        scale = (
            [w, h]
            + [trait] * 3
            + [age, age]
            + [1.0]
            + [w, h] * (N_RESOURCES + N_NEIGHBORS)
            + [trait] * 3 * N_NEIGHBORS
        )
        assert len(scale) == len(INPUTS)
        return np.array(scale, dtype=np.float32)

    # ------------------------------------------------------------------ helpers

    def _collect_resources(self) -> None:
        """Entities standing on a resource take it; if several do, one of them gets it."""
        xp, pop = self.xp, self.pop
        cell = pop.y * self.cfg.width + pop.x
        on_resource = xp.flatnonzero(self.resources[cell] > 0)
        if not len(on_resource):
            return
        _, first = xp.unique(cell[on_resource], return_index=True)
        winners = on_resource[first]
        pop.g[winners] += self.resources[cell[winners]]
        self.resources[cell[winners]] = 0

    def _spawn_resources(self) -> None:
        x, y = self._free_cells(self.cfg.resource_spawn_rate)
        self.resources[y * self.cfg.width + x] = self.cfg.resource_value

    def _free_cells(self, n: int):
        """Up to `n` distinct random cells holding neither an entity nor a resource, as (x, y)."""
        xp, be, w = self.xp, self.be, self.cfg.width
        cells = xp.zeros(0, dtype=xp.int64)
        if n > 0:
            taken = self.resources > 0
            taken[self.pop.y * w + self.pop.x] = True
            # Usually the grid is mostly empty, so random guesses find free cells fast.
            guesses = be.integers(0, taken.size, 4 * n + 64)
            guesses = guesses[~taken[guesses]]
            _, first = xp.unique(guesses, return_index=True)
            cells = guesses[xp.sort(first)]  # distinct, in random order
            if len(cells) < n:
                cells = be.shuffled(xp.flatnonzero(~taken))
            cells = cells[:n]
        return cells % w, cells // w

    def _new_ids(self, n: int):
        ids = self.xp.arange(self._next_id, self._next_id + n, dtype=self.xp.int64)
        self._next_id += n
        return ids
