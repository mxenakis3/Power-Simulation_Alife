"""The world: a grid of entities and food, advanced one tick at a time.

Every step works on the whole population at once as arrays, on numpy (CPU) or
CuPy (GPU); see backend.py.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from backend import Backend
from brain import think
from config import EntityConfig, SimConfig
from interactions import DEFECT, choose_mates, play_games
from knn import knn
from population import INPUTS, OUTPUTS, Population
from stats import Stats

BACKGROUND = 20
FOOD_COLOR = 90
DIMMEST = 60  # a channel at 0 is drawn at this brightness, so every entity stays visible

N_NEIGHBORS = 3
N_FOOD = 3
VIEWS = ("signals", "truth")


class Simulation:
    def __init__(
        self,
        sim_cfg: SimConfig,
        ent_cfg: EntityConfig,
        seed: int | None = None,
        gpu: bool = False,
        view: str = "signals",
    ):
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        self.cfg = sim_cfg
        self.ent_cfg = ent_cfg
        self.view = view
        self.be = Backend(gpu=gpu, seed=seed)
        self.xp = self.be.xp

        w, h = sim_cfg.width, sim_cfg.height
        self.food = self.xp.zeros(w * h, dtype=bool)
        self.stats = Stats()
        self.tick = 0
        self._next_id = 0

        self.brain_sizes = (len(INPUTS), *sim_cfg.hidden_layers, len(OUTPUTS))
        self._input_scale = self.xp.asarray(self._make_input_scale())

        n = sim_cfg.initial_entities
        if n > w * h:
            raise ValueError(f"{n} entities do not fit on a {w}x{h} grid")
        self.pop = Population.empty(self.brain_sizes, ent_cfg, self.be)
        x, y = self._free_cells(n)
        self.pop = Population.founders(self._new_ids(n), x, y, self.brain_sizes, ent_cfg, self.be)

    @property
    def population(self) -> list[int]:
        """Population at the start of each tick so far."""
        return self.stats.column("population")

    # ------------------------------------------------------------------ running

    def run(
        self,
        iterations: int | None = None,
        on_frame: Callable[[np.ndarray], None] | None = None,
        log_every: int = 50,
    ) -> None:
        """Advance up to `iterations` ticks, passing each rendered frame to `on_frame`."""
        iterations = self.cfg.iterations if iterations is None else iterations
        for _ in range(iterations):
            if not len(self.pop):
                print(f"tick {self.tick}: population died out")
                break
            self.step(on_frame)
            if log_every and self.tick % log_every == 0:
                print(self.stats.describe_last())

    def step(self, on_frame: Callable[[np.ndarray], None] | None = None) -> None:
        """Advance the world by one tick."""
        xp, be, cfg, ecfg = self.xp, self.be, self.cfg, self.ent_cfg
        pop = self.pop
        n_start = len(pop)

        # More than two on one square: a random two stay and the rest are crowded out.
        rank = self._random_rank(pop.y * cfg.width + pop.x)
        self._record_deaths(rank >= 2)
        pop.keep(rank < 2, be)

        # Entities in the same block of squares are paired off at random to meet.
        k = cfg.meeting_block
        blocks_across = -(-cfg.width // k)
        block = (pop.y // k) * blocks_across + pop.x // k
        rank, order = self._random_rank(block, return_order=True)
        second = order[rank[order] % 2 == 1]  # 2nd, 4th, ... in each block, paired with the one before
        position = xp.empty_like(order)
        position[order] = xp.arange(len(order))
        a, b = order[position[second] - 1], second
        # Staying together isn't meeting again: a pair that met last time doesn't interact.
        fresh = (pop.last_partner[a] != pop.id[b]) | (pop.last_partner[b] != pop.id[a])
        a, b = a[fresh], b[fresh]
        pop.last_partner[a], pop.last_partner[b] = pop.id[b], pop.id[a]
        partner = xp.full(len(pop), -1, dtype=xp.int64)
        partner[a], partner[b] = b, a

        self._spawn_food()
        if on_frame is not None:
            on_frame(be.to_numpy(self.render()))

        # Everyone observes the same snapshot of the world, then decides.
        pop.decisions = think(pop.brain.layers, self._observe(partner), be)

        # Meetings: a game, then children if both accept. Each parent endows the child.
        play_games(pop, a, b, ecfg, be)
        mating = choose_mates(pop, a, b)
        pop_mate_a, pop_mate_b = pop.decision("mate")[a], pop.decision("mate")[b]
        traits_before = pop.traits(be)  # for statistics, taken before the endowment is paid
        pa, pb = a[mating], b[mating]
        fertile = pop.fertile(ecfg, self.tick)
        able = fertile[pa] & fertile[pb]
        pa, pb = pa[able], pb[able]
        # Each parent gives a share of its wealth, unless it defected in this meeting's game.
        coop = pop.decision("coop")
        give_a = xp.where(coop[pa] == DEFECT, 0, ecfg.endowment * pop.wealth[pa])
        give_b = xp.where(coop[pb] == DEFECT, 0, ecfg.endowment * pop.wealth[pb])
        endowment = give_a + give_b
        born = endowment > 0  # two defecting parents raise no child
        pa, pb, give_a, give_b, endowment = pa[born], pb[born], give_a[born], give_b[born], endowment[born]
        pop.wealth[pa] -= give_a
        pop.wealth[pb] -= give_b
        for parent in (pa, pb):
            pop.n_children[parent] += 1
            pop.last_birth[parent] = self.tick
        births = Population.children(self._new_ids(len(pa)), endowment, pop, pa, pb, ecfg, be)

        # Spending on signals: status is recent display spending; the mask is bought cover-up.
        display = (pop.decision("display") == 1).astype(xp.float32)  # spend only when chosen outright
        cover = (pop.decision("cover") == 1).astype(xp.float32)
        pop.status = pop.status * ecfg.status_decay + display * ecfg.display_cost
        pop.mask = pop.mask * ecfg.mask_decay + cover * ecfg.cover_gain
        pop.wealth -= display * ecfg.display_cost + cover * ecfg.cover_cost

        # Move, eat, live.
        w, h = cfg.width, cfg.height
        dx = pop.decision("dx").astype(xp.int64)
        dy = pop.decision("dy").astype(xp.int64)
        if cfg.wrap_edges:
            pop.x, pop.y = (pop.x + dx) % w, (pop.y + dy) % h
        else:
            pop.x, pop.y = xp.clip(pop.x + dx, 0, w - 1), xp.clip(pop.y + dy, 0, h - 1)
        self._eat()
        pop.wealth -= pop.metabolism(ecfg)
        pop.life_wealth += pop.wealth
        pop.life_status += pop.status
        pop.life_reputation += pop.shown_reputation(be)
        pop.life_mask += pop.mask
        pop.age += 1
        alive = (pop.wealth > 0) & (pop.age < pop.lifespan(ecfg))
        self._record_deaths(~alive)
        pop.keep(alive, be)

        # Newborns appear on random empty squares, as long as there are any.
        x, y = self._free_cells(len(births))
        if len(x):
            births.keep_first(len(x))
            births.x, births.y = x, y
            pop.append(births, be)

        # For each entity that met someone: its traits, and whether its partner accepted it.
        met = xp.concatenate([a, b])
        accepted_by_partner = xp.concatenate([pop_mate_b, pop_mate_a]) == 1
        self.stats.record(
            tick=self.tick,
            population=n_start,
            births=len(x),
            food=int(self.food.sum()),
            means=_nanmean(be, pop.traits(be)),
            met_traits=be.to_numpy(traits_before[met]),
            met_mated=be.to_numpy(accepted_by_partner),
            gini=_gini(be, pop.wealth),
            displaying=float(display.mean()) if len(display) else 0.0,
            covering=float(cover.mean()) if len(cover) else 0.0,
        )
        self.tick += 1

    # ---------------------------------------------------------------- rendering

    def render(self):
        """The grid as an RGB image, on the simulation's device.

        "signals" view: R = attractiveness, G = status, B = shown reputation.
        "truth" view:   R = fitness, G = wealth, B = character.
        """
        xp, cfg, pop = self.xp, self.cfg, self.pop
        frame = xp.full((cfg.width * cfg.height, 3), BACKGROUND, dtype=xp.uint8)
        frame[self.food] = FOOD_COLOR
        values = pop.signals(self.ent_cfg, self.be) if self.view == "signals" else pop.truths(self.ent_cfg, self.be)
        colors = DIMMEST + (255 - DIMMEST) * xp.clip(values, 0, 1)
        frame[pop.y * cfg.width + pop.x] = xp.rint(colors).astype(xp.uint8)
        return frame.reshape(cfg.height, cfg.width, 3)

    # --------------------------------------------------------------- perception

    def _observe(self, partner):
        """One normalised input row per entity (see population.INPUTS).

        On a bounded grid, positions are absolute. On a wrapped grid every cell is
        equivalent, so the entity's own position is withheld (zero) and neighbours and
        food are given as offsets from it. Absolute coordinates would jump at the
        seam and trap entities flipping back and forth across it.
        """
        xp, be, cfg, ecfg, pop = self.xp, self.be, self.cfg, self.ent_cfg, self.pop
        w, h, n = cfg.width, cfg.height, len(pop)
        pos = xp.stack([pop.x, pop.y], axis=1)
        signals = pop.signals(ecfg, be)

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

        food_cells = xp.flatnonzero(self.food)
        food_points = xp.stack([food_cells % w, food_cells // w], axis=1)
        food, _ = knn(xp, food_points, pos, N_FOOD, w, h, cfg.wrap_edges)

        # Signals of the first few entities found on the neighbouring squares, in order.
        has_nbr = nbr < len(cells)
        nbr_safe = xp.where(has_nbr, nbr, 0)
        seen_ids = xp.stack([first[nbr_safe], second[nbr_safe]], axis=2)
        seen_ids = xp.where(has_nbr[:, :, None], seen_ids, -1).reshape(n, -1)
        present = seen_ids >= 0
        nth = xp.cumsum(present, axis=1)
        seen = xp.zeros((n, N_NEIGHBORS, 3), dtype=xp.float32)
        for j in range(N_NEIGHBORS):
            hit = present & (nth == j + 1)
            who = seen_ids[xp.arange(n), xp.argmax(hit, axis=1)]
            seen[:, j] = xp.where(hit.any(axis=1)[:, None], signals[xp.maximum(who, 0)], 0)

        has_partner = partner >= 0
        partner_signals = xp.where(has_partner[:, None], signals[xp.maximum(partner, 0)], 0)

        own = xp.zeros_like(pos) if cfg.wrap_edges else pos
        columns = [
            own,
            (pop.wealth / ecfg.wealth_scale)[:, None],
            (pop.age / pop.lifespan(ecfg))[:, None],
            signals[:, :2],  # own attractiveness and status
            pop.reputation[:, None],  # own real record (others see it plus the mask)
            pop.mask[:, None],
            pop.fertile(ecfg, self.tick)[:, None],
            has_partner[:, None],
            partner_signals,
            self._sensed(pos, food_points, food).reshape(n, -1),
            self._sensed(pos, occupied, nbr).reshape(n, -1),
            seen.reshape(n, -1),
        ]
        obs = xp.concatenate([c.astype(xp.float32) for c in columns], axis=1)
        return obs * self._input_scale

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
        """Per-input multipliers: positions are divided by the grid size; the rest are already 0-1."""
        scale = np.ones(len(INPUTS), dtype=np.float32)
        for i, name in enumerate(INPUTS):
            if name == "x" or name.endswith("_x"):
                scale[i] = 1 / self.cfg.width
            elif name == "y" or name.endswith("_y"):
                scale[i] = 1 / self.cfg.height
        return scale

    # ------------------------------------------------------------------ helpers

    def _record_deaths(self, dying) -> None:
        """Log the lifetime traits and number of children of the entities about to die."""
        if bool(dying.any()):
            pop, be = self.pop, self.be
            self.stats.record_deaths(be.to_numpy(pop.lifetime_traits(be)[dying]), be.to_numpy(pop.n_children[dying]))

    def _random_rank(self, group, return_order: bool = False):
        """Each entity's position within its group, in a random order (0 = first)."""
        xp = self.xp
        order = xp.argsort(group + self.be.random64(len(group)))  # by group, random within it
        in_order = group[order]
        rank = xp.empty_like(order)
        rank[order] = xp.arange(len(order)) - xp.searchsorted(in_order, in_order, side="left")
        return (rank, order) if return_order else rank

    def _eat(self) -> None:
        """Entities standing on food eat it; if several do, one of them gets it."""
        xp, pop = self.xp, self.pop
        cell = pop.y * self.cfg.width + pop.x
        on_food = xp.flatnonzero(self.food[cell])
        if not len(on_food):
            return
        _, first = xp.unique(cell[on_food], return_index=True)
        eaters = on_food[first]
        pop.wealth[eaters] += self.cfg.food_value
        self.food[cell[eaters]] = False

    def _spawn_food(self) -> None:
        if self.cfg.food_spoil > 0:
            self.food &= self.be.random(self.food.size) >= self.cfg.food_spoil
        cells = self.cfg.width * self.cfg.height
        if int(self.food.sum()) >= self.cfg.food_cap * cells:
            return
        expected = self.cfg.food_rate * cells
        n = int(expected) + int(float(self.be.random(1)[0]) < expected % 1)
        x, y = self._free_cells(n)
        self.food[y * self.cfg.width + x] = True

    def _free_cells(self, n: int):
        """Up to `n` distinct random cells holding neither an entity nor food, as (x, y)."""
        xp, be, w = self.xp, self.be, self.cfg.width
        cells = xp.zeros(0, dtype=xp.int64)
        if n > 0:
            taken = self.food.copy()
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


def _nanmean(be: Backend, values):
    """Column means ignoring NaN (NaN for an empty column), as numpy."""
    xp = be.xp
    valid = ~xp.isnan(values)
    total = xp.where(valid, values, 0).sum(axis=0)
    count = valid.sum(axis=0)
    return be.to_numpy(xp.where(count > 0, total / xp.maximum(count, 1), xp.nan))


def _gini(be: Backend, wealth) -> float:
    """Gini coefficient of wealth (0 = equal, 1 = one entity has everything); NaN if empty."""
    xp = be.xp
    if len(wealth) == 0:
        return float("nan")
    w = xp.sort(xp.maximum(wealth, 0).astype(xp.float64))
    n, total = len(w), float(w.sum())
    if total <= 0:
        return 0.0
    return float((2 * (xp.arange(1, n + 1) * w).sum() / (n * total)) - (n + 1) / n)
