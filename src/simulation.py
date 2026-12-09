"""The world: a grid of entities and resources, advanced one tick at a time."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial import KDTree

from config import EntityConfig, SimConfig
from entity import INPUTS, OUTPUTS, Entity
from interactions import play_game, wants_to_reproduce

BACKGROUND = 245
RESOURCE_COLOR = 255
COLOR_OFFSET = 10  # keeps entities with low trait values from vanishing into black
COLOR_SCALE = 225  # nominal maximum of a trait, used to normalise brain inputs

N_NEIGHBORS = 3
N_RESOURCES = 3

Pos = tuple[int, int]


class Simulation:
    def __init__(self, sim_cfg: SimConfig, ent_cfg: EntityConfig, seed: int | None = None):
        self.cfg = sim_cfg
        self.ent_cfg = ent_cfg
        self.rng = np.random.default_rng(seed)

        self.entities: dict[int, Entity] = {}
        self.resources: dict[Pos, float] = {}
        self.frames: list[np.ndarray] = []
        self.population: list[int] = []  # population at the start of each tick
        self.tick = 0
        self._next_id = 0

        self.brain_sizes = (len(INPUTS), *sim_cfg.hidden_layers, len(OUTPUTS))
        self._input_scale = self._make_input_scale()

        n = sim_cfg.initial_entities
        if n > sim_cfg.width * sim_cfg.height:
            raise ValueError(f"{n} entities do not fit on a {sim_cfg.width}x{sim_cfg.height} grid")
        for x, y in self._free_cells(n):
            entity = Entity.founder(self._new_id(), x, y, self.brain_sizes, ent_cfg, self.rng)
            self.entities[entity.id] = entity

    # ------------------------------------------------------------------ running

    def run(self, iterations: int | None = None, log_every: int = 10) -> None:
        iterations = self.cfg.iterations if iterations is None else iterations
        for _ in range(iterations):
            if not self.entities:
                print(f"tick {self.tick}: population died out")
                break
            self.step()
            if log_every and self.tick % log_every == 0:
                print(f"tick {self.tick}: {len(self.entities)} entities, {len(self.resources)} resources")

    def step(self) -> None:
        """Advance the world by one tick."""
        self.population.append(len(self.entities))

        occupants: dict[Pos, list[Entity]] = defaultdict(list)
        for entity in self.entities.values():
            occupants[entity.pos].append(entity)

        # Where entities share a square, a random two of them meet and the rest are crowded out.
        pairs: list[tuple[Entity, Entity]] = []
        for group in occupants.values():
            if len(group) > 1:
                self.rng.shuffle(group)
                pairs.append((group[0], group[1]))
                for crowded in group[2:]:
                    del self.entities[crowded.id]
                del group[2:]

        self._spawn_resources()
        self.frames.append(self.render())

        # Everyone observes the same snapshot of the world, then decides.
        for entity, observation in zip(self.entities.values(), self._observe_all(occupants)):
            entity.decide(observation)

        births = []
        for a, b in pairs:
            play_game(a, b)
            if wants_to_reproduce(a, b):
                births.append(Entity.child(self._new_id(), a, b, self.ent_cfg, self.rng))

        dead = []
        w, h = self.cfg.width, self.cfg.height
        for entity in self.entities.values():
            if self.cfg.wrap_edges:
                entity.x = (entity.x + entity.dx) % w
                entity.y = (entity.y + entity.dy) % h
            else:
                entity.x = min(max(entity.x + entity.dx, 0), w - 1)
                entity.y = min(max(entity.y + entity.dy, 0), h - 1)
            entity.g += self.resources.pop(entity.pos, 0)
            entity.age += 1
            entity.hp -= 1
            if entity.hp <= 0:
                dead.append(entity.id)
        for id in dead:
            del self.entities[id]

        # Newborns appear on random empty squares, as long as there are any.
        for child, (x, y) in zip(births, self._free_cells(len(births))):
            child.x, child.y = x, y
            self.entities[child.id] = child

        self.tick += 1

    # ---------------------------------------------------------------- rendering

    def render(self) -> np.ndarray:
        """The grid as an RGB image: R, G, B of each entity are its three traits."""
        frame = np.full((self.cfg.height, self.cfg.width, 3), BACKGROUND, dtype=np.uint8)
        if self.resources:
            xs, ys = np.array(list(self.resources)).T
            frame[ys, xs] = RESOURCE_COLOR
        if self.entities:
            ents = list(self.entities.values())
            xs = np.array([e.x for e in ents])
            ys = np.array([e.y for e in ents])
            colors = np.array([e.color for e in ents]) + COLOR_OFFSET
            frame[ys, xs] = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
        return frame

    # --------------------------------------------------------------- perception

    def _observe_all(self, occupants: dict[Pos, list[Entity]]) -> list[np.ndarray]:
        """One normalised input vector per entity, in `self.entities` order (see entity.INPUTS).

        On a bounded grid, positions are absolute. On a wrapped grid every cell is
        equivalent, so the entity's own position is withheld (zero) and neighbours and
        resources are given as offsets from it. Absolute coordinates would jump at the
        seam and trap entities flipping back and forth across it.
        """
        ents = list(self.entities.values())
        positions = np.array([e.pos for e in ents])

        # On a wrapped grid, distances are measured around the edges.
        boxsize = (self.cfg.width, self.cfg.height) if self.cfg.wrap_edges else None

        # The nearest occupied square is the entity's own, so neighbours are ranks 2..N+1.
        locs = list(occupants)
        _, nbr_idx = KDTree(locs, boxsize=boxsize).query(positions, k=list(range(2, N_NEIGHBORS + 2)))

        res_locs = list(self.resources)
        if res_locs:
            _, res_idx = KDTree(res_locs, boxsize=boxsize).query(positions, k=list(range(1, N_RESOURCES + 1)))
        else:
            res_idx = np.full((len(ents), N_RESOURCES), 0)

        observations = []
        for entity, nbr_row, res_row in zip(ents, nbr_idx, res_idx):
            nearest_res = [self._sensed(entity, res_locs[i] if i < len(res_locs) else None) for i in res_row]
            nearest_nbr = [self._sensed(entity, locs[i] if i < len(locs) else None) for i in nbr_row]
            own_pos = (0, 0) if self.cfg.wrap_edges else entity.pos

            # Colours of the first few entities found on those neighbouring squares.
            seen = [e.color for i in nbr_row if i < len(locs) for e in occupants[locs[i]]]
            seen = (seen + [(0, 0, 0)] * N_NEIGHBORS)[:N_NEIGHBORS]

            observations.append(
                np.array(
                    [
                        *own_pos,
                        *entity.color,
                        entity.hp,
                        entity.age,
                        entity.coop_rate,
                        *(c for loc in nearest_res for c in loc),
                        *(c for loc in nearest_nbr for c in loc),
                        *(c for color in seen for c in color),
                    ],
                    dtype=float,
                )
                * self._input_scale
            )
        return observations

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
        return np.array(scale)

    # ------------------------------------------------------------------ helpers

    def _sensed(self, entity: Entity, target: Pos | None) -> Pos:
        """How `entity` perceives the location `target` (None if there is nothing to see).

        Bounded grid: absolute coordinates; nothing to see means the grid centre.
        Wrapped grid: the shortest offset to `target`, going around edges if that is
        closer; nothing to see means (0, 0).
        """
        w, h = self.cfg.width, self.cfg.height
        if not self.cfg.wrap_edges:
            return target if target is not None else (w // 2, h // 2)
        if target is None:
            return 0, 0
        dx, dy = target[0] - entity.x, target[1] - entity.y
        return (dx + w // 2) % w - w // 2, (dy + h // 2) % h - h // 2

    def _spawn_resources(self) -> None:
        for cell in self._free_cells(self.cfg.resource_spawn_rate):
            self.resources[cell] = self.cfg.resource_value

    def _free_cells(self, n: int) -> list[Pos]:
        """Up to `n` distinct random cells holding neither an entity nor a resource."""
        if n <= 0:
            return []
        taken = np.zeros((self.cfg.height, self.cfg.width), dtype=bool)
        for x, y in self.resources:
            taken[y, x] = True
        for entity in self.entities.values():
            taken[entity.y, entity.x] = True
        free = np.flatnonzero(~taken)
        picks = self.rng.choice(free, size=min(n, free.size), replace=False)
        return [(int(i % self.cfg.width), int(i // self.cfg.width)) for i in picks]

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1
