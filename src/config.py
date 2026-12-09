"""Tunable parameters for the world and for the entities living in it."""

from dataclasses import dataclass


@dataclass
class SimConfig:
    iterations: int = 100
    initial_entities: int = 750
    width: int = 200
    height: int = 150
    wrap_edges: bool = False  # True: the grid is a torus and entities walking off one edge reappear on the other
    resource_spawn_rate: int = 3  # resources added per tick
    resource_value: float = 8  # wealth (G) gained by picking one up
    hidden_layers: tuple[int, ...] = (11, 7)  # neurons per hidden layer


@dataclass
class EntityConfig:
    # Brain initialisation
    p_edge: float = 0.4  # chance that any given weight is non-zero
    p_neg_weight: float = 0.5  # chance that a non-zero weight is negative
    max_weight: float = 4.0  # weights are drawn from [-max_weight, max_weight]

    # Inheritance: each child weight is nudged by N(0, mutation_scale)
    # with probability mutation_rate. Set mutation_rate to 0 for pure crossover.
    mutation_rate: float = 0.01
    mutation_scale: float = 0.5

    # Lifespan
    max_age: int = 100  # also used to normalise the hp/age brain inputs
    max_hp: int = 100

    # Initial traits of the founding population (inclusive ranges)
    r_range: tuple[float, float] = (10, 90)  # sexual fitness, ~normal
    g_range: tuple[int, int] = (10, 36)  # economic fitness, uniform
    b_range: tuple[float, float] = (0, 100)  # trustworthiness, ~normal
