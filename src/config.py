"""Tunable parameters for the world and for the entities living in it.

The economy's values (food, metabolism, ages, inheritance, signal costs, theft,
conflict) come from src/search.py: the best of 240 settings at keeping a stable
population with realistic inequality and signals in use, tested on unseen seeds.
"""

from dataclasses import dataclass


@dataclass
class SimConfig:
    iterations: int = 500
    initial_entities: int = 750
    width: int = 200
    height: int = 150
    wrap_edges: bool = True  # True: the grid is a torus and entities walking off one edge reappear on the other
    hidden_layers: tuple[int, ...] = (11, 7)  # neurons per hidden layer
    meeting_block: int = 3  # entities within the same block of this many squares across can meet

    # Food: the world's income. It sets how many entities can live.
    food_rate: float = 0.0056  # new food per cell per tick
    food_cap: float = 0.10  # no new food once this share of cells hold some
    food_value: float = 50.0  # wealth gained by eating one
    food_spoil: float = 0.031  # chance each uneaten food spoils per tick; stops big stockpiles
    # that let the population overshoot and crash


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

    # Fitness (genetic, 0-1). Fitter entities burn less and live longer.
    fitness_mean: float = 0.5
    fitness_sd: float = 0.15  # spread among founders
    fitness_mutation: float = 0.05  # child = parents' average + N(mutation_bias, this)
    # Most mutations are slightly harmful, which keeps fitness from all piling up at the maximum.
    mutation_bias: float = -0.005
    looks_noise: float = 0.1  # attractiveness = fitness + N(0, this), fixed at birth

    # Survival. Wealth is energy: an entity dies when it reaches 0, or of old age.
    metabolism: float = 0.46  # wealth burned per tick at fitness 0.5 (x1.5 at 0, x0.5 at 1)
    max_age: int = 370  # lifespan at fitness 0.5 (x0.5 at 0, x1.5 at 1)
    founder_wealth: tuple[float, float] = (50, 100)
    wealth_scale: float = 150  # wealth that counts as "rich" for brain inputs and colours

    # Reproduction: needs both partners to accept. Each gives the child this share of its wealth,
    # except a parent who defects in the meeting where the child is conceived: it gives nothing.
    endowment: float = 0.47
    # Reproduction is scarce: a lifetime limit, and a rest between births.
    max_children: int = 4
    birth_cooldown: int = 20
    # Both partners need at least this much wealth. Births continue until typical wealth falls to
    # about this level, so it sets how much surplus the population keeps above subsistence.
    min_breeding_wealth: float = 118

    # Status: what others see of your wealth, bought by spending on display.
    display_cost: float = 0.10  # wealth burned per tick at full display
    status_decay: float = 0.9  # status = recent display spending, fading by this per tick

    # Reputation: what others know of your character, from your record in games.
    reputation_rate: float = 0.2  # how far one game moves reputation toward what you did
    # Covering up: a mask added to the reputation others see.
    cover_cost: float = 0.05  # wealth burned per tick at full cover-up
    cover_gain: float = 0.05  # mask added per tick at full cover-up
    mask_decay: float = 0.95
    exposure: float = 0.5  # share of the mask lost each time you defect

    # The game played on meeting (see interactions.play_games).
    coop_gain_share: float = 0.5  # gain each, when both cooperate, as a share of the cheapest cost
    # of living. Kept below 1 so cooperation alone can't feed anyone and food stays the limit.
    theft: float = 0.04  # share of a cooperator's wealth taken by a partner who defects
    conflict_cost: float = 2.06  # each, when both defect

    @property
    def coop_gain(self) -> float:
        return self.coop_gain_share * 0.5 * self.metabolism  # metabolism at fitness 1 is half the base

    @property
    def max_status(self) -> float:
        """Status of someone always displaying at full cost."""
        return self.display_cost / (1 - self.status_decay)
