"""What happens when two entities land on the same square."""

from entity import Entity

COOPERATE, ABSTAIN, DEFECT = 1, 0, -1
REPRODUCE, INDIFFERENT, REFUSE = 1, 0, -1

# Prisoner's dilemma payoffs, keyed by (a's choice, b's choice).
PAYOFFS = {
    (COOPERATE, COOPERATE): (7, 7),
    (COOPERATE, DEFECT): (0, 10),
    (DEFECT, COOPERATE): (10, 0),
    (DEFECT, DEFECT): (0, 0),
}


def play_game(a: Entity, b: Entity) -> bool:
    """Play one round if neither entity abstains. Returns whether it was played.

    Payoffs add to wealth (G). Cooperating raises trustworthiness (B) by 1,
    defecting lowers it by 1.
    """
    payoffs = PAYOFFS.get((a.coop, b.coop))
    if payoffs is None:
        return False
    for entity, payoff in zip((a, b), payoffs):
        entity.g += payoff
        entity.b += entity.coop
        if entity.coop == COOPERATE:
            entity.num_coop += 1
        else:
            entity.num_def += 1
    return True


def wants_to_reproduce(a: Entity, b: Entity) -> bool:
    """At least one wants to reproduce and neither refuses."""
    return REFUSE not in (a.reproduce, b.reproduce) and REPRODUCE in (a.reproduce, b.reproduce)
