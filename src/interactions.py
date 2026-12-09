"""What happens when two entities land on the same square, for every pair at once."""

from backend import Backend
from population import Population

COOPERATE, ABSTAIN, DEFECT = 1, 0, -1
REPRODUCE, INDIFFERENT, REFUSE = 1, 0, -1

# Prisoner's dilemma payoffs, keyed by (a's choice, b's choice).
PAYOFFS = {
    (COOPERATE, COOPERATE): (7, 7),
    (COOPERATE, DEFECT): (0, 10),
    (DEFECT, COOPERATE): (10, 0),
    (DEFECT, DEFECT): (0, 0),
}


def play_games(pop: Population, a, b, be: Backend) -> None:
    """Each pair (a[i], b[i]) plays one round unless either abstains.

    Payoffs add to wealth (G). Cooperating raises trustworthiness (B) by 1,
    defecting lowers it by 1. Every entity is in at most one pair.
    """
    xp = be.xp
    # payoff_table[mine + 1, theirs + 1] is my payoff; zero if anyone abstains.
    table = [[0.0] * 3 for _ in range(3)]
    for (mine, theirs), (payoff, _) in PAYOFFS.items():
        table[mine + 1][theirs + 1] = payoff
    table = xp.asarray(table, dtype=xp.float32)

    ca, cb = pop.coop[a].astype(xp.int64), pop.coop[b].astype(xp.int64)
    played = (ca != ABSTAIN) & (cb != ABSTAIN)
    for me, mine, theirs in ((a, ca, cb), (b, cb, ca)):
        pop.g[me] += table[mine + 1, theirs + 1]
        pop.b[me] += xp.where(played, mine, 0).astype(xp.float32)
        pop.num_coop[me] += (played & (mine == COOPERATE)).astype(xp.int32)
        pop.num_def[me] += (played & (mine == DEFECT)).astype(xp.int32)


def wants_to_reproduce(choice_a, choice_b):
    """At least one wants to reproduce and neither refuses."""
    return (choice_a != REFUSE) & (choice_b != REFUSE) & ((choice_a == REPRODUCE) | (choice_b == REPRODUCE))
