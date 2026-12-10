"""What happens when two entities meet on the same square, for every pair at once."""

from backend import Backend
from config import EntityConfig
from population import Population

COOPERATE, ABSTAIN, DEFECT = 1, 0, -1
ACCEPT = 1


def play_games(pop: Population, a, b, cfg: EntityConfig, be: Backend) -> None:
    """Each pair (a[i], b[i]) plays one round unless either abstains.

    Both cooperate: each gains `coop_gain` (less than the cheapest cost of living,
    so cooperation alone can't feed anyone). One defects on a cooperator: it steals
    `theft` of the victim's wealth. Both defect: each loses `conflict_cost`.

    Each player's reputation moves toward what it did (1 for cooperating, 0 for
    defecting), and defecting strips part of any mask. Every entity is in at most
    one pair.
    """
    xp = be.xp
    coop = pop.decision("coop")
    ca, cb = coop[a].astype(xp.int64), coop[b].astype(xp.int64)
    played = (ca != ABSTAIN) & (cb != ABSTAIN)

    # Wealth changes, worked out before anything is applied.
    both_coop = played & (ca == COOPERATE) & (cb == COOPERATE)
    both_defect = played & (ca == DEFECT) & (cb == DEFECT)
    a_robs = played & (ca == DEFECT) & (cb == COOPERATE)
    b_robs = played & (cb == DEFECT) & (ca == COOPERATE)
    stolen_from_b = xp.where(a_robs, cfg.theft * pop.wealth[b], 0)
    stolen_from_a = xp.where(b_robs, cfg.theft * pop.wealth[a], 0)
    common = xp.where(both_coop, cfg.coop_gain, 0) - xp.where(both_defect, cfg.conflict_cost, 0)
    pop.wealth[a] += common + stolen_from_b - stolen_from_a
    pop.wealth[b] += common + stolen_from_a - stolen_from_b

    for me, mine in ((a, ca), (b, cb)):
        cooperated, defected = played & (mine == COOPERATE), played & (mine == DEFECT)
        target = cooperated.astype(xp.float32)
        pop.reputation[me] += xp.where(played, cfg.reputation_rate * (target - pop.reputation[me]), 0)
        pop.mask[me] *= xp.where(defected, 1 - cfg.exposure, 1).astype(xp.float32)
        pop.num_coop[me] += cooperated.astype(xp.int32)
        pop.num_def[me] += defected.astype(xp.int32)


def choose_mates(pop: Population, a, b):
    """Pairs where both accept each other."""
    mate = pop.decision("mate")
    return (mate[a] == ACCEPT) & (mate[b] == ACCEPT)
