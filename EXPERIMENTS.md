# Experiment log

What was tried, why, and what happened, in order. Numbers come from runs on the
default 200x150 wrapped grid unless stated otherwise. Raw outputs live in `runs/`
(not committed); anything worth keeping is summarised here.

**The question:** how much do natural fitness, wealth and character, and the
signals others see of them (attractiveness, status, reputation), decide who gets
to reproduce? And can entities profit by covering up bad character?

---

## E0 · The original model (Jan 2024 code, refactored Dec 2026)
- **Setup:** traits R/G/B on one number each; health fixed at birth; wealth never helps survival.
- **Result:** population peaks around 800, then dies out by tick ~300 on every seed. Wealth has no effect on survival, so nothing ties economics to evolution.
- **Conclusion:** the model needs an economy where wealth is survival.

## E1 · Real traits vs signals, first economy (commits 800e229 and before)
- **Change:** each attribute split into a real trait and the signal others see (see README). Wealth is energy; children are endowed by both parents; mating needs both to accept; entities see their partner's signals.
- **Result, hand-tuned:** knife-edge between extinction and explosion.
  - Games created wealth from nothing (mutual cooperation paid +7 a meeting), so denser populations got richer: explosions to 30,000+.
  - With that removed, almost every setting died out: entities met too rarely (exact same square only, ~1% per tick), and breeding killed parents.
- **Fixes:** mutual-cooperation gain capped below the cheapest cost of living; meetings within 3x3 blocks; no repeat meeting with the last partner; minimum wealth to breed; food spoils (damps boom and bust); slightly harmful mutation bias on fitness.

## E2 · Parameter search for a livable world
- **Method:** `src/search.py`, 120 random settings of 12 economic parameters, then 3 rounds of refinement (240 total), 3 seeds x 1,500 ticks each. Scored only on livability: survives without exploding, steady population, wealth Gini 0.3-0.6, signals in use. Never scored on mate-choice outcomes.
- **Result:** 94% of random settings went extinct. Best (now the defaults): about 5,200 entities, population swings of 1%, Gini 0.33, about 40% spending on each signal.
- **Held-out check** (seeds 11-13, 5,000 ticks): all survived. Population drifts up to 6,500-12,800 as signal spending is evolved away.
- **Mate choice:** no real preferences. Within any 100-tick window, every trait's effect on being accepted is under 0.1 (Cohen's d); about 90% of meetings end in acceptance. Signals fade because they cost wealth and win nothing. Fitness drifts down from 0.5 to 0.4 (mutation load beats weak selection while food is plentiful).
- **Measurement lesson:** pooling a whole run gave false effects of -0.3 to -0.8 (Simpson's paradox: traits drift while acceptance rates change). Effects are now measured within 100-tick windows.
- **Diagnosis:** nothing gives entities a reason to be choosy. Mating is nearly unlimited, so rejecting anyone costs a child now, while choosing well pays only slowly, through the children.

## E3 · Scarce reproduction, deadbeat parents
- **Change:**
  - Each entity can have at most `max_children` in its life, with a `birth_cooldown` between births. A wasted chance now costs something.
  - A parent who defects in the meeting where the child is conceived contributes nothing to its endowment: the other parent pays alone. Mating with a cheat now has a direct cost, and cheats gain by hiding their record.
  - New measure: **lifetime reproductive success**. When an entity dies, its number of children is correlated with its lifetime traits, within windows of deaths. This answers "who gets to reproduce" directly.
- **Defaults:** `max_children` 4, `birth_cooldown` 20; everything else as in E2.
- **Runs:** seeds 1-3, 20,000 ticks each (about 10 minutes each on one CPU core). All survived, with 4,000-7,000 entities. Each death leaves 2.0 children on average.
- **Who has children** (correlation of lifetime children with lifetime traits, within 200-tick windows of deaths, averaged over the second half):

  | | seed 1 | seed 2 | seed 3 |
  |---|---|---|---|
  | wealth | **+0.62** | **+0.59** | **+0.60** |
  | status | +0.07 | -0.06 | -0.01 |
  | fitness | +0.09 | +0.09 | +0.08 |
  | attractiveness | +0.05 | +0.05 | +0.04 |
  | character | -0.03 | -0.08 | -0.11 |
  | reputation | -0.09 | +0.05 | -0.19 |
  | mask | +0.00 | +0.19 | +0.02 |

- **Mate choice** (Cohen's d, accepted minus rejected, same averaging): acceptance 78-94%. The seeds diverge:
  - seed 1: cheats get accepted more (character -0.36, reputation -0.27);
  - seed 2: nothing;
  - seed 3: status starts to pay (+0.22).
- **Over time:** cheating spreads in all three worlds (share of games played honestly 0.5 -> about 0.2); fitness falls from 0.5 to 0.19-0.33 even though it is weakly selected for.
- **The worlds split on covering up** (found when charting all three seeds; first reading was seed 1 only):
  - Seeds 1 and 3: cover-ups die out by tick ~10,000 (1-2% still buying).
  - Seed 2: cover-ups take over. 67% buy one; honest play is 27%, yet reputation reads 0.78. A world of cheats who look honest. Here mask correlates +0.19 with children.
  - Charts: `runs/chart_con_artists.png`, `runs/chart_over_time.png`, `runs/chart_who_reproduces.png`, `runs/chart_children.png`.
- **Entity by entity** (seed 1, 116,957 deaths in ticks 4,000-8,000): 22% die childless, 27% reach the limit of 4. The poorest tenth by lifetime wealth average 0.3 children, the richest tenth 3.4. Fitness and attractiveness move it only from 1.8-1.9 to 2.1-2.2 (bottom to top tenth).
- **Reading it:**
  - **Wealth is by far the strongest predictor of who reproduces** (r of about 0.6, on every seed). Part of this is mechanical: breeding needs at least 118 wealth, and living longer both adds wealth and adds chances to breed. It shows the economy is now the main gate to reproduction, not that anyone chooses the rich.
  - **Cheating spreads and slightly increases reproduction.** The deadbeat-parent rule lets cheats breed without paying, and nothing catches up with them.
  - **Covering up is bistable.** Where few cover up, reputations are honest-ish and buying one isn't worth it, so it dies out. Where many do, it becomes the norm and pays. Which way a world goes is luck in the first ~5,000 ticks.
  - **Measurement note:** reputation starts at a neutral 0.5 and updates slowly, so even without cover-ups the average shown reputation sits about 0.2 above real character.
  - **Seed 1's apparent "preference for cheats" may not be a preference.** Neighbours tend to be relatives, so cheat families meet and accept each other. The measure can't yet separate who you are from who you meet.
  - **Fitness decay:** the harmful-mutation bias (-0.005 a generation) beats selection (r of +0.09). Fitness needs a stronger payoff, or a weaker bias, before attractiveness can mean anything.
- **Next:** make reproduction compete for something other than raw wealth, give fitness a real payoff, make covering up worthwhile (cheats are punished when caught), and separate preference from spatial assortment (compare against random pairing).
