# Power & Greed in Artificial Life
 
## Overview
An exploration of how three forces decide who survives and who reproduces: **natural fitness**, **wealth and status**, and **character**. Entities with small neural-network brains live on a 2D grid. They forage, meet, play a trust game, choose mates and pass on their genes.

Each force is modelled as a **real trait** and the **signal** others see. The interesting dynamics live in the gap between the two:

| | Real trait | What others see | Inherited by | Costs |
|---|---|---|---|---|
| **Fitness** | genetic; lowers the cost of living, lengthens life | **attractiveness**: fitness plus noise | genes (average of parents, mostly harmful mutation) | nothing |
| **Wealth** | energy; an entity dies when it runs out | **status**: recent spending on display | a share of each parent's wealth | display burns wealth |
| **Character** | the brain's actual choices in the trust game | **reputation**: its record, plus any cover-up | the brain (crossover of parents) | covering up burns wealth; defecting exposes it |

When two entities meet, they see each other's signals. Each decides whether to cooperate, abstain or defect, and whether to accept the other as a mate. A child needs both to accept and both to have enough wealth, and each parent gives it a share of their wealth.

**The measure:** across all meetings, how strongly each real trait and each signal predicts being accepted as a mate. Mate choice sees only signals, so a real trait counts only as far as its signal carries it. The charts show this, the averages of each trait, inequality and spending over time.

Colours on the grid: by default R = attractiveness, G = status, B = shown reputation. With `--view truth`: R = fitness, G = wealth, B = character.

### Current findings
- The tuned economy (from `src/search.py`, below) holds a stable population for 5,000+ ticks on unseen seeds, with a wealth Gini around 0.3 and signals in use.
- No strong mate preferences have evolved yet. Within any 100-tick window, every trait's effect on being accepted is under 0.1 (Cohen's d), and about 90% of meetings end in acceptance. Mating is close to unlimited, so choosiness has little payoff. Making reproduction scarcer, and running far more generations on the GPU, are the next experiments.

## Running it
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/main.py                      # 100 ticks, saved as 200_150_750_100.mp4
.venv/bin/python src/main.py -n 500 --show        # watch 500 ticks in a window
.venv/bin/python src/main.py -o run.gif --seed 7  # GIFs don't need ffmpeg
.venv/bin/python src/main.py --view truth          # colour by real traits instead of signals
.venv/bin/python src/main.py --no-wrap             # bounded grid (edges wrap by default)
```
Each run also writes `<name>_stats.csv` and `<name>_stats.png` (charts over time) and prints the mate-choice summary.

### Tuning the economy
```bash
.venv/bin/python src/search.py --workers 8 --out runs/search.jsonl
.venv/bin/python src/main.py --params runs/best.json
```
`search.py` tries random settings of 12 economic parameters, then refines around the best. Each setting runs on 3 seeds and is scored only on whether the world is livable: it survives without exploding, its population stays steady, wealth inequality is realistic (Gini 0.3–0.6), and signals get used. It is deliberately not scored on which trait wins mate choice, since that's the result under study. The defaults in `src/config.py` are the best of 240 settings.
Saving `.mp4` needs `ffmpeg` on your PATH. Run `src/main.py --help` for all options; the remaining parameters are in `src/config.py`.

### On an NVIDIA GPU
```bash
.venv/bin/pip install -r requirements-gpu.txt     # CuPy + CUDA libraries
.venv/bin/python src/main.py --gpu --size 7300 5480 -e 1000000 -o big.mp4
.venv/bin/python src/bench.py --gpu               # time a tick at 750 to 1M entities
```
The same code runs on numpy (CPU) or CuPy (GPU). A given seed is reproducible on one device, but CPU and GPU draw different random numbers, so their runs differ.

Tests: `.venv/bin/pip install pytest && .venv/bin/python -m pytest tests`

## Performance
Milliseconds per tick, with the grid sized to keep the default density (750 entities on 200x150). Measured on a 32-thread CPU and an RTX 5070 Ti (16 GB):

| Entities | Grid | Original loop | Vectorised, CPU | Vectorised, GPU |
|---:|---:|---:|---:|---:|
| 750 | 200x150 | 9 | 3 | 10 |
| 10,000 | 731x548 | 129 | 31 | 10 |
| 100,000 | 2309x1732 | 1,420 | 375 | 13 |
| 1,000,000 | 7303x5477 | ~14,000 (est.) | 4,000 | 89 |
| 4,000,000 | 14605x10954 | | | 375 |

On the GPU, about half of each tick is the nearest-neighbour search. A small run is faster on the CPU, because the GPU has a fixed cost per operation. Brain weights take about 1.7 KB per entity, so 16 GB of GPU memory holds about 4 million entities.

## Code Walkthrough
- `config.py`: every tunable parameter, for the world (`SimConfig`) and for entities (`EntityConfig`).
- `simulation.py`: the world. Each tick (`Simulation.step`):
  1. More than two entities on one square: the extras are crowded out and die. Entities in the same 3×3 block are paired off at random to meet (not the same partner twice in a row).
  2. Food spawns on empty cells, uneaten food may spoil, and the frame is recorded.
  3. Every entity observes the same snapshot: its own wealth, age, signals, reputation and mask; its partner's signals; and the positions of its 3 nearest food items and neighbours, with those neighbours' signals. Its brain turns that into six decisions: step x, step y, cooperate, accept a mate, display, cover up.
  4. Pairs play the trust game; pairs who both accept, and both have enough wealth, have a child.
  5. Display and cover-up spending is paid, everyone moves one step, eats any food it lands on, and pays its cost of living. Entities out of wealth or past their lifespan die.
  6. Newborns are placed on random empty squares.
- `population.py`: the population as one array per attribute (entity *i* is index *i* everywhere), its brain inputs and outputs, and how founders and children are created.
- `brain.py`: the neural networks: sparse random weights, tanh layers, outputs rounded to -1, 0 or 1. All brains run as one batched matrix multiply.
- `knn.py`: exact nearest-neighbour search on the grid (bucketed into blocks), for both CPU and GPU.
- `backend.py`: chooses numpy or CuPy.
- `interactions.py`: the trust game and mate choice. If neither abstains, mutual cooperation gives each a small gain (less than the cost of living, so food stays the world's limit), defecting on a cooperator steals a share of its wealth, and mutual defection costs both. Mating needs both to accept.
- `stats.py`: per-tick statistics, the mate-choice measure and the charts.
- `search.py`: the parameter search.
- `render.py`: streams frames to ffmpeg for `.mp4`, or collects them for a `.gif` or a window.
- `bench.py`: the timing script behind the table above.

This simulation took heavy inspiration from David Randal Miller's Bio Simulation, which I found on YouTube a while ago. 

