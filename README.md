# Power & Greed in Artificial Life
 
## Overview
An artistic exploration of how the complementary forces of trust and exploitation play out in a continuous Darwinian evolution. In this simulation, entities are initialized along a 2D grid with a neural network. Their color is determined in RGB by three factors:
+ R: Sexual Fitness, a value randomly assigned at birth and normally distributed among the population. Analogical to physical attractiveness.
+ G: Economic Fitness, The total of an individual's resources
+ B: Trustworthiness, A metric representing an individuals tendency to cooperate in two-player games with other individuals.

Depending on the composition of their neural network, each individual may have the ability to detect the color of their neighbors -- that is, they will be able to see how physically attractive, economically fit, and trustworthy they are. Based on this information, along with additional information about their position on the grid, their age, and other knowledge, each individual will decide on their action in the next time step. They may move, perhaps closer to a neighbor or resource. If they happen to cohabit a position on the grid with another neighbor, the neighbors may choose to reproduce and spawn a new entity derived from their genetic makeup at a random location on the grid, or engage in a two player game to earn resources. Their performance in this game will influence their color going forward. If they win the game by 'defecting' to the detriment of their neighbor, their resources will increase, but their trustworthiness will decrease. If they choose to cooperate, their trustworthiness will increase.

The goal is to find a meaningful set of parameters and create a simulation that will reach dynamically stable behavior over a long period of time. Ideally, certain 'phenotypes' would emerge the consequences of different 'survival strategies'.

A sample of the simulation is available in the MP4 file

## Running it
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/main.py                      # 100 ticks, saved as 200_150_750_100.mp4
.venv/bin/python src/main.py -n 500 --show        # watch 500 ticks in a window
.venv/bin/python src/main.py -o run.gif --seed 7  # GIFs don't need ffmpeg
.venv/bin/python src/main.py --wrap                # edges wrap around (torus)
```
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
  1. Entities that share a square are paired at random; any beyond two are crowded out and die.
  2. New resources (white squares) spawn on empty cells, and the frame is recorded.
  3. Every entity observes the same snapshot of the world: its own position, traits, hp, age and cooperation rate, plus the positions of its 3 nearest resources and neighbours and the colours of those neighbours. Its brain turns that into four decisions.
  4. Paired entities play a game and may reproduce.
  5. Everyone moves one step, picks up any resource they land on, ages, and loses 1 hp. Entities at 0 hp die.
  6. Newborns are placed on random empty squares.
- `population.py`: the population as one array per trait (entity *i* is index *i* everywhere), and how founders and children are created. A child averages its parents' traits and gets a checkerboard crossover of their brains, plus a small random mutation.
- `brain.py`: the neural networks: sparse random weights, tanh layers, outputs rounded to -1, 0 or 1. All brains run as one batched matrix multiply.
- `knn.py`: exact nearest-neighbour search on the grid (bucketed into blocks), for both CPU and GPU.
- `backend.py`: chooses numpy or CuPy.
- `interactions.py`: the game and the reproduction rule. The game is a prisoner's dilemma played only if neither entity abstains (`coop` = 0). Cooperating raises trustworthiness and defecting lowers it. Reproduction happens if at least one entity wants it (`reproduce` = 1) and neither refuses (-1).
- `render.py`: streams frames to ffmpeg for `.mp4`, or collects them for a `.gif` or a window.
- `bench.py`: the timing script behind the table above.

This simulation took heavy inspiration from David Randal Miller's Bio Simulation, which I found on YouTube a while ago. 

