"""Run the simulation and save or show the result.

    python src/main.py                      # 100 ticks, saved as 200_150_750_100.mp4
    python src/main.py -n 500 --show        # watch 500 ticks
    python src/main.py -o run.gif --seed 7  # no ffmpeg needed for GIFs
    python src/main.py --gpu --size 4000 3000 -e 300000 -o big.mp4
"""

import argparse
import time

from config import EntityConfig, SimConfig
from render import open_output
from simulation import Simulation


def parse_args() -> argparse.Namespace:
    defaults = SimConfig()
    parser = argparse.ArgumentParser(description="Power & Greed in Artificial Life")
    parser.add_argument("-n", "--iterations", type=int, default=defaults.iterations)
    parser.add_argument("-e", "--entities", type=int, default=defaults.initial_entities)
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), default=(defaults.width, defaults.height))
    parser.add_argument("--wrap", action="store_true", help="wrap the grid edges around (torus)")
    parser.add_argument("--gpu", action="store_true", help="run on an NVIDIA GPU (needs CuPy)")
    parser.add_argument("--seed", type=int, default=123, help="random seed (default: 123)")
    parser.add_argument("-o", "--output", help="animation file to write (.mp4 or .gif)")
    parser.add_argument("--show", action="store_true", help="open the animation in a window")
    parser.add_argument("--no-video", action="store_true", help="just run, recording nothing")
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    width, height = args.size
    sim_cfg = SimConfig(
        iterations=args.iterations,
        initial_entities=args.entities,
        width=width,
        height=height,
        wrap_edges=args.wrap,
    )

    output = args.output
    if output is None and not args.show and not args.no_video:
        output = f"{width}_{height}_{args.entities}_{args.iterations}.mp4"
    sink = open_output(output, args.show, width, height, args.fps)

    sim = Simulation(sim_cfg, EntityConfig(), seed=args.seed, gpu=args.gpu)
    start = time.perf_counter()
    sim.run(on_frame=sink)
    elapsed = time.perf_counter() - start
    print(f"{sim.tick} ticks in {elapsed:.1f}s ({1000 * elapsed / max(sim.tick, 1):.1f} ms/tick)")
    if sink is not None:
        sink.close()


if __name__ == "__main__":
    main()
