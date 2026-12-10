"""Run the simulation and save or show the result.

    python src/main.py                      # 100 ticks, saved as 200_150_750_100.mp4
    python src/main.py -n 500 --show        # watch 500 ticks
    python src/main.py -o run.gif --seed 7  # no ffmpeg needed for GIFs
    python src/main.py --gpu --size 4000 3000 -e 300000 -o big.mp4
    python src/main.py --params best.json --view truth   # tuned economy, real traits as colours

Besides the video, writes <name>_stats.csv and <name>_stats.png (charts over time) and
prints who gets chosen as a mate.
"""

import argparse
import json
import os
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
    parser.add_argument("--no-wrap", action="store_true", help="bounded grid instead of wrapping edges (torus)")
    parser.add_argument("--gpu", action="store_true", help="run on an NVIDIA GPU (needs CuPy)")
    parser.add_argument("--seed", type=int, default=123, help="random seed (default: 123)")
    parser.add_argument("-o", "--output", help="animation file to write (.mp4 or .gif)")
    parser.add_argument("--show", action="store_true", help="open the animation in a window")
    parser.add_argument("--no-video", action="store_true", help="just run, recording nothing")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--view", choices=("signals", "truth"), default="signals",
        help="colour entities by what others see (attractiveness, status, reputation) or by the "
        "real traits (fitness, wealth, character)",
    )
    parser.add_argument("--params", help="JSON file of parameter overrides, e.g. the best from search.py")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    width, height = args.size
    overrides = load_overrides(args.params)
    sim_cfg = SimConfig(
        iterations=args.iterations,
        initial_entities=args.entities,
        width=width,
        height=height,
        wrap_edges=not args.no_wrap,
        **{k: v for k, v in overrides.items() if k in SimConfig.__dataclass_fields__},
    )
    ent_cfg = EntityConfig(**{k: v for k, v in overrides.items() if k in EntityConfig.__dataclass_fields__})

    output = args.output
    if output is None and not args.show and not args.no_video:
        output = f"{width}_{height}_{args.entities}_{args.iterations}.mp4"
    sink = open_output(output, args.show, width, height, args.fps)

    sim = Simulation(sim_cfg, ent_cfg, seed=args.seed, gpu=args.gpu, view=args.view)
    start = time.perf_counter()
    sim.run(on_frame=sink)
    elapsed = time.perf_counter() - start
    print(f"{sim.tick} ticks in {elapsed:.1f}s ({1000 * elapsed / max(sim.tick, 1):.1f} ms/tick)")
    if sink is not None:
        sink.close()

    stem = os.path.splitext(output)[0] if output else f"run_seed{args.seed}"
    sim.stats.to_csv(f"{stem}_stats.csv")
    sim.stats.plot(f"{stem}_stats.png")
    print(f"saved {stem}_stats.csv and {stem}_stats.png\n")
    print(sim.stats.summary())


def load_overrides(path: str | None) -> dict:
    """Parameter values from a JSON file: either {"name": value} or a search.py result line."""
    if not path:
        return {}
    with open(path) as f:
        data = json.load(f)
    params = data.get("params", data)
    unknown = set(params) - set(SimConfig.__dataclass_fields__) - set(EntityConfig.__dataclass_fields__)
    if unknown:
        raise SystemExit(f"unknown parameters in {path}: {', '.join(sorted(unknown))}")
    return {k: (int(round(v)) if k == "max_age" else v) for k, v in params.items()}


if __name__ == "__main__":
    main()
