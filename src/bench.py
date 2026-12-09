"""Time a simulation tick at increasing population sizes.

    python src/bench.py                 # CPU
    python src/bench.py --gpu           # GPU (needs CuPy)
    python src/bench.py --gpu --render  # include rendering each frame and copying it to the CPU

The grid grows with the population so density stays at the default (750 on 200x150).
"""

import argparse
import math
import time

from config import EntityConfig, SimConfig
from simulation import Simulation

DENSITY = 750 / (200 * 150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--render", action="store_true", help="also render every frame and copy it to the CPU")
    parser.add_argument("--wrap", action="store_true")
    parser.add_argument("--ticks", type=int, default=10)
    parser.add_argument("--sizes", type=int, nargs="+", default=[750, 10_000, 100_000, 1_000_000])
    args = parser.parse_args()

    print(f"{'entities':>10} {'grid':>11} {'setup':>8} {'ms/tick':>9} {'µs/entity':>10}")
    for n in args.sizes:
        h = round(math.sqrt(n / DENSITY * 3 / 4))
        w = round(h * 4 / 3)
        cfg = SimConfig(initial_entities=n, width=w, height=h, wrap_edges=args.wrap)
        t0 = time.perf_counter()
        sim = Simulation(cfg, EntityConfig(), seed=0, gpu=args.gpu)
        on_frame = (lambda frame: None) if args.render else None
        sim.run(2, on_frame=on_frame, log_every=0)  # warm-up (GPU kernels compile on first use)
        sim.be.sync()
        setup = time.perf_counter() - t0

        t0 = time.perf_counter()
        sim.run(args.ticks, on_frame=on_frame, log_every=0)
        sim.be.sync()
        per_tick = (time.perf_counter() - t0) / args.ticks
        avg_pop = sum(sim.population[-args.ticks :]) / args.ticks
        print(f"{n:>10,} {f'{w}x{h}':>11} {setup:>7.1f}s {per_tick * 1000:>9.1f} {per_tick / avg_pop * 1e6:>10.2f}")
        del sim
        if args.gpu:
            import cupy

            cupy.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    main()
