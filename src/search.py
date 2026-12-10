"""Search the economy's parameters for a livable world.

    python src/search.py --workers 8 --out search.jsonl

Random search, then rounds of refinement around the best settings found. Each
setting runs on several seeds and is scored only on whether the world is
livable, never on which trait wins mate choice (that is what we want to study):

    survival    the population lasts the whole run, without exploding
    stability   small swings in population size after a burn-in period
    inequality  wealth Gini in a realistic band (0.3-0.6)
    signals     some entities spend on status and on covering up
    size        enough entities for the statistics to mean something

The score multiplies these (each 0-1), so a world must do well on all of them.
Results are appended to the output file as they finish; rerunning resumes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields

# name: (which config, low, high, log scale)
SPACE = {
    "food_rate": ("sim", 0.0005, 0.006, True),
    "food_value": ("sim", 8, 50, True),
    "food_spoil": ("sim", 0.0, 0.05, False),
    "food_cap": ("sim", 0.01, 0.2, True),
    "metabolism": ("ent", 0.2, 1.2, True),
    "max_age": ("ent", 60, 400, True),
    "endowment": ("ent", 0.05, 0.5, False),
    "min_breeding_wealth": ("ent", 0, 150, False),
    "display_cost": ("ent", 0.05, 1.5, True),
    "cover_cost": ("ent", 0.05, 1.5, True),
    "theft": ("ent", 0.02, 0.5, True),
    "conflict_cost": ("ent", 0.2, 8, True),
}
GINI_BAND = (0.3, 0.6)
MIN_SPENDING = 0.05  # share of entities spending on a signal that counts as "in use"
MIN_POPULATION = 300


def evaluate(params: dict, seeds: list[int], ticks: int, burn_in: int, max_seconds: float) -> dict:
    """Run `params` on each seed and score it (see module docstring)."""
    from config import EntityConfig, SimConfig
    from simulation import Simulation

    sim_kw = {k: v for k, v in params.items() if SPACE[k][0] == "sim"}
    ent_kw = {k: v for k, v in params.items() if SPACE[k][0] == "ent"}
    ent_kw = {k: (int(round(v)) if k == "max_age" else v) for k, v in ent_kw.items()}
    runs = []
    for seed in seeds:
        sim = Simulation(SimConfig(**sim_kw), EntityConfig(**ent_kw), seed=seed)
        limit = 0.3 * sim.cfg.width * sim.cfg.height
        start, ended = time.perf_counter(), "ok"
        while sim.tick < ticks:
            if not len(sim.pop):
                ended = "extinct"
                break
            if len(sim.pop) > limit:
                ended = "exploded"
                break
            if time.perf_counter() - start > max_seconds:
                ended = "too slow"
                break
            sim.step()
        runs.append(_score_run(sim.stats.rows, ended, ticks, burn_in))
    score = sum(r["score"] for r in runs) / len(runs)
    return {"params": params, "score": score, "runs": runs}


def _score_run(rows: list[dict], ended: str, ticks: int, burn_in: int) -> dict:
    window = rows[burn_in:]
    out = {"ended": ended, "ticks": len(rows)}
    if ended != "ok" or not window:
        out.update(score=0.0, survival=len(rows) / ticks)
        return out
    pop = [r["population"] for r in window]
    mean = sum(pop) / len(pop)
    cv = math.sqrt(sum((p - mean) ** 2 for p in pop) / len(pop)) / mean
    gini = sum(r["gini"] for r in window) / len(window)
    displaying = sum(r["displaying"] for r in window) / len(window)
    covering = sum(r["covering"] for r in window) / len(window)
    lo, hi = GINI_BAND
    parts = {
        "stability": 1 / (1 + 2 * cv),
        "inequality": math.exp(-max(lo - gini, gini - hi, 0) / 0.1),
        "signals": math.sqrt(min(1, displaying / MIN_SPENDING) * min(1, covering / MIN_SPENDING)),
        "size": min(1.0, mean / MIN_POPULATION),
    }
    out.update(parts, mean_population=mean, cv=cv, gini=gini, displaying=displaying, covering=covering)
    out["score"] = math.prod(parts.values())
    return out


# ------------------------------------------------------------------- sampling


def _to_unit(params: dict) -> dict:
    unit = {}
    for k, (_, lo, hi, log) in SPACE.items():
        v = params[k]
        unit[k] = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log else (v - lo) / (hi - lo)
    return unit


def _from_unit(unit: dict) -> dict:
    params = {}
    for k, (_, lo, hi, log) in SPACE.items():
        u = min(1.0, max(0.0, unit[k]))
        params[k] = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if log else lo + u * (hi - lo)
        params[k] = round(params[k], 5)
    return params


def _defaults() -> dict:
    from config import EntityConfig, SimConfig

    values = {f.name: getattr(SimConfig(), f.name) for f in fields(SimConfig)}
    values |= {f.name: getattr(EntityConfig(), f.name) for f in fields(EntityConfig)}
    return {k: float(values[k]) for k in SPACE}


def _worker_init() -> None:
    os.nice(19)  # lowest priority: anything else on the machine goes first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--random", type=int, default=120, help="random settings to try first")
    parser.add_argument("--rounds", type=int, default=3, help="refinement rounds after that")
    parser.add_argument("--per-round", type=int, default=40)
    parser.add_argument("--ticks", type=int, default=1500)
    parser.add_argument("--burn-in", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=240, help="per seed; slower runs score 0")
    parser.add_argument("--out", default="search.jsonl")
    args = parser.parse_args()

    done = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = [json.loads(line) for line in f if line.strip()]
        print(f"resuming: {len(done)} settings already scored")
    rng = random.Random(len(done))
    seeds = list(range(1, args.seeds + 1))

    def run_batch(batch: list[dict], label: str) -> None:
        with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool, open(args.out, "a") as out:
            jobs = [pool.submit(evaluate, p, seeds, args.ticks, args.burn_in, args.max_seconds) for p in batch]
            for i, job in enumerate(as_completed(jobs), 1):
                result = job.result()
                done.append(result)
                out.write(json.dumps(result) + "\n")
                out.flush()
                best = max(r["score"] for r in done)
                endings = ",".join(r["ended"] for r in result["runs"])
                print(f"[{label} {i}/{len(batch)}] score {result['score']:.3f} ({endings})  best so far {best:.3f}")

    remaining = args.random - min(len(done), args.random)
    if remaining:
        batch = [_defaults()] if not done else []
        batch += [_from_unit({k: rng.random() for k in SPACE}) for _ in range(remaining - len(batch))]
        run_batch(batch, "random")

    for r in range(args.rounds):
        top = sorted(done, key=lambda d: -d["score"])[:8]
        sigma = 0.15 / (r + 1)  # narrower each round
        batch = []
        for i in range(args.per_round):
            parent = _to_unit(top[i % len(top)]["params"])
            batch.append(_from_unit({k: v + rng.gauss(0, sigma) for k, v in parent.items()}))
        run_batch(batch, f"refine {r + 1}")

    best = max(done, key=lambda d: d["score"])
    print("\nbest score", round(best["score"], 3))
    print(json.dumps(best["params"], indent=2))
    for run in best["runs"]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in run.items()})


if __name__ == "__main__":
    main()
