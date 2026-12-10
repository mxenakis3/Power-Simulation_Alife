"""Per-tick statistics, and the measure of who gets to reproduce.

Mate choice is measured over meetings: for each trait, the standardised
difference (Cohen's d) between entities their partner accepted as a mate and
entities their partner rejected. Partners decide only from what they can see
(attractiveness, status, shown reputation), so a real trait (fitness, wealth,
character) scores only as far as those signals carry it. Positive means the
trait got an entity chosen; 0 means it made no difference.
"""

from __future__ import annotations

import csv

import numpy as np

from population import TRAITS

MIN_CASES = 30  # fewer accepted (or rejected) entities than this in a window: no estimate


class Stats:
    def __init__(self):
        self.rows: list[dict] = []
        # Running sums over the whole run for the mate-choice measure, per group (mated, not).
        self._n = np.zeros((2, len(TRAITS)))
        self._sum = np.zeros((2, len(TRAITS)))
        self._sumsq = np.zeros((2, len(TRAITS)))

    def record(self, tick, population, births, food, means, met_traits, met_mated, gini, displaying, covering) -> None:
        row = {"tick": tick, "population": population, "births": births, "food": food,
               "gini": gini, "displaying": displaying, "covering": covering}  # fmt: skip
        for name, value in zip(TRAITS, means if means is not None else [np.nan] * len(TRAITS)):
            row[f"mean_{name}"] = float(value)
        row["met"] = len(met_mated)
        row["accepted"] = int(met_mated.sum())

        n, s, ss = _group_sums(met_traits, met_mated)
        self._n += n
        self._sum += s
        self._sumsq += ss
        for i, name in enumerate(TRAITS):
            for g, group in enumerate(("not", "mated")):
                row[f"{group}_n_{name}"] = n[g, i]
                row[f"{group}_sum_{name}"] = s[g, i]
                row[f"{group}_sumsq_{name}"] = ss[g, i]
        self.rows.append(row)

    def column(self, key: str) -> list:
        return [row[key] for row in self.rows]

    def describe_last(self) -> str:
        r = self.rows[-1]
        return (
            f"tick {r['tick'] + 1}: {r['population']} entities, {r['births']} births, "
            f"fitness {r['mean_fitness']:.2f}, wealth {r['mean_wealth']:.1f}, "
            f"character {r['mean_character']:.2f}, mask {r['mean_mask']:.2f}"
        )

    def mate_choice(self, start: int = 0, stop: int | None = None) -> dict[str, float]:
        """Cohen's d (mated vs not, among those who met) for each trait over ticks [start, stop)."""
        rows = self.rows[start:stop]
        if not rows:
            return {name: np.nan for name in TRAITS}
        n = np.array([[[r[f"{g}_n_{t}"] for t in TRAITS] for g in ("not", "mated")] for r in rows]).sum(0)
        s = np.array([[[r[f"{g}_sum_{t}"] for t in TRAITS] for g in ("not", "mated")] for r in rows]).sum(0)
        ss = np.array([[[r[f"{g}_sumsq_{t}"] for t in TRAITS] for g in ("not", "mated")] for r in rows]).sum(0)
        return dict(zip(TRAITS, _cohens_d(n, s, ss)))

    def mate_choice_overall(self) -> dict[str, float]:
        return dict(zip(TRAITS, _cohens_d(self._n, self._sum, self._sumsq)))

    def summary(self, window: int = 100) -> str:
        """Mate choice averaged over windows in the second half of the run.

        Effects are measured within short windows and then averaged. Pooling the
        whole run instead would mix in trends over time (for example fitness drifting
        while acceptance rates change), which can manufacture effects that no
        individual choice produced.
        """
        series = self.mate_choice_series(window)
        half = len(self.rows) // 2
        with np.errstate(all="ignore"):
            d = {k: float(np.nanmean(v[half:])) if np.isfinite(v[half:]).any() else np.nan for k, v in series.items()}
        met = sum(self.column("met"))
        accepted = sum(self.column("accepted"))
        lines = [
            f"Who gets chosen as a mate, over {met:,} meetings ({accepted / max(met, 1):.0%} accepted).",
            f"Cohen's d, accepted minus rejected, within {window}-tick windows, averaged over the second half:",
            "  (+ = favoured; ~0.2 small, ~0.5 medium, ~0.8 large)",
        ]
        for real, signal in (("fitness", "attractiveness"), ("wealth", "status"), ("character", "reputation")):
            lines.append(f"  {real:>10} {d[real]:+.2f}   {signal:>15} {d[signal]:+.2f}")
        lines.append(f"  {'':>10}         {'mask (cover-up)':>15} {d['mask']:+.2f}")
        return "\n".join(lines)

    def mate_choice_series(self, window: int = 100) -> dict[str, np.ndarray]:
        """Cohen's d per trait over a trailing window of ticks, one value per tick."""
        def stacked(stat):
            return np.array([[[r[f"{g}_{stat}_{t}"] for t in TRAITS] for g in ("not", "mated")] for r in self.rows])

        cumulative = [np.cumsum(stacked(stat), axis=0) for stat in ("n", "sum", "sumsq")]
        windowed = []
        for c in cumulative:
            lagged = np.concatenate([np.zeros((window, *c.shape[1:])), c[:-window]]) if len(c) > window else 0 * c
            windowed.append(c - lagged)
        d = _cohens_d(*windowed)  # (ticks, traits)
        d[windowed[0].min(axis=1) < MIN_CASES] = np.nan  # too few accepted or rejected to say
        return {name: d[:, i] for i, name in enumerate(TRAITS)}

    def plot(self, path: str, window: int = 100) -> None:
        """Save a grid of small charts: the world, real traits, signals, and mate choice over time."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not self.rows:
            return
        ticks = np.array(self.column("tick"))
        real, signal, neutral = "#257de0", "#f47230", "#555555"  # reference palette slots 1-2
        text, subtle, grid = "#191919", "#666666", "#e6e6e6"
        d = self.mate_choice_series(window)

        fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=True)
        fig.patch.set_facecolor("white")

        def panel(ax, title, series, ylim=None, zero=False):
            for label, values, color in series:
                ax.plot(ticks, values, color=color, linewidth=1.6, label=label)
            if len(series) > 1:  # direct labels at the end of each line, plus a legend
                for label, values, color in series:
                    last = values[np.isfinite(values)]
                    if len(last):
                        ax.annotate(label, (ticks[-1], last[-1]), xytext=(4, 0), textcoords="offset points",
                                    fontsize=8, color=text, va="center")  # fmt: skip
                ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=text)
            if zero:
                ax.axhline(0, color=subtle, linewidth=0.8)
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_title(title, fontsize=10, color=text, loc="left")
            ax.grid(True, color=grid, linewidth=0.6)
            ax.tick_params(colors=subtle, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(grid)

        col = lambda key: np.array(self.column(key), dtype=float)  # noqa: E731
        panel(axes[0, 0], "Population", [("population", col("population"), neutral)])
        panel(axes[0, 1], "Wealth inequality (Gini)", [("gini", col("gini"), neutral)], ylim=(0, 1))
        panel(axes[0, 2], "Share spending on status", [("display", col("displaying"), neutral)], ylim=(0, 1))
        panel(axes[0, 3], "Share covering up", [("cover", col("covering"), neutral)], ylim=(0, 1))

        panel(axes[1, 0], "Fitness (real, mean)", [("fitness", col("mean_fitness"), real)], ylim=(0, 1))
        panel(axes[1, 1], "Wealth (real, mean)", [("wealth", col("mean_wealth"), real)])
        panel(axes[1, 2], "Character (real, mean share cooperating)", [("character", col("mean_character"), real)], ylim=(0, 1))
        panel(axes[1, 3], "Mask (cover-up, mean)", [("mask", col("mean_mask"), signal)])

        panel(axes[2, 0], "Attractiveness (signal, mean)", [("attractiveness", col("mean_attractiveness"), signal)], ylim=(0, 1))
        panel(axes[2, 1], "Status (signal, mean)", [("status", col("mean_status"), signal)])
        panel(axes[2, 2], "Shown reputation (signal, mean)", [("reputation", col("mean_reputation"), signal)], ylim=(0, 1))
        axes[2, 3].axis("off")
        axes[2, 3].text(0, 0.5, "Blue: real traits\nOrange: what others see\n\nBottom row: how much each\npredicts being accepted as a\nmate (Cohen's d over the last\n"
                        f"{window} ticks; 0 = no effect,\n0.2 small, 0.5 medium)", fontsize=9, color=subtle, va="center")  # fmt: skip

        for ax, (title, r, sgn) in zip(
            axes[3],
            [("Mate choice: fitness", "fitness", "attractiveness"),
             ("Mate choice: wealth", "wealth", "status"),
             ("Mate choice: character", "character", "reputation")],
        ):  # fmt: skip
            panel(ax, title, [(r, d[r], real), (sgn, d[sgn], signal)], zero=True)
        panel(axes[3, 3], "Mate choice: mask", [("mask", d["mask"], signal)], zero=True)
        for ax in axes[3]:
            ax.set_xlabel("tick", fontsize=8, color=subtle)

        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)

    def to_csv(self, path: str) -> None:
        keys = [k for k in self.rows[0] if "_n_" not in k and "_sum" not in k] if self.rows else []
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)


def _group_sums(traits: np.ndarray, mated: np.ndarray):
    """Per group (not mated, mated) and trait: count, sum and sum of squares, ignoring NaN."""
    n, s, ss = np.zeros((2, traits.shape[1])), np.zeros((2, traits.shape[1])), np.zeros((2, traits.shape[1]))
    for g, rows in enumerate((traits[~mated], traits[mated])):
        valid = ~np.isnan(rows)
        values = np.where(valid, rows, 0).astype(np.float64)
        n[g], s[g], ss[g] = valid.sum(0), values.sum(0), (values**2).sum(0)
    return n, s, ss


def _cohens_d(n, s, ss) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        var = ss / n - mean**2
        # Groups are on the second-to-last axis: (..., [not, mated], traits).
        pooled = np.sqrt((var[..., 0, :] + var[..., 1, :]) / 2)
        return (mean[..., 1, :] - mean[..., 0, :]) / pooled
