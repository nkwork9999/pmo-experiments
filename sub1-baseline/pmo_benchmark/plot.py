from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import top_k_curve

ROOT = Path(__file__).resolve().parents[1]


def _primary_budget(summaries: pd.DataFrame) -> int:
    budgets = {int(value) for value in summaries["budget"].unique()}
    return 1000 if 1000 in budgets else max(budgets)


def _plot_curves(summaries: pd.DataFrame, out: Path, budget: int) -> None:
    for oracle in sorted(summaries.oracle.unique()):
        subset = summaries[summaries.oracle == oracle]
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for method in sorted(subset.method.unique()):
            curves = []
            for row in subset[subset.method == method].itertuples():
                path = (
                    ROOT
                    / "results"
                    / method
                    / oracle
                    / f"seed{row.seed}"
                    / f"budget{budget}"
                    / "trace.csv"
                )
                curves.append(
                    top_k_curve(pd.read_csv(path).score.tolist(), int(budget))
                )
            values = np.asarray(curves)
            median = np.median(values, axis=0)
            lower = np.percentile(values, 25, axis=0)
            upper = np.percentile(values, 75, axis=0)
            x = np.arange(int(budget) + 1)
            ax.plot(x, median, label=method)
            ax.fill_between(x, lower, upper, alpha=0.18)
        ax.set(
            xlabel="Unique valid oracle calls",
            ylabel="Top-10 mean",
            title=f"{oracle} (budget={budget})",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / f"curve_{oracle}.png", dpi=180)
        plt.close(fig)


def _plot_heatmap(summaries: pd.DataFrame, out: Path, budget: int) -> None:
    pivot = summaries.pivot_table(
        index="method", columns="oracle", values="auc_top10", aggfunc="mean"
    ).sort_index()
    values = pivot.to_numpy(dtype=float)
    fig_width = max(7.5, 1.5 * len(pivot.columns))
    fig_height = max(3.8, 0.7 * len(pivot.index) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(values, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)), labels=pivot.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)), labels=pivot.index)
    ax.set_title(f"Mean normalized AUC Top-10 (budget={budget})")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            if np.isfinite(value):
                ax.text(column, row, f"{value:.3f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="Mean AUC Top-10")
    fig.tight_layout()
    fig.savefig(out / "heatmap.png", dpi=180)
    plt.close(fig)


def main() -> None:
    summaries = pd.read_csv(ROOT / "results" / "summary_all.csv")
    if summaries.empty:
        raise ValueError("results/summary_all.csv contains no runs")
    budget = _primary_budget(summaries)
    summaries = summaries[summaries.budget == budget]
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    _plot_curves(summaries, out, budget)
    _plot_heatmap(summaries, out, budget)


if __name__ == "__main__":
    main()
