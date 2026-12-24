"""Calibration: when the model says 20%, does it happen about 20% of the time?

PROJECTS.md marks this module as "you write this".
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Sort by predicted chance, cut into equal-sized groups, compare predicted with observed."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) != len(p):
        raise ValueError("y and p must have the same length")
    if len(y) < bins:
        raise ValueError("need at least one row per bin")
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return pd.DataFrame(
        [{"predicted": p[g].mean(), "observed": y[g].mean(), "n": len(g)} for g in groups]
    )


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Average gap between predicted and observed, weighted by group size."""
    gap = (table["predicted"] - table["observed"]).abs()
    return float((gap * table["n"]).sum() / table["n"].sum())


def plot_calibration(tables: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    top = max(max(t["predicted"].max(), t["observed"].max()) for t in tables.values()) * 1.1
    ax.plot([0, top], [0, top], color="#8a8a85", lw=1, ls="--", label="perfect")
    for (name, table), color in zip(tables.items(), ["#2a78d6", "#d2601a"], strict=False):
        ax.plot(table["predicted"], table["observed"], marker="o", color=color, lw=2, label=name)
    ax.set(xlabel="Average predicted chance", ylabel="Share who really scored 10+")
    ax.set_title("Calibration on the test set", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
