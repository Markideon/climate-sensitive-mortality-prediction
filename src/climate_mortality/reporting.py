"""Generate descriptive figures from the supplied training dataset."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def create_eda_figures(train: pd.DataFrame, out_dir: str | Path) -> None:
    """Write four descriptive PNG figures. These are associations, not causal tests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    counts = train["is_climate_sensitive"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["0 — Not climate-sensitive", "1 — Climate-sensitive"], counts.values)
    ax.set_title("Training target distribution")
    ax.set_ylabel("Records")
    ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()
    fig.savefig(out / "target_distribution.png", dpi=160)
    plt.close(fig)

    age_bins = pd.cut(train["age"], bins=[-0.001, 5, 18, 40, 60, 80, 120], include_lowest=True)
    age_rate = train.groupby(age_bins, observed=False)["is_climate_sensitive"].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    age_rate.plot(kind="bar", ax=ax)
    ax.set_title("Climate-sensitive label proportion by age band")
    ax.set_ylabel("Proportion with label = 1")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "target_by_age_band.png", dpi=160)
    plt.close(fig)

    data = train.copy()
    data["death_year"] = pd.to_datetime(data["deathdate"], errors="raise").dt.year
    year_rate = data.groupby("death_year")["is_climate_sensitive"].mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(year_rate.index, year_rate.values, marker="o")
    ax.set_title("Climate-sensitive label proportion by year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Proportion with label = 1")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "target_by_year.png", dpi=160)
    plt.close(fig)

    climate = ["avg_temperature", "max_temperature", "min_temperature", "precipitation"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, column in zip(axes.flat, climate):
        values = [train.loc[train["is_climate_sensitive"] == label, column].dropna()
                  for label in (0, 1)]
        ax.boxplot(values, labels=["0", "1"], showfliers=False)
        ax.set_title(column)
        ax.set_xlabel("Target label")
    fig.suptitle("Supplied weather variables by target label")
    fig.tight_layout()
    fig.savefig(out / "weather_by_target.png", dpi=160)
    plt.close(fig)
