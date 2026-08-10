"""
visualize.py
------------
All chart-producing functions. Every function saves a PNG into
`outputs/charts/` and returns the path it saved to.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_load import FEATURE_COLS

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPOTIFY_GREEN = "#1DB954"
SPOTIFY_GREY = "#535353"


def _save(fig, name: str) -> Path:
    path = OUT_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_feature_comparison(comparison: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(FEATURE_COLS))
    width = 0.35

    ax.bar(x - width / 2, comparison.loc["High"], width, label="High Popularity", color=SPOTIFY_GREEN)
    ax.bar(x + width / 2, comparison.loc["Low"], width, label="Low Popularity", color=SPOTIFY_GREY)

    ax.set_xticks(x)
    ax.set_xticklabels(FEATURE_COLS, rotation=45, ha="right")
    ax.set_title("High vs Low Popularity Songs — Audio Feature Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Average Value")
    ax.legend()
    return _save(fig, "feature_comparison.png")


def plot_genre_popularity(df: pd.DataFrame) -> Path:
    genre_popularity = df.groupby(["playlist_genre", "popularity_tier"]).size().unstack()

    fig, ax = plt.subplots(figsize=(10, 5))
    genre_popularity.plot(kind="bar", ax=ax, color=[SPOTIFY_GREEN, SPOTIFY_GREY])
    ax.set_title("Popularity Tier by Genre", fontweight="bold")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Number of Songs")
    ax.legend(title="Popularity")
    plt.setp(ax.get_xticklabels(), rotation=90)
    return _save(fig, "genre_popularity.png")


def plot_correlation_heatmap(corr: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Between Audio Features & Popularity", fontweight="bold")
    return _save(fig, "correlation_heatmap.png")


def plot_feature_distributions(df: pd.DataFrame) -> Path:
    n_cols = 3
    n_rows = int(np.ceil(len(FEATURE_COLS) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    axes = axes.flatten()

    for i, feature in enumerate(FEATURE_COLS):
        sns.boxplot(
            data=df, x="popularity_tier", y=feature, ax=axes[i],
            hue="popularity_tier", palette={"High": SPOTIFY_GREEN, "Low": SPOTIFY_GREY},
            legend=False,
        )
        axes[i].set_title(feature)
        axes[i].set_xlabel("")

    for j in range(len(FEATURE_COLS), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Feature Distributions by Popularity Tier", fontweight="bold", y=1.02)
    return _save(fig, "feature_distributions.png")


def plot_feature_importance(importance: pd.Series, title: str, filename: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    importance.sort_values().plot(kind="barh", ax=ax, color=SPOTIFY_GREEN)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Importance")
    return _save(fig, filename)


def plot_popularity_by_year(yearly: pd.Series) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(yearly.index, yearly.values, color=SPOTIFY_GREEN, marker="o", markersize=3)
    ax.set_title("Average Track Popularity by Release Year", fontweight="bold")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Average Popularity")
    ax.grid(alpha=0.3)
    return _save(fig, "popularity_by_year.png")


def plot_energy_vs_danceability(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = df["popularity_tier"].map({"High": SPOTIFY_GREEN, "Low": SPOTIFY_GREY})
    ax.scatter(df["energy"], df["danceability"], c=colors, alpha=0.4, s=15)
    ax.set_xlabel("Energy")
    ax.set_ylabel("Danceability")
    ax.set_title("Energy vs. Danceability by Popularity Tier", fontweight="bold")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SPOTIFY_GREEN, markersize=8, label="High"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SPOTIFY_GREY, markersize=8, label="Low"),
    ]
    ax.legend(handles=handles, title="Popularity")
    return _save(fig, "energy_vs_danceability.png")