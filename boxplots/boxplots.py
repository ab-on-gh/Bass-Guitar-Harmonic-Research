from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("~/research/dataset.csv")
harmonics = ["h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"]

def draw_harmonic_boxplot(ax, sub_df: pd.DataFrame, box_color: str):
    # Collect non-null values for each harmonic in order h1..h10
    data_per_harmonic = [sub_df[col].dropna().to_numpy() for col in harmonics]
    bp = ax.boxplot(data_per_harmonic, tick_labels=harmonics, widths=0.55, flierprops={"marker": "x", "markersize": 5, "markeredgecolor": "#333333", "alpha": 0.7})

    ax.set_xlabel("Harmonic")
    ax.set_ylabel("Value")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_axisbelow(True)

for tech, grp in df.groupby("technique", dropna=True):
    n_files = len(grp)
    title = f"Pooled Harmonics (h1-h10) by Technique: {tech} (n={n_files})"
    fig, ax = plt.subplots(figsize=(9, 4.8))
    draw_harmonic_boxplot(ax, grp, box_color="#4C72B0")
    ax.set_title(title)
    fig.tight_layout()
    plt.savefig(title)
    plt.show()

for string, grp in df.groupby("string (note)", dropna=True):
    n_files = len(grp)
    title = f"Pooled Harmonics (h1-h10) by String: {string} (n={n_files})"
    fig, ax = plt.subplots(figsize=(9, 4.8))
    draw_harmonic_boxplot(ax, grp, box_color="#55A868")
    ax.set_title(title)
    fig.tight_layout()
    plt.savefig(title)
    plt.show()


for (string, tech), grp in df.groupby(["string (note)", "technique"], dropna=True):
    n_files = len(grp)
    title = f"Harmonics (h1-h10) by {tech} on {string} (n={n_files})"
    fig, ax = plt.subplots(figsize=(9, 4.8))
    draw_harmonic_boxplot(ax, grp, box_color="#C44E52")
    ax.set_title(title)
    fig.tight_layout()
    plt.savefig(title)
    plt.show()