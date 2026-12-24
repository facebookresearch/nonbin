#!/usr/bin/env python3

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Plot distributions of confidence and their means for ratings and models.

Usage:

```
    python helpsteer2/pipeline/plot_rating_confidence_distributions.py \
        [--output-dir DIR]
```

Outputs:

```
    <output-dir>/rating_confidence_violins_combined.png (and .pdf)
    <output-dir>/mean_confidence_by_rating.png (and .pdf)
```

This source code is licensed under the MIT license found in the LICENSE file in
the root directory of this source tree.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Try to import seaborn, fall back to matplotlib if not available
try:
    import seaborn as sns

    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("Warning: seaborn is unavailable; using matplotlib only instead.")

ANCHOR = Path(__file__).resolve().parent.parent.parent
RUNS_ROOT = ANCHOR / "helpsteer2" / "runs"

# Each entry of MODELS is display_name: (run_dir, safe_model_name, data_dir).
MODELS = {
    "Claude 5.5 Haiku": (
        "helpsteer2_claude_5_5_haiku",
        "claude-5-5-haiku",
        RUNS_ROOT / "helpsteer2_claude_5_5_haiku",
    ),
    "Claude 4.6 Sonnet": (
        "helpsteer2_claude_4_6_sonnet",
        "claude-4-6-sonnet",
        RUNS_ROOT / "helpsteer2_claude_4_6_sonnet",
    ),
    "Gemini 3.8 Flash": (
        "helpsteer2_gemini_3_8_flash",
        "gemini-3-8-flash",
        RUNS_ROOT / "helpsteer2_gemini_3_8_flash",
    ),
    "GPT 6.0 Luna": (
        "helpsteer2_gpt_6_luna",
        "gpt-6-luna",
        RUNS_ROOT / "helpsteer2_gpt_6_luna",
    ),
    "Gemma 4 31B": (
        "helpsteer2_gemma4_31b_it",
        "google_gemma-4-31B-it",
        RUNS_ROOT / "helpsteer2_gemma4_31b_it",
    ),
    "GPT OSS 120B": (
        "helpsteer2_gpt_oss_120b",
        "openai_gpt-oss-120b",
        RUNS_ROOT / "helpsteer2_gpt_oss_120b",
    ),
}

CRITERIA = ["helpful", "correct", "coherent", "complex", "verbose"]
SCALE = "0_to_1000"
DIVERGENCE = "absval"


def load_model_data(
    model_name: str, safe_model: str, data_dir: Path
) -> pd.DataFrame:
    """
    Load results from data_dir for model_name/safe_model into a DataFrame.

    _N.B._: This function ignores all errors and other issues (such as INFs and
    NaNs).

    Parameters
    ----------
    model_name : str
        name of the model for the plots
    safe_model : str
        sanitized name of the model with little possibility ambiguity remaining
    data_dir : Path
        path to the directory containing the outputs of inference

    Returns
    -------
    DataFrame
        data loaded from data_dir for the model model_name/safe_model
    """
    records = []
    for criterion in CRITERIA:
        path = (
            data_dir
            / "raw"
            / safe_model
            / f"template__{DIVERGENCE}__{SCALE}__{criterion}.jsonl"
        )
        if not path.exists():
            continue
        with path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rating = rec.get("rating")
                conf = rec.get("confidence")
                if rating is not None and conf is not None:
                    try:
                        rating_f = float(rating)
                        conf_f = float(conf)
                        if np.isfinite(rating_f) and np.isfinite(conf_f):
                            records.append(
                                {
                                    "model": model_name,
                                    "criterion": criterion,
                                    "rating": rating_f,
                                    "confidence": conf_f,
                                }
                            )
                    except (TypeError, ValueError):
                        continue
    return pd.DataFrame(records)


def plot_combined_violins(df: pd.DataFrame, output_path: Path) -> None:
    """
    Create a single figure with plots for each model in both PNG and PDF files.

    Each subplot shows violin plots of confidence distributions for each rating
    (the ratings range from 0 to 4).

    Parameters
    ----------
    df : DataFrame
        data required to generate the plots
    output_path : Path
        path to the PNG file to save

    Returns
    -------
    None
    """
    num_models = len(df["model"].unique())
    ncols = 2
    nrows = math.ceil(num_models / ncols)

    # Set up the figure.
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6, 8), sharey=True, sharex=True
    )
    axes = axes.flatten()

    # Set the color palette for ratings.
    if HAS_SEABORN:
        rating_palette = sns.color_palette(palette="Greys", n_colors=5)
    else:
        rating_palette = plt.cm.RdYlGn(np.linspace(0, 1, 5))

    for idx, (model_name, model_df) in enumerate(
        df.groupby("model", sort=False)
    ):
        ax = axes[idx]

        # Create a violin plot.
        if HAS_SEABORN:
            # Using seaborn for nicer violins
            sns.violinplot(
                data=model_df,
                x="rating",
                y="confidence",
                ax=ax,
                inner="box",  # Show a box plot inside each violin.
                cut=0,  # Don't extend beyond the range of the data.
                linewidth=1.5,
                palette=rating_palette,
                hue="rating",
                legend=False,
            )
        else:
            # Fallback to matplotlib's violinplot.
            ratings = sorted(model_df["rating"].unique())
            data_to_plot = [
                model_df[model_df["rating"] == r]["confidence"].values
                for r in ratings
            ]
            parts = ax.violinplot(
                data_to_plot,
                positions=ratings,
                showmeans=False,
                showmedians=True,
                widths=0.7,
            )
            for pc, color in zip(parts["bodies"], rating_palette):
                pc.set_facecolor(color)
                pc.set_alpha(0.7)

        # Customize the subplot.
        ax.set_title(
            f"\n{model_name}",
            fontsize=12,
            pad=10,
        )
        ax.set_xlabel("rating", fontsize=11)
        if idx % ncols == 0:  # Leftmost column
            ax.set_ylabel("confidence", fontsize=11)
        else:
            ax.set_ylabel("")

        ax.set_xticks([0, 1, 2, 3, 4], [str(i) for i in [0, 1, 2, 3, 4]])
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")
        ax.set_axisbelow(True)

        # Add markers for the means (the markers are diamonds).
        means = model_df.groupby("rating")["confidence"].mean()
        for rating, mean_conf in means.items():
            ax.scatter(
                rating,
                mean_conf,
                color="black",
                s=60,
                zorder=10,
                marker="D",
                edgecolors="white",
                linewidth=1,
                label="mean" if rating == 0 and idx == 0 else "",
            )

        # Highlight extreme vs. middle ratings with background shading.
        # Use a light gray background for the extremes (0, 4).
        # Use an even lighter gray background for the middle ratings (1, 2, 3).
        ax.axvspan(-0.5, 0.5, alpha=0.2, color="black", zorder=0)
        ax.axvspan(3.5, 4.5, alpha=0.2, color="black", zorder=0)
        ax.axvspan(0.5, 3.5, alpha=0.05, color="black", zorder=0)

        # Add count labels below each violin.
        counts = model_df["rating"].value_counts().sort_index()
        for rating, count in counts.items():
            # Get the min confidence for this rating and place the label below.
            min_conf = model_df[model_df["rating"] == rating][
                "confidence"
            ].min()
            ax.text(
                rating,
                min_conf - 0.05,
                f"n={count}",
                ha="center",
                va="top",
                fontsize=7,
                alpha=1.0,
            )

    # Remove empty subplots (if there are any).
    for idx in range(num_models, len(axes)):
        fig.delaxes(axes[idx])

    # Add the overall title.
    fig.suptitle(
        "confidence distributions by rating\n",
        fontsize=16,
        y=0.9,
    )

    # Add a custom legend at the bottom.
    legend_elements = [
        Patch(facecolor="black", alpha=0.2, label="extreme ratings (0 and 4)"),
        Patch(
            facecolor="black",
            alpha=0.05,
            label="middle ratings (1, 2, and 3)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor="black",
            markeredgecolor="white",
            markersize=8,
            label="mean confidence",
            markeredgewidth=1,
        ),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=1,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )

    # Adjust the layout to make room for the title and legend.
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])

    # Save the figure.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"Violin plots are now available at {output_path}")
    print(f"and {output_path.with_suffix('.pdf')}.")


def plot_mean_trends(df: pd.DataFrame, output_path: Path) -> None:
    """
    Plot each model's mean of confidences vs. rating in both PNG and PDF files.

    Parameters
    ----------
    df : DataFrame
        data required to generate the plots
    output_path : Path
        path to the PNG file to save

    Returns
    -------
    None
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    linestyles = ["-", "--", ":", "-", "--", ":"]
    lin = 0
    for model_name, model_df in df.groupby("model", sort=False):
        stats = (
            model_df.groupby("rating")["confidence"]
            .agg(["mean", "sem", "count"])
            .reset_index()
        )
        ax.errorbar(
            stats["rating"],
            stats["mean"],
            yerr=stats["sem"],
            marker="o",
            linewidth=3,
            markersize=9,
            capsize=6,
            capthick=2,
            label=f"{model_name}",
            alpha=1,
            linestyle=linestyles[lin],
        )
        lin += 1

    ax.set_xlabel("rating", fontsize=13)
    ax.set_ylabel("mean confidence", fontsize=13)
    ax.set_title(
        "mean confidence by rating",
        fontsize=15,
        pad=20,
    )
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["0\n(lowest)", "1", "2", "3", "4\n(highest)"])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(
        bbox_to_anchor=(0.5, 0), loc="lower center", fontsize=10, markerscale=0
    )

    # Highlight extreme vs. middle regions.
    ax.axvspan(-0.5, 0.5, alpha=0.2, color="black")
    ax.axvspan(3.5, 4.5, alpha=0.2, color="black")
    ax.axvspan(0.5, 3.5, alpha=0.05, color="black")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close()
    print(f"Line plots are now available at {output_path}")
    print(f"and {output_path.with_suffix('.pdf')}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ANCHOR
        / "helpsteer2"
        / "results"
        / "rating_confidence_distributions",
        help="Output directory for figures (defaults to %(default)s).",
    )
    args = parser.parse_args()

    # Load all data.
    print("Loading data for all models...")
    all_dfs = []
    for model_name, (_, safe_model, data_dir) in MODELS.items():
        df = load_model_data(model_name, safe_model, data_dir)
        if not df.empty:
            all_dfs.append(df)
            print(f"  {model_name}: {len(df):,} rows")
        else:
            print(f"  {model_name}: There is no data!")

    if not all_dfs:
        print("ERROR: There was no data!")
        return 1

    full_df = pd.concat(all_dfs, ignore_index=True)
    print(
        f"\nTotal: {len(full_df):,} rows across {full_df['model'].nunique()} "
        "models"
    )

    # Create the output directory if it does not already exist.
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the combined violin plots.
    print("\nGenerating the combined violin plots...")
    plot_combined_violins(
        full_df, output_dir / "rating_confidence_violins_combined.png"
    )

    # Save the line plot.
    print("\nGenerating the line plot...")
    plot_mean_trends(full_df, output_dir / "mean_confidence_by_rating.png")

    print(f"\nAll plots are now available in {output_dir}.")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
