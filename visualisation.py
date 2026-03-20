"""Visualisation utilities for volatility forecasting results.

Produces publication-quality charts: forecast overlays, residual analysis,
and LightGBM feature importances.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

sns.set_theme(style="whitegrid", font_scale=1.1)
FIGSIZE = (14, 5)
OUTPUT_DIR = Path("output")


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Forecast vs Realised
# ---------------------------------------------------------------------------


def plot_forecasts(
    results: dict[str, pd.DataFrame],
    save: bool = True,
) -> None:
    """Plot forecasted vs realised volatility for all models.

    Args:
        results: Mapping of model name → DataFrame with ``Date``,
            ``Actual``, ``Forecast``.
        save: If ``True``, save the figure to ``output/``.
    """
    _ensure_output_dir()
    fig, axes = plt.subplots(len(results), 1, figsize=(14, 4 * len(results)), sharex=True)
    if len(results) == 1:
        axes = [axes]

    for ax, (name, df) in zip(axes, results.items()):
        ax.plot(df["Date"], df["Actual"], label="Realised", alpha=0.7, linewidth=0.8)
        ax.plot(df["Date"], df["Forecast"], label=f"{name} Forecast", alpha=0.7, linewidth=0.8)
        ax.set_ylabel("Annualised Vol")
        ax.set_title(f"{name}: Forecast vs Realised Volatility")
        ax.legend(loc="upper right")

    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / "forecast_vs_realised.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Residual analysis
# ---------------------------------------------------------------------------


def plot_residuals(
    results: dict[str, pd.DataFrame],
    save: bool = True,
) -> None:
    """Plot residuals (Actual − Forecast) and their distribution.

    For each model, produces a time-series residual plot and a histogram
    of forecast errors.

    Args:
        results: Model name → results DataFrame.
        save: Whether to save figures.
    """
    _ensure_output_dir()
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for i, (name, df) in enumerate(results.items()):
        residuals = df["Actual"].values - df["Forecast"].values

        # Time-series residual plot
        axes[i, 0].plot(df["Date"], residuals, linewidth=0.6, alpha=0.8)
        axes[i, 0].axhline(0, color="red", linestyle="--", linewidth=0.8)
        axes[i, 0].set_ylabel("Residual")
        axes[i, 0].set_title(f"{name}: Forecast Residuals")

        # Error distribution
        axes[i, 1].hist(residuals, bins=50, edgecolor="white", alpha=0.8)
        axes[i, 1].axvline(0, color="red", linestyle="--", linewidth=0.8)
        axes[i, 1].set_xlabel("Forecast Error")
        axes[i, 1].set_ylabel("Count")
        axes[i, 1].set_title(f"{name}: Error Distribution")

    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / "residual_analysis.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Feature importance
# ---------------------------------------------------------------------------


def plot_feature_importance(
    importance: pd.Series,
    save: bool = True,
) -> None:
    """Horizontal bar chart of LightGBM feature importances.

    Args:
        importance: Series mapping feature name → importance score.
        save: Whether to save the figure.
    """
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    importance.sort_values().plot.barh(ax=ax, color="steelblue", edgecolor="white")
    ax.set_xlabel("Importance (split gain)")
    ax.set_title("LightGBM Feature Importance")
    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Results table
# ---------------------------------------------------------------------------


def print_results_table(
    metrics: pd.DataFrame,
    dm_tests: pd.DataFrame,
) -> None:
    """Pretty-print the metrics table and DM test results.

    Args:
        metrics: DataFrame from :func:`evaluation.compute_metrics`.
        dm_tests: DataFrame from :func:`evaluation.compute_dm_tests`.
    """
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON — RANKED BY QLIKE")
    print("=" * 60)
    print(metrics.to_string(float_format="{:.6f}".format))

    print("\n" + "-" * 60)
    print("  DIEBOLD-MARIANO TESTS (QLIKE loss)")
    print("-" * 60)
    for _, row in dm_tests.iterrows():
        sig = ""
        if row["p_value"] < 0.01:
            sig = "***"
        elif row["p_value"] < 0.05:
            sig = "**"
        elif row["p_value"] < 0.10:
            sig = "*"
        print(
            f"  {row['Model_1']:12s} vs {row['Model_2']:12s}  "
            f"DM = {row['DM_stat']:+7.3f}  p = {row['p_value']:.4f} {sig}"
        )
    print("=" * 60 + "\n")
