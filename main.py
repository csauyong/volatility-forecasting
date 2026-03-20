"""CLI entrypoint for the volatility forecasting pipeline.

Usage::

    python main.py --ticker SPY --start 2010-01-01 --end 2023-12-31

Runs the full pipeline: data download → feature engineering → walk-forward
model evaluation → metrics → plots.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from data import build_dataset
from evaluation import compute_dm_tests, compute_metrics
from features import build_features
from models import GARCHModel, HARRVModel, LightGBMModel, walk_forward
from visualisation import (
    plot_feature_importance,
    plot_forecasts,
    plot_residuals,
    print_results_table,
)

# Minimum training window (roughly 2 years of trading days)
MIN_TRAIN: int = 504


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="Volatility forecasting: GARCH vs HAR-RV vs LightGBM",
    )
    parser.add_argument("--ticker", type=str, default="SPY", help="Equity ticker (default: SPY)")
    parser.add_argument("--start", type=str, default="2010-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default="2023-12-31", help="End date YYYY-MM-DD")
    parser.add_argument(
        "--train-min",
        type=int,
        default=MIN_TRAIN,
        help=f"Minimum training window size (default: {MIN_TRAIN})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the full volatility forecasting pipeline."""
    args = parse_args(argv)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    print(f"Downloading {args.ticker} data from {args.start} to {args.end} …")
    df = build_dataset(args.ticker, args.start, args.end)
    print(f"  Dataset: {len(df)} observations, {df.index[0].date()} → {df.index[-1].date()}")

    # ------------------------------------------------------------------
    # 2. Features
    # ------------------------------------------------------------------
    print("Engineering features …")
    df = build_features(df)
    print(f"  Feature matrix: {df.shape[0]} rows × {df.shape[1]} columns")

    # ------------------------------------------------------------------
    # 3. Models — walk-forward evaluation
    # ------------------------------------------------------------------
    models = [GARCHModel(), HARRVModel(), LightGBMModel()]
    results: dict[str, pd.DataFrame] = {}

    for model in models:
        print(f"\nRunning walk-forward for {model.name} …")
        res = walk_forward(df, model, train_start=args.train_min)
        results[model.name] = res
        print(f"  Generated {len(res)} forecasts")

    # ------------------------------------------------------------------
    # 4. Evaluation
    # ------------------------------------------------------------------
    print("\nComputing evaluation metrics …")
    metrics = compute_metrics(results)
    dm_tests = compute_dm_tests(results)
    print_results_table(metrics, dm_tests)

    # Save tables
    Path("output").mkdir(parents=True, exist_ok=True)
    metrics.to_csv("output/metrics.csv")
    dm_tests.to_csv("output/dm_tests.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Visualisation
    # ------------------------------------------------------------------
    print("Generating plots …")
    plot_forecasts(results)
    plot_residuals(results)

    # Feature importance from the last LightGBM model
    lgbm_model = models[2]
    assert isinstance(lgbm_model, LightGBMModel)
    plot_feature_importance(lgbm_model.feature_importance())

    print("Done. Outputs saved to output/")


if __name__ == "__main__":
    main()
