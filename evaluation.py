"""Forecast evaluation metrics and statistical tests.

Implements QLIKE, RMSE, MAE loss functions and the Diebold-Mariano test
for comparing predictive accuracy across volatility models.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


def qlike(actual: np.ndarray, forecast: np.ndarray) -> float:
    """QLIKE loss — the quasi-likelihood loss standard in the volatility
    forecasting literature.

    .. math::
        \\text{QLIKE} = \\frac{1}{T} \\sum_t
            \\left( \\frac{\\sigma^2_t}{\\hat\\sigma^2_t}
                    - \\ln\\frac{\\sigma^2_t}{\\hat\\sigma^2_t} - 1 \\right)

    Args:
        actual: Realised volatility values.
        forecast: Forecasted volatility values.

    Returns:
        Mean QLIKE loss (lower is better).
    """
    # Work in variance space
    actual_var = actual ** 2
    forecast_var = forecast ** 2
    # Avoid division by zero
    forecast_var = np.maximum(forecast_var, 1e-12)
    ratio = actual_var / forecast_var
    loss = ratio - np.log(ratio) - 1.0
    return float(np.mean(loss))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Root Mean Squared Error.

    Args:
        actual: Realised values.
        forecast: Forecasted values.

    Returns:
        RMSE.
    """
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Mean Absolute Error.

    Args:
        actual: Realised values.
        forecast: Forecasted values.

    Returns:
        MAE.
    """
    return float(np.mean(np.abs(actual - forecast)))


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------


def diebold_mariano(
    actual: np.ndarray,
    forecast_1: np.ndarray,
    forecast_2: np.ndarray,
    loss: str = "qlike",
    h: int = 1,
) -> tuple[float, float]:
    """Diebold-Mariano test for equal predictive accuracy.

    Tests H0: E[d_t] = 0 where d_t = L(e_{1,t}) - L(e_{2,t}).
    A negative test statistic indicates forecast_1 is better.

    Uses the Newey-West HAC variance estimator to account for serial
    correlation in multi-step-ahead forecasts.

    Args:
        actual: Realised values.
        forecast_1: Forecasts from model 1.
        forecast_2: Forecasts from model 2.
        loss: Loss function — ``"qlike"``, ``"mse"``, or ``"mae"``.
        h: Forecast horizon (used for HAC bandwidth).

    Returns:
        Tuple of (DM test statistic, two-sided p-value).
    """
    if loss == "qlike":
        def _loss(a: np.ndarray, f: np.ndarray) -> np.ndarray:
            a2, f2 = a ** 2, np.maximum(f ** 2, 1e-12)
            ratio = a2 / f2
            return ratio - np.log(ratio) - 1.0
    elif loss == "mse":
        def _loss(a: np.ndarray, f: np.ndarray) -> np.ndarray:
            return (a - f) ** 2
    elif loss == "mae":
        def _loss(a: np.ndarray, f: np.ndarray) -> np.ndarray:
            return np.abs(a - f)
    else:
        raise ValueError(f"Unknown loss: {loss}")

    d = _loss(actual, forecast_1) - _loss(actual, forecast_2)
    T = len(d)
    d_bar = np.mean(d)

    # Newey-West HAC variance
    gamma_0 = np.mean((d - d_bar) ** 2)
    hac_var = gamma_0
    for k in range(1, h):
        gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        hac_var += 2.0 * (1.0 - k / h) * gamma_k

    dm_stat = d_bar / np.sqrt(hac_var / T)
    p_value = 2.0 * stats.norm.sf(np.abs(dm_stat))
    return float(dm_stat), float(p_value)


# ---------------------------------------------------------------------------
# Results table builder
# ---------------------------------------------------------------------------


def compute_metrics(
    results: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compute QLIKE, RMSE, and MAE for each model.

    Args:
        results: Mapping of model name → DataFrame with ``Actual``
            and ``Forecast`` columns.

    Returns:
        DataFrame with one row per model and columns for each metric,
        sorted by QLIKE (ascending).
    """
    rows = []
    for name, df in results.items():
        a = df["Actual"].values
        f = df["Forecast"].values
        rows.append(
            {
                "Model": name,
                "QLIKE": qlike(a, f),
                "RMSE": rmse(a, f),
                "MAE": mae(a, f),
            }
        )
    metrics = pd.DataFrame(rows).set_index("Model").sort_values("QLIKE")
    return metrics


def compute_dm_tests(
    results: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Run pairwise Diebold-Mariano tests between all model pairs.

    Args:
        results: Mapping of model name → DataFrame with ``Actual``
            and ``Forecast`` columns (must share the same date index).

    Returns:
        DataFrame with columns ``Model_1``, ``Model_2``, ``DM_stat``,
        ``p_value``.
    """
    # Align on common dates
    names = list(results.keys())
    aligned: dict[str, pd.DataFrame] = {}
    common_dates: pd.DatetimeIndex | None = None
    for name, df in results.items():
        df_indexed = df.set_index("Date") if "Date" in df.columns else df
        if common_dates is None:
            common_dates = df_indexed.index
        else:
            common_dates = common_dates.intersection(df_indexed.index)
        aligned[name] = df_indexed

    rows = []
    for n1, n2 in combinations(names, 2):
        a = aligned[n1].loc[common_dates, "Actual"].values  # type: ignore[index]
        f1 = aligned[n1].loc[common_dates, "Forecast"].values  # type: ignore[index]
        f2 = aligned[n2].loc[common_dates, "Forecast"].values  # type: ignore[index]
        dm_stat, p_val = diebold_mariano(a, f1, f2)
        rows.append(
            {"Model_1": n1, "Model_2": n2, "DM_stat": dm_stat, "p_value": p_val}
        )
    return pd.DataFrame(rows)
