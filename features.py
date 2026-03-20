"""Feature engineering for volatility forecasting models.

Constructs lagged RV features, calendar features, and rolling higher moments
used by the HAR-RV and LightGBM models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_lagged_rv(
    df: pd.DataFrame,
    rv_col: str = "RV",
    lags: tuple[int, ...] = (1, 5, 21),
) -> pd.DataFrame:
    """Add lagged realised volatility features.

    For each lag *k*, two columns are created:

    * ``RV_lag{k}`` — the RV value *k* days ago.
    * ``RV_mean{k}`` — the rolling mean of RV over the past *k* days.

    The ``RV_lag1`` / ``RV_mean5`` / ``RV_mean21`` triplet is the standard
    HAR-RV feature set (daily / weekly / monthly).

    Args:
        df: DataFrame containing a realised volatility column.
        rv_col: Name of the RV column.
        lags: Tuple of lag lengths.

    Returns:
        DataFrame with new columns appended.
    """
    df = df.copy()
    for lag in lags:
        df[f"RV_lag{lag}"] = df[rv_col].shift(lag)
        df[f"RV_mean{lag}"] = df[rv_col].rolling(lag).mean().shift(1)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add day-of-week and month indicator features.

    Args:
        df: DataFrame with a DatetimeIndex.

    Returns:
        DataFrame with ``DayOfWeek`` and ``Month`` columns.
    """
    df = df.copy()
    df["DayOfWeek"] = df.index.dayofweek  # type: ignore[union-attr]
    df["Month"] = df.index.month  # type: ignore[union-attr]
    return df


def add_rolling_moments(
    df: pd.DataFrame,
    ret_col: str = "LogReturn",
    window: int = 21,
) -> pd.DataFrame:
    """Add rolling skewness and kurtosis of log returns.

    Args:
        df: DataFrame with a log-return column.
        ret_col: Name of the return column.
        window: Rolling window size.

    Returns:
        DataFrame with ``RollSkew`` and ``RollKurt`` columns.
    """
    df = df.copy()
    df["RollSkew"] = df[ret_col].rolling(window).skew().shift(1)
    df["RollKurt"] = df[ret_col].rolling(window).kurt().shift(1)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature-engineering steps and drop rows with NaNs.

    Args:
        df: Raw dataset from :func:`data.build_dataset`.

    Returns:
        Feature-enriched DataFrame ready for modelling.
    """
    df = add_lagged_rv(df)
    df = add_calendar_features(df)
    df = add_rolling_moments(df)
    df = df.dropna()
    return df
