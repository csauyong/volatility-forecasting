"""Data acquisition and realised volatility computation.

Downloads OHLCV data via yfinance and VIX data from FRED,
then computes close-to-close, Parkinson, and Garman-Klass volatility estimators.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRADING_DAYS_PER_YEAR: int = 252
RV_WINDOW: int = 21


# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------


def download_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance.

    Args:
        ticker: Equity ticker symbol (e.g. ``"SPY"``).
        start: Start date in ``YYYY-MM-DD`` format.
        end: End date in ``YYYY-MM-DD`` format.

    Returns:
        DataFrame with columns ``Open, High, Low, Close, Volume``.
    """
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    # yfinance may return MultiIndex columns for single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in downloaded data: {missing}")
    return df[required].copy()


def download_vix(start: str, end: str) -> pd.Series:
    """Download the CBOE VIX index via yfinance (^VIX).

    Args:
        start: Start date in ``YYYY-MM-DD`` format.
        end: End date in ``YYYY-MM-DD`` format.

    Returns:
        Series of daily VIX closing levels.
    """
    vix_df = yf.download("^VIX", start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(vix_df.columns, pd.MultiIndex):
        vix_df.columns = vix_df.columns.get_level_values(0)
    vix = vix_df["Close"].ffill().dropna()
    vix.name = "VIX"
    return vix


# ---------------------------------------------------------------------------
# Volatility estimators
# ---------------------------------------------------------------------------


def compute_log_returns(close: pd.Series) -> pd.Series:
    """Compute log returns from a closing price series.

    Args:
        close: Daily closing prices.

    Returns:
        Series of log returns (first value is NaN).
    """
    return np.log(close / close.shift(1))


def compute_realised_vol(
    log_returns: pd.Series,
    window: int = RV_WINDOW,
    annualise: bool = True,
) -> pd.Series:
    """Close-to-close realised volatility (rolling std of log returns).

    Args:
        log_returns: Series of log returns.
        window: Rolling window length in trading days.
        annualise: If ``True``, multiply by sqrt(252).

    Returns:
        Annualised (or raw) rolling volatility series.
    """
    rv = log_returns.rolling(window).std()
    if annualise:
        rv *= np.sqrt(TRADING_DAYS_PER_YEAR)
    rv.name = "RV"
    return rv


def compute_parkinson_vol(
    high: pd.Series,
    low: pd.Series,
    window: int = RV_WINDOW,
    annualise: bool = True,
) -> pd.Series:
    """Parkinson (1980) high-low volatility estimator.

    .. math::
        \\sigma^2_{\\text{PK}} = \\frac{1}{4 \\ln 2} (\\ln H/L)^2

    Args:
        high: Daily high prices.
        low: Daily low prices.
        window: Rolling window length.
        annualise: If ``True``, multiply by sqrt(252).

    Returns:
        Rolling Parkinson volatility series.
    """
    hl = np.log(high / low)
    daily_var = (hl ** 2) / (4.0 * np.log(2.0))
    rv = np.sqrt(daily_var.rolling(window).mean())
    if annualise:
        rv *= np.sqrt(TRADING_DAYS_PER_YEAR)
    rv.name = "PK_Vol"
    return rv


def compute_garman_klass_vol(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = RV_WINDOW,
    annualise: bool = True,
) -> pd.Series:
    """Garman-Klass (1980) OHLC volatility estimator.

    .. math::
        \\sigma^2_{\\text{GK}} = 0.5 (\\ln H/L)^2
                                - (2\\ln 2 - 1)(\\ln C/O)^2

    Args:
        open\_: Daily open prices.
        high: Daily high prices.
        low: Daily low prices.
        close: Daily closing prices.
        window: Rolling window length.
        annualise: If ``True``, multiply by sqrt(252).

    Returns:
        Rolling Garman-Klass volatility series.
    """
    hl = np.log(high / low)
    co = np.log(close / open_)
    daily_var = 0.5 * hl ** 2 - (2.0 * np.log(2.0) - 1.0) * co ** 2
    # Clamp negative variance estimates to zero before taking sqrt
    rolling_var = daily_var.rolling(window).mean().clip(lower=0.0)
    rv = np.sqrt(rolling_var)
    if annualise:
        rv *= np.sqrt(TRADING_DAYS_PER_YEAR)
    rv.name = "GK_Vol"
    return rv


# ---------------------------------------------------------------------------
# Top-level builder
# ---------------------------------------------------------------------------


def build_dataset(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download data and compute all volatility measures.

    Args:
        ticker: Equity ticker.
        start: Start date ``YYYY-MM-DD``.
        end: End date ``YYYY-MM-DD``.

    Returns:
        DataFrame with OHLCV, log returns, RV, Parkinson vol,
        Garman-Klass vol, and VIX.
    """
    ohlcv = download_ohlcv(ticker, start, end)
    log_ret = compute_log_returns(ohlcv["Close"])
    log_ret.name = "LogReturn"

    rv = compute_realised_vol(log_ret)
    pk = compute_parkinson_vol(ohlcv["High"], ohlcv["Low"])
    gk = compute_garman_klass_vol(
        ohlcv["Open"], ohlcv["High"], ohlcv["Low"], ohlcv["Close"]
    )

    vix = download_vix(start, end)

    df = pd.concat([ohlcv, log_ret, rv, pk, gk], axis=1)
    df = df.join(vix, how="left")
    df["VIX"] = df["VIX"].ffill()
    df = df.dropna(subset=["RV"])
    return df
