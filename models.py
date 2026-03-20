"""Volatility forecasting models: GARCH(1,1), HAR-RV, and LightGBM.

Each model exposes a common interface for walk-forward evaluation:
a function that takes training data and returns a one-step-ahead forecast.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from lightgbm import LGBMRegressor


# ---------------------------------------------------------------------------
# Type definitions
# ---------------------------------------------------------------------------

class VolatilityModel(Protocol):
    """Protocol for volatility forecast models."""

    name: str

    def forecast(
        self, train_df: pd.DataFrame, forecast_date: pd.Timestamp
    ) -> float:
        """Return a one-step-ahead volatility forecast."""
        ...


# ---------------------------------------------------------------------------
# GARCH(1,1)
# ---------------------------------------------------------------------------


class GARCHModel:
    """GARCH(1,1) model fitted via MLE using the *arch* library.

    The model is fit on *scaled* log returns (×100) and the conditional
    volatility forecast is converted back to annualised units.
    """

    name: str = "GARCH(1,1)"

    def forecast(
        self, train_df: pd.DataFrame, forecast_date: pd.Timestamp
    ) -> float:
        """Fit GARCH(1,1) on training returns and forecast one step ahead.

        Args:
            train_df: Training data containing a ``LogReturn`` column.
            forecast_date: Date for which the forecast is made (unused
                beyond bookkeeping; the model uses the last available
                observation in *train_df*).

        Returns:
            Annualised one-step-ahead volatility forecast.
        """
        returns = train_df["LogReturn"].dropna() * 100  # scale for numerical stability
        model = arch_model(returns, vol="Garch", p=1, q=1, mean="Constant", dist="normal")
        result = model.fit(disp="off", show_warning=False)
        fcast = result.forecast(horizon=1)
        # fcast.variance is in (return*100)^2 units → convert back
        daily_var = fcast.variance.iloc[-1, 0] / (100 ** 2)
        annualised_vol = np.sqrt(daily_var * 252)
        return float(annualised_vol)


# ---------------------------------------------------------------------------
# HAR-RV
# ---------------------------------------------------------------------------


class HARRVModel:
    """Heterogeneous Autoregressive model of Realised Volatility (Corsi, 2009).

    Regresses RV_t on RV_{t-1} (daily), mean RV over [t-5, t-1] (weekly),
    and mean RV over [t-21, t-1] (monthly) via OLS.
    """

    name: str = "HAR-RV"

    # HAR feature columns (must already exist in the DataFrame)
    _X_COLS: list[str] = ["RV_lag1", "RV_mean5", "RV_mean21"]

    def forecast(
        self, train_df: pd.DataFrame, forecast_date: pd.Timestamp
    ) -> float:
        """Fit HAR-RV via OLS on training data and forecast one step ahead.

        Args:
            train_df: Training data with HAR feature columns and ``RV``.
            forecast_date: The date for which a forecast is produced.

        Returns:
            One-step-ahead RV forecast.
        """
        clean = train_df[self._X_COLS + ["RV"]].dropna()
        X = sm.add_constant(clean[self._X_COLS].values)
        y = clean["RV"].values

        ols = sm.OLS(y, X).fit()

        # Build the feature vector for the forecast date
        last_row = train_df.loc[:forecast_date].iloc[-1]
        x_new = sm.add_constant(
            np.array([[last_row[c] for c in self._X_COLS]]),
            has_constant="add",
        )
        pred = float(ols.predict(x_new)[0])
        return max(pred, 0.0)  # volatility cannot be negative


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

# Default feature set for the gradient-boosted model
LGBM_FEATURES: list[str] = [
    "RV_lag1",
    "RV_mean5",
    "RV_mean21",
    "VIX",
    "DayOfWeek",
    "Month",
    "RollSkew",
    "RollKurt",
]


class LightGBMModel:
    """LightGBM regression model for RV forecasting.

    Trained on an expanded feature set including lagged RV, VIX, calendar
    dummies, and rolling higher moments of returns.
    """

    name: str = "LightGBM"

    def __init__(self, features: list[str] | None = None) -> None:
        self.features = features or LGBM_FEATURES
        self._model: LGBMRegressor | None = None

    def forecast(
        self, train_df: pd.DataFrame, forecast_date: pd.Timestamp
    ) -> float:
        """Train LightGBM on the training window and forecast one step ahead.

        Args:
            train_df: Training data with feature columns and ``RV``.
            forecast_date: Date for which a forecast is produced.

        Returns:
            One-step-ahead RV forecast.
        """
        clean = train_df[self.features + ["RV"]].dropna()
        X_train = clean[self.features].values
        y_train = clean["RV"].values

        model = LGBMRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)
        self._model = model

        last_row = train_df.loc[:forecast_date].iloc[-1]
        x_new = pd.DataFrame([[last_row[c] for c in self.features]], columns=self.features)
        pred = float(model.predict(x_new)[0])
        return max(pred, 0.0)

    def feature_importance(self) -> pd.Series:
        """Return feature importances from the last fitted model.

        Returns:
            Series mapping feature name → importance (gain).

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return pd.Series(
            self._model.feature_importances_,
            index=self.features,
            name="importance",
        ).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Walk-forward engine
# ---------------------------------------------------------------------------


def walk_forward(
    df: pd.DataFrame,
    model: VolatilityModel,
    train_start: int,
    step: int = 1,
) -> pd.DataFrame:
    """Run strict expanding-window walk-forward forecasting.

    At each step *t* the model is trained on all data from the beginning
    up to (but not including) *t*, and produces a one-step-ahead forecast
    for date *t*.

    Args:
        df: Full feature DataFrame (must be sorted by date).
        model: Any object satisfying :class:`VolatilityModel`.
        train_start: Minimum number of observations before the first
            forecast is produced.
        step: Forecast every *step*-th day (default 1 = daily).

    Returns:
        DataFrame with columns ``Date``, ``Actual``, and ``Forecast``.
    """
    dates: list[pd.Timestamp] = []
    actuals: list[float] = []
    forecasts: list[float] = []

    forecast_indices = range(train_start, len(df), step)
    total = len(forecast_indices)

    for i, idx in enumerate(forecast_indices):
        forecast_date = df.index[idx]
        train = df.iloc[:idx]
        try:
            pred = model.forecast(train, forecast_date)
        except Exception:
            continue
        dates.append(forecast_date)
        actuals.append(float(df.iloc[idx]["RV"]))
        forecasts.append(pred)
        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f"  [{model.name}] {i + 1}/{total} forecasts done")

    return pd.DataFrame({"Date": dates, "Actual": actuals, "Forecast": forecasts})
