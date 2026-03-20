# Volatility Forecasting Pipeline

Benchmarked GARCH(1,1), HAR-RV, and LightGBM on realised volatility forecasting; evaluated using QLIKE loss and Diebold-Mariano significance tests under walk-forward validation.

## Motivation

Accurate volatility forecasts are central to option pricing, portfolio risk management, and dynamic hedging. This project compares three approaches spanning classical econometrics (GARCH), reduced-form time-series models (HAR-RV), and machine learning (LightGBM) on the task of one-step-ahead realised volatility prediction for S&P 500 ETF (SPY).

The goal is not to declare a single "best" model but to provide a rigorous, reproducible comparison that highlights the trade-offs between model complexity, interpretability, and out-of-sample accuracy.

## Data

- **Source**: Daily OHLCV for SPY from Yahoo Finance (2010-01-01 to 2023-12-31); VIX index from FRED.
- **Realised Volatility (RV)**: 21-day rolling standard deviation of log returns, annualised (×√252). This serves as the primary forecast target.
- **Parkinson Volatility**: High-low range estimator (Parkinson 1980). More efficient than close-to-close under the assumption of zero drift and no jumps.
- **Garman-Klass Volatility**: OHLC-based estimator (Garman & Klass 1980). Uses all four price points for a more efficient variance estimate.

The Parkinson and Garman-Klass estimators are computed as additional RV proxies and can be substituted as the forecast target for robustness checks.

## Models

### GARCH(1,1)

The workhorse of conditional volatility modelling. Fitted via MLE using the `arch` library on scaled log returns. The one-step-ahead conditional variance forecast is converted to annualised volatility. GARCH captures volatility clustering but assumes a parametric form for the variance dynamics.

### HAR-RV (Heterogeneous Autoregressive)

Corsi (2009). A simple OLS regression of RV on three components:

- **Daily**: RV_{t-1}
- **Weekly**: mean RV over [t-5, t-1]
- **Monthly**: mean RV over [t-21, t-1]

Implemented from scratch using NumPy/statsmodels. The HAR-RV captures the multi-scale persistence of volatility (short-term traders, medium-term portfolio rebalancers, long-term investors) without the complexity of fractional integration models.

### LightGBM

Gradient-boosted decision trees trained on an expanded feature set:

- Lagged RV (1, 5, 21 days)
- VIX level (from FRED)
- Day-of-week and month indicators
- Rolling skewness and kurtosis of returns (21-day window)

LightGBM can capture nonlinear relationships and feature interactions that linear models miss, at the cost of interpretability and the risk of overfitting without careful regularisation.

## Evaluation Methodology

### Walk-Forward Validation

All evaluation uses strict expanding-window walk-forward validation. At each step *t*, the model is trained on all data from the beginning up to *t-1* and produces a one-step-ahead forecast for date *t*. There is no in-sample evaluation and no random train/test split — this mirrors the information set available to a real-time forecaster.

The first forecast is produced after a minimum training window of 504 observations (~2 years).

### Loss Metrics

| Metric | Description |
|--------|-------------|
| **QLIKE** | Quasi-likelihood loss. The standard loss function in the volatility forecasting literature (Patton 2011). Robust to noise in the volatility proxy and consistent for ranking forecasts. Primary metric. |
| **RMSE** | Root Mean Squared Error. Penalises large errors heavily. |
| **MAE** | Mean Absolute Error. More robust to outliers than RMSE. |

### Statistical Testing

Pairwise **Diebold-Mariano tests** (Diebold & Mariano 1995) assess whether differences in QLIKE loss between models are statistically significant. The test uses Newey-West HAC standard errors to account for serial correlation in forecast errors.

## Usage

```bash
pip install -r requirements.txt
python main.py --ticker SPY --start 2010-01-01 --end 2023-12-31
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--ticker` | `SPY` | Equity ticker symbol |
| `--start` | `2010-01-01` | Sample start date |
| `--end` | `2023-12-31` | Sample end date |
| `--train-min` | `504` | Minimum training window size |

### Output

Results are saved to `output/`:

- `metrics.csv` — QLIKE, RMSE, MAE for each model
- `dm_tests.csv` — Diebold-Mariano test statistics and p-values
- `forecast_vs_realised.png` — Forecast overlay plots
- `residual_analysis.png` — Residual time series and error distributions
- `feature_importance.png` — LightGBM feature importance chart

## Project Structure

```
├── data.py            # Data download and RV computation
├── features.py        # Feature engineering
├── models.py          # GARCH, HAR-RV, LightGBM implementations
├── evaluation.py      # QLIKE, RMSE, MAE, Diebold-Mariano test
├── visualisation.py   # Plotting utilities
├── main.py            # CLI entrypoint
├── requirements.txt   # Python dependencies
└── README.md
```

## Key Findings

Results will vary depending on the sample period, but typical patterns observed in the literature:

- **HAR-RV** tends to perform strongly on QLIKE, benefiting from the multi-scale structure of volatility persistence. Its simplicity is a feature — fewer parameters means less overfitting.
- **GARCH(1,1)** provides competitive forecasts but can lag during rapid volatility regime changes (e.g., March 2020) because the conditional variance updates gradually.
- **LightGBM** can outperform on RMSE/MAE when the feature set captures regime information (VIX level, higher moments), but may underperform on QLIKE if calibration in the tails is poor.
- Diebold-Mariano tests often show that differences between HAR-RV and LightGBM are not statistically significant at conventional levels, while both may significantly outperform GARCH.

## Limitations

- **RV proxy**: The 21-day rolling standard deviation is a noisy estimator of true integrated variance. Higher-frequency data (5-min returns) would yield a more precise RV target but is not freely available via yfinance.
- **Single asset**: Results are for SPY only. Cross-asset generalisation is not tested.
- **No regime-switching**: None of the models explicitly account for volatility regimes. A Markov-switching GARCH or regime-aware ensemble could improve performance during structural breaks.
- **No transaction costs**: The evaluation is purely statistical. Translating forecast accuracy into economic value (e.g., variance risk premium trading, option hedging) is left for future work.
- **GARCH refitting cost**: GARCH is refit via MLE at every step of the walk-forward, which is computationally expensive. In production, one might refit less frequently.

## References

- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196.
- Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Garman, M.B. & Klass, M.J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*, 53(1), 67–78.
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *Journal of Business*, 53(1), 61–65.
- Patton, A.J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256.
