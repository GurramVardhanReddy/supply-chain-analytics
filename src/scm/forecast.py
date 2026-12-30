"""Weekly demand forecasts for the highest-volume products, compared on
held-out weeks against simple baselines."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def weekly_demand(sales: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    d = sales[sales["StockCode"].isin(codes)]
    w = (d.set_index("InvoiceDate").groupby("StockCode")["Quantity"]
         .resample("W-SUN").sum().unstack(0).fillna(0))
    # Drop the partial first and last weeks of the data.
    return w.iloc[1:-1]


def top_products(sales: pd.DataFrame, n: int = 10) -> list[str]:
    # Rank by number of weeks with sales x volume, so the list favours steady
    # sellers over one-off bulk orders.
    weeks_active = sales.groupby("StockCode")["InvoiceDate"].apply(lambda s: s.dt.to_period("W").nunique())
    qty = sales.groupby("StockCode")["Quantity"].sum()
    steady = weeks_active[weeks_active >= 90].index
    return qty.loc[steady].sort_values(ascending=False).head(n).index.tolist()


def wape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(actual - pred).sum() / np.abs(actual).sum())


def _holt_damped(train: pd.Series, h: int) -> np.ndarray:
    """Exponential smoothing with a damped trend (no seasonality)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(np.log1p(train.values), trend="add", damped_trend=True).fit()
    return np.clip(np.expm1(m.forecast(h)), 0, None)


def _fourier_design(t: np.ndarray, k: int = 3, period: float = 52.18) -> np.ndarray:
    cols = [np.ones_like(t, dtype=float), t / 52.0]
    for i in range(1, k + 1):
        cols += [np.sin(2 * np.pi * i * t / period), np.cos(2 * np.pi * i * t / period)]
    return np.column_stack(cols)


def _fourier_regression(train: pd.Series, h: int, k: int = 3) -> np.ndarray:
    """Log demand regressed on a linear trend and k pairs of annual sine/cosine
    terms. Captures yearly seasonality with fewer than two full years of
    history, which rules out a 52-week Holt-Winters model here."""
    n = len(train)
    t = np.arange(n + h, dtype=float)
    X = _fourier_design(t, k)
    beta, *_ = np.linalg.lstsq(X[:n], np.log1p(train.values), rcond=None)
    return np.clip(np.expm1(X[n:] @ beta), 0, None)


def forecast_models(train: pd.Series, h: int) -> dict[str, np.ndarray]:
    return {
        "naive_last_4wk_mean": np.repeat(train.iloc[-4:].mean(), h),
        "seasonal_naive_52wk": train.iloc[-52:-52 + h].values,
        "holt_damped_trend": _holt_damped(train, h),
        "trend_fourier_seasonal": _fourier_regression(train, h),
    }


def with_ensemble(fc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    fc = dict(fc)
    fc["ensemble_naive_holt"] = (fc["naive_last_4wk_mean"] + fc["holt_damped_trend"]) / 2
    return fc


def backtest(weekly: pd.DataFrame, horizon: int = 13, folds: int = 3) -> tuple[pd.DataFrame, dict]:
    """Rolling-origin backtest: the last `folds` blocks of `horizon` weeks are
    each forecast from the data before them."""
    rows, preds = [], {}
    n = len(weekly)
    for f in range(folds):
        cut = n - horizon * (folds - f)
        for code in weekly.columns:
            s = weekly[code]
            train, test = s.iloc[:cut], s.iloc[cut:cut + horizon]
            fc = with_ensemble(forecast_models(train, horizon))
            key = (f, code)
            preds[key] = {"actual": test, **{k: pd.Series(v, index=test.index) for k, v in fc.items()}}
            for name, p in fc.items():
                rows.append({"fold": f, "fold_start": test.index[0].date(), "StockCode": code, "model": name,
                             "wape": wape(test.values, p), "bias_pct": float((p.sum() - test.sum()) / test.sum())})
    return pd.DataFrame(rows), preds


def summarise(bt: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Portfolio WAPE: total absolute error over total demand across all products."""
    out = []
    for model in bt["model"].unique():
        err = sum(np.abs(p["actual"] - p[model]).sum() for p in preds.values())
        tot = sum(p["actual"].sum() for p in preds.values())
        wins = (bt.loc[bt.groupby(["fold", "StockCode"])["wape"].idxmin(), "model"] == model).sum()
        out.append({"model": model, "portfolio_wape": err / tot, "fold_product_wins": int(wins)})
    return pd.DataFrame(out).sort_values("portfolio_wape")
