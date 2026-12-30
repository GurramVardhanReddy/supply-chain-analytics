"""ABC-XYZ classification and reorder points.

The sales data has no stock levels, so stock turnover cannot be measured. The
reorder points below use an assumed supplier lead time and service level,
stated in the output, and the forecast error measured in the backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def abc_xyz(sales: pd.DataFrame, months: int = 12) -> pd.DataFrame:
    end = sales["InvoiceDate"].max()
    d = sales[sales["InvoiceDate"] > end - pd.DateOffset(months=months)]
    rev = d.groupby("StockCode")["revenue"].sum().sort_values(ascending=False)
    share = rev.cumsum() / rev.sum()
    abc = pd.cut(share, [0, 0.8, 0.95, 1.0], labels=["A", "B", "C"], include_lowest=True)
    weekly = (d.set_index("InvoiceDate").groupby("StockCode")["Quantity"]
              .resample("W-SUN").sum().unstack(0).fillna(0))
    cv = weekly.std() / weekly.mean()
    xyz = pd.cut(cv, [-np.inf, 0.5, 1.0, np.inf], labels=["X", "Y", "Z"])
    out = pd.DataFrame({"revenue": rev, "cum_share": share, "abc": abc,
                        "weekly_mean_qty": weekly.mean(), "weekly_cv": cv, "xyz": xyz})
    return out.dropna(subset=["abc"])


def reorder_points(forecast_weekly: pd.Series, weekly_error_sd: pd.Series,
                   lead_time_weeks: float = 2.0, service_level: float = 0.95) -> pd.DataFrame:
    z = norm.ppf(service_level)
    safety = z * weekly_error_sd * np.sqrt(lead_time_weeks)
    rop = forecast_weekly * lead_time_weeks + safety
    return pd.DataFrame({"forecast_weekly_qty": forecast_weekly, "forecast_error_sd": weekly_error_sd,
                         "safety_stock": safety.round(), "reorder_point": rop.round(),
                         "lead_time_weeks": lead_time_weeks, "service_level": service_level})
