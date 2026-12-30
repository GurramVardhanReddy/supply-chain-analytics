"""Load and clean the two public datasets.

* USAID Supply Chain Management System (SCMS) delivery history: 10,324 shipment
  lines of health commodities to 43 countries from 73 vendors, 2006-2015.
* UCI Online Retail II: about 1.07M invoice lines from a UK-based online
  wholesaler, Dec 2009 - Dec 2011.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

SCMS_DATE_COLS = [
    "PQ First Sent to Client Date",
    "PO Sent to Vendor Date",
    "Scheduled Delivery Date",
    "Delivered to Client Date",
    "Delivery Recorded Date",
]


def _to_number(s: pd.Series) -> pd.Series:
    """SCMS stores text such as 'Freight Included in Commodity Cost' or
    'See ASN-93 (ID#:1281)' in numeric columns. Those become NaN."""
    return pd.to_numeric(s, errors="coerce")


def clean_shipments(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in SCMS_DATE_COLS:
        # Two formats appear ('2-Jun-06' and '6/2/06'). Non-dates such as
        # 'Date Not Captured' or 'N/A - From RDC' become NaT.
        a = pd.to_datetime(out[c], format="%d-%b-%y", errors="coerce")
        b = pd.to_datetime(out[c], format="%m/%d/%y", errors="coerce")
        out[c] = a.fillna(b)
    out["freight_usd"] = _to_number(out["Freight Cost (USD)"])
    out["weight_kg"] = _to_number(out["Weight (Kilograms)"])
    out["delay_days"] = (out["Delivered to Client Date"] - out["Scheduled Delivery Date"]).dt.days
    out["on_time"] = out["delay_days"] <= 0
    out["lead_time_days"] = (out["Delivered to Client Date"] - out["PO Sent to Vendor Date"]).dt.days
    # A lead time below zero means a data-entry error, not a real shipment.
    out.loc[out["lead_time_days"] < 0, "lead_time_days"] = np.nan
    valid_weight = out["weight_kg"] > 0
    out["freight_per_kg"] = np.where(valid_weight, out["freight_usd"] / out["weight_kg"], np.nan)
    out["year"] = out["Scheduled Delivery Date"].dt.year
    return out


def load_shipments(path: Path | None = None) -> pd.DataFrame:
    path = path or RAW / "scms_delivery_history.csv"
    return clean_shipments(pd.read_csv(path))


def clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Keep real product sales: drop cancellations (invoice starting 'C'),
    non-positive quantities or prices, non-product codes (postage, fees,
    manual adjustments) and exact duplicate lines."""
    out = df.copy()
    out["Invoice"] = out["Invoice"].astype(str)
    out["StockCode"] = out["StockCode"].astype(str).str.upper().str.strip()
    is_cancel = out["Invoice"].str.startswith("C")
    non_product = ~out["StockCode"].str.match(r"^\d{5}")
    keep = ~is_cancel & (out["Quantity"] > 0) & (out["Price"] > 0) & ~non_product
    out = out[keep].drop_duplicates()
    out["revenue"] = out["Quantity"] * out["Price"]
    return out


def load_sales_raw() -> pd.DataFrame:
    cache = RAW / "online_retail_ii.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    sheets = pd.read_excel(
        RAW / "online_retail_II.xlsx",
        sheet_name=None,
        dtype={"Invoice": str, "StockCode": str, "Description": str},
    )
    df = pd.concat(sheets.values(), ignore_index=True)
    df.to_parquet(cache, index=False)
    return df


def load_sales() -> pd.DataFrame:
    return clean_sales(load_sales_raw())
