"""Data-quality checks run before any analysis. Each check returns a count of
offending rows so the report can show what was found and what was removed."""
from __future__ import annotations

import pandas as pd


def shipment_checks(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("shipments", "rows", len(raw)),
        ("shipments", "duplicate IDs", int(raw["ID"].duplicated().sum())),
        ("shipments", "missing scheduled date", int(clean["Scheduled Delivery Date"].isna().sum())),
        ("shipments", "missing delivered date", int(clean["Delivered to Client Date"].isna().sum())),
        ("shipments", "PO date missing (regional-centre stock or not captured)", int(clean["PO Sent to Vendor Date"].isna().sum())),
        ("shipments", "freight not a number (bundled or cross-referenced)", int(clean["freight_usd"].isna().sum())),
        ("shipments", "weight not a number", int(clean["weight_kg"].isna().sum())),
        ("shipments", "negative lead time (set to missing)",
         int(((clean["Delivered to Client Date"] - clean["PO Sent to Vendor Date"]).dt.days < 0).sum())),
    ]
    return pd.DataFrame(rows, columns=["dataset", "check", "rows"])


def sales_checks(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    inv = raw["Invoice"].astype(str)
    code = raw["StockCode"].astype(str).str.upper().str.strip()
    rows = [
        ("sales", "rows", len(raw)),
        ("sales", "cancellation lines", int(inv.str.startswith("C").sum())),
        ("sales", "quantity <= 0", int((raw["Quantity"] <= 0).sum())),
        ("sales", "price <= 0", int((raw["Price"] <= 0).sum())),
        ("sales", "non-product codes (postage, fees, adjustments)", int((~code.str.match(r"^\d{5}")).sum())),
        ("sales", "exact duplicate lines", int(raw.duplicated().sum())),
        ("sales", "missing customer ID (kept: demand still real)", int(raw["Customer ID"].isna().sum())),
        ("sales", "rows kept after cleaning", len(clean)),
    ]
    return pd.DataFrame(rows, columns=["dataset", "check", "rows"])
