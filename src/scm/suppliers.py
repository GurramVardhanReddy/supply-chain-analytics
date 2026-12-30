"""Supplier and lane performance from shipment records."""
from __future__ import annotations

import pandas as pd


RDC = "SCMS from RDC"


def vendor_scorecard(sh: pd.DataFrame, min_shipments: int = 30, flag_gap: float = 0.05) -> pd.DataFrame:
    """Direct-drop vendors only. 'SCMS from RDC' is the programme's own regional
    distribution centres, not a supplier, so it is scored separately."""
    d = sh.dropna(subset=["delay_days"])
    d = d[d["Vendor"] != RDC]
    g = d.groupby("Vendor")
    card = pd.DataFrame({
        "shipments": g.size(),
        "on_time_rate": g["on_time"].mean(),
        "median_delay_days_when_late": g["delay_days"].apply(lambda s: s[s > 0].median()),
        "median_lead_time_days": g["lead_time_days"].median(),
        "p90_lead_time_days": g["lead_time_days"].quantile(0.9),
        "line_value_usd": g["Line Item Value"].sum(),
        "median_freight_per_kg": g["freight_per_kg"].median(),
        "countries_served": g["Country"].nunique(),
    })
    card = card[card["shipments"] >= min_shipments].sort_values("shipments", ascending=False)
    overall = d["on_time"].mean()
    # Flag vendors at least flag_gap below the direct-drop on-time rate.
    card["flag_review"] = card["on_time_rate"] < overall - flag_gap
    card.attrs["direct_drop_on_time"] = overall
    return card


def fulfilment_split(sh: pd.DataFrame) -> pd.DataFrame:
    d = sh.dropna(subset=["delay_days"])
    g = d.groupby("Fulfill Via")
    late = d[d["delay_days"] > 0].groupby("Fulfill Via")["delay_days"].median()
    return pd.DataFrame({"shipments": g.size(), "on_time_rate": g["on_time"].mean(),
                         "median_delay_days_when_late": late,
                         "median_lead_time_days": g["lead_time_days"].median()})


def by_dimension(sh: pd.DataFrame, col: str, min_shipments: int = 30) -> pd.DataFrame:
    d = sh.dropna(subset=["delay_days"])
    g = d.groupby(col)
    out = pd.DataFrame({
        "shipments": g.size(),
        "on_time_rate": g["on_time"].mean(),
        "median_lead_time_days": g["lead_time_days"].median(),
        "median_freight_per_kg": g["freight_per_kg"].median(),
        "freight_usd_total": g["freight_usd"].sum(),
    })
    return out[out["shipments"] >= min_shipments].sort_values("shipments", ascending=False)


def yearly_trend(sh: pd.DataFrame) -> pd.DataFrame:
    d = sh.dropna(subset=["delay_days"])
    g = d.groupby("year")
    return pd.DataFrame({"shipments": g.size(), "on_time_rate": g["on_time"].mean(),
                         "median_lead_time_days": g["lead_time_days"].median()})
