import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scm import checks, forecast, inventory, load, suppliers  # noqa: E402


def _shipments():
    return pd.DataFrame({
        "ID": [1, 2, 3, 4],
        "Country": ["A", "A", "B", "B"],
        "Vendor": ["V1", "V1", "V2", "SCMS from RDC"],
        "Fulfill Via": ["Direct Drop", "Direct Drop", "Direct Drop", "From RDC"],
        "PQ First Sent to Client Date": ["Pre-PQ Process"] * 4,
        "PO Sent to Vendor Date": ["1/1/10", "2/1/10", "3/1/10", "N/A - From RDC"],
        "Scheduled Delivery Date": ["1-Mar-10", "1-Apr-10", "1-May-10", "1-Jun-10"],
        "Delivered to Client Date": ["1-Mar-10", "11-Apr-10", "1-May-10", "5-Jun-10"],
        "Delivery Recorded Date": ["1-Mar-10"] * 4,
        "Freight Cost (USD)": ["100", "Freight Included in Commodity Cost", "50", "See ASN-1 (ID#:1)"],
        "Weight (Kilograms)": ["10", "5", "0", "Weight Captured Separately"],
        "Line Item Value": [1000, 2000, 500, 300],
        "Shipment Mode": ["Air", "Air", "Truck", "Truck"],
        "Product Group": ["ARV"] * 4,
    })


def test_shipment_dates_both_formats_and_delay():
    sh = load.clean_shipments(_shipments())
    assert sh["PO Sent to Vendor Date"].iloc[0] == pd.Timestamp("2010-01-01")
    assert sh["Scheduled Delivery Date"].iloc[0] == pd.Timestamp("2010-03-01")
    assert list(sh["delay_days"]) == [0, 10, 0, 4]
    assert list(sh["on_time"]) == [True, False, True, False]
    assert sh["lead_time_days"].iloc[0] == 59
    assert pd.isna(sh["lead_time_days"].iloc[3])  # regional centre: no PO date


def test_text_in_numeric_columns_becomes_missing_and_zero_weight_skipped():
    sh = load.clean_shipments(_shipments())
    assert pd.isna(sh["freight_usd"].iloc[1])
    assert sh["freight_per_kg"].iloc[0] == 10
    assert pd.isna(sh["freight_per_kg"].iloc[2])  # weight 0 -> no rate


def test_scorecard_excludes_regional_centre_and_flags():
    sh = load.clean_shipments(_shipments())
    card = suppliers.vendor_scorecard(sh, min_shipments=1)
    assert "SCMS from RDC" not in card.index
    assert card.loc["V1", "on_time_rate"] == 0.5
    assert bool(card.loc["V1", "flag_review"]) and not bool(card.loc["V2", "flag_review"])


def test_shipment_checks_counts():
    raw = _shipments()
    qc = checks.shipment_checks(raw, load.clean_shipments(raw)).set_index("check")["rows"]
    assert qc["rows"] == 4 and qc["duplicate IDs"] == 0
    assert qc["freight not a number (bundled or cross-referenced)"] == 2


def _sales():
    return pd.DataFrame({
        "Invoice": ["1", "C2", "3", "4", "5", "5"],
        "StockCode": ["10001", "10001", "POST", "10002", "10003", "10003"],
        "Description": ["a", "a", "postage", "b", "c", "c"],
        "Quantity": [5, -5, 1, 0, 2, 2],
        "InvoiceDate": pd.to_datetime(["2010-01-04"] * 6),
        "Price": [2.0, 2.0, 18.0, 1.0, 3.0, 3.0],
        "Customer ID": [1.0, 1.0, np.nan, 2.0, np.nan, np.nan],
        "Country": ["UK"] * 6,
    })


def test_clean_sales_drops_cancellations_fees_zero_qty_and_duplicates():
    out = load.clean_sales(_sales())
    assert list(out["StockCode"]) == ["10001", "10003"]
    assert list(out["revenue"]) == [10.0, 6.0]


def test_wape():
    assert forecast.wape(np.array([10, 10]), np.array([5, 15])) == pytest.approx(0.5)


def test_models_return_horizon_and_non_negative():
    idx = pd.date_range("2010-01-03", periods=80, freq="W-SUN")
    rng = np.random.default_rng(0)
    s = pd.Series(100 + 20 * np.sin(np.arange(80) * 2 * np.pi / 52) + rng.normal(0, 5, 80), index=idx)
    fc = forecast.with_ensemble(forecast.forecast_models(s, 13))
    assert set(fc) >= {"naive_last_4wk_mean", "seasonal_naive_52wk", "holt_damped_trend", "ensemble_naive_holt"}
    for v in fc.values():
        assert len(v) == 13 and (np.asarray(v) >= 0).all()


def test_backtest_folds_do_not_overlap_training():
    idx = pd.date_range("2010-01-03", periods=100, freq="W-SUN")
    w = pd.DataFrame({"X": np.arange(100, dtype=float) + 1}, index=idx)
    bt, preds = forecast.backtest(w, horizon=13, folds=3)
    starts = sorted(bt["fold_start"].unique())
    assert len(starts) == 3 and starts[-1] == idx[-13].date()


def test_reorder_point_formula():
    r = inventory.reorder_points(pd.Series({"A": 100.0}), pd.Series({"A": 20.0}),
                                 lead_time_weeks=4, service_level=0.95)
    # 100*4 + 1.645*20*2 = 465.8
    assert r.loc["A", "reorder_point"] == 466
