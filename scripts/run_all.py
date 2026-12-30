"""Run every analysis and write tables, charts, Power BI tables and a findings summary to outputs/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scm import checks, forecast, inventory, load, suppliers  # noqa: E402

OUT = ROOT / "outputs"
CH = OUT / "charts"
PBI = OUT / "powerbi"
for p in (OUT, CH, PBI):
    p.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
BLUE, GREY, RED = "#2a6fdb", "#9aa4b2", "#d1495b"

# ---------- Shipments ----------
raw_sh = pd.read_csv(load.RAW / "scms_delivery_history.csv")
sh = load.clean_shipments(raw_sh)
qc = [checks.shipment_checks(raw_sh, sh)]
card = suppliers.vendor_scorecard(sh)
mode = suppliers.by_dimension(sh, "Shipment Mode")
country = suppliers.by_dimension(sh, "Country")
trend = suppliers.yearly_trend(sh)
split = suppliers.fulfilment_split(sh)
split.to_csv(OUT / "fulfilment_split.csv")
card.to_csv(OUT / "vendor_scorecard.csv")
mode.to_csv(OUT / "shipment_mode.csv")
country.to_csv(OUT / "country_lanes.csv")
trend.to_csv(OUT / "yearly_trend.csv")

fig, ax = plt.subplots(figsize=(8, 4.6))
c = card.sort_values("on_time_rate")
ax.barh(c.index.str.slice(0, 38), c["on_time_rate"] * 100, color=[RED if f else BLUE for f in c["flag_review"]])
ax.axvline(card.attrs["direct_drop_on_time"] * 100, color=GREY, ls="--", lw=1, label="all direct-drop vendors")
ax.set_xlim(60, 101)
ax.set_xlabel("On-time delivery (%)")
ax.set_title("Direct-drop vendors with 30+ shipments (red: 5+ points below average)", fontsize=9)
ax.legend(loc="lower right", fontsize=8); fig.tight_layout(); fig.savefig(CH / "vendor_on_time.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(trend.index, trend["on_time_rate"] * 100, marker="o", color=BLUE)
ax.set_ylabel("On-time (%)"); ax.set_title("On-time delivery by scheduled year")
fig.tight_layout(); fig.savefig(CH / "on_time_by_year.png"); plt.close(fig)

# ---------- Sales ----------
raw_sales = load.load_sales_raw()
sales = load.clean_sales(raw_sales)
qc.append(checks.sales_checks(raw_sales, sales))
pd.concat(qc).to_csv(OUT / "data_quality_checks.csv", index=False)

codes = forecast.top_products(sales, 10)
weekly = forecast.weekly_demand(sales, codes)
H = 13
bt, preds = forecast.backtest(weekly, H, folds=3)
summary = forecast.summarise(bt, preds)
bt.to_csv(OUT / "forecast_backtest_by_product.csv", index=False)
summary.to_csv(OUT / "forecast_model_summary.csv", index=False)
names = sales.groupby("StockCode")["Description"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")

best = summary.iloc[0]["model"]
fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), sharex=False)
for ax, code in zip(axes.flat, codes[:4]):
    p = preds[(2, code)]; s = weekly[code]
    ax.plot(s.index[-60:], s.iloc[-60:], color=GREY, lw=1, label="actual")
    ax.plot(p[best].index, p[best], color=BLUE, lw=1.5, label=best)
    ax.plot(p["naive_last_4wk_mean"].index, p["naive_last_4wk_mean"], color=RED, lw=1, ls="--", label="naive")
    ax.set_title(f"{code} {str(names.get(code, ''))[:30].title()}", fontsize=8)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
axes.flat[0].legend(fontsize=7)
fig.suptitle(f"Weekly demand: last {H}-week fold of the backtest"); fig.tight_layout(); fig.savefig(CH / "forecast_examples.png"); plt.close(fig)

# Inventory: ABC-XYZ and reorder points from the best model's next-13-week forecast.
abc = inventory.abc_xyz(sales)
abc.to_csv(OUT / "abc_xyz_classification.csv")
mat = pd.crosstab(abc["abc"], abc["xyz"])
mat.to_csv(OUT / "abc_xyz_matrix.csv")
err_sd = pd.Series({c: float(pd.concat([preds[(f, c)]["actual"] - preds[(f, c)][best] for f in range(3)]).std())
                    for c in codes})
future = {c: float(np.mean(forecast.with_ensemble(forecast.forecast_models(weekly[c], H))[best])) for c in codes}
rop = inventory.reorder_points(pd.Series(future), err_sd)
rop.insert(0, "description", names.reindex(rop.index).values)
rop.insert(1, "abc", abc["abc"].reindex(rop.index).values)
rop.to_csv(OUT / "reorder_points.csv")

fig, ax = plt.subplots(figsize=(6, 3.2))
abc_rev = abc.groupby("abc", observed=True)["revenue"].sum() / abc["revenue"].sum() * 100
abc_cnt = abc.groupby("abc", observed=True).size() / len(abc) * 100
x = np.arange(3); ax.bar(x - 0.2, abc_cnt.values, 0.4, color=GREY, label="% of products")
ax.bar(x + 0.2, abc_rev.values, 0.4, color=BLUE, label="% of revenue")
ax.set_xticks(x, ["A", "B", "C"]); ax.legend(); ax.set_title("ABC classification, last 12 months")
fig.tight_layout(); fig.savefig(CH / "abc.png"); plt.close(fig)

# ---------- Power BI-ready tables (star schema) ----------
sh_fact = sh[["ID", "Country", "Vendor", "Shipment Mode", "Product Group", "Scheduled Delivery Date",
              "Delivered to Client Date", "delay_days", "on_time", "lead_time_days", "Line Item Value",
              "freight_usd", "weight_kg"]].rename(columns=lambda c: c.lower().replace(" ", "_"))
sh_fact.to_csv(PBI / "fact_shipment.csv", index=False)
sales_wk = (sales.set_index("InvoiceDate").groupby("StockCode")[["Quantity", "revenue"]]
            .resample("W-SUN").sum().reset_index())
sales_wk.to_csv(PBI / "fact_sales_weekly.csv", index=False)
dim_product = abc[["abc", "xyz", "weekly_cv"]].join(names.rename("description"), how="left")
dim_product.to_csv(PBI / "dim_product.csv")
pd.DataFrame({"vendor": sh["Vendor"].unique()}).to_csv(PBI / "dim_vendor.csv", index=False)

# ---------- KPI summary ----------
d = sh.dropna(subset=["delay_days"])
late = d[d["delay_days"] > 0]
kpi = {
    "shipments": int(len(sh)), "vendors": int(sh["Vendor"].nunique()), "countries": int(sh["Country"].nunique()),
    "years": f"{int(sh['year'].min())}-{int(sh['year'].max())}",
    "on_time_rate": round(float(d["on_time"].mean()), 4),
    "median_delay_days_when_late": float(late["delay_days"].median()),
    "direct_drop_on_time_rate": round(float(card.attrs["direct_drop_on_time"]), 4),
    "median_lead_time_days_direct_drop": float(sh["lead_time_days"].median()),
    "fulfilment_split": split.round(4).reset_index().to_dict(orient="records"),
    "vendors_scored": int(len(card)), "vendors_flagged": int(card["flag_review"].sum()),
    "sales_rows_raw": int(len(raw_sales)), "sales_rows_clean": int(len(sales)),
    "products_forecast": len(codes), "holdout_weeks": H,
    "model_summary": summary.round(4).to_dict(orient="records"),
    "abc_products": {k: int(v) for k, v in abc["abc"].value_counts().sort_index().items()},
    "abc_revenue_share": {k: round(float(v), 1) for k, v in abc_rev.items()},
}
(OUT / "kpis.json").write_text(json.dumps(kpi, indent=2))
print(json.dumps(kpi, indent=2))
print(card.round(3).to_string())
print(mode.round(3).to_string())
print(rop.round(1).to_string())
print(mat)
