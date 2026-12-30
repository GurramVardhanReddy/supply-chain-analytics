# Supply Chain Analytics: Supplier Performance, Demand Forecasting and Reorder Points

An end-to-end supply chain analysis on two public datasets, written as a business analyst would for a
procurement and operations team: clean and validate the data, score suppliers, forecast demand, set
reorder points and summarise the findings for management.

| Part | Data | Question |
|---|---|---|
| Supplier performance | USAID SCMS delivery history: **10,324** international shipment lines, **73** vendors, **43** countries, 2006-2015 | Which suppliers and shipping lanes deliver late, and how long do orders take? |
| Demand forecasting | UCI Online Retail II: **1,067,371** invoice lines from a UK online wholesaler, Dec 2009 - Dec 2011 | How well can weekly product demand be forecast, and which method should we use? |
| Inventory | Same sales data | Which products matter most, how variable is their demand, and when should we reorder? |

The two datasets are unrelated, so the supplier part and the demand part are separate analyses.

## Key findings

**Suppliers**
- **88.5%** of all shipments arrived on or before the scheduled date. Direct-from-vendor shipments did
  better (**94.7%**, 4,920 lines) than shipments from the programme's own regional distribution centres
  (**82.9%**, 5,404 lines), so the regional centres, not the vendors, are where most delays start.
- Three vendors sit 5+ points below the direct-drop average: **Aurobindo Pharma (85.9%)**, **Cipla (86.9%)**
  and **Orgenics (87.0%)**. Together they carry **32%** of direct shipments but **83%** of late direct
  shipments (215 of 259), so a review of those three would address most supplier lateness.
- When a direct shipment is late, it is late by a median of **13 days**. Median lead time from purchase
  order to delivery is **92 days**, with a long tail (90th percentile above 160 days for most large vendors).
- On-time delivery fell from **96-99%** in 2007-2009 to **76%** in 2011, then recovered to about **88%** by 2015.
- By shipping mode, **air** was on time 90.4% of the time at a median **$10.02/kg** freight, against
  **ocean** at 82.5% and **$1.68/kg**, a clear cost-versus-reliability trade-off.

**Demand forecasting** (10 steady high-volume products, rolling-origin backtest over three 13-week folds)

| Model | Portfolio WAPE | Fold-product wins (of 30) |
|---|---|---|
| Exponential smoothing, damped trend | **56.3%** | 10 |
| Average of naive and damped trend | 57.0% | 4 |
| Naive (last 4-week mean) | 61.2% | 7 |
| Trend + annual Fourier seasonality | 68.2% | 6 |
| Seasonal naive (same week last year) | 87.8% | 3 |

- Damped-trend smoothing cut portfolio error by about 5 points against the naive baseline.
- Copying last year's week was the worst method. Weekly demand for these products is driven by large,
  irregular wholesale orders, so last year's spikes rarely repeat in the same week.
- With under two years of history a 52-week Holt-Winters model cannot be fitted, so seasonality was
  tested with Fourier terms instead. It did not beat the simpler models here.

**Inventory**
- ABC analysis of the last 12 months: **811 of 3,758 products (22%)** produce **80%** of revenue
  (class A), and **1,989 (53%)** produce only **5%** (class C).
- Demand is volatile: only **4** class-A products have steady demand (weekly coefficient of variation
  below 0.5); **558** class-A products are highly variable (CV above 1). These need higher safety stock
  or closer review.
- Reorder points for the 10 forecast products use the damped-trend forecast, the backtest's measured
  forecast error, an **assumed 2-week supplier lead time** and a **95% service level**
  (`outputs/reorder_points.csv`). The data has no stock levels, so stock turnover cannot be measured.

**Recommendations for management**
1. Open a performance review with Aurobindo, Cipla and Orgenics, starting with lead-time commitments.
2. Look at the regional distribution centres' dispatch process before the vendors: that is where on-time
   delivery is lowest.
3. Use damped-trend smoothing as the default weekly forecast and track WAPE every month against the naive
   baseline.
4. Set safety stock by ABC-XYZ class, with the highest service level for class-A, highly variable products.

## Data quality checks

Every run checks both datasets first (`outputs/data_quality_checks.csv`):

| Dataset | Check | Rows |
|---|---|---|
| Shipments | duplicate IDs | 0 |
| Shipments | freight cost not a number (bundled into commodity cost or cross-referenced) | 4,126 |
| Shipments | PO date missing (regional-centre stock or not captured) | 5,732 |
| Shipments | negative lead time (set to missing) | 5 |
| Sales | cancellation lines | 19,494 |
| Sales | quantity <= 0 / price <= 0 | 22,950 / 6,207 |
| Sales | non-product codes (postage, fees, adjustments) | 6,093 |
| Sales | exact duplicate lines | 34,335 |
| Sales | rows kept after cleaning | 1,003,214 |

## Outputs

- `outputs/vendor_scorecard.csv`, `shipment_mode.csv`, `country_lanes.csv`, `yearly_trend.csv`
- `outputs/forecast_model_summary.csv`, `forecast_backtest_by_product.csv`
- `outputs/abc_xyz_classification.csv`, `abc_xyz_matrix.csv`, `reorder_points.csv`
- `outputs/kpis.json`: the KPI summary
- `outputs/charts/`: vendor on-time delivery, on-time by year, forecast examples, ABC
- `outputs/powerbi/` (built locally, not committed): star-schema tables for a Power BI dashboard
  (`fact_shipment`, `fact_sales_weekly`, `dim_product`, `dim_vendor`)

![Vendor on-time delivery](outputs/charts/vendor_on_time.png)
![Forecast examples](outputs/charts/forecast_examples.png)

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_all.py
pytest -q tests
```

## Stack

Python, pandas, statsmodels (exponential smoothing), NumPy, SciPy, matplotlib, pytest, GitHub Actions.

## Data sources and licences

- USAID, *Supply Chain Shipment Pricing Data* (SCMS delivery history), CC BY-ND 4.0. Used unmodified.
- Chen, D. (2019). *Online Retail II*. UCI Machine Learning Repository, CC BY 4.0.
