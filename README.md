# 📦 Retail Demand Forecast & Stock Planner

**Predicts how much of each product a Walmart store will sell next month, and tells the planner when to reorder and how much, so shelves don't run empty and money isn't tied up in excess stock.**

Built on the **M5 Forecasting dataset**: real daily Walmart sales by product and store, 2011–2016. Uses Python, pandas, **DuckDB SQL**, **LightGBM** and a **Streamlit** dashboard.

![Dashboard: products at risk of running out](docs/dashboard_at_risk.png)

---

## Why this matters

Consumer-goods companies have to get detergent, razors and shampoo onto shelves **without running out** (lost sales, unhappy retailers) and **without holding too much stock** (cash tied up, warehouse cost, expiry). That trade-off is the daily job of demand planning and supply chain teams. This project builds a small version of that workflow from start to finish:

| Step | Question it answers | How |
|---|---|---|
| 1. Clean | *What did we actually sell?* | DuckDB SQL: unpivot, join calendar and prices, remove pre-launch zeros, flag stock-outs and closed days |
| 2. Forecast | *How much will we sell in the next 28 days?* | One global LightGBM model across all products, back-tested against the methods planners already use |
| 3. Plan | *How much buffer do we need, and when do we reorder?* | ABC classes, safety stock, reorder point, order-up-to level |
| 4. Act | *Which products are about to run out?* | Risk ranking, projected stock-out dates, suggested order quantities, CSV export |

## Results on the real Walmart data

**Scope:** store **CA_1** (California), all 3 categories (Foods, Household, Hobbies), **3,049 products**, 2 years of training history. **Back-test:** the last 28 days (25 Apr – 22 May 2016) were hidden from the model, forecast, and compared with what actually sold.

| Method | RMSE (daily) | Bias | WAPE monthly, per product | WAPE daily, per department | **WAPE monthly, per department** |
|---|---:|---:|---:|---:|---:|
| **LightGBM (this project)** | **2.19** | **−1.3%** | **26.3%** | **7.1%** | **3.7%** |
| Moving average (last 28 days) | 2.34 | −5.5% | 28.9% | 17.3% | 6.6% |
| Naive (repeat last month) | 2.92 | −5.5% | 28.9% | 10.8% | 6.6% |
| Same period last year | 3.17 | −7.2% | 42.5% | 11.9% | 8.6% |

What this shows:
- **At department level, the forecast error drops from 6.6% to 3.7% (−44%).** That's the level a manufacturer like P&G or a distribution centre plans production and trucks with.
- **Per product, the gain is smaller (28.9% → 26.3%).** That's expected: 56% of product-days have zero sales, so single-product daily sales are mostly random 0s, 1s and 2s. The model can't predict that noise, and safety stock exists to absorb it.
- **Bias falls from −5.5% to −1.3%.** The simple methods under-forecast systematically, which in practice means empty shelves. The model is almost unbiased.

The plan it produces for the 28 days from 23 May 2016: **229 products critical** (will run out before a new delivery can arrive), **390 to reorder now**, 443 to reorder at the next weekly review, 1,666 fine, 321 overstocked.

<table>
<tr>
<td><img src="docs/product_drilldown.png" alt="Product drill-down"></td>
<td><img src="docs/forecast_accuracy.png" alt="Forecast accuracy"></td>
</tr>
<tr>
<td align="center"><i>A household product: forecast, and shelf stock with and without the suggested order</i></td>
<td align="center"><i>Model vs. baselines; the back-test month at store level</i></td>
</tr>
</table>

### Things I tested and what I learned

**Model tuning** (monthly product WAPE in the back-test, lower is better):

| Experiment | WAPE |
|---|---:|
| Starting point (learning rate 0.05, 127 leaves) | 26.5% |
| Slower learning rate (0.02) | 26.5% |
| Poisson instead of Tweedie loss | 26.4% |
| Larger trees + more randomness ("M5-style" settings) | 26.3% |
| M5-style + 3 years instead of 2 years of history | 26.3% |
| M5-style + price vs. regular price | 26.3% |
| M5-style + department-level demand and momentum features | 26.4% (bias −0.1%) |
| M5-style + **days to/since holidays, days since last sale** | **26.0%** |

Hyperparameters barely matter here; better features help a bit more. The final configuration uses the M5-style settings plus holiday, intermittency and regular-price features, and scores 26.3% in the full pipeline run. Differences under about 0.3 points are within run-to-run noise, so the honest summary is "roughly 9% better than the best simple method per product, 44% better per department".

**A rule that looked sensible but failed the test.** 28 products had sold nothing for 8+ weeks, and the model forecast some of them back to life. One showed a jump to 20 units on day 1 because it sold well exactly one year earlier. My first idea was to call them "inactive": forecast 0, no orders. The back-test said no: **117 of the 129 products that had 8 weeks without sales at the back-test cut-off sold again within a month**, and zeroing them made department-level error worse (3.7% → 5.1%). In this data a long run of zeros mostly means a **long stock-out, not a delisting**, and forecasting 0 would keep those shelves empty. So the forecast is kept, and these products get a **⚠️ check supply** flag: a planner confirms with the supplier before ordering. The pipeline recalculates this evidence on every run.

---

## Quick start (macOS / Linux)

Requires **Python 3.10–3.13** and a free **Kaggle account**.

```bash
# 1. set up
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Get the Walmart data (once).** The files can't be included in this repo (Kaggle's terms).
1. Sign in to Kaggle and accept the rules on the [M5 competition page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules) (Kaggle may ask you to verify a phone number).
2. Either download `m5-forecasting-accuracy.zip` from the [Data tab](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and drop the zip into `data/raw/` (no need to unzip, the pipeline does it), **or** set up a [Kaggle API token](https://www.kaggle.com/settings) and run `bash scripts/download_m5.sh`.

```bash
# 3. clean -> forecast -> stock plan (~2-3 minutes, ~4 GB RAM)
python -m stockplanner.pipeline

# 4. open the dashboard (http://localhost:8501)
streamlit run streamlit_app.py

# 5. run the tests
python -m pytest -q
```

Or with `make`: `make setup data pipeline dashboard`.

> **Mac + LightGBM:** if you see `Library not loaded: libomp.dylib`, run `brew install libomp` once.

**Change the scope** in `config.yaml`. Every setting lives there (lead times, service levels, model parameters):

```yaml
data:
  stores: [CA_1, TX_1, WI_1]   # one store per state; [] = all 10 stores (needs 16+ GB RAM)
  categories: [HOUSEHOLD]      # e.g. household products only
```

---

## Architecture

```mermaid
flowchart LR
    A[M5 CSV files<br/>sales · calendar · prices] -->|DuckDB SQL<br/>sql/01_load_and_clean.sql| B[(DuckDB warehouse)]
    B --> C[Feature engineering<br/>lags · rolling means · price · events]
    C --> D[LightGBM<br/>back-test + final model]
    D -->|28-day forecast + error σ| E[Stock planner<br/>ABC · safety stock · ROP]
    E -->|inventory_plan + SQL views| B
    B --> F[Streamlit dashboard<br/>at-risk list · drill-down · what-if]
```

```
├── config.yaml                 # every parameter: scope, model, service levels, lead times
├── streamlit_app.py            # dashboard
├── stockplanner/
│   ├── data.py                 # load M5 into DuckDB (also unpacks the Kaggle zip)
│   ├── features.py             # model features (all leak-free)
│   ├── forecast.py             # LightGBM, back-test, baselines, metrics
│   ├── inventory.py            # ABC, safety stock, reorder point, risk
│   ├── pipeline.py             # runs everything: python -m stockplanner.pipeline
│   └── sample_data.py          # small synthetic M5-format data, used only by the tests
├── sql/
│   ├── 01_load_and_clean.sql   # cleaning in SQL (unpivot, joins, window functions)
│   └── 02_views.sql            # reporting views: v_at_risk, v_category_summary, v_check_supply
├── scripts/download_m5.sh      # Kaggle download
├── tests/                      # 22 tests: maths, cleaning, leakage, pipeline, dashboard
└── .github/workflows/ci.yml    # runs the tests on every push
```

The results can be queried with SQL, which is handy for Power BI or Tableau too:

```bash
python -c "import duckdb; duckdb.connect('data/warehouse.duckdb').sql('SELECT * FROM v_at_risk LIMIT 10').show()"
```

---

## Method

### 1. Data cleaning (DuckDB SQL)
- The M5 sales file is *wide*: one column per day (d_1 … d_1941). SQL `UNPIVOT` turns it into one row per product × store × day (5.9M rows for CA_1, of which 3.35M are kept for the modelling window).
- **Pre-launch zeros removed.** Before a product's first sale it wasn't on the shelf, so those zeros aren't real zero demand.
- **Store-closed days** (Christmas) are flagged; the forecast for those days is 0.
- **Probable stock-outs** are flagged: ≥ 7 zero days in a row for a product that normally sells ≥ 2 a day (72,637 product-days in CA_1). Those zeros are lost sales, not low demand, so they're left out of training.
- Weekly prices are joined in and any missing week is forward-filled.

### 2. Forecast (LightGBM)
- **One global model** for all products (instead of thousands of small models): it learns shared patterns such as weekends, holidays, SNAP days and promotions, and is fast.
- Features: sales lags (28–364 days), rolling means and volatility, share of zero days, days since the last sale, price vs. the product's regular price, week-on-week price change (promotions), price vs. the department, weekday, month, SNAP days, holidays and the distance to them, and product/department/store IDs.
- **Every demand feature is lagged ≥ 28 days**, so the whole month is predicted in one go without feeding predictions back in, and nothing from the future leaks in (covered by a unit test).
- **Tweedie loss**, which suits retail counts with many zeros.
- **Honest back-test:** early stopping uses the 28 days *before* the hidden month, so the reported accuracy comes from data the model has never seen.

### 3. Stock planning
Products are ABC-classified by revenue per store (**A** = top 80% of revenue → 98% service level, **B** = next 15% → 95%, **C** = rest → 90%).

| Quantity | Formula |
|---|---|
| Demand during lead time | D_L = sum of the daily forecasts over the next L days |
| Safety stock | SS = z · √(L · σ_d² + d̄² · σ_L²) |
| Reorder point | ROP = D_L + SS |
| Order-up-to level | OUT = forecast over (L + review period) + SS |
| Suggested order | Q = OUT − on hand (when on hand ≤ ROP) |
| Stock-out risk | P(demand over the lead time > on hand) |

σ_d is the product's **actual forecast error from the back-test**, so products that are harder to forecast automatically get more buffer. σ_L covers supplier delivery delays.

**Risk levels:** 🔴 *Critical*: stock runs out before a delivery ordered today can arrive · 🟠 *Reorder now*: at or below the reorder point · 🟡 *Next review*: will cross the reorder point before the next weekly check · 🟢 *OK* · 🔵 *Overstock*: more than 60 days of cover · ⚠️ *Check supply*: no sales for 8+ weeks.

### 4. Dashboard
- **At-risk products:** ranked list with order quantities, stock-out dates and risk %, downloadable as CSV.
- **Drill-down:** history, back-test and forecast, plus the shelf projected with and without the suggested order.
- **What-if:** change service levels or lead times in the sidebar and the entire plan recalculates instantly.
- **Stock health**, **forecast accuracy** and **method / data-quality** tabs.

---

## Assumptions and limitations

- **M5 has sales and prices, but no inventory data.** Current stock is therefore simulated reproducibly (seeded: 5–55 days of cover, at least 2 units on a stocked shelf, with some empty shelves and some overstock). Put a real `data/raw/inventory.csv` (`store_id,item_id,on_hand`) in place and it's used automatically. The risk counts above depend on this simulation; the forecast results don't.
- **Lead times** per category (Foods 5, Household 7, Hobbies 10 days) are assumptions set in `config.yaml`.
- **Sales ≠ demand:** during stock-outs, unmet demand isn't recorded. Flagging probable stock-outs reduces the effect but can't remove it completely.
- The M5 data ends on 22 May 2016, so "next month" means 23 May – 19 June 2016.
- The automated tests (and GitHub Actions) use a small **synthetic** dataset in the M5 file format, because the Kaggle files can't be stored in the repo. All results above come from the real data.

## Possible next steps
- Probabilistic forecasts (quantile regression) instead of a single number plus σ.
- Several back-test windows instead of one, for more robust accuracy numbers.
- Pack sizes, minimum order quantities and supplier truck capacity.
- Forecast at distribution-centre level (the manufacturer's view) across all 10 stores.

## Data source
[M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy), Kaggle / University of Nicosia (Makridakis Open Forecasting Center), data provided by Walmart. Used for non-commercial, educational purposes under the competition rules. The data files are not included in this repository.
