# 📊 Amazon India Sales Analytics: SQL dashboard + AI analyst + ML on 129k real orders

An end-to-end analytics project on a real **Amazon India sales report** from an ethnic-wear seller
(128,975 order lines, 31 Mar – 29 Jun 2022, shipped to 36 states and union territories). It cleans messy
raw data with SQL, analyses sales, cancellations, sizes, fulfilment and geography, and presents the
results in an interactive dashboard with written business recommendations. Amounts are in ₹.

It also has an **AI analyst** that answers questions in plain English (or Hindi / Hinglish) by writing and
running SQL, and a **machine learning model** that flags orders likely to be cancelled.

**Stack:** SQL (DuckDB) · Python · pandas · Plotly · Streamlit (dark theme) · scikit-learn · Gemini / OpenAI API · pytest · GitHub Actions

![Dashboard overview](docs/overview.png)

## Key findings

| | Finding | Recommendation |
|---|---|---|
| 💰 | **₹7.03 crore** net revenue from 120,254 orders; average order value **₹712** | |
| 🗺️ | **South India brings 40%** of revenue; the top 5 states make up 56%; Bengaluru alone brings ₹66.5 lakh (9.5%) | Fast delivery and stock near Bengaluru, Hyderabad, Mumbai and Delhi NCR; test growth in Bihar, Rajasthan and West Bengal |
| ❌ | **14.3% of orders are cancelled**: 17.5% for merchant-shipped orders vs 12.9% for Amazon-fulfilled ones; 6.7% of shipped merchant orders are returned | Move best-sellers to Amazon fulfilment (FBA); confirm stock and dispatch faster on merchant orders |
| 👗 | **Set and Kurta make up 77%** of revenue | Deep stock in top designs; cross-sell Dupattas and Bottoms |
| 📏 | Cancellations fall with size, **from 16.7% (XS) to 12.6% (3XL)**; returns follow the same pattern | Better size charts for XS/S; plan stock around the M–XL core (51% of units) |
| 📉 | Revenue per day **fell 15%** from April (₹8.6 L) to June (₹7.3 L) while order value rose | Fewer orders, not smaller ones: investigate traffic; plan for wedding season and Diwali |
| 🏷️ | Promoted orders are worth **16% more** (₹741 vs ₹639) | Confirm with an A/B test before scaling discounts (see caveats) |

The full write-up is in [`reports/insights.md`](reports/insights.md). It is generated from the data by
`scripts/generate_report.py`, so every number can be reproduced.

## Dashboard

| Tab | What it shows |
|---|---|
| **Overview** | KPI cards with period-over-period change, daily revenue with a 7-day moving average and **unusual days flagged automatically**, revenue per day by month, weekday pattern, order status breakdown |
| **States & cities** | Revenue share by region, bubble map of India, top states and cities, full state table |
| **Products & sizes** | Revenue by category, units by size, cancellation rate by size, category × size heatmap, SKU Pareto curve, top SKUs |
| **Fulfilment & cancellations** | Amazon-fulfilled (FBA) vs merchant-shipped (Easy Ship): orders, cancellations, returns, trend, and a **what-if simulator** for moving merchant orders to FBA |
| **Promotions & B2B** | Order value with vs without promotions; business vs consumer orders |
| **Insights** | The findings above, recalculated live for the current filters |
| **AI Analyst** | Ask questions in plain English / Hindi / Hinglish; get SQL, a chart and a checked answer |
| **Cancellation risk (ML)** | Model results, risk groups, feature importance and a form to score a new order |
| **SQL explorer** | The SQL behind every chart, plus a read-only box to run your own queries |

Filters for date range, state, category and fulfilment method apply to every tab.

| States & cities | Products & sizes |
|---|---|
| ![States](docs/states.png) | ![Products](docs/products_sizes.png) |
| **Fulfilment what-if** | **SQL explorer** |
| ![Fulfilment](docs/fulfilment.png) | ![SQL explorer](docs/sql_explorer.png) |

## More analysis built in

**Unusual-day detection.** Each day's revenue is compared with the median of the previous 7 days, using a
robust z-score (median absolute deviation, so one big day doesn't hide the next). It flags a spike on
**2–4 May 2022**, 23–33% above normal. Eid al-Fitr and Akshaya Tritiya both fell on 3 May 2022, a likely
reason for buying ethnic wear. It also flags **29 June**, the last day in the data, which is only partly recorded.

**What-if simulator.** Merchant-shipped orders are cancelled more often (17.5% vs 12.9%). Sliders set how many
merchant orders move to Amazon fulfilment and how much of that gap you believe would close. With the cautious
defaults (half the orders, half the gap) about **424 cancellations** and **₹3.1 lakh** of revenue are saved over
the 3 months (≈ ₹12 lakh a year), before FBA fees.

## 🤖 AI Analyst: ask the data in plain English

Type a question such as *"Compare the cancellation rate of Amazon and merchant orders by month"* or
*"Karnataka mein sabse zyada kaunsi category bikti hai?"*. The app:

1. **Writes SQL.** The LLM (Google Gemini by default, or OpenAI) gets the table schema, the business
   definitions (what counts as revenue, cancellation rate, return rate) and a few worked examples, and
   returns a DuckDB query plus a chart suggestion as JSON.
2. **Runs it safely.** Only one read-only `SELECT` is allowed, with a row limit. Underneath, the data is
   loaded into memory and DuckDB's file and network access is switched off and locked, so even a
   query that slips past the checks can't read files on the machine or reach the internet.
3. **Fixes its own mistakes.** If DuckDB rejects the query, the error message goes back to the model
   for one correction.
4. **Answers from the result only.** A second call explains the result table in 2–4 sentences.
5. **Checks the numbers.** Every number in the answer is matched against the result table. Anything
   that can't be found is flagged on screen, so a made-up figure is visible.

You also see the chart, the SQL and the data (with CSV download). Follow-up questions such as
*"now only for Kurta"* use the earlier question as context, and the sidebar filters apply.
It declines questions the data can't answer (profit, customer age…) instead of guessing.
Without an API key it still works in an offline mode that maps the question to the closest built-in
analysis. The **Insights** tab can also write a short **AI executive summary** from the computed findings.

## 🎯 Machine learning: which orders will be cancelled?

![Cancellation risk model](docs/ml_cancellation_risk.png)

One order in seven is cancelled. The model scores each new order so the seller can check the riskiest
ones first (confirm stock, dispatch faster).

| Step | Choice and reason |
|---|---|
| Features | Only what is known when the order is placed: fulfilment, shipping speed, state/region, main category and size, day of week, items in the order, B2B |
| Leakage avoided | Amount, quantity and promotion flags are **excluded**: in this data they are filled in differently once an order is cancelled, and would fake a high score |
| Validation | **Time-based split**: trained on orders before 4 Jun 2022, tested on the most recent 25% (31,204 orders) |
| Models | Logistic regression (baseline) vs gradient boosting; the simpler one is kept unless the complex one is better on the test orders |
| Explainability | Permutation importance; fulfilment type matters most, then size and shipping speed |

**Results on unseen (later) orders:** ROC-AUC **0.57**. The riskiest 10% of orders were cancelled
**19.1%** of the time vs **14.1%** on average (**1.36× lift**), and the riskiest 30% contain 37% of all
cancellations. Gradient boosting did not beat the baseline, so logistic regression is used.

That's an honest, modest result: cancellations in this report are hard to predict from order details
(there is no customer history), so the model is good for **prioritising checks**, not for deciding
about one order. Features built from each SKU's recent cancellations were also tested and added
nothing, so they were left out. A sales forecast was tried too, but with only 3 months of data it
barely beat "same day last week", so it isn't included.

## How it's built

```
data/raw/amazon_sale_report.parquet   The real data, downloaded by you (see Data below; not in the repo)
data/sample/sample_sale_report.parquet  7.7k SYNTHETIC lines with the same columns, so the repo runs out of the box
sql/00_views.sql      Data cleaning + model: state_map, fact_sales (1 row/line), agg_orders() macro, fact_orders
sql/*.sql             One file per business question (KPIs, trend, sizes, states, fulfilment, Pareto...)
analytics/db.py       DuckDB connection, validated filters → filtered views, query runner
analytics/insights.py Turns query results into findings + recommendations (₹ lakh / crore)
analytics/llm.py      Gemini / OpenAI client (OpenAI-compatible API), key from .env or the sidebar
analytics/ai_analyst.py  Question → SQL → safe run → self-repair → answer → number check
analytics/ml.py       Cancellation model: leak-free features, time split, baseline vs boosting, lift
analytics/anomaly.py  Unusual-day detection (robust z-score vs trailing 7-day median)
analytics/whatif.py   FBA what-if simulator
app.py                Streamlit + Plotly dashboard
scripts/generate_report.py   Writes reports/insights.md
tests/                57 tests: data cleaning and reconciliation, SQL safety (file / network access
                      blocked), AI analyst with a scripted fake model, ML leakage and time split,
                      what-if arithmetic, anomaly detection
```

**Data cleaning in SQL**
- 69 different spellings of state names (`Rajsthan`, `orissa`, `New Delhi`, `PB`…) mapped to 36 states / UTs and 6 regions.
- City names trimmed and title-cased; category spellings unified.
- 13 raw order statuses grouped into Delivered / Shipped / Cancelled / Returned / Pending / Lost.
- *Net sale* = not cancelled, returned or lost, with at least one unit and a positive amount.
- 124 non-Amazon.in lines excluded.

**SQL techniques used:** CTEs, `CASE` mapping tables, joins, `FILTER` aggregates, window functions
(7-day moving average, `LAG` month-over-month change, `RANK() OVER (PARTITION BY state)`, running-total
Pareto), `BOOL_OR` / `BOOL_AND` order roll-ups, a DuckDB table macro and list lambdas.

**Caveats, stated honestly**
- No customer IDs in the data, so customer retention can't be measured.
- Amazon-fulfilled orders only report "Shipped", so return rates are calculated for merchant-shipped orders only.
- Cancelled orders never carry promotion IDs, so the promotion comparison uses completed orders only, and
  almost all non-promoted orders are Amazon-fulfilled. The 16% gap is a correlation, not proof of cause.
- The data covers one seller over 3 months; it doesn't represent all of Amazon India.

## Run it

**Windows:** double-click `run_dashboard.bat`, then open http://localhost:8502.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
pytest -q                                           # run the tests
python scripts/generate_report.py                   # regenerate reports/insights.md (real data)
```

**Turn on the AI analyst:** get a free Gemini key (no card) at https://aistudio.google.com/apikey and
either paste it in the sidebar (kept only for that browser session) or copy `.env.example` to `.env`
and put it there. `.env` is git-ignored. `OPENAI_API_KEY` works too.

## Data

"Amazon Sale Report" from the public Kaggle
[E-Commerce Sales Dataset](https://www.kaggle.com/datasets/thedevastator/unlock-profits-with-e-commerce-sales-data):
real order lines of an Indian ethnic-wear seller on Amazon.in.

The dataset page doesn't state a clear licence, so the real file is **not included** in this repository.
To use it:

1. Download `Amazon Sale Report.csv` from the Kaggle page above.
2. `python scripts/build_parquet.py "path/to/Amazon Sale Report.csv"` (writes `data/raw/amazon_sale_report.parquet`, 69 MB → 3 MB).

Until then the app, tests and CI run on `data/sample/`, a small **synthetic** dataset with the same
columns (`scripts/make_sample_data.py`; every value is randomly generated, none comes from the real
file), and the app shows a banner saying so. All numbers in this README are from the real data.
