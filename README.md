# Olist Brazilian E-Commerce — End-to-End Data Engineering, Analytics & NumPy ML Pipeline

An end-to-end real-world data pipeline built on **100,000+ orders** and **1.55M+ raw rows** across 9 relational tables from **Olist** (one of Brazil's largest online marketplaces, Oct 2016 – Aug 2018).

The project takes fragmented, messy raw CSV files all the way to a validated single-granularity master table (`olist_master.parquet`), an executive 3-sheet KPI & RFM Excel report, and a leak-free NumPy ML preparation & 2-layer neural network benchmark.

> *Note: The original Uzbek project specification is preserved in [`TASK_SPEC_UZ.md`](./TASK_SPEC_UZ.md).*

---

## 1. Before vs. After — Data Transformation

### Raw Data State (Before)
We started with **9 disconnected raw CSV files** (`archive/`) containing **`1,550,922` total rows**, **`153,259` missing cells**, and **`261,831` exact duplicate rows**:

| Raw Table | Rows | Cols | Null Cells | Duplicate Rows | Key Structural Issues |
|---|---:|---:|---:|---:|---|
| `olist_geolocation_dataset.csv` | 1,000,163 | 5 | 0 | 261,831 | Massive duplication across zip prefixes |
| `olist_order_items_dataset.csv` | 112,650 | 7 | 0 | 0 | Many-to-One (`98,666` unique `order_id`) — row explosion risk |
| `olist_order_payments_dataset.csv` | 103,886 | 5 | 0 | 0 | Many-to-One (`99,440` unique `order_id`) — multi-payment orders |
| `olist_customers_dataset.csv` | 99,441 | 5 | 0 | 0 | `customer_id` (`99,441`) ≠ real people (`96,096` `customer_unique_id`) |
| `olist_orders_dataset.csv` | 99,441 | 8 | 4,908 | 0 | String dates; `2,963` non-delivered orders; `22` delivered orders missing dates |
| `olist_order_reviews_dataset.csv` | 99,224 | 7 | 145,903 | 0 | Many-to-One (`98,673` unique `order_id`); mostly empty text comments |
| `olist_products_dataset.csv` | 32,951 | 9 | 2,448 | 0 | Portuguese categories (`610` missing, `2` untranslated); missing dimensions |
| `olist_sellers_dataset.csv` | 3,095 | 4 | 0 | 0 | Separate seller geography not linked to orders |
| `product_category_name_translation.csv` | 71 | 2 | 0 | 0 | Missing translations for 2 valid Portuguese categories |

**Main blockers in the raw state:**
- Timestamps were plain strings — unusable for delivery-time arithmetic or time-based ML splits.
- Joining `orders` directly with `items`, `payments`, or `reviews` would trigger **row explosion**, artificially inflating revenue and order counts.
- Counting `customer_id` instead of `customer_unique_id` would falsely imply `0%` repeat purchases.
- Missing categories, dimensions, reviews, and unstandardized city strings prevented reliable analytics and modeling.

---

### Clean Data State (After)
After running the full pipeline (`ex00`–`ex04`), all raw tables are transformed into clean, typed, schema-verified analytical and ML-ready artifacts (`output/`):

| Artifact | Shape / Format | What It Contains |
|---|---|---|
| `output/table_audit.csv` | `9 × 5` CSV | Complete structural audit of all 9 raw tables |
| `output/orders_clean.parquet` | `96,456 × 16` Parquet | Delivered orders with `datetime64` dates + 8 logistics/calendar features (`is_late`, `delay_days`, etc.) |
| `output/products_clean.parquet` | `32,951 × 12` Parquet | English categories (`combine_first` + `"unknown"`), median-imputed dimensions (`0` nulls), `product_volume_cm3` |
| `output/customers_clean.parquet` | `99,441 × 5` Parquet | Standardized `Title Case` city names and `UPPERCASE` state codes (`0` nulls) |
| **`output/olist_master.parquet`** | **`95,809 × 37` Parquet** | **Unified single-granularity table (`1 row = 1 order_id`, `0` duplicates, `0` nulls across all 36 modeling columns)** |
| `output/olist_executive_report.xlsx` | 3-sheet Excel | `State_KPI` (`27 × 6`), `Category_KPI` (`74 × 4`), `RFM_Summary` (`4 × 4`) |
| NumPy ML Tensors (`ex04`) | `X: (95809, 17) float32`<br>`y: (95809,) int64` | Chronological 80/20 split (`76,647` / `19,162`), leak-free Z-score normalized matrices (`mean ≈ 0`, `std ≈ 1`) |

---

## 2. What We Achieved (Pipeline Walkthrough)

1. **Multi-Table Audit (`src/ex00_eda_audit.ipynb`):** Programmatically scanned all 9 CSVs, exported `table_audit.csv`, and proved the 3 core Olist data traps (order statuses, Many-to-One row explosion, and `customer_id` vs. `customer_unique_id`).
2. **Entity Cleaning & Feature Engineering (`src/ex01_cleaning.ipynb`):** Filtered `delivered` orders, parsed all 5 date columns, engineered 8 temporal/logistics features, preserved 2 untranslated Portuguese categories with `combine_first`, imputed numeric dimensions via medians, computed `product_volume_cm3`, standardized geography text, and exported typed Parquet files (`index=False`).
3. **Anti-Explosion Master Merge (`src/ex02_master_merge.ipynb`):** Pre-aggregated `order_items`, `order_payments`, and `order_reviews` to `1 row = 1 order_id`, joined 6 tables under strict `validate="many_to_one"` and `validate="one_to_one"` constraints (proving `96,456` rows with `0` explosion), dropped `647` incomplete rows, and engineered `freight_ratio`, `same_state`, and the binary ML target `is_bad_review` (`review_score <= 3`).
4. **Executive Business Analytics & RFM (`src/ex03_analytics_rfm.ipynb`):** Proved the late-delivery impact via `pd.crosstab`, built State and Category KPI tables, created a monthly Top-5 State revenue pivot table, segmented `92,733` unique customers via RFM, and generated the 3-sheet Excel report.
5. **Leak-Free NumPy ML Pipeline (`src/ex04_ml_pipeline.ipynb`):** Sorted orders chronologically to prevent Temporal Data Leakage, removed all review-related columns to prevent Target Leakage, performed an 80/20 time-based split, computed train-only Z-score statistics (`mu`, `sigma`), verified `mean ≈ 0` and `std ≈ 1` with `np.allclose`, and ran a vectorized 2-layer neural network forward pass (`17 → 32 ReLU → 2`) across `76,647` rows in **`~24 ms`** (reproducible with `seed=42`).

---

## 3. State of the Olist E-Commerce Business (Key Findings)

Based on **`95,809` completed, reviewed orders** spanning **October 2016 – August 2018**:

### Overall Marketplace Snapshot
- **Total Revenue:** **`15,290,697.57 BRL`** (~15.29M BRL)
- **Average Order Value (AOV):** **`159.60 BRL`**
- **Average Rating:** **`4.16 / 5.0`**, but **`21.06%`** (`20,178` orders) receive a bad review (`1–3` stars)
- **Logistics Profile:** Mean delivery time **`12.05` days** (median **`10` days**); **`8.00%`** (`7,660` orders) arrive late; **`64.01%`** of orders cross Brazilian state borders (`same_state = 35.99%`)
- **Payment Mix:** Dominated by **credit cards (`75.91%`)** and **boleto (`19.88%`)**, followed by vouchers (`2.67%`) and debit cards (`1.54%`)

---

### Finding 1 — Late Delivery Is the #1 Driver of Customer Dissatisfaction
Cross-tabulating `is_late` against `is_bad_review` proves a dramatic causal bottleneck:

| Delivery Status | Good Review (4–5★) | Bad Review (1–3★) |
|---|---:|---:|
| **On Time (`is_late = 0`)** | 82.79% | **17.21%** |
| **Late (`is_late = 1`)** | 34.61% | **65.39%** |

- **Takeaway:** A late delivery multiplies the probability of a bad review by **nearly 4×** (`17.21%` → `65.39%`). Improving carrier reliability and setting accurate delivery estimates is the single highest-ROI fix for customer satisfaction.

---

### Finding 2 — Revenue Is Concentrated in `SP`, While `RJ` Is the Top Logistics Bottleneck
**Top-5 States by Revenue (`State_KPI`):**

| State | Orders | Total Revenue (BRL) | Avg Delivery (Days) | Late Rate | Bad Review Rate |
|---|---:|---:|---:|---:|---:|
| **SP** (São Paulo) | 40,260 | 5,736,311.00 | 8.28 | 5.83% | 18.57% |
| **RJ** (Rio de Janeiro) | 12,209 | 2,026,377.43 | **14.78** | **13.29%** | **26.59%** |
| **MG** (Minas Gerais) | 11,282 | 1,804,229.70 | 11.52 | 5.51% | 20.10% |
| **RS** (Rio Grande do Sul) | 5,324 | 858,100.79 | 14.80 | 7.10% | 20.14% |
| **PR** (Paraná) | 4,900 | 779,570.14 | 11.51 | 4.92% | 18.47% |

- **`SP` alone generates `37.5%` of total marketplace revenue** with fast local fulfillment (`8.28` days, `5.83%` late).
- **`RJ` is the #2 revenue market (`13.3%` of revenue)**, yet its late rate (`13.29%`) is more than **2× worse** than `SP` and drives `26.59%` bad reviews.
- **North & Northeast inequality:** Smaller high-distance markets suffer even worse delays — `MA` (`19.27%` late, `21.0` days), `CE` (`15.25%` late, `20.8` days), `BA` (`13.72%` late, `18.8` days), and `PA` (`23.2` days average delivery).

---

### Finding 3 — Top Revenue Categories (`Category_KPI`)

| Rank | Category (`main_category`) | Orders | Total Revenue (BRL) | Avg Review |
|---:|---|---:|---:|---:|
| 1 | `health_beauty` | 8,561 | 1,401,309.68 | 4.24 |
| 2 | `watches_gifts` | 5,430 | 1,253,999.82 | 4.13 |
| 3 | `bed_bath_table` | 9,071 | 1,212,163.53 | 4.01 |
| 4 | `sports_leisure` | 7,444 | 1,112,081.90 | 4.23 |
| 5 | `computers_accessories` | 6,469 | 1,026,111.47 | 4.08 |

- High-margin personal care and gift categories lead revenue with healthy ratings (`4.13–4.24★`), while high-volume home goods (`bed_bath_table`) have slightly lower satisfaction (`4.01★`).

---

### Finding 4 — Severe Customer Retention Crisis (`RFM_Summary`)
Grouping by real unique individuals (`customer_unique_id`) uncovers Olist's deepest strategic vulnerability:

- **Total Unique Customers:** **`92,733`**
- **Repeat Buyers (`frequency > 1`):** Only **`2,763`** (**`2.98%`**) — **`97.02%` of customers buy once and never return!**

| RFM Segment | Customers | Share | Avg Spend (BRL) | Avg Recency (Days) |
|---|---:|---:|---:|---:|
| **At_Risk** (1 order, >180 days ago) | 53,290 | 57.5% | 158.07 | 338.9 |
| **Regular** (1 order, ≤180 days ago) | 36,680 | 39.6% | 164.03 | 92.1 |
| **Loyal** (2+ orders, <300 BRL) | 1,829 | 2.0% | 172.82 | 226.3 |
| **VIP** (2+ orders, ≥300 BRL) | 934 | 1.0% | **571.99** | 208.9 |

- Although **`VIP`** customers represent just **`1.0%`** of the user base, they spend **`571.99 BRL`** on average — **3.5×** more than one-time buyers!

---

### Executive Verdict on Olist's Business Health
**Summary:** Olist has strong top-of-funnel demand (`15.29M BRL`, strong ratings when deliveries arrive on time), **but its business model is structurally fragile** for two reasons:
1. **Retention Crisis (`2.98%` repeat rate):** Growth depends almost entirely on costly new-customer acquisition rather than repeat purchases.
2. **Inter-State Logistics Bottlenecks:** `64%` of orders ship across state lines, and delays (especially in `RJ` and Northeast Brazil) trigger a `65.39%` dissatisfaction rate.

**Top 3 Strategic Recommendations:**
1. **Fix `RJ` logistics first:** Partner with regional carriers or open local cross-dock hubs in Rio de Janeiro — solving `RJ` alone addresses the highest-revenue pain point.
2. **Launch post-purchase retention campaigns:** Target the `36,680` recent `Regular` buyers (within 30–60 days of delivery) with repeat-order vouchers in consumables (`health_beauty`, `pet_shop`) to lift retention above `3%`.
3. **Deploy an early-warning ML model:** Use the `ex04` leak-free feature pipeline (`delay_days`, `freight_ratio`, `same_state`, `avg_volume_cm3`) to flag high-risk shipments before delivery and proactively notify or compensate customers.

---

## 4. Visual Insights (Matplotlib & Seaborn)

### Monthly Revenue Trend & Top-10 Revenue Categories
*Clear Black Friday surge in November 2017 and strong concentration in `health_beauty`, `watches_gifts`, and `bed_bath_table`.*

![Olist Monthly Revenue Trend](figures/01_monthly_revenue_trend.png)

![Top-10 Categories by Revenue](figures/02_top10_categories.png)

### Delivery Time Distribution & Price vs. Freight Relationship
*Right-skewed delivery times with a median of **10.0 days** (`<= 50` days shown) alongside price vs. shipping cost across a 5,000-order sample.*

![Delivery Days and Price vs Freight](figures/03_delivery_and_price_freight.png)

### Late Delivery Impact & Review Score Boxplot
*Left: imbalanced order volume vs. 2× higher bad-review share when late. Right: clear descending staircase of delivery times from **1-star (median 15 days)** down to **5-star (median 9 days)**.*

![Late Delivery Countplot and Delivery Days Boxplot](figures/04_late_delivery_and_review_boxplot.png)

### Feature Correlation Heatmap
*Logistics metrics (`is_late: +0.32`, `delivery_days: +0.29`, `delay_days: +0.23`) correlate far more strongly with `is_bad_review` than product price (`+0.03`).*

![Olist Feature Correlation Heatmap](figures/05_correlation_heatmap.png)

---

## 5. What We Learned (Technical & Engineering Takeaways)

- **Always audit before coding (`ex00`):** Discovering row-explosion risks and the `customer_id` vs. `customer_unique_id` trap upfront saved the entire downstream pipeline from silent corruption.
- **Defensive Data Engineering (`ex01`–`ex02`):**
  - Pre-aggregate child tables to `1 row = 1 entity` before joining.
  - Always enforce `validate="many_to_one"` / `validate="one_to_one"` on every `merge` so duplicate keys fail loudly instead of silently doubling revenue.
  - Export clean tables as Parquet (`index=False`) to preserve exact dtypes (`datetime64`, `float32`, `int64`) and avoid extra index columns.
- **Domain Feature Engineering beats raw columns:** Ratios and relational flags (`freight_ratio`, `same_state`, `delay_days`, `is_late`, `product_volume_cm3`) expose real logistics physics that raw prices or state codes hide.
- **Three types of ML Leakage prevented (`ex04`):**
  - *Temporal Leakage* → prevented via chronological sorting + time-based 80/20 `np.split`.
  - *Target Leakage* → prevented by excluding `review_score`, `review_count`, and `has_comment` from `X`.
  - *Data Leakage* → prevented by fitting Z-score `mu` and `sigma` strictly on `X_train` and applying them to `X_test`.
- **Reproducibility & Vectorization:** Keeping `np.random.seed(42)` inside the weight-initialization cell guarantees repeatable baselines (`acc = 0.5074`), while pure NumPy `float32` matrix ops process `76,647` rows through a 2-layer NN in **`~24 ms`** with zero Python row loops.
- **Notebook Hygiene:** Always run **Restart → Run All** (`[1..N]`, `0` errors) so hidden variables in kernel RAM cannot mask broken cells.

---

## 6. Project Structure & Reproduction

```text
Olist_Brazilian_E-Commerce/
├── README.md                          # Project report, visual insights & business findings
├── archive/                           # 9 untouched raw Olist CSV datasets (gitignored)
├── figures/                           # Visual analytics PNGs embedded in README.md
│   ├── 01_monthly_revenue_trend.png
│   ├── 02_top10_categories.png
│   ├── 03_delivery_and_price_freight.png
│   ├── 04_late_delivery_and_review_boxplot.png
│   └── 05_correlation_heatmap.png
├── src/
│   ├── ex00_eda_audit.ipynb           # 9-table audit & 3 structural traps
│   ├── ex01_cleaning.ipynb            # Cleaning orders, products, customers -> Parquet
│   ├── ex02_master_merge.ipynb        # Anti-explosion aggregation & 6-table master merge
│   ├── ex03_analytics_rfm.ipynb       # Crosstab, KPIs, Pivot, RFM -> 3-sheet Excel
│   └── ex04_ml_pipeline.ipynb         # Chronological split, Z-score & 2-layer NN benchmark
└── output/
    ├── table_audit.csv
    ├── orders_clean.parquet           # gitignored (generated by ex01)
    ├── products_clean.parquet         # gitignored (generated by ex01)
    ├── customers_clean.parquet        # gitignored (generated by ex01)
    ├── olist_master.parquet           # gitignored (generated by ex02)
    └── olist_executive_report.xlsx
```

### How to Run
Run the notebooks sequentially from `src/` using an environment with `pandas`, `numpy`, `pyarrow`, and `openpyxl`:

```bash
cd src
for nb in ex00_eda_audit.ipynb ex01_cleaning.ipynb ex02_master_merge.ipynb ex03_analytics_rfm.ipynb ex04_ml_pipeline.ipynb; do
    jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```
