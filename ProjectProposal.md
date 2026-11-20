# Project Proposal Title:
*Predicting NYC Taxi Trip Duration from Noisy Trip Records and Weather Data*

## Teammates
* Anthony Tijerina, Vdc50 — Data lead: data acquisition, verification, cleaning pipeline, weather and zone-lookup joins
* Jashan Preet Singh, Yrk15 — Modeling lead: train/test split, baseline models, gradient boosting and tuning
* Angel Ramirez Ibarra, Boj9 — Features and analysis lead: feature engineering, HD-curse experiments, error analysis and visualizations

## Project Abstract
We will predict the duration (in minutes) of New York City yellow taxi trips using the official NYC Taxi & Limousine Commission (TLC) trip records for August 2026, joined with hourly weather data for New York City. The raw trip data is large and noisy: it contains zero-length and negative-duration trips, impossible distances, negative fares, and unknown locations. We will first clean the data and establish simple baselines (mean predictor and linear regression). We will then address the high-dimensionality introduced by encoding roughly 265 pickup and 265 dropoff zones combined with time features, using target encoding and dimensionality reduction. Finally, we will improve on the baseline with gradient-boosted trees and weather features, and measure the gain in prediction error.

## Problem Statement
* **Problem:** Given information available at the start of a taxi trip (pickup time, pickup zone, dropoff zone, trip distance, booking type) and current weather, predict how long the trip will take.
* **Why it matters:** Accurate travel-time estimates drive ETAs in ride-hailing apps, fare estimates, dispatching, and city traffic planning. The problem is hard because of rush-hour congestion, location effects, weather, and heavy data noise.
* **Complete statement:** This is a supervised regression task. The target is `duration_min = tpep_dropoff_datetime − tpep_pickup_datetime` in minutes. The inputs are only features known at pickup time. We exclude fare, tip, and total amount because they are computed after the trip and would leak the answer.
* **Benchmark:** We have two reference points:
  * a trivial predictor that always outputs the mean or median duration, which shows the floor any model must beat;
  * ordinary least-squares linear regression on distance and hour of day, which shows what a simple, interpretable model achieves.

  All improved models are compared against these on the same held-out test set.
* **Data origin and characteristics:** The data is official NYC TLC trip records, which are real-world records submitted by taxi technology vendors. It is large (millions of rows per month), mixed-type (timestamps, categorical zone IDs, continuous amounts), and noisy. The TLC states it makes no guarantees about the records' accuracy.
* **Informal success measures:** RMSE and MAE in minutes, and R² on a held-out test split.
  * Success means the improved model clearly beats linear regression (target: at least a 20% reduction in MAE).
  * The weather join should give a measurable improvement on rainy hours.
  * The cleaning steps should be justified with before/after statistics.
* **Goals:**
  * a reproducible cleaning pipeline for messy real-world data;
  * a demonstration of the curse of dimensionality with high-cardinality categorical features and how to mitigate it;
  * a model whose errors we can explain by time of day, borough, and weather.

## Dataset
* **Size and source:**
  * `yellow_tripdata_2026-08.parquet`, downloaded from the NYC TLC Trip Record Data page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
  * The file has **3,336,716** rows × **21** columns, of which **17** are numeric. That gives **56,724,172** numeric values, more than 5× the 10-million-float requirement.
* **Second source:** Hourly historical weather for New York City (temperature, precipitation, snowfall, wind), from the Open-Meteo historical weather API or NOAA. It is joined to trips by pickup hour.
* **Third source (lookup):** The TLC Taxi Zone lookup table, which maps `LocationID` to borough and zone name.
* **Format:** Apache Parquet, loaded directly with `pandas.read_parquet`.
* **Suitability:**
  * The data is real, multi-source, and noisy.
  * It has no predefined ML task; we define the task ourselves.
  * It has high-cardinality categorical features (zones), which create a natural high-dimensional setting.
  * It is not an image, video, text, or generative dataset.
* **Attributes (ranges measured with `verify_dataset.py`):**

| Attribute | Type | Range / Values | Description |
|---|---|---|---|
| VendorID | categorical | 1–7 (median 2) | Technology provider that submitted the record |
| tpep_pickup_datetime | timestamp | 2009-01-01 – 2026-08-31 (15 rows outside Aug 2026) | Meter engaged |
| tpep_dropoff_datetime | timestamp | — | Meter disengaged |
| passenger_count | float | 0–8 (median 1); 27.61% missing | Driver-entered passenger count |
| trip_distance | float | 0 – 223,198.74 mi (median 1.99) | Distance reported by the taximeter |
| RatecodeID | categorical | 1–99 (median 1); 27.61% missing | Rate in effect (standard, JFK, Newark, …) |
| store_and_fwd_flag | categorical | Y / N; 27.61% missing | Record held in vehicle memory before sending |
| PULocationID | categorical | 1–265 (261 unique) | Pickup taxi zone |
| DOLocationID | categorical | 1–265 (261 unique) | Dropoff taxi zone |
| payment_type | categorical | 0–4 (0 = Flex Fare, 1 = credit card, 2 = cash, 3 = no charge, 4 = dispute) | Payment method |
| request_source | categorical (text) | HV0003, HV0005, A, EH0004, CC, EH0010; filled only on Flex Fare trips (72.40% empty) | App/platform that dispatched a Flex Fare trip |
| fare_amount | float | −$1,849.60 – $5,525.99 (median $15.60) | Time-and-distance fare (excluded as input: leakage) |
| extra, mta_tax, tolls_amount, improvement_surcharge, congestion_surcharge, Airport_fee, cbd_congestion_fee | float | $; all contain negative values | Surcharges and fees (excluded as inputs: leakage) |
| tip_amount | float | −$90.00 – $444.44 (median $2.00) | Credit-card tips (excluded) |
| total_amount | float | −$1,866.89 – $5,530.74 (median $23.58) | Total charged (excluded) |
| **duration_min** (target, derived) | float | −300,517.5 – 8,373.7 min; median 14.18, 99th pct 61.68 | Dropoff time − pickup time |

* **Measured data issues to clean (from `verify_dataset.py`):**

| Issue | Rows | Share |
|---|---|---|
| Duration ≤ 0 min | 43,185 | 1.29% |
| Duration > 180 min | 873 | 0.03% |
| Trip distance ≤ 0 | 119,059 | 3.57% |
| Trip distance > 100 mi | 135 | <0.01% |
| Negative fare / total | ~14,500 | 0.43% |
| Unknown zone (264/265) | 26,773 | 0.80% |
| Pickup outside August 2026 | 15 | <0.01% |
| passenger_count = 0 | 7,478 | 0.22% |
| **Rows failing any check (dropped)** | **201,962** | **6.05%** |
| **Rows kept after cleaning** | **3,134,754** | **93.95%** |

* **Missing-value pattern, investigated rather than dropped:** 921,181 rows (27.61%) are missing passenger count, rate code, store-and-forward flag, congestion surcharge, and airport fee, all together. Our analysis showed this is a distinct record type, not random noise:
  * **Every one of these rows has `payment_type = 0`.** The TLC data dictionary (March 2025) defines payment type 0 as a *Flex Fare trip*: an upfront-priced taxi trip. No other payment type has missing values.
  * **Every one of these rows has `request_source` filled in, and no other row does.** The most common values are HV0003 (628,774) and HV0005 (181,233), which match the TLC's high-volume for-hire license codes for Uber and Lyft. Smaller groups are A (103,753), EH0004 (6,253), CC (573), and EH0010 (263). These are yellow cabs dispatched through ride-hail apps.
  * **These trips behave differently:** their median duration is 18.53 minutes vs. 12.33 minutes for street-hail/meter trips.
* **How we will handle them:**
  * Keep all Flex Fare rows. Dropping them would remove over a quarter of trips and bias the model toward short street-hail rides.
  * Add an `is_flex_fare` indicator and a grouped `request_source` feature (Uber / Lyft / other app / street hail).
  * Drop passenger count, rate code, and store-and-forward as predictors, since they are unavailable for Flex Fare trips and barely related to duration.
  * Report error separately for Flex Fare vs. metered trips.

## Methodology
* **Tools:** Python, pandas, NumPy, scikit-learn, matplotlib; XGBoost or LightGBM if time permits.
* **Step 1 — Data and task:**
  * Load the data, run the verification and cleaning filters, and derive the target.
  * Engineer pickup-time features: hour, day of week, weekend flag.
  * Join the weather data by pickup hour.
  * Split chronologically: earlier weeks for training, the last week for testing. This avoids leakage across time.
* **Step 2 — Baseline:**
  * `DummyRegressor` (mean), then `LinearRegression` on trip distance, hour, and day of week.
  * Tune the cleaning thresholds and check the residuals.
* **Step 3 — HD curse and improvements:**
  * One-hot encoding the pickup zone, dropoff zone, hour, and weekday (plus pickup×dropoff pairs) produces hundreds to tens of thousands of sparse columns. We will show how linear models degrade or overfit as dimensionality grows.
  * We will mitigate this with regularization (Ridge/Lasso), target encoding of zones, and PCA/TruncatedSVD on the sparse encoding.
  * Improved models: `HistGradientBoostingRegressor` (scikit-learn), optionally XGBoost/LightGBM, plus weather features.
* **Evaluation:**
  * RMSE, MAE, and R² on the held-out week;
  * error breakdown by hour, borough, and rain vs. no rain;
  * feature importance analysis.

## Teaming Strategy
* We meet twice per week: one short online check-in and one in-person or Discord working session.
* We give async updates in a group chat.
* All code lives in a shared GitHub repository.

### Role Assignments and Commitment Matrix

| Task | Anthony (Vdc50) | Jashan (Yrk15) | Angel (Boj9) | Target |
|---|---|---|---|---|
| Download and verify dataset, write summary stats | **Lead** | Review | Review | Week 1 |
| Cleaning pipeline and target derivation | **Lead** | Review | Support | Week 1–2 |
| Weather and zone-lookup joins | **Lead** | — | Support | Week 2 |
| Feature engineering (time features, `is_flex_fare`, `request_source` groups) | Support | — | **Lead** | Week 2 |
| Train/test split and evaluation functions | — | **Lead** | Review | Week 2 |
| Baseline models (Dummy, Linear) | Review | **Lead** | Support | Week 3 |
| HD-curse experiments (one-hot vs. target encoding, PCA, Ridge/Lasso) | Support | Review | **Lead** | Week 4 |
| Gradient boosting and tuning | Review | **Lead** | Support | Week 4–5 |
| Error analysis and plots | Support | Support | **Lead** | Week 5 |
| Final report, notebook cleanup, and presentation | Shared | Shared | Shared | Week 6 |

* **Collaboration tools:**
  * GitHub (branches + pull requests; each PR reviewed by at least one other teammate);
  * Jupyter notebooks, with shared code moved into `.py` modules;
  * a shared doc for notes;
  * group chat.
* **Ensuring success:**
  * Each task has one clear owner and one reviewer.
  * We check progress against the matrix at each meeting.
  * Cleaned data is saved to a Parquet file so modeling never waits on cleaning.

## Mitigation Plan
* **Data/task/method alternative:**
  * If trip duration proves unworkable, switch the target to fare amount (predicted from pre-trip features) on the same data.
  * If the taxi data itself fails, use Bureau of Transportation Statistics airline on-time performance data to predict arrival delay. It needs the same tabular regression pipeline.
  * If gradient boosting underperforms, fall back to a Random Forest on a subsample.
* **If a teammate is MIA:**
  * All work is committed to GitHub at least twice a week, so any teammate can pick up any task.
  * Each module is documented with a short README.
  * Every task already has a named support or review person, who becomes the backup owner.
  * After a missed deadline and one unanswered check-in, the backup owner takes over the task, the remaining two split any extra load, and we inform the instructor.
* **If the baseline is GIGO (garbage in, garbage out):**
  * Revisit the cleaning thresholds using percentile analysis.
  * Narrow the scope to standard-rate trips (RatecodeID = 1) or Manhattan-only trips.
  * Check for target leakage or timestamp errors.
  * Confirm the model beats the dummy predictor before moving on.
