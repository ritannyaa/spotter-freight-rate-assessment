# Exploratory Data Analysis & Data Quality Report

**Project:** Spotter Freight Rate ML Assessment  
**Script:** [`src/eda.py`](../src/eda.py)  
**Metrics Output:** [`outputs/eda_metrics.json`](../outputs/eda_metrics.json)  
**Scope:** Data exploration and quality analysis only (no model training or tuning; `validation.csv` inspected strictly for schema, missingness, date range, unseen categories, and covariate shift).

---

## 1. Dataset Dimensions, Schema & Target

| File | Rows | Columns | Date Range | Role |
|---|---:|---:|---|---|
| `data/train-test.csv` | 48,000 | 14 | `2025-01-01` to `2025-10-31` (304 days) | Labeled development data |
| `data/validation.csv` | 12,000 | 13 | `2025-11-01` to `2025-12-31` (61 days) | Unlabeled evaluation loads |
| `data/december-chart-inputs.csv` | 31 | 7 | `2025-12-01` to `2025-12-31` (31 days) | Fixed-lane (`Lexington -> Fort Wayne`, 360 mi, `Dry Van`, 32,000 lb) daily prediction check |

- **Target variable:** `posted_rate` (float64, USD).
- **Predictors in `train-test.csv` & `validation.csv`:**
  - Categorical: `pickup`, `delivery`, `equipment`
  - Spatial/Numeric: `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `distance`, `weight`, `market_index`, `quote_signal`
  - Temporal: `date`
  - Identifier: `load_id` (`TR-000001`..`TR-048000` in train; `TE-000001`..`TE-012000` in validation)

---

## 2. Missing Values & Distributions

Only two columns contain missing values, and missingness is **higher in `validation.csv`** than in `train-test.csv`:

| Column | `train-test.csv` Missing | `validation.csv` Missing | Target Correlation / Pattern |
|---|---:|---:|---|
| `weight` | 300 (0.625%) | 165 (1.375%) | Mean `posted_rate` when missing = \$2,350.67 vs \$2,374.13 when present (essentially MCAR across months, 0.42%–0.76%/mo). |
| `market_index` | 374 (0.779%) | 249 (2.075%) | Mean `posted_rate` when missing = \$2,392.12 vs \$2,373.84 when present (0.64%–0.88%/mo). |

All other columns (`load_id`, `pickup`, `delivery`, coordinates, `distance`, `equipment`, `date`, `quote_signal`, `posted_rate`) have 0 missing values.  
*Chart:* [`outputs/01_missing_values.png`](../outputs/01_missing_values.png)

---

## 3. Duplicates & Potential Data Leakage

- **Duplicates:**
  - `load_id` duplicates: **0**
  - Exact row duplicates (excluding `load_id`): **0**
  - Duplicate core feature combinations (`pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`): **0**
- **Coordinate consistency:** Every `pickup` and `delivery` city maps **1-to-1** to a single `(lat, lon)` pair (`max_unique_coords_per_city = 1`).
- **`quote_signal` & leakage check:**
  - `quote_signal` has a near-zero linear correlation with `rate_per_mile` (`r = 0.0493`; within-equipment: Dry Van `0.0275`, Flatbed `0.0662`, Reefer `0.0364`) and `posted_rate` (`r = -0.0399`).
  - Multiplying `quote_signal * distance` correlates with `posted_rate` at `r = 0.8987` only because `distance` alone correlates at `r = 0.9085` (MAE of `quote_signal * distance` is \$232.26).
  - `quote_signal` has high within-day standard deviation (`0.2606`) compared to `market_index` (`0.0249`). It does **not** appear to be target leakage; rather, it is a noisy load-level signal whose non-linear or conditional utility should be tested carefully on CV.
- **`december-chart-inputs.csv` schema gap:**
  - `december-chart-inputs.csv` omits `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, and `quote_signal`.
  - Coordinates for `Lexington` and `Fort Wayne` can be looked up directly from `train-test.csv`. However, `market_index` and `quote_signal` are absent, meaning the prediction pipeline for the December chart must either impute them (e.g., `market_index` from day-of-week/seasonal pattern) or use a compatible feature set.

---

## 4. Numerical Distributions, Outliers & Suspicious Values

- **`distance`:** Range `70.0` to `3,439.8` miles (mean `1,135.9`, median `953.3`, skew `0.77`). No zeros or negatives. Minimum is floored at `70.0` miles.
- **`weight` (CRITICAL DATA QUALITY ISSUE):**
  - Positive weights range from `5,000` to `47,500` lb (mean ~31,029 lb, legal truckload range).
  - **292 rows in `train-test.csv`** (0.61%) and **145 rows in `validation.csv`** (1.21%) have **negative weights** ranging from `-47,500.0` to `-5,000.0` (`abs_mean = 31,724.2` lb, `mean_rate = $2,389.79`, `mean_rpm = $2.267/mi`—identical to positive-weight loads).
  - This is a clear **sign-flip corruption** present in both train and validation. Applying `abs(weight)` (and optionally retaining a `weight_was_negative` flag) recovers valid weights without dropping rows.
- **`market_index`:** Range `0.6764` to `1.4678` (mean `1.0834`, std `0.1681` in train). Very tight within-day std (`0.0249`), reflecting a daily market-wide index with a strong 7-day cycle and seasonal regime shifts.
- **`circuity` (`distance / haversine_miles`):** Median `1.182` (realistic road-to-straight-line ratio), min `1.058`. **22 rows** have `circuity > 2.0` (max `9.635`), occurring exclusively on very short synthetic-coordinate lanes (e.g., `New Orleans -> Shreveport`, `Austin -> Lubbock`) where `distance` is floored at `70.0` miles.
- *Chart:* [`outputs/03_numeric_distributions.png`](../outputs/03_numeric_distributions.png)

---

## 5. Categorical Distributions & Unseen Categories

- **`equipment`:** 3 clean categories with no typos or rare levels:
  - `Dry Van`: 27,202 (56.67%) — mean rate \$2,271.55, median `rate_per_mile` = **\$2.05/mi**
  - `Reefer`: 12,045 (25.09%) — mean rate \$2,553.64, median `rate_per_mile` = **\$2.31/mi**
  - `Flatbed`: 8,753 (18.24%) — mean rate \$2,445.09, median `rate_per_mile` = **\$2.22/mi**
- **`pickup` & `delivery` (CRITICAL GENERALIZATION FINDING):**
  - `train-test.csv` has **64 unique pickup** and **64 unique delivery** cities (min city frequency 276; 4,014 unique lanes, 537 lanes with `<5` loads).
  - `validation.csv` has **72 unique pickup** and **72 unique delivery** cities (4,214 unique lanes).
  - **8 cities in `validation.csv` are completely unseen in `train-test.csv`:** `Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`.
  - **736 lanes in `validation.csv` are unseen in `train-test.csv`.**
  - Because `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon` are provided for all validation rows, spatial/coordinate-based features (and spatial smoothing/KNN) are essential so the model generalizes to unseen cities and lanes.
- *Chart:* [`outputs/04_categorical_distributions.png`](../outputs/04_categorical_distributions.png)

---

## 6. Target `posted_rate` Distribution & Anomalies

- **Summary:** Mean `\$2,373.98`, median `\$2,030.76`, std `\$1,486.49`, min `\$57.22`, max `\$25,533.00`, skew `1.9024`, kurtosis `13.28`.
- **`log1p(posted_rate)`** is much closer to symmetric (skew `-0.49`).
- **`rate_per_mile` (`posted_rate / distance`):** Median `\$2.145/mi` (IQR `\$1.987`–`\$2.343/mi`, 1%–99% = `\$1.67`–`\$3.18/mi`), but extreme tails push skew to `8.72` and kurtosis to `113.69`:
  - **103 rows** have `rate_per_mile < $0.50/mi` (mean distance `1,336` mi, mean rate `\$565.64`).
  - **49 rows** have `rate_per_mile > $10.00/mi` (mean distance `573` mi, mean rate `\$6,345.32`).
  - **103 rows** have `posted_rate > $10,000` (mean distance `1,879` mi, mean `\$7.68/mi`).
- These ~150 extreme rows (~0.3% of data) do **not** align with `quote_signal` (their mean `quote_signal` is ~`2.04–2.05`, same as normal loads) and likely represent target noise/glitches. Rows should **not** be dropped blindly; instead, evaluate robust losses (Huber, L1/MAE, or log-target) vs L2 on CV.
- *Chart:* [`outputs/02_target_distribution.png`](../outputs/02_target_distribution.png)

---

## 7. Feature Relationships with Freight Rates

- **Primary driver:** `distance` (`r = 0.9085` with `posted_rate`; `r = -0.3346` with `rate_per_mile` due to fixed-cost amortization on shorter hauls).
- **Secondary drivers:**
  - `equipment` (Reefer > Flatbed > Dry Van by ~\$0.17–\$0.26/mi).
  - `pickup_lon` / `delivery_lon` (`r = -0.255` / `-0.257` with `posted_rate`, reflecting longer cross-country hauls from the West Coast and regional rate differences).
  - `market_index` (`r = 0.0835` with `rate_per_mile`).
  - `weight` (`r = 0.0745` with `rate_per_mile`, after `abs()`).
  - `circuity` (`r = 0.1222` with `rate_per_mile`).
- *Chart:* [`outputs/05_feature_relationships.png`](../outputs/05_feature_relationships.png)

---

## 8. Geographic & Route-Related Patterns

- **Regional `rate_per_mile` variation:**
  - Highest-RPM pickup markets are in the Southeast/Mid-South: `Chattanooga` (\$2.291/mi), `Atlanta` (\$2.286/mi), `Memphis` (\$2.276/mi), `Nashville` (\$2.274/mi), `Louisville` (\$2.264/mi).
  - Lowest-RPM pickup markets are in the West/Southwest: `Reno` (\$1.948/mi), `San Francisco` (\$1.962/mi), `Fresno` (\$1.997/mi), `Los Angeles` (\$1.997/mi), `Phoenix` (\$2.000/mi).
- **Directional asymmetry (headhaul vs backhaul):** Across 929 bidirectional lanes with `>=10` loads in both directions, the mean directional gap is `\$0.061/mi`, with top asymmetric lanes differing by `\$0.24`–`\$0.37/mi` (e.g., `Austin <-> Mobile`: `\$2.121` vs `\$2.489/mi`).
- *Chart:* [`outputs/07_geographic_patterns.png`](../outputs/07_geographic_patterns.png)

---

## 9. Temporal Trends & Market Variations

- **Monthly seasonality:** `rate_per_mile` rises from `\$2.100/mi` (Jan) to a summer peak of `\$2.332/mi` (Jun), dips in Aug (`\$2.189/mi`), and sits around `\$2.23–2.24/mi` in Sep–Oct.
- **Weekly cycle:** Mid-week loads (Wed–Thu, `\$2.245–2.248/mi`) command higher rates than weekend/Monday loads (`\$2.192–2.196/mi`), closely mirrored by `market_index` (Wed–Thu `1.15–1.18` vs Sun–Mon `0.99–1.00`).
- **Covariate shift in `validation.csv` (Nov–Dec):**
  - `market_index` mean shifts from `1.0834` (std `0.1681`) in Jan–Oct to `0.9269` (std `0.0741`) in Nov–Dec, continuing the Aug–Oct lower-index regime.
  - `distance`, `weight` (after sign fix), and `quote_signal` means remain stable.
- **Target lane (`Lexington -> Fort Wayne`):** 32 loads in `train-test.csv` (21 `Dry Van`), mean rate `\$856.59` (`\$2.355/mi`); 12 loads in `validation.csv`.
- *Chart:* [`outputs/06_temporal_trends.png`](../outputs/06_temporal_trends.png)

---

## 10. Recommendations for Preprocessing, Feature Engineering, Modeling & Validation

### Preprocessing
1. **Fix negative weights:** `weight = weight.abs()`, add binary indicator `weight_was_negative`.
2. **Impute missing values:** Impute `weight` (median by equipment) and `market_index` (daily/day-of-week median or forward-fill by date), plus missingness indicator flags (`weight_isna`, `market_index_isna`).
3. **Target formulation:** Test modeling `rate_per_mile = posted_rate / distance` (then multiplying predictions by `distance`) vs `log1p(posted_rate)` vs direct `posted_rate`—`rate_per_mile` normalizes out the dominant `0.91` linear distance correlation and exposes true pricing drivers.
4. **Outlier handling:** Do not drop rows blindly; compare Huber / MAE / Quantile-clipped target losses against standard RMSE on CV.

### Feature Engineering Opportunities
1. **Route geometry:** `haversine_miles`, `circuity = distance / haversine_miles`, `log_distance`, `inv_distance = 1 / distance` (captures fixed base charge per load), bearing (`sin`/`cos` of route angle), `delta_lat`, `delta_lon`, `manhattan_distance`.
2. **Spatial generalization (crucial for 8 unseen cities):** Coordinate-based features (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`), K-Means regional cluster IDs, and out-of-fold KNN-smoothed `rate_per_mile` by `(pickup_lat, pickup_lon)` and `(delivery_lat, delivery_lon)`.
3. **Out-of-fold Target Encoding (with smoothing):** Smoothed OOF `rate_per_mile` for `pickup`, `delivery`, `lane`, `equipment`, and `(equipment, pickup_cluster -> delivery_cluster)`.
4. **Temporal & market features:** `dow` (sin/cos + categorical), `is_weekend`, `month` / `day_of_year` (sin/cos), `market_index` relative to rolling/monthly baseline, and `daily_mean_market_index`.
5. **Interactions:** `equipment x distance`, `equipment x weight`, `market_index x distance`, `weight / distance`.

### Modeling Approaches to Test
1. **Ridge / ElasticNet / HuberRegressor** on engineered spline/polynomial distance + spatial + temporal features (strong interpretable baseline, extrapolates smoothly).
2. **LightGBM** (testing L2 vs Huber vs L1/MAE loss, and `posted_rate` vs `rate_per_mile` target).
3. **CatBoost** (native categorical handling for `pickup`, `delivery`, `equipment`, `lane` + spatial numeric features).
4. **XGBoost** (depth-wise trees with Huber/pseudo-Huber or squared error).
5. **Stacking / Weighted Ensemble** combining diverse GBDTs + regularized linear/MLP model.

### Validation Strategy (Simulating Nov–Dec + Unseen Cities)
Because `validation.csv` spans **future months (Nov–Dec)** AND introduces **8 unseen cities (736 unseen lanes)**, a standard random K-Fold split will **overestimate** performance due to temporal and city leakage. Recommended dual validation:
1. **Temporal Holdout Split (Primary):** Train on Jan–Aug (`2025-01-01` to `2025-08-31`), validate on Sep–Oct (`2025-09-01` to `2025-10-31`) — mirrors the 2-month future horizon and lower `market_index` regime.
2. **GroupKFold by City / Unseen-City Holdout:** Hold out ~8 cities (all loads with pickup OR delivery in those cities) across folds to explicitly measure generalization to the 8 unseen cities in `validation.csv`.
3. **Combined Spatio-Temporal CV:** Evaluate models on both (a) Sep–Oct temporal holdout and (b) unseen-city folds before retraining on all of `train-test.csv` for final submission.

### Open Questions / Uncertainties
1. **Evaluation metric:** Spotter's hidden scorer metric is not disclosed in `score.py` (commonly RMSE, MAE, or MAPE/WAPE). Testing both RMSE and MAE/MAPE on CV will ensure robustness.
2. **Target outliers (~0.3% extreme `rate_per_mile`):** Whether `validation.csv` contains similar target glitches affects whether RMSE or Huber/MAE training performs better.
3. **`december-chart-inputs.csv` missing `market_index` & `quote_signal`:** Need a clean, leakage-free way to populate or bypass `market_index` and `quote_signal` for the 31-day December chart (e.g., predicting `market_index` from day-of-week + recent Oct baseline, or training a dedicated/fallback model without `quote_signal`).
