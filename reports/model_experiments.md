# Model Experimentation & Validation Report

**Project:** Spotter Freight Rate ML Assessment  
**Pipeline:** [`src/features.py`](../src/features.py), [`src/validate.py`](../src/validate.py), [`src/train.py`](../src/train.py)  
**Outputs:** [`outputs/model_comparison.csv`](../outputs/model_comparison.csv), [`outputs/validation_metrics.json`](../outputs/validation_metrics.json)  
**Random Seed:** `42`

---

## 1. Validation Strategy & Split Design

Because [`data/validation.csv`](../data/validation.csv) spans **future months (Nov–Dec 2025)** and introduces **8 completely unseen cities (736 unseen lanes)**, random K-Fold CV would leak both temporal regimes and city identities. We therefore evaluate across four complementary splits:

1. **`chrono_sep_oct` (Primary Chronological Split):**
   - *Train:* `2025-01-01` to `2025-08-31` (38,477 rows) | *Val:* `2025-09-01` to `2025-10-31` (9,523 rows).
   - *Purpose:* Mirrors the 2-month future forecast horizon and tests extrapolation into the lower `market_index` regime (`~0.93` vs `~1.12` in spring/summer).
   - *Limitation:* All 64 cities in Sep–Oct were seen during Jan–Aug.
2. **`chrono_oct_only` (Recent Temporal Holdout):**
   - *Train:* `2025-01-01` to `2025-09-30` (43,147 rows) | *Val:* `2025-10-01` to `2025-10-31` (4,853 rows).
   - *Purpose:* Tests 1-month-ahead accuracy when training includes September.
3. **`unseen_city_4fold` (4-Fold City-Grouped CV):**
   - *Design:* Partitions the 64 cities into 4 disjoint groups of 16 cities; each fold holds out all loads where `pickup` OR `delivery` is in the held-out group.
   - *Purpose:* Directly measures spatial generalization to unseen cities/lanes (simulating the 8 unseen cities in `validation.csv`).
   - *Limitation:* Does not enforce temporal ordering within each fold.
4. **`st_sep_oct` (Combined Spatio-Temporal Holdout):**
   - *Design:* Holds out 8 cities from Jan–Aug training, then evaluates separately on Sep–Oct seen-city loads (`st_sep_oct_seen`) and Sep–Oct unseen-city loads (`st_sep_oct_unseen`).
   - *Purpose:* Closest simulation to `validation.csv` (future months + unseen cities simultaneously).

---

## 2. Experiment Results (`chrono_sep_oct` Primary Split)

### A. Baseline & Target Formulations
| Experiment | Target | RMSE ($) | MAE ($) | MedAE ($) | R² | Fit (s) |
|---|---|---:|---:|---:|---:|---:|
| `Baseline_Equip_Median_RPM` | `equip_med_rpm * dist` | 670.66 | 229.10 | 115.72 | 0.80686 | 0.0 |
| `Ridge_Direct` | `posted_rate` | 641.23 | 147.28 | 74.22 | 0.82344 | 3.1 |
| `Ridge_Log` | `log1p(posted_rate)` | 645.28 | 147.50 | 69.84 | 0.82121 | 3.5 |
| `Ridge_RPM` | `rate_per_mile * dist` | 639.96 | 127.54 | 49.09 | 0.82414 | 4.2 |
| `HGBR_Direct` | `posted_rate` | 636.31 | 134.01 | 50.67 | 0.82614 | 7.6 |
| `HGBR_Log` | `log1p(posted_rate)` | 639.48 | 128.72 | 48.31 | 0.82440 | 7.2 |
| **`HGBR_RPM_L2`** | **`rate_per_mile * dist`** | **635.74** | **119.76** | **42.37** | **0.82645** | 5.1 |

**Key Insight:** Modeling `rate_per_mile` and multiplying by `distance` consistently outperforms direct `posted_rate` and `log1p(posted_rate)` across both linear (`Ridge`) and GBDT (`HistGradientBoostingRegressor`) families. It factors out the dominant `r = 0.91` linear distance relationship and stabilizes variance across short and long hauls.

### B. Loss Functions & Outlier Handling (`rate_per_mile` target)
| Experiment | Loss / Outlier Strategy | RMSE ($) | MAE ($) | MedAE ($) | R² |
|---|---|---:|---:|---:|---:|
| `HGBR_RPM_L2` | `squared_error` | 635.74 | 119.76 | 42.37 | 0.82645 |
| `HGBR_RPM_L1_MAE` | `absolute_error` | 638.24 | 126.74 | 53.01 | 0.82508 |
| **`HGBR_RPM_Winsor_0.5_99.5`** | **`squared_error` + train `[0.5%, 99.5%]` clip** | **634.64** | **114.64** | **38.06** | **0.82705** |
| `GBR_RPM_Huber` | `huber` (80 trees, subsample=0.4) | 636.51 | 115.16 | 41.08 | 0.82603 |

**Key Insight:** The large gap between `MedAE` (`~$38–$42`) and `RMSE` (`~$635`) confirms that `RMSE` is heavily driven by the ~0.3% extreme target anomalies. Clipping only the **training** `rate_per_mile` at `[0.5%, 99.5%]` (`HGBR_RPM_Winsor_0.5_99.5`) improves **every** metric simultaneously (`RMSE -1.10`, `MAE -5.12`, `MedAE -4.31`).

### C. Preprocessing & Feature Engineering Ablations
- **Negative `weight` handling:** `raw` (`634.01` RMSE / `115.99` MAE), `nan` (`634.53` / `116.28`), and `abs` (`635.74` / `119.76`) perform similarly when `weight_was_negative` is included; `abs(weight)` is physically sound and consistent across train and validation.
- **Feature progression (HGBR `squared_error`):**
  - `Feat_0_Minimal` (10 base features): RMSE `635.78`, MAE `120.81`, MedAE `44.45`
  - `Feat_1_PlusRoute` (+ haversine, circuity, bearing, `1/distance`, `log_distance`): RMSE `636.85`, MAE `123.85`
  - `Feat_2_PlusSpatial` (+ lat/lon, KMeans clusters, 5-fold OOF KNN spatial RPM): RMSE `636.01`, MAE **`116.91`**
  - `Feat_3_PlusTemporal` (+ `dow_sin/cos`, `is_weekend`, `doy_sin/cos`): RMSE `635.74`, MAE `119.76`, MedAE `42.37`
  - **`Feat_4_PlusOOF_TE`** (+ 5-fold OOF smoothed TE for `pickup`, `delivery`, `lane`): **RMSE `634.63`**, **MAE `116.89`**, **MedAE `40.46`**, **R² `0.82706`**
  - `Feat_5_PlusCityCats` (+ raw `pickup`/`delivery` categoricals): **degrades** to RMSE `637.76`, MAE `130.60` (high-cardinality city splits overfit).
  - `Feat_NoMarketQuote_DecSafe` (excluding `market_index` & `quote_signal`): RMSE `636.62`, MAE `124.14`, MedAE `47.21` (strong fallback when market signals are unavailable).

### D. Diverse Model Families & Blends (`Feat_4_PlusOOF_TE`)
| Experiment | RMSE ($) | MAE ($) | MedAE ($) | R² |
|---|---:|---:|---:|---:|
| `MLP_RPM` | 657.45 | 194.92 | 106.77 | 0.81440 |
| `Ridge_RPM_TE` | 639.29 | 125.29 | 46.88 | 0.82451 |
| `ExtraTrees_RPM` | 634.99 | 115.84 | 40.08 | 0.82686 |
| `HGBR_RPM_TE_L2` (`Feat_4_PlusOOF_TE`) | 634.63 | 116.89 | 40.46 | 0.82706 |
| **`Blend_HGBR_L2_L1`** (`0.65*L2 + 0.35*L1`) | **634.62** | **112.87** | **38.64** | **0.82706** |
| `Blend_HGBR_ET_MLP` (`0.65*HGBR + 0.20*ET + 0.15*MLP`) | 634.94 | 118.10 | 43.03 | 0.82689 |

---

## 3. Multi-Split Generalization Results

| Model | Split | RMSE ($) | MAE ($) | MedAE ($) | R² |
|---|---|---:|---:|---:|---:|
| `HGBR_RPM_Spatial_L2` | `chrono_oct_only` | 650.48 | 130.86 | 46.30 | 0.81891 |
| `HGBR_RPM_TE_L2` | `chrono_oct_only` | **650.25** | **127.22** | **44.01** | **0.81904** |
| `HGBR_RPM_Spatial_L2` | `unseen_city_4fold` | **606.81** | 121.39 | 43.86 | **0.83475** |
| `HGBR_RPM_TE_L2` | `unseen_city_4fold` | 607.58 | 122.64 | 45.09 | 0.83433 |
| `HGBR_RPM_CityCats_L2` | `unseen_city_4fold` | 606.90 | **114.55** | **43.55** | 0.83470 |
| `HGBR_RPM_Spatial_L2` | `st_sep_oct_seen` | 622.38 | 121.05 | 42.15 | 0.82960 |
| `HGBR_RPM_Spatial_L2` | `st_sep_oct_unseen` | 665.84 | 129.56 | 43.78 | 0.82099 |

**Key Takeaway:** On completely unseen cities (`unseen_city_4fold` and `st_sep_oct_unseen`), coordinate-based spatial features (`pickup_lat/lon`, `delivery_lat/lon`, KMeans clusters, and KNN-smoothed `rate_per_mile`) carry the generalization load without needing city IDs.

---

## 4. December Chart Schema Strategy

[`data/december-chart-inputs.csv`](../data/december-chart-inputs.csv) has 31 rows (`2025-12-01` to `2025-12-31`) for `Lexington -> Fort Wayne` (`360` mi, `Dry Van`, `32,000` lb) and omits `pickup_lat/lon`, `delivery_lat/lon`, `market_index`, and `quote_signal`.
- **Coordinates:** Deterministically looked up from `train-test.csv` (`Lexington` and `Fort Wayne` are both in the training set).
- **`market_index` & `quote_signal`:** Verified two leak-free options on all 31 December rows:
  1. Dedicated model trained with `include_market_quote=False` (`Feat_NoMarketQuote_DecSafe`): produces `$769.65–$783.83` (mean `$775.70`).
  2. Full model with `market_index` imputed from training-set day-of-week medians: produces `$770.14–$786.08` (mean `$776.99`).
- Using a dedicated `include_market_quote=False` model (or train-only day-of-week `market_index` imputation) avoids inventing unavailable future market data or leaking `validation.csv`.

---

## 5. Recommended Next Experiments (Before Final Submission)
1. **Combine Winsorization + `Feat_4_PlusOOF_TE` + `Blend_HGBR_L2_L1` + `ExtraTrees_RPM`:** We observed that `[0.5%, 99.5%]` train-only `rate_per_mile` winsorization gave the best single-model MAE (`$114.64`) and MedAE (`$38.06`), while `Feat_4_PlusOOF_TE` + `Blend_HGBR_L2_L1` gave `$112.87` MAE. Combining winsorized training with `Feat_4_PlusOOF_TE` and tuning the blend weights/hyperparameters (`max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`) is the highest-leverage next step.
2. **Test `doy_sin/cos` vs no `doy_sin/cos` on `chrono_sep_oct`:** Since `train-test.csv` only covers Jan–Oct (not Nov–Dec), verify whether `doy_sin/cos` extrapolates cleanly into Nov–Dec or if `dow_sin/cos` + `market_index` alone is safer.
3. **Final Training & Submission:** Once tuned on `chrono_sep_oct` and `unseen_city_4fold`, retrain on all 48,000 rows of `train-test.csv`, generate `validation_predictions.csv` and `data/december-chart-inputs.csv` predictions, and validate with `score.py`.
