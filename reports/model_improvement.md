# Task 3: Targeted Model Improvement & Generalization Report

**Script:** [`src/experiments_task3.py`](../src/experiments_task3.py)  
**Outputs:** [`outputs/task3_model_comparison.csv`](../outputs/task3_model_comparison.csv), [`outputs/task3_validation_metrics.json`](../outputs/task3_validation_metrics.json)  
**Seed:** `42`

---

## 1. Leakage Audit

All four validation splits and the [`FeaturePipeline`](../src/features.py) passed automated leakage assertions (`verify_no_leakage`):
- `chrono_sep_oct` & `chrono_oct_only`: `max(train.date) < min(val.date)`.
- `unseen_city_4fold`: zero overlap between training cities and each fold's 16 held-out cities (`pickup` or `delivery`).
- `st_sep_oct`: zero overlap between training cities and the 8 held-out cities in `st_sep_oct_unseen`, plus strict temporal separation (`Jan–Aug` vs `Sep–Oct`).
- `FeaturePipeline.fit_transform`: verified that 5-fold OOF `te_lane_rpm` and `pickup_knn_rpm` differ from in-sample `transform(train_df)` (no target memorization), and `0.5%–99.5%` winsorization quantiles are computed strictly on the training fold.

---

## 2. Multi-Split Validation Comparison (RMSE / MAE / MedAE)

### A. Temporal & Spatio-Temporal Splits
| Model | `chrono_sep_oct` (RMSE / MAE / MedAE) | `chrono_oct_only` (RMSE / MAE / MedAE) | `st_sep_oct_seen` (RMSE / MAE / MedAE) | `st_sep_oct_unseen` (RMSE / MAE / MedAE) |
|---|---|---|---|---|
| `HGBR_L2_NoWin` (Task 2 ref) | 634.63 / 116.89 / 40.46 | 650.25 / 127.22 / 44.01 | 624.59 / 125.65 / 44.20 | 666.19 / 129.33 / 47.40 |
| `HGBR_L2_WinTarget` | 635.09 / 115.57 / 38.45 | 650.27 / 124.55 / 43.99 | 623.87 / 117.82 / 38.74 | 667.73 / 123.79 / 41.25 |
| `HGBR_L2_WinBoth` | 635.10 / 115.18 / 38.17 | 650.75 / 125.74 / 42.75 | 624.24 / 118.08 / 39.47 | 667.47 / 123.14 / 41.29 |
| `HGBR_L2_WinBoth_NoDOY` | 636.47 / 117.45 / 41.15 | 649.62 / 117.47 / 38.50 | 627.19 / 123.71 / 46.80 | 668.62 / 127.13 / 45.30 |
| `HGBR_L1_WinBoth` | 638.82 / 127.14 / 52.37 | 656.78 / 153.78 / 79.59 | 628.69 / 128.82 / 56.94 | 667.81 / 137.03 / 58.36 |
| `ET_WinBoth` | 634.82 / 114.30 / 39.52 | 651.60 / 124.79 / 45.30 | 623.45 / 113.57 / 39.95 | 664.76 / 120.14 / 43.15 |
| **`Blend_DOY_L2_L1_ET_55_25_20`** | **634.75 / 111.92 / 37.70** | 650.88 / 127.08 / 49.23 | **623.57 / 112.49 / 38.41** | **665.41 / 117.83 / 39.36** |
| `Blend_NoDOY_L2_L1_ET_55_25_20` | 636.43 / 115.28 / 40.13 | 649.68 / 112.89 / 35.86 | 625.93 / 117.00 / 43.04 | 666.90 / 120.87 / 40.27 |
| **`HGBR_DecSafe_NoDOY`** | **631.04 / 110.94 / 36.11** | **645.95 / 110.04 / 33.25** | **620.09 / 115.30 / 39.10** | **662.77 / 120.39 / 41.00** |

### B. Spatial Generalization (`unseen_city_4fold`)
| Model | RMSE ($) | MAE ($) | MedAE ($) | R² |
|---|---:|---:|---:|---:|
| `HGBR_L2_NoWin` | 607.58 | 122.64 | 45.09 | 0.83433 |
| `HGBR_L2_WinBoth` | 604.77 | 110.86 | 36.15 | 0.83586 |
| `HGBR_L1_WinBoth` | **600.58** | **82.13** | **19.86** | **0.83812** |
| `ET_WinBoth` | 602.90 | 100.40 | 30.98 | 0.83688 |
| `Blend_DOY_L2_L1_ET_55_25_20` | 602.13 | 97.26 | 28.10 | 0.83729 |
| `Blend_DOY_L2_L1_ET_45_35_20` | 601.63 | 93.83 | 26.12 | 0.83756 |
| `HGBR_DecSafe_NoDOY` | 610.78 | 136.15 | 56.73 | 0.83258 |

---

## 3. Key Findings & Analysis

1. **Winsorizing `rate_per_mile` for BOTH target & OOF KNN/TE (`WinBoth`) helps consistently:**
   Compared to `HGBR_L2_NoWin`, `HGBR_L2_WinBoth` reduced MAE and MedAE across every split (`chrono_sep_oct` MAE `$116.89 -> $115.18`; `unseen_city_4fold` MAE `$122.64 -> $110.86`; `st_sep_oct_unseen` MAE `$129.33 -> $123.14`).
2. **3-Way Blend (`Blend_DOY_L2_L1_ET_55_25_20`) beats Task 2's best blend:**
   Combining `0.55 * HGBR_L2_WinBoth + 0.25 * HGBR_L1_WinBoth + 0.20 * ET_WinBoth` improved `chrono_sep_oct` MAE from `$112.87` (Task 2) to **`$111.92`** (MedAE **`$37.70`**), and achieved **`$97.26` MAE** on `unseen_city_4fold` and **`$117.83` MAE** on `st_sep_oct_unseen`.
3. **Day-of-Year (`doy_sin`, `doy_cos`) trade-off:**
   Keeping `doy_sin/cos` slightly helped `chrono_sep_oct` and `unseen_city_4fold`, **but hurt `chrono_oct_only`** (`Blend_DOY` MAE `$127.08` vs `Blend_NoDOY` MAE **`$112.89`**), because `HGBR_L1` overfit to `doy` at the unseen autumn boundary.
4. **Regime-shift resilience of `HGBR_DecSafe_NoDOY`:**
   On all 4 temporal/spatio-temporal splits (`chrono_sep_oct`, `chrono_oct_only`, `st_sep_oct_seen`, `st_sep_oct_unseen`), `HGBR_DecSafe_NoDOY` (excluding `market_index`, `quote_signal`, and `doy_sin/cos`) achieved the **lowest RMSE** (`631.04`, `645.95`, `620.09`, `662.77`), because `market_index` shifts downward in Sep–Dec (`~0.93` vs `~1.08` train mean) and `quote_signal` adds high within-day noise. However, on within-period `unseen_city_4fold`, `market_index` is in-distribution and `Blend_DOY_L2_L1_ET_55_25_20` strongly outperforms `DecSafe` (`MAE $97.26` vs `$136.15`).

---

## 4. December Chart Missing-Feature Strategy

Simulating [`data/december-chart-inputs.csv`](../data/december-chart-inputs.csv) on `chrono_sep_oct` (masking `market_index`, `quote_signal`, and `lat/lon`):

| Strategy | RMSE ($) | MAE ($) | MedAE ($) | R² | Dec 31-day Range ($) |
|---|---:|---:|---:|---:|---|
| **Dedicated `HGBR_DecSafe_NoDOY` (`include_market_quote=False`)** | **631.04** | **110.94** | **36.11** | **0.82901** | `816.34 – 831.39` (mean `824.99`) |
| Full model with train-DOW imputed `market_index` | 636.18 | 141.28 | 58.87 | 0.82621 | `788.49 – 802.52` (mean `795.28`) |

**Conclusion:** Imputing `market_index` with training-set day-of-week medians (`~1.08`) introduces a **+\$30 MAE penalty** due to the autumn/winter `market_index` shift. Using a dedicated **`DecSafe` (`include_market_quote=False`) model** for `december-chart-inputs.csv` is both more accurate and completely free of market-imputation assumptions.

---

## 5. Risks & Recommendations for Final Model Selection
- **Primary candidate for `validation.csv`:** Either a blend combining `Blend_DOY_L2_L1_ET_55_25_20` (strongest on `unseen_city_4fold`) with `HGBR_DecSafe_NoDOY` / `Blend_NoDOY` (strongest on temporal regime shift), which we can verify as a final candidate in the submission step.
- **Primary candidate for `december-chart-inputs.csv`:** Dedicated `DecSafe` (`include_market_quote=False`) ensemble (e.g., `HGBR_L2 + HGBR_L1 + ExtraTrees` without `market_index`, `quote_signal`, or `doy`).
- **Remaining risk:** `validation.csv` spans Nov–Dec (holiday freight dynamics around Thanksgiving and Christmas), which is outside the Jan–Oct training window; avoiding `doy_sin/cos` overfitting and blending `DecSafe` with full-feature models mitigates this extrapolation risk.
