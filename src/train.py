"""Reproducible model experiment pipeline for Spotter Freight Rate Assessment.

Runs structured experiments across:
- Baseline & target formulations (direct posted_rate, log1p, rate_per_mile * distance)
- Loss functions & outlier handling (L2, L1, Huber, train-only winsorization)
- Preprocessing & feature engineering ablations (negative weights, route, spatial, temporal, OOF TE)
- Diverse model families (Ridge, HistGradientBoosting, GradientBoosting, ExtraTrees, MLP, Blends)
- Multiple validation splits (chrono_sep_oct, chrono_oct_only, unseen_city_cv, spatio_temporal_sep_oct)
- December chart schema compatibility check (no final submission files generated)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FeatureConfig, FeaturePipeline, RANDOM_SEED
from validate import (
    compute_metrics,
    get_chrono_oct_split,
    get_chrono_sep_oct_split,
    get_spatio_temporal_split,
    get_unseen_city_folds,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_hgbr(loss: str = "squared_error", max_iter: int = 400, lr: float = 0.05, max_leaf_nodes: int = 63, min_samples_leaf: int = 30, l2: float = 1.0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss,
        learning_rate=lr,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_SEED,
        categorical_features="from_dtype",
    )


def fit_predict_model(
    model: Any,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: FeatureConfig,
    target_mode: str = "rpm",
    winsorize_rpm: tuple[float, float] | None = None,
) -> tuple[np.ndarray, float, list[str]]:
    """Fit pipeline + model on train_df and return val predictions on posted_rate scale."""
    t0 = time.perf_counter()
    y_train_rpm = (train_df["posted_rate"] / train_df["distance"]).to_numpy(dtype=float)

    pipe = FeaturePipeline(config=config, random_state=RANDOM_SEED)
    X_train = pipe.fit_transform(train_df, y_rpm=y_train_rpm)
    X_val = pipe.transform(val_df)

    # For models that do not accept pandas category dtype (e.g., Ridge, MLP, ExtraTrees, GBR)
    if not config.include_city_cats:
        X_train_fit = X_train
        X_val_fit = X_val
    else:
        X_train_fit = X_train
        X_val_fit = X_val

    if target_mode == "direct":
        y_fit = train_df["posted_rate"].to_numpy(dtype=float)
    elif target_mode == "log":
        y_fit = np.log1p(train_df["posted_rate"].to_numpy(dtype=float))
    elif target_mode == "rpm":
        y_fit = y_train_rpm.copy()
        if winsorize_rpm is not None:
            lo, hi = np.quantile(y_fit, winsorize_rpm)
            y_fit = np.clip(y_fit, lo, hi)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    model.fit(X_train_fit, y_fit)
    raw_pred = model.predict(X_val_fit)

    if target_mode == "direct":
        pred_rate = raw_pred
    elif target_mode == "log":
        pred_rate = np.expm1(raw_pred)
    elif target_mode == "rpm":
        pred_rate = raw_pred * val_df["distance"].to_numpy(dtype=float)

    pred_rate = np.maximum(pred_rate, 1.0)
    elapsed = round(time.perf_counter() - t0, 2)
    return pred_rate, elapsed, pipe.feature_names_


def run_experiments() -> None:
    df = pd.read_csv(DATA_DIR / "train-test.csv")
    dec_df = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")

    train_primary, val_primary = get_chrono_sep_oct_split(df)
    y_val_primary = val_primary["posted_rate"].to_numpy(dtype=float)

    results: list[dict[str, Any]] = []
    detailed_json: dict[str, Any] = {
        "splits": {
            "chrono_sep_oct": {
                "train_rows": int(len(train_primary)),
                "val_rows": int(len(val_primary)),
                "train_dates": f"{train_primary['date'].min()} to {train_primary['date'].max()}",
                "val_dates": f"{val_primary['date'].min()} to {val_primary['date'].max()}",
            }
        },
        "experiments": [],
    }

    def record(group: str, name: str, split_name: str, y_true: np.ndarray, y_pred: np.ndarray, elapsed: float, n_features: int, notes: str = "") -> dict[str, float]:
        m = compute_metrics(y_true, y_pred)
        row = {
            "group": group,
            "experiment": name,
            "split": split_name,
            "n_features": n_features,
            "fit_sec": elapsed,
            **m,
            "notes": notes,
        }
        results.append(row)
        print(f"[{group}] {name:30s} | {split_name:18s} | RMSE={m['rmse']:8.2f} | MAE={m['mae']:7.2f} | MedAE={m['medae']:6.2f} | R2={m['r2']:.5f} | {elapsed:.1f}s")
        return m

    # ------------------------------------------------------------------
    # Group A: Baseline & Target Formulations (chrono_sep_oct)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    train_rpm = train_primary["posted_rate"] / train_primary["distance"]
    eq_med_rpm = train_rpm.groupby(train_primary["equipment"]).median().to_dict()
    base_pred = val_primary["equipment"].map(eq_med_rpm).to_numpy() * val_primary["distance"].to_numpy()
    record("A_Baseline_Target", "Baseline_Equip_Median_RPM", "chrono_sep_oct", y_val_primary, base_pred, round(time.perf_counter() - t0, 3), 2, "Equipment median $/mi * distance")

    base_cfg = FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=False)

    for mode, label in [("direct", "Ridge_Direct"), ("log", "Ridge_Log"), ("rpm", "Ridge_RPM")]:
        pred, sec, fn = fit_predict_model(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), train_primary, val_primary, base_cfg, target_mode=mode)
        record("A_Baseline_Target", label, "chrono_sep_oct", y_val_primary, pred, sec, len(fn), f"target={mode}")

    for mode, label in [("direct", "HGBR_Direct"), ("log", "HGBR_Log"), ("rpm", "HGBR_RPM_L2")]:
        pred, sec, fn = fit_predict_model(make_hgbr(loss="squared_error"), train_primary, val_primary, base_cfg, target_mode=mode)
        record("A_Baseline_Target", label, "chrono_sep_oct", y_val_primary, pred, sec, len(fn), f"target={mode}")

    # ------------------------------------------------------------------
    # Group B: Loss Functions & Outlier Robustness (chrono_sep_oct)
    # ------------------------------------------------------------------
    pred_l2, sec_l2, fn = fit_predict_model(make_hgbr(loss="squared_error"), train_primary, val_primary, base_cfg, target_mode="rpm")
    pred_l1, sec_l1, _ = fit_predict_model(make_hgbr(loss="absolute_error"), train_primary, val_primary, base_cfg, target_mode="rpm")
    record("B_Loss_Outliers", "HGBR_RPM_L1_MAE", "chrono_sep_oct", y_val_primary, pred_l1, sec_l1, len(fn), "loss=absolute_error")

    pred_win, sec_win, _ = fit_predict_model(make_hgbr(loss="squared_error"), train_primary, val_primary, base_cfg, target_mode="rpm", winsorize_rpm=(0.005, 0.995))
    record("B_Loss_Outliers", "HGBR_RPM_Winsor_0.5_99.5", "chrono_sep_oct", y_val_primary, pred_win, sec_win, len(fn), "train rpm clipped [0.5%, 99.5%]")

    pred_huber, sec_huber, _ = fit_predict_model(
        GradientBoostingRegressor(loss="huber", learning_rate=0.08, n_estimators=80, max_depth=4, subsample=0.4, random_state=RANDOM_SEED),
        train_primary, val_primary, base_cfg, target_mode="rpm"
    )
    record("B_Loss_Outliers", "GBR_RPM_Huber", "chrono_sep_oct", y_val_primary, pred_huber, sec_huber, len(fn), "loss=huber, 80 trees, sub=0.4")

    # ------------------------------------------------------------------
    # Group C: Preprocessing & Feature Engineering Ablations
    # ------------------------------------------------------------------
    for nw in ["raw", "nan", "abs"]:
        cfg = FeatureConfig(negative_weight_strategy=nw, add_route_features=True, add_spatial_features=True, add_temporal_features=True)
        pred, sec, fn_c = fit_predict_model(make_hgbr(loss="squared_error"), train_primary, val_primary, cfg, target_mode="rpm")
        record("C_Preprocessing", f"HGBR_NegWeight_{nw}", "chrono_sep_oct", y_val_primary, pred, sec, len(fn_c), f"negative_weight={nw}")

    ablations = [
        ("Feat_0_Minimal", FeatureConfig(add_route_features=False, add_spatial_features=False, add_temporal_features=False, add_target_encoding=False)),
        ("Feat_1_PlusRoute", FeatureConfig(add_route_features=True, add_spatial_features=False, add_temporal_features=False, add_target_encoding=False)),
        ("Feat_2_PlusSpatial", FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=False, add_target_encoding=False)),
        ("Feat_3_PlusTemporal", FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=False)),
        ("Feat_4_PlusOOF_TE", FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=True)),
        ("Feat_5_PlusCityCats", FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=True, include_city_cats=True)),
        ("Feat_NoMarketQuote_DecSafe", FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=True, include_market_quote=False)),
    ]
    for label, cfg in ablations:
        pred, sec, fn_c = fit_predict_model(make_hgbr(loss="squared_error"), train_primary, val_primary, cfg, target_mode="rpm")
        record("C_Feature_Ablation", label, "chrono_sep_oct", y_val_primary, pred, sec, len(fn_c))

    # ------------------------------------------------------------------
    # Group D: Diverse Model Families & Ensembles (using best feature config)
    # ------------------------------------------------------------------
    best_cfg = FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=True)
    pred_hgbr_te_l2, sec_te_l2, fn_best = fit_predict_model(make_hgbr(loss="squared_error"), train_primary, val_primary, best_cfg, target_mode="rpm")
    pred_hgbr_te_l1, sec_te_l1, _ = fit_predict_model(make_hgbr(loss="absolute_error"), train_primary, val_primary, best_cfg, target_mode="rpm")

    pred_et, sec_et, _ = fit_predict_model(
        ExtraTreesRegressor(n_estimators=80, max_depth=16, min_samples_leaf=10, n_jobs=1, random_state=RANDOM_SEED),
        train_primary, val_primary, best_cfg, target_mode="rpm"
    )
    record("D_Model_Families", "ExtraTrees_RPM", "chrono_sep_oct", y_val_primary, pred_et, sec_et, len(fn_best))

    pred_mlp, sec_mlp, _ = fit_predict_model(
        make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=RANDOM_SEED)),
        train_primary, val_primary, best_cfg, target_mode="rpm"
    )
    record("D_Model_Families", "MLP_RPM", "chrono_sep_oct", y_val_primary, pred_mlp, sec_mlp, len(fn_best))

    pred_ridge_te, _, _ = fit_predict_model(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), train_primary, val_primary, best_cfg, target_mode="rpm")
    record("D_Model_Families", "Ridge_RPM_TE", "chrono_sep_oct", y_val_primary, pred_ridge_te, 0.2, len(fn_best))

    blend_l2_l1 = 0.65 * pred_hgbr_te_l2 + 0.35 * pred_hgbr_te_l1
    record("D_Model_Families", "Blend_HGBR_L2_L1", "chrono_sep_oct", y_val_primary, blend_l2_l1, 0.0, len(fn_best), "0.65*L2 + 0.35*L1")

    blend_diverse = 0.65 * pred_hgbr_te_l2 + 0.20 * pred_et + 0.15 * pred_mlp
    record("D_Model_Families", "Blend_HGBR_ET_MLP", "chrono_sep_oct", y_val_primary, blend_diverse, 0.0, len(fn_best), "0.65*HGBR + 0.20*ET + 0.15*MLP")

    # ------------------------------------------------------------------
    # Group E: Multi-Split Validation (Oct-only, Unseen-City CV, Spatio-Temporal)
    # ------------------------------------------------------------------
    # 1. Recent temporal holdout (Oct only)
    tr_oct, va_oct = get_chrono_oct_split(df)
    y_oct = va_oct["posted_rate"].to_numpy(dtype=float)
    for label, cfg, loss in [
        ("HGBR_RPM_Spatial_L2", base_cfg, "squared_error"),
        ("HGBR_RPM_TE_L2", best_cfg, "squared_error"),
        ("HGBR_RPM_TE_L1", best_cfg, "absolute_error"),
    ]:
        p, s, f_n = fit_predict_model(make_hgbr(loss=loss), tr_oct, va_oct, cfg, target_mode="rpm")
        record("E_Multi_Split", label, "chrono_oct_only", y_oct, p, s, len(f_n))

    # 2. 4-fold Unseen-City CV
    for label, cfg, loss in [
        ("HGBR_RPM_Spatial_L2", base_cfg, "squared_error"),
        ("HGBR_RPM_TE_L2", best_cfg, "squared_error"),
        ("HGBR_RPM_CityCats_L2", FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=True, include_city_cats=True), "squared_error"),
    ]:
        fold_preds, fold_trues = [], []
        t_cv = time.perf_counter()
        for _, tr_f, va_f in get_unseen_city_folds(df, n_folds=4, seed=RANDOM_SEED):
            p_f, _, f_n = fit_predict_model(make_hgbr(loss=loss), tr_f, va_f, cfg, target_mode="rpm")
            fold_preds.append(p_f)
            fold_trues.append(va_f["posted_rate"].to_numpy(dtype=float))
        record("E_Multi_Split", label, "unseen_city_4fold", np.concatenate(fold_trues), np.concatenate(fold_preds), round(time.perf_counter() - t_cv, 2), len(f_n))

    # 3. Combined Spatio-Temporal Split (Sep-Oct seen vs unseen cities)
    tr_st, va_seen, va_unseen = get_spatio_temporal_split(df, n_heldout_cities=8, seed=RANDOM_SEED)
    for label, cfg in [("HGBR_RPM_Spatial_L2", base_cfg), ("HGBR_RPM_TE_L2", best_cfg)]:
        p_seen, s1, f_n = fit_predict_model(make_hgbr(loss="squared_error"), tr_st, va_seen, cfg, target_mode="rpm")
        p_unseen, s2, _ = fit_predict_model(make_hgbr(loss="squared_error"), tr_st, va_unseen, cfg, target_mode="rpm")
        record("E_Multi_Split", label, "st_sep_oct_seen", va_seen["posted_rate"].to_numpy(dtype=float), p_seen, s1, len(f_n))
        record("E_Multi_Split", label, "st_sep_oct_unseen", va_unseen["posted_rate"].to_numpy(dtype=float), p_unseen, s2, len(f_n))

    # ------------------------------------------------------------------
    # Group F: December Chart Schema Compatibility Check (no final files written)
    # ------------------------------------------------------------------
    dec_cfg_no_mq = FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=True, include_market_quote=False)
    dec_pred_no_mq, _, _ = fit_predict_model(make_hgbr(loss="squared_error"), df, dec_df, dec_cfg_no_mq, target_mode="rpm")
    dec_pred_dow_mq, _, _ = fit_predict_model(make_hgbr(loss="squared_error"), df, dec_df, best_cfg, target_mode="rpm")

    detailed_json["december_schema_check"] = {
        "n_rows": int(len(dec_df)),
        "no_market_quote_min": round(float(dec_pred_no_mq.min()), 2),
        "no_market_quote_max": round(float(dec_pred_no_mq.max()), 2),
        "no_market_quote_mean": round(float(dec_pred_no_mq.mean()), 2),
        "dow_imputed_mq_min": round(float(dec_pred_dow_mq.min()), 2),
        "dow_imputed_mq_max": round(float(dec_pred_dow_mq.max()), 2),
        "dow_imputed_mq_mean": round(float(dec_pred_dow_mq.mean()), 2),
    }
    print("\nDecember schema check:", json.dumps(detailed_json["december_schema_check"], indent=2))

    # Save outputs
    comp_df = pd.DataFrame(results)
    comp_path = OUT_DIR / "model_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    detailed_json["experiments"] = results
    metrics_path = OUT_DIR / "validation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(detailed_json, f, indent=2)

    print(f"\nSaved {comp_path} and {metrics_path}")


if __name__ == "__main__":
    run_experiments()
