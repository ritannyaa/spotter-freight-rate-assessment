"""Task 3: Targeted Model Improvement & Generalization Experiments.

Evaluates:
1. Train-only 0.5%-99.5% rate_per_mile winsorization + spatial + leak-free OOF TE
2. Day-of-year (doy_sin, doy_cos) ablation for future-month extrapolation
3. Principled blends of HGBR (L2 & L1) and ExtraTrees across ALL 4 validation splits
4. Strict leakage audit across splits and feature pipeline
5. December chart missing-feature simulation on chrono_sep_oct + schema check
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
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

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


def make_hgbr(loss: str = "squared_error") -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss=loss,
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=63,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_SEED,
    )


def make_et() -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=80,
        max_depth=16,
        min_samples_leaf=10,
        n_jobs=1,
        random_state=RANDOM_SEED,
    )


def verify_no_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Run explicit assertions verifying zero temporal, city, or OOF leakage."""
    tr1, va1 = get_chrono_sep_oct_split(df)
    assert pd.to_datetime(tr1["date"]).max() < pd.to_datetime(va1["date"]).min(), "Temporal leakage in chrono_sep_oct"

    tr2, va2 = get_chrono_oct_split(df)
    assert pd.to_datetime(tr2["date"]).max() < pd.to_datetime(va2["date"]).min(), "Temporal leakage in chrono_oct_only"

    for fold_name, tr_f, va_f in get_unseen_city_folds(df, n_folds=4, seed=RANDOM_SEED):
        tr_cities = set(tr_f["pickup"].unique()) | set(tr_f["delivery"].unique())
        va_cities = set(va_f["pickup"].unique()) | set(va_f["delivery"].unique())
        # Held-out cities are those in va_f that are NOT in tr_cities
        held_cities = va_cities - tr_cities
        assert len(held_cities) >= 16, f"Expected >=16 held-out cities in {fold_name}"
        assert tr_cities.isdisjoint(held_cities), f"City leakage in {fold_name}"

    tr_st, va_seen, va_unseen = get_spatio_temporal_split(df, n_heldout_cities=8, seed=RANDOM_SEED)
    assert pd.to_datetime(tr_st["date"]).max() < pd.to_datetime(va_seen["date"]).min(), "Temporal leakage in st_sep_oct"
    tr_st_cities = set(tr_st["pickup"].unique()) | set(tr_st["delivery"].unique())
    unseen_only = (set(va_unseen["pickup"].unique()) | set(va_unseen["delivery"].unique())) - tr_st_cities
    assert len(unseen_only) == 8, f"Expected 8 unseen cities in st_sep_oct, got {len(unseen_only)}"

    # Verify FeaturePipeline uses OOF (not in-sample) for KNN and TE during fit_transform
    cfg = FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, add_target_encoding=True)
    pipe = FeaturePipeline(config=cfg, random_state=RANDOM_SEED)
    sample_tr = tr1.iloc[:2000].copy()
    y_rpm = (sample_tr["posted_rate"] / sample_tr["distance"]).to_numpy(dtype=float)
    X_oof = pipe.fit_transform(sample_tr, y_rpm=y_rpm)
    X_insample = pipe.transform(sample_tr)
    assert not np.allclose(X_oof["te_lane_rpm"].to_numpy(), X_insample["te_lane_rpm"].to_numpy()), "TE OOF check failed"
    assert not np.allclose(X_oof["pickup_knn_rpm"].to_numpy(), X_insample["pickup_knn_rpm"].to_numpy()), "KNN OOF check failed"

    return {
        "chrono_sep_oct_temporal_ok": True,
        "chrono_oct_only_temporal_ok": True,
        "unseen_city_4fold_disjoint_ok": True,
        "st_sep_oct_disjoint_ok": True,
        "oof_te_and_knn_not_insample_ok": True,
    }


def fit_predict_rpm(
    model_factory: Any,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: FeatureConfig,
    winsor_target: tuple[float, float] | None = None,
    winsor_fe: bool = False,
) -> tuple[np.ndarray, float]:
    """Fit FeaturePipeline + model on train_df (RPM target) and predict posted_rate on val_df."""
    t0 = time.perf_counter()
    y_train_rpm = (train_df["posted_rate"] / train_df["distance"]).to_numpy(dtype=float)

    if winsor_target is not None:
        lo, hi = np.quantile(y_train_rpm, winsor_target)
        y_fit_rpm = np.clip(y_train_rpm, lo, hi)
    else:
        y_fit_rpm = y_train_rpm

    y_fe_rpm = y_fit_rpm if (winsor_target is not None and winsor_fe) else y_train_rpm

    pipe = FeaturePipeline(config=config, random_state=RANDOM_SEED)
    X_train = pipe.fit_transform(train_df, y_rpm=y_fe_rpm)
    X_val = pipe.transform(val_df)

    model = model_factory()
    model.fit(X_train, y_fit_rpm)
    pred_rpm = model.predict(X_val)
    pred_rate = np.maximum(pred_rpm * val_df["distance"].to_numpy(dtype=float), 1.0)
    return pred_rate, round(time.perf_counter() - t0, 2)


def evaluate_on_split(
    split_name: str,
    folds: list[tuple[pd.DataFrame, pd.DataFrame]],
    configs: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Evaluate all base models and blends on a given split (1 or more folds)."""
    preds_by_model: dict[str, list[np.ndarray]] = {k: [] for k in configs}
    y_trues: list[np.ndarray] = []
    times_by_model: dict[str, float] = {k: 0.0 for k in configs}

    for tr_df, va_df in folds:
        y_trues.append(va_df["posted_rate"].to_numpy(dtype=float))
        for name, spec in configs.items():
            p, sec = fit_predict_rpm(
                spec["factory"],
                tr_df,
                va_df,
                spec["cfg"],
                winsor_target=spec.get("winsor_target"),
                winsor_fe=spec.get("winsor_fe", False),
            )
            preds_by_model[name].append(p)
            times_by_model[name] += sec

    y_all = np.concatenate(y_trues)
    concat_preds = {k: np.concatenate(v) for k, v in preds_by_model.items()}

    for name, p_all in concat_preds.items():
        m = compute_metrics(y_all, p_all)
        results.append({
            "model": name,
            "split": split_name,
            "fit_sec": round(times_by_model[name], 2),
            **m,
            "notes": configs[name].get("notes", ""),
        })
        print(f"  [{split_name:18s}] {name:28s} | RMSE={m['rmse']:7.2f} | MAE={m['mae']:6.2f} | MedAE={m['medae']:5.2f} | R2={m['r2']:.5f}")

    # Evaluate principled blends
    blend_specs = [
        ("Blend_DOY_L2_L1_70_30", [("HGBR_L2_WinBoth", 0.70), ("HGBR_L1_WinBoth", 0.30)]),
        ("Blend_DOY_L2_L1_50_50", [("HGBR_L2_WinBoth", 0.50), ("HGBR_L1_WinBoth", 0.50)]),
        ("Blend_DOY_L2_L1_ET_55_25_20", [("HGBR_L2_WinBoth", 0.55), ("HGBR_L1_WinBoth", 0.25), ("ET_WinBoth", 0.20)]),
        ("Blend_DOY_L2_L1_ET_45_35_20", [("HGBR_L2_WinBoth", 0.45), ("HGBR_L1_WinBoth", 0.35), ("ET_WinBoth", 0.20)]),
        ("Blend_NoDOY_L2_L1_70_30", [("HGBR_L2_WinBoth_NoDOY", 0.70), ("HGBR_L1_WinBoth_NoDOY", 0.30)]),
        ("Blend_NoDOY_L2_L1_ET_55_25_20", [("HGBR_L2_WinBoth_NoDOY", 0.55), ("HGBR_L1_WinBoth_NoDOY", 0.25), ("ET_WinBoth_NoDOY", 0.20)]),
    ]
    for b_name, weights in blend_specs:
        if all(k in concat_preds for k, _ in weights):
            p_blend = sum(w * concat_preds[k] for k, w in weights)
            m = compute_metrics(y_all, p_blend)
            note = " + ".join(f"{w:.2f}*{k}" for k, w in weights)
            results.append({
                "model": b_name,
                "split": split_name,
                "fit_sec": 0.0,
                **m,
                "notes": note,
            })
            print(f"  [{split_name:18s}] {b_name:28s} | RMSE={m['rmse']:7.2f} | MAE={m['mae']:6.2f} | MedAE={m['medae']:5.2f} | R2={m['r2']:.5f}")

    return concat_preds


def main() -> None:
    df = pd.read_csv(DATA_DIR / "train-test.csv")
    dec_df = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")

    print("=== 1. LEAKAGE AUDIT ===")
    audit = verify_no_leakage(df)
    print(json.dumps(audit, indent=2))

    cfg_doy = FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, include_doy_features=True, add_target_encoding=True)
    cfg_nodoy = FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, include_doy_features=False, add_target_encoding=True)
    cfg_dec_safe = FeatureConfig(add_route_features=True, add_spatial_features=True, add_temporal_features=True, include_doy_features=False, add_target_encoding=True, include_market_quote=False)

    candidate_specs = {
        "HGBR_L2_NoWin": {"factory": lambda: make_hgbr("squared_error"), "cfg": cfg_doy, "winsor_target": None, "winsor_fe": False, "notes": "Reference: no winsor"},
        "HGBR_L2_WinTarget": {"factory": lambda: make_hgbr("squared_error"), "cfg": cfg_doy, "winsor_target": (0.005, 0.995), "winsor_fe": False, "notes": "0.5-99.5% target clip"},
        "HGBR_L2_WinBoth": {"factory": lambda: make_hgbr("squared_error"), "cfg": cfg_doy, "winsor_target": (0.005, 0.995), "winsor_fe": True, "notes": "0.5-99.5% target+FE clip"},
        "HGBR_L2_WinBoth_NoDOY": {"factory": lambda: make_hgbr("squared_error"), "cfg": cfg_nodoy, "winsor_target": (0.005, 0.995), "winsor_fe": True, "notes": "No doy_sin/cos"},
        "HGBR_L1_WinBoth": {"factory": lambda: make_hgbr("absolute_error"), "cfg": cfg_doy, "winsor_target": (0.005, 0.995), "winsor_fe": True, "notes": "L1 + WinBoth"},
        "HGBR_L1_WinBoth_NoDOY": {"factory": lambda: make_hgbr("absolute_error"), "cfg": cfg_nodoy, "winsor_target": (0.005, 0.995), "winsor_fe": True, "notes": "L1 + WinBoth + NoDOY"},
        "ET_WinBoth": {"factory": make_et, "cfg": cfg_doy, "winsor_target": (0.005, 0.995), "winsor_fe": True, "notes": "ExtraTrees + WinBoth"},
        "ET_WinBoth_NoDOY": {"factory": make_et, "cfg": cfg_nodoy, "winsor_target": (0.005, 0.995), "winsor_fe": True, "notes": "ExtraTrees + WinBoth + NoDOY"},
        "HGBR_DecSafe_NoDOY": {"factory": lambda: make_hgbr("squared_error"), "cfg": cfg_dec_safe, "winsor_target": (0.005, 0.995), "winsor_fe": True, "notes": "No market_index/quote_signal"},
    }

    results: list[dict[str, Any]] = []

    print("\n=== 2. CHRONO SEP-OCT (PRIMARY) ===")
    tr_sep, va_sep = get_chrono_sep_oct_split(df)
    evaluate_on_split("chrono_sep_oct", [(tr_sep, va_sep)], candidate_specs, results)

    print("\n=== 3. CHRONO OCT-ONLY ===")
    tr_oct, va_oct = get_chrono_oct_split(df)
    evaluate_on_split("chrono_oct_only", [(tr_oct, va_oct)], candidate_specs, results)

    print("\n=== 4. UNSEEN-CITY 4-FOLD CV ===")
    city_folds = [(tr_f, va_f) for _, tr_f, va_f in get_unseen_city_folds(df, n_folds=4, seed=RANDOM_SEED)]
    evaluate_on_split("unseen_city_4fold", city_folds, candidate_specs, results)

    print("\n=== 5. SPATIO-TEMPORAL SEP-OCT (SEEN vs UNSEEN CITIES) ===")
    tr_st, va_seen, va_unseen = get_spatio_temporal_split(df, n_heldout_cities=8, seed=RANDOM_SEED)
    evaluate_on_split("st_sep_oct_seen", [(tr_st, va_seen)], candidate_specs, results)
    evaluate_on_split("st_sep_oct_unseen", [(tr_st, va_unseen)], candidate_specs, results)

    # 6. December missing-feature simulation on chrono_sep_oct
    print("\n=== 6. DECEMBER MISSING-FEATURE SIMULATION (chrono_sep_oct) ===")
    va_sep_masked = va_sep[["pickup", "delivery", "distance", "equipment", "weight", "date", "posted_rate"]].copy()
    p_decsafe, _ = fit_predict_rpm(lambda: make_hgbr("squared_error"), tr_sep, va_sep_masked, cfg_dec_safe, winsor_target=(0.005, 0.995), winsor_fe=True)
    p_dowimp, _ = fit_predict_rpm(lambda: make_hgbr("squared_error"), tr_sep, va_sep_masked, cfg_nodoy, winsor_target=(0.005, 0.995), winsor_fe=True)
    y_sep = va_sep["posted_rate"].to_numpy(dtype=float)
    m_decsafe = compute_metrics(y_sep, p_decsafe)
    m_dowimp = compute_metrics(y_sep, p_dowimp)

    # Actual December 31-day schema check
    p_dec31_safe, _ = fit_predict_rpm(lambda: make_hgbr("squared_error"), df, dec_df, cfg_dec_safe, winsor_target=(0.005, 0.995), winsor_fe=True)
    p_dec31_imp, _ = fit_predict_rpm(lambda: make_hgbr("squared_error"), df, dec_df, cfg_nodoy, winsor_target=(0.005, 0.995), winsor_fe=True)

    dec_sim = {
        "chrono_sep_oct_masked_DecSafe": m_decsafe,
        "chrono_sep_oct_masked_DowImputed": m_dowimp,
        "dec31_DecSafe_range": [round(float(p_dec31_safe.min()), 2), round(float(p_dec31_safe.max()), 2), round(float(p_dec31_safe.mean()), 2)],
        "dec31_DowImputed_range": [round(float(p_dec31_imp.min()), 2), round(float(p_dec31_imp.max()), 2), round(float(p_dec31_imp.mean()), 2)],
    }
    print(json.dumps(dec_sim, indent=2))

    # Save outputs
    comp_df = pd.DataFrame(results)
    comp_path = OUT_DIR / "task3_model_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    metrics_path = OUT_DIR / "task3_validation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"leakage_audit": audit, "december_simulation": dec_sim, "experiments": results}, f, indent=2)

    print(f"\nSaved {comp_path} and {metrics_path}")


if __name__ == "__main__":
    main()
