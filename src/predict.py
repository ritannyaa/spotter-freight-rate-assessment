"""Final model training and prediction generation for Spotter Freight Rate Assessment.

Model selected: HGBR_DecSafe_NoDOY
- Target: rate_per_mile * distance, with train-only [0.5%, 99.5%] winsorization
- Features: route geometry, spatial coordinates/clusters/KNN, 5-fold OOF TE, day-of-week cycles
- Excluded for temporal/schema robustness: market_index, quote_signal, doy_sin/doy_cos

Usage:
    python src/predict.py
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FeatureConfig, FeaturePipeline, RANDOM_SEED


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_final_config() -> FeatureConfig:
    """Return the validated DecSafe_NoDOY feature configuration."""
    return FeatureConfig(
        negative_weight_strategy="abs",
        add_route_features=True,
        add_spatial_features=True,
        add_temporal_features=True,
        include_doy_features=False,
        add_target_encoding=True,
        include_market_quote=False,
        include_city_cats=False,
    )


def build_final_model() -> HistGradientBoostingRegressor:
    """Return the final HistGradientBoostingRegressor."""
    return HistGradientBoostingRegressor(
        loss="squared_error",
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


def main() -> None:
    train_path = DATA_DIR / "train-test.csv"
    val_path = DATA_DIR / "validation.csv"
    template_path = DATA_DIR / "validation-predictions-template.csv"
    dec_path = DATA_DIR / "december-chart-inputs.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    template_df = pd.read_csv(template_path)
    dec_df = pd.read_csv(dec_path)

    # Train-only 0.5% - 99.5% rate_per_mile winsorization
    y_train_rpm_raw = (train_df["posted_rate"] / train_df["distance"]).to_numpy(dtype=float)
    q_low, q_high = np.quantile(y_train_rpm_raw, [0.005, 0.995])
    y_train_rpm_win = np.clip(y_train_rpm_raw, q_low, q_high)

    # Fit leak-free feature pipeline & final model on all 48,000 labeled rows
    cfg = build_final_config()
    pipe = FeaturePipeline(config=cfg, random_state=RANDOM_SEED)
    X_train = pipe.fit_transform(train_df, y_rpm=y_train_rpm_win)

    model = build_final_model()
    model.fit(X_train, y_train_rpm_win)

    # Save trained artifacts
    with open(MODELS_DIR / "decsafe_feature_pipeline.pkl", "wb") as f:
        pickle.dump(pipe, f)
    with open(MODELS_DIR / "decsafe_hgbr_model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Predict on validation.csv (12,000 rows)
    X_val = pipe.transform(val_df)
    val_pred_rpm = model.predict(X_val)
    val_pred_rate = np.maximum(val_pred_rpm * val_df["distance"].to_numpy(dtype=float), 1.0)
    assert np.isfinite(val_pred_rate).all() and (val_pred_rate > 0).all(), "Invalid validation predictions"

    pred_map = dict(zip(val_df["load_id"].astype(str), np.round(val_pred_rate, 2)))
    out_val = template_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(pred_map)
    assert len(out_val) == 12_000, f"Expected 12,000 rows, got {len(out_val)}"
    assert not out_val["predicted_rate"].isna().any(), "Missing load_id match in template"
    out_val.to_csv(ROOT / "validation_predictions.csv", index=False)

    # Predict on december-chart-inputs.csv (31 rows)
    X_dec = pipe.transform(dec_df)
    dec_pred_rpm = model.predict(X_dec)
    dec_pred_rate = np.maximum(dec_pred_rpm * dec_df["distance"].to_numpy(dtype=float), 1.0)
    assert np.isfinite(dec_pred_rate).all() and (dec_pred_rate > 0).all(), "Invalid December predictions"

    out_dec = dec_df[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["predicted_rate"] = np.round(dec_pred_rate, 2)
    out_dec.to_csv(dec_path, index=False)

    # Save training & prediction metadata
    metadata = {
        "model_name": "HGBR_DecSafe_NoDOY",
        "random_seed": RANDOM_SEED,
        "train_rows": int(len(train_df)),
        "n_features": int(len(pipe.feature_names_)),
        "feature_names": pipe.feature_names_,
        "winsor_quantiles_rpm": [round(float(q_low), 5), round(float(q_high), 5)],
        "n_iter_": int(model.n_iter_),
        "validation_predictions_summary": {
            "rows": int(len(out_val)),
            "min": round(float(out_val["predicted_rate"].min()), 2),
            "median": round(float(out_val["predicted_rate"].median()), 2),
            "mean": round(float(out_val["predicted_rate"].mean()), 2),
            "max": round(float(out_val["predicted_rate"].max()), 2),
        },
        "december_predictions_summary": {
            "rows": int(len(out_dec)),
            "min": round(float(out_dec["predicted_rate"].min()), 2),
            "median": round(float(out_dec["predicted_rate"].median()), 2),
            "mean": round(float(out_dec["predicted_rate"].mean()), 2),
            "max": round(float(out_dec["predicted_rate"].max()), 2),
        },
    }
    with open(MODELS_DIR / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Final training & prediction generation complete:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
