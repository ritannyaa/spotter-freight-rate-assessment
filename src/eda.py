"""Exploratory Data Analysis (EDA) and Data Quality Analysis for Spotter Freight Rate Assessment.

This script inspects:
- data/train-test.csv (labeled development dataset)
- data/validation.csv (unlabeled Nov-Dec evaluation features - inspected ONLY for schema,
  missingness, date range, and covariate shift; never used for fitting or tuning)
- data/december-chart-inputs.csv (31-day fixed-lane December inputs)

Outputs:
- outputs/*.png : diagnostic visualizations
- outputs/eda_metrics.json : structured summary statistics
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs") / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")


def haversine_miles(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Compute great-circle distance in miles between two lat/lon pairs."""
    r_miles = 3958.7613
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def iqr_outlier_summary(series: pd.Series) -> dict[str, float]:
    """Return IQR fences and outlier counts for a numeric series."""
    clean = series.dropna()
    if clean.empty:
        return {"q1": np.nan, "q3": np.nan, "iqr": np.nan, "low_fence": np.nan, "high_fence": np.nan, "n_outliers": 0, "pct_outliers": 0.0}
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    n_out = int(((clean < low) | (clean > high)).sum())
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "low_fence": low,
        "high_fence": high,
        "n_outliers": n_out,
        "pct_outliers": round(100.0 * n_out / len(clean), 3),
    }


def analyze_missingness(df: pd.DataFrame, name: str) -> dict[str, dict[str, float]]:
    """Summarize missing value counts and percentages per column."""
    summary: dict[str, dict[str, float]] = {}
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        summary[col] = {
            "missing_count": n_miss,
            "missing_pct": round(100.0 * n_miss / len(df), 4),
        }
    print(f"\n=== Missing Values: {name} (n={len(df):,}) ===")
    miss_df = pd.DataFrame(summary).T
    print(miss_df[miss_df["missing_count"] > 0].to_string())
    if (miss_df["missing_count"] == 0).all():
        print("No missing values.")
    return summary


def main() -> None:
    train_path = DATA_DIR / "train-test.csv"
    val_path = DATA_DIR / "validation.csv"
    dec_path = DATA_DIR / "december-chart-inputs.csv"

    df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    dec_df = pd.read_csv(dec_path)

    metrics: dict[str, object] = {}

    # 1. Dimensions, columns, dtypes, target
    print("=== 1. DATASET DIMENSIONS & SCHEMA ===")
    print(f"train-test.csv: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"validation.csv: {val_df.shape[0]:,} rows x {val_df.shape[1]} cols")
    print(f"december-chart-inputs.csv: {dec_df.shape[0]:,} rows x {dec_df.shape[1]} cols")
    print("\ntrain-test.csv dtypes:")
    print(df.dtypes.to_string())

    df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
    val_df["date_dt"] = pd.to_datetime(val_df["date"], errors="coerce")
    dec_df["date_dt"] = pd.to_datetime(dec_df["date"], errors="coerce")

    metrics["shapes"] = {
        "train_test": list(df.shape),
        "validation": list(val_df.shape),
        "december_chart": list(dec_df.shape),
    }
    metrics["date_ranges"] = {
        "train_test_min": str(df["date_dt"].min().date()),
        "train_test_max": str(df["date_dt"].max().date()),
        "train_test_n_days": int(df["date_dt"].nunique()),
        "validation_min": str(val_df["date_dt"].min().date()),
        "validation_max": str(val_df["date_dt"].max().date()),
        "validation_n_days": int(val_df["date_dt"].nunique()),
        "december_min": str(dec_df["date_dt"].min().date()),
        "december_max": str(dec_df["date_dt"].max().date()),
    }
    print("\nDate ranges:")
    print(json.dumps(metrics["date_ranges"], indent=2))

    # 2. Missing values & their distributions
    miss_train = analyze_missingness(df.drop(columns=["date_dt"]), "train-test.csv")
    miss_val = analyze_missingness(val_df.drop(columns=["date_dt"]), "validation.csv")
    metrics["missingness"] = {"train_test": miss_train, "validation": miss_val}

    # Check if missingness correlates with target or month/equipment
    df["month"] = df["date_dt"].dt.to_period("M").astype(str)
    val_df["month"] = val_df["date_dt"].dt.to_period("M").astype(str)

    miss_corr = {}
    for col in df.columns:
        if df[col].isna().any():
            is_miss = df[col].isna()
            mean_miss = float(df.loc[is_miss, "posted_rate"].mean())
            mean_pres = float(df.loc[~is_miss, "posted_rate"].mean())
            miss_corr[col] = {
                "mean_rate_when_missing": round(mean_miss, 2),
                "mean_rate_when_present": round(mean_pres, 2),
                "pct_missing_by_month": {
                    k: round(100.0 * v, 2)
                    for k, v in is_miss.groupby(df["month"]).mean().to_dict().items()
                },
            }
    metrics["missingness_target_relationship"] = miss_corr
    print("\nMissingness vs posted_rate:")
    print(json.dumps(miss_corr, indent=2))

    # Plot 1: Missing values comparison
    common_cols = [c for c in val_df.columns if c not in ("date_dt", "month")]
    miss_plot_df = pd.DataFrame({
        "train-test": [miss_train[c]["missing_pct"] for c in common_cols],
        "validation": [miss_val[c]["missing_pct"] for c in common_cols],
    }, index=common_cols)
    miss_plot_df = miss_plot_df[(miss_plot_df["train-test"] > 0) | (miss_plot_df["validation"] > 0)]
    if not miss_plot_df.empty:
        ax = miss_plot_df.plot(kind="bar", figsize=(8, 4.5), color=["#064A56", "#D97706"])
        ax.set_title("Missing Value Percentage: Train-Test vs Validation")
        ax.set_ylabel("Missing (%)")
        ax.set_xlabel("Column")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "01_missing_values.png", dpi=160)
        plt.close()

    # 3. Duplicate records & potential data leakage
    print("\n=== 3. DUPLICATES & POTENTIAL DATA LEAKAGE ===")
    n_dup_load_id = int(df["load_id"].duplicated().sum())
    n_exact_dup_no_id = int(df.drop(columns=["load_id", "date_dt", "month"]).duplicated().sum())
    feature_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date"]
    n_dup_core_features = int(df.duplicated(subset=feature_cols).sum())
    n_dup_all_features = int(df.drop(columns=["load_id", "posted_rate", "date_dt", "month"]).duplicated().sum())

    # Check if duplicate core features have identical or different posted_rate
    dup_mask = df.duplicated(subset=feature_cols, keep=False)
    dup_groups = df.loc[dup_mask].groupby(feature_cols, dropna=False)["posted_rate"].agg(["count", "std", "min", "max"])
    metrics["duplicates"] = {
        "duplicate_load_id": n_dup_load_id,
        "exact_row_duplicates_excl_id": n_exact_dup_no_id,
        "duplicate_core_features": n_dup_core_features,
        "duplicate_all_features_excl_target": n_dup_all_features,
        "dup_core_feature_groups": int(len(dup_groups)),
        "dup_core_feature_mean_rate_std": round(float(dup_groups["std"].mean()), 2) if len(dup_groups) else 0.0,
    }
    print(json.dumps(metrics["duplicates"], indent=2))

    # Potential data leakage / coordinate consistency / quote_signal analysis
    # Check if lat/lon are 1-to-1 with city names
    pickup_coord_nunique = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().max().to_dict()
    delivery_coord_nunique = df.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique().max().to_dict()

    df["haversine_miles"] = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    df["circuity"] = df["distance"] / df["haversine_miles"].replace(0, np.nan)
    df["rate_per_mile"] = df["posted_rate"] / df["distance"].replace(0, np.nan)
    df["quote_implied_rate"] = df["quote_signal"] * df["distance"]
    df["rate_minus_quote_implied"] = df["posted_rate"] - df["quote_implied_rate"]
    df["rpm_minus_quote"] = df["rate_per_mile"] - df["quote_signal"]

    valid_q = df["quote_signal"].notna() & (df["distance"] > 0) & df["posted_rate"].notna()
    corr_quote_rpm = float(df.loc[valid_q, "rate_per_mile"].corr(df.loc[valid_q, "quote_signal"]))
    corr_quote_implied = float(df.loc[valid_q, "posted_rate"].corr(df.loc[valid_q, "quote_implied_rate"]))
    mae_quote_implied = float((df.loc[valid_q, "posted_rate"] - df.loc[valid_q, "quote_implied_rate"]).abs().mean())

    metrics["leakage_and_signals"] = {
        "pickup_max_unique_coords_per_city": {k: int(v) for k, v in pickup_coord_nunique.items()},
        "delivery_max_unique_coords_per_city": {k: int(v) for k, v in delivery_coord_nunique.items()},
        "corr_quote_signal_vs_rate_per_mile": round(corr_quote_rpm, 5),
        "corr_quote_implied_rate_vs_posted_rate": round(corr_quote_implied, 5),
        "mae_quote_signal_times_distance_vs_posted_rate": round(mae_quote_implied, 2),
        "rpm_minus_quote_mean": round(float(df.loc[valid_q, "rpm_minus_quote"].mean()), 4),
        "rpm_minus_quote_std": round(float(df.loc[valid_q, "rpm_minus_quote"].std()), 4),
        "december_chart_missing_columns": [c for c in val_df.columns if c not in dec_df.columns and c not in ("load_id", "date_dt", "month")],
    }
    print("\nLeakage & Signal Diagnostics:")
    print(json.dumps(metrics["leakage_and_signals"], indent=2))

    # 4. Numerical feature distributions, outliers, suspicious values
    print("\n=== 4. NUMERICAL DISTRIBUTIONS & OUTLIERS ===")
    num_cols = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight", "market_index", "quote_signal", "posted_rate", "rate_per_mile", "circuity"]
    num_summary = {}
    for col in num_cols:
        s = df[col]
        desc = s.describe(percentiles=[0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]).to_dict()
        desc = {k: round(float(v), 4) if pd.notna(v) else None for k, v in desc.items()}
        desc["skew"] = round(float(s.skew()), 4)
        desc["kurtosis"] = round(float(s.kurtosis()), 4)
        desc["n_le_zero"] = int((s <= 0).sum())
        desc["iqr_outliers"] = iqr_outlier_summary(s)
        num_summary[col] = desc

    # Suspicious value checks
    suspicious = {
        "distance_le_0": int((df["distance"] <= 0).sum()),
        "distance_lt_50": int((df["distance"] < 50).sum()),
        "distance_gt_3500": int((df["distance"] > 3500).sum()),
        "weight_le_0": int((df["weight"] <= 0).sum()),
        "weight_lt_5000": int((df["weight"] < 5000).sum()),
        "weight_gt_45000": int((df["weight"] > 45000).sum()),
        "weight_gt_80000": int((df["weight"] > 80000).sum()),
        "posted_rate_le_0": int((df["posted_rate"] <= 0).sum()),
        "posted_rate_lt_100": int((df["posted_rate"] < 100).sum()),
        "posted_rate_gt_10000": int((df["posted_rate"] > 10000).sum()),
        "rpm_lt_0_5": int((df["rate_per_mile"] < 0.5).sum()),
        "rpm_gt_10": int((df["rate_per_mile"] > 10).sum()),
        "circuity_lt_1": int((df["circuity"] < 1.0).sum()),
        "circuity_gt_2": int((df["circuity"] > 2.0).sum()),
    }
    metrics["numerical_summary"] = num_summary
    metrics["suspicious_values"] = suspicious
    print("Suspicious value counts:")
    print(json.dumps(suspicious, indent=2))

    # Validation numerical comparison (covariate shift check)
    val_num_shift = {}
    for col in ["distance", "weight", "market_index", "quote_signal"]:
        val_num_shift[col] = {
            "train_mean": round(float(df[col].mean()), 4),
            "train_std": round(float(df[col].std()), 4),
            "train_median": round(float(df[col].median()), 4),
            "val_mean": round(float(val_df[col].mean()), 4),
            "val_std": round(float(val_df[col].std()), 4),
            "val_median": round(float(val_df[col].median()), 4),
        }
    metrics["train_vs_val_numeric_shift"] = val_num_shift

    # Plot 2: Target distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.histplot(df["posted_rate"], bins=60, kde=True, ax=axes[0], color="#064A56")
    axes[0].set_title(f"posted_rate (skew={df['posted_rate'].skew():.2f})")
    axes[0].set_xlabel("posted_rate ($)")

    sns.histplot(np.log1p(df["posted_rate"]), bins=60, kde=True, ax=axes[1], color="#0E7490")
    axes[1].set_title(f"log1p(posted_rate) (skew={np.log1p(df['posted_rate']).skew():.2f})")
    axes[1].set_xlabel("log1p(posted_rate)")

    rpm_clipped = df["rate_per_mile"].clip(upper=df["rate_per_mile"].quantile(0.995))
    sns.histplot(rpm_clipped, bins=60, kde=True, ax=axes[2], color="#D97706")
    axes[2].set_title(f"rate_per_mile (99.5% clip, median=${df['rate_per_mile'].median():.2f}/mi)")
    axes[2].set_xlabel("posted_rate / distance ($/mile)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_target_distribution.png", dpi=160)
    plt.close()

    # Plot 3: Numeric feature distributions
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, col, title in [
        (axes[0, 0], "distance", "Distance (miles)"),
        (axes[0, 1], "weight", "Weight (lb)"),
        (axes[0, 2], "market_index", "Market Index"),
        (axes[1, 0], "quote_signal", "Quote Signal ($/mile proxy)"),
        (axes[1, 1], "circuity", "Circuity (distance / haversine)"),
    ]:
        s = df[col].dropna()
        sns.histplot(s.clip(s.quantile(0.002), s.quantile(0.998)), bins=50, kde=True, ax=ax, color="#064A56")
        ax.set_title(title)
    # 6th panel: train vs val market_index over time or histogram
    sns.kdeplot(df["market_index"].dropna(), ax=axes[1, 2], label="Train (Jan-Oct)", color="#064A56", fill=True, alpha=0.25)
    sns.kdeplot(val_df["market_index"].dropna(), ax=axes[1, 2], label="Val (Nov-Dec)", color="#D97706", fill=True, alpha=0.25)
    axes[1, 2].set_title("Market Index: Train vs Validation")
    axes[1, 2].legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_numeric_distributions.png", dpi=160)
    plt.close()

    # 5. Categorical feature distributions & rare categories
    print("\n=== 5. CATEGORICAL DISTRIBUTIONS & UNSEEN CATEGORIES ===")
    df["lane"] = df["pickup"] + " -> " + df["delivery"]
    val_df["lane"] = val_df["pickup"] + " -> " + val_df["delivery"]

    cat_summary = {}
    for col in ["equipment", "pickup", "delivery", "lane"]:
        vc = df[col].value_counts(dropna=False)
        val_set = set(val_df[col].dropna().unique())
        train_set = set(df[col].dropna().unique())
        unseen_in_val = sorted(val_set - train_set)
        cat_summary[col] = {
            "n_unique_train": int(df[col].nunique(dropna=False)),
            "n_unique_val": int(val_df[col].nunique(dropna=False)),
            "unseen_in_val_count": len(unseen_in_val),
            "unseen_in_val_examples": unseen_in_val[:10],
            "min_freq": int(vc.min()),
            "median_freq": float(vc.median()),
            "max_freq": int(vc.max()),
            "n_rare_lt_10": int((vc < 10).sum()),
            "n_rare_lt_5": int((vc < 5).sum()),
            "top_5": {str(k): int(v) for k, v in vc.head(5).items()},
            "bottom_5": {str(k): int(v) for k, v in vc.tail(5).items()},
        }
    metrics["categorical_summary"] = cat_summary
    print("Equipment counts:")
    print(df["equipment"].value_counts(dropna=False).to_string())
    print(f"Unique pickups: {df['pickup'].nunique()}, unseen in val: {cat_summary['pickup']['unseen_in_val_count']}")
    print(f"Unique deliveries: {df['delivery'].nunique()}, unseen in val: {cat_summary['delivery']['unseen_in_val_count']}")
    print(f"Unique lanes: {df['lane'].nunique()}, unseen in val: {cat_summary['lane']['unseen_in_val_count']}")

    # Equipment breakdown
    equip_stats = df.groupby("equipment").agg(
        count=("posted_rate", "count"),
        pct=("posted_rate", lambda x: round(100.0 * len(x) / len(df), 2)),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rate_per_mile", "mean"),
        median_rpm=("rate_per_mile", "median"),
        mean_distance=("distance", "mean"),
    ).round(2)
    metrics["equipment_stats"] = equip_stats.to_dict(orient="index")
    print("\nEquipment stats:")
    print(equip_stats.to_string())

    # Plot 4: Categorical distributions
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.boxplot(data=df, x="equipment", y="rate_per_mile", ax=axes[0], showfliers=False, color="#0E7490")
    axes[0].set_title("Rate per Mile by Equipment (fliers hidden)")
    axes[0].set_ylabel("$/mile")

    top_pickups = df.groupby("pickup")["rate_per_mile"].agg(["count", "median"]).sort_values("count", ascending=False).head(12)
    top_pickups["median"].sort_values().plot(kind="barh", ax=axes[1], color="#064A56")
    axes[1].set_title("Median $/mile: Top 12 Pickup Cities (by vol)")
    axes[1].set_xlabel("Median $/mile")

    top_deliveries = df.groupby("delivery")["rate_per_mile"].agg(["count", "median"]).sort_values("count", ascending=False).head(12)
    top_deliveries["median"].sort_values().plot(kind="barh", ax=axes[2], color="#D97706")
    axes[2].set_title("Median $/mile: Top 12 Delivery Cities (by vol)")
    axes[2].set_xlabel("Median $/mile")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_categorical_distributions.png", dpi=160)
    plt.close()

    # 6 & 7. Relationships between features and freight rates
    print("\n=== 7. FEATURE CORRELATIONS WITH TARGET ===")
    corr_cols = ["distance", "weight", "market_index", "quote_signal", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "haversine_miles", "circuity", "posted_rate", "rate_per_mile"]
    pearson_corr = df[corr_cols].corr(method="pearson")["posted_rate"].sort_values(ascending=False).round(4)
    spearman_corr = df[corr_cols].corr(method="spearman")["posted_rate"].sort_values(ascending=False).round(4)
    rpm_pearson = df[corr_cols].corr(method="pearson")["rate_per_mile"].sort_values(ascending=False).round(4)

    metrics["correlations"] = {
        "pearson_with_posted_rate": pearson_corr.to_dict(),
        "spearman_with_posted_rate": spearman_corr.to_dict(),
        "pearson_with_rate_per_mile": rpm_pearson.to_dict(),
    }
    print("Pearson corr with posted_rate:")
    print(pearson_corr.to_string())
    print("\nPearson corr with rate_per_mile:")
    print(rpm_pearson.to_string())

    # Plot 5: Feature relationships & correlation heatmap
    sample_df = df.sample(n=min(5000, len(df)), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    sns.scatterplot(data=sample_df, x="distance", y="posted_rate", hue="equipment", alpha=0.35, s=14, ax=axes[0, 0])
    axes[0, 0].set_title("posted_rate vs distance by equipment")

    sns.scatterplot(data=sample_df.dropna(subset=["quote_implied_rate"]), x="quote_implied_rate", y="posted_rate", alpha=0.3, s=14, ax=axes[0, 1], color="#064A56")
    lim = max(sample_df["posted_rate"].quantile(0.99), sample_df["quote_implied_rate"].quantile(0.99))
    axes[0, 1].plot([0, lim], [0, lim], "r--", lw=1.2, label="y = x")
    axes[0, 1].set_title(f"posted_rate vs quote_signal*distance (r={corr_quote_implied:.4f})")
    axes[0, 1].legend()

    sns.scatterplot(data=sample_df.dropna(subset=["quote_signal"]), x="quote_signal", y="rate_per_mile", alpha=0.3, s=14, ax=axes[1, 0], color="#D97706")
    axes[1, 0].set_title(f"rate_per_mile vs quote_signal (r={corr_quote_rpm:.4f})")

    corr_mat = df[["distance", "weight", "market_index", "quote_signal", "circuity", "rate_per_mile", "posted_rate"]].corr()
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1, 1])
    axes[1, 1].set_title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_feature_relationships.png", dpi=160)
    plt.close()

    # 8. Geographic & route-related patterns
    print("\n=== 8. GEOGRAPHIC & ROUTE PATTERNS ===")
    city_pickup_stats = df.groupby("pickup").agg(
        n=("posted_rate", "count"),
        lat=("pickup_lat", "first"),
        lon=("pickup_lon", "first"),
        median_rpm=("rate_per_mile", "median"),
    )
    city_delivery_stats = df.groupby("delivery").agg(
        n=("posted_rate", "count"),
        lat=("delivery_lat", "first"),
        lon=("delivery_lon", "first"),
        median_rpm=("rate_per_mile", "median"),
    )
    # Directional asymmetry: compare A->B vs B->A for lanes with >= 10 loads each way
    lane_rpm = df.groupby(["pickup", "delivery"])["rate_per_mile"].agg(["count", "median"]).reset_index()
    rev_rpm = lane_rpm.rename(columns={"pickup": "delivery", "delivery": "pickup", "count": "rev_count", "median": "rev_median"})
    asym = lane_rpm.merge(rev_rpm, on=["pickup", "delivery"])
    asym = asym[(asym["count"] >= 10) & (asym["rev_count"] >= 10) & (asym["pickup"] < asym["delivery"])].copy()
    asym["abs_diff_rpm"] = (asym["median"] - asym["rev_median"]).abs()
    asym = asym.sort_values("abs_diff_rpm", ascending=False)

    metrics["geographic_summary"] = {
        "highest_rpm_pickup_cities": city_pickup_stats.sort_values("median_rpm", ascending=False).head(5)["median_rpm"].round(3).to_dict(),
        "lowest_rpm_pickup_cities": city_pickup_stats.sort_values("median_rpm", ascending=True).head(5)["median_rpm"].round(3).to_dict(),
        "n_bidirectional_lanes_ge10": int(len(asym)),
        "mean_directional_rpm_gap": round(float(asym["abs_diff_rpm"].mean()), 3) if len(asym) else 0.0,
        "top_asymmetric_lanes": asym.head(5)[["pickup", "delivery", "median", "rev_median", "abs_diff_rpm"]].round(3).to_dict(orient="records"),
    }
    print(json.dumps(metrics["geographic_summary"], indent=2))

    # Plot 7: Geographic map
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sc1 = axes[0].scatter(city_pickup_stats["lon"], city_pickup_stats["lat"], c=city_pickup_stats["median_rpm"], s=city_pickup_stats["n"] * 0.15, cmap="viridis", alpha=0.85, edgecolors="k", linewidth=0.5)
    plt.colorbar(sc1, ax=axes[0], label="Median Pickup $/mile")
    axes[0].set_title("Pickup Cities (size=volume, color=median $/mile)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")

    sc2 = axes[1].scatter(city_delivery_stats["lon"], city_delivery_stats["lat"], c=city_delivery_stats["median_rpm"], s=city_delivery_stats["n"] * 0.15, cmap="plasma", alpha=0.85, edgecolors="k", linewidth=0.5)
    plt.colorbar(sc2, ax=axes[1], label="Median Delivery $/mile")
    axes[1].set_title("Delivery Cities (size=volume, color=median $/mile)")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "07_geographic_patterns.png", dpi=160)
    plt.close()

    # 9. Temporal trends & market variations
    print("\n=== 9. TEMPORAL TRENDS & MARKET VARIATIONS ===")
    daily = df.groupby("date_dt").agg(
        volume=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rate_per_mile", "mean"),
        median_rpm=("rate_per_mile", "median"),
        mean_market=("market_index", "mean"),
        mean_quote=("quote_signal", "mean"),
    )
    monthly = df.groupby("month").agg(
        volume=("posted_rate", "count"),
        mean_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        mean_rpm=("rate_per_mile", "mean"),
        mean_market=("market_index", "mean"),
        mean_quote=("quote_signal", "mean"),
    ).round(3)

    df["dow"] = df["date_dt"].dt.day_name()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_stats = df.groupby("dow").agg(
        volume=("posted_rate", "count"),
        mean_rpm=("rate_per_mile", "mean"),
        median_rpm=("rate_per_mile", "median"),
        mean_market=("market_index", "mean"),
    ).reindex(dow_order).round(3)

    # Check Lexington -> Fort Wayne specifically (for December chart context)
    lex_fw_train = df[(df["pickup"] == "Lexington") & (df["delivery"] == "Fort Wayne")]
    lex_fw_val = val_df[(val_df["pickup"] == "Lexington") & (val_df["delivery"] == "Fort Wayne")]
    metrics["lexington_fort_wayne"] = {
        "train_count": int(len(lex_fw_train)),
        "train_dry_van_count": int((lex_fw_train["equipment"] == "Dry Van").sum()),
        "train_mean_rate": round(float(lex_fw_train["posted_rate"].mean()), 2) if len(lex_fw_train) else None,
        "train_mean_rpm": round(float(lex_fw_train["rate_per_mile"].mean()), 3) if len(lex_fw_train) else None,
        "val_count": int(len(lex_fw_val)),
    }
    metrics["monthly_stats"] = monthly.to_dict(orient="index")
    metrics["dow_stats"] = dow_stats.to_dict(orient="index")

    print("Monthly stats:")
    print(monthly.to_string())
    print("\nDay-of-week stats:")
    print(dow_stats.to_string())
    print("\nLexington -> Fort Wayne lane stats:")
    print(json.dumps(metrics["lexington_fort_wayne"], indent=2))

    # Validation monthly volume & market_index
    val_daily = val_df.groupby("date_dt").agg(
        volume=("load_id", "count"),
        mean_market=("market_index", "mean"),
        mean_quote=("quote_signal", "mean"),
    )

    # Plot 6: Temporal trends
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=False)
    axes[0].plot(daily.index, daily["mean_rpm"], label="Train Daily Mean $/mile", color="#064A56", alpha=0.8)
    axes[0].plot(daily.index, daily["mean_rpm"].rolling(7).mean(), label="7-day MA $/mile", color="#D97706", lw=2)
    axes[0].set_title("Daily Mean Rate per Mile ($/mile) - Train (Jan-Oct 2025)")
    axes[0].set_ylabel("$/mile")
    axes[0].legend()

    axes[1].plot(daily.index, daily["mean_market"], label="Train market_index", color="#064A56")
    axes[1].plot(val_daily.index, val_daily["mean_market"], label="Validation market_index (Nov-Dec)", color="#D97706")
    axes[1].set_title("Daily Mean Market Index: Train (Jan-Oct) -> Validation (Nov-Dec)")
    axes[1].set_ylabel("market_index")
    axes[1].legend()

    dow_stats["mean_rpm"].plot(kind="bar", ax=axes[2], color="#0E7490")
    axes[2].set_title("Mean Rate per Mile by Day of Week")
    axes[2].set_ylabel("$/mile")
    axes[2].tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_temporal_trends.png", dpi=160)
    plt.close()

    # Save metrics JSON
    # 10. Deep-dive on anomalies: negative weights, extreme RPM/rates, quote_signal & market_index structure
    print("\n=== 10. DEEP DIVE ON ANOMALIES & SIGNAL STRUCTURE ===")
    neg_w = df[df["weight"] <= 0]
    neg_w_val = val_df[val_df["weight"] <= 0]
    neg_w_summary = {
        "train_count": int(len(neg_w)),
        "train_min": float(neg_w["weight"].min()) if len(neg_w) else None,
        "train_max": float(neg_w["weight"].max()) if len(neg_w) else None,
        "train_abs_mean": round(float(neg_w["weight"].abs().mean()), 2) if len(neg_w) else None,
        "train_mean_rate": round(float(neg_w["posted_rate"].mean()), 2) if len(neg_w) else None,
        "train_mean_rpm": round(float(neg_w["rate_per_mile"].mean()), 3) if len(neg_w) else None,
        "val_count": int(len(neg_w_val)),
        "val_min": float(neg_w_val["weight"].min()) if len(neg_w_val) else None,
        "val_max": float(neg_w_val["weight"].max()) if len(neg_w_val) else None,
    }

    low_rpm = df[df["rate_per_mile"] < 0.5]
    high_rpm = df[df["rate_per_mile"] > 10.0]
    high_rate = df[df["posted_rate"] > 10000.0]
    high_circ = df[df["circuity"] > 2.0]

    # Check quote_signal relationship within equipment & month, and check quote_signal vs market_index
    quote_by_equip = df.groupby("equipment")[["quote_signal", "rate_per_mile"]].agg(["mean", "std"]).round(3).to_dict()
    corr_quote_rpm_by_equip = {
        eq: round(float(g["quote_signal"].corr(g["rate_per_mile"])), 4)
        for eq, g in df.groupby("equipment")
    }
    # Within-day std of market_index (is market_index purely date-level or load-level?)
    daily_mi_std = float(df.groupby("date")["market_index"].std().mean())
    daily_qs_std = float(df.groupby("date")["quote_signal"].std().mean())

    anomalies = {
        "negative_weight": neg_w_summary,
        "low_rpm_lt_0_5": {
            "count": int(len(low_rpm)),
            "mean_distance": round(float(low_rpm["distance"].mean()), 1),
            "mean_posted_rate": round(float(low_rpm["posted_rate"].mean()), 2),
            "mean_quote_signal": round(float(low_rpm["quote_signal"].mean()), 3),
            "equipment_counts": low_rpm["equipment"].value_counts().to_dict(),
        },
        "high_rpm_gt_10": {
            "count": int(len(high_rpm)),
            "mean_distance": round(float(high_rpm["distance"].mean()), 1),
            "mean_posted_rate": round(float(high_rpm["posted_rate"].mean()), 2),
            "mean_quote_signal": round(float(high_rpm["quote_signal"].mean()), 3),
            "equipment_counts": high_rpm["equipment"].value_counts().to_dict(),
        },
        "high_posted_rate_gt_10000": {
            "count": int(len(high_rate)),
            "mean_distance": round(float(high_rate["distance"].mean()), 1),
            "mean_rpm": round(float(high_rate["rate_per_mile"].mean()), 2),
            "min_rpm": round(float(high_rate["rate_per_mile"].min()), 2),
        },
        "high_circuity_gt_2": {
            "count": int(len(high_circ)),
            "sample_lanes": high_circ[["pickup", "delivery", "distance", "haversine_miles", "circuity"]].drop_duplicates().head(5).round(2).to_dict(orient="records"),
        },
        "corr_quote_vs_rpm_by_equipment": corr_quote_rpm_by_equip,
        "within_day_mean_std_market_index": round(daily_mi_std, 4),
        "within_day_mean_std_quote_signal": round(daily_qs_std, 4),
    }
    metrics["anomalies_deep_dive"] = anomalies
    print(json.dumps(anomalies, indent=2))

    metrics_path = OUT_DIR / "eda_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nSaved metrics to {metrics_path}")
    print(f"Saved charts to {OUT_DIR}")


if __name__ == "__main__":
    main()
