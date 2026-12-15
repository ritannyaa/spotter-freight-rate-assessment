"""Reusable, leak-free feature engineering and preprocessing pipeline for Spotter Freight Rate Assessment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor


RANDOM_SEED = 42


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in miles between two lat/lon arrays."""
    r_miles = 3958.7613
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def route_bearing_sin_cos(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute sin and cos of initial bearing from pickup to delivery."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dlambda = np.radians(lon2 - lon1)
    y = np.sin(dlambda) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlambda)
    angle = np.arctan2(y, x)
    return np.sin(angle), np.cos(angle)


@dataclass
class FeatureConfig:
    """Configuration controlling preprocessing and feature engineering ablations."""

    negative_weight_strategy: Literal["abs", "nan", "raw"] = "abs"
    add_route_features: bool = True
    add_spatial_features: bool = True
    add_temporal_features: bool = True
    include_doy_features: bool = True
    add_target_encoding: bool = False
    include_market_quote: bool = True
    include_city_cats: bool = False
    n_spatial_clusters: int = 8
    knn_neighbors: int = 25
    te_smoothing: float = 20.0


class FeaturePipeline:
    """Leak-free feature pipeline fit exclusively on training data."""

    def __init__(self, config: FeatureConfig | None = None, random_state: int = RANDOM_SEED) -> None:
        self.config = config or FeatureConfig()
        self.random_state = random_state

        self.equip_weight_medians_: dict[str, float] = {}
        self.global_weight_median_: float = 31000.0
        self.dow_market_medians_: dict[int, float] = {}
        self.global_market_median_: float = 1.05
        self.global_quote_median_: float = 2.05

        self.city_coords_: dict[str, tuple[float, float]] = {}
        self.kmeans_: KMeans | None = None
        self.pickup_knn_: KNeighborsRegressor | None = None
        self.delivery_knn_: KNeighborsRegressor | None = None

        self.global_rpm_mean_: float = 2.20
        self.te_maps_: dict[str, dict[str, float]] = {}
        self.feature_names_: list[str] = []
        self.cat_columns_: list[str] = []

    def _preprocess_base(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["date_dt"] = pd.to_datetime(out["date"])
        out["dow"] = out["date_dt"].dt.dayofweek

        # Coordinate lookup if missing (e.g., december-chart-inputs.csv)
        if "pickup_lat" not in out.columns:
            out["pickup_lat"] = out["pickup"].map(lambda c: self.city_coords_.get(c, (np.nan, np.nan))[0])
            out["pickup_lon"] = out["pickup"].map(lambda c: self.city_coords_.get(c, (np.nan, np.nan))[1])
        if "delivery_lat" not in out.columns:
            out["delivery_lat"] = out["delivery"].map(lambda c: self.city_coords_.get(c, (np.nan, np.nan))[0])
            out["delivery_lon"] = out["delivery"].map(lambda c: self.city_coords_.get(c, (np.nan, np.nan))[1])

        # Negative weight handling
        w = out["weight"].astype(float).copy()
        out["weight_was_negative"] = (w <= 0).astype(float)
        out["weight_isna"] = w.isna().astype(float)
        if self.config.negative_weight_strategy == "abs":
            w = w.abs()
        elif self.config.negative_weight_strategy == "nan":
            w = w.where(w > 0, np.nan)
        # Impute missing weight by equipment median
        for eq, med in self.equip_weight_medians_.items():
            mask = w.isna() & (out["equipment"] == eq)
            w = w.where(~mask, med)
        w = w.fillna(self.global_weight_median_)
        out["weight_clean"] = w

        # Market index & quote signal
        if self.config.include_market_quote:
            if "market_index" in out.columns:
                mi = out["market_index"].astype(float).copy()
            else:
                mi = pd.Series(np.nan, index=out.index, dtype=float)
            out["market_index_isna"] = mi.isna().astype(float)
            # Impute by day-of-week median from train
            dow_fill = out["dow"].map(self.dow_market_medians_).fillna(self.global_market_median_)
            out["market_index_clean"] = mi.fillna(dow_fill)

            if "quote_signal" in out.columns:
                qs = out["quote_signal"].astype(float).fillna(self.global_quote_median_)
            else:
                qs = pd.Series(self.global_quote_median_, index=out.index, dtype=float)
            out["quote_signal_clean"] = qs

        return out

    def _compute_smoothed_te(self, series: pd.Series, target: pd.Series) -> dict[str, float]:
        stats = pd.DataFrame({"key": series.astype(str), "y": target}).groupby("key")["y"].agg(["count", "mean"])
        m = self.config.te_smoothing
        smoothed = (stats["count"] * stats["mean"] + m * self.global_rpm_mean_) / (stats["count"] + m)
        return smoothed.to_dict()

    def fit(self, train_df: pd.DataFrame, y_rpm: np.ndarray | pd.Series | None = None) -> "FeaturePipeline":
        df = train_df.copy()
        df["date_dt"] = pd.to_datetime(df["date"])
        df["dow"] = df["date_dt"].dt.dayofweek

        if y_rpm is None:
            y_rpm_arr = (df["posted_rate"] / df["distance"]).to_numpy(dtype=float)
        else:
            y_rpm_arr = np.asarray(y_rpm, dtype=float)
        self.global_rpm_mean_ = float(np.mean(y_rpm_arr))

        # City coordinates dictionary
        p_coords = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
        for city, row in p_coords.iterrows():
            self.city_coords_[str(city)] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        d_coords = df.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
        for city, row in d_coords.iterrows():
            self.city_coords_[str(city)] = (float(row["delivery_lat"]), float(row["delivery_lon"]))

        # Weight medians
        w_pos = df["weight"].abs() if self.config.negative_weight_strategy == "abs" else df["weight"].where(df["weight"] > 0, np.nan)
        self.global_weight_median_ = float(w_pos.median())
        self.equip_weight_medians_ = {
            str(eq): float(grp.median())
            for eq, grp in w_pos.groupby(df["equipment"])
            if pd.notna(grp.median())
        }

        # Market & quote medians
        self.global_market_median_ = float(df["market_index"].median())
        self.dow_market_medians_ = {
            int(d): float(m)
            for d, m in df.groupby("dow")["market_index"].median().items()
            if pd.notna(m)
        }
        self.global_quote_median_ = float(df["quote_signal"].median())

        # Spatial KMeans & KNN
        if self.config.add_spatial_features:
            unique_coords = np.array(list(self.city_coords_.values()), dtype=float)
            n_clusters = min(self.config.n_spatial_clusters, len(unique_coords))
            self.kmeans_ = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
            self.kmeans_.fit(unique_coords)

            self.pickup_knn_ = KNeighborsRegressor(n_neighbors=self.config.knn_neighbors, weights="distance")
            self.pickup_knn_.fit(df[["pickup_lat", "pickup_lon"]].to_numpy(dtype=float), y_rpm_arr)

            self.delivery_knn_ = KNeighborsRegressor(n_neighbors=self.config.knn_neighbors, weights="distance")
            self.delivery_knn_.fit(df[["delivery_lat", "delivery_lon"]].to_numpy(dtype=float), y_rpm_arr)

        # Target encoding maps (full train fit for transform; OOF used in fit_transform)
        if self.config.add_target_encoding:
            y_series = pd.Series(y_rpm_arr, index=df.index)
            lane = df["pickup"].astype(str) + "->" + df["delivery"].astype(str)
            self.te_maps_ = {
                "pickup": self._compute_smoothed_te(df["pickup"], y_series),
                "delivery": self._compute_smoothed_te(df["delivery"], y_series),
                "lane": self._compute_smoothed_te(lane, y_series),
            }

        return self

    def _build_features(
        self,
        df: pd.DataFrame,
        oof_pickup_knn: np.ndarray | None = None,
        oof_delivery_knn: np.ndarray | None = None,
        oof_te: dict[str, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        base = self._preprocess_base(df)
        feats: dict[str, pd.Series | np.ndarray] = {}

        # Core numeric
        dist = base["distance"].to_numpy(dtype=float)
        feats["distance"] = dist
        feats["weight_clean"] = base["weight_clean"].to_numpy(dtype=float)
        feats["weight_was_negative"] = base["weight_was_negative"].to_numpy(dtype=float)
        feats["weight_isna"] = base["weight_isna"].to_numpy(dtype=float)

        # Equipment one-hot (clean, fixed 3 categories)
        for eq in ["Dry Van", "Flatbed", "Reefer"]:
            feats[f"eq_{eq.lower().replace(' ', '_')}"] = (base["equipment"] == eq).astype(float).to_numpy()

        if self.config.include_market_quote:
            feats["market_index_clean"] = base["market_index_clean"].to_numpy(dtype=float)
            feats["market_index_isna"] = base["market_index_isna"].to_numpy(dtype=float)
            feats["quote_signal_clean"] = base["quote_signal_clean"].to_numpy(dtype=float)

        # Route geometry
        p_lat = base["pickup_lat"].to_numpy(dtype=float)
        p_lon = base["pickup_lon"].to_numpy(dtype=float)
        d_lat = base["delivery_lat"].to_numpy(dtype=float)
        d_lon = base["delivery_lon"].to_numpy(dtype=float)

        if self.config.add_route_features:
            hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
            b_sin, b_cos = route_bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)
            feats["haversine_miles"] = hav
            feats["circuity"] = dist / np.maximum(hav, 1.0)
            feats["log_distance"] = np.log1p(dist)
            feats["inv_distance"] = 1.0 / np.maximum(dist, 1.0)
            feats["delta_lat"] = d_lat - p_lat
            feats["delta_lon"] = d_lon - p_lon
            feats["abs_delta_lat"] = np.abs(d_lat - p_lat)
            feats["abs_delta_lon"] = np.abs(d_lon - p_lon)
            feats["bearing_sin"] = b_sin
            feats["bearing_cos"] = b_cos
            feats["weight_per_mile"] = feats["weight_clean"] / np.maximum(dist, 1.0)

        # Spatial features
        if self.config.add_spatial_features:
            feats["pickup_lat"] = p_lat
            feats["pickup_lon"] = p_lon
            feats["delivery_lat"] = d_lat
            feats["delivery_lon"] = d_lon
            if self.kmeans_ is not None:
                feats["pickup_cluster"] = self.kmeans_.predict(np.column_stack([p_lat, p_lon])).astype(float)
                feats["delivery_cluster"] = self.kmeans_.predict(np.column_stack([d_lat, d_lon])).astype(float)
            if oof_pickup_knn is not None and oof_delivery_knn is not None:
                feats["pickup_knn_rpm"] = oof_pickup_knn
                feats["delivery_knn_rpm"] = oof_delivery_knn
            elif self.pickup_knn_ is not None and self.delivery_knn_ is not None:
                feats["pickup_knn_rpm"] = self.pickup_knn_.predict(np.column_stack([p_lat, p_lon]))
                feats["delivery_knn_rpm"] = self.delivery_knn_.predict(np.column_stack([d_lat, d_lon]))

        # Temporal features
        if self.config.add_temporal_features:
            dow = base["dow"].to_numpy(dtype=float)
            doy = base["date_dt"].dt.dayofyear.to_numpy(dtype=float)
            feats["dow"] = dow
            feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
            feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
            feats["is_weekend"] = (dow >= 5).astype(float)
            if self.config.include_doy_features:
                feats["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
                feats["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

        # Target encoding
        if self.config.add_target_encoding:
            if oof_te is not None:
                for k, arr in oof_te.items():
                    feats[f"te_{k}_rpm"] = arr
            else:
                lane = base["pickup"].astype(str) + "->" + base["delivery"].astype(str)
                feats["te_pickup_rpm"] = base["pickup"].astype(str).map(self.te_maps_.get("pickup", {})).fillna(self.global_rpm_mean_).to_numpy()
                feats["te_delivery_rpm"] = base["delivery"].astype(str).map(self.te_maps_.get("delivery", {})).fillna(self.global_rpm_mean_).to_numpy()
                feats["te_lane_rpm"] = lane.map(self.te_maps_.get("lane", {})).fillna(self.global_rpm_mean_).to_numpy()

        X = pd.DataFrame(feats, index=df.index)
        self.cat_columns_ = []
        if self.config.include_city_cats:
            X["pickup_cat"] = base["pickup"].astype("category")
            X["delivery_cat"] = base["delivery"].astype("category")
            self.cat_columns_ = ["pickup_cat", "delivery_cat"]

        self.feature_names_ = list(X.columns)
        return X

    def fit_transform(self, train_df: pd.DataFrame, y_rpm: np.ndarray | pd.Series | None = None) -> pd.DataFrame:
        """Fit on train_df and return leak-free OOF features for train_df."""
        self.fit(train_df, y_rpm=y_rpm)

        if y_rpm is None:
            y_rpm_arr = (train_df["posted_rate"] / train_df["distance"]).to_numpy(dtype=float)
        else:
            y_rpm_arr = np.asarray(y_rpm, dtype=float)

        oof_p_knn = None
        oof_d_knn = None
        oof_te: dict[str, np.ndarray] | None = None

        if self.config.add_spatial_features or self.config.add_target_encoding:
            kf = KFold(n_splits=5, shuffle=True, random_state=self.random_state)
            n = len(train_df)
            if self.config.add_spatial_features:
                oof_p_knn = np.zeros(n, dtype=float)
                oof_d_knn = np.zeros(n, dtype=float)
            if self.config.add_target_encoding:
                oof_te = {
                    "pickup": np.zeros(n, dtype=float),
                    "delivery": np.zeros(n, dtype=float),
                    "lane": np.zeros(n, dtype=float),
                }

            p_coords = train_df[["pickup_lat", "pickup_lon"]].to_numpy(dtype=float)
            d_coords = train_df[["delivery_lat", "delivery_lon"]].to_numpy(dtype=float)
            lane_all = (train_df["pickup"].astype(str) + "->" + train_df["delivery"].astype(str)).to_numpy()
            pickup_all = train_df["pickup"].astype(str).to_numpy()
            delivery_all = train_df["delivery"].astype(str).to_numpy()

            for tr_idx, va_idx in kf.split(train_df):
                if self.config.add_spatial_features:
                    knn_p = KNeighborsRegressor(n_neighbors=self.config.knn_neighbors, weights="distance")
                    knn_p.fit(p_coords[tr_idx], y_rpm_arr[tr_idx])
                    oof_p_knn[va_idx] = knn_p.predict(p_coords[va_idx])

                    knn_d = KNeighborsRegressor(n_neighbors=self.config.knn_neighbors, weights="distance")
                    knn_d.fit(d_coords[tr_idx], y_rpm_arr[tr_idx])
                    oof_d_knn[va_idx] = knn_d.predict(d_coords[va_idx])

                if self.config.add_target_encoding and oof_te is not None:
                    y_tr = pd.Series(y_rpm_arr[tr_idx])
                    m = self.config.te_smoothing
                    g_mean = float(y_tr.mean())

                    for name, arr_all in [("pickup", pickup_all), ("delivery", delivery_all), ("lane", lane_all)]:
                        stats = pd.DataFrame({"k": arr_all[tr_idx], "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
                        te_map = ((stats["count"] * stats["mean"] + m * g_mean) / (stats["count"] + m)).to_dict()
                        oof_te[name][va_idx] = pd.Series(arr_all[va_idx]).map(te_map).fillna(g_mean).to_numpy()

        return self._build_features(train_df, oof_pickup_knn=oof_p_knn, oof_delivery_knn=oof_d_knn, oof_te=oof_te)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform validation or test dataframe using fitted training state."""
        return self._build_features(df)
