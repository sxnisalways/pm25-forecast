from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

# Ensure imports work when running `python ml/train.py` directly from repo root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import load_config, resolve_project_path
from ml.data_fetcher import fetch_training_data
from ml.features import TARGET_COL, build_features, get_feature_columns


def _make_quantile_params(alpha: float, random_state: int = 42) -> dict[str, Any]:
    return {
        "objective": "reg:quantileerror",
        "quantile_alpha": alpha,
        "learning_rate": 0.04,
        "max_depth": 4,
        "min_child_weight": 12,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 3.0,
        "seed": random_state,
        "tree_method": "hist",
        "nthread": -1,
    }


def _train_quantile_booster(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    alpha: float,
    num_boost_round: int = 300,
    random_state: int = 42,
) -> xgb.Booster:
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(X_train.columns))
    params = _make_quantile_params(alpha=alpha, random_state=random_state)
    return xgb.train(params=params, dtrain=dtrain, num_boost_round=num_boost_round)


def _enforce_quantile_order(
    p10: np.ndarray, p50: np.ndarray, p90: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p10_c = np.maximum(0.0, p10)
    p50_c = np.maximum(0.0, p50)
    p90_c = np.maximum(0.0, p90)
    # Sort across quantiles to guarantee p10 <= p50 <= p90
    stacked = np.sort(np.vstack([p10_c, p50_c, p90_c]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def train() -> dict[str, Any]:
    cfg = load_config()
    loc = cfg["location"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    lag_hours: list[int] = list(model_cfg["lag_hours"])
    rolling_windows: list[int] = list(model_cfg["rolling_windows"])
    n_splits: int = int(model_cfg["n_splits"])
    quantiles: dict[str, float] = {k: float(v) for k, v in model_cfg["quantiles"].items()}

    raw_df = fetch_training_data(
        latitude=float(loc["latitude"]),
        longitude=float(loc["longitude"]),
        timezone=str(loc["timezone"]),
        days=int(data_cfg["train_days"]),
    )

    feat_df = build_features(
        raw_df,
        lag_hours=lag_hours,
        rolling_windows=rolling_windows,
        drop_na=True,
    )
    feature_cols = get_feature_columns(lag_hours, rolling_windows)

    X = feat_df[feature_cols]
    y = feat_df[TARGET_COL].to_numpy(dtype=float)

    print(
        f"[info] Training dataset ready: {len(feat_df)} rows, {len(feature_cols)} features "
        f"({feat_df.index.min()} .. {feat_df.index.max()})"
    )

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics: list[dict[str, Any]] = []
    oof_y_true: list[np.ndarray] = []
    oof_p10: list[np.ndarray] = []
    oof_p50: list[np.ndarray] = []
    oof_p90: list[np.ndarray] = []

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, y_train = X.iloc[train_idx], y[train_idx]
        X_val, y_val = X.iloc[val_idx], y[val_idx]

        fold_preds: dict[str, np.ndarray] = {}
        dval = xgb.DMatrix(X_val, feature_names=feature_cols)
        for q_name, alpha in quantiles.items():
            booster = _train_quantile_booster(
                X_train, y_train, alpha=alpha, random_state=42 + fold_idx
            )
            fold_preds[q_name] = booster.predict(dval)

        p10_v, p50_v, p90_v = _enforce_quantile_order(
            fold_preds["p10"], fold_preds["p50"], fold_preds["p90"]
        )

        mae = float(mean_absolute_error(y_val, p50_v))
        rmse = float(np.sqrt(mean_squared_error(y_val, p50_v)))
        coverage = float(np.mean((y_val >= p10_v) & (y_val <= p90_v)))
        mean_width = float(np.mean(p90_v - p10_v))

        val_start = feat_df.index[val_idx[0]].strftime("%Y-%m-%d %H:%M")
        val_end = feat_df.index[val_idx[-1]].strftime("%Y-%m-%d %H:%M")
        fold_metrics.append(
            {
                "fold": fold_idx,
                "train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "val_start": val_start,
                "val_end": val_end,
                "mae": round(mae, 3),
                "rmse": round(rmse, 3),
                "interval_coverage": round(coverage, 4),
                "mean_interval_width": round(mean_width, 3),
            }
        )
        print(
            f"[fold {fold_idx}/{n_splits}] {val_start}..{val_end} | "
            f"MAE={mae:.2f}, RMSE={rmse:.2f}, Coverage(p10-p90)={coverage * 100:.1f}%"
        )

        oof_y_true.append(y_val)
        oof_p10.append(p10_v)
        oof_p50.append(p50_v)
        oof_p90.append(p90_v)

    all_y = np.concatenate(oof_y_true)
    all_p10 = np.concatenate(oof_p10)
    all_p50 = np.concatenate(oof_p50)
    all_p90 = np.concatenate(oof_p90)

    overall_mae = float(mean_absolute_error(all_y, all_p50))
    overall_rmse = float(np.sqrt(mean_squared_error(all_y, all_p50)))
    overall_coverage = float(np.mean((all_y >= all_p10) & (all_y <= all_p90)))
    overall_width = float(np.mean(all_p90 - all_p10))

    print(
        f"[info] TimeSeriesSplit ({n_splits} folds) Overall: "
        f"MAE={overall_mae:.2f} µg/m³, RMSE={overall_rmse:.2f} µg/m³, "
        f"Coverage(p10-p90)={overall_coverage * 100:.1f}%"
    )

    models_dir = resolve_project_path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    print("[info] Fitting final quantile models on full dataset...")
    for q_name, alpha in quantiles.items():
        final_booster = _train_quantile_booster(
            X, y, alpha=alpha, random_state=42
        )
        out_path = models_dir / f"xgb_{q_name}.json"
        final_booster.save_model(str(out_path))
        print(f"[info] Saved {out_path}")

    trained_at = pd.Timestamp.now(tz=str(loc["timezone"])).isoformat()
    metrics: dict[str, Any] = {
        "trained_at": trained_at,
        "location": loc,
        "cv_strategy": f"TimeSeriesSplit(n_splits={n_splits})",
        "train_rows": int(len(feat_df)),
        "data_start": feat_df.index.min().strftime("%Y-%m-%d %H:%M"),
        "data_end": feat_df.index.max().strftime("%Y-%m-%d %H:%M"),
        "features": feature_cols,
        "mae": round(overall_mae, 3),
        "rmse": round(overall_rmse, 3),
        "interval_coverage": round(overall_coverage, 4),
        "interval_coverage_pct": round(overall_coverage * 100.0, 1),
        "mean_interval_width": round(overall_width, 3),
        "fold_mean_mae": round(float(np.mean([f["mae"] for f in fold_metrics])), 3),
        "fold_mean_rmse": round(float(np.mean([f["rmse"] for f in fold_metrics])), 3),
        "fold_mean_coverage": round(
            float(np.mean([f["interval_coverage"] for f in fold_metrics])), 4
        ),
        "folds": fold_metrics,
        "target_stats": {
            "mean": round(float(np.mean(y)), 2),
            "std": round(float(np.std(y)), 2),
            "min": round(float(np.min(y)), 2),
            "max": round(float(np.max(y)), 2),
        },
        "source": "Open-Meteo Air Quality (CAMS) + Weather API",
    }

    metrics_path = models_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[info] Saved {metrics_path}")
    return metrics


if __name__ == "__main__":
    train()
