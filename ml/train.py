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

MODEL_VERSION = "v3"
HIGH_PM_THRESHOLD = 37.5
HIGH_PM_WEIGHT = 3.0
CALIBRATION_FRACTION = 0.15
CQR_ALPHA = 0.2  # Target 80% prediction interval coverage (p10 - p90)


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
    y_delta_train: np.ndarray,
    weights_train: np.ndarray,
    alpha: float,
    num_boost_round: int = 350,
    random_state: int = 42,
) -> xgb.Booster:
    dtrain = xgb.DMatrix(
        X_train,
        label=y_delta_train,
        weight=weights_train,
        feature_names=list(X_train.columns),
    )
    params = _make_quantile_params(alpha=alpha, random_state=random_state)
    return xgb.train(params=params, dtrain=dtrain, num_boost_round=num_boost_round)


def _reconstruct_and_order(
    lag1: np.ndarray,
    delta_p10: np.ndarray,
    delta_p50: np.ndarray,
    delta_p90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert delta predictions back to absolute PM2.5 and enforce 0 <= p10 <= p50 <= p90."""
    p10_c = np.maximum(0.0, lag1 + delta_p10)
    p50_c = np.maximum(0.0, lag1 + delta_p50)
    p90_c = np.maximum(0.0, lag1 + delta_p90)
    stacked = np.sort(np.vstack([p10_c, p50_c, p90_c]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def _apply_cqr(
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
    q_hat: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adjust quantile intervals with CQR margin q_hat while enforcing 0 <= p10 <= p50 <= p90."""
    p10_adj = np.maximum(0.0, np.minimum(p50, p10 - q_hat))
    p90_adj = np.maximum(p50, p90 + q_hat)
    return p10_adj, p50, p90_adj


def _compute_high_pm_mae(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = HIGH_PM_THRESHOLD) -> float | None:
    mask = y_true > threshold
    if not np.any(mask):
        return None
    return float(mean_absolute_error(y_true[mask], y_pred[mask]))


def train() -> dict[str, Any]:
    cfg = load_config()
    loc = cfg["location"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    lag_hours: list[int] = list(model_cfg["lag_hours"])
    rolling_windows: list[int] = list(model_cfg["rolling_windows"])
    n_splits: int = int(model_cfg["n_splits"])
    quantiles: dict[str, float] = {k: float(v) for k, v in model_cfg["quantiles"].items()}
    high_pm_threshold = float(cfg.get("thresholds", {}).get("th_standard_pm25", HIGH_PM_THRESHOLD))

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
    y_abs = feat_df[TARGET_COL].to_numpy(dtype=float)
    lag1_all = feat_df["pm2_5_lag_1h"].to_numpy(dtype=float)
    # Physics-Informed Delta Target: change from previous hour
    y_delta = y_abs - lag1_all
    # Sample weighting: prioritize high-PM2.5 episodes (> 37.5 µg/m³)
    sample_weights = np.where(y_abs > high_pm_threshold, HIGH_PM_WEIGHT, 1.0)

    n_high = int(np.sum(y_abs > high_pm_threshold))
    print(
        f"[info] Training dataset ({MODEL_VERSION} Delta XGBoost): {len(feat_df)} rows, "
        f"{len(feature_cols)} features, high-PM (>{high_pm_threshold}) rows={n_high} (weight={HIGH_PM_WEIGHT}x)"
    )

    # 1) TimeSeriesSplit (5 folds) evaluation after reconstructing absolute PM2.5
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics: list[dict[str, Any]] = []
    oof_y_true: list[np.ndarray] = []
    oof_p10: list[np.ndarray] = []
    oof_p50: list[np.ndarray] = []
    oof_p90: list[np.ndarray] = []

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_train, y_d_train, w_train = X.iloc[train_idx], y_delta[train_idx], sample_weights[train_idx]
        X_val, y_val = X.iloc[val_idx], y_abs[val_idx]
        lag1_val = lag1_all[val_idx]

        fold_delta_preds: dict[str, np.ndarray] = {}
        dval = xgb.DMatrix(X_val, feature_names=feature_cols)
        for q_name, alpha in quantiles.items():
            booster = _train_quantile_booster(
                X_train, y_d_train, w_train, alpha=alpha, random_state=42 + fold_idx
            )
            fold_delta_preds[q_name] = booster.predict(dval)

        p10_v, p50_v, p90_v = _reconstruct_and_order(
            lag1_val, fold_delta_preds["p10"], fold_delta_preds["p50"], fold_delta_preds["p90"]
        )

        mae = float(mean_absolute_error(y_val, p50_v))
        rmse = float(np.sqrt(mean_squared_error(y_val, p50_v)))
        raw_cov = float(np.mean((y_val >= p10_v) & (y_val <= p90_v)))
        high_mae = _compute_high_pm_mae(y_val, p50_v, high_pm_threshold)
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
                "high_pm_mae": round(high_mae, 3) if high_mae is not None else None,
                "raw_coverage": round(raw_cov, 4),
                "mean_interval_width": round(mean_width, 3),
            }
        )
        high_mae_str = f"{high_mae:.2f}" if high_mae is not None else "n/a"
        print(
            f"[fold {fold_idx}/{n_splits}] {val_start}..{val_end} | "
            f"MAE={mae:.2f}, RMSE={rmse:.2f}, HighPM_MAE={high_mae_str}, "
            f"RawCoverage(p10-p90)={raw_cov * 100:.1f}%"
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
    overall_raw_cov = float(np.mean((all_y >= all_p10) & (all_y <= all_p90)))
    overall_high_mae = _compute_high_pm_mae(all_y, all_p50, high_pm_threshold)
    overall_raw_width = float(np.mean(all_p90 - all_p10))

    print(
        f"[info] TimeSeriesSplit ({n_splits} folds) Overall: "
        f"MAE={overall_mae:.2f} µg/m³, RMSE={overall_rmse:.2f} µg/m³, "
        f"HighPM_MAE={f'{overall_high_mae:.2f}' if overall_high_mae is not None else 'n/a'} µg/m³, "
        f"RawCoverage={overall_raw_cov * 100:.1f}%"
    )

    # 2) Chronological 85% Train / 15% Calibration split for production models + CQR
    n_total = len(feat_df)
    split_idx = int(n_total * (1.0 - CALIBRATION_FRACTION))
    X_tr, y_d_tr, w_tr = X.iloc[:split_idx], y_delta[:split_idx], sample_weights[:split_idx]
    X_cal, y_cal, lag1_cal = X.iloc[split_idx:], y_abs[split_idx:], lag1_all[split_idx:]
    n_cal = len(y_cal)

    print(
        f"[info] Training production models on 85% ({split_idx} rows) "
        f"and calibrating CQR on last 15% ({n_cal} rows: "
        f"{feat_df.index[split_idx].strftime('%Y-%m-%d %H:%M')} .. "
        f"{feat_df.index[-1].strftime('%Y-%m-%d %H:%M')})..."
    )

    models_dir = resolve_project_path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    dcal = xgb.DMatrix(X_cal, feature_names=feature_cols)
    cal_delta_preds: dict[str, np.ndarray] = {}

    for q_name, alpha in quantiles.items():
        prod_booster = _train_quantile_booster(
            X_tr, y_d_tr, w_tr, alpha=alpha, random_state=42
        )
        cal_delta_preds[q_name] = prod_booster.predict(dcal)
        out_path = models_dir / f"xgb_{q_name}.json"
        prod_booster.save_model(str(out_path))
        print(f"[info] Saved {out_path}")

    p10_cal, p50_cal, p90_cal = _reconstruct_and_order(
        lag1_cal, cal_delta_preds["p10"], cal_delta_preds["p50"], cal_delta_preds["p90"]
    )

    # CQR Conformity Score: E_i = max(p10_cal - y_cal, y_cal - p90_cal)
    conformity_scores = np.maximum(p10_cal - y_cal, y_cal - p90_cal)
    q_level = min(1.0, (1.0 - CQR_ALPHA) * (1.0 + 1.0 / n_cal))
    q_hat = float(np.quantile(conformity_scores, q_level, method="higher"))

    p10_cqr, p50_cqr, p90_cqr = _apply_cqr(p10_cal, p50_cal, p90_cal, q_hat)

    cal_mae = float(mean_absolute_error(y_cal, p50_cal))
    cal_rmse = float(np.sqrt(mean_squared_error(y_cal, p50_cal)))
    cal_high_mae = _compute_high_pm_mae(y_cal, p50_cal, high_pm_threshold)
    cal_raw_cov = float(np.mean((y_cal >= p10_cal) & (y_cal <= p90_cal)))
    cal_cqr_cov = float(np.mean((y_cal >= p10_cqr) & (y_cal <= p90_cqr)))
    cal_raw_width = float(np.mean(p90_cal - p10_cal))
    cal_cqr_width = float(np.mean(p90_cqr - p10_cqr))

    # Also compute CQR-adjusted coverage on OOF CV errors using q_hat for reference
    oof_p10_cqr, _, oof_p90_cqr = _apply_cqr(all_p10, all_p50, all_p90, q_hat)
    oof_cqr_cov = float(np.mean((all_y >= oof_p10_cqr) & (all_y <= oof_p90_cqr)))

    print(
        f"[info] CQR Calibration (target 80.0%): q_level={q_level:.5f}, q_hat={q_hat:.4f} µg/m³ | "
        f"RawCoverage={cal_raw_cov * 100:.1f}% (width={cal_raw_width:.2f}) -> "
        f"CQRCoverage={cal_cqr_cov * 100:.1f}% (width={cal_cqr_width:.2f})"
    )
    print(
        f"[info] CV Reference with q_hat: "
        f"RawCoverage={overall_raw_cov * 100:.1f}% -> CQRCoverage={oof_cqr_cov * 100:.1f}%"
    )

    trained_at = pd.Timestamp.now(tz=str(loc["timezone"])).isoformat()
    metrics: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_label": "v3: Delta XGBoost + CQR + Ventilation Index",
        "target_mode": "delta (pm2_5 - pm2_5_lag_1h)",
        "sample_weighting": {
            "high_pm_threshold": high_pm_threshold,
            "high_pm_weight": HIGH_PM_WEIGHT,
            "normal_weight": 1.0,
            "high_pm_rows": n_high,
        },
        "trained_at": trained_at,
        "location": loc,
        "cv_strategy": f"TimeSeriesSplit(n_splits={n_splits})",
        "train_rows": int(n_total),
        "prod_train_rows": int(split_idx),
        "calibration_rows": int(n_cal),
        "data_start": feat_df.index.min().strftime("%Y-%m-%d %H:%M"),
        "data_end": feat_df.index.max().strftime("%Y-%m-%d %H:%M"),
        "features": feature_cols,
        "mae": round(overall_mae, 3),
        "rmse": round(overall_rmse, 3),
        "high_pm_mae": round(overall_high_mae, 3) if overall_high_mae is not None else None,
        "raw_coverage": round(cal_raw_cov, 4),
        "raw_coverage_pct": round(cal_raw_cov * 100.0, 1),
        "cqr_coverage": round(cal_cqr_cov, 4),
        "cqr_coverage_pct": round(cal_cqr_cov * 100.0, 1),
        "cv_raw_coverage_pct": round(overall_raw_cov * 100.0, 1),
        "cv_cqr_coverage_pct": round(oof_cqr_cov * 100.0, 1),
        "interval_coverage": round(cal_cqr_cov, 4),
        "interval_coverage_pct": round(cal_cqr_cov * 100.0, 1),
        "q_hat": round(q_hat, 4),
        "cqr_alpha": CQR_ALPHA,
        "cqr_target_coverage_pct": round((1.0 - CQR_ALPHA) * 100.0, 1),
        "q_level": round(q_level, 6),
        "mean_interval_width_raw": round(overall_raw_width, 3),
        "mean_interval_width_cal_raw": round(cal_raw_width, 3),
        "mean_interval_width_cal_cqr": round(cal_cqr_width, 3),
        "calibration_metrics": {
            "start": feat_df.index[split_idx].strftime("%Y-%m-%d %H:%M"),
            "end": feat_df.index[-1].strftime("%Y-%m-%d %H:%M"),
            "mae": round(cal_mae, 3),
            "rmse": round(cal_rmse, 3),
            "high_pm_mae": round(cal_high_mae, 3) if cal_high_mae is not None else None,
            "raw_coverage_pct": round(cal_raw_cov * 100.0, 1),
            "cqr_coverage_pct": round(cal_cqr_cov * 100.0, 1),
        },
        "folds": fold_metrics,
        "target_stats": {
            "mean": round(float(np.mean(y_abs)), 2),
            "std": round(float(np.std(y_abs)), 2),
            "min": round(float(np.min(y_abs)), 2),
            "max": round(float(np.max(y_abs)), 2),
        },
        "source": "Open-Meteo Air Quality (CAMS) + Weather API (incl. precipitation & surface_pressure)",
    }

    metrics_path = models_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[info] Saved {metrics_path}")
    return metrics


if __name__ == "__main__":
    train()
