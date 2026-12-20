from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import load_config, resolve_project_path
from ml.data_fetcher import fetch_training_data
from ml.features import (
    build_horizon_dataset,
    get_horizon_feature_columns,
    prepare_base_dataframe,
)

MODEL_VERSION = "v4"
MODEL_LABEL = "v4: Multi-Horizon Ensemble (XGB + LGBM) + CQR"
HIGH_PM_THRESHOLD = 37.5
HIGH_PM_WEIGHT = 3.0
CALIBRATION_FRACTION = 0.15
CQR_ALPHA = 0.2  # Target 80% prediction interval coverage (p10 - p90)
OPTUNA_TRIALS = 15
TUNE_HORIZONS = [1, 24]

DEFAULT_BEST_PARAMS: dict[str, dict[str, Any]] = {
    "xgb": {
        "learning_rate": 0.04,
        "max_depth": 5,
        "min_child_weight": 12,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 3.0,
        "num_boost_round": 320,
    },
    "lgbm": {
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "num_boost_round": 320,
    },
}


def _compute_high_pm_mae(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = HIGH_PM_THRESHOLD
) -> float | None:
    mask = y_true > threshold
    if not np.any(mask):
        return None
    return float(mean_absolute_error(y_true[mask], y_pred[mask]))


def _reconstruct_and_order(
    anchor_curr: np.ndarray,
    delta_p10: np.ndarray,
    delta_p50: np.ndarray,
    delta_p90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p10 = np.maximum(0.0, anchor_curr + delta_p10)
    p50 = np.maximum(0.0, anchor_curr + delta_p50)
    p90 = np.maximum(0.0, anchor_curr + delta_p90)
    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def _apply_cqr(
    p10: np.ndarray, p50: np.ndarray, p90: np.ndarray, q_hat: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p10_adj = np.maximum(0.0, np.minimum(p50, p10 - q_hat))
    p90_adj = np.maximum(p50, p90 + q_hat)
    return p10_adj, p50, p90_adj


def _train_xgb_quantile(
    X_train: pd.DataFrame,
    y_delta_train: np.ndarray,
    w_train: np.ndarray,
    alpha: float,
    params: dict[str, Any],
    seed: int = 42,
) -> xgb.Booster:
    dtrain = xgb.DMatrix(
        X_train,
        label=y_delta_train,
        weight=w_train,
        feature_names=list(X_train.columns),
    )
    xgb_params = {
        "objective": "reg:quantileerror",
        "quantile_alpha": alpha,
        "learning_rate": float(params["learning_rate"]),
        "max_depth": int(params["max_depth"]),
        "min_child_weight": float(params["min_child_weight"]),
        "subsample": float(params["subsample"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "reg_alpha": float(params["reg_alpha"]),
        "reg_lambda": float(params["reg_lambda"]),
        "seed": seed,
        "tree_method": "hist",
        "nthread": -1,
    }
    return xgb.train(
        params=xgb_params,
        dtrain=dtrain,
        num_boost_round=int(params["num_boost_round"]),
    )


def _train_lgbm_quantile(
    X_train: pd.DataFrame,
    y_delta_train: np.ndarray,
    w_train: np.ndarray,
    alpha: float,
    params: dict[str, Any],
    seed: int = 42,
) -> lgb.Booster:
    dtrain = lgb.Dataset(
        X_train,
        label=y_delta_train,
        weight=w_train,
        feature_name=list(X_train.columns),
    )
    lgb_params = {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "learning_rate": float(params["learning_rate"]),
        "num_leaves": int(params["num_leaves"]),
        "max_depth": int(params["max_depth"]),
        "min_child_samples": int(params["min_child_samples"]),
        "subsample": float(params["subsample"]),
        "subsample_freq": 1,
        "colsample_bytree": float(params["colsample_bytree"]),
        "reg_alpha": float(params["reg_alpha"]),
        "reg_lambda": float(params["reg_lambda"]),
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    return lgb.train(
        params=lgb_params,
        train_set=dtrain,
        num_boost_round=int(params["num_boost_round"]),
    )


def _run_optuna_tuning(
    base_df: pd.DataFrame,
    feature_cols: list[str],
    lag_hours: list[int],
    rolling_windows: list[int],
    high_pm_threshold: float,
    n_trials: int = OPTUNA_TRIALS,
) -> dict[str, dict[str, Any]]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(f"[info] Running Optuna tuning ({n_trials} trials/family) on horizons {TUNE_HORIZONS}...")

    # Pre-build train/val splits for +1h and +24h
    splits: dict[int, tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for h in TUNE_HORIZONS:
        hdf = build_horizon_dataset(base_df, horizon=h, lag_hours=lag_hours, rolling_windows=rolling_windows)
        cut = int(len(hdf) * (1.0 - CALIBRATION_FRACTION))
        X_tr = hdf[feature_cols].iloc[:cut]
        y_d_tr = hdf["y_delta"].to_numpy(dtype=float)[:cut]
        y_abs_tr = hdf["y_abs"].to_numpy(dtype=float)[:cut]
        w_tr = np.where(y_abs_tr > high_pm_threshold, HIGH_PM_WEIGHT, 1.0)
        X_va = hdf[feature_cols].iloc[cut:]
        y_abs_va = hdf["y_abs"].to_numpy(dtype=float)[cut:]
        curr_va = hdf["pm2_5_curr"].to_numpy(dtype=float)[cut:]
        splits[h] = (X_tr, y_d_tr, w_tr, X_va, y_abs_va, curr_va)

    def xgb_objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 2.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "num_boost_round": trial.suggest_int("num_boost_round", 200, 450, step=50),
        }
        maes = []
        for h in TUNE_HORIZONS:
            X_tr, y_d_tr, w_tr, X_va, y_abs_va, curr_va = splits[h]
            booster = _train_xgb_quantile(X_tr, y_d_tr, w_tr, alpha=0.5, params=params, seed=42)
            pred_abs = np.maximum(0.0, curr_va + booster.predict(xgb.DMatrix(X_va, feature_names=feature_cols)))
            maes.append(mean_absolute_error(y_abs_va, pred_abs))
        return float(np.mean(maes))

    def lgbm_objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 2.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
            "num_boost_round": trial.suggest_int("num_boost_round", 200, 450, step=50),
        }
        maes = []
        for h in TUNE_HORIZONS:
            X_tr, y_d_tr, w_tr, X_va, y_abs_va, curr_va = splits[h]
            booster = _train_lgbm_quantile(X_tr, y_d_tr, w_tr, alpha=0.5, params=params, seed=42)
            pred_abs = np.maximum(0.0, curr_va + booster.predict(X_va))
            maes.append(mean_absolute_error(y_abs_va, pred_abs))
        return float(np.mean(maes))

    xgb_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    xgb_study.optimize(xgb_objective, n_trials=n_trials)
    best_xgb = dict(xgb_study.best_params)
    print(f"[info] Optuna best XGB avg MAE (+1h/+24h): {xgb_study.best_value:.3f} µg/m³")

    lgbm_study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    lgbm_study.optimize(lgbm_objective, n_trials=n_trials)
    best_lgbm = dict(lgbm_study.best_params)
    print(f"[info] Optuna best LGBM avg MAE (+1h/+24h): {lgbm_study.best_value:.3f} µg/m³")

    return {"xgb": best_xgb, "lgbm": best_lgbm}


def _load_or_tune_params(
    models_dir: Path,
    tune: bool,
    base_df: pd.DataFrame,
    feature_cols: list[str],
    lag_hours: list[int],
    rolling_windows: list[int],
    high_pm_threshold: float,
) -> dict[str, dict[str, Any]]:
    params_path = models_dir / "best_params.json"
    if tune or not params_path.exists():
        best_params = _run_optuna_tuning(
            base_df=base_df,
            feature_cols=feature_cols,
            lag_hours=lag_hours,
            rolling_windows=rolling_windows,
            high_pm_threshold=high_pm_threshold,
            n_trials=OPTUNA_TRIALS,
        )
        models_dir.mkdir(parents=True, exist_ok=True)
        with params_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "tuned_at": pd.Timestamp.utcnow().isoformat(),
                    "tune_horizons": TUNE_HORIZONS,
                    "n_trials_per_family": OPTUNA_TRIALS,
                    **best_params,
                },
                f,
                indent=2,
            )
        print(f"[info] Saved tuned hyperparameters to {params_path}")
        return best_params

    with params_path.open("r", encoding="utf-8") as f:
        loaded = json.load(f)
    print(f"[info] Loaded cached hyperparameters from {params_path}")
    return {
        "xgb": {**DEFAULT_BEST_PARAMS["xgb"], **loaded.get("xgb", {})},
        "lgbm": {**DEFAULT_BEST_PARAMS["lgbm"], **loaded.get("lgbm", {})},
    }


def _find_best_blend_weight(
    y_true: np.ndarray,
    xgb_pred_abs: np.ndarray,
    lgbm_pred_abs: np.ndarray,
) -> tuple[float, float, float]:
    best_w_xgb = 0.5
    best_mae = float("inf")
    for w_int in range(0, 21):
        w_xgb = w_int / 20.0
        blended = w_xgb * xgb_pred_abs + (1.0 - w_xgb) * lgbm_pred_abs
        mae = float(mean_absolute_error(y_true, blended))
        if mae < best_mae:
            best_mae = mae
            best_w_xgb = w_xgb
    return round(best_w_xgb, 2), round(1.0 - best_w_xgb, 2), best_mae


def train(tune: bool = False) -> dict[str, Any]:
    cfg = load_config()
    loc = cfg["location"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    horizons: list[int] = [int(h) for h in model_cfg.get("horizons", [1, 6, 12, 24, 36, 48])]
    lag_hours: list[int] = list(model_cfg["lag_hours"])
    rolling_windows: list[int] = list(model_cfg["rolling_windows"])
    quantiles: dict[str, float] = {k: float(v) for k, v in model_cfg["quantiles"].items()}
    high_pm_threshold = float(cfg.get("thresholds", {}).get("th_standard_pm25", HIGH_PM_THRESHOLD))

    raw_df = fetch_training_data(
        latitude=float(loc["latitude"]),
        longitude=float(loc["longitude"]),
        timezone=str(loc["timezone"]),
        days=int(data_cfg["train_days"]),
    )
    base_df = prepare_base_dataframe(raw_df)
    feature_cols = get_horizon_feature_columns(lag_hours, rolling_windows)

    models_dir = resolve_project_path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    best_params = _load_or_tune_params(
        models_dir=models_dir,
        tune=tune,
        base_df=base_df,
        feature_cols=feature_cols,
        lag_hours=lag_hours,
        rolling_windows=rolling_windows,
        high_pm_threshold=high_pm_threshold,
    )

    print(
        f"[info] Training {MODEL_LABEL} across horizons {horizons} "
        f"({len(feature_cols)} features, high-PM>{high_pm_threshold} weight={HIGH_PM_WEIGHT}x)..."
    )

    horizon_metrics: dict[str, dict[str, Any]] = {}
    q_hat_map: dict[str, float] = {}
    weights_map: dict[str, dict[str, float]] = {}

    for h in horizons:
        hdf = build_horizon_dataset(
            base_df, horizon=h, lag_hours=lag_hours, rolling_windows=rolling_windows
        )
        n_total = len(hdf)
        split_idx = int(n_total * (1.0 - CALIBRATION_FRACTION))

        X_tr = hdf[feature_cols].iloc[:split_idx]
        y_d_tr = hdf["y_delta"].to_numpy(dtype=float)[:split_idx]
        y_abs_tr = hdf["y_abs"].to_numpy(dtype=float)[:split_idx]
        w_tr = np.where(y_abs_tr > high_pm_threshold, HIGH_PM_WEIGHT, 1.0)

        X_cal = hdf[feature_cols].iloc[split_idx:]
        y_cal = hdf["y_abs"].to_numpy(dtype=float)[split_idx:]
        curr_cal = hdf["pm2_5_curr"].to_numpy(dtype=float)[split_idx:]
        n_cal = len(y_cal)
        n_high_total = int(np.sum(hdf["y_abs"] > high_pm_threshold))

        dcal_xgb = xgb.DMatrix(X_cal, feature_names=feature_cols)
        xgb_deltas: dict[str, np.ndarray] = {}
        lgbm_deltas: dict[str, np.ndarray] = {}

        for q_name, alpha in quantiles.items():
            xgb_b = _train_xgb_quantile(
                X_tr, y_d_tr, w_tr, alpha=alpha, params=best_params["xgb"], seed=42 + h
            )
            xgb_deltas[q_name] = xgb_b.predict(dcal_xgb)
            xgb_b.save_model(str(models_dir / f"xgb_h{h}_{q_name}.json"))

            lgbm_b = _train_lgbm_quantile(
                X_tr, y_d_tr, w_tr, alpha=alpha, params=best_params["lgbm"], seed=42 + h
            )
            lgbm_deltas[q_name] = lgbm_b.predict(X_cal)
            lgbm_b.save_model(str(models_dir / f"lgbm_h{h}_{q_name}.txt"))

        xgb_p10, xgb_p50, xgb_p90 = _reconstruct_and_order(
            curr_cal, xgb_deltas["p10"], xgb_deltas["p50"], xgb_deltas["p90"]
        )
        lgbm_p10, lgbm_p50, lgbm_p90 = _reconstruct_and_order(
            curr_cal, lgbm_deltas["p10"], lgbm_deltas["p50"], lgbm_deltas["p90"]
        )

        # Optimize ensemble blending weight on Calibration set
        w_xgb, w_lgbm, _ = _find_best_blend_weight(y_cal, xgb_p50, lgbm_p50)

        ens_p10_raw = w_xgb * xgb_p10 + w_lgbm * lgbm_p10
        ens_p50 = w_xgb * xgb_p50 + w_lgbm * lgbm_p50
        ens_p90_raw = w_xgb * xgb_p90 + w_lgbm * lgbm_p90
        stacked = np.sort(np.vstack([ens_p10_raw, ens_p50, ens_p90_raw]), axis=0)
        ens_p10_raw, ens_p50, ens_p90_raw = stacked[0], stacked[1], stacked[2]

        # Per-horizon CQR calibration (target 80% coverage)
        conformity_scores = np.maximum(ens_p10_raw - y_cal, y_cal - ens_p90_raw)
        q_level = min(1.0, (1.0 - CQR_ALPHA) * (1.0 + 1.0 / n_cal))
        q_hat = float(np.quantile(conformity_scores, q_level, method="higher"))

        ens_p10_cqr, ens_p50_cqr, ens_p90_cqr = _apply_cqr(
            ens_p10_raw, ens_p50, ens_p90_raw, q_hat
        )

        xgb_mae = float(mean_absolute_error(y_cal, xgb_p50))
        lgbm_mae = float(mean_absolute_error(y_cal, lgbm_p50))
        ens_mae = float(mean_absolute_error(y_cal, ens_p50_cqr))
        ens_rmse = float(np.sqrt(mean_squared_error(y_cal, ens_p50_cqr)))
        high_mae = _compute_high_pm_mae(y_cal, ens_p50_cqr, high_pm_threshold)
        raw_cov = float(np.mean((y_cal >= ens_p10_raw) & (y_cal <= ens_p90_raw)))
        cqr_cov = float(np.mean((y_cal >= ens_p10_cqr) & (y_cal <= ens_p90_cqr)))
        mean_width = float(np.mean(ens_p90_cqr - ens_p10_cqr))

        h_key = str(h)
        q_hat_map[h_key] = round(q_hat, 4)
        weights_map[h_key] = {"w_xgb": w_xgb, "w_lgbm": w_lgbm}

        horizon_metrics[h_key] = {
            "horizon_hours": h,
            "train_rows": int(split_idx),
            "calibration_rows": int(n_cal),
            "high_pm_rows": n_high_total,
            "mae": round(ens_mae, 3),
            "rmse": round(ens_rmse, 3),
            "high_pm_mae": round(high_mae, 3) if high_mae is not None else None,
            "xgb_mae": round(xgb_mae, 3),
            "lgbm_mae": round(lgbm_mae, 3),
            "w_xgb": w_xgb,
            "w_lgbm": w_lgbm,
            "raw_coverage_pct": round(raw_cov * 100.0, 1),
            "cqr_coverage_pct": round(cqr_cov * 100.0, 1),
            "q_hat": round(q_hat, 4),
            "mean_interval_width": round(mean_width, 3),
        }

        hm_str = f"{high_mae:.2f}" if high_mae is not None else "n/a"
        print(
            f"[h=+{h:02d}h] XGB_MAE={xgb_mae:.2f}, LGBM_MAE={lgbm_mae:.2f} -> "
            f"ENS_MAE={ens_mae:.2f} (w_xgb={w_xgb:.2f}, w_lgbm={w_lgbm:.2f}) | "
            f"RMSE={ens_rmse:.2f}, HighPM_MAE={hm_str} | "
            f"Cov: {raw_cov*100:.1f}% -> CQR {cqr_cov*100:.1f}% (q_hat={q_hat:+.3f})"
        )

    # Headline summary metrics (overall mean across anchors + +1h/+6h/+24h/+48h clearly indexed)
    h1_m = horizon_metrics.get("1", next(iter(horizon_metrics.values())))
    h24_m = horizon_metrics.get("24", h1_m)
    avg_cqr_cov = float(np.mean([m["cqr_coverage_pct"] for m in horizon_metrics.values()]))
    avg_raw_cov = float(np.mean([m["raw_coverage_pct"] for m in horizon_metrics.values()]))

    trained_at = pd.Timestamp.now(tz=str(loc["timezone"])).isoformat()
    metrics: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "model_label": MODEL_LABEL,
        "target_mode": "direct_multi_horizon_delta (pm2_5(t+h) - pm2_5(t))",
        "horizons": horizons,
        "trained_at": trained_at,
        "location": loc,
        "cv_strategy": "Chronological 85% Train / 15% Calibration (2-year dataset)",
        "train_rows": int(len(base_df)),
        "train_days": int(data_cfg["train_days"]),
        "data_start": base_df.index.min().strftime("%Y-%m-%d %H:%M"),
        "data_end": base_df.index.max().strftime("%Y-%m-%d %H:%M"),
        "features": feature_cols,
        "sample_weighting": {
            "high_pm_threshold": high_pm_threshold,
            "high_pm_weight": HIGH_PM_WEIGHT,
            "normal_weight": 1.0,
        },
        "best_params_file": "ml/models/best_params.json",
        "q_hat_by_horizon": q_hat_map,
        "ensemble_weights_by_horizon": weights_map,
        "horizon_metrics": horizon_metrics,
        # Top-level summary compatibility fields
        "mae": h24_m["mae"],
        "rmse": h24_m["rmse"],
        "high_pm_mae": h24_m["high_pm_mae"],
        "q_hat": h24_m["q_hat"],
        "raw_coverage_pct": round(avg_raw_cov, 1),
        "cqr_coverage_pct": round(avg_cqr_cov, 1),
        "interval_coverage_pct": round(avg_cqr_cov, 1),
        "cqr_target_coverage_pct": round((1.0 - CQR_ALPHA) * 100.0, 1),
        "source": "Open-Meteo Air Quality (CAMS) + Weather API (2-year chunked fetch)",
    }

    metrics_path = models_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[info] Saved {metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v4 Multi-Horizon PM2.5 Ensemble (XGBoost + LightGBM + CQR)")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run Optuna hyperparameter tuning on +1h and +24h and save best_params.json",
    )
    args = parser.parse_args()
    train(tune=args.tune)


if __name__ == "__main__":
    main()
