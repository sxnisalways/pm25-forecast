from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.interpolate import PchipInterpolator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import load_config, resolve_project_path
from ml.data_fetcher import fetch_forecast_data
from ml.features import (
    FEATURE_LABELS_TH,
    FEATURE_SHORT_NAME_TH,
    TARGET_COL,
    WEATHER_COLS,
    build_horizon_feature_row,
    get_horizon_feature_columns,
    prepare_base_dataframe,
)

MODEL_VERSION = "v4"
MODEL_LABEL = "v4: Multi-Horizon Ensemble (XGB + LGBM) + CQR"


def classify_pm25_th(value: float) -> dict[str, str]:
    """Classify PM2.5 (µg/m³) according to Thailand PCD standard."""
    if value <= 15.0:
        return {
            "level": "ดีมาก",
            "color_name": "ฟ้า",
            "color": "#0EA5E9",
            "badge_bg": "#E0F2FE",
            "badge_text": "#0369A1",
            "advice": "อากาศสะอาดมาก เหมาะกับกิจกรรมกลางแจ้งและออกกำลังกายทุกประเภท",
        }
    if value <= 25.0:
        return {
            "level": "ดี",
            "color_name": "เขียว",
            "color": "#22C55E",
            "badge_bg": "#DCFCE7",
            "badge_text": "#15803D",
            "advice": "คุณภาพอากาศดี สามารถทำกิจกรรมกลางแจ้งได้ตามปกติ",
        }
    if value <= 37.5:
        return {
            "level": "ปานกลาง",
            "color_name": "เหลือง",
            "color": "#EAB308",
            "badge_bg": "#FEF9C3",
            "badge_text": "#A16207",
            "advice": "ประชาชนทั่วไปทำกิจกรรมกลางแจ้งได้ กลุ่มเสี่ยงควรสังเกตอาการ",
        }
    if value <= 75.0:
        return {
            "level": "เริ่มมีผลกระทบต่อสุขภาพ",
            "color_name": "ส้ม",
            "color": "#F97316",
            "badge_bg": "#FFEDD5",
            "badge_text": "#C2410C",
            "advice": "ควรลดระยะเวลาการออกกำลังกายกลางแจ้ง และสวมหน้ากากป้องกันฝุ่น",
        }
    return {
        "level": "มีผลกระทบต่อสุขภาพ",
        "color_name": "แดง",
        "color": "#EF4444",
        "badge_bg": "#FEE2E2",
        "badge_text": "#B91C1C",
        "advice": "หลีกเลี่ยงกิจกรรมกลางแจ้ง ปิดหน้าต่าง และสวมหน้ากาก N95 เมื่อออกนอกอาคาร",
    }


def _explain_feature_th(feature: str, shap_val: float, mean_feature_val: float) -> str:
    labels = FEATURE_LABELS_TH.get(feature)
    if not labels:
        return f"ปัจจัย {feature} ส่งผลต่อการเปลี่ยนแปลงค่าฝุ่น"

    if feature == "ventilation_index":
        if shap_val > 0 or mean_feature_val < 5000:
            return labels["low"]
        return labels["high"]
    if feature == "precipitation":
        if mean_feature_val > 0.1 or shap_val < 0:
            return labels["high"]
        return labels["low"]
    if feature == "surface_pressure":
        if shap_val > 0 or mean_feature_val >= 1013:
            return labels["high"]
        return labels["low"]
    if feature in ("pm25_diff_1h", "pm25_diff_3h"):
        return labels["high"] if shap_val > 0 else labels["low"]
    if feature == "boundary_layer_height":
        if shap_val > 0 or mean_feature_val < 700:
            return labels["low"]
        return labels["high"]
    if feature == "wind_speed_10m":
        if shap_val > 0 or mean_feature_val < 8:
            return labels["low"]
        return labels["high"]
    if feature in (
        "pm2_5_curr",
        "pm2_5_lag_1h",
        "pm2_5_lag_3h",
        "pm2_5_lag_6h",
        "pm2_5_lag_12h",
        "pm2_5_lag_24h",
        "pm2_5_roll_mean_6h",
        "pm2_5_roll_mean_24h",
    ):
        if mean_feature_val < 15.0:
            return labels["low"] if shap_val > 0 else "ค่าฝุ่นฐานต่ำ ทำให้แนวโน้มยังอยู่ในเกณฑ์ดีมาก"
        return labels["high"] if shap_val > 0 else labels["low"]
    if feature == "relative_humidity_2m":
        return labels["high"] if shap_val > 0 else labels["low"]
    if feature == "temperature_2m":
        return labels["low"] if shap_val > 0 else labels["high"]
    if feature == "wind_v":
        return labels["low"] if mean_feature_val < 0 else labels["high"]
    if feature == "wind_u":
        return labels["low"] if mean_feature_val < 0 else labels["high"]
    return labels["high"] if shap_val > 0 else labels["low"]


def _format_feature_value(feature: str, val: float) -> str:
    if feature == "ventilation_index":
        return f"{val:,.0f}"
    if feature == "precipitation":
        return f"{val:.1f} มม."
    if feature == "surface_pressure":
        return f"{val:.1f} hPa"
    if feature in ("pm25_diff_1h", "pm25_diff_3h"):
        sign = "+" if val > 0 else ""
        return f"{sign}{val:.1f} µg/m³"
    if feature == "boundary_layer_height":
        return f"{val:.0f} ม."
    if feature in ("wind_speed_10m", "wind_u", "wind_v"):
        return f"{val:.1f} กม./ชม."
    if feature == "temperature_2m":
        return f"{val:.1f} °C"
    if feature == "relative_humidity_2m":
        return f"{val:.0f}%"
    if feature.startswith("pm2_5_"):
        return f"{val:.1f} µg/m³"
    return f"{val:.2f}"


def _is_valid_exercise_window(
    slice_w: list[dict[str, Any]],
    start_hour_min: int = 5,
    end_hour_max: int = 21,
) -> bool:
    for idx, item in enumerate(slice_w):
        ts = pd.Timestamp(item["timestamp"])
        if ts.hour < start_hour_min or ts.hour >= end_hour_max:
            return False
        if idx > 0:
            prev_ts = pd.Timestamp(slice_w[idx - 1]["timestamp"])
            if (ts - prev_ts) != pd.Timedelta(hours=1):
                return False
    last_end = pd.Timestamp(slice_w[-1]["timestamp"]) + pd.Timedelta(hours=1)
    if last_end.date() != pd.Timestamp(slice_w[-1]["timestamp"]).date() and end_hour_max < 24:
        return False
    return True


def _find_best_exercise_window(
    forecast_next_24h: list[dict[str, Any]],
    window_size: int = 3,
    start_hour_min: int = 5,
    end_hour_max: int = 21,
) -> dict[str, Any]:
    candidates: list[list[dict[str, Any]]] = []
    if len(forecast_next_24h) >= window_size:
        for i in range(len(forecast_next_24h) - window_size + 1):
            slice_w = forecast_next_24h[i : i + window_size]
            if _is_valid_exercise_window(slice_w, start_hour_min, end_hour_max):
                candidates.append(slice_w)

    if candidates:
        window = min(candidates, key=lambda w: float(np.mean([item["p50"] for item in w])))
    elif len(forecast_next_24h) >= window_size:
        window = min(
            (forecast_next_24h[i : i + window_size] for i in range(len(forecast_next_24h) - window_size + 1)),
            key=lambda w: float(np.mean([item["p50"] for item in w])),
        )
    else:
        window = forecast_next_24h

    avg_pm25 = float(np.mean([item["p50"] for item in window]))
    min_pm25 = float(np.min([item["p50"] for item in window]))
    max_pm25 = float(np.max([item["p50"] for item in window]))
    avg_wind = float(np.mean([item["wind_speed_10m"] for item in window]))
    avg_temp = float(np.mean([item["temperature_2m"] for item in window]))

    start_ts = pd.Timestamp(window[0]["timestamp"])
    end_ts = pd.Timestamp(window[-1]["timestamp"]) + pd.Timedelta(hours=1)
    status = classify_pm25_th(avg_pm25)

    return {
        "start_time": start_ts.strftime("%Y-%m-%dT%H:%M:%S"),
        "end_time": end_ts.strftime("%Y-%m-%dT%H:%M:%S"),
        "start_label": start_ts.strftime("%H:%M"),
        "end_label": end_ts.strftime("%H:%M"),
        "date_label": start_ts.strftime("%d/%m/%Y"),
        "hours": len(window),
        "avg_pm25": round(avg_pm25, 1),
        "min_pm25": round(min_pm25, 1),
        "max_pm25": round(max_pm25, 1),
        "avg_wind_speed_10m": round(avg_wind, 1),
        "avg_temperature_2m": round(avg_temp, 1),
        "category": status["level"],
        "color": status["color"],
        "badge_bg": status["badge_bg"],
        "badge_text": status["badge_text"],
        "advice": status["advice"],
    }


def _load_horizon_models(
    models_dir: Path, horizons: list[int]
) -> tuple[dict[int, dict[str, xgb.Booster]], dict[int, dict[str, lgb.Booster]]]:
    xgb_models: dict[int, dict[str, xgb.Booster]] = {}
    lgbm_models: dict[int, dict[str, lgb.Booster]] = {}

    for h in horizons:
        xgb_models[h] = {}
        lgbm_models[h] = {}
        for q_name in ("p10", "p50", "p90"):
            xgb_path = models_dir / f"xgb_h{h}_{q_name}.json"
            lgbm_path = models_dir / f"lgbm_h{h}_{q_name}.txt"
            if not xgb_path.exists() or not lgbm_path.exists():
                raise FileNotFoundError(
                    f"Missing model file for horizon +{h}h ({q_name}). Run `python ml/train.py` first."
                )
            xb = xgb.Booster()
            xb.load_model(str(xgb_path))
            xgb_models[h][q_name] = xb
            lgbm_models[h][q_name] = lgb.Booster(model_file=str(lgbm_path))

    return xgb_models, lgbm_models


def _predict_horizon_ensemble(
    X_df: pd.DataFrame,
    anchor_curr: np.ndarray,
    feature_cols: list[str],
    xgb_bundle: dict[str, xgb.Booster],
    lgbm_bundle: dict[str, lgb.Booster],
    w_xgb: float,
    w_lgbm: float,
    q_hat: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = xgb.DMatrix(X_df, feature_names=feature_cols)

    x_p10 = np.maximum(0.0, anchor_curr + xgb_bundle["p10"].predict(dx))
    x_p50 = np.maximum(0.0, anchor_curr + xgb_bundle["p50"].predict(dx))
    x_p90 = np.maximum(0.0, anchor_curr + xgb_bundle["p90"].predict(dx))
    x_sorted = np.sort(np.vstack([x_p10, x_p50, x_p90]), axis=0)

    l_p10 = np.maximum(0.0, anchor_curr + lgbm_bundle["p10"].predict(X_df))
    l_p50 = np.maximum(0.0, anchor_curr + lgbm_bundle["p50"].predict(X_df))
    l_p90 = np.maximum(0.0, anchor_curr + lgbm_bundle["p90"].predict(X_df))
    l_sorted = np.sort(np.vstack([l_p10, l_p50, l_p90]), axis=0)

    b_p10 = w_xgb * x_sorted[0] + w_lgbm * l_sorted[0]
    b_p50 = w_xgb * x_sorted[1] + w_lgbm * l_sorted[1]
    b_p90 = w_xgb * x_sorted[2] + w_lgbm * l_sorted[2]
    b_sorted = np.sort(np.vstack([b_p10, b_p50, b_p90]), axis=0)

    p10_raw, p50_v, p90_raw = b_sorted[0], b_sorted[1], b_sorted[2]
    p10_final = np.maximum(0.0, np.minimum(p50_v, p10_raw - q_hat))
    p90_final = np.maximum(p50_v, p90_raw + q_hat)
    return p10_final, p50_v, p90_final


def _load_prediction_log(log_path: Path) -> dict[str, dict[str, Any]]:
    if not log_path.exists():
        return {}
    try:
        with log_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        entries = payload.get("entries", {})
        return entries if isinstance(entries, dict) else {}
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Failed to read {log_path} ({exc}); starting fresh log.")
        return {}


def _update_log_and_build_accuracy_7d(
    base_df: pd.DataFrame,
    anchor_hour: pd.Timestamp,
    forecast_points: list[dict[str, Any]],
    xgb_models: dict[int, dict[str, xgb.Booster]],
    lgbm_models: dict[int, dict[str, lgb.Booster]],
    weights_map: dict[str, dict[str, float]],
    q_hat_map: dict[str, float],
    lag_hours: list[int],
    rolling_windows: list[int],
    feature_cols: list[str],
    generated_at: str,
    log_path: Path,
    accuracy_path: Path,
    location: dict[str, Any],
    model_version: str = MODEL_VERSION,
    backfill_horizon: int = 6,
    hours_window: int = 168,
    retention_days: int = 10,
) -> dict[str, Any]:
    entries = _load_prediction_log(log_path)

    # 1) Save live forecast points into log (overwrites backfill or older live predictions)
    for pt in forecast_points:
        ts_key = pt["timestamp"]
        entries[ts_key] = {
            "target_time": ts_key,
            "predicted_at": generated_at,
            "p10": pt["p10"],
            "p50": pt["p50"],
            "p90": pt["p90"],
            "source": "live",
            "model_version": model_version,
        }

    # 2) Build past 168h evaluation window
    eval_start = anchor_hour - pd.Timedelta(hours=hours_window - 1)
    eval_timestamps = [eval_start + pd.Timedelta(hours=i) for i in range(hours_window)]

    # 3) Strictly causal backfill using +6h direct horizon model (never overwrites real live logs)
    bf_h = backfill_horizon if backfill_horizon in xgb_models else min(xgb_models.keys())
    missing_ts = [
        ts
        for ts in eval_timestamps
        if (k := ts.strftime("%Y-%m-%dT%H:%M:%S")) not in entries
        or (entries[k].get("source") != "live" and entries[k].get("model_version") != model_version)
    ]
    if missing_ts:
        rows: list[dict[str, float]] = []
        valid_ts: list[pd.Timestamp] = []
        anchors: list[float] = []
        for target_ts in missing_ts:
            origin_ts = target_ts - pd.Timedelta(hours=bf_h)
            try:
                f_row = build_horizon_feature_row(
                    origin_ts=origin_ts,
                    target_ts=target_ts,
                    base_df=base_df,
                    lag_hours=lag_hours,
                    rolling_windows=rolling_windows,
                )
                rows.append(f_row)
                valid_ts.append(target_ts)
                anchors.append(f_row["pm2_5_curr"])
            except KeyError:
                continue

        if rows:
            X_bf = pd.DataFrame(rows, columns=feature_cols)
            w_info = weights_map.get(str(bf_h), {"w_xgb": 0.5, "w_lgbm": 0.5})
            q_hat_bf = float(q_hat_map.get(str(bf_h), 0.0))
            bf_p10, bf_p50, bf_p90 = _predict_horizon_ensemble(
                X_df=X_bf,
                anchor_curr=np.asarray(anchors, dtype=float),
                feature_cols=feature_cols,
                xgb_bundle=xgb_models[bf_h],
                lgbm_bundle=lgbm_models[bf_h],
                w_xgb=float(w_info["w_xgb"]),
                w_lgbm=float(w_info["w_lgbm"]),
                q_hat=q_hat_bf,
            )
            for i, ts in enumerate(valid_ts):
                ts_key = ts.strftime("%Y-%m-%dT%H:%M:%S")
                if ts_key in entries and entries[ts_key].get("source") == "live":
                    continue
                entries[ts_key] = {
                    "target_time": ts_key,
                    "predicted_at": generated_at,
                    "p10": round(float(bf_p10[i]), 1),
                    "p50": round(float(bf_p50[i]), 1),
                    "p90": round(float(bf_p90[i]), 1),
                    "source": "backfill",
                    "model_version": model_version,
                }

    # 4) Prune older than retention_days
    cutoff = anchor_hour - pd.Timedelta(days=retention_days)
    pruned_entries = {
        k: v for k, v in sorted(entries.items()) if pd.Timestamp(k) >= cutoff
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "updated_at": generated_at,
                "retention_days": retention_days,
                "total_entries": len(pruned_entries),
                "entries": pruned_entries,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 5) Compute 7d accuracy series & metrics
    series: list[dict[str, Any]] = []
    actuals: list[float] = []
    preds: list[float] = []
    in_band: list[bool] = []
    live_count = 0
    backfill_count = 0

    for ts in eval_timestamps:
        ts_key = ts.strftime("%Y-%m-%dT%H:%M:%S")
        entry = pruned_entries.get(ts_key)
        if not entry or ts not in base_df.index:
            continue
        actual_raw = base_df.loc[ts, TARGET_COL]
        if pd.isna(actual_raw):
            continue

        actual_val = round(max(0.0, float(actual_raw)), 1)
        p10_v = float(entry["p10"])
        p50_v = float(entry["p50"])
        p90_v = float(entry["p90"])
        abs_err = round(abs(actual_val - p50_v), 1)
        covered = bool(p10_v <= actual_val <= p90_v)
        src = str(entry.get("source", "backfill"))
        if src == "live":
            live_count += 1
        else:
            backfill_count += 1

        actuals.append(actual_val)
        preds.append(p50_v)
        in_band.append(covered)
        series.append(
            {
                "timestamp": ts_key,
                "actual": actual_val,
                "p10": p10_v,
                "p50": p50_v,
                "p90": p90_v,
                "abs_error": abs_err,
                "in_interval": covered,
                "source": src,
            }
        )

    if actuals:
        actual_arr = np.asarray(actuals, dtype=float)
        pred_arr = np.asarray(preds, dtype=float)
        mae_7d = float(np.mean(np.abs(actual_arr - pred_arr)))
        rmse_7d = float(np.sqrt(np.mean((actual_arr - pred_arr) ** 2)))
        coverage_7d = float(np.mean(in_band) * 100.0)
    else:
        mae_7d, rmse_7d, coverage_7d = 0.0, 0.0, 0.0

    accuracy_payload: dict[str, Any] = {
        "updated_at": generated_at,
        "location": location,
        "model_version": model_version,
        "backfill_horizon_hours": bf_h,
        "window_hours": len(series),
        "expected_hours": hours_window,
        "start_time": series[0]["timestamp"] if series else None,
        "end_time": series[-1]["timestamp"] if series else None,
        "mae_7d": round(mae_7d, 2),
        "rmse_7d": round(rmse_7d, 2),
        "coverage_7d": round(coverage_7d, 1),
        "live_logged_hours": live_count,
        "backfill_hours": backfill_count,
        "series": series,
    }

    accuracy_path.parent.mkdir(parents=True, exist_ok=True)
    with accuracy_path.open("w", encoding="utf-8") as f:
        json.dump(accuracy_payload, f, ensure_ascii=False, indent=2)

    print(
        f"[info] 7-day Accuracy Tracker written to {accuracy_path} "
        f"({len(series)}h matched | live={live_count}h, backfill={backfill_count}h via +{bf_h}h)"
    )
    print(
        f"[info] 7d Metrics: MAE={mae_7d:.2f} µg/m³, RMSE={rmse_7d:.2f} µg/m³, "
        f"Coverage(p10-p90)={coverage_7d:.1f}%"
    )
    return accuracy_payload


def predict() -> dict[str, Any]:
    cfg = load_config()
    loc = cfg["location"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    timezone = str(loc["timezone"])

    horizons: list[int] = sorted(int(h) for h in model_cfg.get("horizons", [1, 6, 12, 24, 36, 48]))
    lag_hours: list[int] = list(model_cfg["lag_hours"])
    rolling_windows: list[int] = list(model_cfg["rolling_windows"])
    forecast_hours: int = int(data_cfg["forecast_hours"])
    past_hours: int = int(data_cfg["past_hours_for_forecast"])
    feature_cols = get_horizon_feature_columns(lag_hours, rolling_windows)

    models_dir = resolve_project_path(cfg["paths"]["models_dir"])
    metrics_path = models_dir / "metrics.json"
    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

    q_hat_map: dict[str, float] = metrics.get("q_hat_by_horizon", {})
    weights_map: dict[str, dict[str, float]] = metrics.get("ensemble_weights_by_horizon", {})
    model_version = str(metrics.get("model_version", MODEL_VERSION))
    model_label = str(metrics.get("model_label", MODEL_LABEL))

    xgb_models, lgbm_models = _load_horizon_models(models_dir, horizons)
    print(f"[info] Loaded {model_label} ({len(horizons)} horizons: {horizons})")

    # Fetch 10 past days & 4 forecast days to guarantee >= 168h (7d) + 30h lookback & >= 48h future
    aq_df, wx_df = fetch_forecast_data(
        latitude=float(loc["latitude"]),
        longitude=float(loc["longitude"]),
        timezone=timezone,
        past_days=10,
        forecast_days=4,
    )

    merged = aq_df.join(wx_df, how="outer").sort_index()
    base_df = prepare_base_dataframe(merged)

    now_local = pd.Timestamp.now(tz=timezone).tz_localize(None)
    current_hour = now_local.floor("h")

    past_valid = base_df.loc[:current_hour].dropna(subset=[TARGET_COL])
    if past_valid.empty:
        raise RuntimeError("No valid observed PM2.5 data available up to current hour.")
    anchor_hour = past_valid.index.max()
    cur_pm25 = max(0.0, float(base_df.loc[anchor_hour, TARGET_COL]))

    # 1) Predict directly at anchor horizons [1, 6, 12, 24, 36, 48] using Ensemble + CQR
    anchor_steps = [0]
    anchor_p10 = [cur_pm25]
    anchor_p50 = [cur_pm25]
    anchor_p90 = [cur_pm25]
    horizon_feature_rows: dict[int, dict[str, float]] = {}

    for h in horizons:
        target_ts = anchor_hour + pd.Timedelta(hours=h)
        f_row = build_horizon_feature_row(
            origin_ts=anchor_hour,
            target_ts=target_ts,
            base_df=base_df,
            lag_hours=lag_hours,
            rolling_windows=rolling_windows,
        )
        horizon_feature_rows[h] = f_row
        X_h = pd.DataFrame([f_row], columns=feature_cols)
        w_info = weights_map.get(str(h), {"w_xgb": 0.5, "w_lgbm": 0.5})
        q_hat_h = float(q_hat_map.get(str(h), 0.0))

        p10_h, p50_h, p90_h = _predict_horizon_ensemble(
            X_df=X_h,
            anchor_curr=np.array([cur_pm25], dtype=float),
            feature_cols=feature_cols,
            xgb_bundle=xgb_models[h],
            lgbm_bundle=lgbm_models[h],
            w_xgb=float(w_info["w_xgb"]),
            w_lgbm=float(w_info["w_lgbm"]),
            q_hat=q_hat_h,
        )
        anchor_steps.append(h)
        anchor_p10.append(float(p10_h[0]))
        anchor_p50.append(float(p50_h[0]))
        anchor_p90.append(float(p90_h[0]))
        print(
            f"[info]   +{h:02d}h anchor: p10={p10_h[0]:.1f}, p50={p50_h[0]:.1f}, p90={p90_h[0]:.1f} µg/m³ "
            f"(w_xgb={w_info['w_xgb']:.2f}, q_hat={q_hat_h:+.3f})"
        )

    # 2) Shape-preserving PCHIP interpolation across all 1..48 hours
    x_anchors = np.asarray(anchor_steps, dtype=float)
    x_query = np.arange(1, forecast_hours + 1, dtype=float)

    interp_p10 = PchipInterpolator(x_anchors, np.asarray(anchor_p10, dtype=float))(x_query)
    interp_p50 = PchipInterpolator(x_anchors, np.asarray(anchor_p50, dtype=float))(x_query)
    interp_p90 = PchipInterpolator(x_anchors, np.asarray(anchor_p90, dtype=float))(x_query)

    forecast_points: list[dict[str, Any]] = []
    for idx, step in enumerate(range(1, forecast_hours + 1)):
        ts = anchor_hour + pd.Timedelta(hours=step)
        wx_row = base_df.loc[ts]

        p10_c = max(0.0, float(interp_p10[idx]))
        p50_c = max(0.0, float(interp_p50[idx]))
        p90_c = max(0.0, float(interp_p90[idx]))
        p10_v, p50_v, p90_v = sorted([p10_c, p50_c, p90_c])

        if not (np.isfinite(p10_v) and np.isfinite(p50_v) and np.isfinite(p90_v)):
            raise ValueError(f"Non-finite forecast value at step +{step}h")

        status = classify_pm25_th(p50_v)
        forecast_points.append(
            {
                "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                "step_hour": step,
                "is_anchor": step in horizons,
                "p10": round(p10_v, 1),
                "p50": round(p50_v, 1),
                "p90": round(p90_v, 1),
                "temperature_2m": round(float(wx_row["temperature_2m"]), 1),
                "relative_humidity_2m": round(float(wx_row["relative_humidity_2m"]), 0),
                "wind_speed_10m": round(float(wx_row["wind_speed_10m"]), 1),
                "wind_direction_10m": round(float(wx_row["wind_direction_10m"]), 0),
                "boundary_layer_height": round(float(wx_row["boundary_layer_height"]), 0),
                "precipitation": round(max(0.0, float(wx_row["precipitation"])), 2),
                "surface_pressure": round(float(wx_row["surface_pressure"]), 1),
                "ventilation_index": round(float(wx_row["ventilation_index"]), 0),
                "category": status["level"],
                "color": status["color"],
            }
        )

    # 3) SHAP Explainable AI on XGBoost +24h p50 model (fallback to +6h if needed)
    shap_horizon = 24 if 24 in xgb_models else (6 if 6 in xgb_models else horizons[0])
    X_shap = pd.DataFrame([horizon_feature_rows[shap_horizon]], columns=feature_cols)
    explainer = shap.TreeExplainer(xgb_models[shap_horizon]["p50"])
    shap_values = explainer.shap_values(X_shap)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_vec = np.asarray(shap_values, dtype=float).reshape(-1)

    ranked_indices = np.argsort(np.abs(shap_vec))[::-1]
    top_factors: list[dict[str, Any]] = []
    used_groups: set[str] = set()

    for idx in ranked_indices:
        fname = feature_cols[int(idx)]
        group = (
            "pm25_history"
            if fname.startswith("pm2_5_")
            else (
                "pm25_momentum"
                if fname.startswith("pm25_diff_")
                else (
                    "time"
                    if fname.startswith(("hour_", "month_"))
                    else ("wind" if fname in ("wind_u", "wind_v", "wind_speed_10m") else fname)
                )
            )
        )
        if group in used_groups and len(ranked_indices) - len(top_factors) > 3:
            continue
        used_groups.add(group)

        impact = float(shap_vec[int(idx)])
        feat_val = float(X_shap.iloc[0, int(idx)])
        top_factors.append(
            {
                "feature": fname,
                "label": FEATURE_SHORT_NAME_TH.get(fname, fname),
                "description": _explain_feature_th(fname, impact, feat_val),
                "direction": "up" if impact >= 0 else "down",
                "impact_sign": "+" if impact >= 0 else "-",
                "impact_ug_m3": round(impact, 2),
                "mean_abs_shap": round(abs(impact), 2),
                "mean_value": round(feat_val, 2),
                "mean_value_display": _format_feature_value(fname, feat_val),
                "explained_horizon": shap_horizon,
            }
        )
        if len(top_factors) == 3:
            break

    # 4) Current conditions & recent history
    cur_row = base_df.loc[anchor_hour]
    cur_pm10 = max(0.0, float(cur_row["pm10"])) if pd.notna(cur_row["pm10"]) else None
    cur_status = classify_pm25_th(cur_pm25)

    hist_start = anchor_hour - pd.Timedelta(hours=min(past_hours - 1, 47))
    hist_df = base_df.loc[hist_start:anchor_hour]
    recent_history = [
        {
            "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
            "pm2_5": round(max(0.0, float(row[TARGET_COL])), 1) if pd.notna(row[TARGET_COL]) else None,
            "wind_speed_10m": round(float(row["wind_speed_10m"]), 1) if pd.notna(row["wind_speed_10m"]) else None,
        }
        for ts, row in hist_df.tail(24).iterrows()
    ]

    best_window = _find_best_exercise_window(
        forecast_points[:24], window_size=3, start_hour_min=5, end_hour_max=21
    )

    generated_at = pd.Timestamp.now(tz=timezone).isoformat()

    # 5) Prediction log & 7d Live Accuracy Tracker
    log_path = resolve_project_path(
        cfg["paths"].get("prediction_log", "ml/data/prediction_log.json")
    )
    accuracy_path = resolve_project_path(
        cfg["paths"].get("accuracy_output", "web/public/data/accuracy_7d.json")
    )
    _update_log_and_build_accuracy_7d(
        base_df=base_df,
        anchor_hour=anchor_hour,
        forecast_points=forecast_points,
        xgb_models=xgb_models,
        lgbm_models=lgbm_models,
        weights_map=weights_map,
        q_hat_map=q_hat_map,
        lag_hours=lag_hours,
        rolling_windows=rolling_windows,
        feature_cols=feature_cols,
        generated_at=generated_at,
        log_path=log_path,
        accuracy_path=accuracy_path,
        location=loc,
        model_version=model_version,
        backfill_horizon=6,
        hours_window=168,
        retention_days=10,
    )

    next_24_vals = [p["p50"] for p in forecast_points[:24]]
    output: dict[str, Any] = {
        "generated_at": generated_at,
        "anchor_time": anchor_hour.strftime("%Y-%m-%dT%H:%M:%S"),
        "location": loc,
        "thresholds": cfg["thresholds"],
        "current": {
            "timestamp": anchor_hour.strftime("%Y-%m-%dT%H:%M:%S"),
            "pm2_5": round(cur_pm25, 1),
            "pm10": round(cur_pm10, 1) if cur_pm10 is not None else None,
            "temperature_2m": round(float(cur_row["temperature_2m"]), 1),
            "relative_humidity_2m": round(float(cur_row["relative_humidity_2m"]), 0),
            "wind_speed_10m": round(float(cur_row["wind_speed_10m"]), 1),
            "wind_direction_10m": round(float(cur_row["wind_direction_10m"]), 0),
            "boundary_layer_height": round(float(cur_row["boundary_layer_height"]), 0),
            "precipitation": round(max(0.0, float(cur_row["precipitation"])), 2),
            "surface_pressure": round(float(cur_row["surface_pressure"]), 1),
            "ventilation_index": round(float(cur_row["ventilation_index"]), 0),
            "category": cur_status["level"],
            "color_name": cur_status["color_name"],
            "color": cur_status["color"],
            "badge_bg": cur_status["badge_bg"],
            "badge_text": cur_status["badge_text"],
            "advice": cur_status["advice"],
        },
        "summary_24h": {
            "min_p50": round(float(min(next_24_vals)), 1),
            "max_p50": round(float(max(next_24_vals)), 1),
            "avg_p50": round(float(np.mean(next_24_vals)), 1),
            "hours_over_standard": int(
                sum(1 for v in next_24_vals if v > float(cfg["thresholds"]["th_standard_pm25"]))
            ),
        },
        "best_exercise_window": best_window,
        "shap_top_factors": top_factors,
        "shap_explained_horizon": shap_horizon,
        "recent_history": recent_history,
        "forecast": forecast_points,
        "model_metrics": {
            "model_version": model_version,
            "model_label": model_label,
            "mae": metrics.get("mae"),
            "rmse": metrics.get("rmse"),
            "high_pm_mae": metrics.get("high_pm_mae"),
            "raw_coverage_pct": metrics.get("raw_coverage_pct"),
            "cqr_coverage_pct": metrics.get("cqr_coverage_pct"),
            "interval_coverage_pct": metrics.get("cqr_coverage_pct"),
            "q_hat": metrics.get("q_hat"),
            "cv_strategy": metrics.get("cv_strategy"),
            "train_rows": metrics.get("train_rows"),
            "train_days": metrics.get("train_days"),
            "data_start": metrics.get("data_start"),
            "data_end": metrics.get("data_end"),
            "trained_at": metrics.get("trained_at"),
            "horizon_metrics": metrics.get("horizon_metrics", {}),
        },
        "data_source": {
            "provider": "Open-Meteo (CAMS Atmospheric Model & Weather API)",
            "note": "ข้อมูลฝุ่น PM2.5 มาจากแบบจำลองบรรยากาศ Open-Meteo (CAMS) ไม่ใช่ค่าจากสถานีวัดภาคพื้นดินโดยตรง",
        },
    }

    output_path = resolve_project_path(cfg["paths"]["forecast_output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"[info] Forecast written to {output_path} ({len(forecast_points)} hours)")
    print(
        f"[info] Current PM2.5: {output['current']['pm2_5']} µg/m³ ({output['current']['category']})"
    )
    print(
        f"[info] Best 3h exercise window (05:00-21:00): {best_window['start_label']}–{best_window['end_label']} "
        f"(avg {best_window['avg_pm25']} µg/m³)"
    )
    print(f"[info] Top 3 SHAP factors (XGBoost +{shap_horizon}h model):")
    for f_item in top_factors:
        print(
            f"   {f_item['impact_sign']}{abs(f_item['impact_ug_m3']):.2f} µg/m³ | "
            f"{f_item['label']} ({f_item['mean_value_display']}) -> {f_item['description']}"
        )
    return output


if __name__ == "__main__":
    predict()
