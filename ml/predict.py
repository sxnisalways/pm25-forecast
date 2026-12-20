from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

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
    build_features,
    build_single_step_features,
    fill_missing_causal,
    get_feature_columns,
)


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


def _reconstruct_and_apply_cqr_scalar(
    lag1: float,
    delta_p10: float,
    delta_p50: float,
    delta_p90: float,
    q_hat: float,
) -> tuple[float, float, float]:
    """Reconstruct absolute PM2.5 from deltas and apply CQR interval margin safely."""
    p10_raw = max(0.0, lag1 + delta_p10)
    p50_raw = max(0.0, lag1 + delta_p50)
    p90_raw = max(0.0, lag1 + delta_p90)
    p10_base, p50_v, p90_base = sorted([p10_raw, p50_raw, p90_raw])
    p10_final = max(0.0, min(p50_v, p10_base - q_hat))
    p90_final = max(p50_v, p90_base + q_hat)
    if not (np.isfinite(p10_final) and np.isfinite(p50_v) and np.isfinite(p90_final)):
        raise ValueError(f"Non-finite prediction encountered: {(p10_final, p50_v, p90_final)}")
    return p10_final, p50_v, p90_final


def _explain_feature_th(feature: str, shap_val: float, mean_feature_val: float) -> str:
    labels = FEATURE_LABELS_TH.get(feature)
    if not labels:
        return f"ปัจจัย {feature} ส่งผลต่อการเปลี่ยนแปลงค่าฝุ่น"

    # Match physical meaning with feature value / SHAP direction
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
    if feature in ("pm2_5_lag_1h", "pm2_5_lag_3h", "pm2_5_lag_6h", "pm2_5_lag_12h", "pm2_5_lag_24h", "pm2_5_roll_mean_6h", "pm2_5_roll_mean_24h"):
        if mean_feature_val < 15.0:
            return "ค่าฝุ่นฐานต่ำ ทำให้มีแรงเหวี่ยงกลับ (Mean Reversion) เล็กน้อย" if shap_val > 0 else labels["low"]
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
    if feature == "wind_speed_10m":
        return f"{val:.1f} กม./ชม."
    if feature in ("wind_u", "wind_v"):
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
    """Return True if all hourly slots lie strictly within [05:00, 21:00]."""
    for idx, item in enumerate(slice_w):
        ts = pd.Timestamp(item["timestamp"])
        if ts.hour < start_hour_min or ts.hour >= end_hour_max:
            return False
        if idx > 0:
            prev_ts = pd.Timestamp(slice_w[idx - 1]["timestamp"])
            if (ts - prev_ts) != pd.Timedelta(hours=1):
                return False
    last_end = pd.Timestamp(slice_w[-1]["timestamp"]) + pd.Timedelta(hours=1)
    # Last slot end hour must be <= 21:00 (same calendar day as the last slot)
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
            if _is_valid_exercise_window(
                slice_w, start_hour_min=start_hour_min, end_hour_max=end_hour_max
            ):
                candidates.append(slice_w)

    if candidates:
        window = min(
            candidates,
            key=lambda w: float(np.mean([item["p50"] for item in w])),
        )
    elif len(forecast_next_24h) >= window_size:
        # Fallback if input slice somehow has no daytime window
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
    # End time is 1 hour after the last hourly slot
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


def _load_models(models_dir: Path, quantiles: list[str]) -> dict[str, xgb.Booster]:
    models: dict[str, xgb.Booster] = {}
    for q_name in quantiles:
        model_path = models_dir / f"xgb_{q_name}.json"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. Run `python ml/train.py` first."
            )
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        models[q_name] = booster
    return models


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
    merged: pd.DataFrame,
    anchor_hour: pd.Timestamp,
    forecast_points: list[dict[str, Any]],
    models: dict[str, xgb.Booster],
    lag_hours: list[int],
    rolling_windows: list[int],
    feature_cols: list[str],
    generated_at: str,
    log_path: Path,
    accuracy_path: Path,
    location: dict[str, Any],
    q_hat: float = 0.0,
    model_version: str = "v3",
    hours_window: int = 168,
    retention_days: int = 10,
) -> dict[str, Any]:
    """Persist live predictions, backfill missing/outdated past 7d hours causally, and write accuracy_7d.json."""
    entries = _load_prediction_log(log_path)

    # 1) Save the newly generated live forecast points into the log (overwriting backfill or older live)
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

    # 2) Identify the exact 7-day (168h) historical evaluation window ending at anchor_hour
    eval_start = anchor_hour - pd.Timedelta(hours=hours_window - 1)
    eval_timestamps = [
        eval_start + pd.Timedelta(hours=offset) for offset in range(hours_window)
    ]

    # 3) Strictly causal backfill for any missing past hour (or older-version backfill; NEVER overwrite live)
    missing_ts = [
        ts for ts in eval_timestamps
        if (ts_key := ts.strftime("%Y-%m-%dT%H:%M:%S")) not in entries
        or (
            entries[ts_key].get("source") != "live"
            and entries[ts_key].get("model_version") != model_version
        )
    ]
    if missing_ts:
        max_lookback = max(max(lag_hours), max(rolling_windows), 4)
        hist_slice_start = eval_start - pd.Timedelta(hours=max_lookback)
        hist_df = merged.loc[hist_slice_start:anchor_hour].copy()
        feat_df = build_features(
            hist_df,
            lag_hours=lag_hours,
            rolling_windows=rolling_windows,
            drop_na=False,
        )

        # Backfill only rows where all required features are valid
        valid_missing = [
            ts for ts in missing_ts
            if ts in feat_df.index and not feat_df.loc[ts, feature_cols].isna().any()
        ]
        if valid_missing:
            X_bf = feat_df.loc[valid_missing, feature_cols]
            lag1_bf = feat_df.loc[valid_missing, "pm2_5_lag_1h"].to_numpy(dtype=float)
            dbf = xgb.DMatrix(X_bf, feature_names=feature_cols)
            bf_dp10 = models["p10"].predict(dbf)
            bf_dp50 = models["p50"].predict(dbf)
            bf_dp90 = models["p90"].predict(dbf)

            for i, ts in enumerate(valid_missing):
                ts_key = ts.strftime("%Y-%m-%dT%H:%M:%S")
                # Never overwrite an existing live entry
                if ts_key in entries and entries[ts_key].get("source") == "live":
                    continue
                p10_v, p50_v, p90_v = _reconstruct_and_apply_cqr_scalar(
                    lag1=float(lag1_bf[i]),
                    delta_p10=float(bf_dp10[i]),
                    delta_p50=float(bf_dp50[i]),
                    delta_p90=float(bf_dp90[i]),
                    q_hat=q_hat,
                )
                entries[ts_key] = {
                    "target_time": ts_key,
                    "predicted_at": generated_at,
                    "p10": round(p10_v, 1),
                    "p50": round(p50_v, 1),
                    "p90": round(p90_v, 1),
                    "source": "backfill",
                    "model_version": model_version,
                }

    # 4) Prune entries older than retention_days relative to anchor_hour
    cutoff = anchor_hour - pd.Timedelta(days=retention_days)
    pruned_entries = {
        k: v
        for k, v in sorted(entries.items())
        if pd.Timestamp(k) >= cutoff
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

    # 5) Match past 168h actuals vs logged/backfilled predictions
    series: list[dict[str, Any]] = []
    actuals: list[float] = []
    preds: list[float] = []
    in_band: list[bool] = []
    live_count = 0
    backfill_count = 0

    for ts in eval_timestamps:
        ts_key = ts.strftime("%Y-%m-%dT%H:%M:%S")
        entry = pruned_entries.get(ts_key)
        if not entry or ts not in merged.index:
            continue
        actual_raw = merged.loc[ts, TARGET_COL]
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
        mae_7d = 0.0
        rmse_7d = 0.0
        coverage_7d = 0.0

    accuracy_payload: dict[str, Any] = {
        "updated_at": generated_at,
        "location": location,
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
        f"({len(series)}h matched | live={live_count}h, backfill={backfill_count}h)"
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

    lag_hours: list[int] = list(model_cfg["lag_hours"])
    rolling_windows: list[int] = list(model_cfg["rolling_windows"])
    forecast_hours: int = int(data_cfg["forecast_hours"])
    past_hours: int = int(data_cfg["past_hours_for_forecast"])
    feature_cols = get_feature_columns(lag_hours, rolling_windows)

    models_dir = resolve_project_path(cfg["paths"]["models_dir"])
    models = _load_models(models_dir, ["p10", "p50", "p90"])

    metrics_path = models_dir / "metrics.json"
    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

    q_hat = float(metrics.get("q_hat", 0.0))
    model_version = str(metrics.get("model_version", "v3"))
    print(f"[info] Loaded model {model_version} with CQR q_hat={q_hat:.4f} µg/m³")

    # Fetch 10 past days & 4 forecast days so we have >= 168h (7d) + lag lookback & >= 48h future
    aq_df, wx_df = fetch_forecast_data(
        latitude=float(loc["latitude"]),
        longitude=float(loc["longitude"]),
        timezone=timezone,
        past_days=10,
        forecast_days=4,
    )

    merged = aq_df.join(wx_df, how="outer").sort_index()
    merged = fill_missing_causal(merged, [TARGET_COL, "pm10"] + WEATHER_COLS)

    now_local = pd.Timestamp.now(tz=timezone).tz_localize(None)
    current_hour = now_local.floor("h")

    # Select observed current hour (fallback to latest valid PM2.5 <= current_hour)
    past_valid = merged.loc[:current_hour].dropna(subset=[TARGET_COL])
    if past_valid.empty:
        raise RuntimeError("No valid observed PM2.5 data available up to current hour.")
    anchor_hour = past_valid.index.max()

    # Check we have at least 24h of history up to anchor_hour
    required_start = anchor_hour - pd.Timedelta(hours=max(max(lag_hours), max(rolling_windows)))
    if merged.loc[required_start:anchor_hour, TARGET_COL].isna().any():
        raise RuntimeError(
            f"Missing PM2.5 history required for lags between {required_start} and {anchor_hour}."
        )

    # Seed recursive PM2.5 dictionary with observed values only up to anchor_hour
    pm25_history: dict[pd.Timestamp, float] = {
        ts: float(val)
        for ts, val in merged.loc[:anchor_hour, TARGET_COL].dropna().items()
    }

    # Build 48-hour recursive forecast
    forecast_points: list[dict[str, Any]] = []
    feature_rows: list[dict[str, float]] = []

    for step in range(1, forecast_hours + 1):
        ts = anchor_hour + pd.Timedelta(hours=step)
        if ts not in merged.index:
            raise RuntimeError(f"Missing weather forecast data for {ts}")
        wx_row = merged.loc[ts]
        if wx_row[WEATHER_COLS].isna().any():
            raise RuntimeError(f"Weather forecast contains NaN at {ts}: {wx_row[WEATHER_COLS].to_dict()}")

        feat_dict = build_single_step_features(
            timestamp=ts,
            weather_row=wx_row,
            pm25_history=pm25_history,
            lag_hours=lag_hours,
            rolling_windows=rolling_windows,
        )
        feature_rows.append(feat_dict)
        X_step = pd.DataFrame([feat_dict], columns=feature_cols)
        dstep = xgb.DMatrix(X_step, feature_names=feature_cols)

        delta_p10 = float(models["p10"].predict(dstep)[0])
        delta_p50 = float(models["p50"].predict(dstep)[0])
        delta_p90 = float(models["p90"].predict(dstep)[0])

        # Reconstruct PM2.5 = lag_1 + delta, then apply CQR margin and enforce 0 <= p10 <= p50 <= p90
        lag1_val = float(feat_dict["pm2_5_lag_1h"])
        p10_v, p50_v, p90_v = _reconstruct_and_apply_cqr_scalar(
            lag1=lag1_val,
            delta_p10=delta_p10,
            delta_p50=delta_p50,
            delta_p90=delta_p90,
            q_hat=q_hat,
        )

        # Feed predicted p50 back into history for subsequent steps
        pm25_history[ts] = p50_v

        status = classify_pm25_th(p50_v)
        forecast_points.append(
            {
                "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                "step_hour": step,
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
                "ventilation_index": round(float(feat_dict["ventilation_index"]), 0),
                "category": status["level"],
                "color": status["color"],
            }
        )

    # Compute SHAP explanations on next 24 hours using TreeExplainer on xgb_p50
    X_next_24 = pd.DataFrame(feature_rows[:24], columns=feature_cols)
    explainer = shap.TreeExplainer(models["p50"])
    shap_values = explainer.shap_values(X_next_24)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_arr = np.asarray(shap_values, dtype=float)
    mean_shap = shap_arr.mean(axis=0)
    mean_abs_shap = np.abs(shap_arr).mean(axis=0)

    # Pick Top 3 drivers by absolute mean directional impact in the next 24h
    ranked_indices = np.argsort(np.abs(mean_shap))[::-1]
    top_factors: list[dict[str, Any]] = []
    used_groups: set[str] = set()

    for idx in ranked_indices:
        fname = feature_cols[int(idx)]
        # Deduplicate closely related PM2.5 lag/rolling or time labels so user gets diverse physical insights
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

        impact = float(mean_shap[int(idx)])
        mean_val = float(X_next_24[fname].mean())
        direction = "up" if impact >= 0 else "down"
        top_factors.append(
            {
                "feature": fname,
                "label": FEATURE_SHORT_NAME_TH.get(fname, fname),
                "description": _explain_feature_th(fname, impact, mean_val),
                "direction": direction,
                "impact_sign": "+" if impact >= 0 else "-",
                "impact_ug_m3": round(impact, 2),
                "mean_abs_shap": round(float(mean_abs_shap[int(idx)]), 2),
                "mean_value": round(mean_val, 2),
                "mean_value_display": _format_feature_value(fname, mean_val),
            }
        )
        if len(top_factors) == 3:
            break

    # Backfill if fewer than 3 due to grouping
    if len(top_factors) < 3:
        existing = {f["feature"] for f in top_factors}
        for idx in ranked_indices:
            fname = feature_cols[int(idx)]
            if fname in existing:
                continue
            impact = float(mean_shap[int(idx)])
            mean_val = float(X_next_24[fname].mean())
            top_factors.append(
                {
                    "feature": fname,
                    "label": FEATURE_SHORT_NAME_TH.get(fname, fname),
                    "description": _explain_feature_th(fname, impact, mean_val),
                    "direction": "up" if impact >= 0 else "down",
                    "impact_sign": "+" if impact >= 0 else "-",
                    "impact_ug_m3": round(impact, 2),
                    "mean_abs_shap": round(float(mean_abs_shap[int(idx)]), 2),
                    "mean_value": round(mean_val, 2),
                    "mean_value_display": _format_feature_value(fname, mean_val),
                }
            )
            if len(top_factors) == 3:
                break

    # Current observed status
    cur_row = merged.loc[anchor_hour]
    cur_pm25 = max(0.0, float(cur_row[TARGET_COL]))
    cur_pm10 = max(0.0, float(cur_row["pm10"])) if pd.notna(cur_row["pm10"]) else None
    cur_status = classify_pm25_th(cur_pm25)

    # Recent history (last 24–48h) for optional context
    hist_start = anchor_hour - pd.Timedelta(hours=min(past_hours - 1, 47))
    hist_df = merged.loc[hist_start:anchor_hour]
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

    log_path = resolve_project_path(
        cfg["paths"].get("prediction_log", "ml/data/prediction_log.json")
    )
    accuracy_path = resolve_project_path(
        cfg["paths"].get("accuracy_output", "web/public/data/accuracy_7d.json")
    )
    _update_log_and_build_accuracy_7d(
        merged=merged,
        anchor_hour=anchor_hour,
        forecast_points=forecast_points,
        models=models,
        lag_hours=lag_hours,
        rolling_windows=rolling_windows,
        feature_cols=feature_cols,
        generated_at=generated_at,
        log_path=log_path,
        accuracy_path=accuracy_path,
        location=loc,
        q_hat=q_hat,
        model_version=model_version,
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
        "recent_history": recent_history,
        "forecast": forecast_points,
        "model_metrics": {
            "model_version": model_version,
            "model_label": metrics.get("model_label", "v3: Delta XGBoost + CQR + Ventilation Index"),
            "mae": metrics.get("mae"),
            "rmse": metrics.get("rmse"),
            "high_pm_mae": metrics.get("high_pm_mae"),
            "raw_coverage_pct": metrics.get("raw_coverage_pct"),
            "cqr_coverage_pct": metrics.get("cqr_coverage_pct"),
            "cv_raw_coverage_pct": metrics.get("cv_raw_coverage_pct"),
            "cv_cqr_coverage_pct": metrics.get("cv_cqr_coverage_pct"),
            "q_hat": metrics.get("q_hat"),
            "interval_coverage_pct": metrics.get("cqr_coverage_pct", metrics.get("interval_coverage_pct")),
            "cv_strategy": metrics.get("cv_strategy", "TimeSeriesSplit(n_splits=5)"),
            "train_rows": metrics.get("train_rows"),
            "data_start": metrics.get("data_start"),
            "data_end": metrics.get("data_end"),
            "trained_at": metrics.get("trained_at"),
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
        f"[info] Best 3h exercise window: {best_window['start_label']}–{best_window['end_label']} "
        f"(avg {best_window['avg_pm25']} µg/m³)"
    )
    print("[info] Top 3 SHAP factors (next 24h):")
    for f_item in top_factors:
        print(
            f"   {f_item['impact_sign']}{abs(f_item['impact_ug_m3']):.2f} µg/m³ | "
            f"{f_item['label']} ({f_item['mean_value_display']}) -> {f_item['description']}"
        )
    return output


if __name__ == "__main__":
    predict()
