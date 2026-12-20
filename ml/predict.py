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


def _explain_feature_th(feature: str, shap_val: float, mean_feature_val: float) -> str:
    labels = FEATURE_LABELS_TH.get(feature)
    if not labels:
        return f"ปัจจัย {feature} ส่งผลต่อค่าฝุ่น"

    # Match physical meaning with feature value / SHAP direction
    if feature == "boundary_layer_height":
        if shap_val > 0 or mean_feature_val < 700:
            return labels["low"]
        return labels["high"]
    if feature == "wind_speed_10m":
        if shap_val > 0 or mean_feature_val < 8:
            return labels["low"]
        return labels["high"]
    if feature in ("pm2_5_lag_1h", "pm2_5_lag_3h", "pm2_5_lag_6h", "pm2_5_lag_12h", "pm2_5_lag_24h", "pm2_5_roll_mean_6h", "pm2_5_roll_mean_24h"):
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


def _find_best_exercise_window(
    forecast_next_24h: list[dict[str, Any]], window_size: int = 3
) -> dict[str, Any]:
    if len(forecast_next_24h) < window_size:
        window = forecast_next_24h
    else:
        best_start = 0
        best_avg = float("inf")
        for i in range(len(forecast_next_24h) - window_size + 1):
            slice_w = forecast_next_24h[i : i + window_size]
            avg_p50 = float(np.mean([item["p50"] for item in slice_w]))
            if avg_p50 < best_avg:
                best_avg = avg_p50
                best_start = i
        window = forecast_next_24h[best_start : best_start + window_size]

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

    # Fetch 3 past days & 4 forecast days to guarantee >= 48h past & >= 48h future at any hour
    aq_df, wx_df = fetch_forecast_data(
        latitude=float(loc["latitude"]),
        longitude=float(loc["longitude"]),
        timezone=timezone,
        past_days=3,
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

        raw_p10 = float(models["p10"].predict(dstep)[0])
        raw_p50 = float(models["p50"].predict(dstep)[0])
        raw_p90 = float(models["p90"].predict(dstep)[0])

        # Enforce non-negative and strictly non-crossing quantiles: p10 <= p50 <= p90
        p10_v, p50_v, p90_v = sorted(
            [max(0.0, raw_p10), max(0.0, raw_p50), max(0.0, raw_p90)]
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
        # Deduplicate closely related PM2.5 lag/rolling labels so user gets diverse insights
        group = (
            "pm25_history"
            if fname.startswith("pm2_5_")
            else ("time" if fname.startswith(("hour_", "month_")) else ("wind" if fname in ("wind_u", "wind_v", "wind_speed_10m") else fname))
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

    best_window = _find_best_exercise_window(forecast_points[:24], window_size=3)

    next_24_vals = [p["p50"] for p in forecast_points[:24]]
    output: dict[str, Any] = {
        "generated_at": pd.Timestamp.now(tz=timezone).isoformat(),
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
            "mae": metrics.get("mae"),
            "rmse": metrics.get("rmse"),
            "interval_coverage_pct": metrics.get("interval_coverage_pct"),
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
