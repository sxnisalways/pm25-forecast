from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

TARGET_COL = "pm2_5"

WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
]

BASE_FEATURE_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "boundary_layer_height",
    "wind_u",
    "wind_v",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]


def get_feature_columns(
    lag_hours: Sequence[int] = (1, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 24),
) -> list[str]:
    lag_cols = [f"pm2_5_lag_{h}h" for h in lag_hours]
    roll_cols = [f"pm2_5_roll_mean_{w}h" for w in rolling_windows]
    return BASE_FEATURE_COLS + lag_cols + roll_cols


def fill_missing_causal(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Fill missing values causally without ever pulling future values into the past.

    Pandas bidirectional `interpolate(method='time')` looks ahead at the next known
    value, which leaks future information during time-series modeling. We therefore
    sort chronologically and apply strict forward-fill (`ffill`) only — never `bfill`.
    Any remaining leading NaNs are dropped downstream after feature construction.
    """
    out = df.sort_index().copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").ffill()
    return out


def add_wind_vectors(df: pd.DataFrame) -> pd.DataFrame:
    """Convert wind speed and direction (meteorological degrees) into u/v components."""
    out = df.copy()
    wind_dir_rad = np.deg2rad(out["wind_direction_10m"])
    # Standard meteorological convention: direction is where the wind blows FROM.
    out["wind_u"] = -out["wind_speed_10m"] * np.sin(wind_dir_rad)
    out["wind_v"] = -out["wind_speed_10m"] * np.cos(wind_dir_rad)
    return out


def add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode hour of day (0-23) and month of year (1-12) cyclically."""
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex")

    hours = out.index.hour.astype(float)
    months = out.index.month.astype(float)

    out["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (months - 1.0) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (months - 1.0) / 12.0)
    return out


def add_pm25_lag_and_rolling_features(
    df: pd.DataFrame,
    lag_hours: Sequence[int] = (1, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 24),
) -> pd.DataFrame:
    """Add strictly causal PM2.5 lag and rolling mean features.

    Note: rolling means are computed on `pm2_5.shift(1)` so that predicting hour `t`
    only ever sees PM2.5 up to `t - 1`.
    """
    out = df.copy()
    for h in lag_hours:
        out[f"pm2_5_lag_{h}h"] = out[TARGET_COL].shift(h)

    past_pm25 = out[TARGET_COL].shift(1)
    for w in rolling_windows:
        out[f"pm2_5_roll_mean_{w}h"] = past_pm25.rolling(window=w, min_periods=w).mean()

    return out


def build_features(
    df: pd.DataFrame,
    lag_hours: Sequence[int] = (1, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 24),
    drop_na: bool = True,
) -> pd.DataFrame:
    """Shared feature engineering pipeline for both training and inference."""
    numeric_cols = [TARGET_COL, "pm10"] + WEATHER_COLS
    out = fill_missing_causal(df, numeric_cols)
    out = add_wind_vectors(out)
    out = add_cyclical_time_features(out)
    out = add_pm25_lag_and_rolling_features(
        out, lag_hours=lag_hours, rolling_windows=rolling_windows
    )

    if drop_na:
        required_cols = [TARGET_COL] + get_feature_columns(lag_hours, rolling_windows)
        out = out.dropna(subset=required_cols)

    return out


def build_single_step_features(
    timestamp: pd.Timestamp,
    weather_row: pd.Series,
    pm25_history: dict[pd.Timestamp, float],
    lag_hours: Sequence[int] = (1, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 24),
) -> dict[str, float]:
    """Compute a single feature row for recursive multi-step forecasting."""
    wind_speed = float(weather_row["wind_speed_10m"])
    wind_dir = float(weather_row["wind_direction_10m"])
    wind_dir_rad = np.deg2rad(wind_dir)

    hour = float(timestamp.hour)
    month = float(timestamp.month)

    row: dict[str, float] = {
        "temperature_2m": float(weather_row["temperature_2m"]),
        "relative_humidity_2m": float(weather_row["relative_humidity_2m"]),
        "wind_speed_10m": wind_speed,
        "boundary_layer_height": float(weather_row["boundary_layer_height"]),
        "wind_u": float(-wind_speed * np.sin(wind_dir_rad)),
        "wind_v": float(-wind_speed * np.cos(wind_dir_rad)),
        "hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
        "month_sin": float(np.sin(2.0 * np.pi * (month - 1.0) / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * (month - 1.0) / 12.0)),
    }

    for h in lag_hours:
        lag_ts = timestamp - pd.Timedelta(hours=h)
        if lag_ts not in pm25_history:
            raise KeyError(f"Missing required PM2.5 history for lag {h}h at {lag_ts}")
        row[f"pm2_5_lag_{h}h"] = float(pm25_history[lag_ts])

    for w in rolling_windows:
        vals = [
            float(pm25_history[timestamp - pd.Timedelta(hours=step)])
            for step in range(1, w + 1)
        ]
        row[f"pm2_5_roll_mean_{w}h"] = float(np.mean(vals))

    return row


FEATURE_LABELS_TH: dict[str, dict[str, str]] = {
    "boundary_layer_height": {
        "high": "เพดานอากาศยกตัวสูง ช่วยระบายฝุ่นได้ดี",
        "low": "เพดานอากาศต่ำ (ฝาชีครอบ) ทำให้ฝุ่นสะสมใกล้พื้นดิน",
    },
    "wind_speed_10m": {
        "high": "ลมแรงขึ้น ช่วยพัดพากระจายฝุ่นออกจากพื้นที่",
        "low": "ลมนิ่งหรือลมอ่อน ทำให้อากาศไม่ถ่ายเท",
    },
    "wind_u": {
        "high": "ทิศทางลมตะวันตก–ตะวันออกเปลี่ยนไป",
        "low": "กระแสลมพัดพาฝุ่นในแนวตะวันออก–ตะวันตก",
    },
    "wind_v": {
        "high": "กระแสลมพัดจากทางใต้ (ลมทะเลช่วยพัดฝุ่น)",
        "low": "กระแสลมพัดจากทางเหนือ พาฝุ่นสะสมเข้ามา",
    },
    "temperature_2m": {
        "high": "อุณหภูมิสูงขึ้น ช่วยให้มวลอากาศลอยตัวได้ดี",
        "low": "อากาศเย็นลง ทำให้ชั้นอากาศนิ่งและฝุ่นจมตัว",
    },
    "relative_humidity_2m": {
        "high": "ความชื้นสูง เอื้อต่อการเกาะตัวของละอองฝุ่น",
        "low": "ความชื้นต่ำ อากาศแห้งกว่าปกติ",
    },
    "pm2_5_lag_1h": {
        "high": "ค่าฝุ่นสะสมสูงต่อเนื่องจากชั่วโมงที่ผ่านมา",
        "low": "ค่าฝุ่นชั่วโมงล่าสุดอยู่ในระดับต่ำ",
    },
    "pm2_5_lag_3h": {
        "high": "แนวโน้มฝุ่นสะสมสูงจาก 3 ชั่วโมงก่อน",
        "low": "แนวโน้มฝุ่นลดลงจาก 3 ชั่วโมงก่อน",
    },
    "pm2_5_lag_6h": {
        "high": "ค่าฝุ่นสะสมสูงจาก 6 ชั่วโมงก่อน",
        "low": "ค่าฝุ่นอยู่ในระดับต่ำช่วง 6 ชั่วโมงก่อน",
    },
    "pm2_5_lag_12h": {
        "high": "ค่าฝุ่นฐานสูงจาก 12 ชั่วโมงก่อน",
        "low": "ค่าฝุ่นฐานต่ำจาก 12 ชั่วโมงก่อน",
    },
    "pm2_5_lag_24h": {
        "high": "ค่าฝุ่นช่วงเวลาเดียวกันของเมื่อวานสูง",
        "low": "ค่าฝุ่นช่วงเวลาเดียวกันของเมื่อวานต่ำ",
    },
    "pm2_5_roll_mean_6h": {
        "high": "ค่าฝุ่นเฉลี่ยสะสม 6 ชม. ล่าสุดยังอยู่ในระดับสูง",
        "low": "ค่าฝุ่นเฉลี่ยสะสม 6 ชม. ล่าสุดอยู่ในระดับต่ำ",
    },
    "pm2_5_roll_mean_24h": {
        "high": "ค่าฝุ่นเฉลี่ยสะสม 24 ชม. ล่าสุดสูง",
        "low": "ค่าฝุ่นเฉลี่ยสะสม 24 ชม. ล่าสุดต่ำ",
    },
    "hour_sin": {
        "high": "ช่วงเวลาของวัน (กิจกรรม/จราจรและแสงแดด)",
        "low": "ช่วงเวลาของวัน (กิจกรรม/จราจรและแสงแดด)",
    },
    "hour_cos": {
        "high": "ช่วงกลางคืน–เช้ามืด อากาศมักเย็นและนิ่ง",
        "low": "ช่วงกลางวัน อากาศร้อนขึ้นช่วยระบายฝุ่น",
    },
    "month_sin": {
        "high": "ปัจจัยฤดูกาลที่มีผลต่อปริมาณฝุ่น",
        "low": "ปัจจัยฤดูกาลที่มีผลต่อปริมาณฝุ่น",
    },
    "month_cos": {
        "high": "ฤดูหนาว/ลมมรสุมตะวันออกเฉียงเหนือ",
        "low": "ฤดูร้อน/ฤดูฝนช่วยชะล้างฝุ่น",
    },
}

FEATURE_SHORT_NAME_TH: dict[str, str] = {
    "boundary_layer_height": "เพดานอากาศ",
    "wind_speed_10m": "ความเร็วลม",
    "wind_u": "ลมแนวตะวันออก–ตะวันตก",
    "wind_v": "ลมแนวเหนือ–ใต้",
    "temperature_2m": "อุณหภูมิ",
    "relative_humidity_2m": "ความชื้นสัมพัทธ์",
    "pm2_5_lag_1h": "ฝุ่นสะสม (1 ชม. ก่อน)",
    "pm2_5_lag_3h": "ฝุ่นสะสม (3 ชม. ก่อน)",
    "pm2_5_lag_6h": "ฝุ่นสะสม (6 ชม. ก่อน)",
    "pm2_5_lag_12h": "ฝุ่นสะสม (12 ชม. ก่อน)",
    "pm2_5_lag_24h": "ฝุ่นสะสม (24 ชม. ก่อน)",
    "pm2_5_roll_mean_6h": "ค่าเฉลี่ยฝุ่น 6 ชม.",
    "pm2_5_roll_mean_24h": "ค่าเฉลี่ยฝุ่น 24 ชม.",
    "hour_sin": "ช่วงเวลาของวัน",
    "hour_cos": "รอบกลางวัน–กลางคืน",
    "month_sin": "ปัจจัยฤดูกาล",
    "month_cos": "รอบฤดูกาล",
}
