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
    "precipitation",
    "surface_pressure",
]

TARGET_WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "boundary_layer_height",
    "precipitation",
    "surface_pressure",
    "ventilation_index",
    "wind_u",
    "wind_v",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

DIFF_FEATURE_COLS = [
    "pm25_diff_1h",
    "pm25_diff_3h",
]


def get_horizon_feature_columns(
    lag_hours: Sequence[int] = (1, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 24),
) -> list[str]:
    """Ordered feature list shared across training, live prediction, and backfill."""
    pm25_state_cols = (
        ["pm2_5_curr"]
        + [f"pm2_5_lag_{h}h" for h in lag_hours]
        + [f"pm2_5_roll_mean_{w}h" for w in rolling_windows]
        + DIFF_FEATURE_COLS
    )
    return TARGET_WEATHER_FEATURES + pm25_state_cols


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


def prepare_base_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare hourly dataframe with causal imputation, physics, wind vectors, and cyclical time."""
    numeric_cols = [TARGET_COL, "pm10"] + WEATHER_COLS
    out = fill_missing_causal(df, numeric_cols)
    out["precipitation"] = out["precipitation"].clip(lower=0.0)
    out["ventilation_index"] = out["wind_speed_10m"] * out["boundary_layer_height"]

    wind_dir_rad = np.deg2rad(out["wind_direction_10m"])
    out["wind_u"] = -out["wind_speed_10m"] * np.sin(wind_dir_rad)
    out["wind_v"] = -out["wind_speed_10m"] * np.cos(wind_dir_rad)

    if not isinstance(out.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex")

    hours = out.index.hour.astype(float)
    months = out.index.month.astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (months - 1.0) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (months - 1.0) / 12.0)
    return out


def build_horizon_dataset(
    base_df: pd.DataFrame,
    horizon: int,
    lag_hours: Sequence[int] = (1, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 24),
    drop_na: bool = True,
) -> pd.DataFrame:
    """Build a strictly leak-free direct multi-horizon dataset indexed by origin time `t`.

    - Weather & cyclical time features are taken from target time `t + horizon` (forecasted at `t`).
    - PM2.5 state features (`pm2_5_curr`, lags, rolling means, diffs) use ONLY observations <= `t`.
    - Target `y_abs = pm2_5(t + horizon)` and `y_delta = pm2_5(t + horizon) - pm2_5(t)`.
    """
    out = pd.DataFrame(index=base_df.index)

    # Target-time weather & cyclical time shifted backward by `horizon` so row `t` sees `t+h`
    for col in TARGET_WEATHER_FEATURES:
        out[col] = base_df[col].shift(-horizon)

    # Origin-time PM2.5 state strictly up to `t`
    pm25 = base_df[TARGET_COL]
    out["pm2_5_curr"] = pm25
    for h in lag_hours:
        out[f"pm2_5_lag_{h}h"] = pm25.shift(h)

    for w in rolling_windows:
        out[f"pm2_5_roll_mean_{w}h"] = pm25.rolling(window=w, min_periods=w).mean()

    out["pm25_diff_1h"] = pm25 - pm25.shift(1)
    out["pm25_diff_3h"] = pm25 - pm25.shift(3)

    # Targets
    out["y_abs"] = pm25.shift(-horizon)
    out["y_delta"] = out["y_abs"] - out["pm2_5_curr"]

    if drop_na:
        feat_cols = get_horizon_feature_columns(lag_hours, rolling_windows)
        out = out.dropna(subset=feat_cols + ["y_abs", "y_delta"])

    return out


def build_horizon_feature_row(
    origin_ts: pd.Timestamp,
    target_ts: pd.Timestamp,
    base_df: pd.DataFrame,
    lag_hours: Sequence[int] = (1, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 24),
) -> dict[str, float]:
    """Compute a single horizon feature row matching `build_horizon_dataset` identically."""
    if target_ts not in base_df.index:
        raise KeyError(f"Missing target weather row at {target_ts}")
    if origin_ts not in base_df.index:
        raise KeyError(f"Missing origin PM2.5 row at {origin_ts}")

    tgt_row = base_df.loc[target_ts]
    pm25_series = base_df[TARGET_COL]

    row: dict[str, float] = {col: float(tgt_row[col]) for col in TARGET_WEATHER_FEATURES}

    pm25_curr = float(pm25_series.loc[origin_ts])
    row["pm2_5_curr"] = pm25_curr

    for h in lag_hours:
        lag_ts = origin_ts - pd.Timedelta(hours=h)
        if lag_ts not in pm25_series.index or pd.isna(pm25_series.loc[lag_ts]):
            raise KeyError(f"Missing PM2.5 lag {h}h at {lag_ts}")
        row[f"pm2_5_lag_{h}h"] = float(pm25_series.loc[lag_ts])

    for w in rolling_windows:
        start_w = origin_ts - pd.Timedelta(hours=w - 1)
        window_vals = pm25_series.loc[start_w:origin_ts]
        if len(window_vals) < w or window_vals.isna().any():
            raise KeyError(f"Incomplete PM2.5 rolling window {w}h ending at {origin_ts}")
        row[f"pm2_5_roll_mean_{w}h"] = float(window_vals.mean())

    t_minus_1 = origin_ts - pd.Timedelta(hours=1)
    t_minus_3 = origin_ts - pd.Timedelta(hours=3)
    row["pm25_diff_1h"] = float(pm25_curr - float(pm25_series.loc[t_minus_1]))
    row["pm25_diff_3h"] = float(pm25_curr - float(pm25_series.loc[t_minus_3]))

    return row


FEATURE_LABELS_TH: dict[str, dict[str, str]] = {
    "ventilation_index": {
        "high": "การระบายอากาศดี (ลมแรง × เพดานอากาศสูง) ช่วยกระจายฝุ่น",
        "low": "การระบายอากาศต่ำ (ลมนิ่งและเพดานอากาศต่ำ) ทำให้ฝุ่นสะสม",
    },
    "precipitation": {
        "high": "มีฝนตก ช่วยชะล้างละอองฝุ่นออกจากบรรยากาศ (Wet Deposition)",
        "low": "ไม่มีฝนตก ฝุ่นไม่ถูกชะล้างออกจากอากาศ",
    },
    "surface_pressure": {
        "high": "ความกดอากาศสูง มวลอากาศเย็นกดทับทำให้ฝุ่นจมตัวใกล้พื้น",
        "low": "ความกดอากาศลดลง อากาศยกตัวและถ่ายเทได้ดีขึ้น",
    },
    "pm25_diff_1h": {
        "high": "แนวโน้มฝุ่นเริ่มขยับเพิ่มขึ้นจากชั่วโมงก่อน",
        "low": "แนวโน้มฝุ่นขยับลดลงจากชั่วโมงก่อน",
    },
    "pm25_diff_3h": {
        "high": "โมเมนตัมฝุ่นขยับขึ้นในช่วง 3 ชั่วโมงที่ผ่านมา",
        "low": "โมเมนตัมฝุ่นขยับลดลงในช่วง 3 ชั่วโมงที่ผ่านมา",
    },
    "boundary_layer_height": {
        "high": "เพดานอากาศยกตัวสูง ช่วยระบายฝุ่นได้ดี",
        "low": "เพดานอากาศต่ำ (ฝาชีครอบ) ทำให้ฝุ่นสะสมใกล้พื้นดิน",
    },
    "wind_speed_10m": {
        "high": "ลมแรงขึ้น ช่วยพัดพากระจายฝุ่นออกจากพื้นที่",
        "low": "ลมนิ่งหรือลมอ่อน ทำให้อากาศไม่ถ่ายเท",
    },
    "wind_u": {
        "high": "ทิศทางลมตะวันตก–ตะวันออกช่วยถ่ายเทอากาศ",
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
    "pm2_5_curr": {
        "high": "ระดับฝุ่นตั้งต้นปัจจุบันสูง ส่งผลต่อระดับฝุ่นในอีก 24 ชม.",
        "low": "ค่าฝุ่นตั้งต้นปัจจุบันต่ำ ทำให้มีแรงเหวี่ยงกลับ (Mean Reversion) เล็กน้อย",
    },
    "pm2_5_lag_1h": {
        "high": "ระดับฝุ่นชั่วโมงล่าสุดส่งผลต่อการปรับตัวในชั่วโมงถัดไป",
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
    "ventilation_index": "ดัชนีการระบายอากาศ (ลม × เพดานอากาศ)",
    "precipitation": "ปริมาณน้ำฝน (ช่วยชะล้างฝุ่น)",
    "surface_pressure": "ความกดอากาศ",
    "pm25_diff_1h": "อัตราการเปลี่ยนแปลงของฝุ่น (1 ชม.)",
    "pm25_diff_3h": "อัตราการเปลี่ยนแปลงของฝุ่น (3 ชม.)",
    "boundary_layer_height": "เพดานอากาศ",
    "wind_speed_10m": "ความเร็วลม",
    "wind_u": "ลมแนวตะวันออก–ตะวันตก",
    "wind_v": "ลมแนวเหนือ–ใต้",
    "temperature_2m": "อุณหภูมิ",
    "relative_humidity_2m": "ความชื้นสัมพัทธ์",
    "pm2_5_curr": "ค่าฝุ่นตั้งต้นปัจจุบัน",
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
