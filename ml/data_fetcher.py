from __future__ import annotations

import time
from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests

AQ_API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

AQ_HOURLY_VARS = ["pm2_5", "pm10"]
WEATHER_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "precipitation",
    "surface_pressure",
]


def _get_json_with_retry(
    url: str,
    params: dict[str, Any],
    timeout: int = 30,
    max_retries: int = 4,
    backoff_seconds: float = 2.0,
) -> dict[str, Any]:
    last_err: Exception | None = None
    headers = {"User-Agent": "pm25-forecast-bansaen/1.0"}
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries:
                wait = backoff_seconds * (2 ** (attempt - 1))
                print(
                    f"[warn] Request failed (attempt {attempt}/{max_retries}) for {url}: {exc}. "
                    f"Retrying in {wait:.1f}s..."
                )
                time.sleep(wait)
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts: {last_err}") from last_err


def _hourly_json_to_df(payload: dict[str, Any], columns: list[str]) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise ValueError("Open-Meteo response missing 'hourly.time'")

    data: dict[str, Any] = {"time": pd.to_datetime(hourly["time"])}
    for col in columns:
        if col not in hourly:
            raise ValueError(f"Open-Meteo response missing expected variable '{col}'")
        data[col] = pd.to_numeric(hourly[col], errors="coerce")

    df = pd.DataFrame(data).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def fetch_training_data(
    latitude: float,
    longitude: float,
    timezone: str = "Asia/Bangkok",
    days: int = 365,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Fetch 1 year (default 365 days) of hourly Air Quality + Weather data and merge by timestamp."""
    if end_date is None:
        # Use yesterday in local timezone to avoid incomplete current-day hours
        now_local = pd.Timestamp.now(tz=timezone)
        end_date = now_local.date() - timedelta(days=1)
    start_date = end_date - timedelta(days=days - 1)

    print(
        f"[info] Fetching {days} days of historical data "
        f"({start_date} to {end_date}) for ({latitude}, {longitude}) [{timezone}]..."
    )

    aq_params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(AQ_HOURLY_VARS),
        "timezone": timezone,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
    }
    aq_payload = _get_json_with_retry(AQ_API_URL, aq_params, timeout=45)
    aq_df = _hourly_json_to_df(aq_payload, AQ_HOURLY_VARS)

    weather_params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(WEATHER_HOURLY_VARS),
        "timezone": timezone,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
    }
    try:
        wx_payload = _get_json_with_retry(
            WEATHER_HISTORICAL_FORECAST_URL, weather_params, timeout=45, max_retries=3
        )
        wx_source = "historical-forecast-api"
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] historical-forecast-api failed ({exc}); falling back to archive-api...")
        wx_payload = _get_json_with_retry(
            WEATHER_ARCHIVE_URL, weather_params, timeout=45, max_retries=3
        )
        wx_source = "archive-api"

    wx_df = _hourly_json_to_df(wx_payload, WEATHER_HOURLY_VARS)
    merged = aq_df.join(wx_df, how="inner").sort_index()
    print(
        f"[info] Merged training dataset: {len(merged)} hourly rows "
        f"({merged.index.min()} .. {merged.index.max()}) [weather source: {wx_source}]"
    )
    return merged


def fetch_forecast_data(
    latitude: float,
    longitude: float,
    timezone: str = "Asia/Bangkok",
    past_days: int = 3,
    forecast_days: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch recent observed AQ + Weather and upcoming Weather forecast."""
    print(
        f"[info] Fetching recent ({past_days}d) + forecast ({forecast_days}d) data "
        f"for ({latitude}, {longitude}) [{timezone}]..."
    )

    aq_params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(AQ_HOURLY_VARS),
        "timezone": timezone,
        "past_days": past_days,
        "forecast_days": forecast_days,
    }
    wx_params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(WEATHER_HOURLY_VARS),
        "timezone": timezone,
        "past_days": past_days,
        "forecast_days": forecast_days,
    }

    aq_payload = _get_json_with_retry(AQ_API_URL, aq_params, timeout=30)
    wx_payload = _get_json_with_retry(WEATHER_FORECAST_URL, wx_params, timeout=30)

    aq_df = _hourly_json_to_df(aq_payload, AQ_HOURLY_VARS)
    wx_df = _hourly_json_to_df(wx_payload, WEATHER_HOURLY_VARS)
    return aq_df, wx_df
