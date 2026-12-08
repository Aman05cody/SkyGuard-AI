"""Download and validate hourly Kolkata weather data (local IST timestamps)."""
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DATA_DIR = Path(__file__).resolve().parent
URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2023-01-01", "2025-12-31"
FIELDS = {
    "temperature_2m": "temperature_c",
    "surface_pressure": "pressure_hpa",
    "relative_humidity_2m": "humidity_pct",
}
COLUMNS = ["timestamp", *FIELDS.values()]


def validate_data(df):
    expected = pd.date_range(START, END + " 23:00", freq="h")
    if list(df.columns) != COLUMNS:
        raise ValueError("Unexpected CSV columns")
    actual = pd.DatetimeIndex(pd.to_datetime(df["timestamp"], errors="raise"))
    if not actual.equals(expected):
        raise ValueError("Expected a complete, ordered hourly IST timeline")
    numeric = df[list(FIELDS.values())].apply(pd.to_numeric, errors="raise")
    if numeric.isna().any().any():
        raise ValueError("Historical values missing; no silent imputation performed")
    if not numeric["humidity_pct"].between(0, 100).all():
        raise ValueError("Invalid relative humidity in historical data")
    if not numeric["pressure_hpa"].between(850, 1080).all():
        raise ValueError("Unexpected surface pressure for Kolkata")
    if not numeric["temperature_c"].between(-50, 60).all():
        raise ValueError("Unexpected temperature for Kolkata")
    return df.assign(timestamp=actual, **{c: numeric[c].astype(float) for c in numeric})


def download_data():
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    frames = []
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for year in (2023, 2024, 2025):
            params = {
                "latitude": 22.57, "longitude": 88.36,
                "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
                "hourly": ",".join(FIELDS), "timezone": "Asia/Kolkata",
                "temperature_unit": "celsius", "models": "era5",
            }
            response = session.get(URL, params=params, timeout=(10, 90))
            response.raise_for_status()
            payload = response.json()
            if payload.get("error"):
                raise RuntimeError(payload.get("reason", "Archive API error"))
            if payload.get("utc_offset_seconds") != 19800:
                raise ValueError("Unexpected timezone offset")
            units = payload["hourly_units"]
            if [units[k] for k in FIELDS] != ["°C", "hPa", "%"]:
                raise ValueError(f"Unexpected API units: {units}")
            hourly = payload["hourly"]
            frames.append(pd.DataFrame({"timestamp": hourly["time"], **{v: hourly[k] for k, v in FIELDS.items()}}))
            print(f"Downloaded {year}: {len(frames[-1]):,} rows")
    df = validate_data(pd.concat(frames, ignore_index=True))
    path = DATA_DIR / "kolkata_aws.csv"
    df.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Saved {len(df):,} rows to {path}")
    return df


if __name__ == "__main__":
    download_data()
