"""Hourly bike rental ingestion: schema checks, unit restoration, hourly-grid gaps, and sensor audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.bkshr_config import RAW_COLUMNS, UNIT_SCALES
from src.core.bkshr_contracts import BkshrDataError, RentalRecords

SOURCE_HINT = "UCI 'Bike Sharing Dataset' (id 275), file hour.csv; see the README for the source."


def read_rental_csv(path: Path) -> pd.DataFrame:
    """Read hour.csv and check its columns."""
    if not path.exists():
        raise BkshrDataError(f"Missing {path.name}. Source: {SOURCE_HINT}")
    frame = pd.read_csv(path)
    if tuple(frame.columns) != RAW_COLUMNS:
        raise BkshrDataError(f"Unexpected columns: {list(frame.columns)}")
    return frame


def restore_units(raw: pd.DataFrame) -> pd.DataFrame:
    """Timestamp, physical weather units, and light rain merged with the 3 heavy-rain hours."""
    frame = raw.copy()
    frame["timestamp"] = pd.to_datetime(frame["dteday"]) + pd.to_timedelta(frame["hr"], unit="h")
    frame["temp_c"] = frame["temp"] * UNIT_SCALES["temp"]
    frame["feels_like_c"] = frame["atemp"] * UNIT_SCALES["atemp"]
    frame["humidity_pct"] = frame["hum"] * UNIT_SCALES["hum"]
    frame["wind_kmh"] = frame["windspeed"] * UNIT_SCALES["windspeed"]
    frame["weathersit"] = frame["weathersit"].clip(upper=3)
    return frame.drop(columns=["instant", "temp", "atemp", "hum", "windspeed"])


def build_hourly_grid(hourly: pd.DataFrame) -> pd.DataFrame:
    """Every hour from first to last record; hours absent from the file have no counts."""
    full = pd.date_range(hourly["timestamp"].min(), hourly["timestamp"].max(), freq="h")
    grid = pd.DataFrame({"timestamp": full})
    return grid.merge(hourly, on="timestamp", how="left")


def audit_rentals(raw: pd.DataFrame, hourly: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Count component mismatches, missing hours, zero-humidity readings, and heavy-rain hours."""
    missing = grid["cnt"].isna()
    missing_days = grid.loc[missing, "timestamp"].dt.date.value_counts()
    zero_humidity_days = hourly.loc[hourly["humidity_pct"] == 0, "dteday"].nunique()
    return pd.DataFrame([
        {"check": "casual + registered != cnt", "count": int((raw["casual"] + raw["registered"] != raw["cnt"]).sum()),
         "action": "none needed"},
        {"check": "Hours absent from the file", "count": int(missing.sum()),
         "action": f"left absent; {int((missing_days >= 6).sum())} days miss 6+ hours (system outages)"},
        {"check": "Humidity recorded as 0 %", "count": int((hourly["humidity_pct"] == 0).sum()),
         "action": f"set to missing ({zero_humidity_days} day with a stuck sensor)"},
        {"check": "Heavy rain (weathersit = 4)", "count": int((raw["weathersit"] == 4).sum()),
         "action": "merged into light rain or snow"},
    ])


def load_rental_records(path: Path) -> RentalRecords:
    """Read, restore units, build the hourly grid, and audit."""
    raw = read_rental_csv(path)
    restored = restore_units(raw)
    grid = build_hourly_grid(restored)
    audit = audit_rentals(raw, restored, grid)
    hourly = restored.assign(humidity_pct=restored["humidity_pct"].mask(restored["humidity_pct"] == 0))
    grid = grid.assign(humidity_pct=grid["humidity_pct"].mask(grid["humidity_pct"] == 0))
    return RentalRecords(hourly=hourly, grid=grid, audit_df=audit)
