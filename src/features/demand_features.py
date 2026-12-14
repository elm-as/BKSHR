"""Day-ahead demand features: calendar, weather, and same-hour lags taken from the full hourly grid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.bkshr_config import CALENDAR, LAGS_HOURS, TARGETS, WEATHER


def lag_column(target: str, hours: int) -> str:
    """Name of a lagged demand column."""
    return f"{target}_lag_{hours}h"


def add_demand_lags(grid: pd.DataFrame) -> pd.DataFrame:
    """Demand 24 h and 168 h earlier, read on the full grid so that missing hours stay missing."""
    ordered = grid.sort_values("timestamp").reset_index(drop=True)
    lags = {lag_column(t, h): ordered[t].shift(h) for t in TARGETS for h in LAGS_HOURS}
    return ordered.assign(**lags)


def build_demand_frame(grid: pd.DataFrame) -> pd.DataFrame:
    """Observed hours with calendar, weather, and lag features; rows without a 168 h lag are dropped."""
    lagged = add_demand_lags(grid)
    observed = lagged[lagged["cnt"].notna()]
    usable = observed[observed[lag_column("cnt", 168)].notna()]
    return usable.reset_index(drop=True)


def feature_columns(target: str) -> list[str]:
    """Calendar, weather, and the target's own lags."""
    return [*CALENDAR, *WEATHER, *(lag_column(target, h) for h in LAGS_HOURS)]


def build_glm_design(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """One-hot hour x working-day, weekday, month, and weather, plus scaled numerics and log lags."""
    hour_day = frame["hr"].astype(str) + "_" + frame["workingday"].astype(str)
    dummies = pd.get_dummies(
        pd.DataFrame({"hour_day": hour_day, "weekday": frame["weekday"], "mnth": frame["mnth"],
                      "weathersit": frame["weathersit"]}).astype(str),
        dtype=float,
    )
    numeric = pd.DataFrame({
        "yr": frame["yr"], "holiday": frame["holiday"],
        "temp": frame["temp_c"] / 10, "temp_sq": (frame["temp_c"] / 10) ** 2,
        "humidity": frame["humidity_pct"].fillna(frame["humidity_pct"].median()) / 100,
        "wind": frame["wind_kmh"] / 10,
    })
    # The 168 h lag is always present (rows without it are dropped); it stands in for a missing 24 h lag.
    week_lag = frame[lag_column(target, 168)]
    lags = {f"log_{h}h": np.log1p(frame[lag_column(target, h)].fillna(week_lag)) for h in LAGS_HOURS}
    return pd.concat([dummies, numeric.assign(**lags)], axis=1)
