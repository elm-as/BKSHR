"""Immutable domain contracts and custom exception for BKSHR."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class BkshrDataError(ValueError):
    """Raised when the hourly rental file is missing or fails schema checks."""


@dataclass(frozen=True)
class RentalRecords:
    """Hourly rentals in physical units, the full hourly grid, and the audit table."""

    hourly: pd.DataFrame
    grid: pd.DataFrame
    audit_df: pd.DataFrame


@dataclass(frozen=True)
class ForecastResults:
    """Out-of-sample predictions per validation scheme, model, and target."""

    forward_df: pd.DataFrame
    random_df: pd.DataFrame


@dataclass(frozen=True)
class BkshrEvaluationReport:
    """Error table, hourly profiles, temperature response, and rain effect."""

    metrics_df: pd.DataFrame
    profile_df: pd.DataFrame
    temperature_df: pd.DataFrame
    weather_df: pd.DataFrame
