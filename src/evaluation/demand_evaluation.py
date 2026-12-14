"""Forecast errors per validation scheme, hourly profiles, temperature response, and rain effect by rider type."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.bkshr_config import WEATHER_LABELS, BkshrModelConfig
from src.core.bkshr_contracts import BkshrEvaluationReport, ForecastResults
from src.features.demand_features import feature_columns
from src.modeling.demand_models import LGBM, fit_full_lgbm

SUMMED = "LightGBM Poisson (casual + registered)"
RIDER_TYPES: tuple[str, ...] = ("casual", "registered")


def root_mean_squared_log_error(actual: pd.Series, prediction: pd.Series) -> float:
    """Root mean squared log error."""
    return float(np.sqrt(np.mean((np.log1p(prediction) - np.log1p(actual)) ** 2)))


def add_summed_total(long_df: pd.DataFrame) -> pd.DataFrame:
    """Total demand forecast as the sum of the casual and registered LightGBM forecasts."""
    parts = long_df[(long_df["model"] == LGBM) & long_df["target"].isin(RIDER_TYPES)]
    summed = parts.groupby("timestamp", as_index=False)[["actual", "prediction"]].sum()
    return pd.concat([long_df, summed.assign(target="cnt", model=SUMMED)], ignore_index=True)


def score_predictions(long_df: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """RMSLE, MAE, and mean actual per target and model."""
    grouped = long_df.groupby(["target", "model"])
    table = grouped.apply(lambda g: pd.Series({
        "rmsle": root_mean_squared_log_error(g["actual"], g["prediction"]), "mae": float((g["actual"] - g["prediction"]).abs().mean()),
        "n_hours": len(g),
    }), include_groups=False).reset_index()
    return table.assign(scheme=scheme)


def build_metrics_table(results: ForecastResults) -> pd.DataFrame:
    """Errors on the same July-December 2012 hours under forward refits and shuffled K-fold."""
    forward = add_summed_total(results.forward_df)
    period = set(forward["timestamp"])
    random = add_summed_total(results.random_df[results.random_df["timestamp"].isin(period)])
    return pd.concat([score_predictions(forward, "Forward monthly refits"),
                      score_predictions(random, "Shuffled 5-fold")], ignore_index=True)


def summarize_hourly_profiles(hourly: pd.DataFrame) -> pd.DataFrame:
    """Mean casual and registered rentals per hour, working days vs other days."""
    day_type = np.where(hourly["workingday"] == 1, "Working day", "Weekend or holiday")
    return hourly.assign(day_type=day_type).groupby(["day_type", "hr"], as_index=False)[list(RIDER_TYPES)].mean()


def _scenario_mean(model, features: pd.DataFrame, changes: dict[str, float]) -> float:
    """Mean prediction after overwriting some feature columns."""
    scenario = features.assign(**changes)
    scenario["weathersit"] = scenario["weathersit"].astype(features["weathersit"].dtype)
    return float(model.predict(scenario).mean())


def simulate_weather_response(frame: pd.DataFrame, config: BkshrModelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean forecast for the forward period if every hour had a given temperature or weather type."""
    period = frame[frame["timestamp"] >= pd.Timestamp(config.forward_start)]
    temps, weather = [], []
    for rider in RIDER_TYPES:
        model = fit_full_lgbm(frame, rider, config)
        features = period[feature_columns(rider)]
        gap = features["feels_like_c"] - features["temp_c"]
        temps += [{"rider": rider, "temp_c": t, "mean_rentals": _scenario_mean(model, features, {"temp_c": t, "feels_like_c": t + gap})}
                  for t in range(0, 37, 2)]
        weather += [{"rider": rider, "weather": label, "mean_rentals": _scenario_mean(model, features, {"weathersit": code})}
                    for code, label in WEATHER_LABELS.items()]
    return _relative(pd.DataFrame(temps), "max"), _relative(pd.DataFrame(weather), "first")


def _relative(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Add each rider's demand relative to its maximum or to its first row."""
    base = table.groupby("rider")["mean_rentals"].transform(reference)
    return table.assign(relative_pct=100 * table["mean_rentals"] / base)


def build_bkshr_evaluation_report(frame: pd.DataFrame, results: ForecastResults, config: BkshrModelConfig) -> BkshrEvaluationReport:
    """Metrics, profiles, and what-if weather response."""
    temperature, weather = simulate_weather_response(frame, config)
    return BkshrEvaluationReport(metrics_df=build_metrics_table(results), profile_df=summarize_hourly_profiles(frame),
                                 temperature_df=temperature, weather_df=weather)
