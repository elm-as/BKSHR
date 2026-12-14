"""End-to-end CLI orchestrator for BKSHR: rental audit, day-ahead demand forecasts, validation gap, and weather response."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.bkshr_config import BkshrPipelineConfig
from src.core.bkshr_contracts import BkshrEvaluationReport
from src.evaluation.demand_evaluation import SUMMED, build_bkshr_evaluation_report
from src.features.demand_features import build_demand_frame
from src.ingestion.rental_loader import load_rental_records
from src.modeling.demand_models import GLM, LGBM, NAIVE, run_forecasts
from src.visualization.bkshr_static_figures import FIGURE_FILES, render_bkshr_figures


def _metric(report: BkshrEvaluationReport, key: tuple[str, str, str]) -> float:
    """One RMSLE value from (scheme, target, model)."""
    scheme, target, model = key
    table = report.metrics_df
    row = table[(table["scheme"] == scheme) & (table["target"] == target) & (table["model"] == model)]
    return round(float(row["rmsle"].iloc[0]), 4)


def _primary_kpis(report: BkshrEvaluationReport) -> dict[str, float]:
    """Headline numbers quoted in the README and the hub."""
    forward, shuffled = "Forward monthly refits", "Shuffled 5-fold"
    weather = report.weather_df.set_index(["rider", "weather"])["relative_pct"]
    temps = report.temperature_df.set_index(["rider", "temp_c"])["relative_pct"]
    return {
        "naive_rmsle_forward": _metric(report, (forward, "cnt", NAIVE)),
        "glm_rmsle_forward": _metric(report, (forward, "cnt", GLM)),
        "lgbm_rmsle_forward": _metric(report, (forward, "cnt", LGBM)),
        "lgbm_summed_rmsle_forward": _metric(report, (forward, "cnt", SUMMED)),
        "lgbm_rmsle_shuffled": _metric(report, (shuffled, "cnt", LGBM)),
        "rain_casual_pct": round(float(weather[("casual", "Light rain or snow")]) - 100, 1),
        "rain_registered_pct": round(float(weather[("registered", "Light rain or snow")]) - 100, 1),
        "casual_at_6c_pct_of_peak": round(float(temps[("casual", 6)]), 1),
        "registered_at_6c_pct_of_peak": round(float(temps[("registered", 6)]), 1),
    }


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows with rounded floats."""
    return json.loads(table.round(4).to_json(orient="records", date_format="iso"))


def execute_bkshr_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = BkshrPipelineConfig.create_default(root_dir)
    records = load_rental_records(config.paths.raw_csv_path)
    frame = build_demand_frame(records.grid)
    forecasts = run_forecasts(frame, config.model)
    report = build_bkshr_evaluation_report(frame, forecasts, config.model)
    results = {
        "dataset": {"hours_in_file": len(records.hourly), "hours_modelled": len(frame),
                    "first_hour": str(records.hourly["timestamp"].min()), "last_hour": str(records.hourly["timestamp"].max())},
        "audit": _records(records.audit_df),
        "kpis": _primary_kpis(report),
        "metrics": _records(report.metrics_df),
        "weather": _records(report.weather_df),
        "temperature": _records(report.temperature_df),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_bkshr_figures(report, config.paths.images_dir, config.theme)
    return results


if __name__ == "__main__":
    output = execute_bkshr_pipeline(Path(__file__).parent)
    print(json.dumps({"audit": output["audit"], "kpis": output["kpis"]}, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
