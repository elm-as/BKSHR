"""Unit tests for BKSHR ingestion audit, lag construction, split protocols, and scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.bkshr_config import BkshrModelConfig
from src.core.bkshr_contracts import BkshrDataError
from src.evaluation.demand_evaluation import add_summed_total, root_mean_squared_log_error
from src.features.demand_features import add_demand_lags, build_demand_frame, build_glm_design, lag_column
from src.ingestion.rental_loader import build_hourly_grid, read_rental_csv, restore_units
from src.modeling.demand_models import LGBM, forward_splits, random_splits

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "hour.csv"


def _raw(n_days: int = 30) -> pd.DataFrame:
    """Synthetic hourly file with the UCI schema."""
    rng = np.random.default_rng(0)
    stamps = pd.date_range("2012-05-01", periods=24 * n_days, freq="h")
    casual, registered = rng.integers(0, 50, len(stamps)), rng.integers(0, 300, len(stamps))
    return pd.DataFrame({
        "instant": np.arange(1, len(stamps) + 1), "dteday": stamps.strftime("%Y-%m-%d"), "season": 2, "yr": 1,
        "mnth": stamps.month, "hr": stamps.hour, "holiday": 0, "weekday": stamps.weekday, "workingday": (stamps.weekday < 5).astype(int),
        "weathersit": rng.integers(1, 5, len(stamps)), "temp": rng.uniform(0, 1, len(stamps)), "atemp": rng.uniform(0, 1, len(stamps)),
        "hum": rng.uniform(0.2, 1, len(stamps)), "windspeed": rng.uniform(0, 1, len(stamps)),
        "casual": casual, "registered": registered, "cnt": casual + registered,
    })


def test_missing_file_raises() -> None:
    with pytest.raises(BkshrDataError):
        read_rental_csv(Path("does_not_exist.csv"))


def test_units_restored_and_heavy_rain_merged() -> None:
    restored = restore_units(_raw())
    assert restored["weathersit"].max() == 3
    assert restored["temp_c"].max() <= 41.0
    assert "temp" not in restored.columns


def test_grid_keeps_missing_hours_missing_and_lags_respect_gaps() -> None:
    restored = restore_units(_raw()).drop(index=[30, 31])
    grid = build_hourly_grid(restored)
    assert len(grid) == 24 * 30 and grid["cnt"].isna().sum() == 2
    lagged = add_demand_lags(grid)
    assert lagged.loc[30 + 24, lag_column("cnt", 24)] != lagged.loc[30 + 24, lag_column("cnt", 24)]


def test_demand_frame_has_week_lag_everywhere() -> None:
    frame = build_demand_frame(build_hourly_grid(restore_units(_raw())))
    assert frame[lag_column("cnt", 168)].notna().all()
    assert not build_glm_design(frame, "cnt").isna().any().any()


def test_forward_splits_never_train_on_future() -> None:
    frame = build_demand_frame(build_hourly_grid(restore_units(_raw(60))))
    config = BkshrModelConfig(forward_start="2012-06-01", forward_end="2012-07-01")
    for train, test in forward_splits(frame, config):
        assert frame.loc[train, "timestamp"].max() < frame.loc[test, "timestamp"].min()


def test_random_splits_partition_rows() -> None:
    frame = pd.DataFrame({"x": range(100)})
    tests = np.vstack([test for _, test in random_splits(frame, BkshrModelConfig())])
    assert (tests.sum(axis=0) == 1).all()


def test_rmsle_and_summed_total() -> None:
    assert root_mean_squared_log_error(pd.Series([0.0, 9.0]), pd.Series([0.0, 9.0])) == 0.0
    stamp = pd.Timestamp("2012-07-01")
    long_df = pd.DataFrame({"timestamp": [stamp, stamp], "target": ["casual", "registered"], "model": [LGBM, LGBM],
                            "actual": [2.0, 3.0], "prediction": [1.0, 4.0]})
    summed = add_summed_total(long_df).iloc[-1]
    assert summed["target"] == "cnt" and summed["actual"] == 5.0 and summed["prediction"] == 5.0


@pytest.mark.skipif(not RAW.exists(), reason="raw file not present")
def test_real_file_schema() -> None:
    assert len(read_rental_csv(RAW)) == 17379
