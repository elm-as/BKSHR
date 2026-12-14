"""Frozen configuration dataclasses, column registry, and model names for BKSHR."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RAW_COLUMNS: tuple[str, ...] = (
    "instant", "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit",
    "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
)
# The UCI file stores weather divided by its maximum; these restore physical units.
UNIT_SCALES: dict[str, float] = {"temp": 41.0, "atemp": 50.0, "hum": 100.0, "windspeed": 67.0}
TARGETS: tuple[str, ...] = ("casual", "registered", "cnt")
CALENDAR: tuple[str, ...] = ("hr", "weekday", "workingday", "holiday", "season", "mnth", "yr")
WEATHER: tuple[str, ...] = ("weathersit", "temp_c", "feels_like_c", "humidity_pct", "wind_kmh")
LAGS_HOURS: tuple[int, ...] = (24, 168)
MODEL_NAMES: tuple[str, ...] = ("Seasonal naive (same hour last week)", "Poisson GLM", "LightGBM Poisson")
WEATHER_LABELS: dict[int, str] = {1: "Clear", 2: "Mist or cloudy", 3: "Light rain or snow"}


@dataclass(frozen=True)
class BkshrPathConfig:
    """Filesystem paths for the hourly rental file, artifacts, and figures."""

    project_root: Path
    raw_csv_path: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path


@dataclass(frozen=True)
class BkshrModelConfig:
    """Split dates, cross-validation, and model settings."""

    forward_start: str = "2012-07-01"
    forward_end: str = "2013-01-01"
    n_random_folds: int = 5
    glm_alpha: float = 1e-4
    glm_max_iter: int = 3000
    lgbm_rounds: int = 600
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 20
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Urban-mobility palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class BkshrPipelineConfig:
    """Master immutable configuration for BKSHR."""

    paths: BkshrPathConfig
    model: BkshrModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> BkshrPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = BkshrPathConfig(
            project_root=root,
            raw_csv_path=root / "data" / "raw" / "hour.csv",
            artifacts_dir=artifacts,
            images_dir=root / "images",
            results_json_path=artifacts / "results.json",
        )
        return cls(paths=paths, model=BkshrModelConfig(), theme=PlotThemeConfig())
