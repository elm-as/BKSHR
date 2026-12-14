"""Static 300 DPI figures: validation gap, hourly profiles by rider type, and weather response."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.bkshr_config import MODEL_NAMES, PlotThemeConfig
from src.core.bkshr_contracts import BkshrEvaluationReport
from src.evaluation.demand_evaluation import RIDER_TYPES

FIGURE_FILES: tuple[str, ...] = ("bkshr_validation_gap.png", "bkshr_hourly_profiles.png", "bkshr_weather_response.png")


def _style_axis(axis, theme: PlotThemeConfig) -> None:
    """Shared axis styling."""
    axis.set_facecolor(theme.surface_bg)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_validation_gap(report: BkshrEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """RMSLE on total demand per model, shuffled K-fold vs forward monthly refits."""
    table = report.metrics_df[report.metrics_df["target"] == "cnt"]
    pivot = table.pivot(index="model", columns="scheme", values="rmsle").sort_values("Forward monthly refits", ascending=False)
    fig, axis = plt.subplots(figsize=(10, 5), facecolor=theme.page_bg)
    positions = range(len(pivot))
    for offset, (scheme, color) in zip((-0.2, 0.2), (("Shuffled 5-fold", theme.slate), ("Forward monthly refits", theme.teal))):
        bars = axis.barh([p + offset for p in positions], pivot[scheme], height=0.38, color=color, label=scheme)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axis.set_yticks(list(positions), pivot.index)
    axis.set_xlabel("RMSLE on total hourly rentals, July-December 2012 (lower is better)")
    axis.set_title("Same hours, two validation protocols", loc="left", fontweight="bold", color=theme.navy)
    axis.set_xlim(0, float(pivot.to_numpy().max()) * 1.45)
    axis.legend(frameon=False, loc="lower right")
    _style_axis(axis, theme)
    return fig


def plot_hourly_profiles(report: BkshrEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Mean rentals per hour for casual and registered riders, working days vs other days."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor=theme.page_bg, sharey=True)
    colors = {"Working day": theme.navy, "Weekend or holiday": theme.amber}
    for axis, rider in zip(axes, RIDER_TYPES):
        for day_type, group in report.profile_df.groupby("day_type"):
            axis.plot(group["hr"], group[rider], color=colors[day_type], linewidth=2.2, label=day_type)
        axis.set_title(f"{rider.capitalize()} riders", loc="left", fontweight="bold", color=theme.navy)
        axis.set_xlabel("Hour of day")
        axis.set_xticks(range(0, 24, 3))
        _style_axis(axis, theme)
    axes[0].set_ylabel("Mean rentals per hour")
    axes[0].legend(frameon=False)
    return fig


def plot_weather_response(report: BkshrEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Simulated demand vs temperature and vs weather type, per rider type."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor=theme.page_bg)
    colors = {"casual": theme.amber, "registered": theme.navy}
    for rider, group in report.temperature_df.groupby("rider"):
        axes[0].plot(group["temp_c"], group["relative_pct"], color=colors[rider], linewidth=2.2, label=rider)
    axes[0].set_xlabel("Temperature applied to every hour (°C)")
    axes[0].set_ylabel("Mean forecast, % of its peak")
    axes[0].set_title("Temperature response", loc="left", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False)
    pivot = report.weather_df.pivot(index="weather", columns="rider", values="relative_pct").loc[list(dict.fromkeys(report.weather_df["weather"]))]
    pivot.plot.bar(ax=axes[1], color=[colors[c] for c in pivot.columns], rot=0, width=0.7)
    axes[1].set_ylabel("Mean forecast, % of clear weather")
    axes[1].set_xlabel("")
    axes[1].set_title("Weather type applied to every hour", loc="left", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False)
    for axis in axes:
        _style_axis(axis, theme)
    return fig


def render_bkshr_figures(report: BkshrEvaluationReport, images_dir: Path, theme: PlotThemeConfig) -> list[Path]:
    """Write the three figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    builders = (plot_validation_gap, plot_hourly_profiles, plot_weather_response)
    paths = []
    for name, builder in zip(FIGURE_FILES, builders):
        fig = builder(report, theme)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=theme.dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths


__all__ = ["FIGURE_FILES", "MODEL_NAMES", "render_bkshr_figures"]
