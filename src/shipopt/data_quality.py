"""Validation reports for weather data before optimization experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .environment import GridMap, WeatherField


@dataclass(frozen=True)
class WeatherDataFeasibilityReport:
    feasible: bool
    missing_fraction: float
    non_finite_count: int
    negative_value_count: int
    issues: tuple[str, ...]


def check_weather_data_feasibility(
    fields: Sequence[WeatherField], grid: GridMap | None = None
) -> WeatherDataFeasibilityReport:
    """Check dimensions, coordinates, finite values, ranges and grid coverage."""

    issues: list[str] = []
    weather_fields = tuple(fields)
    if not weather_fields:
        return WeatherDataFeasibilityReport(False, 1.0, 0, 0, ("no weather fields",))

    non_finite_count = 0
    negative_value_count = 0
    total_value_count = 0
    for index, field in enumerate(weather_fields):
        if len(field.x) < 2 or len(field.y) < 2 or len(field.times) < 1:
            issues.append(f"field {index} has insufficient coordinates")
        for name, axis in (("x", field.x), ("y", field.y), ("times", field.times)):
            values = np.asarray(axis, dtype=float)
            if not np.all(np.isfinite(values)):
                issues.append(f"field {index} {name} has non-finite coordinates")
            if len(values) > 1 and not np.all(np.diff(values) > 0.0):
                issues.append(f"field {index} {name} is not strictly increasing")
        expected = (len(field.times), len(field.y), len(field.x))
        for name, values in (
            ("wind_speed", field.wind_speed),
            ("wind_direction", field.wind_direction),
            ("wave_height", field.wave_height),
            ("current_speed", field.current_speed),
            ("current_direction", field.current_direction),
        ):
            array = np.asarray(values, dtype=float)
            if array.shape != expected:
                issues.append(f"field {index} {name} has shape {array.shape}, expected {expected}")
            total_value_count += array.size
            finite_mask = np.isfinite(array)
            non_finite_count += int(np.size(array) - np.count_nonzero(finite_mask))
            if not np.all(finite_mask):
                issues.append(f"field {index} {name} has non-finite values")
            if name in {"wind_speed", "wave_height", "current_speed"}:
                negative_count = int(np.count_nonzero(array[finite_mask] < 0.0))
                negative_value_count += negative_count
                if negative_count:
                    issues.append(f"field {index} {name} has negative values")
        if grid is not None:
            if grid.x[0] < field.x[0] or grid.x[-1] > field.x[-1]:
                issues.append(f"field {index} does not cover grid x range")
            if grid.y[0] < field.y[0] or grid.y[-1] > field.y[-1]:
                issues.append(f"field {index} does not cover grid y range")

    missing_fraction = (
        float(non_finite_count / total_value_count) if total_value_count else 1.0
    )
    return WeatherDataFeasibilityReport(
        feasible=not issues,
        missing_fraction=missing_fraction,
        non_finite_count=non_finite_count,
        negative_value_count=negative_value_count,
        issues=tuple(dict.fromkeys(issues)),
    )
