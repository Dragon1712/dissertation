"""Weather-distance and population-transfer utilities for dynamic experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .environment import WeatherField
from .optimization import RouteSpeedIndividual, RouteSpeedProblem


_FEATURE_NAMES = (
    "wind_speed",
    "wind_direction",
    "wave_height",
    "current_speed",
    "current_direction",
)
_DIRECTION_FEATURES = {1, 4}


def _as_fields(fields: Sequence[WeatherField]) -> tuple[WeatherField, ...]:
    result = tuple(fields)
    if not result:
        raise ValueError("at least one weather field is required")
    return result


def _validate_pair(
    source: Sequence[WeatherField], target: Sequence[WeatherField]
) -> tuple[tuple[WeatherField, ...], tuple[WeatherField, ...]]:
    source_fields = _as_fields(source)
    target_fields = _as_fields(target)
    if len(source_fields) != len(target_fields):
        raise ValueError("source and target need the same scenario count")
    for source_field, target_field in zip(source_fields, target_fields):
        if not np.array_equal(source_field.x, target_field.x):
            raise ValueError("source and target need the same x coordinates")
        if not np.array_equal(source_field.y, target_field.y):
            raise ValueError("source and target need the same y coordinates")
        if not np.array_equal(source_field.times, target_field.times):
            raise ValueError("source and target need the same time coordinates")
    return source_fields, target_fields


def _feature_arrays(field: WeatherField) -> tuple[np.ndarray, ...]:
    return (
        field.wind_speed,
        field.wind_direction,
        field.wave_height,
        field.current_speed,
        field.current_direction,
    )


def _feature_scales(
    source: Sequence[WeatherField], target: Sequence[WeatherField]
) -> np.ndarray:
    scales = []
    for feature_index in range(len(_FEATURE_NAMES)):
        values = np.concatenate(
            [
                np.asarray(_feature_arrays(field)[feature_index], dtype=float).ravel()
                for field in (*source, *target)
            ]
        )
        finite = values[np.isfinite(values)]
        scale = float(np.ptp(finite)) if finite.size else 1.0
        scales.append(max(scale, 1e-9))
    return np.asarray(scales, dtype=float)


def _difference(first: float, second: float, feature_index: int) -> float:
    difference = abs(float(first) - float(second))
    if feature_index in _DIRECTION_FEATURES:
        difference = min(difference, 2.0 * np.pi - difference)
    return difference


def global_weather_distance(
    source: Sequence[WeatherField], target: Sequence[WeatherField]
) -> float:
    """Return a normalized RMSE over all paired scenarios, times and grid cells."""

    source_fields, target_fields = _validate_pair(source, target)
    scales = _feature_scales(source_fields, target_fields)
    squared_errors = []
    for source_field, target_field in zip(source_fields, target_fields):
        for feature_index, (source_array, target_array) in enumerate(
            zip(_feature_arrays(source_field), _feature_arrays(target_field))
        ):
            if feature_index in _DIRECTION_FEATURES:
                difference = np.mod(
                    np.asarray(source_array) - np.asarray(target_array) + np.pi,
                    2.0 * np.pi,
                ) - np.pi
                normalized = difference / np.pi
            else:
                normalized = (np.asarray(source_array) - target_array) / scales[
                    feature_index
                ]
            squared_errors.append(np.square(normalized).ravel())
    return float(np.sqrt(np.mean(np.concatenate(squared_errors))))


def decision_related_weather_distance(
    source: Sequence[WeatherField],
    target: Sequence[WeatherField],
    route: Sequence[tuple[float, float]],
    sample_times: Sequence[float],
    weights: Sequence[float] | None = None,
) -> float:
    """Measure weather changes at the route-time points used by a decision."""

    source_fields, target_fields = _validate_pair(source, target)
    if len(route) != len(sample_times):
        raise ValueError("route and sample_times must have the same length")
    if len(route) < 1:
        raise ValueError("route needs at least one point")
    if weights is None:
        point_weights = np.ones(len(route), dtype=float)
    else:
        point_weights = np.asarray(weights, dtype=float)
        if point_weights.shape != (len(route),) or np.any(point_weights < 0.0):
            raise ValueError("weights must be non-negative and match route length")
    if not np.any(point_weights > 0.0):
        raise ValueError("at least one decision point needs a positive weight")
    point_weights = point_weights / np.sum(point_weights)
    scales = _feature_scales(source_fields, target_fields)
    squared_errors = []
    for source_field, target_field in zip(source_fields, target_fields):
        for point, time, point_weight in zip(route, sample_times, point_weights):
            source_state = source_field.sample(point[0], point[1], float(time))
            target_state = target_field.sample(point[0], point[1], float(time))
            source_values = (
                source_state.wind_speed,
                source_state.wind_direction,
                source_state.wave_height,
                source_state.current_speed,
                source_state.current_direction,
            )
            target_values = (
                target_state.wind_speed,
                target_state.wind_direction,
                target_state.wave_height,
                target_state.current_speed,
                target_state.current_direction,
            )
            for feature_index, (first, second) in enumerate(
                zip(source_values, target_values)
            ):
                difference = _difference(first, second, feature_index)
                denominator = np.pi if feature_index in _DIRECTION_FEATURES else scales[
                    feature_index
                ]
                squared_errors.append(point_weight * (difference / denominator) ** 2)
    return float(np.sqrt(np.mean(squared_errors)))


def _average_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    position = 0
    while position < len(values):
        end = position + 1
        while end < len(values) and values[order[end]] == values[order[position]]:
            end += 1
        ranks[order[position:end]] = (position + 1 + end) / 2.0
        position = end
    return ranks


def spearman_rank_correlation(first: Sequence[float], second: Sequence[float]) -> float:
    """Return Spearman's rho with average ranks for ties."""

    first_array = np.asarray(first, dtype=float)
    second_array = np.asarray(second, dtype=float)
    if first_array.shape != second_array.shape or first_array.ndim != 1:
        raise ValueError("correlation inputs must be one-dimensional and equally sized")
    if len(first_array) < 2:
        return 0.0
    if not np.all(np.isfinite(first_array)) or not np.all(np.isfinite(second_array)):
        raise ValueError("correlation inputs must be finite")
    first_ranks = _average_rank(first_array)
    second_ranks = _average_rank(second_array)
    first_centered = first_ranks - np.mean(first_ranks)
    second_centered = second_ranks - np.mean(second_ranks)
    denominator = np.linalg.norm(first_centered) * np.linalg.norm(second_centered)
    if denominator == 0.0:
        return 0.0
    return float(np.dot(first_centered, second_centered) / denominator)


def migrate_population(
    source_population: Sequence[RouteSpeedIndividual],
    target_problem: RouteSpeedProblem,
    population_size: int,
    seed: int,
) -> list[RouteSpeedIndividual]:
    """Clone and re-evaluate source individuals, then randomly fill the target population."""

    if population_size < 1:
        raise ValueError("population_size must be positive")
    rng = np.random.default_rng(seed)
    migrated = [
        target_problem.evaluate(individual.clone())
        for individual in source_population[:population_size]
    ]
    while len(migrated) < population_size:
        migrated.append(target_problem.evaluate(target_problem.random_individual(rng)))
    return migrated
