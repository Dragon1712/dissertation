from __future__ import annotations

import numpy as np

from .environment import GridMap, WeatherField


def make_synthetic_environment(
    *,
    nx: int = 21,
    ny: int = 21,
    time_count: int = 5,
    seed: int = 7,
) -> tuple[GridMap, WeatherField]:
    """Create a deterministic local weather field for smoke tests."""
    if nx < 2 or ny < 2 or time_count < 1:
        raise ValueError("nx and ny must be at least 2, and time_count must be positive")
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, nx)
    y = np.linspace(0.0, 10.0, ny)
    times = np.arange(time_count, dtype=float) * 6.0
    xx, yy = np.meshgrid(x, y)
    shape = (time_count, ny, nx)
    wind_speed = np.empty(shape)
    wind_direction = np.empty(shape)
    wave_height = np.empty(shape)
    current_speed = np.empty(shape)
    current_direction = np.empty(shape)
    for index in range(time_count):
        phase = index * 0.35
        wind_speed[index] = 10.0 + 2.0 * np.sin(xx / 3.0 + phase) + rng.normal(0, 0.05, (ny, nx))
        wind_direction[index] = 0.3 * np.cos(yy / 2.0 + phase)
        wave_height[index] = 1.5 + 0.25 * np.sin((xx + yy) / 4.0 + phase)
        current_speed[index] = 0.5 + 0.1 * np.cos(xx / 3.0 - phase)
        current_direction[index] = 0.2 * np.sin(yy / 3.0 - phase)
    grid = GridMap(x=x, y=y, navigable=np.ones((ny, nx), dtype=bool))
    weather = WeatherField(
        x=x,
        y=y,
        times=times,
        wind_speed=wind_speed,
        wind_direction=wind_direction,
        wave_height=wave_height,
        current_speed=current_speed,
        current_direction=current_direction,
    )
    return grid, weather


def make_controlled_ensemble(
    *,
    scenario_count: int = 20,
    nx: int = 41,
    ny: int = 31,
    time_count: int = 5,
    seed: int = 7,
    temporal_variability: float = 1.0,
) -> tuple[GridMap, tuple[WeatherField, ...]]:
    """Create a reproducible geographic test domain and weather ensemble.

    The domain uses longitude 120-130E and latitude 25-35N. A rectangular
    island is masked out to exercise route feasibility. Scenarios include
    smooth background variability and a subset of localized storm fields.
    """
    if scenario_count < 2:
        raise ValueError("scenario_count must be at least 2")
    if temporal_variability < 0:
        raise ValueError("temporal_variability must be non-negative")
    rng = np.random.default_rng(seed)
    x = np.linspace(120.0, 130.0, nx)
    y = np.linspace(25.0, 35.0, ny)
    times = np.arange(time_count, dtype=float) * 6.0
    xx, yy = np.meshgrid(x, y)
    navigable = np.ones((ny, nx), dtype=bool)
    island = (xx >= 124.5) & (xx <= 126.0) & (yy >= 29.0) & (yy <= 32.0)
    navigable[island] = False
    fields = []
    for scenario in range(scenario_count):
        shape = (time_count, ny, nx)
        wind_speed = np.empty(shape)
        wind_direction = np.empty(shape)
        wave_height = np.empty(shape)
        current_speed = np.empty(shape)
        current_direction = np.empty(shape)
        storm_lon = rng.uniform(122.0, 128.0)
        storm_lat = rng.uniform(26.0, 34.0)
        storm_scale = rng.uniform(0.0, 12.0) if scenario % 4 == 0 else 0.0
        for index in range(time_count):
            phase = index * 0.25 * temporal_variability + rng.normal(
                0.0, 0.03 * temporal_variability
            )
            background = 9.0 + 1.8 * np.sin(xx / 2.5 + phase)
            storm = storm_scale * np.exp(
                -((xx - storm_lon) ** 2 / 1.5 + (yy - storm_lat) ** 2 / 1.0)
            )
            wind_speed[index] = np.maximum(
                0.0, background + storm + rng.normal(0.0, 0.08, (ny, nx))
            )
            wind_direction[index] = 0.25 * np.cos(yy / 2.0 + phase)
            wave_height[index] = np.maximum(
                0.1,
                1.0 + 0.10 * wind_speed[index] + 0.08 * np.sin((xx + yy) / 3.0),
            )
            current_speed[index] = np.maximum(
                0.0, 0.45 + 0.08 * np.cos(xx / 2.5 - phase)
            )
            current_direction[index] = 0.2 * np.sin(yy / 3.0 - phase)
        fields.append(
            WeatherField(
                x=x,
                y=y,
                times=times,
                wind_speed=wind_speed,
                wind_direction=wind_direction,
                wave_height=wave_height,
                current_speed=current_speed,
                current_direction=current_direction,
            )
        )
    return GridMap(x=x, y=y, navigable=navigable, geographic=True), tuple(fields)
