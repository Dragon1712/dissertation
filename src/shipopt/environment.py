"""Week-one physical and environmental model for controlled experiments.

The model deliberately stays small and deterministic. It provides stable
interfaces for later optimization code while leaving room to replace the
synthetic weather arrays with ERA5, GEFS, or Copernicus data.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, atan2, cos, hypot, radians, sin
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class WeatherState:
    wind_speed: float
    wind_direction: float
    wave_height: float
    current_speed: float
    current_direction: float


@dataclass(frozen=True)
class GridMap:
    x: np.ndarray
    y: np.ndarray
    navigable: np.ndarray
    geographic: bool = False

    def __post_init__(self) -> None:
        if self.navigable.shape != (len(self.y), len(self.x)):
            raise ValueError("navigable must have shape (len(y), len(x))")
        if len(self.x) < 2 or len(self.y) < 2:
            raise ValueError("grid needs at least two x and y coordinates")

    def _cell_index(self, point: tuple[float, float]) -> tuple[int, int]:
        px, py = point
        if px < self.x[0] or px > self.x[-1] or py < self.y[0] or py > self.y[-1]:
            raise ValueError(f"point {point} is outside the grid coordinates")
        ix = int(np.abs(self.x - px).argmin())
        iy = int(np.abs(self.y - py).argmin())
        return iy, ix

    def is_navigable(self, point: tuple[float, float]) -> bool:
        iy, ix = self._cell_index(point)
        return bool(self.navigable[iy, ix])

    def distance(self, start: tuple[float, float], end: tuple[float, float]) -> float:
        if not self.geographic:
            return hypot(end[0] - start[0], end[1] - start[1])
        lon1, lat1 = map(radians, start)
        lon2, lat2 = map(radians, end)
        delta_lon = lon2 - lon1
        delta_lat = lat2 - lat1
        haversine = sin_squared(delta_lat / 2.0) + cos(lat1) * cos(lat2) * sin_squared(delta_lon / 2.0)
        return 6371.0088 * 2.0 * asin(min(1.0, haversine**0.5))

    def validate_route(self, route: Sequence[tuple[float, float]]) -> None:
        if len(route) < 2:
            raise ValueError("route must contain at least two points")
        for point in route:
            if not self.is_navigable(point):
                raise ValueError(f"route point {point} is not navigable")
        for start, end in zip(route[:-1], route[1:]):
            for fraction in np.linspace(0.0, 1.0, 21):
                point = (
                    start[0] + fraction * (end[0] - start[0]),
                    start[1] + fraction * (end[1] - start[1]),
                )
                if not self.is_navigable(point):
                    raise ValueError(f"route segment crosses a non-navigable cell near {point}")


@dataclass(frozen=True)
class WeatherField:
    x: np.ndarray
    y: np.ndarray
    times: np.ndarray
    wind_speed: np.ndarray
    wind_direction: np.ndarray
    wave_height: np.ndarray
    current_speed: np.ndarray
    current_direction: np.ndarray

    def __post_init__(self) -> None:
        expected = (len(self.times), len(self.y), len(self.x))
        fields = (
            self.wind_speed,
            self.wind_direction,
            self.wave_height,
            self.current_speed,
            self.current_direction,
        )
        if any(field.shape != expected for field in fields):
            raise ValueError("all weather arrays must have shape (time, y, x)")
        if len(self.times) < 1:
            raise ValueError("weather field needs at least one time step")

    def sample(self, x: float, y: float, time: float) -> WeatherState:
        """Sample weather with bilinear space and linear time interpolation."""
        time_value = float(np.clip(time, self.times[0], self.times[-1]))
        if len(self.times) == 1:
            lower = upper = 0
            weight = 0.0
        else:
            upper = int(np.searchsorted(self.times, time_value, side="right"))
            upper = min(max(upper, 1), len(self.times) - 1)
            lower = upper - 1
            span = self.times[upper] - self.times[lower]
            weight = 0.0 if span == 0 else (time_value - self.times[lower]) / span

        values = []
        for field in (
            self.wind_speed,
            self.wind_direction,
            self.wave_height,
            self.current_speed,
            self.current_direction,
        ):
            lower_value = _bilinear(field[lower], self.x, self.y, x, y)
            upper_value = _bilinear(field[upper], self.x, self.y, x, y)
            values.append((1.0 - weight) * lower_value + weight * upper_value)
        return WeatherState(*values)


@dataclass(frozen=True)
class VesselModel:
    reference_speed: float = 15.0
    reference_power: float = 8.0
    fuel_density_factor: float = 1.0

    def evaluate_leg(
        self,
        distance: float,
        speed: float,
        weather: WeatherState,
        heading: float,
    ) -> tuple[float, float, float]:
        if distance <= 0:
            raise ValueError("distance must be positive")
        if speed <= 0:
            raise ValueError("speed must be positive")

        relative_wind = max(0.0, cos(weather.wind_direction - heading))
        adverse_current_kmh = weather.current_speed * 3.6 * cos(
            weather.current_direction - heading
        )
        effective_speed_kmh = max(0.1, speed * 1.852 + adverse_current_kmh * 0.25)
        travel_time = distance / effective_speed_kmh
        resistance = (
            1.0
            + 0.015 * weather.wind_speed * relative_wind
            + 0.10 * weather.wave_height**2
        )
        power = self.reference_power * (speed / self.reference_speed) ** 3 * resistance
        fuel = power * travel_time * self.fuel_density_factor
        risk = max(0.0, weather.wave_height - 2.0) ** 2 + max(
            0.0, weather.wind_speed - 15.0
        ) / 10.0
        return fuel, travel_time, risk


@dataclass(frozen=True)
class LegEvaluation:
    distance: float
    travel_time: float
    fuel: float
    risk: float
    arrival_time: float


@dataclass(frozen=True)
class VoyageEvaluation:
    legs: tuple[LegEvaluation, ...]
    total_fuel: float
    total_time: float
    cvar_loss: float
    feasible: bool
    constraint_violation: float
    objectives: tuple[float, float, float]


class VoyageEvaluator:
    def __init__(
        self,
        grid: GridMap,
        weather: WeatherField,
        vessel: VesselModel,
        cvar_alpha: float = 0.90,
        speed_bounds: tuple[float, float] = (12.0, 20.0),
    ) -> None:
        if not 0.0 <= cvar_alpha < 1.0:
            raise ValueError("cvar_alpha must be in [0, 1)")
        if speed_bounds[0] <= 0 or speed_bounds[0] > speed_bounds[1]:
            raise ValueError("speed_bounds must be positive and ordered")
        self.grid = grid
        self.weather = weather
        self.vessel = vessel
        self.cvar_alpha = cvar_alpha
        self.speed_bounds = speed_bounds

    def evaluate_leg(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        speed: float,
        departure_time: float,
        validate_route: bool = True,
    ) -> LegEvaluation:
        if validate_route:
            self.grid.validate_route([start, end])
        if not self.speed_bounds[0] <= speed <= self.speed_bounds[1]:
            raise ValueError("speed is outside the configured bounds")
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        distance = self.grid.distance(start, end)
        heading = atan2(dy, dx)
        weather = self.weather.sample(start[0], start[1], departure_time)
        fuel, travel_time, risk = self.vessel.evaluate_leg(
            distance, speed, weather, heading
        )
        return LegEvaluation(
            distance=distance,
            travel_time=travel_time,
            fuel=fuel,
            risk=risk,
            arrival_time=departure_time + travel_time,
        )

    def evaluate_voyage(
        self,
        route: Sequence[tuple[float, float]],
        speeds: Sequence[float],
        departure_time: float,
        arrival_window: tuple[float, float] | None = None,
        validate_route: bool = True,
    ) -> VoyageEvaluation:
        if validate_route:
            self.grid.validate_route(route)
        if len(speeds) != len(route) - 1:
            raise ValueError("one speed is required for each route leg")
        legs = []
        current_time = departure_time
        for start, end, speed in zip(route[:-1], route[1:], speeds):
            leg = self.evaluate_leg(
                start, end, float(speed), current_time, validate_route=validate_route
            )
            legs.append(leg)
            current_time = leg.arrival_time

        total_fuel = sum(leg.fuel for leg in legs)
        total_time = current_time - departure_time
        losses = np.array([leg.risk for leg in legs], dtype=float)
        cvar_loss = _cvar(losses, self.cvar_alpha)
        violation = 0.0
        if arrival_window is not None:
            earliest, latest = arrival_window
            violation += max(0.0, earliest - current_time)
            violation += max(0.0, current_time - latest)
        feasible = violation == 0.0
        return VoyageEvaluation(
            legs=tuple(legs),
            total_fuel=total_fuel,
            total_time=total_time,
            cvar_loss=cvar_loss,
            feasible=feasible,
            constraint_violation=violation,
            objectives=(float(total_fuel), float(total_time), float(cvar_loss)),
        )


def _bilinear(
    field: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    x: float,
    y: float,
) -> float:
    x_value = float(np.clip(x, x_coords[0], x_coords[-1]))
    y_value = float(np.clip(y, y_coords[0], y_coords[-1]))
    ix = int(np.searchsorted(x_coords, x_value, side="right") - 1)
    iy = int(np.searchsorted(y_coords, y_value, side="right") - 1)
    ix = min(max(ix, 0), len(x_coords) - 2)
    iy = min(max(iy, 0), len(y_coords) - 2)
    x0, x1 = x_coords[ix], x_coords[ix + 1]
    y0, y1 = y_coords[iy], y_coords[iy + 1]
    tx = 0.0 if x1 == x0 else (x_value - x0) / (x1 - x0)
    ty = 0.0 if y1 == y0 else (y_value - y0) / (y1 - y0)
    q00 = field[iy, ix]
    q10 = field[iy, ix + 1]
    q01 = field[iy + 1, ix]
    q11 = field[iy + 1, ix + 1]
    return float(
        (1 - tx) * (1 - ty) * q00
        + tx * (1 - ty) * q10
        + (1 - tx) * ty * q01
        + tx * ty * q11
    )


def _cvar(losses: np.ndarray, alpha: float) -> float:
    if losses.size == 0:
        return 0.0
    sorted_losses = np.sort(losses)
    tail_start = int(np.floor(alpha * len(sorted_losses)))
    tail_start = min(max(tail_start, 0), len(sorted_losses) - 1)
    return float(np.mean(sorted_losses[tail_start:]))


def sin_squared(value: float) -> float:
    return sin(value) ** 2

