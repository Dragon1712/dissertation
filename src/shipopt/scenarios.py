"""Scenario-level evaluation for controlled weather uncertainty experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .environment import (
    GridMap,
    VesselModel,
    VoyageEvaluation,
    VoyageEvaluator,
    WeatherField,
)


@dataclass(frozen=True)
class EnsembleVoyageEvaluation:
    scenario_results: tuple[VoyageEvaluation, ...]
    expected_fuel: float
    expected_time: float
    expected_loss: float
    cvar_loss: float
    feasible: bool
    constraint_violation: float
    objectives: tuple[float, float, float]


class EnsembleVoyageEvaluator:
    """Evaluate one route across an ensemble of weather scenarios.

    Every scenario receives the same route and speed vector. The first two
    objectives use ensemble means, while the third objective is the upper-tail
    CVaR of a normalized operational loss.
    """

    def __init__(
        self,
        grid: GridMap,
        weather_fields: Sequence[WeatherField],
        vessel: VesselModel,
        cvar_alpha: float = 0.90,
        speed_bounds: tuple[float, float] = (12.0, 20.0),
    ) -> None:
        if not weather_fields:
            raise ValueError("at least one weather scenario is required")
        self.grid = grid
        self.weather_fields = tuple(weather_fields)
        self.vessel = vessel
        self.cvar_alpha = cvar_alpha
        self.speed_bounds = speed_bounds
        self._evaluators = tuple(
            VoyageEvaluator(
                self.grid,
                weather,
                self.vessel,
                cvar_alpha=self.cvar_alpha,
                speed_bounds=self.speed_bounds,
            )
            for weather in self.weather_fields
        )

    def evaluate(
        self,
        route: Sequence[tuple[float, float]],
        speeds: Sequence[float],
        departure_time: float,
        arrival_window: tuple[float, float] | None = None,
    ) -> EnsembleVoyageEvaluation:
        self.grid.validate_route(route)
        results = tuple(
            evaluator.evaluate_voyage(
                route,
                speeds,
                departure_time,
                arrival_window,
                validate_route=False,
            )
            for evaluator in self._evaluators
        )
        expected_fuel = sum(result.total_fuel for result in results) / len(results)
        expected_time = sum(result.total_time for result in results) / len(results)
        losses = tuple(_operational_loss(result) for result in results)
        expected_loss = sum(losses) / len(losses)
        cvar_loss = _cvar(losses, self.cvar_alpha)
        violation = max(result.constraint_violation for result in results)
        feasible = all(result.feasible for result in results)
        return EnsembleVoyageEvaluation(
            scenario_results=results,
            expected_fuel=float(expected_fuel),
            expected_time=float(expected_time),
            expected_loss=float(expected_loss),
            cvar_loss=float(cvar_loss),
            feasible=feasible,
            constraint_violation=float(violation),
            objectives=(float(expected_fuel), float(expected_time), float(cvar_loss)),
        )


def _operational_loss(result: VoyageEvaluation) -> float:
    """Combine normalized operational outcomes for tail-risk measurement."""
    return float(result.total_fuel + 10.0 * result.total_time + result.cvar_loss)


def _cvar(losses: Sequence[float], alpha: float) -> float:
    ordered = sorted(float(loss) for loss in losses)
    tail_start = min(max(int(alpha * len(ordered)), 0), len(ordered) - 1)
    return sum(ordered[tail_start:]) / len(ordered[tail_start:])
