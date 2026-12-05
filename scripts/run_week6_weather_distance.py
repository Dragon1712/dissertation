"""Run the week-six weather-distance and transfer-benefit experiment."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shipopt import (  # noqa: E402
    EnsembleVoyageEvaluator,
    NSGA2,
    NSGA2Config,
    RouteSpeedProblem,
    VesselModel,
    check_weather_data_feasibility,
    decision_related_weather_distance,
    global_weather_distance,
    make_controlled_ensemble,
    spearman_rank_correlation,
)
from shipopt.environment import WeatherField  # noqa: E402
from shipopt.metrics import hypervolume, igd_plus, nondominated_mask  # noqa: E402


REFERENCE_POINT = np.array([1000.0, 100.0, 1200.0])
PAIR_SPECS = tuple(
    {
        "pair": index,
        "source_seed": 7000 + index,
        "target_seed": 7000 + index,
        "source_variability": 0.5,
        "target_variability": 0.5,
        "shift_mode": "route" if index % 2 else "off_route",
        "shift_amplitude": 0.4 + 0.12 * index,
    }
    for index in range(1, 33)
)


def build_problem_from_fields(
    grid, fields: tuple, arrival_window: tuple[float, float] = (0.0, 100.0)
) -> RouteSpeedProblem:
    evaluator = EnsembleVoyageEvaluator(
        grid=grid,
        weather_fields=fields,
        vessel=VesselModel(),
        cvar_alpha=0.90,
        speed_bounds=(12.0, 20.0),
    )
    return RouteSpeedProblem(
        evaluator=evaluator,
        start=(120.0, 27.0),
        end=(130.0, 27.0),
        waypoint_layers=(
            ((123.0, 26.0), (123.0, 27.0), (123.0, 28.0)),
            ((126.0, 26.0), (126.0, 27.0), (126.0, 28.0)),
            ((128.5, 26.0), (128.5, 27.0), (128.5, 28.0)),
        ),
        speed_bounds=(12.0, 20.0),
        arrival_window=arrival_window,
    )


def build_problem(seed: int, temporal_variability: float) -> tuple[RouteSpeedProblem, tuple]:
    grid, fields = make_controlled_ensemble(
        scenario_count=12,
        nx=31,
        ny=21,
        time_count=5,
        seed=seed,
        temporal_variability=temporal_variability,
    )
    return build_problem_from_fields(grid, fields), fields


def apply_weather_shift(
    fields: tuple, mode: str, amplitude: float
) -> tuple[WeatherField, ...]:
    """Apply a deterministic local perturbation for distance-discrimination tests."""

    if mode not in {"route", "off_route", "global"}:
        raise ValueError(f"unknown weather shift mode {mode}")
    if amplitude < 0.0:
        raise ValueError("amplitude must be non-negative")
    shifted = []
    for field in fields:
        xx, yy = np.meshgrid(field.x, field.y)
        if mode == "route":
            mask = (yy >= 26.0) & (yy <= 28.5) & (xx >= 121.0) & (xx <= 129.5)
        elif mode == "off_route":
            mask = (yy >= 31.0) & (yy <= 34.0) & (xx >= 121.0) & (xx <= 129.5)
        else:
            mask = np.ones_like(xx, dtype=bool)
        time_weight = 1.0 + 0.15 * np.sin(np.arange(len(field.times), dtype=float))
        wind_speed = np.array(field.wind_speed, copy=True)
        wave_height = np.array(field.wave_height, copy=True)
        current_speed = np.array(field.current_speed, copy=True)
        wind_direction = np.array(field.wind_direction, copy=True)
        current_direction = np.array(field.current_direction, copy=True)
        wind_speed += amplitude * time_weight[:, None, None] * mask[None, :, :]
        wave_height += 0.08 * amplitude * mask[None, :, :]
        current_speed += 0.03 * amplitude * mask[None, :, :]
        wind_direction += 0.02 * amplitude * mask[None, :, :]
        current_direction -= 0.01 * amplitude * mask[None, :, :]
        shifted.append(
            WeatherField(
                x=field.x,
                y=field.y,
                times=field.times,
                wind_speed=wind_speed,
                wind_direction=wind_direction,
                wave_height=wave_height,
                current_speed=current_speed,
                current_direction=current_direction,
            )
        )
    return tuple(shifted)


def apply_mixed_weather_shift(
    fields: tuple, route_amplitude: float, off_route_amplitude: float
) -> tuple[WeatherField, ...]:
    """Apply different perturbation strengths on and away from the route corridor."""

    if route_amplitude < 0.0 or off_route_amplitude < 0.0:
        raise ValueError("shift amplitudes must be non-negative")
    shifted = []
    for field in fields:
        xx, yy = np.meshgrid(field.x, field.y)
        route_mask = (yy >= 26.0) & (yy <= 28.5) & (xx >= 121.0) & (xx <= 129.5)
        off_route_mask = (yy >= 31.0) & (yy <= 34.0) & (xx >= 121.0) & (xx <= 129.5)
        amplitude = (
            route_amplitude * route_mask + off_route_amplitude * off_route_mask
        )
        time_weight = 1.0 + 0.15 * np.sin(np.arange(len(field.times), dtype=float))
        wind_speed = np.array(field.wind_speed, copy=True)
        wave_height = np.array(field.wave_height, copy=True)
        current_speed = np.array(field.current_speed, copy=True)
        wind_direction = np.array(field.wind_direction, copy=True)
        current_direction = np.array(field.current_direction, copy=True)
        wind_speed += time_weight[:, None, None] * amplitude[None, :, :]
        wave_height += 0.08 * amplitude[None, :, :]
        current_speed += 0.03 * amplitude[None, :, :]
        wind_direction += 0.02 * amplitude[None, :, :]
        current_direction -= 0.01 * amplitude[None, :, :]
        shifted.append(
            WeatherField(
                x=field.x,
                y=field.y,
                times=field.times,
                wind_speed=wind_speed,
                wind_direction=wind_direction,
                wave_height=wave_height,
                current_speed=current_speed,
                current_direction=current_direction,
            )
        )
    return tuple(shifted)


def route_time_profile(problem: RouteSpeedProblem, individual) -> tuple[list[tuple[float, float]], list[float], list[float]]:
    route = problem.build_route(individual)
    first_evaluator = problem.evaluator._evaluators[0]
    voyage = first_evaluator.evaluate_voyage(
        route,
        individual.speeds,
        departure_time=0.0,
        arrival_window=problem.arrival_window,
        validate_route=False,
    )
    sample_times = [0.0] + [leg.arrival_time for leg in voyage.legs]
    distances = [
        problem.evaluator.grid.distance(start, end)
        for start, end in zip(route[:-1], route[1:])
    ]
    weights = [distances[0] / 2.0]
    weights.extend(
        (previous + following) / 2.0
        for previous, following in zip(distances[:-1], distances[1:])
    )
    weights.append(distances[-1] / 2.0)
    return route, sample_times, weights


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    margin = 1.96 * (float(np.std(array, ddof=1)) / np.sqrt(len(array))) if len(array) > 1 else 0.0
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "ci95_low": float(np.mean(array) - margin),
        "ci95_high": float(np.mean(array) + margin),
    }


def run_pair(spec: dict, population_size: int, generations: int) -> dict:
    source_problem, source_fields = build_problem(
        spec["source_seed"], spec["source_variability"]
    )
    target_problem, target_fields = build_problem(
        spec["target_seed"], spec["target_variability"]
    )
    target_fields = apply_weather_shift(
        target_fields, spec["shift_mode"], spec["shift_amplitude"]
    )
    target_problem = build_problem_from_fields(
        target_problem.evaluator.grid, target_fields
    )
    config = NSGA2Config(
        population_size=population_size,
        generations=generations,
        crossover_probability=0.90,
        mutation_probability=1.0 / 7.0,
        speed_mutation_std=0.8,
        seed=8000 + spec["pair"],
        reference_point=tuple(REFERENCE_POINT),
    )
    source_result = NSGA2(source_problem, config).run()
    distance_values = []
    for individual in source_result.population:
        route, sample_times, weights = route_time_profile(source_problem, individual)
        distance_values.append(
            decision_related_weather_distance(
                source_fields,
                target_fields,
                route,
                sample_times,
                weights,
            )
        )
    target_initial_population = [
        target_problem.evaluate(individual.clone())
        for individual in source_result.population
    ]
    objective_scale = REFERENCE_POINT
    objective_shifts = [
        np.linalg.norm(
            (np.asarray(target.objectives) - np.asarray(source.objectives))
            / objective_scale
        )
        for source, target in zip(source_result.population, target_initial_population)
    ]
    cold_result = NSGA2(target_problem, config).run()
    warm_result = NSGA2(target_problem, config).run(
        initial_population=source_result.population
    )
    points = np.vstack(
        [
            np.asarray([item.objectives for item in cold_result.front], dtype=float),
            np.asarray([item.objectives for item in warm_result.front], dtype=float),
        ]
    )
    reference_front = points[nondominated_mask(points)]
    cold_hv = hypervolume(
        np.asarray([item.objectives for item in cold_result.front], dtype=float),
        REFERENCE_POINT,
    )
    warm_hv = hypervolume(
        np.asarray([item.objectives for item in warm_result.front], dtype=float),
        REFERENCE_POINT,
    )
    cold_igd = igd_plus(
        np.asarray([item.objectives for item in cold_result.front], dtype=float),
        reference_front,
    )
    warm_igd = igd_plus(
        np.asarray([item.objectives for item in warm_result.front], dtype=float),
        reference_front,
    )
    return {
        **spec,
        "population_size": population_size,
        "generations": generations,
        "global_distance": global_weather_distance(source_fields, target_fields),
        "decision_distance_mean": float(np.mean(distance_values)),
        "decision_distance_median": float(np.median(distance_values)),
        "decision_distance_max": float(np.max(distance_values)),
        "initial_target_feasible_rate": float(
            np.mean([individual.feasible for individual in target_initial_population])
        ),
        "initial_objective_shift_mean": float(np.mean(objective_shifts)),
        "diagnostic_target_evaluations": len(target_initial_population),
        "cold_hypervolume": float(cold_hv),
        "warm_hypervolume": float(warm_hv),
        "hypervolume_gain": float(warm_hv - cold_hv),
        "cold_igd_plus": float(cold_igd),
        "warm_igd_plus": float(warm_igd),
        "igd_plus_improvement": float(cold_igd - warm_igd),
        "cold_evaluation_count": cold_result.evaluation_count,
        "warm_evaluation_count": warm_result.evaluation_count,
        "warm_feasible_rate": float(
            np.mean([individual.feasible for individual in warm_result.population])
        ),
        "negative_migration": bool(warm_hv < cold_hv or warm_igd > cold_igd),
        "source_feasibility": check_weather_data_feasibility(
            source_fields, grid=source_problem.evaluator.grid
        ).feasible,
        "target_feasibility": check_weather_data_feasibility(
            target_fields, grid=target_problem.evaluator.grid
        ).feasible,
    }


def main() -> None:
    population_size = 24
    generations = 10
    rows = [run_pair(spec, population_size, generations) for spec in PAIR_SPECS]
    global_distances = [row["global_distance"] for row in rows]
    decision_distances = [row["decision_distance_mean"] for row in rows]
    hv_gains = [row["hypervolume_gain"] for row in rows]
    igd_gains = [row["igd_plus_improvement"] for row in rows]
    summary = {
        "pairs": len(rows),
        "hypervolume_gain": summarize(hv_gains),
        "igd_plus_improvement": summarize(igd_gains),
        "negative_migration_rate": float(
            np.mean([row["negative_migration"] for row in rows])
        ),
        "global_distance_vs_hv_gain_spearman": spearman_rank_correlation(
            global_distances, hv_gains
        ),
        "decision_distance_vs_hv_gain_spearman": spearman_rank_correlation(
            decision_distances, hv_gains
        ),
        "global_distance_vs_igd_gain_spearman": spearman_rank_correlation(
            global_distances, igd_gains
        ),
        "decision_distance_vs_igd_gain_spearman": spearman_rank_correlation(
            decision_distances, igd_gains
        ),
    }
    report = {
        "experiment": "week6_weather_distance_transfer_benefit",
        "data_type": "controlled_synthetic_weather_ensemble",
        "objective": "compare_global_and_decision_related_weather_distance",
        "population_size": population_size,
        "generations": generations,
        "same_target_evaluation_budget": True,
        "target_evaluations_per_run": population_size * (generations + 1),
        "reference_point": REFERENCE_POINT.tolist(),
        "summary": summary,
        "data_feasibility": all(
            row["source_feasibility"] and row["target_feasibility"] for row in rows
        ),
        "runs": rows,
    }
    output = ROOT / "results" / "week6_weather_distance_transfer.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
